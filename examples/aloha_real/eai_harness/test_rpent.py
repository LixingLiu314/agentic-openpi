"""Native RPent + real loopback RPC with fakes only at model/hardware edges."""

import asyncio
import json
from itertools import combinations
import threading
import time

import numpy as np
import pytest

pytest.importorskip("rpent")

from rpent.dashboard.events import NullDashboardEventSink
from rpent.memory import MemoryManager
from rpent.tools.toolkit import Toolkit

from .memory import Memory
from .execution import SENSOR_KEYS
from .rpent_bridge import RpentBridge
from .rpent_native.entry import register_robot
from .rpent_native.robots.agilex_eai.client import EaiClient
from .rpent_native.robots.agilex_eai.toolkit import AgilexEaiToolkit
from .rpent_service import GuiEndpoint, rpc_server
from .protocol import PROTOCOL
from .tools import condition_payload


def observation():
    frame = np.zeros((24, 32, 3), np.uint8)
    return dict(
        prompt='Construct the letters "EAI" using sticks',
        state=np.zeros(14),
        foreact_image=frame,
        images={
            key: np.moveaxis(frame, -1, 0)
            for key in ("cam_high", "cam_left_wrist", "cam_right_wrist")
        },
    )


class Providers:
    def __init__(self):
        self.calls, self.payloads = [], []

    def generate(self, key, obs):
        self.calls.append(key)
        return {
            "subtask": "construct letter 'E'",
            "traj": "Left: Go along <loc0001><loc0020>. Right: Go along <loc0010><loc0022>.",
            "subgoal": obs["foreact_image"].copy(),
        }[key]

    def predict(self, obs, hints):
        self.payloads.append(condition_payload(obs, hints))
        return dict(actions=np.full((50, 14), 0.2, np.float32))


class GuiPump:
    def __init__(self, bridge, *, image=None, mode="shadow", telemetry=None):
        import uuid

        self.bridge, self.mode = bridge, mode
        self.session = uuid.uuid4().hex
        self.actions = 0
        self.replies = []
        self.error = None
        self.image = image
        self.telemetry = telemetry
        self.pause_after = None
        self.gate = threading.Event()
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        with bridge.cv:
            bridge._wait(
                lambda: bridge.session == self.session and bridge.obs is not None,
                time.monotonic() + 5,
            )

    def run(self):
        sequence = 0
        try:
            while not self.stop_event.is_set():
                sequence += 1
                obs = observation()
                if self.image is not None:
                    obs["foreact_image"] = self.image.copy()
                    obs["images"]["cam_high"] = np.moveaxis(self.image, -1, 0)
                obs["execution_evidence"] = {
                    "telemetry": {
                        "sensors": {
                            "cam_high": {
                                "source_stamp_s": sequence,
                                "receive_monotonic_s": sequence,
                            }
                        }
                    }
                }
                if self.telemetry is not None:
                    obs["execution_evidence"]["telemetry"] = self.telemetry(sequence, self.actions)
                reply = self.bridge.infer(
                    obs, session=self.session, sequence=sequence, mode=self.mode
                )
                self.replies.append(reply)
                if "stop" in reply:
                    break
                if "actions" in reply:
                    self.actions += 1
                    if self.actions == self.pause_after:
                        self.gate.wait(5)
        except Exception as exc:
            self.error = exc

    def close(self):
        self.stop_event.set()
        self.gate.set()
        self.bridge.disconnect(self.session)
        self.thread.join(3)
        assert not self.thread.is_alive()


@pytest.fixture
def system(tmp_path, monkeypatch):
    from .harness import Harness
    from rpent.utils.logging import init_output_dir

    init_output_dir(tmp_path / "rpent")

    def forbidden(*args, **kwargs):
        raise AssertionError("Legacy planner loop must never run inside native RPent")

    monkeypatch.setattr(Harness, "ask", forbidden)
    provider = Providers()
    bridge = RpentBridge(provider, Memory(tmp_path / "bridge"), timeout=5)
    pump = GuiPump(bridge)
    http = rpc_server(bridge, port=0)
    worker = threading.Thread(target=http.serve_forever, daemon=True)
    worker.start()
    client = EaiClient(f"http://127.0.0.1:{http.server_port}", timeout=8)
    toolkit = AgilexEaiToolkit(
        client=client,
        output_dir=tmp_path / "rpent",
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / "memory"),
    )
    yield bridge, pump, toolkit
    toolkit.close()
    pump.close()
    http.shutdown()
    http.server_close()
    worker.join(2)


def invoke(toolkit, name, **params):
    result = toolkit.execute_tool(name, params)
    assert not result.is_error, result.data
    assert len(result.images) == len(result.data.get("attached_images_in_order", []))
    return result


def start(toolkit, modes, letter="E"):
    history = invoke(toolkit, "observe").data["reasoning_experience"]
    return invoke(
        toolkit,
        "start_attempt",
        letter=letter,
        modes=modes,
        goal=f"construct letter {letter}",
        experience_version=history["version"],
        selection_reason="Scripted scene/history choice",
    )


def generate(toolkit, modes, *, approve=True):
    tools = {"subtask": "reason_semantic", "traj": "reason_spatial", "subgoal": "reason_visual"}
    identifiers = [invoke(toolkit, tools[mode]).data["condition_id"] for mode in modes]
    if approve:
        review(toolkit)
    return identifiers


def review_params(bundle, verdict="consistent"):
    return dict(
        review_id=bundle["review_id"],
        condition_ids=list(bundle["condition_ids"].values()),
        observed_frame=bundle["observed_frame"],
        verdict=verdict,
        evidence={
            key: f"Scripted visual assessment for {key}" for key in bundle["required_evidence"]
        },
    )


def review(toolkit, verdict="consistent"):
    bundle = toolkit.state.latest_record().state["reasoning_review"]
    return invoke(toolkit, "review_reasoning", **review_params(bundle, verdict))


def delivered_payload(messages, key):
    """Read only JSON actually delivered through native RPent's multimodal messages."""
    latest = None
    for message in messages:
        for part in message.parts:
            content = getattr(part, "content", None)
            for item in content if isinstance(content, list) else [content]:
                if isinstance(item, str):
                    try:
                        item = json.loads(item)
                    except ValueError:
                        continue
                if isinstance(item, dict) and item.get(key) is not None:
                    latest = item[key]
    return latest


def delivered_history(messages):
    return delivered_payload(messages, "reasoning_experience")


def test_native_robot_discovery_and_exact_tool_allowlist(system):
    register_robot()
    from rpent.robots.base import enumerate_robots, get_robot_spec

    assert "agilex_eai" in enumerate_robots()
    assert get_robot_spec("agilex_eai").is_real_robot
    bridge, pump, toolkit = system
    assert isinstance(toolkit, Toolkit) and bridge.state.agent is None
    assert {item.name for item in toolkit.list_tools()} == {
        "read_text_file",
        "write_text_file",
        "list_dir",
        "finish",
        "observe",
        "reasoning_history",
        "start_attempt",
        "reason_semantic",
        "reason_spatial",
        "reason_visual",
        "review_reasoning",
        "execute_unified_vla",
        "retry",
        "complete_letter",
    }
    result = toolkit.execute_tool("move_to", {"x": 0.1})
    assert result.is_error and pump.actions == 0


@pytest.mark.parametrize(
    "modes",
    [list(keys) for n in (1, 2, 3) for keys in combinations(("subtask", "traj", "subgoal"), n)],
)
def test_all_seven_native_tool_subsets_execute_four_closed_loop_windows(system, modes):
    bridge, pump, toolkit = system
    start(toolkit, modes)
    ids = generate(toolkit, modes, approve=False)
    blocked = toolkit.execute_tool("execute_unified_vla", {"condition_ids": ids})
    assert blocked.is_error and "must review" in blocked.data["error"]
    assert pump.actions == 0 and not bridge.tools.payloads
    review(toolkit)
    result = invoke(toolkit, "execute_unified_vla", condition_ids=ids)
    assert pump.actions == 4 and result.data["total_chunks"] == 4
    assert len(bridge.tools.payloads) == 4
    assert result.data["selected"] == modes
    assert result.images and toolkit.state.latest_record().terminated is False
    assert (
        bridge.state.memory.db.execute(
            "SELECT COUNT(*) FROM events WHERE kind='model_call'"
        ).fetchone()[0]
        == 0
    )


def test_agent_changes_next_execution_interval_from_four_to_two(system):
    bridge, pump, toolkit = system
    start(toolkit, ["traj"])
    ids = generate(toolkit, ["traj"])
    invoke(toolkit, "execute_unified_vla", condition_ids=ids)
    invoke(toolkit, "execute_unified_vla", condition_ids=ids, chunks=2)
    assert pump.actions == 6 and bridge.state.total_chunks == 6
    assert (
        bridge.memory.db.execute(
            "SELECT COUNT(*) FROM events WHERE kind='reasoning_review'"
        ).fetchone()[0]
        == 1
    )


def test_explicit_observe_revokes_approval_and_returns_a_new_bundle(system):
    bridge, pump, toolkit = system
    start(toolkit, ["traj"])
    ids = generate(toolkit, ["traj"])
    old = bridge.reasoning_review["review_id"]
    fresh = invoke(toolkit, "observe").data["reasoning_review"]
    assert fresh["review_id"] != old and fresh["verdict"] == "pending"
    assert toolkit.execute_tool("execute_unified_vla", {"condition_ids": ids}).is_error
    assert pump.actions == 0
    review(toolkit)
    invoke(toolkit, "execute_unified_vla", condition_ids=ids, chunks=1)
    assert pump.actions == 1


def test_review_bundle_delivers_selected_text_sources_overlay_and_prior_flux_image(system):
    import io
    from PIL import Image

    bridge, pump, toolkit = system
    original = bridge.tools.generate
    flux_image = np.full((24, 32, 3), [210, 40, 70], dtype=np.uint8)
    bridge.tools.generate = (
        lambda kind, obs: flux_image.copy() if kind == "subgoal" else original(kind, obs)
    )
    start(toolkit, ["subtask", "traj", "subgoal"])
    invoke(toolkit, "reason_visual")
    invoke(toolkit, "reason_semantic")
    result = invoke(toolkit, "reason_spatial")
    bundle = result.data["reasoning_review"]
    assert bundle["verdict"] == "pending" and not bundle["independently_verified"]
    assert set(bundle["required_evidence"]) == {
        "scene",
        "subtask",
        "traj",
        "subgoal",
        "cross_modal",
    }
    assert len({hint["source_frame"] for hint in bundle["hints"].values()}) == 3
    assert bundle["hints"]["subtask"]["text"] == "construct letter 'E'"
    assert bundle["hints"]["traj"]["text"].startswith("Left: Go along")
    labels = result.data["attached_images_in_order"]
    assert len(labels) == len(set(labels))
    decoded = {
        label: np.asarray(Image.open(io.BytesIO(png)))
        for label, png in zip(labels, result.images, strict=True)
    }
    np.testing.assert_array_equal(decoded["generated visual condition"], flux_image)
    for hint in bundle["hints"].values():
        np.testing.assert_array_equal(
            decoded[hint["source_image"]], np.zeros((24, 32, 3), np.uint8)
        )
    assert np.any(decoded[bundle["hints"]["traj"]["trajectory_overlay"]] != 0)
    assert pump.actions == 0


@pytest.mark.parametrize("verdict", ["conflict", "uncertain"])
def test_negative_review_blocks_execution_and_cannot_be_relabelled_without_new_evidence(
    system, verdict
):
    bridge, pump, toolkit = system
    start(toolkit, ["traj", "subgoal"])
    ids = generate(toolkit, ["traj", "subgoal"], approve=False)
    first = review(toolkit, verdict).data["reasoning_review"]
    assert toolkit.execute_tool("execute_unified_vla", {"condition_ids": ids}).is_error
    revised = toolkit.execute_tool("review_reasoning", review_params(first, "consistent"))
    assert revised.is_error and "immutable" in revised.data["error"]
    assert pump.actions == 0 and not bridge.tools.payloads
    fresh = invoke(toolkit, "observe").data["reasoning_review"]
    assert fresh["review_id"] != first["review_id"] and fresh["verdict"] == "pending"
    review(toolkit)
    invoke(toolkit, "execute_unified_vla", condition_ids=ids, chunks=1)
    assert pump.actions == 1


@pytest.mark.parametrize(
    "kind,tool_name",
    [("subtask", "reason_semantic"), ("traj", "reason_spatial"), ("subgoal", "reason_visual")],
)
def test_refreshing_any_modality_revokes_the_whole_consistency_approval(system, kind, tool_name):
    bridge, pump, toolkit = system
    modes = ["subtask", "traj", "subgoal"]
    start(toolkit, modes)
    old_ids = generate(toolkit, modes)
    old_review = dict(bridge.reasoning_review)
    refreshed = invoke(toolkit, tool_name).data["reasoning_review"]
    assert refreshed["review_id"] != old_review["review_id"] and refreshed["verdict"] == "pending"
    assert refreshed["condition_ids"][kind] != old_review["condition_ids"][kind]
    assert all(
        refreshed["condition_ids"][mode] == old_review["condition_ids"][mode]
        for mode in modes
        if mode != kind
    )
    assert toolkit.execute_tool("review_reasoning", review_params(old_review)).is_error
    ids = list(refreshed["condition_ids"].values())
    assert toolkit.execute_tool("execute_unified_vla", {"condition_ids": ids}).is_error
    assert toolkit.execute_tool("execute_unified_vla", {"condition_ids": old_ids}).is_error
    assert pump.actions == 0
    review(toolkit)
    invoke(toolkit, "execute_unified_vla", condition_ids=ids, chunks=1)
    assert pump.actions == 1


@pytest.mark.parametrize(
    "invalid",
    [
        "missing_ids",
        "wrong_frame",
        "missing_mode",
        "missing_cross_modal",
        "empty_evidence",
        "unknown_verdict",
    ],
)
def test_review_requires_current_ids_frame_and_complete_evidence(system, invalid):
    bridge, pump, toolkit = system
    start(toolkit, ["traj", "subgoal"])
    generate(toolkit, ["traj", "subgoal"], approve=False)
    params = review_params(bridge.reasoning_review)
    if invalid == "missing_ids":
        params["condition_ids"].pop()
    elif invalid == "wrong_frame":
        params["observed_frame"] = "older-frame"
    elif invalid == "missing_mode":
        params["evidence"].pop("traj")
    elif invalid == "missing_cross_modal":
        params["evidence"].pop("cross_modal")
    elif invalid == "empty_evidence":
        params["evidence"]["scene"] = " "
    else:
        params["verdict"] = "looks_ok"
    assert toolkit.execute_tool("review_reasoning", params).is_error
    assert bridge.reasoning_review["verdict"] == "pending" and pump.actions == 0


def test_partial_subset_and_new_attempt_cannot_reuse_a_review(system):
    bridge, pump, toolkit = system
    start(toolkit, ["traj", "subgoal"])
    partial = invoke(toolkit, "reason_spatial")
    assert partial.data["reasoning_review"] is None
    assert toolkit.execute_tool(
        "execute_unified_vla", {"condition_ids": [partial.data["condition_id"]]}
    ).is_error
    invoke(toolkit, "reason_visual")
    old = dict(bridge.reasoning_review)
    review(toolkit)
    invoke(
        toolkit,
        "retry",
        observed_frame=bridge.frame,
        evidence="Scripted condition targets wrong stick",
        failed=True,
        failure_kind="condition_conflict",
    )
    history = toolkit.experience.report(toolkit._experience_scope)["letters"]["E"]
    assert not any(row["eligible_attempts"] for row in history["combinations"])
    start(toolkit, ["traj", "subgoal"])
    generate(toolkit, ["traj", "subgoal"], approve=False)
    assert toolkit.execute_tool("review_reasoning", review_params(old)).is_error
    assert bridge.reasoning_review["verdict"] == "pending" and pump.actions == 0


def test_review_evidence_is_bounded_for_model_context_but_complete_in_audit(system):
    bridge, pump, toolkit = system
    start(toolkit, ["subtask", "traj", "subgoal"])
    generate(toolkit, ["subtask", "traj", "subgoal"], approve=False)
    params = review_params(bridge.reasoning_review)
    params["evidence"] = {key: "视觉证据" * 400 for key in params["evidence"]}
    result = invoke(toolkit, "review_reasoning", **params)
    assert result.data["reasoning_review"]["evidence_truncated"]
    assert all(len(value) == 200 for value in result.data["reasoning_review"]["evidence"].values())
    assert json.loads(result.to_text())["reasoning_review"]["verdict"] == "consistent"
    recorded = bridge.memory.db.execute(
        "SELECT data FROM events WHERE kind='reasoning_review'"
    ).fetchone()
    assert all(len(value) == 1600 for value in json.loads(recorded[0])["evidence"].values())
    assert pump.actions == 0


def test_refreshed_and_previous_attempt_condition_ids_cannot_execute(system):
    bridge, pump, toolkit = system
    start(toolkit, ["traj"])
    old = generate(toolkit, ["traj"])
    current = generate(toolkit, ["traj"])
    assert toolkit.execute_tool("execute_unified_vla", {"condition_ids": old}).is_error
    invoke(toolkit, "retry", observed_frame=bridge.frame, evidence="Main agent saw a missed grasp")
    start(toolkit, ["traj"])
    assert toolkit.execute_tool("execute_unified_vla", {"condition_ids": current}).is_error
    assert pump.actions == 0


def test_semantic_goal_conflict_is_rejected_before_any_action(system):
    bridge, pump, toolkit = system
    start(toolkit, ["subtask"], letter="A")
    ids = generate(toolkit, ["subtask"])
    result = toolkit.execute_tool("execute_unified_vla", {"condition_ids": ids})
    assert result.is_error and "conflicts" in result.data["error"] and pump.actions == 0


def test_letter_and_task_completion_use_new_frames_and_preserve_unknown_ground_truth(system):
    bridge, pump, toolkit = system
    start(toolkit, ["traj"])
    first = invoke(
        toolkit, "complete_letter", observed_frame=bridge.frame, evidence="Scripted E evidence"
    )
    assert first.data["completion_pending"] and not bridge.state.ledger
    invoke(
        toolkit,
        "complete_letter",
        observed_frame=bridge.frame,
        evidence="Scripted E still visible",
        confirm=True,
    )
    assert "E" in bridge.state.ledger and pump.actions == 0
    fields = dict(
        status="success",
        summary="Scripted completion boundary test",
        evidence="Scripted EAI evidence",
        letters={key: f"Scripted {key} evidence" for key in "EAI"},
    )
    first = invoke(toolkit, "finish", observed_frame=bridge.frame, **fields)
    assert not first.data.get("_finish")
    result = invoke(toolkit, "finish", observed_frame=bridge.frame, confirm=True, **fields)
    assert result.data["_finish"] and result.data["agent_claimed_success"]
    assert toolkit.state.latest_record().terminated is False

    history = toolkit.experience.report(toolkit._experience_scope)["letters"]["E"]
    assert sum(row["eligible_attempts"] for row in history["combinations"]) == 0
    assert history["recent_evidence"][0]["exclusion"] == "no_completed_execution"


def test_cancellation_stops_a_partially_executed_tool_before_another_chunk(system):
    bridge, pump, toolkit = system
    start(toolkit, ["traj"])
    ids = generate(toolkit, ["traj"])
    pump.pause_after = 1
    results = []
    worker = threading.Thread(
        target=lambda: results.append(
            toolkit.execute_tool("execute_unified_vla", {"condition_ids": ids})
        )
    )
    worker.start()
    with bridge.cv:
        bridge._wait(
            lambda: bridge.pending is not None and bridge.pending["waiting"], time.monotonic() + 3
        )
    toolkit.cancel_active_and_wait()
    worker.join(3)
    assert not worker.is_alive() and results[0].execution_uncertain
    assert bridge.state.finished and len(bridge.tools.payloads) == 1
    pump.gate.set()


def test_native_api_planner_drives_real_tool_dispatch_without_a_legacy_agent(system):
    from pydantic_ai.models.function import DeltaToolCall, FunctionModel
    from rpent.planner.api_loop import ApiAgentLoop

    bridge, pump, toolkit = system
    stage = [0]

    async def stream(messages, info):
        stage[0] += 1
        choices = {
            1: ("observe", {}),
            2: (
                "start_attempt",
                dict(
                    letter="E",
                    modes=["traj"],
                    goal="construct letter E",
                    experience_version=toolkit._delivered_version,
                    selection_reason="Scripted history-aware choice",
                ),
            ),
            3: ("reason_spatial", {}),
            4: (
                "review_reasoning",
                review_params(delivered_payload(messages, "reasoning_review"))
                if stage[0] >= 4
                else {},
            ),
            5: ("execute_unified_vla", dict(condition_ids=list(bridge.active_ids.values()))),
            6: (
                "finish",
                dict(status="stuck", summary="Scripted native planner validation finished"),
            ),
        }
        name, params = choices[stage[0]]
        yield {0: DeltaToolCall(name=name, json_args=json.dumps(params))}

    planner = ApiAgentLoop(
        model=FunctionModel(stream_function=stream),
        dashboard_events=NullDashboardEventSink(),
        timeout_s=15,
    )
    result = planner.solve(
        system_prompt="Use the supplied EAI tools.",
        user_message="Run the scripted integration sequence.",
        toolkit=toolkit,
        max_turns=8,
    )
    assert result.error is None, result.error
    assert result.finish_result["status"] == "stuck" and pump.actions == 4
    assert stage[0] == 6 and result.messages


def test_bridge_client_rejects_non_loopback_endpoints():
    with pytest.raises(ValueError, match="loopback"):
        EaiClient("http://10.1.122.249:8005")


def test_selection_requires_delivered_current_history_and_a_reason(system):
    bridge, pump, toolkit = system
    fields = dict(letter="E", modes=["traj"], goal="construct letter E")
    version = toolkit.experience.report(toolkit._experience_scope)["version"]
    result = toolkit.execute_tool(
        "start_attempt", dict(fields, experience_version=version, selection_reason="Scene evidence")
    )
    assert result.is_error and not bridge.state.attempt
    result = toolkit.execute_tool("start_attempt", dict(fields, experience_version=version))
    assert result.is_error and not bridge.state.attempt
    start(toolkit, ["traj"])
    ids = generate(toolkit, ["traj"])
    invoke(toolkit, "execute_unified_vla", condition_ids=ids, chunks=1)
    result = invoke(
        toolkit,
        "retry",
        observed_frame=bridge.frame,
        evidence="Scripted stick is still at its source",
        failed=True,
        failure_kind="grasp_miss",
    )
    assert result.data["reasoning_experience"]["version"] != version
    result = toolkit.execute_tool(
        "start_attempt", dict(fields, experience_version=version, selection_reason="Old history")
    )
    assert result.is_error and not bridge.state.attempt
    assert pump.actions == 1


def test_model_identity_and_explicit_experiment_label_change_experience_profile(tmp_path):
    from types import SimpleNamespace

    provider = Providers()
    provider.native = SimpleNamespace(
        metadata={"weights_sha256": "weights-1", "visual_generator": "flux-v1"}
    )
    first = RpentBridge(provider, Memory(tmp_path / "one"))
    same = RpentBridge(provider, Memory(tmp_path / "same"))
    assert first.model_profile == same.model_profile
    tagged = RpentBridge(
        provider, Memory(tmp_path / "tagged"), experience_profile="different-controller"
    )
    assert first.model_profile != tagged.model_profile
    provider.native.metadata["weights_sha256"] = "weights-2"
    changed = RpentBridge(provider, Memory(tmp_path / "changed"))
    assert first.model_profile != changed.model_profile


def test_executed_visual_success_updates_priors_only_after_confirmation(system):
    bridge, pump, toolkit = system
    start(toolkit, ["traj"])
    invoke(toolkit, "execute_unified_vla", condition_ids=generate(toolkit, ["traj"]), chunks=1)
    first = invoke(
        toolkit, "complete_letter", observed_frame=bridge.frame, evidence="Scripted E is arranged"
    )
    assert not first.data["reasoning_experience"]["letters"]["E"]["recent_evidence"]
    result = invoke(
        toolkit,
        "complete_letter",
        observed_frame=bridge.frame,
        evidence="Scripted E remains released on the new image",
        confirm=True,
    )
    entries = result.data["reasoning_experience"]["letters"]["E"]
    assert (
        next(row for row in entries["combinations"] if row["modes"] == ["traj"])["successes"] == 1
    )
    assert entries["recent_evidence"][0]["completed_chunks"] == 1
    assert entries["recent_evidence"][0]["confirmed"]
    assert pump.actions == 1 and not toolkit.state.latest_record().terminated


def test_new_native_planner_reads_previous_run_failure_and_changes_combination(tmp_path):
    from contextlib import contextmanager
    from pydantic_ai.models.function import DeltaToolCall, FunctionModel
    from rpent.planner.api_loop import ApiAgentLoop
    from rpent.utils.logging import init_output_dir

    @contextmanager
    def session(number):
        output = tmp_path / f"run-{number}"
        init_output_dir(output)
        bridge = RpentBridge(Providers(), Memory(output / "bridge"), timeout=5)
        pump = GuiPump(bridge)
        http = rpc_server(bridge, port=0)
        worker = threading.Thread(target=http.serve_forever, daemon=True)
        worker.start()
        toolkit = AgilexEaiToolkit(
            client=EaiClient(f"http://127.0.0.1:{http.server_port}"),
            output_dir=output,
            dashboard_events=NullDashboardEventSink(),
            memory=MemoryManager(tmp_path / "shared-memory"),
        )
        try:
            yield bridge, pump, toolkit
        finally:
            toolkit.close()
            toolkit.close()
            pump.close()
            http.shutdown()
            http.server_close()
            worker.join(2)

    selected_by_run = []
    for number in (1, 2):
        with session(number) as (bridge, pump, toolkit):
            stage = [0]
            chosen = []

            async def stream(messages, info):
                stage[0] += 1
                history = delivered_history(messages)
                if stage[0] == 1:
                    name, params = "observe", {}
                elif stage[0] == 2:
                    assert history is not None
                    rows = history["letters"]["E"]["combinations"]
                    candidates = [row for row in rows if row["modes"] in (["traj"], ["subgoal"])]
                    chosen[:] = max(candidates, key=lambda row: row["posterior_mean"])["modes"]
                    if number == 2:
                        evidence = history["letters"]["E"]["recent_evidence"][0]
                        assert evidence["failure_kind"] == "grasp_miss" and evidence["eligible"]
                        assert "still at its source" in evidence["evidence"]
                    name, params = (
                        "start_attempt",
                        dict(
                            letter="E",
                            modes=chosen.copy(),
                            goal="E",
                            experience_version=history["version"],
                            selection_reason="Scripted planner compared scene and delivered combination priors",
                        ),
                    )
                elif stage[0] == 3:
                    name, params = ("reason_spatial" if chosen == ["traj"] else "reason_visual"), {}
                elif stage[0] == 4:
                    name, params = (
                        "review_reasoning",
                        review_params(delivered_payload(messages, "reasoning_review")),
                    )
                elif stage[0] == 5:
                    name, params = (
                        "execute_unified_vla",
                        dict(condition_ids=list(bridge.active_ids.values()), chunks=1),
                    )
                elif stage[0] == 6 and number == 1:
                    name, params = (
                        "retry",
                        dict(
                            observed_frame=bridge.frame,
                            failed=True,
                            failure_kind="grasp_miss",
                            evidence="Scripted stick is still at its source after the attempted grasp",
                        ),
                    )
                else:
                    name, params = (
                        "finish",
                        dict(status="stuck", summary="Scripted cross-run feedback check finished"),
                    )
                yield {0: DeltaToolCall(name=name, json_args=json.dumps(params))}

            planner = ApiAgentLoop(
                model=FunctionModel(stream_function=stream),
                dashboard_events=NullDashboardEventSink(),
                timeout_s=15,
            )
            result = planner.solve(
                system_prompt="Use supplied history and tools.",
                user_message="Scripted feedback check.",
                toolkit=toolkit,
                max_turns=10,
            )
            assert result.error is None, result.error
            assert pump.actions == 1
            selection = bridge.state.memory.db.execute(
                "SELECT data FROM events WHERE kind='selection'"
            ).fetchone()
            assert json.loads(selection[0])["experience_version"]
            assert json.loads(selection[0])["reason"]
            selected_by_run.append(chosen.copy())
    assert selected_by_run == [["traj"], ["subgoal"]]


@pytest.mark.parametrize("fault", ["stale", "transport"])
def test_live_execution_fault_stops_inside_a_four_chunk_call(tmp_path, fault):
    def telemetry(sequence, actions):
        data = {
            "sensors": {
                key: dict(
                    receive_age_s=0.01,
                    source_age_s=0.01,
                    source_stamp_s=sequence,
                    receive_monotonic_s=sequence,
                )
                for key in SENSOR_KEYS
            }
        }
        if actions:
            if fault == "stale":
                data["sensors"]["cam_high"]["source_age_s"] = 3.0
            else:
                data["transport"] = {"failure": "Scripted CAN drop"}
        return data

    bridge = RpentBridge(Providers(), Memory(tmp_path), timeout=5)
    pump = GuiPump(bridge, mode="live", telemetry=telemetry)
    try:
        bridge.call("start_attempt", dict(letter="E", goal="E", modes=["traj"]))
        result = bridge.call("generate", {"kind": "traj"})
        bridge.call("review_reasoning", review_params(result["reasoning_review"]))
        with pytest.raises(RuntimeError, match="Execution fault"):
            bridge.call("execute", dict(condition_ids=[result["condition_id"]]))
        assert len(bridge.tools.payloads) == 1 and bridge.state.finished
        with pytest.raises(RuntimeError, match="relabeled"):
            bridge.call("finish", {"status": "success"})
        assert bridge.call("finish", {"status": "failure", "summary": "Hardware interruption"})[
            "_finish"
        ]
    finally:
        pump.close()


def test_obsolete_session_cannot_execute_against_a_new_gui(tmp_path):
    bridge = RpentBridge(Providers(), Memory(tmp_path), timeout=5)
    old = GuiPump(bridge)
    session = old.session
    old.close()
    new = GuiPump(bridge)
    try:
        with pytest.raises(ValueError, match="obsolete"):
            bridge.call(
                "start_attempt", dict(letter="E", goal="E", modes=["traj"]), session=session
            )
        assert not bridge.state.attempt and not bridge.state.finished
    finally:
        new.close()


def test_native_cli_runner_constructs_robot_toolkit_and_saves_transcript(tmp_path, monkeypatch):
    import importlib
    from pydantic_ai.models.function import DeltaToolCall, FunctionModel
    from rpent.planner.api_loop import ApiAgentLoop

    bridge = RpentBridge(Providers(), Memory(tmp_path / "bridge"), timeout=5)
    pump = GuiPump(bridge)
    http = rpc_server(bridge, port=0)
    worker = threading.Thread(target=http.serve_forever, daemon=True)
    worker.start()
    stage = [0]

    async def stream(messages, info):
        stage[0] += 1
        # Read the report actually delivered to the planner, not a separate database query.
        history = delivered_history(messages)
        version = history["version"] if history is not None else None
        choices = {
            1: ("observe", {}),
            2: (
                "start_attempt",
                dict(
                    letter="E",
                    modes=["traj"],
                    goal="E",
                    experience_version=version,
                    selection_reason="Scripted CLI history-aware choice",
                ),
            ),
            3: ("reason_spatial", {}),
            4: (
                "review_reasoning",
                review_params(delivered_payload(messages, "reasoning_review"))
                if stage[0] >= 4
                else {},
            ),
            5: (
                "execute_unified_vla",
                dict(condition_ids=list(bridge.active_ids.values()), chunks=2),
            ),
            6: ("finish", dict(status="stuck", summary="Scripted CLI integration finished")),
        }
        name, params = choices[stage[0]]
        yield {0: DeltaToolCall(name=name, json_args=json.dumps(params))}

    register_robot()
    native_cli = importlib.import_module("rpent.cli.main")
    monkeypatch.setattr(
        native_cli,
        "build_planner",
        lambda *args, **kwargs: ApiAgentLoop(
            model=FunctionModel(stream_function=stream),
            dashboard_events=kwargs["dashboard_events"],
            timeout_s=15,
        ),
    )
    output = tmp_path / "cli"
    monkeypatch.setattr(
        "sys.argv",
        [
            "rpent",
            "--robot",
            "agilex_eai",
            "--planner",
            "api",
            "--model",
            "openai-chat:fake",
            "--memory-profile",
            "local",
            "--memory-dir",
            str(tmp_path / "cli_memory"),
            "--output-dir",
            str(output),
            "--env-endpoint",
            f"http://127.0.0.1:{http.server_port}",
            "--max-turns",
            "8",
        ],
    )
    try:
        assert native_cli.main() == 0
    finally:
        pump.close()
        http.shutdown()
        http.server_close()
        worker.join(2)
    assert pump.actions == 2 and stage[0] == 6
    assert list(output.glob("*transcript*"))
    states = json.loads((output / "states.json").read_text())
    assert all(not step["terminated"] for step in states["steps"])


def test_only_one_rpent_planner_can_own_a_gui_session(system):
    bridge, pump, toolkit = system
    other = EaiClient(toolkit.client.endpoint)
    with pytest.raises(RuntimeError, match="another RPent planner"):
        other.call("snapshot")
    assert not bridge.state.finished and pump.actions == 0


def test_native_execution_respects_attempt_and_session_chunk_budgets(system):
    bridge, pump, toolkit = system
    bridge.state.max_chunks = 3
    bridge.state.max_total_chunks = 5
    start(toolkit, ["traj"])
    ids = generate(toolkit, ["traj"])
    invoke(toolkit, "execute_unified_vla", condition_ids=ids, chunks=999)
    assert pump.actions == 3
    assert toolkit.execute_tool("execute_unified_vla", {"condition_ids": ids}).is_error
    invoke(
        toolkit, "retry", observed_frame=bridge.frame, evidence="Main agent chose another attempt"
    )
    start(toolkit, ["traj"])
    ids = generate(toolkit, ["traj"])
    result = invoke(toolkit, "execute_unified_vla", condition_ids=ids, chunks=999)
    assert pump.actions == 5 and result.data["completed_gui_windows"] == 5
    assert toolkit.execute_tool("execute_unified_vla", {"condition_ids": ids}).is_error
    assert (
        bridge.state.memory.db.execute("SELECT status FROM outcomes").fetchone()[0] == "abandoned"
    )


def test_fresh_scene_change_returns_images_to_rpent_without_releasing_actions(system):
    bridge, pump, toolkit = system
    start(toolkit, ["traj"])
    ids = generate(toolkit, ["traj"])
    pump.image = np.full((24, 32, 3), 255, np.uint8)
    result = toolkit.execute_tool("execute_unified_vla", {"condition_ids": ids})
    assert result.is_error and "changed during planning" in result.data["error"]
    assert result.images and pump.actions == 0 and not bridge.state.finished
    review(toolkit)
    invoke(toolkit, "execute_unified_vla", condition_ids=ids, chunks=1)
    assert pump.actions == 1


def test_existing_gui_wire_protocol_runs_native_chunks_and_stops(tmp_path):
    from openpi_client import msgpack_numpy
    from websockets.asyncio.client import connect
    from websockets.asyncio.server import serve
    import uuid

    async def trial():
        bridge = RpentBridge(Providers(), Memory(tmp_path), timeout=5)
        endpoint = GuiEndpoint(bridge)
        actions = []
        key = uuid.uuid4().hex
        async with serve(endpoint.connection, "127.0.0.1", 0, compression=None) as server:

            async def gui():
                async with connect(
                    f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
                ) as socket:
                    metadata = msgpack_numpy.unpackb(await socket.recv())
                    assert metadata["decision_owner"] == "native_rpent"
                    for sequence in range(1, 20):
                        payload = observation()
                        payload.update(
                            protocol=PROTOCOL,
                            session=key,
                            sequence=sequence,
                            execution_mode="shadow",
                            execution_evidence={},
                        )
                        await socket.send(msgpack_numpy.Packer().pack(payload))
                        reply = msgpack_numpy.unpackb(await socket.recv())
                        assert reply["sequence"] == sequence and reply["session"] == key
                        if "stop" in reply:
                            assert reply["finished"]
                            return
                        if "actions" in reply:
                            assert reply["actions"].shape == (50, 14)
                            assert reply["selected"] == ["traj"]
                            actions.append(reply)
                    raise AssertionError("GUI did not receive planner finish")

            task = asyncio.create_task(gui())
            await asyncio.to_thread(bridge.call, "snapshot", {})
            await asyncio.to_thread(
                bridge.call, "start_attempt", dict(letter="E", goal="E", modes=["traj"])
            )
            generated = await asyncio.to_thread(bridge.call, "generate", {"kind": "traj"})
            await asyncio.to_thread(
                bridge.call, "review_reasoning", review_params(generated["reasoning_review"])
            )
            await asyncio.to_thread(
                bridge.call, "execute", dict(condition_ids=[generated["condition_id"]], chunks=2)
            )
            await asyncio.to_thread(
                bridge.call, "finish", dict(status="stuck", summary="Wire integration finished")
            )
            await asyncio.wait_for(task, 3)
        assert len(actions) == 2 and bridge.state.agent is None

    asyncio.run(trial())
