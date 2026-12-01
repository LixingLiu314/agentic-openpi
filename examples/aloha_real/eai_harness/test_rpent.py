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
    assert len(result.images) == len(result.data["attached_images_in_order"])
    return result


def start(toolkit, modes, letter="E"):
    return invoke(
        toolkit, "start_attempt", letter=letter, modes=modes, goal=f"construct letter {letter}"
    )


def generate(toolkit, modes):
    tools = {"subtask": "reason_semantic", "traj": "reason_spatial", "subgoal": "reason_visual"}
    return [invoke(toolkit, tools[mode]).data["condition_id"] for mode in modes]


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
        "start_attempt",
        "reason_semantic",
        "reason_spatial",
        "reason_visual",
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
    ids = generate(toolkit, modes)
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
            1: ("start_attempt", dict(letter="E", modes=["traj"], goal="construct letter E")),
            2: ("reason_spatial", {}),
            3: ("execute_unified_vla", dict(condition_ids=list(bridge.active_ids.values()))),
            4: (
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
    assert stage[0] == 4 and result.messages


def test_bridge_client_rejects_non_loopback_endpoints():
    with pytest.raises(ValueError, match="loopback"):
        EaiClient("http://10.1.122.249:8005")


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
        choices = {
            1: ("start_attempt", dict(letter="E", modes=["traj"], goal="E")),
            2: ("reason_spatial", {}),
            3: (
                "execute_unified_vla",
                dict(condition_ids=list(bridge.active_ids.values()), chunks=2),
            ),
            4: ("finish", dict(status="stuck", summary="Scripted CLI integration finished")),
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
    assert pump.actions == 2 and stage[0] == 4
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
                bridge.call, "execute", dict(condition_ids=[generated["condition_id"]], chunks=2)
            )
            await asyncio.to_thread(
                bridge.call, "finish", dict(status="stuck", summary="Wire integration finished")
            )
            await asyncio.wait_for(task, 3)
        assert len(actions) == 2 and bridge.state.agent is None

    asyncio.run(trial())
