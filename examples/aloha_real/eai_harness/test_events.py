import ast
import json
from pathlib import Path

import numpy as np
import pytest

from .agent import PLANNER
from .action_postprocess import postprocess
from .events import EventMonitor
from .execution import ExecutionEvidence, SENSOR_KEYS, sensor_health
from .harness import Harness, SessionEnded
from .memory import Memory
from .test_harness import Agent, Providers, observation, steps


def test_default_four_chunks_ignore_gripper_and_image_changes_until_main_checkpoint(tmp_path):
    agent = Agent(steps(["traj"]) + [dict(action="execute")])
    h = Harness(agent, Providers(), Memory(tmp_path), mode="replay")
    first = observation()
    h.infer(first)
    initial_calls = len(agent.inputs)
    for i in range(2, 5):
        obs = observation()
        obs["state"][[6, 13]] = 0.07 if i % 2 else 0.0
        obs["foreact_image"][:] = i * 40
        h.infer(obs)
        assert len(agent.inputs) == initial_calls
    assert h.chunks == 4 and not h.ledger
    assert h.memory.db.execute("SELECT COUNT(*) FROM outcomes").fetchone()[0] == 0
    current = observation()
    current["foreact_image"][:] = 255
    h.infer(current)
    assert len(agent.inputs) == initial_calls + 1 and h.chunks == 5
    context = agent.inputs[-1][1]
    assert context["attempt_chunks"] == 4
    assert context["checkpoint"]["chunks_since_previous_assessment"] == 4
    assert "scene" not in context and not context["events"]
    np.testing.assert_array_equal(agent.images[-1]["previous main-agent assessment"], first["foreact_image"])
    np.testing.assert_array_equal(agent.images[-1]["cam_high"], current["foreact_image"])
    assert all(prompt == PLANNER for prompt, _ in agent.inputs)


def test_main_adjusts_next_chunk_interval_and_omission_restores_configured_default(tmp_path):
    choices = steps(["traj"])[:-1] + [dict(action="execute", next_check_in_chunks=2),
                                         dict(action="execute", next_check_in_chunks=5), dict(action="execute")]
    agent = Agent(choices)
    h = Harness(agent, Providers(), Memory(tmp_path), mode="replay")
    h.infer(observation())
    h.infer(observation())
    assert len(agent.inputs) == 3
    h.infer(observation())
    assert len(agent.inputs) == 4 and h.next_check == 7
    for _ in range(4):
        h.infer(observation())
        assert len(agent.inputs) == 4
    assert h.chunks == 7
    h.infer(observation())
    assert len(agent.inputs) == 5 and h.next_check == 11
    assert agent.inputs[-1][1]["checkpoint"]["chunks_since_previous_assessment"] == 5


@pytest.mark.parametrize("interval", [0, -1, 1.5, True, "2"])
def test_invalid_agent_check_interval_uses_configured_default(tmp_path, interval):
    choices = steps(["traj"])[:-1] + [dict(action="execute", next_check_in_chunks=interval)]
    h = Harness(Agent(choices), Providers(), Memory(tmp_path), mode="replay")
    h.infer(observation())
    assert h.next_check == 4


def test_requested_interval_cannot_extend_attempt_action_budget(tmp_path):
    choices = steps(["traj"]) + [dict(action="execute", next_check_in_chunks=999)]
    h = Harness(Agent(choices), Providers(), Memory(tmp_path), mode="replay", max_chunks=6)
    for _ in range(5):
        h.infer(observation())
    assert h.chunks == 5 and h.next_check == 6


def test_retry_is_main_decision_after_visual_checkpoint(tmp_path):
    def retry(context):
        return dict(action="retry", outcome="failed", observed_frame=context["current_frame"],
                    evidence="Target stayed on the table after the attempted grasp")

    agent = Agent(steps(["traj"]) + [retry, *steps(["subgoal"])])
    h = Harness(agent, Providers(), Memory(tmp_path), mode="replay")
    for _ in range(4):
        h.infer(observation())
    first_attempt = h.attempt
    assert h.memory.db.execute("SELECT COUNT(*) FROM outcomes").fetchone()[0] == 0
    h.infer(observation())
    assert h.attempt != first_attempt and h.selected == ["subgoal"]
    outcome = h.memory.db.execute("SELECT status,evidence FROM outcomes").fetchone()
    assert outcome["status"] == "failed" and "Target stayed" in outcome["evidence"]
    assert h.total_chunks == 5 and h.chunks == 1


def test_monitor_does_not_infer_progress_or_completion_from_images_or_grippers():
    monitor = EventMonitor()
    for index in range(10):
        obs = observation()
        obs["state"][[6, 13]] = 0.07 if index % 2 else 0.0
        obs["execution_evidence"] = {"epoch": 1, "published_steps": index * 100}
        assert monitor.update(obs, frame_id=str(index), observation=index, attempt="a", hint_revision=1,
                              goal_letter="E", hints={"subtask": "construct letter 'E'"}) == []


def test_stale_sensor_stops_between_checkpoints_without_main_or_policy_call(tmp_path):
    h = Harness(Agent(steps(["traj"])), Providers(), Memory(tmp_path), mode="live")
    obs = observation()
    obs["execution_evidence"] = {"telemetry": {"sensors": {
        k: {"receive_age_s": 0.01, "source_age_s": 0.01} for k in SENSOR_KEYS}}}
    h.infer(obs)
    calls = len(h.agent.inputs)
    obs["execution_evidence"]["telemetry"]["sensors"]["cam_high"]["source_age_s"] = 3.0
    with pytest.raises(SessionEnded, match="SENSOR_STALE"):
        h.infer(obs)
    assert len(h.agent.inputs) == calls and len(h.tools.payloads) == 1


def complete(context, confirm=False):
    return dict(action="complete", observed_frame=context["current_frame"], evidence="E strokes visible on table", confirm=confirm)


def finish(context, confirm=False):
    return dict(action="finish", outcome="succeeded", observed_frame=context["current_frame"],
                evidence="Three separate upright letters visible", letters={k: k + " visible" for k in "EAI"}, confirm=confirm)


def test_main_letter_completion_needs_new_frame_and_no_intervening_action(tmp_path):
    agent = Agent(steps(["traj"]) + [complete, lambda c: complete(c, True), dict(action="finish", reason="test done")])
    h = Harness(agent, Providers(), Memory(tmp_path), mode="shadow", verify_every=1)
    obs = observation()
    obs["execution_evidence"] = {"telemetry": {"sensors": {"cam_high": {"source_stamp_s": 1, "receive_monotonic_s": 1}}}}
    h.infer(obs)
    obs["execution_evidence"]["telemetry"]["sensors"]["cam_high"]["receive_monotonic_s"] = 2
    assert h.infer(obs)["resample"]
    calls = len(agent.inputs)
    assert h.infer(obs)["resample"] and len(agent.inputs) == calls
    assert not h.ledger and len(h.tools.payloads) == 1
    obs["execution_evidence"]["telemetry"]["sensors"]["cam_high"]["receive_monotonic_s"] = 3
    with pytest.raises(SessionEnded):
        h.infer(obs)
    assert "E" in h.ledger and len(h.tools.payloads) == 1
    assert h.memory.db.execute("SELECT status FROM outcomes").fetchone()[0] == "succeeded"


def test_final_completion_is_main_owned_and_confirmed_on_new_observation(tmp_path):
    h = Harness(Agent([finish, lambda c: finish(c, True)]), Providers(), Memory(tmp_path), mode="replay")
    assert h.infer(observation())["resample"]
    assert h.memory.db.execute("SELECT COUNT(*) FROM events WHERE kind='task_outcome'").fetchone()[0] == 0
    with pytest.raises(SessionEnded):
        h.infer(observation())
    outcome = json.loads(h.memory.db.execute("SELECT data FROM events WHERE kind='task_outcome'").fetchone()[0])
    assert outcome["actor"] == "main" and outcome["status"] == "succeeded"
    assert not h.tools.payloads


def test_goal_conflict_does_not_reach_action_model(tmp_path):
    choices = [dict(action="start", letter="A", goal="A", modes=["subtask"]), dict(action="generate", modes=["subtask"]),
               dict(action="execute"), dict(action="retry"), dict(action="start", letter="A", goal="A", modes=["traj"]),
               dict(action="generate", modes=["traj"]), dict(action="execute")]
    h = Harness(Agent(choices), Providers(), Memory(tmp_path), mode="replay")
    h.infer(observation())
    assert len(h.tools.payloads) == 1 and "subtask" not in h.tools.payloads[0]
    assert h.memory.db.execute("SELECT status FROM outcomes").fetchone()[0] == "abandoned"


def test_action_budget_interrupts_without_claiming_semantic_failure(tmp_path):
    h = Harness(Agent(steps(["traj"]) + [dict(action="finish", reason="budget spent")]), Providers(), Memory(tmp_path),
                mode="replay", verify_every=1, max_chunks=1)
    h.infer(observation())
    with pytest.raises(SessionEnded):
        h.infer(observation())
    assert len(h.tools.payloads) == 1
    assert h.memory.db.execute("SELECT status FROM outcomes").fetchone()[0] == "timeout"


def test_fresh_receipt_with_old_source_stamp_is_stale():
    sensors = {k: dict(receive_age_s=0.01, source_age_s=0.02) for k in SENSOR_KEYS}
    sensors["cam_high"]["source_age_s"] = 3.0
    assert sensor_health({"sensors": sensors})["stale"] == ["cam_high"]
    assert sensor_health({})["status"] == "unknown"
    assert sensor_health({"sensors": {k: {"source_stamp_s": 3} for k in SENSOR_KEYS}})["status"] == "unknown"


def test_execution_publication_is_not_motion_acknowledgement():
    recorder = ExecutionEvidence(clock=lambda: 1.0)
    before = dict(qpos=np.zeros(14))
    recorder.record(np.ones(14), before, before, published=True)
    evidence = recorder.snapshot()
    assert evidence["published_steps"] == 1 and evidence["observed_joint_range"] == [0.0] * 14
    assert not evidence["publication_is_motion_ack"]
    recorder.reset()
    assert recorder.snapshot()["published_steps"] == 0


def test_gripper_adapter_matches_active_baseline_without_importing_its_server():
    source = Path("/home/agilex/agentic-openpi/logs/eai_auto_deploy_20261119/serve_eai_automatic_fast.py")
    if not source.exists():
        pytest.skip("Baseline source not present on this host")
    tree = ast.parse(source.read_text())
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "apply_eai_right_gripper_hotfix"
                or isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id.startswith("EAI_GRIPPER_HOTFIX_") for t in node.targets)]
    namespace = {"np": np}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(source), "exec"), namespace)
    rng = np.random.default_rng(4)
    for prompt, config in [('Construct the letters "EAI" using sticks', 'pi05_aloha_eai_all_cot_dropout'), ('other', 'other')]:
        actions = rng.uniform(-0.1, 0.1, (50, 14)).astype(np.float32)
        actions[:5, 13] = [0.0, 0.024, 0.050, 0.070, 0.090]
        reference, _ = namespace["apply_eai_right_gripper_hotfix"](actions, prompt, config)
        actual, _ = postprocess(actions, prompt, config)
        np.testing.assert_array_equal(actual, reference)
        np.testing.assert_array_equal(actual[:, :13], actions[:, :13])


def test_slow_main_reasoning_refreshes_before_action_inference(tmp_path, monkeypatch):
    from . import harness as module
    clock = [0.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])

    def slow_execute(context):
        clock[0] = 2.0
        return {"action": "execute"}

    h = Harness(Agent(steps(["traj"])[:-1] + [slow_execute]), Providers(), Memory(tmp_path),
                mode="shadow")
    assert h.infer(observation())["resample"] and not h.tools.payloads
    fresh = observation()
    assert h.infer(fresh)["actions"].shape == (50, 14)
    assert h.tools.payloads[0]["state"] is fresh["state"]


def test_actual_publication_window_flat_feedback_stops_without_main_call(tmp_path):
    obs = observation()
    recorder = ExecutionEvidence(clock=lambda: 1.0)
    for i in range(20):
        recorder.clock = lambda i=i: i / 30
        recorder.record(np.full(14, 0.1), {"qpos": np.zeros(14)}, {"qpos": np.zeros(14)}, published=True)
    obs["execution_evidence"] = recorder.snapshot()
    obs["execution_evidence"]["telemetry"] = {"sensors": {k: {"receive_age_s": 0.01, "source_age_s": 0.01} for k in SENSOR_KEYS}}
    h = Harness(Agent([]), Providers(), Memory(tmp_path), mode="live")
    with pytest.raises(SessionEnded, match="TRACKING_FEEDBACK_FAULT"):
        h.infer(obs)
    assert not h.agent.inputs and not h.tools.payloads


def test_invalid_start_does_not_erase_main_agent_task_memory(tmp_path):
    h = Harness(Agent([]), Providers(), Memory(tmp_path), mode="replay", fixed_modes=["traj"])
    h.ledger["E"] = {"evidence": "Previously confirmed"}
    with pytest.raises(ValueError):
        h.start("E", ["subtask"], observation(), letter="E")
    assert "E" in h.ledger and h.attempt is None


def test_live_missing_sensor_evidence_cannot_dispatch_actions(tmp_path):
    h = Harness(Agent([]), Providers(), Memory(tmp_path), mode="live")
    with pytest.raises(SessionEnded, match="freshness metadata"):
        h.infer(observation())
    assert not h.tools.payloads and not h.agent.inputs


def test_scene_changed_during_slow_reasoning_returns_to_main(tmp_path, monkeypatch):
    from . import harness as module
    clock = [0.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])

    def slow(context):
        clock[0] = 2.0
        return {"action": "execute"}

    agent = Agent(steps(["traj"])[:-1] + [slow, {"action": "finish", "reason": "Need scene review"}])
    h = Harness(agent, Providers(), Memory(tmp_path), mode="shadow")
    assert h.infer(observation())["resample"]
    changed = observation()
    # Outside the old EAI tabletop ROI: stale-plan guarding uses the full image.
    changed["foreact_image"][:4] = 255
    with pytest.raises(SessionEnded):
        h.infer(changed)
    assert not h.tools.payloads
    assert any(e.get("type") == "SCENE_CHANGED_DURING_REASONING" for e in agent.inputs[-1][1]["events"])


def test_live_final_confirmation_requires_release_and_settled_feedback(tmp_path, monkeypatch):
    from . import harness as module
    clock = [0.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    h = Harness(Agent([]), Providers(), Memory(tmp_path), mode="live")
    obs = observation()
    obs["execution_evidence"] = {"telemetry": {"sensors": {k: {"receive_age_s": 0.01, "source_age_s": 0.01} for k in SENSOR_KEYS}}}

    def request(frame):
        h.current_frame = frame
        return dict(observed_frame=frame, evidence="EAI visible", letters={k: k for k in "EAI"}, confirm=True)

    with pytest.raises(ValueError, match="open grippers"):
        h._confirm("task", request("1"), obs)
    obs["state"][[6, 13]] = 0.07
    assert not h._confirm("task", request("1"), obs)
    clock[0] = 0.1
    assert not h._confirm("task", request("2"), obs)
    clock[0] = 0.5
    obs["state"][0] = 0.02
    assert not h._confirm("task", request("3"), obs)
    clock[0] = 0.8
    assert h._confirm("task", request("4"), obs)
