import ast
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from .agent import PLANNER
from .action_postprocess import postprocess
from .events import EventMonitor
from .execution import ExecutionEvidence, SENSOR_KEYS, sensor_health
from .harness import Harness, SessionEnded
from .memory import Memory
from .scene import SceneObserver
from .test_harness import Agent, Providers, observation, steps


class ClearScene:
    def __init__(self, candidate=False):
        self.candidate = candidate

    def observe(self, image, frame_id):
        return dict(frame_id=frame_id, visibility="clear", segments=[],
                    letters={k: dict(candidate=self.candidate, score=float(self.candidate), strokes={}) for k in "EAI"},
                    task_candidate=self.candidate, candidate_only=True)


def complete(context, confirm=False):
    return dict(action="complete", observed_frame=context["current_frame"], evidence="E strokes visible on table", confirm=confirm)


def finish(context, confirm=False):
    return dict(action="finish", outcome="succeeded", observed_frame=context["current_frame"],
                evidence="Three separate upright letters visible", letters={k: k + " visible" for k in "EAI"}, confirm=confirm)


def test_candidate_event_is_decided_by_main_not_automatically_committed(tmp_path):
    agent = Agent(steps(["traj"]) + [dict(action="execute")])
    h = Harness(agent, Providers(), Memory(tmp_path), mode="shadow", observer=ClearScene(True))
    h.infer(observation())
    h.infer(observation())
    assert not h.ledger and h.attempt
    assert h.memory.db.execute("SELECT COUNT(*) FROM outcomes").fetchone()[0] == 0
    assert any(e["type"] == "LETTER_COMPLETE_CANDIDATE" for e in agent.inputs[-1][1]["events"])
    assert all(prompt == PLANNER for prompt, _ in agent.inputs)


def test_main_letter_completion_needs_new_frame_and_no_intervening_action(tmp_path):
    agent = Agent(steps(["traj"]) + [complete, lambda c: complete(c, True), dict(action="finish", reason="test done")])
    h = Harness(agent, Providers(), Memory(tmp_path), mode="shadow", observer=ClearScene(), verify_every=1)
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
    h = Harness(Agent([finish, lambda c: finish(c, True)]), Providers(), Memory(tmp_path), mode="replay", observer=ClearScene())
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
    h = Harness(Agent(choices), Providers(), Memory(tmp_path), mode="replay", observer=ClearScene())
    h.infer(observation())
    assert len(h.tools.payloads) == 1 and "subtask" not in h.tools.payloads[0]
    assert h.memory.db.execute("SELECT status FROM outcomes").fetchone()[0] == "abandoned"


def test_action_budget_interrupts_without_claiming_semantic_failure(tmp_path):
    h = Harness(Agent(steps(["traj"]) + [dict(action="finish", reason="budget spent")]), Providers(), Memory(tmp_path),
                mode="replay", observer=ClearScene(), verify_every=1, max_chunks=1)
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


def test_no_progress_needs_recorded_publications_and_gripper_is_only_checkpoint():
    monitor = EventMonitor()
    obs = observation()
    events = []
    for i in range(8):
        scene = ClearScene().observe(None, str(i))
        scene["segments"] = [dict(id="s", center=[100, 150], length=80, angle=90, a=[100, 110], b=[100, 190])]
        events += monitor.update(obs, scene, observation=i + 1, attempt="a", hint_revision=1)
    assert not any(e["type"] == "NO_PROGRESS_CANDIDATE" for e in events)
    obs["state"][[6, 13]] = 0.07
    events = monitor.update(obs, scene, observation=10, attempt="a", hint_revision=1)
    assert all(not e["evidence"].get("placement_confirmed", False) for e in events)
    assert any(e["type"] == "RELEASE_CHECKPOINT" for e in events)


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


def letter_image(displace_bottom=False):
    image = np.full((480, 640, 3), 230, np.uint8)
    strokes = [((170, 120), (155, 210)), ((180, 120), (225, 120)), ((170, 165), (215, 165)),
               ((240, 210), (285, 210)) if displace_bottom else ((165, 210), (210, 210)),
               ((290, 120), (260, 210)), ((305, 120), (335, 210)), ((275, 180), (315, 180)), ((395, 120), (395, 210))]
    for a, b in strokes:
        cv2.line(image, a, b, (20, 20, 20), 9)
    return image


def test_geometry_distinguishes_misplaced_e_stroke_with_same_inventory():
    good = SceneObserver().observe(letter_image(), "good")
    bad = SceneObserver().observe(letter_image(True), "bad")
    assert good["letters"]["E"]["candidate"]
    assert not bad["letters"]["E"]["candidate"]
    assert good["candidate_only"] and bad["candidate_only"]


def test_slow_main_reasoning_refreshes_before_action_inference(tmp_path, monkeypatch):
    from . import harness as module
    clock = [0.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])

    def slow_execute(context):
        clock[0] = 2.0
        return {"action": "execute"}

    h = Harness(Agent(steps(["traj"])[:-1] + [slow_execute]), Providers(), Memory(tmp_path),
                mode="shadow", observer=ClearScene())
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
    h = Harness(Agent([]), Providers(), Memory(tmp_path), mode="live", observer=ClearScene())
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
    h = Harness(Agent([]), Providers(), Memory(tmp_path), mode="live", observer=ClearScene())
    with pytest.raises(SessionEnded, match="freshness metadata"):
        h.infer(observation())
    assert not h.tools.payloads and not h.agent.inputs


def test_recording_alignment_does_not_confuse_slow_judge_with_next_trial(tmp_path):
    from .offline_events import match_recording
    old = tmp_path / "eval_20261128_150254_log.jsonl"
    new = tmp_path / "eval_20261128_150647_log.jsonl"
    old.write_text(json.dumps({"step": 1828}) + "\n")
    new.write_text(json.dumps({"step": 2000}) + "\n")
    path, evidence = match_recording({"trial_index": 13, "timestamp": "2026-11-28 15:06:53", "step": 1828}, tmp_path)
    assert path == old and evidence["step_error"] == 0


def test_protected_stroke_change_is_a_candidate_and_occlusion_is_unknown():
    import copy
    monitor = EventMonitor()
    scene = ClearScene().observe(None, "before")
    scene["segments"] = [dict(id="line", center=[100, 150], length=80, angle=90)]
    scene["letters"]["E"]["strokes"] = {"spine": "line"}
    monitor.protect("E", copy.deepcopy(scene))
    scene["visibility"] = "uncertain"
    events = monitor.update(observation(), scene, observation=1, attempt="a", hint_revision=1, goal_letter="A")
    assert not any(e["type"] == "COMPLETED_STROKE_CHANGED" for e in events)
    scene["visibility"], scene["frame_id"] = "clear", "after"
    scene["segments"][0]["center"] = [140, 150]
    events = monitor.update(observation(), scene, observation=2, attempt="a", hint_revision=1, goal_letter="A")
    assert any(e["type"] == "COMPLETED_STROKE_CHANGED" and e["candidate_only"] for e in events)


def test_scene_changed_during_slow_reasoning_returns_to_main(tmp_path, monkeypatch):
    from . import harness as module
    clock = [0.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])

    def slow(context):
        clock[0] = 2.0
        return {"action": "execute"}

    agent = Agent(steps(["traj"])[:-1] + [slow, {"action": "finish", "reason": "Need scene review"}])
    h = Harness(agent, Providers(), Memory(tmp_path), mode="shadow", observer=ClearScene())
    assert h.infer(observation())["resample"]
    changed = observation()
    changed["foreact_image"][:] = 255
    with pytest.raises(SessionEnded):
        h.infer(changed)
    assert not h.tools.payloads
    assert any(e.get("type") == "SCENE_CHANGED_DURING_REASONING" for e in agent.inputs[-1][1]["events"])


def test_live_final_confirmation_requires_release_and_settled_feedback(tmp_path, monkeypatch):
    from . import harness as module
    clock = [0.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    h = Harness(Agent([]), Providers(), Memory(tmp_path), mode="live", observer=ClearScene())
    obs = observation()
    obs["execution_evidence"] = {"telemetry": {"sensors": {k: {"receive_age_s": 0.01, "source_age_s": 0.01} for k in SENSOR_KEYS}}}

    def request(frame):
        h.scene = ClearScene().observe(None, frame)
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
