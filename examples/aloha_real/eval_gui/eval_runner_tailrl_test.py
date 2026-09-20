from __future__ import annotations

import json

import numpy as np

from examples.aloha_real.eval_gui.eval_runner import EvalRunner
from examples.aloha_real.eval_gui.eval_runner import _build_observation_audit_reference
from examples.aloha_real.eval_gui.eval_runner import _tailrl_session_status
from openpi.training.tailrl.collection import JsonlCollectionLogger
from openpi.training.tailrl.collection import MockControllerAdapter
from openpi.training.tailrl.collection import TailRLCollectionSession
from openpi.training.tailrl.intervention import EndReason
from openpi.training.tailrl.reward import StagedProgress


class _Clock:
    def __init__(self) -> None:
        self.value = 1.0

    def __call__(self) -> float:
        return self.value

    def advance(self) -> float:
        self.value += 0.1
        return self.value


class _Broker:
    def __init__(self) -> None:
        self.generation = 0

    def cancel_pending(self) -> int:
        self.generation += 1
        return self.generation


def test_observation_audit_reference_keeps_state_but_not_camera_pixels(tmp_path):
    raw_obs = {
        "qpos": np.arange(14, dtype=np.float32),
        "qvel": np.arange(14, dtype=np.float32) / 10,
        "images": {
            "cam_high": np.zeros((480, 640, 3), dtype=np.uint8),
            "cam_left_wrist": np.ones((240, 320, 3), dtype=np.uint8),
        },
    }
    path = tmp_path / "episode_log.jsonl"

    reference = _build_observation_audit_reference(
        raw_obs,
        step=7,
        model_input_log_path=path,
        inference_index=2,
        model_state=np.arange(14, dtype=np.float32),
        video_frame_index=19,
    )

    assert reference["schema_version"] == "tailrl_observation_ref_v1"
    assert reference["sidecar"] == {
        "path": str(path),
        "artifact": "episode_log.jsonl",
        "record_type": "vla_input",
        "step": 7,
        "inference_index": 2,
    }
    assert reference["state"]["qpos"]["values"] == list(range(14))
    assert reference["state"]["model_state"]["shape"] == [14]
    assert reference["images"]["cam_high"] == {"shape": [480, 640, 3], "dtype": "uint8"}
    assert "values" not in reference["images"]["cam_high"]
    assert len(json.dumps(reference)) < 2_500


def test_first_human_boundary_can_be_scored_while_physical_episode_continues(tmp_path):
    clock = _Clock()
    controller = MockControllerAdapter(clock=clock)
    session = TailRLCollectionSession(
        broker=_Broker(),
        controller=controller,
        logger=JsonlCollectionLogger(tmp_path / "collection.jsonl"),
        clock=clock,
        wall_clock=lambda: 100.0,
        debounce_seconds=0.0,
    )
    session.start_attempt("fixture-a", reset_confirmed=True)

    session.request_takeover(timestamp=clock.advance())
    controller.acknowledge_next(
        effective_at=clock.advance(),
        effective_command_seq=session.state_machine.next_command_id,
    )
    session.poll_controller()
    status = _tailrl_session_status(session)
    intervention_id = status["intervention_id"]

    assert status["autonomous_boundary_sealed"]
    assert status["autonomous_boundary_reason"] == "first_human"
    assert status["terminal_annotation_pending"]
    assert status["physical_episode_active"]
    assert intervention_id is not None

    events = []
    runner = object.__new__(EvalRunner)
    runner._tailrl_session = session
    runner._on_event = lambda kind, payload: events.append((kind, payload))
    runner.request_tailrl_correction_review(
        intervention_id,
        valid=False,
        exclusion_reason="",
    )
    assert events[-1][0] == "error"
    assert _tailrl_session_status(session)["correction_valid"] is None

    runner.request_tailrl_correction_review(
        intervention_id,
        valid=False,
        exclusion_reason="operator collision",
    )
    reviewed = _tailrl_session_status(session)
    assert reviewed["correction_valid"] is False
    assert reviewed["correction_exclusion_reason"] == "operator collision"

    annotation = session.annotate_terminal(StagedProgress.FULLY_INSERTED, timestamp=clock.advance())
    assert annotation.physical_end_reason is None
    assert annotation.reward == 0.8
    assert not _tailrl_session_status(session)["terminal_annotation_pending"]

    session.end_attempt(EndReason.SUCCESS, timestamp=clock.advance())
    ended = _tailrl_session_status(session)
    assert ended["autonomous_boundary_reason"] == "first_human"
    assert ended["physical_end_reason"] == "success"
    assert not ended["physical_episode_active"]
    assert not ended["terminal_annotation_pending"]
    session.close()

    records = [json.loads(line) for line in (tmp_path / "collection.jsonl").read_text().splitlines()]
    annotations = [record for record in records if record["record_type"] == "terminal_annotation"]
    assert len(annotations) == 1
    assert annotations[0]["annotation"]["progress"] == "fully_inserted"
    end_record = next(record for record in records if record["record_type"] == "attempt_ended")
    assert end_record["assisted_success"] is True
    assert end_record["autonomous_success"] is False
