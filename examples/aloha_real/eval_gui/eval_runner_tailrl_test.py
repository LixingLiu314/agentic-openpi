from __future__ import annotations

import json
import threading

import numpy as np
import pytest

from examples.aloha_real.eval_gui.eval_runner import EvalRunner
from examples.aloha_real.eval_gui.eval_runner import TailRLCollectionProtocolError
from examples.aloha_real.eval_gui.eval_runner import _accept_tailrl_policy_action
from examples.aloha_real.eval_gui.eval_runner import _build_observation_audit_reference
from examples.aloha_real.eval_gui.eval_runner import _tailrl_session_status
from examples.aloha_real.eval_gui.eval_runner import _validate_tailrl_server_metadata
from openpi.training.tailrl.collection import TAILRL_ACTION_LAYOUT
from openpi.training.tailrl.collection import JsonlCollectionLogger
from openpi.training.tailrl.collection import MockControllerAdapter
from openpi.training.tailrl.collection import TailRLCollectionSession
from openpi.training.tailrl.intervention import EndReason
from openpi.training.tailrl.observation_codec import LosslessObservationStore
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
        round_id="round-1",
        policy_version="policy-1",
        protocol_metadata={
            "tailrl_backend": "flow_sde",
            "policy_version": "policy-1",
            "preprocessing_version": "pre-v1",
            "action_normalization_id": "norm-v1",
            "sampler_version": "sampler-v1",
            **TAILRL_ACTION_LAYOUT,
        },
        clock=clock,
        wall_clock=lambda: 100.0,
        debounce_seconds=0.0,
    )
    session.start_attempt("group-a", "fixture-a", reset_confirmed=True)

    session.request_takeover(timestamp=clock.advance())
    controller.acknowledge_next(
        effective_at=clock.advance(),
        effective_command_seq=session.state_machine.next_command_id,
    )
    boundary_ref = (
        LosslessObservationStore(tmp_path / "boundary-observations")
        .write(
            {"images": {"cam_high": np.zeros((3, 2, 2), dtype=np.uint8)}, "state": np.zeros(14)},
            kind="autonomous_boundary_round-1/episode-0000",
            inference_index=0,
            identity=session.current_identity.log_context(),
        )
        .to_dict()
    )
    session.poll_controller(boundary_observation_provider=lambda: boundary_ref)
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


def test_runner_holds_commands_from_request_until_controller_confirmation(tmp_path):
    session = _active_session(tmp_path)
    controller = session.controller
    assert isinstance(controller, MockControllerAdapter)
    events = []
    runner = object.__new__(EvalRunner)
    runner._tailrl_session = session
    runner._tailrl_transition_hold_evt = threading.Event()
    runner._running = threading.Event()
    runner._running.set()
    runner._broker = None
    runner._on_event = lambda kind, payload: events.append((kind, payload))
    boundary_capture_count = 0

    def capture_boundary():
        nonlocal boundary_capture_count
        boundary_capture_count += 1
        return (
            LosslessObservationStore(tmp_path / "transition-boundary")
            .write(
                {"images": {"cam_high": np.zeros((3, 2, 2), dtype=np.uint8)}, "state": np.zeros(14)},
                kind="autonomous_boundary_round-1/episode-0000",
                inference_index=0,
                identity=session.current_identity.log_context(),
            )
            .to_dict()
        )

    runner._capture_autonomous_boundary_observation = capture_boundary
    runner._tailrl_pending_takeover_boundary_ref = None

    runner.request_tailrl_takeover()

    assert boundary_capture_count == 1
    assert runner._tailrl_transition_hold_evt.is_set()
    assert session.snapshot().state.value == "transition"
    assert session.state_machine.next_command_id == 0

    controller.acknowledge_next(
        effective_at=2.0,
        effective_command_seq=session.state_machine.next_command_id,
    )
    assert runner._poll_tailrl_controller()
    assert boundary_capture_count == 1
    assert runner._tailrl_pending_takeover_boundary_ref is None
    assert not runner._tailrl_transition_hold_evt.is_set()
    assert session.snapshot().state.value == "human"
    assert any(kind == "tailrl_status" for kind, _ in events)
    session.close()


def _valid_flow_trace(decision_id: str) -> dict:
    return {
        "decision_id": decision_id,
        "observation_timestamp": 1.0,
        "sampler_version": "sampler-v1",
        "preprocessing_version": "pre-v1",
        "action_normalization_id": "norm-v1",
        "noise_config": {},
        "predicted_action_chunk": [[0.0] * 14],
        "executed_action_mask": [[True] * 14],
        "backend_record": {
            "config": {},
            "chain_states": [],
            "step_index": [0],
            "time_grid": [1.0, 0.0],
            "time": [1.0],
            "next_time": [0.0],
            "dt": [-1.0],
            "noise_scale": [1.0],
            "transition_std": [1.0],
            "transition_mean": [0.0],
            "noise_method": "normal",
            "valid_action_mask": [[True] * 14],
            "old_logprob_per_action": [[0.0] * 14],
            "old_logprob": [0.0],
        },
        "transitions": [
            {
                "denoising_step": 0,
                "latent_before": [0.0],
                "latent_after": [0.0],
                "sampled_noise": [0.0],
                "old_logprob": 0.0,
            }
        ],
    }


def _active_session(tmp_path) -> TailRLCollectionSession:
    clock = _Clock()
    session = TailRLCollectionSession(
        broker=_Broker(),
        controller=MockControllerAdapter(),
        logger=JsonlCollectionLogger(tmp_path / "protocol.jsonl"),
        round_id="round-1",
        policy_version="policy-1",
        protocol_metadata={
            "tailrl_backend": "flow_sde",
            "policy_version": "policy-1",
            "preprocessing_version": "pre-v1",
            "action_normalization_id": "norm-v1",
            "sampler_version": "sampler-v1",
            **TAILRL_ACTION_LAYOUT,
        },
        clock=clock,
        wall_clock=lambda: 100.0,
        debounce_seconds=0.0,
    )
    session.start_attempt("group-a", "fixture-a", reset_confirmed=True)
    return session


def _artifact(tmp_path, *, inference_index: int = 0) -> dict:
    store = LosslessObservationStore(tmp_path / "observations")
    return store.write(
        {"images": {"base": np.zeros((2, 2, 3), dtype=np.uint8)}, "state": np.zeros(14)},
        kind="policy_inference",
        inference_index=inference_index,
        identity={
            "round_id": "round-1",
            "policy_version": "policy-1",
            "group_id": "group-a",
            "episode_id": "round-1/episode-0000",
            "initial_config_id": "fixture-a",
            "member_index": 0,
        },
    ).to_dict()


def _policy_result(
    tmp_path,
    *,
    chunk_index: int = 0,
    policy_version: str = "policy-1",
    inference_index: int = 0,
) -> dict:
    decision_id = "decision-1"
    return {
        "actions": np.zeros(14, dtype=np.float32),
        "action_chunk_broker": {"chunk_id": 3, "chunk_index": chunk_index, "generation": 0},
        "tailrl": {
            "backend": "flow_sde",
            "decision_id": decision_id,
            "policy_version": policy_version,
            "preprocessing_version": "pre-v1",
            "action_normalization_id": "norm-v1",
            "sampler_version": "sampler-v1",
            "observation_timestamp": 1.0,
            "network_action_shape": [50, 32],
            "maximum_executed_action_shape": [25, 14],
            "flow_sde_trace": _valid_flow_trace(decision_id),
        },
        "_tailrl_observation_ref": _artifact(tmp_path, inference_index=inference_index),
    }


def test_collection_rejects_ordinary_server_metadata() -> None:
    with pytest.raises(TailRLCollectionProtocolError, match="ordinary ODE"):
        _validate_tailrl_server_metadata({})
    with pytest.raises(TailRLCollectionProtocolError, match="policy_version"):
        _validate_tailrl_server_metadata({"tailrl_enabled": True, "tailrl_backend": "flow_sde", "policy_version": ""})
    metadata = {
        "tailrl_enabled": True,
        "tailrl_backend": "flow_sde",
        "policy_version": "policy-1",
        "preprocessing_version": "pre-v1",
        "action_normalization_id": "norm-v1",
        "sampler_version": "sampler-v1",
        **TAILRL_ACTION_LAYOUT,
    }
    assert _validate_tailrl_server_metadata(metadata) == {
        key: metadata[key] for key in metadata if key != "tailrl_enabled"
    }
    dynamic = {**metadata, "tailrl_max_executed_action_horizon": 7}
    assert _validate_tailrl_server_metadata(dynamic)["tailrl_max_executed_action_horizon"] == 7
    with pytest.raises(TailRLCollectionProtocolError, match=r"in \[1, 25\]"):
        _validate_tailrl_server_metadata({**metadata, "tailrl_max_executed_action_horizon": 26})


def test_full_trace_is_logged_once_and_control_steps_only_reference_it(tmp_path) -> None:
    session = _active_session(tmp_path)
    first = _policy_result(tmp_path)
    lean, observation_ref = _accept_tailrl_policy_action(session, first)
    session.record_step(
        observation_timestamp=1.1,
        command_timestamp=1.2,
        source="policy",
        raw_prediction=np.zeros(14),
        executed_command=np.zeros(14),
        action_conversion={"name": "test"},
        chunk_metadata=lean,
        observation_ref=observation_ref,
    )
    second = dict(first)
    second["action_chunk_broker"] = {"chunk_id": 3, "chunk_index": 1, "generation": 0}
    lean, observation_ref = _accept_tailrl_policy_action(session, second)
    session.record_step(
        observation_timestamp=1.3,
        command_timestamp=1.4,
        source="policy",
        raw_prediction=np.ones(14),
        executed_command=np.ones(14),
        action_conversion={"name": "test"},
        chunk_metadata=lean,
        observation_ref=observation_ref,
    )
    session.close()

    records = [json.loads(line) for line in (tmp_path / "protocol.jsonl").read_text().splitlines()]
    opened = next(record for record in records if record["record_type"] == "collection_opened")
    decisions = [record for record in records if record["record_type"] == "policy_decision"]
    steps = [record for record in records if record["record_type"] == "control_step"]
    cancellation = next(record for record in records if record["record_type"] == "policy_decision_cancelled")
    assert len(decisions) == 1
    assert opened["tailrl_protocol"]["sampler_version"] == "sampler-v1"
    assert "flow_sde_trace" in decisions[0]["tailrl"]
    assert [step["chunk_metadata"]["chunk_index"] for step in steps] == [0, 1]
    assert all("tailrl" not in step["chunk_metadata"] for step in steps)
    assert all(step["observation_ref"] == first["_tailrl_observation_ref"] for step in steps)
    assert cancellation["executed_prefix_length"] == 2
    assert cancellation["fully_cancelled"] is False


def test_missing_trace_and_mixed_policy_are_rejected_before_command_gate(tmp_path) -> None:
    session = _active_session(tmp_path)
    commands_sent: list[np.ndarray] = []
    missing = _policy_result(tmp_path)
    missing["tailrl"] = {**missing["tailrl"]}
    missing["tailrl"].pop("flow_sde_trace")
    with pytest.raises(TailRLCollectionProtocolError, match="flow_sde_trace"):
        _accept_tailrl_policy_action(session, missing)
    assert not commands_sent

    mixed = _policy_result(tmp_path, policy_version="policy-other", inference_index=1)
    with pytest.raises(TailRLCollectionProtocolError, match="does not match"):
        _accept_tailrl_policy_action(session, mixed)
    assert not commands_sent

    changed_sampler = _policy_result(tmp_path, inference_index=2)
    changed_trace = {
        **changed_sampler["tailrl"]["flow_sde_trace"],
        "sampler_version": "sampler-v2",
    }
    changed_sampler["tailrl"] = {
        **changed_sampler["tailrl"],
        "sampler_version": "sampler-v2",
        "flow_sde_trace": changed_trace,
    }
    with pytest.raises(TailRLCollectionProtocolError, match="locked server metadata"):
        _accept_tailrl_policy_action(session, changed_sampler)
    assert not commands_sent


def test_each_human_control_offset_gets_an_independent_lossless_payload(tmp_path) -> None:
    class _Handler:
        def build_obs(self, raw_obs, runtime):
            del runtime
            return {
                "images": {key: value.copy() for key, value in raw_obs["images"].items()},
                "state": raw_obs["qpos"].copy(),
                "prompt": "human correction context",
            }

    runner = object.__new__(EvalRunner)
    runner._tailrl_session = _active_session(tmp_path)
    runner._tailrl_observation_store = LosslessObservationStore(tmp_path / "human_observations")
    runner._handler_lock = threading.Lock()
    runner._handler = _Handler()
    runner._runtime = object()
    raw_obs = {
        "images": {"base": np.arange(12, dtype=np.uint8).reshape(2, 2, 3)},
        "qpos": np.arange(14, dtype=np.float32),
    }

    runner._step_count = 4
    first = runner._write_human_observation_artifact(raw_obs)
    runner._step_count = 5
    second = runner._write_human_observation_artifact(raw_obs)

    assert first["kind"].startswith("human_control_")
    assert first["inference_index"] == 4
    assert second["inference_index"] == 5
    assert first["npz_path"] != second["npz_path"]
    identity = runner._tailrl_session.current_identity.log_context()
    decoded = LosslessObservationStore.load_verified(second, expected_identity=identity)
    np.testing.assert_array_equal(decoded["images"]["base"], raw_obs["images"]["base"])
    np.testing.assert_array_equal(decoded["state"], raw_obs["qpos"])


def test_boundary_capture_uses_fresh_control_boundary_observation_and_stays_frozen(tmp_path) -> None:
    class _Handler:
        def build_obs(self, raw_obs, runtime):
            del runtime
            return {
                "images": {"cam_high": np.transpose(raw_obs["images"]["cam_high"], (2, 0, 1)).copy()},
                "state": raw_obs["qpos"].copy(),
                "prompt": "frozen boundary",
            }

    class _Env:
        def __init__(self, observation):
            self.observation = observation

        def get_observation(self):
            return {
                "images": {"cam_high": self.observation["images"]["cam_high"].copy()},
                "qpos": self.observation["qpos"].copy(),
            }

    frozen_image = np.arange(30, dtype=np.uint8).reshape(2, 5, 3)
    later_image = np.full((2, 5, 3), 255, dtype=np.uint8)
    frozen_obs = {"images": {"cam_high": frozen_image}, "qpos": np.arange(14, dtype=np.float32)}
    session = _active_session(tmp_path)
    controller = session.controller
    runner = object.__new__(EvalRunner)
    runner._tailrl_session = session
    runner._tailrl_observation_store = LosslessObservationStore(tmp_path / "boundary-artifacts")
    runner._handler_lock = threading.Lock()
    runner._handler = _Handler()
    runner._runtime = object()
    runner._env_lock = threading.Lock()
    runner._env = _Env(frozen_obs)
    runner._latest_obs = {"images": {"cam_high": later_image}, "qpos": np.full(14, 99)}
    runner._tailrl_boundary_preview_ref = None
    runner._tailrl_boundary_preview_image = None

    session.request_takeover(timestamp=1.1)
    controller.acknowledge_next(
        effective_at=1.2,
        effective_command_seq=session.state_machine.next_command_id,
    )
    session.poll_controller(boundary_observation_provider=runner._capture_autonomous_boundary_observation)
    frozen_ref = session.snapshot().autonomous_boundary_observation_ref
    assert frozen_ref is not None
    decoded = LosslessObservationStore.load_verified(
        frozen_ref,
        expected_identity=session.current_identity.log_context(),
    )
    np.testing.assert_array_equal(
        decoded["images"]["cam_high"],
        np.transpose(frozen_image, (2, 0, 1)),
    )
    np.testing.assert_array_equal(runner._tailrl_boundary_preview_image, frozen_image)

    # Changing both the environment and the GUI/live cache cannot mutate the
    # evidence later shown to the annotator.
    runner._env.observation = {
        "images": {"cam_high": later_image},
        "qpos": np.full(14, 77, dtype=np.float32),
    }
    runner._latest_obs = runner._env.get_observation()
    np.testing.assert_array_equal(runner._tailrl_boundary_preview_image, frozen_image)
    annotation = session.annotate_terminal(StagedProgress.PARTIALLY_INSERTED, timestamp=1.3)
    assert annotation.autonomous_boundary_observation_ref == frozen_ref
    session.close()

    records = [json.loads(line) for line in (tmp_path / "protocol.jsonl").read_text().splitlines()]
    boundary = next(record for record in records if record["record_type"] == "autonomous_boundary_sealed")
    annotated = next(record for record in records if record["record_type"] == "terminal_annotation")
    assert boundary["autonomous_boundary_observation_ref"] == frozen_ref
    assert annotated["annotation"]["autonomous_boundary_observation_ref"] == frozen_ref
    assert annotated["autonomous_boundary_observation_ref"] == frozen_ref
