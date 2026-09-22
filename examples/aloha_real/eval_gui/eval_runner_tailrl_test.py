from __future__ import annotations

import json
import queue
import sys
import threading
import types

import numpy as np
import pytest

from examples import aloha_real as _aloha_real
from examples.aloha_real.eval_gui import eval_runner as _eval_runner
from examples.aloha_real.eval_gui.eval_runner import EvalRunner
from examples.aloha_real.eval_gui.eval_runner import RunnerConfig
from examples.aloha_real.eval_gui.eval_runner import TailRLCollectionProtocolError
from examples.aloha_real.eval_gui.eval_runner import _accept_tailrl_policy_action
from examples.aloha_real.eval_gui.eval_runner import _action_conversion_with_capture_timing
from examples.aloha_real.eval_gui.eval_runner import _build_controller_adapter
from examples.aloha_real.eval_gui.eval_runner import _build_observation_audit_reference
from examples.aloha_real.eval_gui.eval_runner import _environment_command_topics
from examples.aloha_real.eval_gui.eval_runner import _saturate_policy_grippers_for_execution
from examples.aloha_real.eval_gui.eval_runner import _tailrl_session_status
from examples.aloha_real.eval_gui.eval_runner import _validate_capture_timing
from examples.aloha_real.eval_gui.eval_runner import _validate_tailrl_server_metadata
from openpi.training.tailrl.collection import TAILRL_ACTION_LAYOUT
from openpi.training.tailrl.collection import ControllerUnavailableError
from openpi.training.tailrl.collection import JsonlCollectionLogger
from openpi.training.tailrl.collection import MockControllerAdapter
from openpi.training.tailrl.collection import TailRLCollectionSession
from openpi.training.tailrl.collection import UnavailableControllerAdapter
from openpi.training.tailrl.collection import canonical_reset_config_hash
from openpi.training.tailrl.intervention import ControlState
from openpi.training.tailrl.intervention import EndReason
from openpi.training.tailrl.observation_codec import LosslessObservationStore
from openpi.training.tailrl.reward import StagedProgress
from openpi.training.tailrl.schema import ControlSource

_POLICY_SESSION = "tailrl_policy_source:runner-test"
_POLICY_ACK_SEMANTICS = "active_master_and_both_puppet_sdk_writes_returned_without_exception_not_physical_settle"


def _policy_ack(sequence: int, *, active_sides=("right",), action=None) -> dict:
    published = 1.0 + sequence * 0.1
    received = published + 0.01
    bridge = {
        "schema_version": "tailrl_policy_applied_v2",
        "policy_source_session": _POLICY_SESSION,
        "policy_source_sequence": sequence,
        "bridge_session_id": "a" * 32,
        "puppet_command_session_id": f"tailrl_bridge_command:{'a' * 32}",
        "puppet_command_sequence": sequence,
        "driver_boot_ids": {"left": "1" * 32, "right": "2" * 32},
        "driver_ack_receipt_monotonic": {"left": 10.0 + sequence, "right": 10.1 + sequence},
        "active_master_sides": list(active_sides),
        "master_jointctrl_returned": True,
        "applied_action": list(np.zeros(14) if action is None else action),
        "ack_semantics": _POLICY_ACK_SEMANTICS,
    }
    return {
        "schema_version": "piper_env_command_ack_v1",
        "source_session": _POLICY_SESSION,
        "source_sequence": sequence,
        "publish_monotonic_seconds": published,
        "ack_receipt_monotonic_seconds": received,
        "ack_semantics": _POLICY_ACK_SEMANTICS,
        "bridge": bridge,
    }


class _CapabilityAdapter:
    def __init__(
        self,
        *,
        executes_human_commands: bool = False,
        executes_transition_commands: bool = False,
        supports_policy_return: bool = False,
        waiting: bool = False,
        lifecycle: list[str] | None = None,
        with_hold: bool = True,
    ) -> None:
        self.executes_human_commands = executes_human_commands
        self.executes_transition_commands = executes_transition_commands
        self.supports_policy_return = supports_policy_return
        self.waiting_for_operator_confirmation = waiting
        self.lifecycle = lifecycle if lifecycle is not None else []
        self.with_hold = with_hold
        self.confirmations = 0

    @property
    def available(self) -> bool:
        return True

    @property
    def status(self) -> str:
        return "test-controller"

    def connect(self) -> None:
        self.lifecycle.append("adapter_connect")

    def close(self) -> None:
        self.lifecycle.append("adapter_close")

    def request_state_change(self, request) -> None:
        del request

    def poll_confirmation(self):
        return None

    def confirmation_applied(self, confirmation):
        return confirmation

    def read_human_command(self, observation):
        del observation
        raise AssertionError("not used")

    def confirm_master_is_light(self) -> None:
        self.confirmations += 1

    def hold(self, reason: str) -> None:
        if not self.with_hold:
            raise AssertionError("hold should be treated as unavailable")
        self.lifecycle.append(f"hold:{reason}")


def _capture_timing(
    *,
    snapshot: float = 100.0,
    receipt_offsets: tuple[float, ...] = (0.01, 0.02, 0.03, 0.04, 0.05),
) -> dict[str, object]:
    names = (
        "cam_high",
        "cam_left_wrist",
        "cam_right_wrist",
        "puppet_left_js",
        "puppet_right_js",
    )
    receipts = [snapshot - offset for offset in receipt_offsets]
    return {
        "schema_version": "piper_capture_timing_v1",
        "bundle_semantics": "latest_sample_bundle_not_hardware_synchronized",
        "snapshot_monotonic_seconds": snapshot,
        "sources": {
            name: {
                "receipt_monotonic_seconds": receipt,
                "ros_header_stamp_seconds": None if index == 0 else 1_700_000_000.0 + index,
                "age_seconds": snapshot - receipt,
            }
            for index, (name, receipt) in enumerate(zip(names, receipts, strict=True))
        },
        "max_receipt_skew_seconds": max(receipts) - min(receipts),
    }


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

    def reset(self) -> None:
        self.generation += 1


class _ObservedBoundaryLock:
    """Lock exposing when a second thread is definitely waiting to enter."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.contender_waiting = threading.Event()

    def __enter__(self):
        if self._lock.locked():
            self.contender_waiting.set()
        self._lock.acquire()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        del exc_type, exc, traceback
        self._lock.release()


class _CommandBoundarySession:
    def __init__(self, ordering: list[str]) -> None:
        self.ordering = ordering
        self.records: list[dict] = []
        self.cancel_reasons: list[str] = []
        self.state = ControlState.POLICY
        self.attempt_active = True

    def snapshot(self):
        return types.SimpleNamespace(state=self.state, attempt_active=self.attempt_active)

    def record_step(self, **kwargs) -> None:
        self.ordering.append("record")
        self.records.append(kwargs)

    def request_takeover(self, *, boundary_observation_provider):
        boundary_observation_provider()
        self.ordering.append("request")
        self.state = ControlState.TRANSITION
        return types.SimpleNamespace(request_id="request-1")

    def cancel_active_policy_decision(self, *, reason: str) -> None:
        self.cancel_reasons.append(reason)

    def close(self) -> None:
        self.ordering.append("session_close")


class _CommandBoundaryEnv:
    def __init__(
        self,
        ordering: list[str],
        *,
        entered_step: threading.Event | None = None,
        release_step: threading.Event | None = None,
    ) -> None:
        self.ordering = ordering
        self.entered_step = entered_step
        self.release_step = release_step
        self.actions: list[np.ndarray] = []
        self.policy_seeds: list[np.ndarray] = []
        self.resets = 0
        self.last_command_ack_metadata = None
        self._policy_sequence = 0

    def step(self, action) -> None:
        self.ordering.append("publish")
        self.actions.append(np.asarray(action).copy())
        if self.entered_step is not None:
            self.entered_step.set()
        if self.release_step is not None and not self.release_step.wait(timeout=2.0):
            raise AssertionError("test did not release the blocked command")
        self._policy_sequence += 1
        self.last_command_ack_metadata = _policy_ack(self._policy_sequence, action=action)

    def reset(self) -> None:
        self.resets += 1

    def get_observation(self):
        return {"qpos": np.zeros(14, dtype=np.float64), "images": {}}

    def publish_policy_seed(self, action):
        self.policy_seeds.append(np.asarray(action).copy())
        self._policy_sequence += 1
        return types.SimpleNamespace(
            source_session=_POLICY_SESSION,
            sequence=self._policy_sequence,
            publish_monotonic_seconds=1.0 + self._policy_sequence * 0.1,
        )

    def close(self) -> None:
        self.ordering.append("env_close")


class _PiperLifecycleAdapter:
    executes_human_commands = True
    supports_policy_return = False

    def __init__(self, *, readiness_error: str | None = None, pause_error: str | None = None) -> None:
        self.phase = "policy"
        self.readiness_error = readiness_error
        self.pause_error = pause_error
        self.lifecycle: list[str] = []

    @property
    def available(self) -> bool:
        return self.readiness_error is None and self.phase in ("policy", "policy_paused")

    @property
    def status(self) -> str:
        return f"phase={self.phase}"

    def assert_policy_ready(self) -> None:
        self.lifecycle.append("assert_policy_ready")
        if self.readiness_error is not None:
            raise RuntimeError(self.readiness_error)
        if self.phase != "policy":
            raise RuntimeError(f"not POLICY-ready: {self.phase}")

    def pause_policy(self, reason: str) -> None:
        self.assert_policy_ready()
        if self.pause_error is not None:
            raise RuntimeError(self.pause_error)
        self.lifecycle.append(f"pause:{reason}")
        self.phase = "policy_paused"

    def assert_policy_paused(self) -> None:
        self.lifecycle.append("assert_policy_paused")
        if self.phase != "policy_paused":
            raise RuntimeError(f"not POLICY-paused: {self.phase}")

    def resume_policy(self, *, expected_source_session: str, expected_source_sequence: int) -> None:
        self.assert_policy_paused()
        self.lifecycle.append(f"resume_policy:{expected_source_session}:{expected_source_sequence}")
        self.phase = "policy"

    def hold(self, reason: str) -> None:
        self.lifecycle.append(f"hold:{reason}")
        self.phase = "fault"

    def close(self) -> None:
        self.lifecycle.append("adapter_close")


def _command_boundary_runner(
    session: _CommandBoundarySession,
    env: _CommandBoundaryEnv,
    *,
    boundary_lock=None,
) -> EvalRunner:
    runner = object.__new__(EvalRunner)
    runner._cfg = RunnerConfig(tailrl_collection=False)
    runner._command_boundary_lock = boundary_lock or threading.RLock()
    runner._env_lock = threading.Lock()
    runner._env = env
    runner._tailrl_session = session
    runner._controller_adapter = _CapabilityAdapter()
    runner._controller_held = False
    runner._piper_policy_paused = False
    runner._tailrl_transition_hold_evt = threading.Event()
    runner._stop_evt = threading.Event()
    runner._running = threading.Event()
    runner._running.set()
    runner._manual_control_evt = threading.Event()
    runner._reset_evt = threading.Event()
    runner._tailrl_requests = queue.Queue()
    runner._broker = _Broker()
    runner._runtime = types.SimpleNamespace(wake_subtask_waiters=lambda: None)
    runner._tailrl_pending_takeover_boundary_ref = None
    runner._poll_tailrl_controller = lambda: False
    runner._emit_gripper_status = lambda action: None
    runner._emit_tailrl_status = lambda message: None
    runner._on_event = lambda kind, payload: None
    runner._capture_autonomous_boundary_observation = lambda: session.ordering.append("freeze") or {"frozen": True}
    return runner


def _commit_test_policy_action(runner: EvalRunner) -> np.ndarray | None:
    action = np.zeros(14, dtype=np.float32)
    return runner._commit_control_step(  # noqa: SLF001 - exact safety boundary under test
        source=ControlSource.POLICY,
        action=action,
        observation_timestamp=1.0,
        raw_prediction=action.copy(),
        action_conversion={"name": "test"},
        chunk_metadata={"chunk_id": 1},
        observation_ref={"artifact": "test"},
    )


def test_policy_gripper_saturation_preserves_proposal_trace_and_all_joints() -> None:
    raw_prediction = np.array(
        [0.11, -0.22, 0.33, -0.44, 0.55, -0.66, -0.004, -0.77, 0.88, -0.99, 1.1, -1.21, 1.32, 0.112],
        dtype=np.float64,
    )
    proposal_before = raw_prediction.copy()
    flow_trace = {"old_logprob": [-4.2], "predicted_action_chunk": [[0.25] * 32]}
    trace_before = json.dumps(flow_trace, sort_keys=True)

    executable, saturation = _saturate_policy_grippers_for_execution(raw_prediction.astype(np.float32))

    np.testing.assert_array_equal(raw_prediction, proposal_before)
    assert json.dumps(flow_trace, sort_keys=True) == trace_before
    assert executable.dtype == np.float64
    joint_indices = [*range(6), *range(7, 13)]
    np.testing.assert_array_equal(executable[joint_indices], proposal_before.astype(np.float32)[joint_indices])
    assert executable[[6, 13]].tolist() == [0.0, 0.1]
    assert saturation == {
        "schema_version": "piper_gripper_saturation_v1",
        "indices": [6, 13],
        "units": "m",
        "minimum_m": 0.0,
        "maximum_m": 0.1,
        "input_gripper_m": pytest.approx([float(np.float32(-0.004)), float(np.float32(0.112))]),
        "output_gripper_m": [0.0, 0.1],
        "clipped": [True, True],
    }
    json.dumps(saturation, allow_nan=False)


def test_policy_gripper_saturation_keeps_in_range_values_and_canonicalizes_float32_max() -> None:
    action = np.zeros(14, dtype=np.float32)
    action[6] = np.float32(0.0595)
    action[13] = np.float32(0.1)

    executable, saturation = _saturate_policy_grippers_for_execution(action)

    assert executable[6] == float(action[6])
    assert executable[13] == 0.1
    assert executable[13] <= 0.1
    assert saturation["clipped"] == [False, True]
    with pytest.raises(TailRLCollectionProtocolError, match="finite"):
        invalid = action.copy()
        invalid[13] = np.nan
        _saturate_policy_grippers_for_execution(invalid)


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
    _activate_audited_session(session, clock)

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
            inference_index=session.state_machine.next_command_id,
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
    runner._command_boundary_lock = threading.RLock()
    runner._piper_policy_paused = False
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
    runner._command_boundary_lock = threading.RLock()
    runner._piper_policy_paused = False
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
                inference_index=session.state_machine.next_command_id,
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
    assert session.state_machine.next_command_id == 1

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


def test_takeover_waits_for_publish_and_durable_record_at_shared_command_boundary() -> None:
    ordering: list[str] = []
    entered_step = threading.Event()
    release_step = threading.Event()
    boundary_lock = _ObservedBoundaryLock()
    session = _CommandBoundarySession(ordering)
    env = _CommandBoundaryEnv(
        ordering,
        entered_step=entered_step,
        release_step=release_step,
    )
    runner = _command_boundary_runner(session, env, boundary_lock=boundary_lock)
    command_result: list[np.ndarray | None] = []
    command_error: list[BaseException] = []

    def _command() -> None:
        try:
            command_result.append(_commit_test_policy_action(runner))
        except BaseException as exc:  # pragma: no cover - surfaced by assertion below
            command_error.append(exc)

    command_thread = threading.Thread(target=_command, name="command-thread")
    takeover_thread = threading.Thread(target=runner.request_tailrl_takeover, name="takeover-thread")
    command_thread.start()
    assert entered_step.wait(timeout=1.0)
    takeover_thread.start()
    assert boundary_lock.contender_waiting.wait(timeout=1.0)

    # The request has reached the exact mutex while env.step is in progress,
    # but it cannot freeze a boundary until that command is durably recorded.
    assert ordering == ["publish"]
    assert not runner._tailrl_transition_hold_evt.is_set()
    release_step.set()
    command_thread.join(timeout=1.0)
    takeover_thread.join(timeout=1.0)

    assert not command_thread.is_alive()
    assert not takeover_thread.is_alive()
    assert command_error == []
    assert command_result[0] is not None
    assert ordering == ["publish", "record", "freeze", "request"]
    assert len(env.actions) == 1
    assert len(session.records) == 1
    assert runner._tailrl_transition_hold_evt.is_set()


def test_takeover_winning_command_boundary_prevents_policy_publish_and_record() -> None:
    ordering: list[str] = []
    session = _CommandBoundarySession(ordering)
    env = _CommandBoundaryEnv(ordering)
    runner = _command_boundary_runner(session, env)

    runner.request_tailrl_takeover()
    result = _commit_test_policy_action(runner)

    assert result is None
    assert ordering == ["freeze", "request"]
    assert env.actions == []
    assert session.records == []


def test_end_requested_while_inference_is_blocked_discards_late_policy_proposal() -> None:
    ordering: list[str] = []
    inference_started = threading.Event()
    release_inference = threading.Event()
    session = _CommandBoundarySession(ordering)
    env = _CommandBoundaryEnv(ordering)
    runner = _command_boundary_runner(session, env)
    late_results: list[np.ndarray | None] = []

    def _blocked_inference() -> None:
        inference_started.set()
        assert release_inference.wait(timeout=2.0)
        late_results.append(_commit_test_policy_action(runner))

    inference_thread = threading.Thread(target=_blocked_inference, name="blocked-inference")
    inference_thread.start()
    assert inference_started.wait(timeout=1.0)
    runner.request_tailrl_end(EndReason.SUCCESS)
    release_inference.set()
    inference_thread.join(timeout=1.0)

    assert not inference_thread.is_alive()
    assert late_results == [None]
    assert env.actions == []
    assert session.records == []
    assert runner._tailrl_requests.get_nowait() == ("end", {"reason": EndReason.SUCCESS})


def test_reset_requested_while_inference_is_blocked_discards_late_policy_proposal() -> None:
    ordering: list[str] = []
    inference_started = threading.Event()
    release_inference = threading.Event()
    session = _CommandBoundarySession(ordering)
    env = _CommandBoundaryEnv(ordering)
    runner = _command_boundary_runner(session, env)
    late_results: list[np.ndarray | None] = []

    def _blocked_inference() -> None:
        inference_started.set()
        assert release_inference.wait(timeout=2.0)
        late_results.append(_commit_test_policy_action(runner))

    inference_thread = threading.Thread(target=_blocked_inference, name="blocked-reset-inference")
    runner._thread = inference_thread
    inference_thread.start()
    assert inference_started.wait(timeout=1.0)
    runner.request_reset()
    release_inference.set()
    inference_thread.join(timeout=1.0)

    assert not inference_thread.is_alive()
    assert late_results == [None]
    assert runner._reset_evt.is_set()
    assert env.actions == []
    assert env.resets == 0
    assert session.records == []


def test_piper_policy_pause_and_resume_use_unlogged_current_pose_seed() -> None:
    ordering: list[str] = []
    session = _CommandBoundarySession(ordering)
    env = _CommandBoundaryEnv(ordering)
    adapter = _PiperLifecycleAdapter()
    runner = _command_boundary_runner(session, env)
    runner._cfg = RunnerConfig(tailrl_collection=True, tailrl_controller_backend="piper_bridge")
    runner._controller_adapter = adapter

    assert runner.pause()
    assert runner._piper_policy_paused
    assert not runner._running.is_set()
    assert adapter.phase == "policy_paused"
    assert not any(item.startswith("hold:") for item in adapter.lifecycle)

    assert runner.resume()
    assert not runner._piper_policy_paused
    assert runner._running.is_set()
    assert adapter.phase == "policy"
    assert len(env.policy_seeds) == 1
    np.testing.assert_array_equal(env.policy_seeds[0], np.zeros(14))
    assert env.actions == []
    assert session.records == []
    assert adapter.lifecycle == [
        "assert_policy_ready",
        "pause:operator paused during POLICY control",
        "assert_policy_paused",
        "assert_policy_paused",
        f"resume_policy:{_POLICY_SESSION}:1",
        "assert_policy_ready",
    ]


@pytest.mark.parametrize("seed_mode", ["missing", "none"])
def test_piper_resume_requires_exact_seed_token(seed_mode: str) -> None:
    ordering: list[str] = []
    session = _CommandBoundarySession(ordering)

    class _SeedEnv:
        def get_observation(self):
            return {"qpos": np.zeros(14), "images": {}}

        if seed_mode == "none":

            def publish_policy_seed(self, action):
                del action
                return None

    adapter = _PiperLifecycleAdapter()
    adapter.phase = "policy_paused"
    runner = _command_boundary_runner(session, _SeedEnv())
    runner._cfg = RunnerConfig(tailrl_collection=True, tailrl_controller_backend="piper_bridge")
    runner._controller_adapter = adapter
    runner._piper_policy_paused = True

    assert not runner._resume_piper_policy_with_current_pose("test invalid seed")
    assert runner._controller_held
    assert adapter.phase == "fault"
    assert any(item.startswith("hold:POLICY resume failed") for item in adapter.lifecycle)


def test_piper_policy_end_is_recoverable_pause_not_irreversible_hold() -> None:
    ordering: list[str] = []
    session = _CommandBoundarySession(ordering)
    env = _CommandBoundaryEnv(ordering)
    adapter = _PiperLifecycleAdapter()
    runner = _command_boundary_runner(session, env)
    runner._cfg = RunnerConfig(tailrl_collection=True, tailrl_controller_backend="piper_bridge")
    runner._controller_adapter = adapter

    runner.request_tailrl_end(EndReason.FAILURE)

    assert runner._piper_policy_paused
    assert adapter.phase == "policy_paused"
    assert not any(item.startswith("hold:") for item in adapter.lifecycle)
    assert runner._tailrl_requests.get_nowait() == ("end", {"reason": EndReason.FAILURE})
    assert env.actions == []
    assert session.records == []


@pytest.mark.parametrize("readiness_error", ["bridge disconnected", "bridge phase=fault"])
def test_piper_final_policy_gate_rejects_disconnect_or_fault_without_publish_or_record(readiness_error: str) -> None:
    ordering: list[str] = []
    session = _CommandBoundarySession(ordering)
    env = _CommandBoundaryEnv(ordering)
    adapter = _PiperLifecycleAdapter(readiness_error=readiness_error)
    runner = _command_boundary_runner(session, env)
    runner._cfg = RunnerConfig(tailrl_collection=True, tailrl_controller_backend="piper_bridge")
    runner._controller_adapter = adapter

    with pytest.raises(_eval_runner._TailRLControllerSafetyError, match=readiness_error):  # noqa: SLF001
        _commit_test_policy_action(runner)

    assert runner._controller_held
    assert not runner._running.is_set()
    assert runner._tailrl_transition_hold_evt.is_set()
    assert env.actions == []
    assert session.records == []
    assert any(item.startswith("hold:Piper POLICY readiness failed") for item in adapter.lifecycle)


def test_piper_policy_record_persists_exact_apply_ack() -> None:
    ordering: list[str] = []
    session = _CommandBoundarySession(ordering)
    env = _CommandBoundaryEnv(ordering)
    runner = _command_boundary_runner(session, env)
    runner._cfg = RunnerConfig(tailrl_collection=True, tailrl_controller_backend="piper_bridge")
    runner._controller_adapter = _PiperLifecycleAdapter()

    result = _commit_test_policy_action(runner)

    assert result is not None
    assert ordering == ["publish", "record"]
    record = session.records[0]
    ack = record["action_conversion"]["policy_apply_ack"]
    assert ack["source_session"] == _POLICY_SESSION
    assert ack["source_sequence"] == 1
    assert ack["bridge"]["active_master_sides"] == ["right"]
    assert record["command_timestamp"] == ack["ack_receipt_monotonic_seconds"]


@pytest.mark.parametrize("pause_error", [None, "no successfully applied command"])
def test_policy_step_ack_failure_pauses_or_irreversibly_holds_before_return(pause_error: str | None) -> None:
    ordering: list[str] = []
    session = _CommandBoundarySession(ordering)

    class _FailingEnv(_CommandBoundaryEnv):
        def step(self, action) -> None:
            self.ordering.append("publish")
            self.actions.append(np.asarray(action).copy())
            raise RuntimeError("exact ACK timed out")

    env = _FailingEnv(ordering)
    adapter = _PiperLifecycleAdapter(pause_error=pause_error)
    runner = _command_boundary_runner(session, env)
    runner._cfg = RunnerConfig(tailrl_collection=True, tailrl_controller_backend="piper_bridge")
    runner._controller_adapter = adapter

    with pytest.raises(RuntimeError, match="exact ACK timed out"):
        _commit_test_policy_action(runner)

    assert not runner._running.is_set()
    assert session.records == []
    assert len(env.actions) == 1
    assert _commit_test_policy_action(runner) is None
    assert len(env.actions) == 1
    if pause_error is None:
        assert runner._piper_policy_paused
        assert adapter.phase == "policy_paused"
    else:
        assert runner._controller_held
        assert adapter.phase == "fault"


def test_policy_record_failure_pauses_after_exact_apply_ack() -> None:
    ordering: list[str] = []

    class _FailingRecordSession(_CommandBoundarySession):
        def record_step(self, **kwargs) -> None:
            del kwargs
            self.ordering.append("record_failed")
            raise OSError("disk full")

    session = _FailingRecordSession(ordering)
    env = _CommandBoundaryEnv(ordering)
    adapter = _PiperLifecycleAdapter()
    runner = _command_boundary_runner(session, env)
    runner._cfg = RunnerConfig(tailrl_collection=True, tailrl_controller_backend="piper_bridge")
    runner._controller_adapter = adapter

    with pytest.raises(OSError, match="disk full"):
        _commit_test_policy_action(runner)

    assert ordering == ["publish", "record_failed"]
    assert adapter.phase == "policy_paused"
    assert runner._piper_policy_paused
    assert not runner._running.is_set()


def test_external_human_record_uses_real_hardware_ack_timestamp() -> None:
    ordering: list[str] = []
    session = _CommandBoundarySession(ordering)
    session.state = ControlState.HUMAN
    env = _CommandBoundaryEnv(ordering)
    adapter = _CapabilityAdapter(executes_human_commands=True)
    runner = _command_boundary_runner(session, env)
    runner._controller_adapter = adapter
    action = np.zeros(14, dtype=np.float64)

    result = runner._commit_control_step(
        source=ControlSource.HUMAN,
        action=action,
        observation_timestamp=1.0,
        raw_prediction=None,
        action_conversion={"name": "human", "controller_command_timestamp": 1.25},
        chunk_metadata=None,
        observation_ref={"artifact": "human"},
    )

    assert result is not None
    assert session.records[0]["command_timestamp"] == pytest.approx(1.25)
    assert env.actions == []


def test_human_command_alignment_timeout_holds_and_records_nothing() -> None:
    ordering: list[str] = []

    class _HumanSession(_CommandBoundarySession):
        def read_human_command(self, observation):
            del observation
            raise ControllerUnavailableError("timed out waiting for post-observation command")

    session = _HumanSession(ordering)
    session.state = ControlState.HUMAN
    adapter = _CapabilityAdapter(executes_human_commands=True)
    runner = _command_boundary_runner(session, _CommandBoundaryEnv(ordering))
    runner._cfg = RunnerConfig(tailrl_collection=True, tailrl_controller_backend="piper_bridge")
    runner._controller_adapter = adapter

    with pytest.raises(ControllerUnavailableError, match="post-observation"):
        runner._read_human_command_for_observation(
            {"capture_timing": {"snapshot_monotonic_seconds": 1.0}},
            1.0,
        )

    assert session.records == []
    assert not runner._running.is_set()
    assert runner._controller_held
    assert adapter.lifecycle == ["hold:HUMAN command/observation alignment failed"]


def test_external_human_pre_observation_timestamp_is_rejected_and_held() -> None:
    ordering: list[str] = []
    session = _CommandBoundarySession(ordering)
    session.state = ControlState.HUMAN
    adapter = _CapabilityAdapter(executes_human_commands=True)
    runner = _command_boundary_runner(session, _CommandBoundaryEnv(ordering))
    runner._controller_adapter = adapter

    with pytest.raises(TailRLCollectionProtocolError, match="predates"):
        runner._commit_control_step(
            source=ControlSource.HUMAN,
            action=np.zeros(14),
            observation_timestamp=2.0,
            raw_prediction=None,
            action_conversion={"controller_command_timestamp": 1.9},
            chunk_metadata=None,
            observation_ref={"artifact": "human"},
        )

    assert session.records == []
    assert runner._controller_held


def test_stop_pauses_piper_policy_before_waiting_for_worker() -> None:
    lifecycle: list[str] = []

    class _Runtime:
        def wake_subtask_waiters(self) -> None:
            lifecycle.append("wake")

        def clear(self) -> None:
            lifecycle.append("runtime_clear")

    class _Handler:
        name = "test"

        def reset(self) -> None:
            lifecycle.append("handler_reset")

    class _Worker:
        def __init__(self, adapter: _PiperLifecycleAdapter) -> None:
            self._alive = True
            self._adapter = adapter

        def is_alive(self) -> bool:
            return self._alive

        def join(self, timeout: float) -> None:
            assert timeout == 5.0
            assert self._adapter.phase == "policy_paused"
            lifecycle.append("join_after_pause")
            self._alive = False

    adapter = _PiperLifecycleAdapter()
    runner = EvalRunner(
        RunnerConfig(tailrl_collection=True, tailrl_controller_backend="piper_bridge"),
        _Runtime(),
        _Handler(),
        controller_adapter=adapter,
    )
    session_ordering: list[str] = []
    runner._tailrl_session = _CommandBoundarySession(session_ordering)
    runner._env = _CommandBoundaryEnv(session_ordering)
    runner._broker = _Broker()
    runner._thread = _Worker(adapter)
    runner._emit_tailrl_status = lambda message: None
    runner._controller_connect_attempted = True
    runner._controller_connected = True
    runner._running.set()
    runner._reset_evt.set()
    runner._tailrl_requests.put(("end", {"reason": EndReason.FAILURE}))

    runner.stop()

    pause_index = next(index for index, item in enumerate(adapter.lifecycle) if item.startswith("pause:runner stopped"))
    assert pause_index < adapter.lifecycle.index("adapter_close")
    assert lifecycle[0] == "wake"
    assert "join_after_pause" in lifecycle
    assert runner._thread is None
    assert not runner._reset_evt.is_set()
    assert runner._tailrl_requests.empty()


def test_debug_gripper_is_rejected_for_any_tailrl_session_without_reset_or_step() -> None:
    ordering: list[str] = []
    session = _CommandBoundarySession(ordering)
    env = _CommandBoundaryEnv(ordering)
    runner = _command_boundary_runner(session, env)
    events: list[tuple[str, dict]] = []
    runner._on_event = lambda kind, payload: events.append((kind, payload))

    runner.request_debug_gripper(0.05)

    assert env.resets == 0
    assert env.actions == []
    assert any("disabled for every TailRL" in payload["msg"] for kind, payload in events if kind == "error")


def test_debug_gripper_remains_available_in_ordinary_eval() -> None:
    completed = threading.Event()

    class _Runtime:
        def wake_subtask_waiters(self) -> None:
            pass

    class _Handler:
        name = "test"

        def reset(self) -> None:
            pass

    class _Env:
        def __init__(self) -> None:
            self.resets = 0
            self.actions: list[np.ndarray] = []

        def reset(self):
            self.resets += 1
            return types.SimpleNamespace(observation={"qpos": np.zeros(14), "images": {}})

        def get_observation(self):
            return {"qpos": np.zeros(14), "images": {}}

        def step(self, action):
            self.actions.append(np.asarray(action).copy())
            completed.set()
            return types.SimpleNamespace(observation=self.get_observation())

    env = _Env()
    runner = EvalRunner(RunnerConfig(), _Runtime(), _Handler())
    runner._env = env
    runner._emit_gripper_status = lambda action: None

    runner.request_debug_gripper(0.05)
    assert completed.wait(timeout=1.0)

    assert env.resets == 1
    assert len(env.actions) == 1
    assert env.actions[0][6] == pytest.approx(0.05)
    assert env.actions[0][13] == pytest.approx(0.05)


def test_controller_factory_is_opt_in_and_piper_uses_independent_policy_topics():
    assert RunnerConfig().gripper_open == pytest.approx(0.1)
    assert RunnerConfig().tailrl_piper_connect_timeout == pytest.approx(15.0)
    disabled = RunnerConfig(
        tailrl_collection=False,
        tailrl_controller_backend="piper_bridge",
        dry_run=True,
    )
    adapter = _build_controller_adapter(disabled)
    assert isinstance(adapter, UnavailableControllerAdapter)
    assert _environment_command_topics(disabled) == ("/master/joint_left", "/master/joint_right")

    enabled_dry_run = RunnerConfig(
        tailrl_collection=True,
        tailrl_controller_backend="piper_bridge",
        dry_run=True,
    )
    with pytest.raises(ValueError, match="forbidden with dry_run"):
        _build_controller_adapter(enabled_dry_run)

    enabled = RunnerConfig(
        tailrl_collection=True,
        tailrl_controller_backend="piper_bridge",
    )
    adapter = _build_controller_adapter(enabled)
    assert type(adapter).__name__ == "PiperBridgeControllerAdapter"
    assert adapter.executes_human_commands
    assert not adapter.supports_policy_return
    assert _environment_command_topics(enabled) == (
        "/tailrl/policy_target_left",
        "/tailrl/policy_target_right",
    )


def test_ordinary_eval_does_not_require_capture_timing_or_change_wire_payload() -> None:
    expected_payload = {"state": np.zeros(14, dtype=np.float32), "images": {}, "prompt": "ordinary"}

    class _Handler:
        def build_obs(self, raw_obs, runtime):
            del raw_obs, runtime
            return expected_payload

    class _Policy:
        def infer(self, payload):
            assert payload is expected_payload
            assert "capture_timing" not in payload
            return {"actions": np.zeros(14, dtype=np.float32)}

    class _Runner:
        _pending_dump = False
        _tailrl_session = None

        @staticmethod
        def _cache_latest_model_input(payload, raw_obs):
            del payload, raw_obs
            return 0

    adapter = _eval_runner._BrokerAdapter(  # noqa: SLF001 - ordinary-eval wire contract
        _Policy(),
        _Handler(),
        threading.Lock(),
        object(),
        _Runner(),
    )

    result = adapter.infer({"qpos": np.zeros(14), "images": {}})

    np.testing.assert_array_equal(result["actions"], np.zeros(14, dtype=np.float32))


def test_piper_dry_run_fails_before_policy_env_or_bridge_connect(monkeypatch):
    controller = _CapabilityAdapter()

    class _Runtime:
        def clear(self) -> None:
            pass

    class _Handler:
        pass

    def _unexpected_policy(*args, **kwargs):
        del args, kwargs
        raise AssertionError("dry_run must fail before policy or ROS construction")

    monkeypatch.setattr(_eval_runner._ws, "WebsocketClientPolicy", _unexpected_policy)
    runner = EvalRunner(
        RunnerConfig(
            tailrl_collection=True,
            tailrl_controller_backend="piper_bridge",
            dry_run=True,
        ),
        _Runtime(),
        _Handler(),
        controller_adapter=controller,
    )

    with pytest.raises(ValueError, match="forbidden with dry_run"):
        runner.connect()

    assert controller.lifecycle == []
    assert runner._env is None


def test_runner_connects_and_closes_controller_once_before_ros_env(monkeypatch, tmp_path):
    lifecycle: list[str] = []
    controller = _CapabilityAdapter(lifecycle=lifecycle)

    metadata = {
        "tailrl_enabled": True,
        "tailrl_backend": "flow_sde",
        "policy_version": "policy-1",
        "preprocessing_version": "pre-v1",
        "action_normalization_id": "norm-v1",
        "sampler_version": "sampler-v1",
        **TAILRL_ACTION_LAYOUT,
    }

    class _Policy:
        def __init__(self, *, host, port) -> None:
            assert host == "127.0.0.1"
            assert port == 8000

        def get_server_metadata(self):
            return dict(metadata)

        def reset(self) -> None:
            pass

    class _Env:
        def get_observation(self):
            return {"qpos": np.zeros(14), "images": {}, "capture_timing": _capture_timing()}

        def close(self) -> None:
            lifecycle.append("env_close")

    command_topics = {}

    def _make_env(**kwargs):
        lifecycle.append("env_open")
        command_topics["left"] = kwargs["cmd_left_topic"]
        command_topics["right"] = kwargs["cmd_right_topic"]
        command_topics["require_policy_applied_ack"] = kwargs["require_policy_applied_ack"]
        command_topics["expected_active_master_sides"] = kwargs["expected_active_master_sides"]
        return _Env()

    monkeypatch.setattr(_eval_runner._ws, "WebsocketClientPolicy", _Policy)
    fake_real_env = types.SimpleNamespace(make_real_env=_make_env)
    monkeypatch.setitem(sys.modules, "examples.aloha_real.piper_real_env", fake_real_env)
    monkeypatch.setattr(_aloha_real, "piper_real_env", fake_real_env, raising=False)

    class _Runtime:
        def clear(self) -> None:
            pass

        def wake_subtask_waiters(self) -> None:
            pass

    class _Handler:
        name = "test"

        def reset(self) -> None:
            pass

    runner = EvalRunner(
        RunnerConfig(
            tailrl_collection=True,
            tailrl_controller_backend="piper_bridge",
            tailrl_round_id="round-1",
            tailrl_log_dir=str(tmp_path),
        ),
        _Runtime(),
        _Handler(),
        controller_adapter=controller,
    )
    assert runner.connect() == metadata
    assert runner.connect() == metadata
    assert command_topics == {
        "left": "/tailrl/policy_target_left",
        "right": "/tailrl/policy_target_right",
        "require_policy_applied_ack": True,
        "expected_active_master_sides": ("right",),
    }
    assert lifecycle == ["env_open", "adapter_connect"]

    runner.stop()
    runner.stop()
    assert lifecycle == ["env_open", "adapter_connect", "adapter_close", "env_close"]


def test_external_human_controller_skips_env_step_but_policy_does_not():
    class _Env:
        def __init__(self) -> None:
            self.actions = []

        def step(self, action) -> None:
            self.actions.append(np.asarray(action).copy())

    runner = object.__new__(EvalRunner)
    runner._controller_adapter = _CapabilityAdapter(executes_human_commands=True)
    runner._env = _Env()
    runner._env_lock = threading.Lock()
    action = np.arange(14, dtype=np.float32)

    assert not runner._dispatch_control_command(ControlSource.HUMAN, action)
    assert runner._env.actions == []
    assert runner._dispatch_control_command(ControlSource.POLICY, action)
    np.testing.assert_array_equal(runner._env.actions[0], action)


def test_external_transition_sample_records_ack_without_env_step_or_reset() -> None:
    class _Env:
        def __init__(self) -> None:
            self.observations = 0
            self.actions = []
            self.resets = 0

        def get_observation(self):
            self.observations += 1
            return {
                "qpos": np.zeros(14),
                "images": {},
                "capture_timing": _capture_timing(snapshot=10.0),
            }

        def step(self, action) -> None:
            self.actions.append(np.asarray(action))

        def reset(self) -> None:
            self.resets += 1

    class _Session:
        def __init__(self) -> None:
            self.drains = 0
            self.records = []

        def snapshot(self):
            return types.SimpleNamespace(state=ControlState.TRANSITION)

        def drain_transition_hardware_audit(self) -> int:
            self.drains += 1
            return self.drains

        def read_transition_command(self, observation):
            assert observation["capture_timing"]["snapshot_monotonic_seconds"] == 10.0
            return types.SimpleNamespace(
                action=np.zeros(14),
                command_timestamp=10.01,
                conversion={
                    "transition_sequence": 2,
                    "transition_command_id": "transition:1:1:2",
                    "training_eligible": False,
                    "correction_exclusion_reason": "transition_control",
                },
            )

        def record_step(self, **kwargs):
            self.records.append(kwargs)

    runner = object.__new__(EvalRunner)
    runner._tailrl_session = _Session()
    runner._controller_adapter = _CapabilityAdapter(
        executes_human_commands=True,
        executes_transition_commands=True,
    )
    runner._env = _Env()
    runner._env_lock = threading.Lock()
    runner._obs_lock = threading.Lock()
    runner._latest_obs = None
    runner._command_boundary_lock = threading.RLock()
    runner._stop_evt = threading.Event()
    runner._reset_evt = threading.Event()
    runner._running = threading.Event()
    runner._running.set()
    runner._tailrl_transition_hold_evt = threading.Event()
    runner._tailrl_transition_hold_evt.set()
    runner._step_count = 0
    runner._tailrl_capture_timing = lambda observation: observation["capture_timing"]
    runner._write_transition_observation_artifact = lambda observation: {
        "kind": "transition_control_round-1/episode-0000",
        "inference_index": 0,
    }
    runner._on_event = lambda *_args: None

    assert runner._record_external_transition_sample()
    assert runner._env.observations == 1
    assert runner._env.actions == []
    assert runner._env.resets == 0
    assert runner._tailrl_session.drains == 2
    assert runner._tailrl_session.records[0]["source"] is ControlSource.TRANSITION
    assert runner._tailrl_session.records[0]["command_timestamp"] == pytest.approx(10.01)


def test_transition_hold_requires_retry_until_audit_seal_is_durable() -> None:
    class _Adapter:
        executes_human_commands = True
        executes_transition_commands = True
        last_hold_ack_metadata = {
            "message_type": "hold_ack",
            "phase": "fault",
            "hardware_fail_closed": True,
        }

        def __init__(self) -> None:
            self.calls = 0

        def hold(self, reason: str) -> int:
            assert reason == "end transition"
            self.calls += 1
            return 1

    class _Session:
        def __init__(self) -> None:
            self.seal_calls = 0
            self.drains = 0

        def snapshot(self):
            return types.SimpleNamespace(state=ControlState.TRANSITION)

        def drain_transition_hardware_audit(self, *, required_through: int) -> int:
            assert required_through == 1
            self.drains += 1
            return 1

        def seal_transition_audit_hold(self, **kwargs) -> None:
            assert kwargs["final_transition_sequence"] == 1
            self.seal_calls += 1
            if self.seal_calls == 1:
                raise OSError("flush failed")

    runner = object.__new__(EvalRunner)
    runner._tailrl_session = _Session()
    runner._controller_adapter = _Adapter()
    runner._controller_held = False
    runner._controller_hold_audit_sealed = False
    runner._tailrl_transition_hold_evt = threading.Event()
    runner._running = threading.Event()
    runner._running.set()
    runner._broker = _Broker()
    runner._on_event = lambda *_args: None
    runner._emit_tailrl_status = lambda *_args: None

    assert not runner._hold_independent_controller("end transition")
    assert runner._controller_held
    assert not runner._controller_hold_audit_sealed
    assert not runner._running.is_set()
    assert runner._hold_independent_controller("end transition")
    assert runner._controller_hold_audit_sealed
    assert runner._controller_adapter.calls == 2
    assert runner._tailrl_session.drains == 2


def test_held_piper_bridge_rebind_preserves_runner_session_and_environment(monkeypatch) -> None:
    old_epoch = "a" * 32
    new_epoch = "b" * 32
    hold_ack = {"bridge_session_id": old_epoch}
    seal = {
        "bridge_session_id": old_epoch,
        "last_transition_sequence": 7,
    }
    lifecycle: list[str] = []

    class _OldAdapter:
        last_hold_ack_metadata = hold_ack

        def close(self) -> None:
            lifecycle.append("old_close")

    class _ReplacementAdapter:
        def connect_replacement(self, **kwargs) -> str:
            assert kwargs == {
                "previous_bridge_session_id": old_epoch,
                "previous_transition_sequence": 7,
            }
            lifecycle.append("replacement_connect")
            return new_epoch

        def close(self) -> None:
            lifecycle.append("replacement_close")

    class _Session:
        def seal_bridge_epoch(self, ack):
            assert ack is hold_ack
            lifecycle.append("seal")
            return seal

        def bind_replacement_controller(self, adapter, **kwargs) -> None:
            assert isinstance(adapter, _ReplacementAdapter)
            assert kwargs == {
                "previous_bridge_session_id": old_epoch,
                "previous_transition_sequence": 7,
            }
            lifecycle.append("bind")

    class _Env:
        def rebind_bridge_epoch(self, **kwargs) -> None:
            assert kwargs == {
                "expected_previous_epoch": old_epoch,
                "replacement_epoch": new_epoch,
            }
            lifecycle.append("env_rebind")

    session = _Session()
    env = _Env()
    replacement = _ReplacementAdapter()
    monkeypatch.setattr(_eval_runner, "_build_controller_adapter", lambda cfg: replacement)
    runner = object.__new__(EvalRunner)
    runner._cfg = RunnerConfig(tailrl_collection=True, tailrl_controller_backend="piper_bridge")
    runner._tailrl_session = session
    runner._env = env
    runner._controller_adapter = _OldAdapter()
    runner._controller_held = True
    runner._controller_hold_audit_sealed = True
    runner._piper_policy_paused = False
    runner._controller_connected = True
    runner._controller_connect_attempted = True
    runner._retired_bridge_epoch_seal = None
    runner._tailrl_transition_hold_evt = threading.Event()
    runner._emit_tailrl_status = lambda *_args: None

    runner._retire_held_piper_controller_epoch(session)
    assert runner._tailrl_session is session
    assert runner._env is env
    assert runner._controller_held
    runner._rebind_held_piper_controller(session)

    assert runner._tailrl_session is session
    assert runner._env is env
    assert runner._controller_adapter is replacement
    assert not runner._controller_held
    assert lifecycle == ["seal", "old_close", "replacement_connect", "env_rebind", "bind"]


def test_master_light_confirmation_and_waiting_status_are_explicitly_pushed():
    class _Session:
        def poll_controller(self, **kwargs):
            del kwargs
            return None

    adapter = _CapabilityAdapter(executes_human_commands=True, waiting=True)
    runner = object.__new__(EvalRunner)
    runner._tailrl_session = _Session()
    runner._command_boundary_lock = threading.RLock()
    runner._piper_policy_paused = False
    runner._controller_adapter = adapter
    runner._controller_held = False
    messages = []
    runner._emit_tailrl_status = messages.append

    runner.confirm_tailrl_master_is_light()
    assert adapter.confirmations == 1
    assert "master arm is light" in messages[-1]

    initial = runner._controller_capabilities()
    runner._last_controller_status_signature = runner._controller_status_signature(initial)
    adapter.waiting_for_operator_confirmation = False
    assert not runner._poll_tailrl_controller()
    assert messages[-1] == "Controller status changed."


def test_takeover_request_exception_keeps_runner_in_transition_hold():
    class _Session:
        def request_takeover(self, **kwargs):
            del kwargs
            raise ConnectionError("ambiguous bridge send")

    runner = object.__new__(EvalRunner)
    runner._tailrl_session = _Session()
    runner._command_boundary_lock = threading.RLock()
    runner._piper_policy_paused = False
    runner._tailrl_transition_hold_evt = threading.Event()
    runner._running = threading.Event()
    runner._running.set()
    runner._tailrl_pending_takeover_boundary_ref = None
    runner._on_event = lambda kind, payload: None

    runner.request_tailrl_takeover()

    assert runner._tailrl_transition_hold_evt.is_set()
    assert not runner._running.is_set()


def test_policy_return_exception_holds_external_human_controller():
    class _Session:
        def request_policy_return(self):
            raise ConnectionError("ambiguous bridge send")

        def snapshot(self):
            return types.SimpleNamespace(state=ControlState.HUMAN)

    adapter = _CapabilityAdapter(
        executes_human_commands=True,
        supports_policy_return=True,
    )
    runner = object.__new__(EvalRunner)
    runner._tailrl_session = _Session()
    runner._command_boundary_lock = threading.RLock()
    runner._piper_policy_paused = False
    runner._controller_adapter = adapter
    runner._controller_held = False
    runner._tailrl_transition_hold_evt = threading.Event()
    runner._running = threading.Event()
    runner._running.set()
    runner._broker = None
    runner._emit_tailrl_status = lambda message: None
    runner._on_event = lambda kind, payload: None

    runner.request_tailrl_policy_return()

    assert runner._tailrl_transition_hold_evt.is_set()
    assert not runner._running.is_set()
    assert runner._controller_held
    assert adapter.lifecycle == ["hold:policy return request failed"]


def test_human_pause_end_and_reset_refuse_when_independent_controller_has_no_hold():
    class _NoHoldAdapter:
        available = True
        status = "no-hold"
        executes_human_commands = True
        supports_policy_return = False

    class _Session:
        def snapshot(self):
            return types.SimpleNamespace(state=ControlState.HUMAN)

    class _Runtime:
        def wake_subtask_waiters(self) -> None:
            raise AssertionError("a rejected pause must not claim to be paused")

    class _Env:
        def __init__(self) -> None:
            self.resets = 0

        def reset(self) -> None:
            self.resets += 1

    runner = object.__new__(EvalRunner)
    runner._tailrl_session = _Session()
    runner._command_boundary_lock = threading.RLock()
    runner._piper_policy_paused = False
    runner._thread = None
    runner._controller_adapter = _NoHoldAdapter()
    runner._controller_held = False
    runner._running = threading.Event()
    runner._running.set()
    runner._tailrl_transition_hold_evt = threading.Event()
    runner._tailrl_requests = queue.Queue()
    runner._broker = None
    runner._runtime = _Runtime()
    runner._env = _Env()
    events = []
    runner._on_event = lambda kind, payload: events.append((kind, payload))
    runner._emit_tailrl_status = lambda message: None

    assert not runner.pause()
    assert runner._running.is_set()
    runner.request_tailrl_end(EndReason.SUCCESS)
    assert runner._tailrl_requests.empty()
    runner.request_reset()
    assert runner._env.resets == 0
    assert any("no hold protocol" in payload["msg"] for kind, payload in events if kind == "error")


def test_reset_holds_external_human_controller_and_never_calls_env_reset():
    class _Session:
        def snapshot(self):
            return types.SimpleNamespace(state=ControlState.HUMAN)

    class _Env:
        def reset(self) -> None:
            raise AssertionError("reset must be rejected while bridge owns HUMAN motion")

    adapter = _CapabilityAdapter(executes_human_commands=True)
    runner = object.__new__(EvalRunner)
    runner._tailrl_session = _Session()
    runner._command_boundary_lock = threading.RLock()
    runner._piper_policy_paused = False
    runner._thread = None
    runner._controller_adapter = adapter
    runner._controller_held = False
    runner._running = threading.Event()
    runner._running.set()
    runner._tailrl_transition_hold_evt = threading.Event()
    runner._broker = None
    runner._env = _Env()
    runner._on_event = lambda kind, payload: None
    runner._emit_tailrl_status = lambda message: None

    runner.request_reset()

    assert adapter.lifecycle == ["hold:physical reset requested during HUMAN control"]
    assert runner._controller_held
    assert runner._tailrl_transition_hold_evt.is_set()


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
    _activate_audited_session(session, clock)
    return session


def _activate_audited_session(
    session: TailRLCollectionSession,
    clock: _Clock,
    *,
    group_id: str = "group-a",
    initial_config_id: str = "fixture-a",
) -> None:
    identity = session.reserve_attempt(group_id=group_id, initial_config_id=initial_config_id)
    reset_config = {
        "initial_config_metadata": identity.initial_config_metadata,
        "reset_pose_rad": [0.0] * 6,
        "gripper_open_m": 0.0,
        "move_time_seconds": 0.02,
        "control_rate_hz": 50,
        "action_layout": "left_joints_6_gripper_m_right_joints_6_gripper_m",
    }
    reset_hash = canonical_reset_config_hash(reset_config)
    transaction = session.begin_reset(
        identity,
        reset_config=reset_config,
        reset_config_hash=reset_hash,
        bridge_epoch="a" * 32,
        reset_source_session="runner-test-reset-source",
        timestamp=clock(),
    )
    action = [0.0] * 14
    hardware_apply = {
        "source": "reset",
        "bridge_session_id": transaction.bridge_epoch,
        "puppet_command_session_id": f"tailrl_bridge_command:{transaction.bridge_epoch}",
        "bridge_command_sequence": 1,
        "driver_boot_ids": {"left": "1" * 32, "right": "2" * 32},
        "driver_ack_receipt_monotonic": {"left": clock(), "right": clock()},
        "active_master_sides": ["right"],
        "master_jointctrl_returned": True,
        "ack_semantics": _POLICY_ACK_SEMANTICS,
    }
    bridge_reset_ack = {
        "schema_version": "tailrl_reset_applied_v1",
        "reset_source_session": transaction.reset_source_session,
        "reset_transaction_id": transaction.reset_transaction_id,
        "reset_source_sequence": 1,
        "attempt_number": transaction.attempt_number,
        "reset_config_id": transaction.reset_config_id,
        "reset_config_hash": reset_hash,
        "bridge_epoch": transaction.bridge_epoch,
        "bridge_command_sequence": 1,
        "final": True,
        "applied_action": action,
        "hardware_apply": hardware_apply,
    }
    reset_ack = {
        "schema_version": "piper_env_reset_ack_v1",
        "reset_source_session": transaction.reset_source_session,
        "reset_transaction_id": transaction.reset_transaction_id,
        "reset_source_sequence": 1,
        "publish_monotonic_seconds": clock(),
        "ack_receipt_monotonic_seconds": clock(),
        "bridge": bridge_reset_ack,
    }
    session.record_reset_step(
        transaction,
        observation_timestamp=clock(),
        command_timestamp=clock(),
        action=action,
        observation_ref={
            "codec_version": "tailrl_observation_npz_v1",
            "kind": f"reset_control_{identity.episode_id}",
            "inference_index": 0,
            "npz_path": "reset.npz",
            "npz_sha256": "a" * 64,
            "manifest_path": "reset.manifest.json",
            "manifest_sha256": "b" * 64,
        },
        reset_ack_metadata=reset_ack,
        reset_input_conversion={
            "schema_version": "piper_reset_feedback_gripper_clip_v1",
            "left": {"raw_m": 0.0, "clipped_m": 0.0, "clipped": False},
            "right": {"raw_m": 0.0, "clipped_m": 0.0, "clipped": False},
        },
        reset_start_qpos=action,
        reset_step_timing={
            "schema_version": "tailrl_reset_step_timing_v1",
            "target_control_rate_hz": 50,
            "scheduled_publish_monotonic_seconds": clock(),
            "publish_monotonic_seconds": clock(),
            "ack_receipt_monotonic_seconds": clock(),
            "schedule_overrun_seconds": 0.0,
        },
    )
    session.complete_reset(
        transaction,
        final_source_sequence=1,
        final_bridge_command_sequence=1,
        final_action=action,
        reset_config_hash=reset_hash,
        bridge_epoch=transaction.bridge_epoch,
        timestamp=clock(),
    )
    policy_token = {
        "source_session": _POLICY_SESSION,
        "source_sequence": 1,
        "publish_monotonic_seconds": clock(),
    }
    policy_bridge_ack = {
        "schema_version": "tailrl_policy_applied_v2",
        "policy_source_session": _POLICY_SESSION,
        "policy_source_sequence": 1,
        "bridge_session_id": transaction.bridge_epoch,
        "puppet_command_session_id": f"tailrl_bridge_command:{transaction.bridge_epoch}",
        "puppet_command_sequence": 2,
        "driver_boot_ids": hardware_apply["driver_boot_ids"],
        "driver_ack_receipt_monotonic": {"left": clock(), "right": clock()},
        "active_master_sides": ["right"],
        "master_jointctrl_returned": True,
        "applied_action": action,
        "ack_semantics": _POLICY_ACK_SEMANTICS,
    }
    policy_ack = {
        "schema_version": "piper_env_command_ack_v1",
        **policy_token,
        "ack_receipt_monotonic_seconds": clock(),
        "ack_semantics": _POLICY_ACK_SEMANTICS,
        "bridge": policy_bridge_ack,
    }
    session.record_policy_resumed_after_reset(
        transaction,
        policy_token=policy_token,
        policy_ack_metadata=policy_ack,
        seed_action=action,
        pre_seed_qpos=action,
        pre_seed_observation_ref={
            "codec_version": "tailrl_observation_npz_v1",
            "kind": f"policy_resume_seed_{identity.episode_id}",
            "inference_index": 1,
            "npz_path": "resume.npz",
            "npz_sha256": "c" * 64,
            "manifest_path": "resume.manifest.json",
            "manifest_sha256": "d" * 64,
        },
        timestamp=clock(),
    )
    session.begin_reserved_attempt(identity, reset_confirmed=True, timestamp=clock())


def _audited_policy_conversion(
    session: TailRLCollectionSession,
    *,
    action,
    observation_timestamp: float,
    command_timestamp: float,
    source_sequence: int,
) -> dict[str, object]:
    transaction = session.state_machine.reset_transaction
    proof = session.state_machine.policy_resume_proof
    assert transaction is not None and proof is not None
    applied = np.asarray(action, dtype=np.float64).tolist()
    return {
        "policy_apply_ack": {
            "schema_version": "piper_env_command_ack_v1",
            "source_session": proof.policy_source_session,
            "source_sequence": source_sequence,
            "publish_monotonic_seconds": observation_timestamp + 0.01,
            "ack_receipt_monotonic_seconds": command_timestamp,
            "ack_semantics": _POLICY_ACK_SEMANTICS,
            "bridge": {
                "schema_version": "tailrl_policy_applied_v2",
                "policy_source_session": proof.policy_source_session,
                "policy_source_sequence": source_sequence,
                "bridge_session_id": transaction.bridge_epoch,
                "puppet_command_session_id": f"tailrl_bridge_command:{transaction.bridge_epoch}",
                "puppet_command_sequence": source_sequence + 1,
                "driver_boot_ids": {"left": "1" * 32, "right": "2" * 32},
                "driver_ack_receipt_monotonic": {
                    "left": command_timestamp - 0.01,
                    "right": command_timestamp - 0.005,
                },
                "active_master_sides": ["right"],
                "master_jointctrl_returned": True,
                "applied_action": applied,
                "ack_semantics": _POLICY_ACK_SEMANTICS,
            },
        }
    }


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


def test_capture_timing_accepts_missing_headers_but_rejects_stale_or_skewed_bundles() -> None:
    raw_obs = {"capture_timing": _capture_timing()}
    validated = _validate_capture_timing(
        raw_obs,
        max_age_seconds=0.25,
        max_skew_seconds=0.10,
    )
    assert validated == raw_obs["capture_timing"]
    assert validated is not raw_obs["capture_timing"]
    assert validated["sources"]["cam_high"]["ros_header_stamp_seconds"] is None

    stale = {"capture_timing": _capture_timing(receipt_offsets=(0.01, 0.02, 0.03, 0.04, 0.30))}
    with pytest.raises(TailRLCollectionProtocolError, match="stale"):
        _validate_capture_timing(stale, max_age_seconds=0.25, max_skew_seconds=1.0)

    skewed = {"capture_timing": _capture_timing(receipt_offsets=(0.01, 0.02, 0.03, 0.04, 0.20))}
    with pytest.raises(TailRLCollectionProtocolError, match="skew"):
        _validate_capture_timing(skewed, max_age_seconds=1.0, max_skew_seconds=0.10)


def test_policy_artifact_and_action_conversion_share_capture_timing_without_model_leak(tmp_path) -> None:
    runner = object.__new__(EvalRunner)
    runner._tailrl_session = _active_session(tmp_path)
    runner._tailrl_observation_store = LosslessObservationStore(tmp_path / "policy-observations")
    runner._cfg = RunnerConfig()
    timing = _capture_timing(snapshot=300.0)
    raw_obs = {
        "images": {"cam_high": np.zeros((2, 2, 3), dtype=np.uint8)},
        "qpos": np.zeros(14, dtype=np.float32),
        "capture_timing": timing,
    }
    model_payload = {
        "images": {"cam_high": np.zeros((3, 2, 2), dtype=np.uint8)},
        "state": np.zeros(14, dtype=np.float32),
        "prompt": "test",
    }

    reference = runner._write_policy_observation_artifact(
        model_payload,
        raw_obs=raw_obs,
        inference_index=0,
    )
    identity = runner._tailrl_session.current_identity.log_context()
    decoded = LosslessObservationStore.load_verified(reference, expected_identity=identity)
    audit = LosslessObservationStore.load_audit_metadata(reference, expected_identity=identity)
    conversion = _action_conversion_with_capture_timing({"name": "numpy_float32"}, timing)

    assert "capture_timing" not in decoded
    assert decoded.keys() == model_payload.keys()
    assert audit["capture_timing"] == timing
    assert conversion["capture_timing"] == audit["capture_timing"]
    runner._tailrl_session.close()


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
        action_conversion={
            "name": "test",
            **_audited_policy_conversion(
                session,
                action=np.zeros(14),
                observation_timestamp=1.1,
                command_timestamp=1.2,
                source_sequence=2,
            ),
        },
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
        action_conversion={
            "name": "test",
            **_audited_policy_conversion(
                session,
                action=np.ones(14),
                observation_timestamp=1.3,
                command_timestamp=1.4,
                source_sequence=3,
            ),
        },
        chunk_metadata=lean,
        observation_ref=observation_ref,
    )
    session.close()

    records = [json.loads(line) for line in (tmp_path / "protocol.jsonl").read_text().splitlines()]
    opened = next(record for record in records if record["record_type"] == "collection_opened")
    decisions = [record for record in records if record["record_type"] == "policy_decision"]
    steps = [record for record in records if record["record_type"] == "control_step" and record["source"] == "policy"]
    cancellation = next(record for record in records if record["record_type"] == "policy_decision_cancelled")
    assert len(decisions) == 1
    assert opened["tailrl_protocol"]["sampler_version"] == "sampler-v1"
    assert "flow_sde_trace" in decisions[0]["tailrl"]
    assert [step["chunk_metadata"]["chunk_index"] for step in steps] == [0, 1]
    assert all("tailrl" not in step["chunk_metadata"] for step in steps)
    assert all(step["observation_ref"] == first["_tailrl_observation_ref"] for step in steps)
    assert cancellation["executed_prefix_length"] == 2
    assert cancellation["fully_cancelled"] is False


def test_policy_log_keeps_raw_proposal_and_flow_trace_but_records_saturated_execution(tmp_path) -> None:
    session = _active_session(tmp_path)
    result = _policy_result(tmp_path)
    trace_before = json.loads(json.dumps(result["tailrl"]["flow_sde_trace"]))
    raw_prediction = np.zeros(14, dtype=np.float64)
    raw_prediction[6] = -0.004
    raw_prediction[13] = 0.112
    executable, saturation = _saturate_policy_grippers_for_execution(raw_prediction.astype(np.float32))
    lean, observation_ref = _accept_tailrl_policy_action(session, result)

    session.record_step(
        observation_timestamp=1.1,
        command_timestamp=1.2,
        source="policy",
        raw_prediction=raw_prediction,
        executed_command=executable,
        action_conversion={
            "name": "numpy_float32",
            "gripper_saturation": saturation,
            **_audited_policy_conversion(
                session,
                action=executable,
                observation_timestamp=1.1,
                command_timestamp=1.2,
                source_sequence=2,
            ),
        },
        chunk_metadata=lean,
        observation_ref=observation_ref,
    )
    session.close()

    records = [json.loads(line) for line in (tmp_path / "protocol.jsonl").read_text().splitlines()]
    decision = next(record for record in records if record["record_type"] == "policy_decision")
    step = next(
        record for record in records if record["record_type"] == "control_step" and record["source"] == "policy"
    )
    assert decision["tailrl"]["flow_sde_trace"] == trace_before
    assert step["raw_prediction"][6] == pytest.approx(-0.004)
    assert step["raw_prediction"][13] == pytest.approx(0.112)
    assert step["executed_command"][6] == 0.0
    assert step["executed_command"][13] == 0.1
    assert step["action_conversion"]["gripper_saturation"]["clipped"] == [True, True]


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
    runner._cfg = RunnerConfig()
    runner._handler_lock = threading.Lock()
    runner._handler = _Handler()
    runner._runtime = object()
    raw_obs = {
        "images": {"base": np.arange(12, dtype=np.uint8).reshape(2, 2, 3)},
        "qpos": np.arange(14, dtype=np.float32),
        "capture_timing": _capture_timing(),
    }

    runner._tailrl_session.state_machine.record_command(
        command_id=3,
        observation_timestamp=1.0,
        command_timestamp=1.0,
        control_source=ControlSource.POLICY,
        executed_action=np.zeros(14),
    )
    first = runner._write_human_observation_artifact(raw_obs)
    runner._tailrl_session.state_machine.record_command(
        command_id=4,
        observation_timestamp=1.0,
        command_timestamp=1.0,
        control_source=ControlSource.POLICY,
        executed_action=np.zeros(14),
    )
    second = runner._write_human_observation_artifact(raw_obs)

    assert first["kind"].startswith("human_control_")
    assert first["inference_index"] == 4
    assert second["inference_index"] == 5
    assert first["npz_path"] != second["npz_path"]
    identity = runner._tailrl_session.current_identity.log_context()
    decoded = LosslessObservationStore.load_verified(second, expected_identity=identity)
    audit = LosslessObservationStore.load_audit_metadata(second, expected_identity=identity)
    np.testing.assert_array_equal(decoded["images"]["base"], raw_obs["images"]["base"])
    np.testing.assert_array_equal(decoded["state"], raw_obs["qpos"])
    assert "capture_timing" not in decoded
    assert audit["capture_timing"] == raw_obs["capture_timing"]
    human_conversion = _action_conversion_with_capture_timing({"name": "controller_adapter"}, raw_obs["capture_timing"])
    assert human_conversion["capture_timing"] == audit["capture_timing"]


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
                "capture_timing": self.observation["capture_timing"],
            }

    frozen_image = np.arange(30, dtype=np.uint8).reshape(2, 5, 3)
    later_image = np.full((2, 5, 3), 255, dtype=np.uint8)
    frozen_obs = {
        "images": {"cam_high": frozen_image},
        "qpos": np.arange(14, dtype=np.float32),
        "capture_timing": _capture_timing(snapshot=200.0),
    }
    session = _active_session(tmp_path)
    controller = session.controller
    runner = object.__new__(EvalRunner)
    runner._tailrl_session = session
    runner._tailrl_observation_store = LosslessObservationStore(tmp_path / "boundary-artifacts")
    runner._cfg = RunnerConfig()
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
    audit = LosslessObservationStore.load_audit_metadata(
        frozen_ref,
        expected_identity=session.current_identity.log_context(),
    )
    np.testing.assert_array_equal(
        decoded["images"]["cam_high"],
        np.transpose(frozen_image, (2, 0, 1)),
    )
    np.testing.assert_array_equal(runner._tailrl_boundary_preview_image, frozen_image)
    assert audit["capture_timing"] == frozen_obs["capture_timing"]

    # Changing both the environment and the GUI/live cache cannot mutate the
    # evidence later shown to the annotator.
    runner._env.observation = {
        "images": {"cam_high": later_image},
        "qpos": np.full(14, 77, dtype=np.float32),
        "capture_timing": _capture_timing(snapshot=201.0),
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
