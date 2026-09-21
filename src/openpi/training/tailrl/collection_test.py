from __future__ import annotations

import json

import numpy as np
import pytest

from openpi.training.tailrl.collection import TAILRL_ACTION_LAYOUT
from openpi.training.tailrl.collection import ControllerAdapter
from openpi.training.tailrl.collection import ControllerCommand
from openpi.training.tailrl.collection import ControllerConfirmation
from openpi.training.tailrl.collection import ControllerUnavailableError
from openpi.training.tailrl.collection import JsonlCollectionLogger
from openpi.training.tailrl.collection import MockControllerAdapter
from openpi.training.tailrl.collection import TailRLCollectionSession
from openpi.training.tailrl.collection import UnavailableControllerAdapter
from openpi.training.tailrl.intervention import ControlState
from openpi.training.tailrl.intervention import EndReason
from openpi.training.tailrl.intervention import StateChangeRequest
from openpi.training.tailrl.reward import STAGED_TERMINAL_V1_SCORES
from openpi.training.tailrl.reward import StagedProgress
from openpi.training.tailrl.schema import ControlSource


class _Clock:
    def __init__(self) -> None:
        self.value = 1.0

    def __call__(self) -> float:
        return self.value

    def advance(self, delta: float = 0.1) -> float:
        self.value += delta
        return self.value


class _Broker:
    def __init__(self) -> None:
        self.generation = 0

    def cancel_pending(self) -> int:
        self.generation += 1
        return self.generation


def _session(tmp_path, controller, clock, *, logger=None):
    broker = _Broker()
    session = TailRLCollectionSession(
        broker=broker,
        controller=controller,
        logger=logger or JsonlCollectionLogger(tmp_path / "collection.jsonl"),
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
    return session, broker


def _records(tmp_path):
    return [json.loads(line) for line in (tmp_path / "collection.jsonl").read_text().splitlines()]


def _observation_ref(*, human: bool = False, boundary: bool = False) -> dict[str, object]:
    if human and boundary:
        raise ValueError("an observation cannot be both HUMAN control and an autonomous boundary")
    kind = "policy_inference"
    if human:
        kind = "human_control_round-1/episode-0000"
    elif boundary:
        kind = "autonomous_boundary_round-1/episode-0000"
    return {
        "codec_version": "tailrl_observation_npz_v1",
        "kind": kind,
        "npz_path": "observation.npz",
        "npz_sha256": "a" * 64,
        "manifest_path": "observation.manifest.json",
        "manifest_sha256": "b" * 64,
        "inference_index": 0,
    }


def _tailrl_decision(decision_id: str = "decision-1") -> dict[str, object]:
    return {
        "decision_id": decision_id,
        "policy_version": "policy-1",
        "backend": "flow_sde",
        "preprocessing_version": "pre-v1",
        "action_normalization_id": "norm-v1",
        "sampler_version": "sampler-v1",
        "flow_sde_trace": {"trace": "test"},
        "network_action_shape": [50, 32],
        "maximum_executed_action_shape": [25, 14],
    }


def test_attempt_requires_explicit_named_reset_confirmation(tmp_path):
    clock = _Clock()
    session, _ = _session(tmp_path, MockControllerAdapter(clock=clock), clock)

    with pytest.raises(ValueError, match="reset configuration"):
        session.start_attempt("group-a", "fixture-a", reset_confirmed=False)
    with pytest.raises(ValueError, match="non-empty"):
        session.start_attempt("group-b", "", reset_confirmed=True)

    assert session.start_attempt("group-a", "fixture-a", reset_confirmed=True, confirmed_by="operator") == 1
    snapshot = session.snapshot()
    assert snapshot.state is ControlState.POLICY
    assert snapshot.attempt_active


def test_session_snapshot_and_open_record_use_configured_round_limits(tmp_path):
    clock = _Clock()
    session = TailRLCollectionSession(
        broker=_Broker(),
        controller=MockControllerAdapter(clock=clock),
        logger=JsonlCollectionLogger(tmp_path / "collection.jsonl"),
        round_id="round-small",
        policy_version="policy-1",
        protocol_metadata={
            "tailrl_backend": "flow_sde",
            "policy_version": "policy-1",
            "preprocessing_version": "pre-v1",
            "action_normalization_id": "norm-v1",
            "sampler_version": "sampler-v1",
            **TAILRL_ACTION_LAYOUT,
        },
        group_size=2,
        groups_per_round=2,
        clock=clock,
        wall_clock=lambda: 100.0,
    )
    snapshot = session.snapshot()
    assert snapshot.group_size == 2
    assert snapshot.groups_per_round == 2
    session.close()
    opened = next(record for record in _records(tmp_path) if record["record_type"] == "collection_opened")
    assert opened["group_size"] == 2
    assert opened["groups_per_round"] == 2
    assert opened["scoring_version"] == "staged_terminal_v1"


def test_binary_scoring_is_locked_across_every_event_and_maps_non_success_to_zero(tmp_path):
    clock = _Clock()
    session = TailRLCollectionSession(
        broker=_Broker(),
        controller=MockControllerAdapter(clock=clock),
        logger=JsonlCollectionLogger(tmp_path / "collection.jsonl"),
        round_id="round-binary",
        policy_version="policy-1",
        protocol_metadata={
            "tailrl_backend": "flow_sde",
            "policy_version": "policy-1",
            "preprocessing_version": "pre-v1",
            "action_normalization_id": "norm-v1",
            "sampler_version": "sampler-v1",
            **TAILRL_ACTION_LAYOUT,
        },
        scoring_version="binary_v1",
        clock=clock,
        wall_clock=lambda: 100.0,
    )
    session.start_attempt("group-a", "fixture-a", reset_confirmed=True)
    binary_boundary_ref = _observation_ref(boundary=True)
    binary_boundary_ref["kind"] = "autonomous_boundary_round-binary/episode-0000"
    attempt = session.end_attempt(
        EndReason.FAILURE,
        boundary_observation_ref=binary_boundary_ref,
        timestamp=clock.advance(),
    )
    annotation = session.annotate_terminal(
        StagedProgress.FULLY_INSERTED,
        attempt_number=attempt,
        timestamp=clock.advance(),
    )
    session.close()

    assert annotation.reward == 0.0
    assert annotation.scoring_version == "binary_v1"
    assert all(record["scoring_version"] == "binary_v1" for record in _records(tmp_path))


def test_task_terminal_fails_before_state_change_without_boundary_observation(tmp_path):
    clock = _Clock()
    session, broker = _session(tmp_path, MockControllerAdapter(clock=clock), clock)
    session.start_attempt("group-a", "fixture-a", reset_confirmed=True)

    with pytest.raises(ValueError, match="exact autonomous boundary observation"):
        session.end_attempt(EndReason.FAILURE, timestamp=clock.advance())
    wrong_index = _observation_ref(boundary=True)
    wrong_index["inference_index"] = 1
    with pytest.raises(ValueError, match="effective command boundary 0"):
        session.end_attempt(
            EndReason.FAILURE,
            boundary_observation_ref=wrong_index,
            timestamp=clock.advance(),
        )

    assert session.snapshot().attempt_active
    assert session.state_machine.autonomous_boundary is None
    assert broker.generation == 0


def test_unavailable_controller_never_turns_request_into_human(tmp_path):
    clock = _Clock()
    session, broker = _session(tmp_path, UnavailableControllerAdapter("leader missing"), clock)
    session.start_attempt("group-a", "fixture-a", reset_confirmed=True)

    with pytest.raises(ControllerUnavailableError, match="leader missing"):
        session.request_takeover(timestamp=clock.advance())

    snapshot = session.snapshot()
    assert snapshot.state is ControlState.POLICY
    assert snapshot.pending_request_id is None
    assert broker.generation == 0


def test_controller_capabilities_are_explicit_and_protocol_checked():
    unavailable = UnavailableControllerAdapter()
    mock = MockControllerAdapter()

    assert isinstance(unavailable, ControllerAdapter)
    assert isinstance(mock, ControllerAdapter)
    assert not unavailable.executes_human_commands
    assert not unavailable.supports_policy_return
    assert not mock.executes_human_commands
    assert mock.supports_policy_return


def test_handover_is_not_effective_until_controller_ack_and_cancels_chunks(tmp_path):
    clock = _Clock()
    controller = MockControllerAdapter(clock=clock)
    session, broker = _session(tmp_path, controller, clock)
    session.start_attempt("group-a", "fixture-a", reset_confirmed=True)

    request = session.request_takeover(timestamp=clock.advance())
    assert session.snapshot().state is ControlState.TRANSITION
    assert session.snapshot().stable_state is ControlState.POLICY
    assert session.actual_control_source() is ControlSource.POLICY
    assert broker.generation == 1

    controller.acknowledge_next(
        effective_at=clock.advance(),
        effective_command_seq=session.state_machine.next_command_id,
    )
    confirmation = session.poll_controller(boundary_observation_provider=lambda: _observation_ref(boundary=True))
    assert confirmation is not None
    assert confirmation.request_id == request.request_id
    assert session.snapshot().state is ControlState.HUMAN
    assert session.actual_control_source() is ControlSource.HUMAN
    assert broker.generation == 1

    session.request_policy_return(timestamp=clock.advance())
    assert session.snapshot().state is ControlState.TRANSITION
    assert session.actual_control_source() is ControlSource.HUMAN
    assert broker.generation == 2
    controller.acknowledge_next(
        effective_at=clock.advance(),
        effective_command_seq=session.state_machine.next_command_id,
    )
    session.poll_controller(boundary_observation_provider=lambda: _observation_ref(boundary=True))
    assert session.snapshot().state is ControlState.POLICY
    assert session.state_machine.requires_fresh_policy_observation
    assert broker.generation == 2
    with pytest.raises(ValueError, match="predates"):
        session.accept_policy_observation(clock.value - 0.1)
    session.accept_policy_observation(clock.advance())


def test_first_human_ack_requires_boundary_observation_before_becoming_effective(tmp_path):
    clock = _Clock()
    controller = MockControllerAdapter(clock=clock)
    session, broker = _session(tmp_path, controller, clock)
    session.start_attempt("group-a", "fixture-a", reset_confirmed=True)
    session.request_takeover(timestamp=clock.advance())
    ready = controller.acknowledge_next(
        effective_at=clock.advance(),
        effective_command_seq=session.state_machine.next_command_id,
    )

    with pytest.raises(ValueError, match="boundary observation provider"):
        session.poll_controller()

    assert session.snapshot().state is ControlState.TRANSITION
    assert session.snapshot().stable_state is ControlState.POLICY
    assert session.state_machine.autonomous_boundary is None
    assert broker.generation == 1
    assert controller.poll_confirmation() == ready

    applied = session.poll_controller(boundary_observation_provider=lambda: _observation_ref(boundary=True))
    assert applied == ready
    assert session.snapshot().state is ControlState.HUMAN
    assert controller.poll_confirmation() is None


def test_human_control_is_not_effective_or_logged_before_hardware_commit_ack(tmp_path):
    class _CommitFailsController(MockControllerAdapter):
        def confirmation_applied(self, confirmation):
            del confirmation
            raise ControllerUnavailableError("first HUMAN hardware command ACK timed out")

    clock = _Clock()
    controller = _CommitFailsController(clock=clock)
    session, _ = _session(tmp_path, controller, clock)
    session.start_attempt("group-a", "fixture-a", reset_confirmed=True)
    session.request_takeover(timestamp=clock.advance())
    ready = controller.acknowledge_next(
        effective_at=clock.advance(),
        effective_command_seq=session.state_machine.next_command_id,
    )

    with pytest.raises(ControllerUnavailableError, match="hardware command ACK"):
        session.poll_controller(boundary_observation_provider=lambda: _observation_ref(boundary=True))

    assert session.snapshot().state is ControlState.TRANSITION
    assert session.snapshot().stable_state is ControlState.POLICY
    assert session.state_machine.autonomous_boundary is None
    assert controller.poll_confirmation() == ready
    assert not any(record["record_type"] == "control_effective" for record in _records(tmp_path))


def test_control_effective_uses_actual_hardware_commit_boundary(tmp_path):
    class _AppliedBoundaryController(MockControllerAdapter):
        def confirmation_applied(self, confirmation):
            super().confirmation_applied(confirmation)
            return ControllerConfirmation(
                request_id=confirmation.request_id,
                target_state=confirmation.target_state,
                effective_at=confirmation.effective_at + 0.25,
                effective_command_seq=confirmation.effective_command_seq,
            )

    clock = _Clock()
    controller = _AppliedBoundaryController(clock=clock)
    session, _ = _session(tmp_path, controller, clock)
    session.start_attempt("group-a", "fixture-a", reset_confirmed=True)
    session.request_takeover(timestamp=clock.advance())
    ready = controller.acknowledge_next(
        effective_at=clock.advance(),
        effective_command_seq=session.state_machine.next_command_id,
    )

    applied = session.poll_controller(boundary_observation_provider=lambda: _observation_ref(boundary=True))

    assert applied is not None
    assert applied.effective_at == pytest.approx(ready.effective_at + 0.25)
    effective_record = next(record for record in _records(tmp_path) if record["record_type"] == "control_effective")
    assert effective_record["monotonic_timestamp"] == pytest.approx(applied.effective_at)
    assert effective_record["change"]["effective_at"] == pytest.approx(applied.effective_at)


def test_takeover_boundary_is_frozen_before_hardware_request_and_reused_at_ack(tmp_path):
    clock = _Clock()
    controller = MockControllerAdapter(clock=clock)
    session, _ = _session(tmp_path, controller, clock)
    session.start_attempt("group-a", "fixture-a", reset_confirmed=True)
    captures = 0

    def capture_before_request():
        nonlocal captures
        captures += 1
        assert controller.pending_requests == ()
        return _observation_ref(boundary=True)

    request = session.request_takeover(
        timestamp=clock.advance(),
        boundary_observation_provider=capture_before_request,
    )

    assert captures == 1
    assert controller.pending_requests == (request,)
    controller.acknowledge_next(
        effective_at=clock.advance(),
        effective_command_seq=request.requested_command_seq,
    )
    applied = session.poll_controller()

    assert applied is not None
    assert captures == 1
    assert session.snapshot().autonomous_boundary_observation_ref == _observation_ref(boundary=True)
    requested = next(record for record in _records(tmp_path) if record["record_type"] == "control_requested")
    assert requested["autonomous_boundary_observation_ref"] == _observation_ref(boundary=True)


def test_mock_controller_rejects_committing_a_different_confirmation():
    clock = _Clock()
    controller = MockControllerAdapter(clock=clock)
    request = StateChangeRequest(
        request_id=1,
        attempt_number=1,
        from_state=ControlState.POLICY,
        target_state=ControlState.HUMAN,
        intervention_id="intervention-1-1",
        requested_at=clock(),
        requested_command_seq=0,
        reason="operator_takeover",
        generation_token=0,
    )
    controller.request_state_change(request)
    ready = controller.acknowledge_next(
        effective_at=clock.advance(),
        effective_command_seq=0,
    )
    wrong = ControllerConfirmation(
        request_id=999,
        target_state=ready.target_state,
        effective_at=ready.effective_at,
        effective_command_seq=ready.effective_command_seq,
    )

    with pytest.raises(ValueError, match="attempted to commit confirmation"):
        controller.confirmation_applied(wrong)
    assert controller.poll_confirmation() == ready


def test_control_step_logs_raw_and_executed_actions_with_provenance(tmp_path):
    clock = _Clock()
    session, _ = _session(tmp_path, MockControllerAdapter(clock=clock), clock)
    session.start_attempt("group-a", "fixture-a", reset_confirmed=True)

    session.record_policy_decision(
        _tailrl_decision(),
        observation_ref=_observation_ref(),
        chunk_metadata={"chunk_id": 7, "chunk_index": 0, "generation": 2},
    )

    raw = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    executed = np.array([1.0, 2.1, 3.0], dtype=np.float32)
    session.record_step(
        observation_timestamp=clock.advance(),
        command_timestamp=clock.advance(),
        source=ControlSource.POLICY,
        raw_prediction=raw,
        executed_command=executed,
        action_conversion={"name": "joint_clip", "limit": 2.1},
        chunk_metadata={
            "decision_id": "decision-1",
            "chunk_id": 7,
            "chunk_index": 0,
            "generation": 2,
        },
        observation_ref=_observation_ref(),
    )
    session.close()

    step = next(record for record in _records(tmp_path) if record["record_type"] == "control_step")
    assert step["source"] == "policy"
    assert step["raw_prediction"] == pytest.approx([1.0, 2.0, 3.0])
    assert step["executed_command"] == pytest.approx([1.0, 2.1, 3.0])
    assert step["action_conversion"] == {"limit": 2.1, "name": "joint_clip"}
    assert step["chunk_metadata"] == {
        "decision_id": "decision-1",
        "chunk_id": 7,
        "chunk_index": 0,
        "generation": 2,
    }
    assert step["ever_intervened"] is False
    assert step["round_id"] == "round-1"
    assert step["policy_version"] == "policy-1"
    assert step["group_id"] == "group-a"
    assert step["observation_timestamp"] < step["command_timestamp"]


def test_policy_decision_layout_matches_dynamic_execution_horizon_lock(tmp_path):
    clock = _Clock()
    layout = {**TAILRL_ACTION_LAYOUT, "tailrl_max_executed_action_horizon": 7}
    session = TailRLCollectionSession(
        broker=_Broker(),
        controller=MockControllerAdapter(clock=clock),
        logger=JsonlCollectionLogger(tmp_path / "collection.jsonl"),
        round_id="round-1",
        policy_version="policy-1",
        protocol_metadata={
            "tailrl_backend": "flow_sde",
            "policy_version": "policy-1",
            "preprocessing_version": "pre-v1",
            "action_normalization_id": "norm-v1",
            "sampler_version": "sampler-v1",
            **layout,
        },
        clock=clock,
        wall_clock=lambda: 100.0,
    )
    session.start_attempt("group-a", "fixture-a", reset_confirmed=True)
    decision = {
        **_tailrl_decision(),
        "maximum_executed_action_shape": [7, 14],
    }
    session.record_policy_decision(
        decision,
        observation_ref=_observation_ref(),
        chunk_metadata={"chunk_id": 7, "chunk_index": 0, "generation": 2},
    )
    with pytest.raises(ValueError, match="locked server layout"):
        session.record_policy_decision(
            {**decision, "decision_id": "wrong-layout", "maximum_executed_action_shape": [25, 14]},
            observation_ref=_observation_ref(),
            chunk_metadata={"chunk_id": 8, "chunk_index": 0, "generation": 2},
        )
    session.close()

    records = _records(tmp_path)
    opened = next(record for record in records if record["record_type"] == "collection_opened")
    saved = next(record for record in records if record["record_type"] == "policy_decision")
    assert opened["action_layout"] == layout
    assert saved["action_layout"] == layout


@pytest.mark.parametrize(
    ("progress", "score"),
    list(STAGED_TERMINAL_V1_SCORES.items()),
)
def test_all_six_staged_terminal_levels_can_be_added_after_end(tmp_path, progress, score):
    clock = _Clock()
    session, _ = _session(tmp_path, MockControllerAdapter(clock=clock), clock)
    session.start_attempt("group-a", "fixture-a", reset_confirmed=True)
    reason = EndReason.SUCCESS if progress is StagedProgress.RELEASED_AND_STABLE else EndReason.FAILURE

    attempt = session.end_attempt(
        reason,
        boundary_observation_ref=_observation_ref(boundary=True),
        timestamp=clock.advance(),
    )
    assert session.snapshot().terminal_annotation_pending
    annotation = session.annotate_terminal(
        progress,
        attempt_number=attempt,
        annotator="reviewer",
        timestamp=clock.advance(),
    )

    assert annotation.reward == score
    assert annotation.progress is progress
    assert not session.snapshot().terminal_annotation_pending


def test_terminal_reason_and_staged_success_must_agree(tmp_path):
    clock = _Clock()
    session, _ = _session(tmp_path, MockControllerAdapter(clock=clock), clock)
    session.start_attempt("group-a", "fixture-a", reset_confirmed=True)
    session.end_attempt(
        EndReason.TIMEOUT,
        boundary_observation_ref=_observation_ref(boundary=True),
        timestamp=clock.advance(),
    )

    with pytest.raises(ValueError, match="SUCCESS requires"):
        session.annotate_terminal(StagedProgress.RELEASED_AND_STABLE, timestamp=clock.advance())


def test_mock_human_command_is_only_read_after_ack(tmp_path):
    clock = _Clock()
    controller = MockControllerAdapter(clock=clock)
    session, _ = _session(tmp_path, controller, clock)
    session.start_attempt("group-a", "fixture-a", reset_confirmed=True)
    controller.queue_human_command([0.1, 0.2], command_timestamp=clock.advance())

    with pytest.raises(RuntimeError, match="only valid"):
        session.read_human_command({})

    session.request_takeover(timestamp=clock.advance())
    controller.acknowledge_next(
        effective_at=clock.advance(),
        effective_command_seq=session.state_machine.next_command_id,
    )
    session.poll_controller(boundary_observation_provider=lambda: _observation_ref(boundary=True))
    command = session.read_human_command({"qpos": np.zeros(14)})
    assert command.action == [0.1, 0.2]


def test_first_takeover_score_is_not_overwritten_by_later_assisted_success(tmp_path):
    clock = _Clock()
    controller = MockControllerAdapter(clock=clock)
    session, _ = _session(tmp_path, controller, clock)
    session.start_attempt("group-a", "fixture-a", reset_confirmed=True)

    session.request_takeover(timestamp=clock.advance())
    controller.acknowledge_next(
        effective_at=clock.advance(),
        effective_command_seq=session.state_machine.next_command_id,
    )
    session.poll_controller(boundary_observation_provider=lambda: _observation_ref(boundary=True))
    frozen_boundary = session.state_machine.autonomous_boundary
    assert frozen_boundary is not None
    assert session.snapshot().terminal_annotation_pending

    annotation = session.annotate_terminal(
        StagedProgress.PARTIALLY_INSERTED,
        timestamp=clock.advance(),
    )
    assert annotation.reward == 0.6
    assert annotation.autonomous_boundary_reason.value == "first_human"
    assert annotation.autonomous_boundary_timestamp == frozen_boundary.timestamp
    assert annotation.physical_end_reason is None

    session.end_attempt(
        EndReason.SUCCESS,
        boundary_observation_ref=_observation_ref(boundary=True),
        timestamp=clock.advance(),
    )
    assert session.state_machine.autonomous_boundary == frozen_boundary
    replacement = session.annotate_terminal(
        StagedProgress.PARTIALLY_INSERTED,
        timestamp=clock.advance(),
    )
    assert replacement.reward == 0.6
    assert replacement.physical_end_reason is EndReason.SUCCESS
    completed_at_takeover = session.annotate_terminal(
        StagedProgress.RELEASED_AND_STABLE,
        timestamp=clock.advance(),
    )
    assert completed_at_takeover.reward == 1.0

    session.close()
    ended = next(record for record in _records(tmp_path) if record["record_type"] == "attempt_ended")
    assert ended["assisted_success"] is True
    assert ended["autonomous_success"] is False
    assert ended["autonomous_boundary"]["reason"] == "first_human"


def test_first_human_boundary_may_be_scored_as_already_released_and_stable(tmp_path):
    clock = _Clock()
    controller = MockControllerAdapter(clock=clock)
    session, _ = _session(tmp_path, controller, clock)
    session.start_attempt("group-a", "fixture-a", reset_confirmed=True)
    session.request_takeover(timestamp=clock.advance())
    controller.acknowledge_next(
        effective_at=clock.advance(),
        effective_command_seq=session.state_machine.next_command_id,
    )
    session.poll_controller(boundary_observation_provider=lambda: _observation_ref(boundary=True))

    annotation = session.annotate_terminal(
        StagedProgress.RELEASED_AND_STABLE,
        timestamp=clock.advance(),
    )
    assert annotation.reward == 1.0
    session.end_attempt(
        EndReason.SUCCESS,
        boundary_observation_ref=_observation_ref(boundary=True),
        timestamp=clock.advance(),
    )
    session.close()

    records = _records(tmp_path)
    annotation_record = next(record for record in records if record["record_type"] == "terminal_annotation")
    ended = next(record for record in records if record["record_type"] == "attempt_ended")
    assert annotation_record["autonomous_success"] is True
    assert ended["autonomous_success"] is True
    assert ended["assisted_success"] is True


def test_correction_quality_review_is_explicit_and_auditable(tmp_path):
    clock = _Clock()
    controller = MockControllerAdapter(clock=clock)
    session, _ = _session(tmp_path, controller, clock)
    session.start_attempt("group-a", "fixture-a", reset_confirmed=True)
    request = session.request_takeover(timestamp=clock.advance())
    controller.acknowledge_next(
        effective_at=clock.advance(),
        effective_command_seq=session.state_machine.next_command_id,
    )
    session.poll_controller(boundary_observation_provider=lambda: _observation_ref(boundary=True))

    assert request.intervention_id is not None
    session.mark_correction(request.intervention_id, valid=False, exclusion_reason="operator_mistake")
    reviewed = session.state_machine.interventions[-1]
    assert reviewed.correction_valid is False
    assert reviewed.exclusion_reason == "operator_mistake"
    session.mark_correction(request.intervention_id, valid=True)
    replaced = session.state_machine.interventions[-1]
    assert replaced.correction_valid is True
    assert replaced.exclusion_reason is None
    session.close()
    audits = [record for record in _records(tmp_path) if record["record_type"] == "correction_reviewed"]
    assert [record["review_revision"] for record in audits] == [1, 2]
    assert audits[0]["replaces_review_revision"] is None
    assert audits[0]["replacement"] is False
    assert audits[0]["intervention"]["correction_valid"] is False
    assert audits[1]["replaces_review_revision"] == 1
    assert audits[1]["replacement"] is True
    assert audits[1]["intervention"]["correction_valid"] is True


def test_mismatched_controller_ack_does_not_apply_transition(tmp_path):
    clock = _Clock()
    controller = MockControllerAdapter(clock=clock)
    session, broker = _session(tmp_path, controller, clock)
    session.start_attempt("group-a", "fixture-a", reset_confirmed=True)
    session.request_takeover(timestamp=clock.advance())
    controller.queue_confirmation(
        ControllerConfirmation(
            request_id=999,
            target_state=ControlState.HUMAN,
            effective_at=clock.advance(),
            effective_command_seq=session.state_machine.next_command_id,
        )
    )

    with pytest.raises(ValueError, match="pending request"):
        session.poll_controller(boundary_observation_provider=lambda: _observation_ref(boundary=True))
    assert broker.generation == 1


def test_failed_start_reservation_permanently_occupies_member_slot(tmp_path):
    clock = _Clock()
    session, _ = _session(tmp_path, MockControllerAdapter(clock=clock), clock)

    with pytest.raises(ValueError, match="explicitly confirmed"):
        session.start_attempt("group-a", "fixture-a", reset_confirmed=False)
    assert session.ledger.group_progress("group-a").reserved_members == 1
    failed_snapshot = session.snapshot()
    assert failed_snapshot.group_id == "group-a"
    assert failed_snapshot.group_reserved_members == 1
    assert failed_snapshot.member_index == 0

    session.start_attempt("group-a", "fixture-a", reset_confirmed=True)
    assert session.current_identity.member_index == 1
    session.close()
    records = _records(tmp_path)
    failed = next(record for record in records if record["record_type"] == "attempt_start_failed")
    started = next(record for record in records if record["record_type"] == "attempt_started")
    assert failed["member_index"] == 0
    assert started["member_index"] == 1


def test_ever_intervened_persists_after_policy_return_and_resets_next_attempt(tmp_path):
    clock = _Clock()
    controller = MockControllerAdapter(clock=clock)
    session, _ = _session(tmp_path, controller, clock)
    session.start_attempt("group-a", "fixture-a", reset_confirmed=True)

    session.request_takeover(timestamp=clock.advance())
    controller.acknowledge_next(
        effective_at=clock.advance(),
        effective_command_seq=session.state_machine.next_command_id,
    )
    session.poll_controller(boundary_observation_provider=lambda: _observation_ref(boundary=True))
    session.record_step(
        observation_timestamp=clock.advance(),
        command_timestamp=clock.advance(),
        source=ControlSource.HUMAN,
        raw_prediction=None,
        executed_command=np.zeros(14),
        action_conversion={"name": "human"},
        chunk_metadata=None,
        observation_ref=_observation_ref(human=True),
    )

    session.request_policy_return(timestamp=clock.advance())
    controller.acknowledge_next(
        effective_at=clock.advance(),
        effective_command_seq=session.state_machine.next_command_id,
    )
    session.poll_controller(boundary_observation_provider=lambda: _observation_ref(boundary=True))
    session.accept_policy_observation(clock.advance())
    session.record_policy_decision(
        _tailrl_decision("decision-returned"),
        observation_ref=_observation_ref(),
        chunk_metadata={"chunk_id": 8, "chunk_index": 0, "generation": 2},
    )
    session.record_step(
        observation_timestamp=clock.advance(),
        command_timestamp=clock.advance(),
        source=ControlSource.POLICY,
        raw_prediction=np.zeros(14),
        executed_command=np.zeros(14),
        action_conversion={"name": "policy"},
        chunk_metadata={
            "decision_id": "decision-returned",
            "chunk_id": 8,
            "chunk_index": 0,
            "generation": 2,
        },
        observation_ref=_observation_ref(),
    )
    session.end_attempt(
        EndReason.SUCCESS,
        boundary_observation_ref=_observation_ref(boundary=True),
        timestamp=clock.advance(),
    )
    session.annotate_terminal(StagedProgress.PARTIALLY_INSERTED, timestamp=clock.advance())

    session.start_attempt("group-a", "fixture-a", reset_confirmed=True)
    session.record_policy_decision(
        _tailrl_decision("decision-next"),
        observation_ref=_observation_ref(),
        chunk_metadata={"chunk_id": 9, "chunk_index": 0, "generation": 3},
    )
    session.record_step(
        observation_timestamp=clock.advance(),
        command_timestamp=clock.advance(),
        source=ControlSource.POLICY,
        raw_prediction=np.zeros(14),
        executed_command=np.zeros(14),
        action_conversion={"name": "policy"},
        chunk_metadata={
            "decision_id": "decision-next",
            "chunk_id": 9,
            "chunk_index": 0,
            "generation": 3,
        },
        observation_ref=_observation_ref(),
    )
    session.close()

    steps = [record for record in _records(tmp_path) if record["record_type"] == "control_step"]
    assert [step["ever_intervened"] for step in steps] == [True, True, False]


def _transition_command(request: StateChangeRequest, sequence: int, timestamp: float) -> ControllerCommand:
    intent_source = "hold" if sequence == 1 else "alignment"
    phase = "standby" if sequence == 1 else "ready_for_commit"
    hardware_apply = {
        "source": intent_source,
        "bridge_command_sequence": sequence,
        "driver_boot_ids": {"left": "1" * 32, "right": "2" * 32},
        "driver_ack_receipt_monotonic": {"left": timestamp, "right": timestamp},
        "active_master_sides": [],
        "master_jointctrl_returned": False,
        "ack_semantics": (
            "both_puppet_sdk_writes_returned_without_exception_no_master_position_write_not_physical_settle"
        ),
    }
    return ControllerCommand(
        action=np.zeros(14),
        command_timestamp=timestamp,
        conversion={
            "name": "piper_transition_hold_alignment",
            "transition_sequence": sequence,
            "transition_command_id": (f"transition:{request.attempt_number}:{request.request_id}:{sequence}"),
            "observation_timestamp": timestamp - 0.001,
            "phase": phase,
            "intent_source": intent_source,
            "request_id": request.request_id,
            "attempt_number": request.attempt_number,
            "requested_command_seq": request.requested_command_seq,
            "intervention_id": request.intervention_id,
            "training_eligible": False,
            "correction_exclusion_reason": "transition_control",
            "hardware_apply": hardware_apply,
        },
    )


class _ExternalTransitionController:
    available = True
    status = "external-transition-test"
    executes_human_commands = True
    executes_transition_commands = True
    supports_policy_return = False

    def __init__(self, clock: _Clock) -> None:
        self.clock = clock
        self.request = None
        self.audit = []
        self.ready = False
        self.produced_watermark = 0

    def connect(self) -> None:
        pass

    def close(self) -> None:
        pass

    def request_state_change(self, request: StateChangeRequest) -> None:
        self.request = request
        self.push_transition(1)

    def push_transition(self, sequence: int) -> ControllerCommand:
        command = _transition_command(self.request, sequence, self.clock.advance())
        self.audit.append(command)
        self.produced_watermark = sequence
        return command

    def poll_confirmation(self):
        if not self.ready:
            return None
        return ControllerConfirmation(
            request_id=self.request.request_id,
            target_state=ControlState.HUMAN,
            effective_at=self.clock(),
            effective_command_seq=self.request.requested_command_seq,
        )

    def confirmation_applied(self, confirmation):
        if self.produced_watermark < 2:
            self.push_transition(2)
        return ControllerConfirmation(
            request_id=confirmation.request_id,
            target_state=confirmation.target_state,
            effective_at=self.clock.advance(),
            effective_command_seq=confirmation.effective_command_seq,
            transition_watermark=2,
        )

    def drain_transition_hardware_commands(self):
        result = tuple(self.audit)
        self.audit.clear()
        return result

    def read_transition_command(self, observation):
        del observation
        raise AssertionError("not used")

    def read_human_command(self, observation):
        del observation
        raise AssertionError("not used")


def test_fast_ready_drains_transition_tail_before_human_effective(tmp_path) -> None:
    clock = _Clock()
    controller = _ExternalTransitionController(clock)
    session, _ = _session(tmp_path, controller, clock)
    session.start_attempt("group-a", "fixture-a", reset_confirmed=True)
    request = session.request_takeover(
        timestamp=clock.advance(),
        boundary_observation_provider=lambda: _observation_ref(boundary=True),
    )
    controller.ready = True

    confirmation = session.poll_controller()

    assert confirmation is not None
    assert confirmation.effective_command_seq == session.state_machine.next_command_id == 0
    assert session.snapshot().state is ControlState.HUMAN
    boundary = session.state_machine.autonomous_boundary
    assert boundary is not None
    assert boundary.hardware_command_id == f"transition:1:{request.request_id}:1"
    records = _records(tmp_path)
    record_types = [record["record_type"] for record in records]
    first_audit = record_types.index("transition_hardware_command")
    effective = record_types.index("control_effective")
    assert first_audit < effective
    audits = [record for record in records if record["record_type"] == "transition_hardware_command"]
    assert [record["transition_sequence"] for record in audits] == [1, 2]
    assert records[effective]["transition_watermark"] == 2


def test_transition_samples_advance_human_effective_command_boundary(tmp_path) -> None:
    clock = _Clock()
    controller = _ExternalTransitionController(clock)
    session, _ = _session(tmp_path, controller, clock)
    session.start_attempt("group-a", "fixture-a", reset_confirmed=True)
    identity = session.current_identity
    assert identity is not None
    session.request_takeover(
        timestamp=clock.advance(),
        boundary_observation_provider=lambda: _observation_ref(boundary=True),
    )
    session.drain_transition_hardware_audit()
    first = _transition_command(controller.request, 1, clock.advance())
    second = _transition_command(controller.request, 2, clock.advance())
    for index, command in enumerate((first, second)):
        if index == 1:
            controller.audit.append(command)
            controller.produced_watermark = 2
            session.drain_transition_hardware_audit()
        reference = _observation_ref()
        reference["kind"] = f"transition_control_{identity.episode_id}"
        reference["inference_index"] = index
        session.record_step(
            observation_timestamp=command.command_timestamp - 0.0005,
            command_timestamp=command.command_timestamp,
            source=ControlSource.TRANSITION,
            raw_prediction=None,
            executed_command=command.action,
            action_conversion=command.conversion,
            chunk_metadata=None,
            observation_ref=reference,
        )
    controller.ready = True

    confirmation = session.poll_controller()

    assert confirmation is not None
    assert confirmation.effective_command_seq == 2
    assert session.state_machine.next_command_id == 2


def test_immediate_end_seals_transition_audit_without_sample_or_human_effective(tmp_path) -> None:
    clock = _Clock()
    controller = _ExternalTransitionController(clock)
    session, _ = _session(tmp_path, controller, clock)
    session.start_attempt("group-a", "fixture-a", reset_confirmed=True)
    request = session.request_takeover(
        timestamp=clock.advance(),
        boundary_observation_provider=lambda: _observation_ref(boundary=True),
    )
    watermark = session.drain_transition_hardware_audit()
    hold_ack = {
        "protocol_version": "tailrl_piper_bridge_v4",
        "message_type": "hold_ack",
        "phase": "fault",
        "fault": "client hold: immediate end",
        "reason": "immediate end",
        "ack_timestamp": clock.advance(),
        "last_transition_sequence": watermark,
        "last_bridge_command_sequence": watermark,
        "hardware_fail_closed": True,
        "ack_semantics": "hardware_fail_closed_returned_without_exception",
        "active_sides": ["right"],
        "request_id": request.request_id,
        "attempt_number": request.attempt_number,
        "target_state": "human",
        "requested_command_seq": request.requested_command_seq,
        "intervention_id": request.intervention_id,
    }
    session.seal_transition_audit_hold(
        final_transition_sequence=watermark,
        hold_ack=hold_ack,
    )
    session.end_attempt(EndReason.FAILURE, timestamp=clock.advance())

    records = _records(tmp_path)
    assert not any(record["record_type"] == "control_step" for record in records)
    assert not any(record["record_type"] == "control_effective" for record in records)
    seal = next(record for record in records if record["record_type"] == "transition_audit_sealed")
    assert seal["final_transition_sequence"] == watermark == 1
    assert seal["request_id"] == request.request_id
    assert seal["hold_ack"]["hardware_fail_closed"] is True


def test_zero_write_hold_seal_is_not_an_intervention(tmp_path) -> None:
    class _ZeroWriteController(_ExternalTransitionController):
        def request_state_change(self, request: StateChangeRequest) -> None:
            self.request = request

    clock = _Clock()
    controller = _ZeroWriteController(clock)
    session, _ = _session(tmp_path, controller, clock)
    session.start_attempt("group-a", "fixture-a", reset_confirmed=True)
    request = session.request_takeover(
        timestamp=clock.advance(),
        boundary_observation_provider=lambda: _observation_ref(boundary=True),
    )
    hold_ack = {
        "protocol_version": "tailrl_piper_bridge_v4",
        "message_type": "hold_ack",
        "phase": "fault",
        "fault": "client hold: immediate end",
        "reason": "immediate end",
        "ack_timestamp": clock.advance(),
        "last_transition_sequence": 0,
        "last_bridge_command_sequence": 0,
        "hardware_fail_closed": True,
        "ack_semantics": "hardware_fail_closed_returned_without_exception",
        "active_sides": ["right"],
        "request_id": request.request_id,
        "attempt_number": request.attempt_number,
        "target_state": "human",
        "requested_command_seq": request.requested_command_seq,
        "intervention_id": request.intervention_id,
    }
    session.seal_transition_audit_hold(final_transition_sequence=0, hold_ack=hold_ack)

    assert not session.state_machine.ever_intervened
    assert session.state_machine.autonomous_boundary is None
    session.end_attempt(
        EndReason.FAILURE,
        boundary_observation_ref=_observation_ref(boundary=True),
        timestamp=clock.advance(),
    )

    records = _records(tmp_path)
    assert not any(record["record_type"] == "transition_hardware_command" for record in records)
    seal = next(record for record in records if record["record_type"] == "transition_audit_sealed")
    assert seal["final_transition_sequence"] == 0


def test_transition_audit_logger_failure_keeps_command_for_retry(tmp_path) -> None:
    class _FailFirstTransitionLogger(JsonlCollectionLogger):
        def __init__(self, path) -> None:
            super().__init__(path)
            self.failed = False

        def emit(self, record_type: str, **payload) -> None:
            if record_type == "transition_hardware_command" and not self.failed:
                self.failed = True
                raise OSError("injected transition audit flush failure")
            super().emit(record_type, **payload)

    clock = _Clock()
    controller = _ExternalTransitionController(clock)
    logger = _FailFirstTransitionLogger(tmp_path / "collection.jsonl")
    session, _ = _session(tmp_path, controller, clock, logger=logger)
    session.start_attempt("group-a", "fixture-a", reset_confirmed=True)
    session.request_takeover(
        timestamp=clock.advance(),
        boundary_observation_provider=lambda: _observation_ref(boundary=True),
    )

    with pytest.raises(OSError, match="injected"):
        session.drain_transition_hardware_audit()
    assert session.drain_transition_hardware_audit() == 1

    records = _records(tmp_path)
    audits = [record for record in records if record["record_type"] == "transition_hardware_command"]
    boundaries = [record for record in records if record["record_type"] == "autonomous_boundary_sealed"]
    assert len(audits) == 1
    assert len(boundaries) == 1


def test_boundary_seal_logger_failure_is_retried_without_duplicate_audit(tmp_path) -> None:
    class _FailFirstBoundaryLogger(JsonlCollectionLogger):
        def __init__(self, path) -> None:
            super().__init__(path)
            self.failed = False

        def emit(self, record_type: str, **payload) -> None:
            if record_type == "autonomous_boundary_sealed" and not self.failed:
                self.failed = True
                raise OSError("injected boundary seal flush failure")
            super().emit(record_type, **payload)

    clock = _Clock()
    controller = _ExternalTransitionController(clock)
    logger = _FailFirstBoundaryLogger(tmp_path / "collection.jsonl")
    session, _ = _session(tmp_path, controller, clock, logger=logger)
    session.start_attempt("group-a", "fixture-a", reset_confirmed=True)
    session.request_takeover(
        timestamp=clock.advance(),
        boundary_observation_provider=lambda: _observation_ref(boundary=True),
    )

    with pytest.raises(OSError, match="injected"):
        session.drain_transition_hardware_audit()
    assert session.drain_transition_hardware_audit() == 1

    records = _records(tmp_path)
    assert sum(record["record_type"] == "transition_hardware_command" for record in records) == 1
    assert sum(record["record_type"] == "autonomous_boundary_sealed" for record in records) == 1
