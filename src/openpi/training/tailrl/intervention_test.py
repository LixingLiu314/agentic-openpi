import pytest

from openpi.training.tailrl import intervention as _intervention


def _start(machine: _intervention.InterventionStateMachine) -> None:
    machine.start_attempt(timestamp=1.0, command_seq=0)


def _confirm_toggle(
    machine: _intervention.InterventionStateMachine,
    *,
    requested_at: float,
    effective_at: float,
    requested_command_seq: int,
    effective_command_seq: int,
) -> _intervention.ConfirmedStateChange:
    request = machine.request_toggle(timestamp=requested_at, command_seq=requested_command_seq)
    assert request is not None
    return machine.confirm_state_change(
        request.request_id,
        effective_at=effective_at,
        effective_command_seq=effective_command_seq,
    )


def test_request_and_acknowledgement_are_distinct_and_auditable() -> None:
    machine = _intervention.InterventionStateMachine(debounce_seconds=0.1)
    _start(machine)

    request = machine.request_toggle(timestamp=2.0, command_seq=7)

    assert request is not None
    assert request.from_state is _intervention.ControlState.POLICY
    assert request.target_state is _intervention.ControlState.HUMAN
    assert request.intervention_id == "intervention-1-1"
    assert request.requested_at == 2.0
    assert request.requested_command_seq == 7
    assert machine.state is _intervention.ControlState.TRANSITION
    assert machine.stable_state is _intervention.ControlState.POLICY
    assert not machine.ever_intervened
    assert machine.autonomous_boundary is None

    # The policy can remain the actual source until the controller acknowledges
    # the handover; a transition hold is recorded as TRANSITION, never HUMAN.
    policy_command = machine.record_command(
        command_id=7,
        observation_timestamp=2.01,
        command_timestamp=2.02,
        control_source=_intervention.ControlSource.POLICY,
        executed_action="policy-prefix",
    )
    machine.record_transition_hardware_boundary(
        request_id=request.request_id,
        observation_timestamp=2.02,
        command_timestamp=2.03,
        hardware_command_id="transition:1:1:1",
    )
    hold_command = machine.record_command(
        command_id=8,
        observation_timestamp=2.02,
        command_timestamp=2.03,
        control_source=_intervention.ControlSource.TRANSITION,
        executed_action="hold",
    )
    assert policy_command.control_source is _intervention.ControlSource.POLICY
    assert hold_command.correction_valid is False
    assert hold_command.correction_exclusion_reason == "transition_control"

    change = machine.confirm_state_change(
        request.request_id,
        effective_at=2.1,
        effective_command_seq=9,
    )

    assert machine.state is _intervention.ControlState.HUMAN
    assert change.requested_at == 2.0
    assert change.effective_at == 2.1
    assert change.requested_command_seq == 7
    assert change.effective_command_seq == 9
    assert machine.ever_intervened
    assert machine.autonomous_boundary == _intervention.AutonomousBoundary(
        attempt_number=1,
        reason=_intervention.AutonomousBoundaryReason.FIRST_HUMAN,
        timestamp=2.03,
        command_seq=7,
        intervention_id=request.intervention_id,
        request_id=request.request_id,
        requested_at=2.0,
        requested_command_seq=7,
        hardware_command_id="transition:1:1:1",
    )


def test_toggle_debounce_ignores_key_repeat_without_confirming_human() -> None:
    machine = _intervention.InterventionStateMachine(debounce_seconds=0.25)
    _start(machine)

    first = machine.request_toggle(timestamp=2.0, command_seq=1)
    bounced = machine.request_toggle(timestamp=2.1, command_seq=1)

    assert first is not None
    assert bounced is None
    assert len(machine.requests) == 1
    assert machine.state is _intervention.ControlState.TRANSITION
    assert not machine.ever_intervened
    with pytest.raises(RuntimeError, match="already pending"):
        machine.request_toggle(timestamp=2.3, command_seq=1)


def test_first_human_boundary_is_immutable_and_ever_intervened_survives_handback() -> None:
    machine = _intervention.InterventionStateMachine(debounce_seconds=0.0)
    _start(machine)
    _confirm_toggle(
        machine,
        requested_at=2.0,
        effective_at=2.1,
        requested_command_seq=3,
        effective_command_seq=4,
    )
    first_boundary = machine.autonomous_boundary

    _confirm_toggle(
        machine,
        requested_at=3.0,
        effective_at=3.1,
        requested_command_seq=8,
        effective_command_seq=9,
    )
    assert machine.state is _intervention.ControlState.POLICY
    assert machine.ever_intervened

    post_handover = machine.record_command(
        command_id=9,
        observation_timestamp=3.2,
        command_timestamp=3.3,
        control_source="policy",
        executed_action="new-policy-action",
    )
    assert post_handover.control_source is _intervention.ControlSource.POLICY
    assert post_handover.intervention_id is None
    assert post_handover.ever_intervened
    assert post_handover.correction_valid is False

    _confirm_toggle(
        machine,
        requested_at=4.0,
        effective_at=4.1,
        requested_command_seq=10,
        effective_command_seq=11,
    )
    assert len(machine.interventions) == 2
    assert machine.autonomous_boundary == first_boundary

    reset = machine.request_state(_intervention.ControlState.RESET, timestamp=5.0, command_seq=12)
    machine.confirm_state_change(reset.request_id, effective_at=5.1, effective_command_seq=13)
    assert machine.ever_intervened  # RESET alone must not erase episode history.

    machine.start_attempt(timestamp=6.0, command_seq=14)
    assert machine.state is _intervention.ControlState.POLICY
    assert not machine.ever_intervened
    assert machine.autonomous_boundary is None


def test_generation_cancels_chunk_and_stale_async_result_then_requires_fresh_observation() -> None:
    machine = _intervention.InterventionStateMachine(debounce_seconds=0.0)
    _start(machine)
    original_generation = machine.generation_token
    ticket = machine.begin_policy_inference(observation_timestamp=1.1, requested_at=1.2)
    late_ticket = machine.begin_policy_inference(observation_timestamp=1.2, requested_at=1.3)
    chunk = machine.submit_policy_result(ticket, ["a0", "a1", "a2"], completed_at=1.4, command_seq=0)
    assert chunk is not None
    first_action = machine.consume_policy_action()
    assert first_action.action == "a0"

    takeover = machine.request_toggle(timestamp=2.0, command_seq=1)
    assert takeover is not None
    with pytest.raises(RuntimeError, match="confirmed POLICY"):
        machine.consume_policy_action()
    machine.confirm_state_change(takeover.request_id, effective_at=2.1, effective_command_seq=2)

    assert machine.generation_token == original_generation + 1
    assert len(machine.cancelled_policy_chunks) == 1
    cancelled = machine.cancelled_policy_chunks[0]
    assert cancelled.executed_prefix_length == 1
    assert cancelled.cancelled_suffix == ("a1", "a2")
    assert cancelled.reason == "entered_human"
    assert machine.submit_policy_result(late_ticket, ["late"], completed_at=2.2, command_seq=2) is None
    assert machine.rejected_policy_results[-1].reason == "stale_generation"

    handback = machine.request_toggle(timestamp=3.0, command_seq=3)
    assert handback is not None
    machine.confirm_state_change(handback.request_id, effective_at=3.1, effective_command_seq=4)
    assert machine.requires_fresh_policy_observation
    with pytest.raises(ValueError, match="fresh observation"):
        machine.begin_policy_inference(observation_timestamp=3.0, requested_at=3.2)

    fresh_ticket = machine.begin_policy_inference(observation_timestamp=3.1, requested_at=3.2)
    fresh_chunk = machine.submit_policy_result(fresh_ticket, ["fresh"], completed_at=3.3, command_seq=4)
    assert fresh_chunk is not None
    assert fresh_chunk.generation_token == machine.generation_token
    assert not machine.requires_fresh_policy_observation


def test_older_same_generation_async_result_cannot_replace_a_newer_result() -> None:
    machine = _intervention.InterventionStateMachine()
    _start(machine)
    older = machine.begin_policy_inference(observation_timestamp=1.1, requested_at=1.2)
    newer = machine.begin_policy_inference(observation_timestamp=1.2, requested_at=1.3)

    installed = machine.submit_policy_result(newer, ["new"], completed_at=1.4)
    rejected = machine.submit_policy_result(older, ["old"], completed_at=1.5)

    assert installed is not None
    assert rejected is None
    assert machine.rejected_policy_results[-1].reason == "superseded_inference"
    assert machine.consume_policy_action().action == "new"


def test_command_sources_and_correction_review_are_recorded_per_command() -> None:
    machine = _intervention.InterventionStateMachine(debounce_seconds=0.0)
    _start(machine)

    ticket = machine.begin_policy_inference(observation_timestamp=1.0, requested_at=1.1)
    machine.submit_policy_result(ticket, [[0.1, 0.2]], completed_at=1.2, command_seq=0)
    queued = machine.consume_policy_action()
    policy = machine.record_command(
        command_id=0,
        observation_timestamp=1.0,
        command_timestamp=1.3,
        control_source="policy",
        executed_action=[1.0, 2.0],
        queued_policy_action=queued,
        action_conversion={"scale": 10.0},
    )
    assert policy.policy_raw_action == [0.1, 0.2]
    assert policy.policy_chunk_id == queued.chunk_id
    assert policy.action_conversion == {"scale": 10.0}
    assert policy.correction_exclusion_reason == "policy_control"

    _confirm_toggle(
        machine,
        requested_at=2.0,
        effective_at=2.1,
        requested_command_seq=1,
        effective_command_seq=1,
    )
    intervention_id = machine.active_intervention_id
    assert intervention_id is not None
    human = machine.record_command(
        command_id=1,
        observation_timestamp=2.1,
        command_timestamp=2.2,
        control_source=_intervention.ControlState.HUMAN,
        executed_action="joystick",
    )
    assert human.intervention_id == intervention_id
    assert human.ever_intervened
    assert human.correction_valid is None
    assert human.correction_exclusion_reason is None

    reviewed = machine.mark_correction(
        intervention_id,
        valid=False,
        exclusion_reason="operator_mistake",
    )
    assert not reviewed.correction_valid
    reviewed_human = machine.commands[-1]
    assert reviewed_human.correction_valid is False
    assert reviewed_human.correction_exclusion_reason == "operator_mistake"

    with pytest.raises(ValueError, match="requires a non-empty"):
        machine.mark_correction(intervention_id, valid=False)
    with pytest.raises(ValueError, match="cannot have"):
        machine.mark_correction(intervention_id, valid=True, exclusion_reason="not allowed")


def test_transition_and_reset_commands_never_become_correction_supervision() -> None:
    machine = _intervention.InterventionStateMachine(debounce_seconds=0.0)
    _start(machine)
    request = machine.request_toggle(timestamp=2.0, command_seq=0)
    assert request is not None
    machine.record_transition_hardware_boundary(
        request_id=request.request_id,
        observation_timestamp=2.0,
        command_timestamp=2.1,
        hardware_command_id="transition:1:1:1",
    )
    transition = machine.record_command(
        observation_timestamp=2.0,
        command_timestamp=2.1,
        control_source="transition",
        executed_action="hold",
    )
    assert transition.correction_valid is False
    assert transition.correction_exclusion_reason == "transition_control"
    assert transition.intervention_id == request.intervention_id
    machine.confirm_state_change(request.request_id, effective_at=2.2, effective_command_seq=1)

    reset_request = machine.request_state("reset", timestamp=3.0, command_seq=1)
    # During HUMAN -> RESET transition, HUMAN remains a truthful possible source.
    last_human = machine.record_command(
        command_id=1,
        observation_timestamp=3.0,
        command_timestamp=3.1,
        control_source="human",
        executed_action="last-human-command",
    )
    assert last_human.intervention_id is not None
    transition_out = machine.record_command(
        command_id=2,
        observation_timestamp=3.1,
        command_timestamp=3.15,
        control_source="transition",
        executed_action="handover-hold",
    )
    assert transition_out.intervention_id == last_human.intervention_id
    assert transition_out.correction_valid is False
    machine.confirm_state_change(reset_request.request_id, effective_at=3.2, effective_command_seq=3)
    reserved = machine.reserve_attempt_number()
    transaction = machine.begin_reset(
        attempt_number=reserved,
        reset_transaction_id="reset:" + "a" * 64,
        reset_config_id="fixture-b",
        reset_config_hash="b" * 64,
        bridge_epoch="c" * 32,
        reset_source_session="reset-source-1",
        timestamp=3.2,
    )
    reset = machine.record_command(
        command_id=3,
        observation_timestamp=3.2,
        command_timestamp=3.3,
        control_source="reset",
        executed_action="scene-reset",
    )
    assert reset.correction_valid is False
    assert reset.correction_exclusion_reason == "reset_control"
    completion = machine.complete_reset(
        transaction,
        final_source_sequence=1,
        final_bridge_command_sequence=9,
        final_action="scene-reset",
        completed_at=3.4,
    )
    assert completion.final_command_id == 3


def test_reset_reservation_failure_latches_stopped_and_activation_requires_completion() -> None:
    machine = _intervention.InterventionStateMachine()
    first = machine.reserve_attempt_number()
    assert first == machine.attempt_number == 1
    machine.fail_reserved_attempt(first)
    assert machine.state is _intervention.ControlState.STOPPED
    with pytest.raises(RuntimeError, match="failure is latched"):
        machine.reserve_attempt_number()

    machine = _intervention.InterventionStateMachine()
    second = machine.reserve_attempt_number()
    assert second == 1
    transaction = machine.begin_reset(
        attempt_number=second,
        reset_transaction_id="reset:" + "d" * 64,
        reset_config_id="fixture-b",
        reset_config_hash="e" * 64,
        bridge_epoch="f" * 32,
        reset_source_session="reset-source-2",
        timestamp=1.0,
    )
    with pytest.raises(RuntimeError, match="completed RESET"):
        machine.start_reserved_attempt(second, timestamp=1.1)

    command = machine.record_command(
        observation_timestamp=1.1,
        command_timestamp=1.2,
        control_source="reset",
        executed_action=[0.0] * 14,
    )
    completion = machine.complete_reset(
        transaction,
        final_source_sequence=1,
        final_bridge_command_sequence=1,
        final_action=[0.0] * 14,
        completed_at=1.3,
    )
    assert completion.final_command_id == command.command_id == 0
    machine.record_policy_resumed_after_reset(
        transaction,
        policy_source_session="tailrl_policy_source:test",
        policy_source_sequence=1,
        publish_monotonic_seconds=1.31,
        ack_receipt_monotonic_seconds=1.32,
        bridge_command_sequence=2,
        policy_apply_ack={"exact": "test-ack"},
        seed_action=[0.0] * 14,
        pre_seed_qpos=[0.0] * 14,
        pre_seed_observation_ref={"exact": "test-ref"},
        recorded_at=1.33,
    )
    generation = machine.start_reserved_attempt(second, timestamp=1.4)
    assert generation == machine.generation_token
    assert machine.attempt_number == 1
    assert machine.attempt_active
    assert machine.state is _intervention.ControlState.POLICY


def test_failed_reset_spends_attempt_number_and_cannot_activate() -> None:
    machine = _intervention.InterventionStateMachine()
    attempt = machine.reserve_attempt_number()
    transaction = machine.begin_reset(
        attempt_number=attempt,
        reset_transaction_id="reset:" + "1" * 64,
        reset_config_id="fixture-a",
        reset_config_hash="2" * 64,
        bridge_epoch="3" * 32,
        reset_source_session="reset-source",
        timestamp=1.0,
    )
    failure = machine.fail_reset(transaction, error="driver fault", failed_at=1.1)
    assert failure.transaction.attempt_number == 1
    with pytest.raises(ValueError, match="reserved attempt number"):
        machine.start_reserved_attempt(attempt, timestamp=1.2)
    assert machine.state is _intervention.ControlState.STOPPED
    with pytest.raises(RuntimeError, match="failure is latched"):
        machine.reserve_attempt_number()


def test_end_event_is_not_an_intervention_and_does_not_overwrite_first_human_boundary() -> None:
    autonomous = _intervention.InterventionStateMachine()
    _start(autonomous)
    failure = autonomous.end_attempt("failure", timestamp=2.0, command_seq=5)
    assert failure.reason is _intervention.EndReason.FAILURE
    assert failure.ever_intervened is False
    assert autonomous.interventions == ()
    assert autonomous.state is _intervention.ControlState.STOPPED
    assert autonomous.autonomous_boundary is not None
    assert autonomous.autonomous_boundary.reason is _intervention.AutonomousBoundaryReason.FAILURE

    assisted = _intervention.InterventionStateMachine(debounce_seconds=0.0)
    _start(assisted)
    _confirm_toggle(
        assisted,
        requested_at=2.0,
        effective_at=2.1,
        requested_command_seq=2,
        effective_command_seq=3,
    )
    autonomous_boundary = assisted.autonomous_boundary
    success = assisted.end_attempt("success", timestamp=4.0, command_seq=9)

    assert success.reason is _intervention.EndReason.SUCCESS
    assert success.ever_intervened
    assert assisted.autonomous_boundary == autonomous_boundary
    assert assisted.autonomous_boundary is not None
    assert assisted.autonomous_boundary.reason is _intervention.AutonomousBoundaryReason.FIRST_HUMAN
    assert assisted.interventions[0].ended_at == 4.0


def test_invalid_acknowledgement_and_mismatched_sources_fail_explicitly() -> None:
    machine = _intervention.InterventionStateMachine(debounce_seconds=0.0)
    _start(machine)
    request = machine.request_toggle(timestamp=2.0, command_seq=4)
    assert request is not None

    with pytest.raises(ValueError, match="pending request id"):
        machine.confirm_state_change(999, effective_at=2.1, effective_command_seq=5)
    with pytest.raises(ValueError, match="precede requested_at"):
        machine.confirm_state_change(request.request_id, effective_at=1.9, effective_command_seq=5)
    with pytest.raises(ValueError, match="precede requested_command_seq"):
        machine.confirm_state_change(request.request_id, effective_at=2.1, effective_command_seq=3)
    with pytest.raises(ValueError, match="must be policy or transition"):
        machine.record_command(
            observation_timestamp=2.0,
            command_timestamp=2.1,
            control_source="human",
            executed_action="not-effective-yet",
        )
