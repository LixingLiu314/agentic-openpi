"""Pure-Python control handover state machine for TailRL data collection.

The state machine deliberately separates a *request* from the controller's
acknowledgement.  A request moves the public state to :class:`ControlState.TRANSITION`;
only :meth:`InterventionStateMachine.confirm_state_change` makes HUMAN, POLICY,
RESET, or STOPPED effective.  Commands are always labelled with their actual
source rather than inferred from the requested target.

This module has no robot, ROS, or UI dependency.  Hardware adapters are
expected to forward UI/physical-button requests, acknowledge them at a command
boundary, and persist the returned immutable records.
"""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from dataclasses import replace
from enum import StrEnum
import math
import time
from typing import Any, ClassVar

from openpi.training.tailrl.schema import ControlSource


class ControlState(StrEnum):
    """Operator-visible controller state."""

    POLICY = "policy"
    HUMAN = "human"
    TRANSITION = "transition"
    RESET = "reset"
    STOPPED = "stopped"


class EndReason(StrEnum):
    """Episode-ending events; intervention is intentionally not an end reason."""

    SUCCESS = "success"
    FAILURE = "failure"
    TIMEOUT = "timeout"
    DATA_TRUNCATION = "data_truncation"
    DEVICE_INTERRUPTION = "device_interruption"
    OPERATOR_STOP = "operator_stop"


class AutonomousBoundaryReason(StrEnum):
    """Why the immutable autonomous-attempt boundary was captured."""

    FIRST_HUMAN = "first_human"
    SUCCESS = "success"
    FAILURE = "failure"
    TIMEOUT = "timeout"
    DATA_TRUNCATION = "data_truncation"
    DEVICE_INTERRUPTION = "device_interruption"
    OPERATOR_STOP = "operator_stop"


@dataclass(frozen=True)
class StateChangeRequest:
    """A requested, but not necessarily effective, control-state change."""

    request_id: int
    attempt_number: int
    from_state: ControlState
    target_state: ControlState
    intervention_id: str | None
    requested_at: float
    requested_command_seq: int
    reason: str | None
    generation_token: int


@dataclass(frozen=True)
class ConfirmedStateChange:
    """Request and acknowledgement metadata for an effective state change."""

    request_id: int
    attempt_number: int
    from_state: ControlState
    target_state: ControlState
    intervention_id: str | None
    requested_at: float
    effective_at: float
    requested_command_seq: int
    effective_command_seq: int
    reason: str | None
    generation_token: int


@dataclass(frozen=True)
class AutonomousBoundary:
    """First immutable end of the autonomous prefix of an attempt."""

    attempt_number: int
    reason: AutonomousBoundaryReason
    timestamp: float
    command_seq: int
    intervention_id: str | None
    request_id: int | None
    requested_at: float | None
    requested_command_seq: int | None
    hardware_command_id: str | None = None


@dataclass(frozen=True)
class InterventionRecord:
    """One effective HUMAN segment and its correction-quality review."""

    intervention_id: str
    attempt_number: int
    request_id: int
    requested_at: float
    effective_at: float
    requested_command_seq: int
    effective_command_seq: int
    ended_at: float | None = None
    ended_command_seq: int | None = None
    correction_valid: bool | None = None
    exclusion_reason: str | None = None


@dataclass(frozen=True)
class CommandRecord:
    """One command actually emitted by the controller."""

    command_id: int
    attempt_number: int
    observation_timestamp: float
    command_timestamp: float
    control_source: ControlSource
    executed_action: Any
    intervention_id: str | None
    ever_intervened: bool
    policy_raw_action: Any | None
    action_conversion: Mapping[str, Any] | None
    policy_generation_token: int | None
    policy_chunk_id: int | None
    policy_chunk_index: int | None
    correction_valid: bool | None
    correction_exclusion_reason: str | None


@dataclass(frozen=True)
class ResetTransaction:
    """Identity frozen before the first physical RESET command is emitted."""

    reset_transaction_id: str
    attempt_number: int
    reset_config_id: str
    reset_config_hash: str
    bridge_epoch: str
    reset_source_session: str
    started_at: float
    first_command_id: int


@dataclass(frozen=True)
class ResetCompletion:
    """Exact final watermark of a successfully applied RESET transaction."""

    transaction: ResetTransaction
    completed_at: float
    step_count: int
    final_command_id: int
    final_source_sequence: int
    final_bridge_command_sequence: int
    final_action: Any


@dataclass(frozen=True)
class ResetFailure:
    """Terminal failure for a reserved RESET slot; the attempt number is spent."""

    transaction: ResetTransaction
    failed_at: float
    error: str
    step_count: int
    last_command_id: int | None
    last_source_sequence: int | None
    last_bridge_command_sequence: int | None


@dataclass(frozen=True)
class PolicyResumeProof:
    """Durable proof that POLICY applied the post-RESET no-motion seed."""

    transaction: ResetTransaction
    recorded_at: float
    policy_source_session: str
    policy_source_sequence: int
    publish_monotonic_seconds: float
    ack_receipt_monotonic_seconds: float
    bridge_command_sequence: int
    policy_apply_ack: Any
    seed_action: Any
    pre_seed_qpos: Any
    pre_seed_observation_ref: Any


@dataclass(frozen=True)
class PolicyResumeFailure:
    """Terminal post-RESET activation failure; its reserved attempt is spent."""

    transaction: ResetTransaction
    failed_at: float
    error: str
    stage: str


@dataclass(frozen=True)
class EndEvent:
    """A terminal task event, kept separate from handover events."""

    attempt_number: int
    reason: EndReason
    timestamp: float
    command_seq: int
    ever_intervened: bool


@dataclass(frozen=True)
class PolicyInferenceTicket:
    """Generation-scoped permission for one asynchronous policy inference."""

    inference_id: int
    attempt_number: int
    generation_token: int
    observation_timestamp: float
    requested_at: float


@dataclass(frozen=True)
class PolicyChunk:
    """Accepted policy result, including how much of the chunk was consumed."""

    chunk_id: int
    inference_id: int
    attempt_number: int
    generation_token: int
    observation_timestamp: float
    completed_at: float
    actions: tuple[Any, ...]
    consumed_count: int = 0

    @property
    def remaining_actions(self) -> tuple[Any, ...]:
        return self.actions[self.consumed_count :]


@dataclass(frozen=True)
class QueuedPolicyAction:
    """A policy action removed from a currently valid chunk."""

    action: Any
    chunk_id: int
    chunk_index: int
    generation_token: int
    observation_timestamp: float


@dataclass(frozen=True)
class CancelledPolicyChunk:
    """Unexecuted suffix discarded at a control/generation boundary."""

    chunk_id: int
    generation_token: int
    actions: tuple[Any, ...]
    executed_prefix_length: int
    cancelled_suffix: tuple[Any, ...]
    cancelled_at: float
    command_seq: int
    reason: str


@dataclass(frozen=True)
class RejectedPolicyResult:
    """Diagnostic for an asynchronous result that was not installed."""

    inference_id: int
    generation_token: int
    rejected_at: float
    reason: str


class InterventionStateMachine:
    """Request/acknowledgement state machine for one or more attempts.

    ``command_seq`` denotes the controller command boundary associated with an
    event.  Callers may use zero-based or one-based IDs, but command records
    themselves must be strictly increasing.  The default first command ID is
    zero.
    """

    _ALLOWED_TARGETS: ClassVar[dict[ControlState, frozenset[ControlState]]] = {
        ControlState.POLICY: frozenset({ControlState.HUMAN, ControlState.RESET, ControlState.STOPPED}),
        ControlState.HUMAN: frozenset({ControlState.POLICY, ControlState.RESET, ControlState.STOPPED}),
        ControlState.RESET: frozenset({ControlState.POLICY, ControlState.STOPPED}),
        ControlState.STOPPED: frozenset({ControlState.RESET}),
    }

    def __init__(
        self,
        *,
        debounce_seconds: float = 0.25,
        clock: Callable[[], float] = time.monotonic,
        first_command_id: int = 0,
        initial_state: ControlState | str = ControlState.RESET,
    ) -> None:
        if isinstance(debounce_seconds, bool) or not isinstance(debounce_seconds, int | float):
            raise TypeError("debounce_seconds must be a finite real number")
        if not math.isfinite(debounce_seconds) or debounce_seconds < 0:
            raise ValueError("debounce_seconds must be finite and non-negative")
        if not callable(clock):
            raise TypeError("clock must be callable")
        if isinstance(first_command_id, bool) or not isinstance(first_command_id, int) or first_command_id < 0:
            raise ValueError("first_command_id must be a non-negative integer")
        state = self._as_state(initial_state)
        if state not in (ControlState.RESET, ControlState.STOPPED):
            raise ValueError("initial_state must be RESET or STOPPED")

        self._clock = clock
        self._debounce_seconds = float(debounce_seconds)
        self._state = state
        self._stable_state = state
        self._pending_request: StateChangeRequest | None = None
        self._request_counter = 0
        self._last_toggle_at: float | None = None

        self._attempt_number = 0
        self._attempt_active = False
        self._reserved_attempt_number: int | None = None
        self._reset_transaction: ResetTransaction | None = None
        self._reset_completion: ResetCompletion | None = None
        self._reset_failure: ResetFailure | None = None
        self._policy_resume_proof: PolicyResumeProof | None = None
        self._policy_resume_failure: PolicyResumeFailure | None = None
        self._reset_failure_latched = False
        self._reset_command_ids: list[int] = []
        self._reset_transactions: list[ResetTransaction] = []
        self._reset_completions: list[ResetCompletion] = []
        self._reset_failures: list[ResetFailure] = []
        self._policy_resume_proofs: list[PolicyResumeProof] = []
        self._policy_resume_failures: list[PolicyResumeFailure] = []
        self._ever_intervened = False
        self._autonomous_boundary: AutonomousBoundary | None = None
        self._autonomous_boundaries: list[AutonomousBoundary] = []
        self._active_intervention_id: str | None = None
        self._intervention_counter = 0
        self._end_event: EndEvent | None = None
        self._end_events: list[EndEvent] = []

        self._next_command_id = first_command_id
        self._commands: list[CommandRecord] = []
        self._requests: list[StateChangeRequest] = []
        self._state_changes: list[ConfirmedStateChange] = []
        self._interventions: list[InterventionRecord] = []

        self._generation_token = 0
        self._fresh_observation_not_before: float | None = None
        self._inference_counter = 0
        self._issued_inferences: dict[int, PolicyInferenceTicket] = {}
        self._latest_installed_inference_id: int | None = None
        self._chunk_counter = 0
        self._policy_chunks: list[PolicyChunk] = []
        self._active_chunk_index: int | None = None
        self._cancelled_chunks: list[CancelledPolicyChunk] = []
        self._rejected_results: list[RejectedPolicyResult] = []

    @property
    def state(self) -> ControlState:
        return self._state

    @property
    def stable_state(self) -> ControlState:
        """Last confirmed state while a request may display TRANSITION."""

        return self._stable_state

    @property
    def pending_request(self) -> StateChangeRequest | None:
        return self._pending_request

    @property
    def attempt_number(self) -> int:
        return self._attempt_number

    @property
    def attempt_active(self) -> bool:
        return self._attempt_active

    @property
    def reserved_attempt_number(self) -> int | None:
        return self._reserved_attempt_number

    @property
    def reset_transaction(self) -> ResetTransaction | None:
        return self._reset_transaction

    @property
    def reset_completion(self) -> ResetCompletion | None:
        return self._reset_completion

    @property
    def reset_failure(self) -> ResetFailure | None:
        return self._reset_failure

    @property
    def policy_resume_proof(self) -> PolicyResumeProof | None:
        return self._policy_resume_proof

    @property
    def policy_resume_failure(self) -> PolicyResumeFailure | None:
        return self._policy_resume_failure

    @property
    def reset_transactions(self) -> tuple[ResetTransaction, ...]:
        return tuple(self._reset_transactions)

    @property
    def reset_completions(self) -> tuple[ResetCompletion, ...]:
        return tuple(self._reset_completions)

    @property
    def reset_failures(self) -> tuple[ResetFailure, ...]:
        return tuple(self._reset_failures)

    @property
    def policy_resume_proofs(self) -> tuple[PolicyResumeProof, ...]:
        return tuple(self._policy_resume_proofs)

    @property
    def policy_resume_failures(self) -> tuple[PolicyResumeFailure, ...]:
        return tuple(self._policy_resume_failures)

    @property
    def ever_intervened(self) -> bool:
        return self._ever_intervened

    @property
    def autonomous_boundary(self) -> AutonomousBoundary | None:
        return self._autonomous_boundary

    @property
    def autonomous_boundaries(self) -> tuple[AutonomousBoundary, ...]:
        return tuple(self._autonomous_boundaries)

    @property
    def active_intervention_id(self) -> str | None:
        return self._active_intervention_id

    @property
    def end_event(self) -> EndEvent | None:
        return self._end_event

    @property
    def end_events(self) -> tuple[EndEvent, ...]:
        return tuple(self._end_events)

    @property
    def generation_token(self) -> int:
        return self._generation_token

    @property
    def next_command_id(self) -> int:
        return self._next_command_id

    @property
    def requires_fresh_policy_observation(self) -> bool:
        return self._fresh_observation_not_before is not None

    @property
    def requests(self) -> tuple[StateChangeRequest, ...]:
        return tuple(self._requests)

    @property
    def state_changes(self) -> tuple[ConfirmedStateChange, ...]:
        return tuple(self._state_changes)

    @property
    def interventions(self) -> tuple[InterventionRecord, ...]:
        return tuple(self._interventions)

    @property
    def commands(self) -> tuple[CommandRecord, ...]:
        return tuple(self._commands)

    @property
    def policy_chunks(self) -> tuple[PolicyChunk, ...]:
        return tuple(self._policy_chunks)

    @property
    def cancelled_policy_chunks(self) -> tuple[CancelledPolicyChunk, ...]:
        return tuple(self._cancelled_chunks)

    @property
    def rejected_policy_results(self) -> tuple[RejectedPolicyResult, ...]:
        return tuple(self._rejected_results)

    def start_attempt(self, *, timestamp: float | None = None, command_seq: int | None = None) -> int:
        """Leave RESET and start a new POLICY attempt from a fresh observation.

        RESET is required so an old attempt cannot accidentally clear
        ``ever_intervened`` merely by calling this method again.
        """

        if self._reserved_attempt_number is not None:
            raise RuntimeError("a reserved attempt must use start_reserved_attempt")
        if self._state is not ControlState.RESET or self._pending_request is not None:
            raise RuntimeError("a new attempt can only start from confirmed RESET")
        when = self._timestamp(timestamp)
        sequence = self._sequence(command_seq)
        self._attempt_number += 1
        return self._activate_attempt(timestamp=when, command_seq=sequence)

    def reserve_attempt_number(self) -> int:
        """Spend the next attempt number before RESET I/O can fail.

        Reservation is deliberately irreversible.  A failed RESET clears the
        pending handle, but the monotonically increasing attempt number is
        never decremented or reused.
        """

        if self._attempt_active:
            raise RuntimeError("cannot reserve an attempt while another attempt is active")
        if self._reset_failure_latched:
            raise RuntimeError("RESET failure is latched; a new collection session is required")
        if self._pending_request is not None:
            raise RuntimeError("cannot reserve an attempt during a state change")
        if self._reserved_attempt_number is not None:
            raise RuntimeError("an attempt number is already reserved")
        if self._state not in (ControlState.RESET, ControlState.STOPPED):
            raise RuntimeError("an attempt can only be reserved from RESET or STOPPED")
        self._attempt_number += 1
        self._reserved_attempt_number = self._attempt_number
        self._reset_transaction = None
        self._reset_completion = None
        self._reset_failure = None
        self._policy_resume_proof = None
        self._policy_resume_failure = None
        self._reset_command_ids = []
        self._ever_intervened = False
        self._autonomous_boundary = None
        self._active_intervention_id = None
        self._end_event = None
        return self._attempt_number

    def begin_reset(
        self,
        *,
        attempt_number: int,
        reset_transaction_id: str,
        reset_config_id: str,
        reset_config_hash: str,
        bridge_epoch: str,
        reset_source_session: str,
        timestamp: float | None = None,
    ) -> ResetTransaction:
        """Open the one RESET transaction bound to a reserved attempt."""

        if attempt_number != self._reserved_attempt_number:
            raise ValueError(f"reserved attempt number is {self._reserved_attempt_number}, got {attempt_number!r}")
        if self._reset_transaction is not None:
            raise RuntimeError("the reserved attempt already has a RESET transaction")
        if self._state not in (ControlState.RESET, ControlState.STOPPED) or self._pending_request is not None:
            raise RuntimeError("RESET can only begin from a stable RESET or STOPPED state")
        when = self._timestamp(timestamp)
        for value, name in (
            (reset_transaction_id, "reset_transaction_id"),
            (reset_config_id, "reset_config_id"),
            (bridge_epoch, "bridge_epoch"),
            (reset_source_session, "reset_source_session"),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if (
            not isinstance(reset_config_hash, str)
            or len(reset_config_hash) != 64
            or any(character not in "0123456789abcdef" for character in reset_config_hash)
        ):
            raise ValueError("reset_config_hash must be a lowercase SHA-256 hex digest")
        self._state = ControlState.RESET
        self._stable_state = ControlState.RESET
        transaction = ResetTransaction(
            reset_transaction_id=reset_transaction_id.strip(),
            attempt_number=attempt_number,
            reset_config_id=reset_config_id.strip(),
            reset_config_hash=reset_config_hash,
            bridge_epoch=bridge_epoch.strip(),
            reset_source_session=reset_source_session.strip(),
            started_at=when,
            first_command_id=self._next_command_id,
        )
        self._reset_transaction = transaction
        self._reset_transactions.append(transaction)
        return transaction

    def complete_reset(
        self,
        transaction: ResetTransaction,
        *,
        final_source_sequence: int,
        final_bridge_command_sequence: int,
        final_action: Any,
        completed_at: float | None = None,
    ) -> ResetCompletion:
        """Seal RESET at the exact last durable command/ACK watermark."""

        if transaction != self._reset_transaction:
            raise ValueError("RESET transaction is not the active reserved transaction")
        if self._reset_completion is not None or self._reset_failure is not None:
            raise RuntimeError("RESET transaction is already terminal")
        if not self._reset_command_ids:
            raise RuntimeError("RESET cannot complete without at least one recorded command")
        for value, name in (
            (final_source_sequence, "final_source_sequence"),
            (final_bridge_command_sequence, "final_bridge_command_sequence"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        when = self._timestamp(completed_at)
        last_command = self._commands[-1]
        if (
            last_command.command_id != self._reset_command_ids[-1]
            or last_command.control_source is not ControlSource.RESET
        ):
            raise RuntimeError("RESET final watermark is not the most recently recorded command")
        if when < last_command.command_timestamp:
            raise ValueError("RESET completion cannot precede its final command ACK")
        completion = ResetCompletion(
            transaction=transaction,
            completed_at=when,
            step_count=len(self._reset_command_ids),
            final_command_id=last_command.command_id,
            final_source_sequence=final_source_sequence,
            final_bridge_command_sequence=final_bridge_command_sequence,
            final_action=final_action,
        )
        self._reset_completion = completion
        self._reset_completions.append(completion)
        return completion

    def fail_reset(
        self,
        transaction: ResetTransaction,
        *,
        error: str,
        last_source_sequence: int | None = None,
        last_bridge_command_sequence: int | None = None,
        failed_at: float | None = None,
    ) -> ResetFailure:
        """Fail RESET terminally while keeping its attempt number spent."""

        if transaction != self._reset_transaction:
            raise ValueError("RESET transaction is not the active reserved transaction")
        if self._reset_completion is not None or self._reset_failure is not None:
            raise RuntimeError("RESET transaction is already terminal")
        if not isinstance(error, str) or not error.strip():
            raise ValueError("RESET failure error must be non-empty")
        for value, name in (
            (last_source_sequence, "last_source_sequence"),
            (last_bridge_command_sequence, "last_bridge_command_sequence"),
        ):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
                raise ValueError(f"{name} must be a positive integer or None")
        failure = ResetFailure(
            transaction=transaction,
            failed_at=self._timestamp(failed_at),
            error=error.strip(),
            step_count=len(self._reset_command_ids),
            last_command_id=self._reset_command_ids[-1] if self._reset_command_ids else None,
            last_source_sequence=last_source_sequence,
            last_bridge_command_sequence=last_bridge_command_sequence,
        )
        self._reset_failure = failure
        self._reset_failures.append(failure)
        self._reserved_attempt_number = None
        self._reset_failure_latched = True
        self._state = ControlState.STOPPED
        self._stable_state = ControlState.STOPPED
        return failure

    def record_policy_resumed_after_reset(
        self,
        transaction: ResetTransaction,
        *,
        policy_source_session: str,
        policy_source_sequence: int,
        publish_monotonic_seconds: float,
        ack_receipt_monotonic_seconds: float,
        bridge_command_sequence: int,
        policy_apply_ack: Any,
        seed_action: Any,
        pre_seed_qpos: Any,
        pre_seed_observation_ref: Any,
        recorded_at: float | None = None,
    ) -> PolicyResumeProof:
        """Seal the exact POLICY seed applied after RESET and before activation."""

        if transaction != self._reset_transaction:
            raise ValueError("POLICY resume proof does not belong to the active RESET transaction")
        if self._reset_completion is None or self._reset_failure is not None:
            raise RuntimeError("POLICY resume proof requires a successfully completed RESET")
        if self._policy_resume_proof is not None or self._policy_resume_failure is not None:
            raise RuntimeError("the post-RESET POLICY resume is already terminal")
        if not isinstance(policy_source_session, str) or not policy_source_session.strip():
            raise ValueError("policy_source_session must be a non-empty string")
        for value, name in (
            (policy_source_sequence, "policy_source_sequence"),
            (bridge_command_sequence, "bridge_command_sequence"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        published = self._timestamp(publish_monotonic_seconds)
        acknowledged = self._timestamp(ack_receipt_monotonic_seconds)
        when = self._timestamp(recorded_at)
        if published < self._reset_completion.completed_at:
            raise ValueError("POLICY resume seed publication cannot precede RESET completion")
        if acknowledged < published:
            raise ValueError("POLICY resume ACK cannot precede seed publication")
        if when < acknowledged:
            raise ValueError("POLICY resume proof cannot be recorded before its ACK")
        if bridge_command_sequence <= self._reset_completion.final_bridge_command_sequence:
            raise ValueError("POLICY resume bridge command must follow the final RESET command")
        normalized_vectors: list[tuple[float, ...]] = []
        for value, name in ((seed_action, "seed_action"), (pre_seed_qpos, "pre_seed_qpos")):
            if not isinstance(value, Iterable) or isinstance(value, str | bytes | Mapping):
                raise ValueError(f"{name} must be a finite 14-vector")
            try:
                normalized = tuple(float(item) for item in value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} must be a finite 14-vector") from exc
            if len(normalized) != 14 or not all(math.isfinite(item) for item in normalized):
                raise ValueError(f"{name} must be a finite 14-vector")
            normalized_vectors.append(normalized)
        if not isinstance(pre_seed_observation_ref, Mapping):
            raise ValueError("pre_seed_observation_ref must be a mapping")
        proof = PolicyResumeProof(
            transaction=transaction,
            recorded_at=when,
            policy_source_session=policy_source_session.strip(),
            policy_source_sequence=policy_source_sequence,
            publish_monotonic_seconds=published,
            ack_receipt_monotonic_seconds=acknowledged,
            bridge_command_sequence=bridge_command_sequence,
            policy_apply_ack=policy_apply_ack,
            seed_action=normalized_vectors[0],
            pre_seed_qpos=normalized_vectors[1],
            pre_seed_observation_ref=dict(pre_seed_observation_ref),
        )
        self._policy_resume_proof = proof
        self._policy_resume_proofs.append(proof)
        return proof

    def fail_policy_resume_after_reset(
        self,
        transaction: ResetTransaction,
        *,
        error: str,
        stage: str = "policy_resume",
        failed_at: float | None = None,
    ) -> PolicyResumeFailure:
        """Consume a completed RESET reservation whose activation failed.

        A failure remains terminal even when the no-motion POLICY proof was
        already recorded.  The proof establishes that one command reached
        hardware; it does not make the reserved rollout slot reusable after a
        later fresh-observation or attempt-activation failure.
        """

        if transaction != self._reset_transaction:
            raise ValueError("POLICY resume failure does not belong to the active RESET transaction")
        if self._reset_completion is None or self._reset_failure is not None:
            raise RuntimeError("POLICY resume failure requires a successfully completed RESET")
        if self._policy_resume_failure is not None:
            raise RuntimeError("the post-RESET activation is already terminal")
        if not isinstance(error, str) or not error.strip():
            raise ValueError("POLICY resume failure error must be non-empty")
        allowed_stages = {
            "policy_resume",
            "fresh_observation",
            "handler_reset",
            "attempt_activation",
        }
        if stage not in allowed_stages:
            raise ValueError(f"post-RESET activation failure stage must be one of {sorted(allowed_stages)}")
        when = self._timestamp(failed_at)
        if when < self._reset_completion.completed_at:
            raise ValueError("POLICY resume failure cannot precede RESET completion")
        failure = PolicyResumeFailure(
            transaction=transaction,
            failed_at=when,
            error=error.strip(),
            stage=stage,
        )
        self._policy_resume_failure = failure
        self._policy_resume_failures.append(failure)
        self._reserved_attempt_number = None
        self._reset_failure_latched = True
        self._state = ControlState.STOPPED
        self._stable_state = ControlState.STOPPED
        return failure

    def fail_reserved_attempt(self, attempt_number: int) -> None:
        """Consume a reservation that failed before RESET began."""

        if attempt_number != self._reserved_attempt_number:
            raise ValueError(f"reserved attempt number is {self._reserved_attempt_number}, got {attempt_number!r}")
        if self._reset_transaction is not None:
            raise RuntimeError("an opened RESET transaction must use fail_reset")
        self._reserved_attempt_number = None
        self._reset_failure_latched = True
        self._state = ControlState.STOPPED
        self._stable_state = ControlState.STOPPED

    def start_reserved_attempt(
        self,
        attempt_number: int,
        *,
        timestamp: float | None = None,
        command_seq: int | None = None,
    ) -> int:
        """Activate a reservation only after its RESET completion was sealed."""

        if attempt_number != self._reserved_attempt_number:
            raise ValueError(f"reserved attempt number is {self._reserved_attempt_number}, got {attempt_number!r}")
        if self._reset_transaction is None or self._reset_completion is None:
            raise RuntimeError("a reserved attempt requires a completed RESET transaction")
        if self._reset_failure is not None:
            raise RuntimeError("a failed RESET transaction cannot start an attempt")
        if self._policy_resume_failure is not None:
            raise RuntimeError("a failed post-RESET POLICY resume cannot start an attempt")
        if self._policy_resume_proof is None:
            raise RuntimeError("a reserved attempt requires durable post-RESET POLICY resume proof")
        if self._state is not ControlState.RESET or self._pending_request is not None:
            raise RuntimeError("a reserved attempt can only start from stable RESET")
        when = self._timestamp(timestamp)
        sequence = self._sequence(command_seq)
        return self._activate_attempt(timestamp=when, command_seq=sequence)

    def _activate_attempt(self, *, timestamp: float, command_seq: int) -> int:
        """Enter POLICY without allocating another attempt number."""

        self._attempt_active = True
        self._ever_intervened = False
        self._autonomous_boundary = None
        self._active_intervention_id = None
        self._end_event = None
        self._state = ControlState.POLICY
        self._stable_state = ControlState.POLICY
        self._last_toggle_at = None
        self._reserved_attempt_number = None
        self._invalidate_policy(reason="new_attempt", timestamp=timestamp, command_seq=command_seq)
        self._fresh_observation_not_before = timestamp
        return self._generation_token

    def request_toggle(
        self,
        *,
        timestamp: float | None = None,
        command_seq: int | None = None,
        reason: str | None = "operator_toggle",
    ) -> StateChangeRequest | None:
        """Debounced POLICY/HUMAN toggle; ``None`` means a bounced event."""

        when = self._timestamp(timestamp)
        if self._last_toggle_at is not None:
            elapsed = when - self._last_toggle_at
            if elapsed < 0:
                raise ValueError("toggle timestamps must be monotonic")
            if elapsed < self._debounce_seconds:
                return None
        if self._pending_request is not None:
            raise RuntimeError("a state-change request is already pending")
        if self._stable_state is ControlState.POLICY:
            target = ControlState.HUMAN
        elif self._stable_state is ControlState.HUMAN:
            target = ControlState.POLICY
        else:
            raise RuntimeError("toggle is only available from POLICY or HUMAN")
        self._last_toggle_at = when
        return self.request_state(target, timestamp=when, command_seq=command_seq, reason=reason)

    def request_state(
        self,
        target_state: ControlState | str,
        *,
        timestamp: float | None = None,
        command_seq: int | None = None,
        reason: str | None = None,
    ) -> StateChangeRequest:
        """Request a control change and enter TRANSITION until acknowledged."""

        if self._pending_request is not None:
            raise RuntimeError("a state-change request is already pending")
        source = self._stable_state
        target = self._as_state(target_state)
        if target is ControlState.TRANSITION:
            raise ValueError("TRANSITION is entered by a request, not requested as a target")
        if target not in self._ALLOWED_TARGETS[source]:
            raise ValueError(f"state change {source.value} -> {target.value} is not allowed")
        if target in (ControlState.HUMAN, ControlState.POLICY) and not self._attempt_active:
            raise RuntimeError("POLICY/HUMAN changes require an active attempt")

        when = self._timestamp(timestamp)
        sequence = self._sequence(command_seq)
        intervention_id: str | None = None
        if target is ControlState.HUMAN:
            self._intervention_counter += 1
            intervention_id = f"intervention-{self._attempt_number}-{self._intervention_counter}"

        self._request_counter += 1
        request = StateChangeRequest(
            request_id=self._request_counter,
            attempt_number=self._attempt_number,
            from_state=source,
            target_state=target,
            intervention_id=intervention_id,
            requested_at=when,
            requested_command_seq=sequence,
            reason=reason,
            generation_token=self._generation_token,
        )
        self._pending_request = request
        self._requests.append(request)
        self._state = ControlState.TRANSITION
        return request

    def cancel_state_change(self) -> StateChangeRequest:
        """Cancel an unacknowledged request and restore the confirmed state."""

        if self._pending_request is None:
            raise RuntimeError("no state-change request is pending")
        request = self._pending_request
        self._pending_request = None
        self._state = self._stable_state
        return request

    def confirm_state_change(
        self,
        request_id: int,
        *,
        effective_at: float | None = None,
        effective_command_seq: int | None = None,
    ) -> ConfirmedStateChange:
        """Acknowledge a request at the controller's actual command boundary."""

        request = self._pending_request
        if request is None:
            raise RuntimeError("no state-change request is pending")
        if isinstance(request_id, bool) or request_id != request.request_id:
            raise ValueError(f"pending request id is {request.request_id}, got {request_id!r}")
        when = self._timestamp(effective_at)
        sequence = self._sequence(effective_command_seq)
        if when < request.requested_at:
            raise ValueError("effective_at cannot precede requested_at")
        if sequence < request.requested_command_seq:
            raise ValueError("effective_command_seq cannot precede requested_command_seq")
        if request.target_state is ControlState.HUMAN:
            boundary = self._autonomous_boundary
            if (
                boundary is not None
                and boundary.reason is AutonomousBoundaryReason.FIRST_HUMAN
                and boundary.request_id == request.request_id
            ):
                if boundary.intervention_id != request.intervention_id:
                    raise RuntimeError("HUMAN confirmation does not match the sealed TRANSITION boundary")
                if when < boundary.timestamp or sequence < boundary.command_seq:
                    raise ValueError("HUMAN confirmation cannot precede the first applied TRANSITION command")

        target = request.target_state
        source = request.from_state
        self._pending_request = None
        self._state = target
        self._stable_state = target

        if source is ControlState.HUMAN and target is not ControlState.HUMAN:
            self._close_active_intervention(timestamp=when, command_seq=sequence)

        if target is ControlState.HUMAN:
            self._invalidate_policy(reason="entered_human", timestamp=when, command_seq=sequence)
            self._begin_intervention(request, effective_at=when, effective_command_seq=sequence)
        elif target is ControlState.POLICY:
            self._invalidate_policy(reason="entered_policy", timestamp=when, command_seq=sequence)
            self._fresh_observation_not_before = when
        elif target is ControlState.RESET:
            self._invalidate_policy(reason="entered_reset", timestamp=when, command_seq=sequence)
            self._attempt_active = False
        elif target is ControlState.STOPPED:
            self._invalidate_policy(reason="entered_stopped", timestamp=when, command_seq=sequence)
            self._attempt_active = False

        change = ConfirmedStateChange(
            request_id=request.request_id,
            attempt_number=request.attempt_number,
            from_state=source,
            target_state=target,
            intervention_id=request.intervention_id,
            requested_at=request.requested_at,
            effective_at=when,
            requested_command_seq=request.requested_command_seq,
            effective_command_seq=sequence,
            reason=request.reason,
            generation_token=self._generation_token,
        )
        self._state_changes.append(change)
        return change

    def begin_policy_inference(
        self,
        *,
        observation_timestamp: float,
        requested_at: float | None = None,
    ) -> PolicyInferenceTicket:
        """Issue a generation-bound ticket for asynchronous policy inference."""

        if self._state is not ControlState.POLICY or self._pending_request is not None or not self._attempt_active:
            raise RuntimeError("policy inference requires an active, confirmed POLICY state")
        observation_time = self._timestamp(observation_timestamp)
        if self._fresh_observation_not_before is not None and observation_time < self._fresh_observation_not_before:
            raise ValueError(
                "observation predates the latest POLICY boundary; acquire a fresh observation before inference"
            )
        self._inference_counter += 1
        ticket = PolicyInferenceTicket(
            inference_id=self._inference_counter,
            attempt_number=self._attempt_number,
            generation_token=self._generation_token,
            observation_timestamp=observation_time,
            requested_at=self._timestamp(requested_at),
        )
        self._issued_inferences[ticket.inference_id] = ticket
        return ticket

    def submit_policy_result(
        self,
        ticket: PolicyInferenceTicket,
        actions: Iterable[Any],
        *,
        completed_at: float | None = None,
        command_seq: int | None = None,
    ) -> PolicyChunk | None:
        """Install a current result or safely reject a stale asynchronous result."""

        when = self._timestamp(completed_at)
        issued = self._issued_inferences.pop(ticket.inference_id, None)
        rejection_reason: str | None = None
        if issued != ticket:
            rejection_reason = "unknown_or_already_consumed_ticket"
        elif ticket.generation_token != self._generation_token:
            rejection_reason = "stale_generation"
        elif ticket.attempt_number != self._attempt_number:
            rejection_reason = "stale_attempt"
        elif self._state is not ControlState.POLICY or self._pending_request is not None:
            rejection_reason = "policy_not_effective"
        elif (
            self._latest_installed_inference_id is not None
            and ticket.inference_id < self._latest_installed_inference_id
        ):
            rejection_reason = "superseded_inference"
        elif (
            self._fresh_observation_not_before is not None
            and ticket.observation_timestamp < self._fresh_observation_not_before
        ):
            rejection_reason = "stale_observation"

        if rejection_reason is not None:
            self._rejected_results.append(
                RejectedPolicyResult(
                    inference_id=ticket.inference_id,
                    generation_token=ticket.generation_token,
                    rejected_at=when,
                    reason=rejection_reason,
                )
            )
            return None

        action_tuple = tuple(actions)
        if not action_tuple:
            raise ValueError("a policy chunk must contain at least one action")
        sequence = self._sequence(command_seq)
        self._cancel_active_chunk(timestamp=when, command_seq=sequence, reason="policy_chunk_replaced")
        self._chunk_counter += 1
        chunk = PolicyChunk(
            chunk_id=self._chunk_counter,
            inference_id=ticket.inference_id,
            attempt_number=ticket.attempt_number,
            generation_token=ticket.generation_token,
            observation_timestamp=ticket.observation_timestamp,
            completed_at=when,
            actions=action_tuple,
        )
        self._policy_chunks.append(chunk)
        self._active_chunk_index = len(self._policy_chunks) - 1
        self._latest_installed_inference_id = ticket.inference_id
        self._fresh_observation_not_before = None
        return chunk

    def consume_policy_action(self) -> QueuedPolicyAction:
        """Remove and return the next action from the valid policy chunk."""

        if self._state is not ControlState.POLICY or self._pending_request is not None:
            raise RuntimeError("policy actions can only be consumed in confirmed POLICY state")
        if self._active_chunk_index is None:
            raise RuntimeError("no policy action chunk is available")
        chunk = self._policy_chunks[self._active_chunk_index]
        if chunk.generation_token != self._generation_token or not chunk.remaining_actions:
            raise RuntimeError("the active policy action chunk is stale or exhausted")
        chunk_index = chunk.consumed_count
        queued = QueuedPolicyAction(
            action=chunk.actions[chunk_index],
            chunk_id=chunk.chunk_id,
            chunk_index=chunk_index,
            generation_token=chunk.generation_token,
            observation_timestamp=chunk.observation_timestamp,
        )
        updated = replace(chunk, consumed_count=chunk_index + 1)
        self._policy_chunks[self._active_chunk_index] = updated
        if not updated.remaining_actions:
            self._active_chunk_index = None
        return queued

    def record_command(
        self,
        *,
        observation_timestamp: float,
        command_timestamp: float,
        control_source: ControlSource | ControlState | str,
        executed_action: Any,
        command_id: int | None = None,
        policy_raw_action: Any | None = None,
        action_conversion: Mapping[str, Any] | None = None,
        queued_policy_action: QueuedPolicyAction | None = None,
    ) -> CommandRecord:
        """Record the actual source and action of one emitted command."""

        source = self._as_source(control_source)
        self._validate_source_for_state(source)
        observation_time = self._timestamp(observation_timestamp)
        command_time = self._timestamp(command_timestamp)
        if command_time < observation_time:
            raise ValueError("command_timestamp cannot precede observation_timestamp")

        if command_id is None:
            actual_command_id = self._next_command_id
        else:
            actual_command_id = self._sequence(command_id)
            if actual_command_id < self._next_command_id:
                raise ValueError(f"command_id must be at least {self._next_command_id}, got {actual_command_id}")
        generation: int | None = None
        chunk_id: int | None = None
        chunk_index: int | None = None
        if queued_policy_action is not None:
            if source is not ControlSource.POLICY:
                raise ValueError("queued_policy_action is only valid for POLICY commands")
            if queued_policy_action.generation_token != self._generation_token:
                raise ValueError("queued_policy_action has a stale generation token")
            generation = queued_policy_action.generation_token
            chunk_id = queued_policy_action.chunk_id
            chunk_index = queued_policy_action.chunk_index
            if policy_raw_action is None:
                policy_raw_action = queued_policy_action.action

        conversion = dict(action_conversion) if action_conversion is not None else None

        intervention_id = self._active_intervention_id if source is ControlSource.HUMAN else None
        if source is ControlSource.TRANSITION:
            request = self._pending_request
            if request is None:  # pragma: no cover - enforced by source/state validation
                raise RuntimeError("TRANSITION command has no pending request")
            if request.target_state is ControlState.HUMAN:
                if command_time < request.requested_at or actual_command_id < request.requested_command_seq:
                    raise ValueError("TRANSITION command cannot precede its HUMAN request boundary")
                intervention_id = request.intervention_id
                if intervention_id is None:  # pragma: no cover - request construction invariant
                    raise RuntimeError("pending HUMAN transition has no intervention_id")
                if self._autonomous_boundary is None:
                    raise RuntimeError("a TRANSITION sample cannot precede the first proven hardware transition ACK")
            else:
                intervention_id = self._active_intervention_id
        if source is ControlSource.HUMAN:
            correction_valid, exclusion_reason = self._active_correction_quality()
        elif source is ControlSource.TRANSITION:
            correction_valid, exclusion_reason = False, "transition_control"
        elif source is ControlSource.RESET:
            if self._reset_transaction is None or self._reset_completion is not None or self._reset_failure is not None:
                raise RuntimeError("RESET commands require an active non-terminal RESET transaction")
            if actual_command_id < self._reset_transaction.first_command_id:
                raise ValueError("RESET command precedes its transaction command boundary")
            correction_valid, exclusion_reason = False, "reset_control"
        else:
            correction_valid, exclusion_reason = False, "policy_control"

        record = CommandRecord(
            command_id=actual_command_id,
            attempt_number=self._attempt_number,
            observation_timestamp=observation_time,
            command_timestamp=command_time,
            control_source=source,
            executed_action=executed_action,
            intervention_id=intervention_id,
            ever_intervened=self._ever_intervened,
            policy_raw_action=policy_raw_action,
            action_conversion=conversion,
            policy_generation_token=generation,
            policy_chunk_id=chunk_id,
            policy_chunk_index=chunk_index,
            correction_valid=correction_valid,
            correction_exclusion_reason=exclusion_reason,
        )
        self._next_command_id = actual_command_id + 1
        self._commands.append(record)
        if source is ControlSource.RESET:
            self._reset_command_ids.append(actual_command_id)
        return record

    def record_transition_hardware_boundary(
        self,
        *,
        request_id: int,
        observation_timestamp: float,
        command_timestamp: float,
        hardware_command_id: str,
    ) -> AutonomousBoundary:
        """Latch the first proven POLICY-to-HUMAN hardware write."""

        request = self._pending_request
        if request is None or request.target_state is not ControlState.HUMAN:
            raise RuntimeError("TRANSITION hardware command requires a pending HUMAN request")
        if isinstance(request_id, bool) or request_id != request.request_id:
            raise ValueError("TRANSITION hardware command request_id does not match the pending request")
        observation_time = self._timestamp(observation_timestamp)
        command_time = self._timestamp(command_timestamp)
        if observation_time < request.requested_at or command_time < observation_time:
            raise ValueError("TRANSITION hardware command predates its request/observation boundary")
        if not isinstance(hardware_command_id, str) or not hardware_command_id.strip():
            raise ValueError("TRANSITION hardware command_id must be non-empty")
        if self._autonomous_boundary is not None:
            return self._autonomous_boundary
        intervention_id = request.intervention_id
        if intervention_id is None:  # pragma: no cover - request construction invariant
            raise RuntimeError("pending HUMAN transition has no intervention_id")
        self._ever_intervened = True
        boundary = AutonomousBoundary(
            attempt_number=self._attempt_number,
            reason=AutonomousBoundaryReason.FIRST_HUMAN,
            timestamp=command_time,
            command_seq=request.requested_command_seq,
            intervention_id=intervention_id,
            request_id=request.request_id,
            requested_at=request.requested_at,
            requested_command_seq=request.requested_command_seq,
            hardware_command_id=hardware_command_id.strip(),
        )
        self._autonomous_boundary = boundary
        self._autonomous_boundaries.append(boundary)
        return boundary

    def mark_correction(
        self,
        intervention_id: str,
        *,
        valid: bool,
        exclusion_reason: str | None = None,
    ) -> InterventionRecord:
        """Review one HUMAN segment and propagate quality to its commands."""

        if not isinstance(valid, bool):
            raise TypeError("valid must be a bool")
        if exclusion_reason is not None and not isinstance(exclusion_reason, str):
            raise TypeError("exclusion_reason must be a string or None")
        if valid and exclusion_reason is not None:
            raise ValueError("a valid correction cannot have an exclusion_reason")
        if not valid and (exclusion_reason is None or not exclusion_reason.strip()):
            raise ValueError("an invalid correction requires a non-empty exclusion_reason")

        for index, intervention in enumerate(self._interventions):
            if intervention.intervention_id != intervention_id:
                continue
            updated = replace(
                intervention,
                correction_valid=valid,
                exclusion_reason=exclusion_reason,
            )
            self._interventions[index] = updated
            for command_index, command in enumerate(self._commands):
                if command.intervention_id == intervention_id and command.control_source is ControlSource.HUMAN:
                    self._commands[command_index] = replace(
                        command,
                        correction_valid=valid,
                        correction_exclusion_reason=exclusion_reason,
                    )
            return updated
        raise KeyError(f"unknown intervention_id {intervention_id!r}")

    def end_attempt(
        self,
        reason: EndReason | str,
        *,
        timestamp: float | None = None,
        command_seq: int | None = None,
    ) -> EndEvent:
        """Record a task terminal event without manufacturing an intervention."""

        if not self._attempt_active:
            raise RuntimeError("no attempt is active")
        if self._end_event is not None:
            raise RuntimeError("the attempt already has an end event")
        end_reason = self._as_end_reason(reason)
        when = self._timestamp(timestamp)
        sequence = self._sequence(command_seq)

        if self._pending_request is not None:
            self._pending_request = None
        self._close_active_intervention(timestamp=when, command_seq=sequence)
        if self._autonomous_boundary is None:
            boundary = AutonomousBoundary(
                attempt_number=self._attempt_number,
                reason=AutonomousBoundaryReason(end_reason.value),
                timestamp=when,
                command_seq=sequence,
                intervention_id=None,
                request_id=None,
                requested_at=None,
                requested_command_seq=None,
            )
            self._autonomous_boundary = boundary
            self._autonomous_boundaries.append(boundary)
        event = EndEvent(
            attempt_number=self._attempt_number,
            reason=end_reason,
            timestamp=when,
            command_seq=sequence,
            ever_intervened=self._ever_intervened,
        )
        self._end_event = event
        self._end_events.append(event)
        self._attempt_active = False
        self._state = ControlState.STOPPED
        self._stable_state = ControlState.STOPPED
        self._invalidate_policy(reason=f"attempt_ended:{end_reason.value}", timestamp=when, command_seq=sequence)
        return event

    def _begin_intervention(
        self,
        request: StateChangeRequest,
        *,
        effective_at: float,
        effective_command_seq: int,
    ) -> None:
        if self._active_intervention_id is not None:
            raise RuntimeError("an intervention is already active")
        intervention_id = request.intervention_id
        if intervention_id is None:
            raise RuntimeError("a HUMAN request is missing intervention_id")
        intervention = InterventionRecord(
            intervention_id=intervention_id,
            attempt_number=self._attempt_number,
            request_id=request.request_id,
            requested_at=request.requested_at,
            effective_at=effective_at,
            requested_command_seq=request.requested_command_seq,
            effective_command_seq=effective_command_seq,
        )
        self._interventions.append(intervention)
        self._active_intervention_id = intervention_id
        self._ever_intervened = True
        if self._autonomous_boundary is None:
            boundary = AutonomousBoundary(
                attempt_number=self._attempt_number,
                reason=AutonomousBoundaryReason.FIRST_HUMAN,
                timestamp=effective_at,
                command_seq=effective_command_seq,
                intervention_id=intervention_id,
                request_id=request.request_id,
                requested_at=request.requested_at,
                requested_command_seq=request.requested_command_seq,
            )
            self._autonomous_boundary = boundary
            self._autonomous_boundaries.append(boundary)

    def _close_active_intervention(self, *, timestamp: float, command_seq: int) -> None:
        if self._active_intervention_id is None:
            return
        for index, intervention in enumerate(self._interventions):
            if intervention.intervention_id == self._active_intervention_id:
                self._interventions[index] = replace(
                    intervention,
                    ended_at=timestamp,
                    ended_command_seq=command_seq,
                )
                self._active_intervention_id = None
                return
        raise RuntimeError("active intervention record is missing")

    def _active_correction_quality(self) -> tuple[bool | None, str | None]:
        if self._active_intervention_id is None:
            raise RuntimeError("a HUMAN command requires an active intervention")
        for intervention in reversed(self._interventions):
            if intervention.intervention_id == self._active_intervention_id:
                return intervention.correction_valid, intervention.exclusion_reason
        raise RuntimeError("active intervention record is missing")

    def _invalidate_policy(self, *, reason: str, timestamp: float, command_seq: int) -> None:
        self._cancel_active_chunk(timestamp=timestamp, command_seq=command_seq, reason=reason)
        self._generation_token += 1
        self._latest_installed_inference_id = None
        self._fresh_observation_not_before = None

    def _cancel_active_chunk(self, *, timestamp: float, command_seq: int, reason: str) -> None:
        if self._active_chunk_index is None:
            return
        chunk = self._policy_chunks[self._active_chunk_index]
        suffix = chunk.remaining_actions
        if suffix:
            self._cancelled_chunks.append(
                CancelledPolicyChunk(
                    chunk_id=chunk.chunk_id,
                    generation_token=chunk.generation_token,
                    actions=chunk.actions,
                    executed_prefix_length=chunk.consumed_count,
                    cancelled_suffix=suffix,
                    cancelled_at=timestamp,
                    command_seq=command_seq,
                    reason=reason,
                )
            )
        self._active_chunk_index = None

    def _validate_source_for_state(self, source: ControlSource) -> None:
        if self._state is ControlState.STOPPED:
            raise RuntimeError("commands cannot be recorded while STOPPED")
        if self._state is ControlState.TRANSITION:
            request = self._pending_request
            if request is None:
                raise RuntimeError("TRANSITION has no pending request")
            previous_source = ControlSource(request.from_state.value)
            if source not in (previous_source, ControlSource.TRANSITION):
                raise ValueError(f"actual source during transition must be {previous_source.value} or transition")
            return
        expected = ControlSource(self._state.value)
        if source is not expected:
            raise ValueError(f"actual source {source.value} is inconsistent with state {self._state.value}")

    def _timestamp(self, value: float | None) -> float:
        result = self._clock() if value is None else value
        if isinstance(result, bool) or not isinstance(result, int | float) or not math.isfinite(result) or result < 0:
            raise ValueError("timestamps must be finite non-negative real numbers")
        return float(result)

    def _sequence(self, value: int | None) -> int:
        result = self._next_command_id if value is None else value
        if isinstance(result, bool) or not isinstance(result, int) or result < 0:
            raise ValueError("command_seq must be a non-negative integer")
        return result

    @staticmethod
    def _as_state(value: ControlState | str) -> ControlState:
        try:
            return ControlState(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid control state {value!r}") from exc

    @staticmethod
    def _as_source(value: ControlSource | ControlState | str) -> ControlSource:
        if value in (ControlState.STOPPED, ControlSource.STOPPED, "stopped"):
            raise ValueError("STOPPED is not a command source")
        try:
            return ControlSource(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid control source {value!r}") from exc

    @staticmethod
    def _as_end_reason(value: EndReason | str) -> EndReason:
        try:
            return EndReason(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid end reason {value!r}") from exc


__all__ = [
    "AutonomousBoundary",
    "AutonomousBoundaryReason",
    "CancelledPolicyChunk",
    "CommandRecord",
    "ConfirmedStateChange",
    "ControlSource",
    "ControlState",
    "EndEvent",
    "EndReason",
    "InterventionRecord",
    "InterventionStateMachine",
    "PolicyChunk",
    "PolicyInferenceTicket",
    "PolicyResumeFailure",
    "PolicyResumeProof",
    "QueuedPolicyAction",
    "RejectedPolicyResult",
    "ResetCompletion",
    "ResetFailure",
    "ResetTransaction",
    "StateChangeRequest",
]
