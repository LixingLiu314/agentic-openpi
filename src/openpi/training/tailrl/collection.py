"""Controller boundary and audit logging for interactive TailRL collection.

This module deliberately contains no robot or GUI code.  A UI may request a
handover, but only a :class:`ControllerAdapter` acknowledgement makes the
requested state effective.  The default adapter is explicitly unavailable so
deployments without a leader/master command source cannot accidentally label
policy commands as human corrections.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import is_dataclass
from enum import Enum
import json
import math
import pathlib
import threading
import time
from typing import Any, Protocol, runtime_checkable

import numpy as np

from openpi.training.tailrl.collection_ledger import TAILRL_GROUP_SIZE
from openpi.training.tailrl.collection_ledger import TAILRL_GROUPS_PER_ROUND
from openpi.training.tailrl.collection_ledger import AttemptIdentity
from openpi.training.tailrl.collection_ledger import RoundCollectionLedger
from openpi.training.tailrl.intervention import AutonomousBoundary
from openpi.training.tailrl.intervention import AutonomousBoundaryReason
from openpi.training.tailrl.intervention import CommandRecord
from openpi.training.tailrl.intervention import ControlState
from openpi.training.tailrl.intervention import EndReason
from openpi.training.tailrl.intervention import InterventionStateMachine
from openpi.training.tailrl.intervention import StateChangeRequest
from openpi.training.tailrl.reward import BINARY_V1
from openpi.training.tailrl.reward import STAGED_TERMINAL_V1
from openpi.training.tailrl.reward import STAGED_TERMINAL_V1_SCORES
from openpi.training.tailrl.reward import StagedProgress
from openpi.training.tailrl.schema import ControlSource

TAILRL_ACTION_LAYOUT: dict[str, int] = {
    "tailrl_network_action_horizon": 50,
    "tailrl_network_action_dim": 32,
    "tailrl_max_executed_action_horizon": 25,
    "tailrl_robot_action_dim": 14,
}
TAILRL_MAX_EXECUTION_HORIZON = 25
SUPPORTED_SCORING_VERSIONS = frozenset({STAGED_TERMINAL_V1, BINARY_V1})


class ControllerUnavailableError(RuntimeError):
    """Raised when a requested control source is not connected."""


@dataclass(frozen=True)
class ControllerConfirmation:
    """Controller acknowledgement at the command boundary where it took effect."""

    request_id: int
    target_state: ControlState
    effective_at: float
    effective_command_seq: int
    transition_watermark: int | None = None


@dataclass(frozen=True)
class ControllerCommand:
    """One command read from an effective human controller."""

    action: Any
    command_timestamp: float
    conversion: Mapping[str, Any] | None = None


@runtime_checkable
class ControllerAdapter(Protocol):
    """Boundary to a real leader/master controller implementation.

    ``request_state_change`` must not claim that a request is already
    effective.  The control loop separately polls ``poll_confirmation`` and
    applies the acknowledgement at an actual command boundary.
    """

    @property
    def available(self) -> bool: ...

    @property
    def status(self) -> str: ...

    @property
    def executes_human_commands(self) -> bool:
        """Whether HUMAN commands are executed out-of-process by the adapter."""

        ...

    @property
    def executes_transition_commands(self) -> bool:
        """Whether POLICY-to-HUMAN transition writes occur out-of-process."""

        ...

    @property
    def supports_policy_return(self) -> bool:
        """Whether this deployment supports a validated HUMAN -> POLICY handback."""

        ...

    def connect(self) -> None:
        """Acquire controller resources before a collection session is opened."""

        ...

    def close(self) -> None:
        """Release controller resources after the collection session is closed."""

        ...

    def request_state_change(self, request: StateChangeRequest) -> None: ...

    def poll_confirmation(self) -> ControllerConfirmation | None:
        """Return a ready confirmation without consuming it.

        Implementations must keep returning the same confirmation until
        :meth:`confirmation_applied` is called.  Boundary artifact creation is
        intentionally allowed to fail and retry without losing the hardware
        acknowledgement.
        """

        ...

    def confirmation_applied(self, confirmation: ControllerConfirmation) -> ControllerConfirmation:
        """Commit hardware and return its actual command-boundary confirmation."""

        ...

    def read_human_command(self, observation: Mapping[str, Any]) -> ControllerCommand: ...

    def read_transition_command(self, observation: Mapping[str, Any]) -> ControllerCommand: ...

    def drain_transition_hardware_commands(self) -> tuple[ControllerCommand, ...]: ...


class UnavailableControllerAdapter:
    """Safe default for Piper deployments with no master-command input API."""

    def __init__(self, reason: str = "Piper master/leader command input is not configured") -> None:
        self._reason = str(reason)

    @property
    def available(self) -> bool:
        return False

    @property
    def status(self) -> str:
        return self._reason

    @property
    def executes_human_commands(self) -> bool:
        return False

    @property
    def executes_transition_commands(self) -> bool:
        return False

    @property
    def supports_policy_return(self) -> bool:
        return False

    def connect(self) -> None:
        pass

    def close(self) -> None:
        pass

    def request_state_change(self, request: StateChangeRequest) -> None:
        del request
        raise ControllerUnavailableError(self._reason)

    def poll_confirmation(self) -> ControllerConfirmation | None:
        return None

    def confirmation_applied(self, confirmation: ControllerConfirmation) -> ControllerConfirmation:
        del confirmation
        raise ControllerUnavailableError(self._reason)

    def read_human_command(self, observation: Mapping[str, Any]) -> ControllerCommand:
        del observation
        raise ControllerUnavailableError(self._reason)

    def read_transition_command(self, observation: Mapping[str, Any]) -> ControllerCommand:
        del observation
        raise ControllerUnavailableError(self._reason)

    def drain_transition_hardware_commands(self) -> tuple[ControllerCommand, ...]:
        return ()


class MockControllerAdapter:
    """Deterministic test/dry-run adapter; never selected by real deployment code."""

    def __init__(self, *, auto_confirm: bool = False, clock: Callable[[], float] = time.monotonic) -> None:
        self._auto_confirm = bool(auto_confirm)
        self._clock = clock
        self._requests: deque[StateChangeRequest] = deque()
        self._confirmations: deque[ControllerConfirmation] = deque()
        self._commands: deque[ControllerCommand] = deque()

    @property
    def available(self) -> bool:
        return True

    @property
    def status(self) -> str:
        return "mock controller (no hardware)"

    @property
    def executes_human_commands(self) -> bool:
        return False

    @property
    def executes_transition_commands(self) -> bool:
        return False

    @property
    def supports_policy_return(self) -> bool:
        return True

    def connect(self) -> None:
        pass

    def close(self) -> None:
        pass

    @property
    def pending_requests(self) -> tuple[StateChangeRequest, ...]:
        return tuple(self._requests)

    def request_state_change(self, request: StateChangeRequest) -> None:
        self._requests.append(request)
        if self._auto_confirm:
            self.acknowledge_next()

    def acknowledge_next(
        self,
        *,
        effective_at: float | None = None,
        effective_command_seq: int | None = None,
    ) -> ControllerConfirmation:
        if not self._requests:
            raise RuntimeError("no controller request is waiting for acknowledgement")
        request = self._requests.popleft()
        confirmation = ControllerConfirmation(
            request_id=request.request_id,
            target_state=request.target_state,
            effective_at=max(request.requested_at, self._clock() if effective_at is None else effective_at),
            effective_command_seq=(
                request.requested_command_seq if effective_command_seq is None else effective_command_seq
            ),
        )
        self._confirmations.append(confirmation)
        return confirmation

    def poll_confirmation(self) -> ControllerConfirmation | None:
        return self._confirmations[0] if self._confirmations else None

    def confirmation_applied(self, confirmation: ControllerConfirmation) -> ControllerConfirmation:
        if not self._confirmations:
            raise RuntimeError("no controller confirmation is waiting to be committed")
        expected = self._confirmations[0]
        if confirmation != expected:
            raise ValueError(f"attempted to commit confirmation {confirmation!r}, but {expected!r} is pending")
        self._confirmations.popleft()
        return confirmation

    def queue_confirmation(self, confirmation: ControllerConfirmation) -> None:
        """Queue an explicit dry-run acknowledgement, including negative tests."""

        if not isinstance(confirmation, ControllerConfirmation):
            raise TypeError("confirmation must be a ControllerConfirmation")
        self._confirmations.append(confirmation)

    def queue_human_command(
        self,
        action: Any,
        *,
        command_timestamp: float | None = None,
        conversion: Mapping[str, Any] | None = None,
    ) -> None:
        self._commands.append(
            ControllerCommand(
                action=action,
                command_timestamp=self._clock() if command_timestamp is None else command_timestamp,
                conversion=conversion,
            )
        )

    def read_human_command(self, observation: Mapping[str, Any]) -> ControllerCommand:
        del observation
        if not self._commands:
            raise RuntimeError("mock controller has no queued human command")
        return self._commands.popleft()

    def read_transition_command(self, observation: Mapping[str, Any]) -> ControllerCommand:
        del observation
        raise ControllerUnavailableError("mock controller does not execute transition commands")

    def drain_transition_hardware_commands(self) -> tuple[ControllerCommand, ...]:
        return ()


class ChunkCanceller(Protocol):
    def cancel_pending(self) -> int: ...


def _json_value(value: Any) -> Any:
    """Copy common scientific Python values into strict JSON values."""

    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("collection log values cannot contain NaN or Inf")
        return value
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, Enum):
        return _json_value(value.value)
    if is_dataclass(value) and not isinstance(value, type):
        return _json_value(asdict(value))
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("collection log mappings require string keys")
            result[key] = _json_value(item)
        return result
    if isinstance(value, tuple | list):
        return [_json_value(item) for item in value]
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return _json_value(tolist())
    raise TypeError(f"unsupported collection log value: {type(value).__name__}")


class JsonlCollectionLogger:
    """Thread-safe append-only event logger with a flush after every record."""

    def __init__(self, path: str | pathlib.Path) -> None:
        self.path = pathlib.Path(path)
        self._file = None
        self._lock = threading.Lock()

    def start(self) -> None:
        with self._lock:
            if self._file is not None:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = self.path.open("a", encoding="utf-8")

    def emit(self, record_type: str, **payload: Any) -> None:
        if not isinstance(record_type, str) or not record_type:
            raise ValueError("record_type must be a non-empty string")
        record = {"record_type": record_type, **payload}
        line = json.dumps(_json_value(record), ensure_ascii=False, sort_keys=True, allow_nan=False)
        with self._lock:
            if self._file is None:
                raise RuntimeError("collection logger has not been started")
            self._file.write(line + "\n")
            self._file.flush()

    def close(self) -> None:
        with self._lock:
            if self._file is None:
                return
            self._file.close()
            self._file = None


@dataclass(frozen=True)
class TerminalAnnotation:
    attempt_number: int
    autonomous_boundary_reason: AutonomousBoundaryReason
    autonomous_boundary_timestamp: float
    physical_end_reason: EndReason | None
    progress: StagedProgress
    reward: float
    scoring_version: str
    autonomous_boundary_observation_ref: dict[str, Any]
    annotated_at: float
    annotator: str | None


@dataclass(frozen=True)
class CollectionSnapshot:
    enabled: bool
    state: ControlState
    stable_state: ControlState
    attempt_number: int
    attempt_active: bool
    pending_request_id: int | None
    controller_available: bool
    controller_status: str
    terminal_annotation_pending: bool
    round_id: str
    policy_version: str
    groups_used: int
    groups_per_round: int
    group_id: str | None
    group_reserved_members: int
    group_size: int
    episode_id: str | None
    initial_config_id: str | None
    member_index: int | None
    scoring_version: str
    autonomous_boundary_observation_ref: dict[str, Any] | None


@dataclass
class _PolicyDecisionState:
    decision_id: str
    policy_version: str
    chunk_id: int
    generation: int
    maximum_executed_steps: int
    observation_ref: dict[str, Any]
    executed_prefix_length: int = 0
    closed: bool = False


class TailRLCollectionSession:
    """Thread-safe bridge between UI requests, controller acknowledgements and logs."""

    def __init__(
        self,
        *,
        broker: ChunkCanceller,
        controller: ControllerAdapter,
        logger: JsonlCollectionLogger,
        round_id: str,
        policy_version: str,
        protocol_metadata: Mapping[str, Any],
        scoring_version: str = STAGED_TERMINAL_V1,
        group_size: int = TAILRL_GROUP_SIZE,
        groups_per_round: int = TAILRL_GROUPS_PER_ROUND,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
        debounce_seconds: float = 0.25,
    ) -> None:
        self._broker = broker
        self._controller = controller
        self._logger = logger
        self._ledger = RoundCollectionLedger(
            round_id=round_id,
            policy_version=policy_version,
            group_size=group_size,
            groups_per_round=groups_per_round,
        )
        if not isinstance(scoring_version, str) or scoring_version not in SUPPORTED_SCORING_VERSIONS:
            raise ValueError(
                f"scoring_version must be one of {sorted(SUPPORTED_SCORING_VERSIONS)}, got {scoring_version!r}"
            )
        self._scoring_version = scoring_version
        self._protocol_metadata: dict[str, str | int] = {
            "tailrl_backend": "flow_sde",
            "policy_version": self._ledger.policy_version,
        }
        for key in (
            "tailrl_backend",
            "policy_version",
            "preprocessing_version",
            "action_normalization_id",
            "sampler_version",
        ):
            value = protocol_metadata.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"protocol_metadata {key} must be a non-empty string")
            self._protocol_metadata[key] = value.strip()
        for key, expected in TAILRL_ACTION_LAYOUT.items():
            value = protocol_metadata.get(key)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"protocol_metadata {key} must be an integer")
            if key == "tailrl_max_executed_action_horizon":
                if not 1 <= value <= TAILRL_MAX_EXECUTION_HORIZON:
                    raise ValueError(
                        f"protocol_metadata {key} must be in [1, {TAILRL_MAX_EXECUTION_HORIZON}], got {value}"
                    )
            elif value != expected:
                raise ValueError(f"protocol_metadata {key} must be {expected}, got {value}")
            self._protocol_metadata[key] = value
        self._action_layout = {key: int(self._protocol_metadata[key]) for key in TAILRL_ACTION_LAYOUT}
        if self._protocol_metadata["tailrl_backend"] != "flow_sde":
            raise ValueError("TailRL collection protocol backend must be flow_sde")
        if self._protocol_metadata["policy_version"] != self._ledger.policy_version:
            raise ValueError("protocol metadata policy_version differs from the round ledger")
        self._clock = clock
        self._wall_clock = wall_clock
        self._machine = InterventionStateMachine(clock=clock, debounce_seconds=debounce_seconds)
        self._lock = threading.RLock()
        self._reset_config_by_attempt: dict[int, str] = {}
        self._identity_by_attempt: dict[int, AttemptIdentity] = {}
        self._current_identity: AttemptIdentity | None = None
        self._last_reserved_identity: AttemptIdentity | None = None
        self._pending_reservation: AttemptIdentity | None = None
        self._end_reason_by_attempt: dict[int, EndReason] = {}
        self._autonomous_boundary_by_attempt: dict[int, AutonomousBoundary] = {}
        self._autonomous_boundary_observation_by_attempt: dict[int, dict[str, Any]] = {}
        self._annotations: dict[int, TerminalAnnotation] = {}
        self._correction_review_revision: dict[str, int] = {}
        self._unscorable_attempts: set[int] = set()
        self._policy_observation_not_before: float | None = None
        self._policy_decisions: dict[str, _PolicyDecisionState] = {}
        self._active_decision_id: str | None = None
        self._control_generation_by_request: dict[int, int] = {}
        self._boundary_observation_by_request: dict[int, dict[str, Any]] = {}
        self._last_transition_hardware_sequence = 0
        self._last_transition_bridge_command_sequence = 0
        self._transition_audit_requests: set[int] = set()
        self._pending_transition_hardware_commands: deque[ControllerCommand] = deque()
        self._pending_transition_boundary_seal: tuple[dict[str, Any], dict[str, Any]] | None = None
        self._transition_hold_seals: set[tuple[int, int]] = set()
        self._closed = False
        self._logger.start()
        self._emit(
            "collection_opened",
            monotonic_timestamp=self._clock(),
            wall_timestamp=self._wall_clock(),
            controller_available=self._controller.available,
            controller_status=self._controller.status,
            tailrl_protocol=self._protocol_metadata,
            action_layout=dict(self._action_layout),
            group_size=self._ledger.group_size,
            groups_per_round=self._ledger.groups_per_round,
        )

    def _emit(
        self,
        record_type: str,
        *,
        identity: AttemptIdentity | None = None,
        **payload: Any,
    ) -> None:
        selected = self._current_identity if identity is None else identity
        context: dict[str, Any] = {
            "round_id": self._ledger.round_id,
            "policy_version": self._ledger.policy_version,
            "group_id": None,
            "episode_id": None,
            "initial_config_id": None,
            "member_index": None,
            "scoring_version": self._scoring_version,
        }
        if selected is not None:
            context.update(selected.log_context())
        supplied_scoring_version = payload.get("scoring_version", self._scoring_version)
        if supplied_scoring_version != self._scoring_version:
            raise ValueError(
                f"event {record_type!r} scoring_version {supplied_scoring_version!r} "
                f"differs from collection lock {self._scoring_version!r}"
            )
        context.update(payload)
        self._logger.emit(record_type, **context)

    @property
    def controller(self) -> ControllerAdapter:
        return self._controller

    @property
    def ledger(self) -> RoundCollectionLedger:
        return self._ledger

    @property
    def current_identity(self) -> AttemptIdentity | None:
        return self._current_identity

    @property
    def state_machine(self) -> InterventionStateMachine:
        return self._machine

    def snapshot(self) -> CollectionSnapshot:
        with self._lock:
            pending = self._machine.pending_request
            attempt = self._machine.attempt_number
            identity = (
                self._current_identity
                if self._machine.attempt_active
                else self._pending_reservation or self._last_reserved_identity or self._current_identity
            )
            progress = None if identity is None else self._ledger.group_progress(identity.group_id)
            return CollectionSnapshot(
                enabled=True,
                state=self._machine.state,
                stable_state=self._machine.stable_state,
                attempt_number=attempt,
                attempt_active=self._machine.attempt_active,
                pending_request_id=None if pending is None else pending.request_id,
                controller_available=self._controller.available,
                controller_status=self._controller.status,
                terminal_annotation_pending=(
                    attempt in self._autonomous_boundary_by_attempt
                    and attempt not in self._annotations
                    and attempt not in self._unscorable_attempts
                ),
                round_id=self._ledger.round_id,
                policy_version=self._ledger.policy_version,
                groups_used=self._ledger.groups_used,
                groups_per_round=self._ledger.groups_per_round,
                group_id=None if identity is None else identity.group_id,
                group_reserved_members=0 if progress is None else progress.reserved_members,
                group_size=self._ledger.group_size,
                episode_id=None if identity is None else identity.episode_id,
                initial_config_id=None if identity is None else identity.initial_config_id,
                member_index=None if identity is None else identity.member_index,
                scoring_version=self._scoring_version,
                autonomous_boundary_observation_ref=(
                    None
                    if attempt not in self._autonomous_boundary_observation_by_attempt
                    else dict(self._autonomous_boundary_observation_by_attempt[attempt])
                ),
            )

    def start_attempt(
        self,
        group_id: str,
        initial_config_id: str,
        *,
        reset_confirmed: bool,
        initial_config_metadata: Mapping[str, Any] | None = None,
        confirmed_by: str | None = None,
        timestamp: float | None = None,
    ) -> int:
        """Reserve a group member, then start after the named reset is confirmed."""

        identity = self.reserve_attempt(
            group_id=group_id,
            initial_config_id=initial_config_id,
            initial_config_metadata=initial_config_metadata,
        )
        return self.begin_reserved_attempt(
            identity,
            reset_confirmed=reset_confirmed,
            confirmed_by=confirmed_by,
            timestamp=timestamp,
        )

    def reserve_attempt(
        self,
        *,
        group_id: str,
        initial_config_id: str,
        initial_config_metadata: Mapping[str, Any] | None = None,
    ) -> AttemptIdentity:
        """Occupy a group slot before reset/I/O so failures cannot be retried for free."""

        with self._lock:
            if self._machine.attempt_active:
                raise RuntimeError("cannot reserve a new member while an attempt is active")
            if self._pending_reservation is not None:
                raise RuntimeError("an attempt reservation is already pending")
            previous_attempt = self._machine.attempt_number
            if (
                previous_attempt in self._autonomous_boundary_by_attempt
                and previous_attempt not in self._annotations
                and previous_attempt not in self._unscorable_attempts
            ):
                raise RuntimeError("score the sealed autonomous boundary before reserving a new attempt")
            identity = self._ledger.reserve(
                group_id=group_id,
                initial_config_id=initial_config_id,
                initial_config_metadata=initial_config_metadata,
            )
            self._last_reserved_identity = identity
            self._pending_reservation = identity
            self._emit(
                "attempt_reserved",
                identity=identity,
                initial_config_metadata=identity.initial_config_metadata,
                groups_used=self._ledger.groups_used,
                group_reserved_members=self._ledger.group_progress(identity.group_id).reserved_members,
                wall_timestamp=self._wall_clock(),
            )
            return identity

    def fail_reserved_attempt(self, identity: AttemptIdentity, *, error: str) -> None:
        """Release only the pending handle; its ledger slot remains permanently occupied."""

        with self._lock:
            if self._pending_reservation != identity:
                raise ValueError("attempt identity is not the pending reservation")
            self._pending_reservation = None
            self._emit(
                "attempt_start_failed",
                identity=identity,
                error=str(error),
                wall_timestamp=self._wall_clock(),
            )

    def begin_reserved_attempt(
        self,
        identity: AttemptIdentity,
        *,
        reset_confirmed: bool,
        confirmed_by: str | None = None,
        timestamp: float | None = None,
    ) -> int:
        """Activate a previously occupied slot after physical reset succeeds."""

        when = self._clock() if timestamp is None else timestamp
        with self._lock:
            if self._pending_reservation != identity:
                raise ValueError("attempt identity is not the pending reservation")
            try:
                if reset_confirmed is not True:
                    raise ValueError("the reset configuration must be explicitly confirmed")
                if self._machine.state is ControlState.STOPPED:
                    request = self._machine.request_state(
                        ControlState.RESET,
                        timestamp=when,
                        reason="physical_reset_confirmed",
                    )
                    self._machine.confirm_state_change(
                        request.request_id,
                        effective_at=when,
                        effective_command_seq=self._machine.next_command_id,
                    )
                generation = self._machine.start_attempt(timestamp=when)
            except Exception as exc:
                self._pending_reservation = None
                self._emit(
                    "attempt_start_failed",
                    identity=identity,
                    error=str(exc),
                    monotonic_timestamp=when,
                    wall_timestamp=self._wall_clock(),
                )
                raise
            self._pending_reservation = None
            self._current_identity = identity
            self._policy_observation_not_before = when
            attempt = self._machine.attempt_number
            self._identity_by_attempt[attempt] = identity
            self._reset_config_by_attempt[attempt] = identity.initial_config_id
            self._emit(
                "attempt_started",
                attempt_number=attempt,
                reset_config_id=identity.initial_config_id,
                initial_config_metadata=identity.initial_config_metadata,
                reset_confirmed=True,
                reset_confirmed_by=confirmed_by,
                monotonic_timestamp=when,
                wall_timestamp=self._wall_clock(),
                policy_generation_token=generation,
            )
            return attempt

    def request_takeover(
        self,
        *,
        timestamp: float | None = None,
        boundary_observation_provider: Callable[[], Mapping[str, Any]] | None = None,
    ) -> StateChangeRequest:
        """Request HUMAN control after freezing the autonomous scene.

        When supplied, ``boundary_observation_provider`` is called after the
        local state transition has been validated but before the hardware
        adapter receives the request. This prevents teach entry or puppet
        alignment from contaminating the autonomous boundary image.
        """

        return self._request_control(
            ControlState.HUMAN,
            timestamp=timestamp,
            reason="operator_takeover",
            boundary_observation_provider=boundary_observation_provider,
        )

    def request_policy_return(self, *, timestamp: float | None = None) -> StateChangeRequest:
        return self._request_control(ControlState.POLICY, timestamp=timestamp, reason="operator_policy_return")

    def _request_control(
        self,
        target: ControlState,
        *,
        timestamp: float | None,
        reason: str,
        boundary_observation_provider: Callable[[], Mapping[str, Any]] | None = None,
    ) -> StateChangeRequest:
        when = self._clock() if timestamp is None else timestamp
        with self._lock:
            request = self._machine.request_toggle(timestamp=when, reason=reason)
            if request is None:
                raise RuntimeError("control request was ignored by key/button debounce")
            if request.target_state is not target:  # pragma: no cover - state-machine invariant
                self._machine.cancel_state_change()
                raise RuntimeError(
                    f"current control state toggles to {request.target_state.value}, not requested {target.value}"
                )
            boundary_observation_ref = None
            executes_transition = bool(getattr(self._controller, "executes_transition_commands", False))
            if target is ControlState.HUMAN and executes_transition and boundary_observation_provider is None:
                self._machine.cancel_state_change()
                raise ValueError("an externally executed HUMAN transition requires a request-time boundary artifact")
            if target is ControlState.HUMAN and boundary_observation_provider is not None:
                try:
                    boundary_observation_ref = self._validate_boundary_observation_ref(
                        boundary_observation_provider(),
                        expected_inference_index=request.requested_command_seq,
                    )
                except Exception:
                    self._machine.cancel_state_change()
                    raise
            try:
                self._controller.request_state_change(request)
            except Exception as exc:
                self._machine.cancel_state_change()
                self._emit(
                    "control_request_rejected",
                    request=request,
                    error=str(exc),
                    monotonic_timestamp=self._clock(),
                    wall_timestamp=self._wall_clock(),
                )
                raise
            # A controller-accepted transition is a physical command
            # boundary.  Invalidate the old policy chunk immediately instead
            # of allowing it to execute while the hardware waits for standby,
            # teach mode, or a return-to-policy lock.
            self._close_active_policy_decision(reason=f"control_requested:{request.target_state.value}")
            generation = self._broker.cancel_pending()
            self._control_generation_by_request[request.request_id] = generation
            if boundary_observation_ref is not None:
                self._boundary_observation_by_request[request.request_id] = boundary_observation_ref
            self._emit(
                "control_requested",
                request=request,
                broker_generation=generation,
                autonomous_boundary_observation_ref=boundary_observation_ref,
                monotonic_timestamp=when,
                wall_timestamp=self._wall_clock(),
            )
            return request

    def poll_controller(
        self,
        *,
        boundary_observation_provider: Callable[[], Mapping[str, Any]] | None = None,
    ) -> ControllerConfirmation | None:
        """Apply at most one adapter acknowledgement at a control boundary.

        The first effective HUMAN transition must synchronously freeze the
        observation *before* the state change becomes effective.  A provider
        is used instead of a previously cached GUI frame so the evidence is
        sampled at the same command boundary as the controller ACK.
        """

        # TRANSITION writes and the READY/commit handshake share a transport
        # but have different durability obligations.  Persist all commands
        # already received before asking the adapter whether it is ready to
        # commit, so a fast transition can never make HUMAN effective before
        # its first real hardware ACK has sealed the autonomous boundary.
        with self._lock:
            pending = self._machine.pending_request
            drains_external_transition = (
                pending is not None
                and pending.target_state is ControlState.HUMAN
                and bool(getattr(self._controller, "executes_transition_commands", False))
            )
        if drains_external_transition:
            self.drain_transition_hardware_audit()

        confirmation = self._controller.poll_confirmation()
        if confirmation is None:
            return None
        with self._lock:
            pending = self._machine.pending_request
            if pending is None:
                raise RuntimeError("controller acknowledged a request when none is pending")
            if confirmation.target_state is not pending.target_state:
                raise ValueError(
                    f"controller confirmed {confirmation.target_state.value}, "
                    f"but request {pending.request_id} targets {pending.target_state.value}"
                )
            if confirmation.request_id != pending.request_id:
                raise ValueError(
                    f"controller confirmed request {confirmation.request_id}, "
                    f"but pending request is {pending.request_id}"
                )
            boundary_observation_ref = self._boundary_observation_by_request.get(confirmation.request_id)
            if (
                confirmation.target_state is ControlState.HUMAN
                and pending.attempt_number not in self._autonomous_boundary_by_attempt
            ):
                if bool(getattr(self._controller, "executes_transition_commands", False)):
                    raise RuntimeError(
                        "HUMAN commit cannot become effective before a durable TRANSITION command seals the boundary"
                    )
                if boundary_observation_ref is None and boundary_observation_provider is None:
                    raise ValueError(
                        "the first effective HUMAN transition requires an exact autonomous "
                        "boundary observation provider"
                    )
                if boundary_observation_ref is None:
                    boundary_observation_ref = self._validate_boundary_observation_ref(
                        boundary_observation_provider(),
                        expected_inference_index=confirmation.effective_command_seq,
                    )
                else:
                    boundary_observation_ref = self._validate_boundary_observation_ref(
                        boundary_observation_ref,
                        expected_inference_index=confirmation.effective_command_seq,
                    )
            # The request boundary already invalidated the old chunk.  On
            # return to POLICY, InterventionStateMachine additionally enforces
            # a post-boundary observation before a new inference is installed.
            generation = self._control_generation_by_request.get(confirmation.request_id)
            if generation is None:  # pragma: no cover - internal request invariant
                raise RuntimeError(f"controller request {confirmation.request_id} has no broker generation")
            # The boundary artifact above is already durable, but HUMAN is not
            # locally effective until the bridge proves that its first command
            # reached hardware.  A failed/timeout commit therefore cannot emit
            # a misleading control_effective event.
            applied_confirmation = self._controller.confirmation_applied(confirmation)
            if not isinstance(applied_confirmation, ControllerConfirmation):
                raise TypeError("controller confirmation_applied must return the actual hardware confirmation")
            if (
                applied_confirmation.request_id != confirmation.request_id
                or applied_confirmation.target_state is not confirmation.target_state
                or applied_confirmation.effective_command_seq != confirmation.effective_command_seq
                or applied_confirmation.effective_at < confirmation.effective_at
            ):
                raise ValueError("applied controller confirmation changed identity/boundary or moved backwards")
            confirmation = applied_confirmation
            if confirmation.target_state is ControlState.HUMAN and bool(
                getattr(self._controller, "executes_transition_commands", False)
            ):
                watermark = confirmation.transition_watermark
                if isinstance(watermark, bool) or not isinstance(watermark, int) or watermark <= 0:
                    raise ValueError("HUMAN commit omitted its positive TRANSITION audit watermark")
                self.drain_transition_hardware_audit(required_through=watermark)
                confirmation = ControllerConfirmation(
                    request_id=confirmation.request_id,
                    target_state=confirmation.target_state,
                    effective_at=confirmation.effective_at,
                    effective_command_seq=self._machine.next_command_id,
                    transition_watermark=watermark,
                )
            change = self._machine.confirm_state_change(
                confirmation.request_id,
                effective_at=confirmation.effective_at,
                effective_command_seq=confirmation.effective_command_seq,
            )
            if confirmation.target_state is ControlState.POLICY:
                self._policy_observation_not_before = confirmation.effective_at
            elif confirmation.target_state is ControlState.HUMAN:
                self._policy_observation_not_before = None
                self._seal_autonomous_boundary_if_needed(boundary_observation_ref)
            self._emit(
                "control_effective",
                change=change,
                broker_generation=generation,
                autonomous_boundary_observation_ref=boundary_observation_ref,
                transition_watermark=confirmation.transition_watermark,
                monotonic_timestamp=confirmation.effective_at,
                wall_timestamp=self._wall_clock(),
            )
            self._control_generation_by_request.pop(confirmation.request_id, None)
            self._boundary_observation_by_request.pop(confirmation.request_id, None)
            return confirmation

    def _validate_boundary_observation_ref(
        self,
        observation_ref: Mapping[str, Any],
        *,
        expected_inference_index: int | None = None,
    ) -> dict[str, Any]:
        if not isinstance(observation_ref, Mapping):
            raise TypeError("autonomous boundary observation reference must be a mapping")
        required = (
            "codec_version",
            "kind",
            "inference_index",
            "npz_path",
            "npz_sha256",
            "manifest_path",
            "manifest_sha256",
        )
        for key in required:
            if key not in observation_ref:
                raise ValueError(f"autonomous boundary observation reference is missing {key!r}")
        identity = self._current_identity
        if identity is None:
            raise RuntimeError("autonomous boundary observation requires an active attempt identity")
        expected_kind = f"autonomous_boundary_{identity.episode_id}"
        if observation_ref.get("kind") != expected_kind:
            raise ValueError(f"autonomous boundary observation artifact kind must be {expected_kind!r}")
        inference_index = observation_ref.get("inference_index")
        if isinstance(inference_index, bool) or not isinstance(inference_index, int) or inference_index < 0:
            raise ValueError("autonomous boundary observation inference_index must be a non-negative integer")
        if expected_inference_index is not None and inference_index != expected_inference_index:
            raise ValueError(
                "autonomous boundary observation inference_index must equal the effective "
                f"command boundary {expected_inference_index}, got {inference_index}"
            )
        return dict(observation_ref)

    def _seal_autonomous_boundary_if_needed(
        self,
        observation_ref: Mapping[str, Any] | None,
        *,
        first_transition_command: Mapping[str, Any] | None = None,
    ) -> None:
        boundary = self._machine.autonomous_boundary
        if boundary is None:
            raise RuntimeError("effective HUMAN control did not seal an autonomous boundary")
        attempt = boundary.attempt_number
        if attempt in self._autonomous_boundary_by_attempt:
            return
        if observation_ref is None:
            raise ValueError("a scorable autonomous boundary requires an exact observation artifact")
        verified_ref = self._validate_boundary_observation_ref(
            observation_ref,
            expected_inference_index=boundary.command_seq,
        )
        self._emit(
            "autonomous_boundary_sealed",
            attempt_number=attempt,
            boundary=boundary,
            reset_config_id=self._reset_config_by_attempt[attempt],
            autonomous_boundary_observation_ref=verified_ref,
            first_transition_command=(None if first_transition_command is None else dict(first_transition_command)),
            annotation_status="pending",
            wall_timestamp=self._wall_clock(),
        )
        self._autonomous_boundary_by_attempt[attempt] = boundary
        self._autonomous_boundary_observation_by_attempt[attempt] = verified_ref

    def accept_policy_observation(self, observation_timestamp: float) -> None:
        """Validate the first observation after a POLICY boundary as fresh."""

        if isinstance(observation_timestamp, bool) or not isinstance(observation_timestamp, int | float):
            raise TypeError("observation_timestamp must be a finite number")
        timestamp = float(observation_timestamp)
        if not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError("observation_timestamp must be finite and non-negative")
        with self._lock:
            boundary = self._policy_observation_not_before
            if boundary is not None and timestamp < boundary:
                raise ValueError("policy observation predates the latest POLICY boundary; acquire a fresh observation")
            if boundary is not None:
                self._policy_observation_not_before = None
                self._emit(
                    "fresh_policy_observation",
                    attempt_number=self._machine.attempt_number,
                    observation_timestamp=timestamp,
                    policy_boundary_timestamp=boundary,
                    wall_timestamp=self._wall_clock(),
                )

    def actual_control_source(self) -> ControlSource:
        """Return the confirmed source still issuing commands during a transition."""

        with self._lock:
            if self._machine.state is ControlState.TRANSITION and bool(
                getattr(self._controller, "executes_transition_commands", False)
            ):
                return ControlSource.TRANSITION
            state = (
                self._machine.stable_state if self._machine.state is ControlState.TRANSITION else self._machine.state
            )
            if state not in (ControlState.POLICY, ControlState.HUMAN, ControlState.RESET):
                raise RuntimeError(f"state {state.value} cannot emit a control command")
            return ControlSource(state.value)

    def read_human_command(self, observation: Mapping[str, Any]) -> ControllerCommand:
        with self._lock:
            if self.actual_control_source() is not ControlSource.HUMAN:
                raise RuntimeError("human commands are only valid while HUMAN control is effective")
        return self._controller.read_human_command(observation)

    def read_transition_command(self, observation: Mapping[str, Any]) -> ControllerCommand:
        with self._lock:
            if self._machine.state is not ControlState.TRANSITION:
                raise RuntimeError("transition commands require a pending control transition")
            pending = self._machine.pending_request
            if pending is None or pending.target_state is not ControlState.HUMAN:
                raise RuntimeError("only POLICY-to-HUMAN transition commands are supported")
            if not bool(getattr(self._controller, "executes_transition_commands", False)):
                raise ControllerUnavailableError("controller does not execute transition commands")
        return self._controller.read_transition_command(observation)

    def drain_transition_hardware_audit(self, *, required_through: int | None = None) -> int:
        """Persist every 100 Hz transition ACK while training samples remain 30 Hz."""

        with self._lock:
            pending = self._machine.pending_request
            if pending is None or pending.target_state is not ControlState.HUMAN:
                if required_through is None:
                    return self._last_transition_hardware_sequence
                raise RuntimeError("TRANSITION audit watermark has no pending HUMAN request")
            pending_boundary_seal = self._pending_transition_boundary_seal
            if pending_boundary_seal is not None:
                frozen_ref, first_transition_command = pending_boundary_seal
                self._seal_autonomous_boundary_if_needed(
                    frozen_ref,
                    first_transition_command=first_transition_command,
                )
                self._pending_transition_boundary_seal = None
            self._pending_transition_hardware_commands.extend(self._controller.drain_transition_hardware_commands())
            while self._pending_transition_hardware_commands:
                command = self._pending_transition_hardware_commands[0]
                conversion = command.conversion
                if not isinstance(conversion, Mapping):
                    raise ValueError("TRANSITION hardware audit omitted conversion metadata")
                sequence = conversion.get("transition_sequence")
                if (
                    isinstance(sequence, bool)
                    or not isinstance(sequence, int)
                    or sequence != self._last_transition_hardware_sequence + 1
                ):
                    raise ValueError("TRANSITION hardware audit sequence is not contiguous")
                if (
                    conversion.get("request_id") != pending.request_id
                    or conversion.get("attempt_number") != pending.attempt_number
                    or conversion.get("requested_command_seq") != pending.requested_command_seq
                    or conversion.get("training_eligible") is not False
                    or conversion.get("correction_exclusion_reason") != "transition_control"
                    or not isinstance(conversion.get("hardware_apply"), Mapping)
                ):
                    raise ValueError("TRANSITION hardware audit does not match its pending HUMAN request")
                observation_timestamp = conversion.get("observation_timestamp")
                command_id = conversion.get("transition_command_id")
                hardware_apply = conversion["hardware_apply"]
                bridge_command_sequence = hardware_apply.get("bridge_command_sequence")
                if (
                    isinstance(observation_timestamp, bool)
                    or not isinstance(observation_timestamp, int | float)
                    or not math.isfinite(observation_timestamp)
                    or float(observation_timestamp) > command.command_timestamp
                    or not isinstance(command_id, str)
                    or not command_id
                    or isinstance(bridge_command_sequence, bool)
                    or not isinstance(bridge_command_sequence, int)
                    or bridge_command_sequence <= self._last_transition_bridge_command_sequence
                ):
                    raise ValueError("TRANSITION hardware audit has invalid command identity/timestamps")
                first_transition = self._machine.autonomous_boundary is None
                if first_transition:
                    frozen_ref = self._boundary_observation_by_request.get(pending.request_id)
                    if frozen_ref is None:
                        raise ValueError("first TRANSITION hardware command has no request-time boundary artifact")
                    self._validate_boundary_observation_ref(
                        frozen_ref,
                        expected_inference_index=pending.requested_command_seq,
                    )
                    self._machine.record_transition_hardware_boundary(
                        request_id=pending.request_id,
                        observation_timestamp=float(observation_timestamp),
                        command_timestamp=command.command_timestamp,
                        hardware_command_id=command_id,
                    )
                boundary_needs_seal = pending.attempt_number not in self._autonomous_boundary_by_attempt
                self._emit(
                    "transition_hardware_command",
                    attempt_number=pending.attempt_number,
                    request_id=pending.request_id,
                    intervention_id=pending.intervention_id,
                    requested_command_seq=pending.requested_command_seq,
                    transition_sequence=sequence,
                    command_id=command_id,
                    observation_timestamp=float(observation_timestamp),
                    command_timestamp=command.command_timestamp,
                    control_source=ControlSource.TRANSITION,
                    ever_intervened=self._machine.ever_intervened,
                    executed_command=command.action,
                    action_conversion=dict(conversion),
                    wall_timestamp=self._wall_clock(),
                )
                self._last_transition_hardware_sequence = sequence
                self._last_transition_bridge_command_sequence = bridge_command_sequence
                self._transition_audit_requests.add(pending.request_id)
                self._pending_transition_hardware_commands.popleft()
                if boundary_needs_seal:
                    boundary = self._machine.autonomous_boundary
                    if boundary is None:  # pragma: no cover - state-machine invariant
                        raise RuntimeError("first TRANSITION hardware command did not seal a boundary")
                    if boundary.hardware_command_id != command_id:
                        raise RuntimeError("durable TRANSITION boundary does not match its first hardware command")
                    frozen_ref = self._boundary_observation_by_request.get(boundary.request_id)
                    first_transition_command = {
                        "command_id": command_id,
                        "observation_timestamp": float(observation_timestamp),
                        "command_timestamp": command.command_timestamp,
                        "intervention_id": pending.intervention_id,
                        "transition_sequence": sequence,
                        "action_conversion": dict(conversion),
                    }
                    if frozen_ref is None:  # pragma: no cover - checked above
                        raise RuntimeError("first TRANSITION command lost its frozen boundary artifact")
                    self._pending_transition_boundary_seal = (dict(frozen_ref), first_transition_command)
                    self._seal_autonomous_boundary_if_needed(
                        frozen_ref,
                        first_transition_command=first_transition_command,
                    )
                    self._pending_transition_boundary_seal = None
            if required_through is not None and self._last_transition_hardware_sequence != required_through:
                raise RuntimeError(
                    "TRANSITION hardware audit has not durably reached the HUMAN commit watermark "
                    f"{required_through} (persisted {self._last_transition_hardware_sequence})"
                )
            return self._last_transition_hardware_sequence

    def seal_transition_audit_hold(
        self,
        *,
        final_transition_sequence: int,
        hold_ack: Mapping[str, Any],
    ) -> None:
        """Persist the terminal barrier for a transition stopped before HUMAN."""

        with self._lock:
            pending = self._machine.pending_request
            if pending is None or pending.target_state is not ControlState.HUMAN:
                raise RuntimeError("TRANSITION hold seal requires a pending HUMAN request")
            if (
                isinstance(final_transition_sequence, bool)
                or not isinstance(final_transition_sequence, int)
                or final_transition_sequence < 0
                or final_transition_sequence != self._last_transition_hardware_sequence
            ):
                raise ValueError("TRANSITION hold seal does not match the durable audit tail")
            if not isinstance(hold_ack, Mapping):
                raise TypeError("TRANSITION hold seal requires the bridge hold_ack payload")
            expected = {
                "protocol_version": "tailrl_piper_bridge_v4",
                "message_type": "hold_ack",
                "phase": "fault",
                "request_id": pending.request_id,
                "attempt_number": pending.attempt_number,
                "target_state": ControlState.HUMAN.value,
                "requested_command_seq": pending.requested_command_seq,
                "intervention_id": pending.intervention_id,
                "last_transition_sequence": final_transition_sequence,
                "hardware_fail_closed": True,
                "ack_semantics": "hardware_fail_closed_returned_without_exception",
            }
            if any(hold_ack.get(key) != value for key, value in expected.items()):
                raise ValueError("TRANSITION hold ACK does not match the pending request/audit watermark")
            acknowledged_at = hold_ack.get("ack_timestamp")
            bridge_command_sequence = hold_ack.get("last_bridge_command_sequence")
            if (
                isinstance(acknowledged_at, bool)
                or not isinstance(acknowledged_at, int | float)
                or not math.isfinite(acknowledged_at)
                or isinstance(bridge_command_sequence, bool)
                or not isinstance(bridge_command_sequence, int)
                or bridge_command_sequence < self._last_transition_bridge_command_sequence
                or (
                    pending.request_id in self._transition_audit_requests
                    and bridge_command_sequence != self._last_transition_bridge_command_sequence
                )
            ):
                raise ValueError("TRANSITION hold ACK timestamp/bridge watermark is invalid")
            seal_key = (pending.request_id, final_transition_sequence)
            if seal_key in self._transition_hold_seals:
                return
            self._emit(
                "transition_audit_sealed",
                attempt_number=pending.attempt_number,
                request_id=pending.request_id,
                intervention_id=pending.intervention_id,
                requested_command_seq=pending.requested_command_seq,
                final_transition_sequence=final_transition_sequence,
                terminal_phase="fault",
                hold_ack=dict(hold_ack),
                monotonic_timestamp=float(acknowledged_at),
                wall_timestamp=self._wall_clock(),
            )
            self._transition_hold_seals.add(seal_key)

    def _validate_tailrl_response(self, tailrl: Mapping[str, Any]) -> tuple[str, int]:
        if not isinstance(tailrl, Mapping):
            raise TypeError("policy response tailrl metadata must be a mapping")
        for key in ("decision_id", "policy_version", "backend", "flow_sde_trace"):
            if key not in tailrl:
                raise ValueError(f"policy response tailrl metadata is missing {key!r}")
        decision_id = tailrl["decision_id"]
        if not isinstance(decision_id, str) or not decision_id.strip():
            raise ValueError("tailrl decision_id must be a non-empty string")
        if tailrl["policy_version"] != self._ledger.policy_version:
            raise ValueError(
                f"policy response version {tailrl['policy_version']!r} does not match "
                f"locked round policy {self._ledger.policy_version!r}"
            )
        if tailrl["backend"] != "flow_sde":
            raise ValueError("TailRL collection requires backend='flow_sde'")
        response_to_protocol = {
            "backend": "tailrl_backend",
            "policy_version": "policy_version",
            "preprocessing_version": "preprocessing_version",
            "action_normalization_id": "action_normalization_id",
            "sampler_version": "sampler_version",
        }
        for response_key, protocol_key in response_to_protocol.items():
            expected = self._protocol_metadata.get(protocol_key)
            if expected is None:
                continue
            if tailrl.get(response_key) != expected:
                raise ValueError(
                    f"tailrl response {response_key} {tailrl.get(response_key)!r} does not match "
                    f"locked server metadata {expected!r}"
                )
        if not isinstance(tailrl["flow_sde_trace"], Mapping):
            raise TypeError("tailrl flow_sde_trace must be a mapping")
        expected_maximum_shape = [
            self._protocol_metadata["tailrl_max_executed_action_horizon"],
            self._protocol_metadata["tailrl_robot_action_dim"],
        ]
        maximum_shape = tailrl.get("maximum_executed_action_shape")
        if maximum_shape != expected_maximum_shape:
            raise ValueError(
                "tailrl maximum_executed_action_shape must match the locked server layout "
                f"{expected_maximum_shape}, got {maximum_shape!r}"
            )
        expected_network_shape = [
            self._protocol_metadata["tailrl_network_action_horizon"],
            self._protocol_metadata["tailrl_network_action_dim"],
        ]
        if tailrl.get("network_action_shape") != expected_network_shape:
            raise ValueError(
                "tailrl network_action_shape must match the locked server layout "
                f"{expected_network_shape}, got {tailrl.get('network_action_shape')!r}"
            )
        return decision_id.strip(), maximum_shape[0]

    @staticmethod
    def _broker_coordinates(chunk_metadata: Mapping[str, Any]) -> tuple[int, int, int]:
        if not isinstance(chunk_metadata, Mapping):
            raise TypeError("action_chunk_broker metadata must be a mapping")
        values = []
        for key in ("chunk_id", "chunk_index", "generation"):
            value = chunk_metadata.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"action_chunk_broker {key} must be a non-negative integer")
            values.append(value)
        return values[0], values[1], values[2]

    def record_policy_decision(
        self,
        tailrl: Mapping[str, Any],
        *,
        observation_ref: Mapping[str, Any],
        chunk_metadata: Mapping[str, Any],
    ) -> str:
        """Persist one full Flow-SDE trace for chunk index zero only."""

        with self._lock:
            if self.actual_control_source() is not ControlSource.POLICY:
                raise RuntimeError("policy decisions require effective POLICY control")
            decision_id, maximum_steps = self._validate_tailrl_response(tailrl)
            chunk_id, chunk_index, generation = self._broker_coordinates(chunk_metadata)
            if chunk_index != 0:
                raise ValueError("a policy_decision event can only be recorded for chunk_index=0")
            if not isinstance(observation_ref, Mapping):
                raise TypeError("policy_decision requires a lossless observation reference")
            for key in (
                "codec_version",
                "kind",
                "inference_index",
                "npz_path",
                "npz_sha256",
                "manifest_path",
                "manifest_sha256",
            ):
                if key not in observation_ref:
                    raise ValueError(f"lossless observation reference is missing {key!r}")
            if observation_ref.get("kind") != "policy_inference":
                raise ValueError("policy_decision requires a policy_inference observation artifact")
            if decision_id in self._policy_decisions:
                raise ValueError(f"duplicate policy decision_id {decision_id!r}")
            if self._active_decision_id is not None:
                self._close_active_policy_decision(reason="superseded_by_new_decision")
            state = _PolicyDecisionState(
                decision_id=decision_id,
                policy_version=self._ledger.policy_version,
                chunk_id=chunk_id,
                generation=generation,
                maximum_executed_steps=maximum_steps,
                observation_ref=dict(observation_ref),
            )
            self._policy_decisions[decision_id] = state
            self._active_decision_id = decision_id
            self._emit(
                "policy_decision",
                decision_id=decision_id,
                tailrl=dict(tailrl),
                observation_ref=dict(observation_ref),
                policy_chunk_id=chunk_id,
                policy_chunk_generation=generation,
                maximum_executed_steps=maximum_steps,
                action_layout=dict(self._action_layout),
                wall_timestamp=self._wall_clock(),
            )
            return decision_id

    def validate_policy_step(
        self,
        tailrl: Mapping[str, Any],
        *,
        chunk_metadata: Mapping[str, Any],
        observation_ref: Mapping[str, Any],
    ) -> str:
        """Validate repeated lightweight chunk metadata without re-emitting the trace."""

        with self._lock:
            decision_id, _ = self._validate_tailrl_response(tailrl)
            chunk_id, chunk_index, generation = self._broker_coordinates(chunk_metadata)
            state = self._policy_decisions.get(decision_id)
            if state is None:
                raise RuntimeError(f"policy decision {decision_id!r} has no policy_decision event")
            if state.closed:
                raise RuntimeError(f"policy decision {decision_id!r} is already closed")
            if (chunk_id, generation) != (state.chunk_id, state.generation):
                raise ValueError("policy decision broker chunk identity changed within one decision")
            if dict(observation_ref) != state.observation_ref:
                raise ValueError("policy decision observation reference changed within one action chunk")
            if chunk_index != state.executed_prefix_length:
                raise ValueError(
                    f"policy chunk index {chunk_index} is not the next executable prefix index "
                    f"{state.executed_prefix_length}"
                )
            return decision_id

    def cancel_active_policy_decision(self, *, reason: str) -> None:
        with self._lock:
            self._close_active_policy_decision(reason=reason)

    def _close_active_policy_decision(self, *, reason: str) -> None:
        decision_id = self._active_decision_id
        if decision_id is None:
            return
        state = self._policy_decisions[decision_id]
        if state.closed:
            self._active_decision_id = None
            return
        state.closed = True
        self._active_decision_id = None
        self._emit(
            "policy_decision_cancelled",
            decision_id=decision_id,
            reason=reason,
            executed_prefix_length=state.executed_prefix_length,
            maximum_executed_steps=state.maximum_executed_steps,
            fully_cancelled=state.executed_prefix_length == 0,
            wall_timestamp=self._wall_clock(),
        )

    def record_policy_protocol_failure(
        self,
        error: str,
        *,
        chunk_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        with self._lock:
            active = None if self._active_decision_id is None else self._policy_decisions[self._active_decision_id]
            executed_prefix_length = 0 if active is None else active.executed_prefix_length
            self._emit(
                "policy_protocol_failure",
                error=str(error),
                chunk_metadata=None if chunk_metadata is None else dict(chunk_metadata),
                decision_id=None if active is None else active.decision_id,
                executed_prefix_length=executed_prefix_length,
                fully_cancelled=executed_prefix_length == 0,
                wall_timestamp=self._wall_clock(),
            )

    def record_collection_failure(self, error: str, *, stage: str) -> None:
        """Record a fail-closed runtime/storage error without mislabelling it as policy output."""

        with self._lock:
            self._emit(
                "collection_failure",
                error=str(error),
                stage=str(stage),
                wall_timestamp=self._wall_clock(),
            )

    def record_step(
        self,
        *,
        observation_timestamp: float,
        command_timestamp: float,
        source: ControlSource | str,
        raw_prediction: Any | None,
        executed_command: Any,
        action_conversion: Mapping[str, Any] | None,
        chunk_metadata: Mapping[str, Any] | None,
        observation_ref: Mapping[str, Any],
    ) -> CommandRecord:
        """Persist the raw proposal and the command actually sent to the robot."""

        source = ControlSource(source)
        with self._lock:
            if not isinstance(observation_ref, Mapping):
                raise TypeError("control_step requires a lossless observation reference")
            for key in (
                "codec_version",
                "kind",
                "inference_index",
                "npz_path",
                "npz_sha256",
                "manifest_path",
                "manifest_sha256",
            ):
                if key not in observation_ref:
                    raise ValueError(f"control_step observation reference is missing {key!r}")
            logged_chunk: dict[str, Any] | None = None
            decision_state: _PolicyDecisionState | None = None
            if source is ControlSource.POLICY:
                if observation_ref.get("kind") != "policy_inference":
                    raise ValueError("POLICY control_step requires a policy_inference observation artifact")
                if not isinstance(chunk_metadata, Mapping):
                    raise ValueError("POLICY control_step requires decision/chunk metadata")
                decision_id = chunk_metadata.get("decision_id")
                if not isinstance(decision_id, str) or not decision_id:
                    raise ValueError("POLICY control_step requires decision_id")
                chunk_id, chunk_index, generation = self._broker_coordinates(chunk_metadata)
                decision_state = self._policy_decisions.get(decision_id)
                if decision_state is None or decision_state.closed:
                    raise RuntimeError(f"POLICY control_step references unavailable decision {decision_id!r}")
                if (chunk_id, generation) != (decision_state.chunk_id, decision_state.generation):
                    raise ValueError("POLICY control_step broker identity does not match policy_decision")
                if dict(observation_ref) != decision_state.observation_ref:
                    raise ValueError("POLICY control_step observation reference does not match policy_decision")
                if chunk_index != decision_state.executed_prefix_length:
                    raise ValueError("POLICY control_step is not the next action in the executed prefix")
                logged_chunk = {
                    "decision_id": decision_id,
                    "chunk_id": chunk_id,
                    "chunk_index": chunk_index,
                    "generation": generation,
                }
            elif source is ControlSource.HUMAN:
                identity = self._current_identity
                if identity is None:
                    raise RuntimeError("HUMAN control_step requires an active attempt identity")
                expected_kind = f"human_control_{identity.episode_id}"
                if observation_ref.get("kind") != expected_kind:
                    raise ValueError(f"HUMAN control_step observation artifact kind must be {expected_kind!r}")
                if observation_ref.get("inference_index") != self._machine.next_command_id:
                    raise ValueError("HUMAN observation artifact index must equal the next control command id")
                if chunk_metadata is not None:
                    raise ValueError("non-POLICY control_step cannot reference policy chunk metadata")
            elif source is ControlSource.TRANSITION:
                identity = self._current_identity
                pending = self._machine.pending_request
                if identity is None or pending is None or pending.target_state is not ControlState.HUMAN:
                    raise RuntimeError("TRANSITION control_step requires a pending HUMAN request")
                expected_kind = f"transition_control_{identity.episode_id}"
                if observation_ref.get("kind") != expected_kind:
                    raise ValueError(f"TRANSITION observation artifact kind must be {expected_kind!r}")
                next_command_id = self._machine.next_command_id
                if observation_ref.get("inference_index") != next_command_id:
                    raise ValueError("TRANSITION observation artifact index must equal the next control command id")
                if chunk_metadata is not None or raw_prediction is not None:
                    raise ValueError("TRANSITION control_step cannot carry policy proposal/chunk metadata")
                if not isinstance(action_conversion, Mapping):
                    raise ValueError("TRANSITION control_step requires complete conversion/ACK metadata")
                if (
                    action_conversion.get("training_eligible") is not False
                    or action_conversion.get("correction_exclusion_reason") != "transition_control"
                    or action_conversion.get("request_id") != pending.request_id
                    or action_conversion.get("attempt_number") != pending.attempt_number
                    or action_conversion.get("requested_command_seq") != pending.requested_command_seq
                    or action_conversion.get("intervention_id") != pending.intervention_id
                    or not isinstance(action_conversion.get("hardware_apply"), Mapping)
                ):
                    raise ValueError("TRANSITION conversion does not match its pending request and hardware ACK")
                transition_sequence = action_conversion.get("transition_sequence")
                transition_command_id = action_conversion.get("transition_command_id")
                transition_observation_timestamp = action_conversion.get("observation_timestamp")
                hardware_apply = action_conversion["hardware_apply"]
                receipts = hardware_apply.get("driver_ack_receipt_monotonic")
                if (
                    isinstance(transition_sequence, bool)
                    or not isinstance(transition_sequence, int)
                    or transition_sequence <= 0
                    or not isinstance(transition_command_id, str)
                    or not transition_command_id.strip()
                    or isinstance(transition_observation_timestamp, bool)
                    or not isinstance(transition_observation_timestamp, int | float)
                    or not math.isfinite(transition_observation_timestamp)
                    or float(transition_observation_timestamp) > command_timestamp
                    or not isinstance(receipts, Mapping)
                    or not receipts
                ):
                    raise ValueError("TRANSITION conversion has invalid command identity/timestamps")
                receipt_values = tuple(receipts.values())
                if any(
                    isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value)
                    for value in receipt_values
                ) or not math.isclose(
                    command_timestamp,
                    max(float(value) for value in receipt_values),
                    rel_tol=0.0,
                    abs_tol=1e-12,
                ):
                    raise ValueError("TRANSITION command timestamp is not its driver ACK boundary")
                boundary = self._machine.autonomous_boundary
                if pending.attempt_number not in self._autonomous_boundary_by_attempt or boundary is None:
                    raise ValueError(
                        "TRANSITION control_step requires the first hardware ACK to seal the boundary first"
                    )
            else:
                raise ValueError(f"unsupported recorded control source {source.value!r}")
            command = self._machine.record_command(
                observation_timestamp=observation_timestamp,
                command_timestamp=command_timestamp,
                control_source=source,
                executed_action=executed_command,
                policy_raw_action=raw_prediction,
                action_conversion=action_conversion,
            )
            self._emit(
                "control_step",
                attempt_number=command.attempt_number,
                command_id=command.command_id,
                source=source,
                observation_timestamp=observation_timestamp,
                command_timestamp=command_timestamp,
                wall_timestamp=self._wall_clock(),
                raw_prediction=raw_prediction,
                executed_command=executed_command,
                action_conversion=action_conversion,
                chunk_metadata=logged_chunk,
                observation_ref=dict(observation_ref),
                intervention_id=command.intervention_id,
                correction_valid=command.correction_valid,
                correction_exclusion_reason=command.correction_exclusion_reason,
                ever_intervened=self._machine.ever_intervened,
            )
            if decision_state is not None:
                decision_state.executed_prefix_length += 1
                if decision_state.executed_prefix_length >= decision_state.maximum_executed_steps:
                    decision_state.closed = True
                    self._active_decision_id = None
                    self._emit(
                        "policy_decision_completed",
                        decision_id=decision_state.decision_id,
                        executed_prefix_length=decision_state.executed_prefix_length,
                        maximum_executed_steps=decision_state.maximum_executed_steps,
                        wall_timestamp=self._wall_clock(),
                    )
            return command

    def end_attempt(
        self,
        reason: EndReason | str,
        *,
        boundary_observation_ref: Mapping[str, Any] | None = None,
        timestamp: float | None = None,
    ) -> int:
        """End an attempt with a pending score that may be supplied later."""

        reason = EndReason(reason)
        if reason not in (EndReason.SUCCESS, EndReason.FAILURE, EndReason.TIMEOUT):
            raise ValueError("the collection UI only accepts SUCCESS, FAILURE, or TIMEOUT")
        when = self._clock() if timestamp is None else timestamp
        with self._lock:
            attempt_before_end = self._machine.attempt_number
            if attempt_before_end in self._autonomous_boundary_by_attempt:
                if boundary_observation_ref is not None:
                    existing = self._autonomous_boundary_observation_by_attempt.get(attempt_before_end)
                    supplied = self._validate_boundary_observation_ref(
                        boundary_observation_ref,
                    )
                    if existing != supplied:
                        raise ValueError("cannot replace an already frozen autonomous boundary observation")
            else:
                if boundary_observation_ref is None:
                    raise ValueError("task termination requires an exact autonomous boundary observation artifact")
                boundary_observation_ref = self._validate_boundary_observation_ref(
                    boundary_observation_ref,
                    expected_inference_index=self._machine.next_command_id,
                )
            event = self._machine.end_attempt(reason, timestamp=when)
            self._close_active_policy_decision(reason=f"attempt_ended:{reason.value}")
            self._broker.cancel_pending()
            self._end_reason_by_attempt[event.attempt_number] = reason
            boundary = self._machine.autonomous_boundary
            if boundary is None:  # pragma: no cover - state-machine invariant
                raise RuntimeError("ending an attempt did not seal an autonomous boundary")
            self._autonomous_boundary_by_attempt.setdefault(event.attempt_number, boundary)
            if event.attempt_number not in self._autonomous_boundary_observation_by_attempt:
                if boundary_observation_ref is None:  # pragma: no cover - checked above
                    raise RuntimeError("autonomous boundary observation was not frozen")
                self._autonomous_boundary_observation_by_attempt[event.attempt_number] = dict(boundary_observation_ref)
            frozen_observation_ref = self._autonomous_boundary_observation_by_attempt[event.attempt_number]
            annotation = self._annotations.get(event.attempt_number)
            autonomous_success = boundary.reason is AutonomousBoundaryReason.SUCCESS or (
                annotation is not None and math.isclose(annotation.reward, 1.0, rel_tol=0.0, abs_tol=1e-9)
            )
            self._emit(
                "attempt_ended",
                end_event=event,
                autonomous_boundary=boundary,
                autonomous_boundary_observation_ref=frozen_observation_ref,
                autonomous_success=autonomous_success,
                assisted_success=(event.ever_intervened and reason is EndReason.SUCCESS),
                reset_config_id=self._reset_config_by_attempt[event.attempt_number],
                annotation_status="pending",
                monotonic_timestamp=when,
                wall_timestamp=self._wall_clock(),
            )
            return event.attempt_number

    def abort_attempt(
        self,
        reason: EndReason | str = EndReason.OPERATOR_STOP,
        *,
        timestamp: float | None = None,
    ) -> int:
        """Close a non-task terminal attempt without inventing a task score."""

        reason = EndReason(reason)
        if reason in (EndReason.SUCCESS, EndReason.FAILURE, EndReason.TIMEOUT):
            raise ValueError("task terminal reasons must use end_attempt")
        when = self._clock() if timestamp is None else timestamp
        with self._lock:
            event = self._machine.end_attempt(reason, timestamp=when)
            self._close_active_policy_decision(reason=f"attempt_aborted:{reason.value}")
            self._broker.cancel_pending()
            self._end_reason_by_attempt[event.attempt_number] = reason
            boundary = self._machine.autonomous_boundary
            if boundary is None:  # pragma: no cover - state-machine invariant
                raise RuntimeError("aborting an attempt did not seal an autonomous boundary")
            self._autonomous_boundary_by_attempt.setdefault(event.attempt_number, boundary)
            self._unscorable_attempts.add(event.attempt_number)
            self._emit(
                "attempt_aborted",
                end_event=event,
                reset_config_id=self._reset_config_by_attempt[event.attempt_number],
                annotation_status="invalid",
                monotonic_timestamp=when,
                wall_timestamp=self._wall_clock(),
            )
            return event.attempt_number

    def annotate_terminal(
        self,
        progress: StagedProgress | str,
        *,
        attempt_number: int | None = None,
        annotator: str | None = None,
        timestamp: float | None = None,
    ) -> TerminalAnnotation:
        """Attach or replace a score tied to the frozen boundary artifact."""

        progress = StagedProgress(progress)
        when = self._clock() if timestamp is None else timestamp
        with self._lock:
            attempt = self._machine.attempt_number if attempt_number is None else attempt_number
            if attempt not in self._autonomous_boundary_by_attempt:
                raise RuntimeError(f"attempt {attempt} has no sealed autonomous boundary")
            boundary = self._autonomous_boundary_by_attempt[attempt]
            physical_end_reason = self._end_reason_by_attempt.get(attempt)
            if boundary.reason in {
                AutonomousBoundaryReason.DATA_TRUNCATION,
                AutonomousBoundaryReason.DEVICE_INTERRUPTION,
                AutonomousBoundaryReason.OPERATOR_STOP,
            }:
                raise ValueError("an unscorable interruption boundary cannot receive a task score")
            is_success = progress is StagedProgress.RELEASED_AND_STABLE
            boundary_is_success = boundary.reason is AutonomousBoundaryReason.SUCCESS
            if boundary.reason is not AutonomousBoundaryReason.FIRST_HUMAN and boundary_is_success != is_success:
                raise ValueError("SUCCESS requires released_and_stable; non-success endings must use an earlier stage")
            reward = (
                STAGED_TERMINAL_V1_SCORES[progress]
                if self._scoring_version == STAGED_TERMINAL_V1
                else float(is_success)
            )
            frozen_observation_ref = self._autonomous_boundary_observation_by_attempt.get(attempt)
            if frozen_observation_ref is None:
                raise RuntimeError(f"attempt {attempt} has no exact autonomous boundary observation artifact")
            annotation = TerminalAnnotation(
                attempt_number=attempt,
                autonomous_boundary_reason=boundary.reason,
                autonomous_boundary_timestamp=boundary.timestamp,
                physical_end_reason=physical_end_reason,
                progress=progress,
                reward=reward,
                scoring_version=self._scoring_version,
                autonomous_boundary_observation_ref=dict(frozen_observation_ref),
                annotated_at=when,
                annotator=annotator,
            )
            replaced = attempt in self._annotations
            self._annotations[attempt] = annotation
            self._emit(
                "terminal_annotation",
                identity=self._identity_by_attempt[attempt],
                annotation=annotation,
                replaced=replaced,
                autonomous_success=is_success,
                autonomous_boundary_observation_ref=frozen_observation_ref,
                wall_timestamp=self._wall_clock(),
            )
            return annotation

    def mark_correction(
        self,
        intervention_id: str,
        *,
        valid: bool,
        exclusion_reason: str | None = None,
    ) -> None:
        """Apply an explicit quality review; only ``valid=True`` enters SFT."""

        with self._lock:
            reviewed = self._machine.mark_correction(
                intervention_id,
                valid=valid,
                exclusion_reason=exclusion_reason,
            )
            previous_revision = self._correction_review_revision.get(intervention_id)
            revision = 1 if previous_revision is None else previous_revision + 1
            self._correction_review_revision[intervention_id] = revision
            self._emit(
                "correction_reviewed",
                identity=self._identity_by_attempt[reviewed.attempt_number],
                intervention=reviewed,
                review_revision=revision,
                replaces_review_revision=previous_revision,
                replacement=previous_revision is not None,
                wall_timestamp=self._wall_clock(),
            )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._close_active_policy_decision(reason="collection_closed")
            self._emit(
                "collection_closed",
                monotonic_timestamp=self._clock(),
                wall_timestamp=self._wall_clock(),
            )
            self._logger.close()


__all__ = [
    "SUPPORTED_SCORING_VERSIONS",
    "TAILRL_ACTION_LAYOUT",
    "CollectionSnapshot",
    "ControllerAdapter",
    "ControllerCommand",
    "ControllerConfirmation",
    "ControllerUnavailableError",
    "JsonlCollectionLogger",
    "MockControllerAdapter",
    "TailRLCollectionSession",
    "TerminalAnnotation",
    "UnavailableControllerAdapter",
]
