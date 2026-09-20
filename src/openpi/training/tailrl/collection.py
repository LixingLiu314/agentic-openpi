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

from openpi.training.tailrl.intervention import AutonomousBoundary
from openpi.training.tailrl.intervention import AutonomousBoundaryReason
from openpi.training.tailrl.intervention import ControlState
from openpi.training.tailrl.intervention import EndReason
from openpi.training.tailrl.intervention import InterventionStateMachine
from openpi.training.tailrl.intervention import StateChangeRequest
from openpi.training.tailrl.reward import STAGED_TERMINAL_V1
from openpi.training.tailrl.reward import STAGED_TERMINAL_V1_SCORES
from openpi.training.tailrl.reward import StagedProgress
from openpi.training.tailrl.schema import ControlSource


class ControllerUnavailableError(RuntimeError):
    """Raised when a requested control source is not connected."""


@dataclass(frozen=True)
class ControllerConfirmation:
    """Controller acknowledgement at the command boundary where it took effect."""

    request_id: int
    target_state: ControlState
    effective_at: float
    effective_command_seq: int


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

    def request_state_change(self, request: StateChangeRequest) -> None: ...

    def poll_confirmation(self) -> ControllerConfirmation | None: ...

    def read_human_command(self, observation: Mapping[str, Any]) -> ControllerCommand: ...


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

    def request_state_change(self, request: StateChangeRequest) -> None:
        del request
        raise ControllerUnavailableError(self._reason)

    def poll_confirmation(self) -> ControllerConfirmation | None:
        return None

    def read_human_command(self, observation: Mapping[str, Any]) -> ControllerCommand:
        del observation
        raise ControllerUnavailableError(self._reason)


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
        return self._confirmations.popleft() if self._confirmations else None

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


class TailRLCollectionSession:
    """Thread-safe bridge between UI requests, controller acknowledgements and logs."""

    def __init__(
        self,
        *,
        broker: ChunkCanceller,
        controller: ControllerAdapter,
        logger: JsonlCollectionLogger,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
        debounce_seconds: float = 0.25,
    ) -> None:
        self._broker = broker
        self._controller = controller
        self._logger = logger
        self._clock = clock
        self._wall_clock = wall_clock
        self._machine = InterventionStateMachine(clock=clock, debounce_seconds=debounce_seconds)
        self._lock = threading.RLock()
        self._reset_config_by_attempt: dict[int, str] = {}
        self._end_reason_by_attempt: dict[int, EndReason] = {}
        self._autonomous_boundary_by_attempt: dict[int, AutonomousBoundary] = {}
        self._annotations: dict[int, TerminalAnnotation] = {}
        self._policy_observation_not_before: float | None = None
        self._closed = False
        self._logger.start()
        self._logger.emit(
            "collection_opened",
            monotonic_timestamp=self._clock(),
            wall_timestamp=self._wall_clock(),
            controller_available=self._controller.available,
            controller_status=self._controller.status,
        )

    @property
    def controller(self) -> ControllerAdapter:
        return self._controller

    @property
    def state_machine(self) -> InterventionStateMachine:
        return self._machine

    def snapshot(self) -> CollectionSnapshot:
        with self._lock:
            pending = self._machine.pending_request
            attempt = self._machine.attempt_number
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
                    attempt in self._autonomous_boundary_by_attempt and attempt not in self._annotations
                ),
            )

    def start_attempt(
        self,
        reset_config_id: str,
        *,
        reset_confirmed: bool,
        confirmed_by: str | None = None,
        timestamp: float | None = None,
    ) -> int:
        """Start only after the operator confirms the named physical reset."""

        if not isinstance(reset_config_id, str) or not reset_config_id.strip():
            raise ValueError("reset_config_id must be a non-empty string")
        if reset_confirmed is not True:
            raise ValueError("the reset configuration must be explicitly confirmed")
        when = self._clock() if timestamp is None else timestamp
        with self._lock:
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
            self._policy_observation_not_before = when
            attempt = self._machine.attempt_number
            self._reset_config_by_attempt[attempt] = reset_config_id.strip()
            self._logger.emit(
                "attempt_started",
                attempt_number=attempt,
                reset_config_id=reset_config_id.strip(),
                reset_confirmed=True,
                reset_confirmed_by=confirmed_by,
                monotonic_timestamp=when,
                wall_timestamp=self._wall_clock(),
                policy_generation_token=generation,
            )
            return attempt

    def request_takeover(self, *, timestamp: float | None = None) -> StateChangeRequest:
        return self._request_control(ControlState.HUMAN, timestamp=timestamp, reason="operator_takeover")

    def request_policy_return(self, *, timestamp: float | None = None) -> StateChangeRequest:
        return self._request_control(ControlState.POLICY, timestamp=timestamp, reason="operator_policy_return")

    def _request_control(
        self,
        target: ControlState,
        *,
        timestamp: float | None,
        reason: str,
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
            try:
                self._controller.request_state_change(request)
            except Exception as exc:
                self._machine.cancel_state_change()
                self._logger.emit(
                    "control_request_rejected",
                    request=request,
                    error=str(exc),
                    monotonic_timestamp=self._clock(),
                    wall_timestamp=self._wall_clock(),
                )
                raise
            self._logger.emit(
                "control_requested",
                request=request,
                monotonic_timestamp=when,
                wall_timestamp=self._wall_clock(),
            )
            return request

    def poll_controller(self) -> ControllerConfirmation | None:
        """Apply at most one adapter acknowledgement at a control boundary."""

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
                    f"controller confirmed request {confirmation.request_id}, but pending request is {pending.request_id}"
                )
            # Both directions invalidate the old chunk.  On return to POLICY,
            # InterventionStateMachine additionally enforces a post-boundary
            # observation timestamp before a new inference can be installed.
            generation = self._broker.cancel_pending()
            change = self._machine.confirm_state_change(
                confirmation.request_id,
                effective_at=confirmation.effective_at,
                effective_command_seq=confirmation.effective_command_seq,
            )
            if confirmation.target_state is ControlState.POLICY:
                self._policy_observation_not_before = confirmation.effective_at
            elif confirmation.target_state is ControlState.HUMAN:
                self._policy_observation_not_before = None
                self._seal_autonomous_boundary_if_needed()
            self._logger.emit(
                "control_effective",
                change=change,
                broker_generation=generation,
                monotonic_timestamp=confirmation.effective_at,
                wall_timestamp=self._wall_clock(),
            )
            return confirmation

    def _seal_autonomous_boundary_if_needed(self) -> None:
        boundary = self._machine.autonomous_boundary
        if boundary is None:
            raise RuntimeError("effective HUMAN control did not seal an autonomous boundary")
        attempt = boundary.attempt_number
        if attempt in self._autonomous_boundary_by_attempt:
            return
        self._autonomous_boundary_by_attempt[attempt] = boundary
        self._logger.emit(
            "autonomous_boundary_sealed",
            attempt_number=attempt,
            boundary=boundary,
            reset_config_id=self._reset_config_by_attempt[attempt],
            annotation_status="pending",
            scoring_version=STAGED_TERMINAL_V1,
            wall_timestamp=self._wall_clock(),
        )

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
                self._logger.emit(
                    "fresh_policy_observation",
                    attempt_number=self._machine.attempt_number,
                    observation_timestamp=timestamp,
                    policy_boundary_timestamp=boundary,
                    wall_timestamp=self._wall_clock(),
                )

    def actual_control_source(self) -> ControlSource:
        """Return the confirmed source still issuing commands during a transition."""

        with self._lock:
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
    ) -> None:
        """Persist the raw proposal and the command actually sent to the robot."""

        source = ControlSource(source)
        with self._lock:
            command = self._machine.record_command(
                observation_timestamp=observation_timestamp,
                command_timestamp=command_timestamp,
                control_source=source,
                executed_action=executed_command,
                policy_raw_action=raw_prediction,
                action_conversion=action_conversion,
            )
            self._logger.emit(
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
                chunk_metadata=chunk_metadata,
                intervention_id=command.intervention_id,
                correction_valid=command.correction_valid,
                correction_exclusion_reason=command.correction_exclusion_reason,
            )

    def end_attempt(
        self,
        reason: EndReason | str,
        *,
        timestamp: float | None = None,
    ) -> int:
        """End an attempt with a pending score that may be supplied later."""

        reason = EndReason(reason)
        if reason not in (EndReason.SUCCESS, EndReason.FAILURE, EndReason.TIMEOUT):
            raise ValueError("the collection UI only accepts SUCCESS, FAILURE, or TIMEOUT")
        when = self._clock() if timestamp is None else timestamp
        with self._lock:
            event = self._machine.end_attempt(reason, timestamp=when)
            self._broker.cancel_pending()
            self._end_reason_by_attempt[event.attempt_number] = reason
            boundary = self._machine.autonomous_boundary
            if boundary is None:  # pragma: no cover - state-machine invariant
                raise RuntimeError("ending an attempt did not seal an autonomous boundary")
            self._autonomous_boundary_by_attempt.setdefault(event.attempt_number, boundary)
            self._logger.emit(
                "attempt_ended",
                end_event=event,
                autonomous_boundary=boundary,
                autonomous_success=(not event.ever_intervened and reason is EndReason.SUCCESS),
                assisted_success=(event.ever_intervened and reason is EndReason.SUCCESS),
                reset_config_id=self._reset_config_by_attempt[event.attempt_number],
                annotation_status="pending",
                scoring_version=STAGED_TERMINAL_V1,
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
            self._broker.cancel_pending()
            self._end_reason_by_attempt[event.attempt_number] = reason
            boundary = self._machine.autonomous_boundary
            if boundary is None:  # pragma: no cover - state-machine invariant
                raise RuntimeError("aborting an attempt did not seal an autonomous boundary")
            self._autonomous_boundary_by_attempt.setdefault(event.attempt_number, boundary)
            self._logger.emit(
                "attempt_aborted",
                end_event=event,
                reset_config_id=self._reset_config_by_attempt[event.attempt_number],
                annotation_status="invalid",
                scoring_version=STAGED_TERMINAL_V1,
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
        """Attach or replace a six-level staged score after termination."""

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
            if boundary.reason is AutonomousBoundaryReason.FIRST_HUMAN and is_success:
                raise ValueError(
                    "a first-HUMAN boundary cannot be labelled autonomous success; end success before takeover"
                )
            if boundary.reason is not AutonomousBoundaryReason.FIRST_HUMAN and boundary_is_success != is_success:
                raise ValueError("SUCCESS requires released_and_stable; non-success endings must use an earlier stage")
            annotation = TerminalAnnotation(
                attempt_number=attempt,
                autonomous_boundary_reason=boundary.reason,
                autonomous_boundary_timestamp=boundary.timestamp,
                physical_end_reason=physical_end_reason,
                progress=progress,
                reward=STAGED_TERMINAL_V1_SCORES[progress],
                scoring_version=STAGED_TERMINAL_V1,
                annotated_at=when,
                annotator=annotator,
            )
            replaced = attempt in self._annotations
            self._annotations[attempt] = annotation
            self._logger.emit(
                "terminal_annotation",
                annotation=annotation,
                replaced=replaced,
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
            self._logger.emit(
                "correction_reviewed",
                intervention=reviewed,
                wall_timestamp=self._wall_clock(),
            )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._logger.emit(
                "collection_closed",
                monotonic_timestamp=self._clock(),
                wall_timestamp=self._wall_clock(),
            )
            self._logger.close()


__all__ = [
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
