"""Hardware-independent safety state machine for the TailRL Piper bridge.

This module deliberately depends only on the Python 3.8 standard library.  A
ROS/Piper SDK process supplies timestamped feedback, forwards JSON messages to
``handle_client_message``, and consumes the pure-data result of ``tick``.

All action vectors use the openpi Piper layout::

    left joint[0:6], left gripper metres,
    right joint[0:6], right gripper metres

Feedback timestamps must use the same monotonic clock as ``BridgeCore``.
"""

# ``typing.Tuple``/``Optional`` are intentional: this file must import on
# Python 3.8, including when annotations are inspected at runtime.
# ruff: noqa: UP006, UP007, UP035, UP038

from dataclasses import dataclass
import math
import threading
import time
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

PROTOCOL_VERSION = "tailrl_piper_bridge_v5"
ACTION_DIM = 14
SIDE_ORDER = ("left", "right")
GRIPPER_INDICES = (6, 13)
GRIPPER_COMMAND_MIN_M = 0.0
GRIPPER_COMMAND_MAX_M = 0.1
GRIPPER_FEEDBACK_MAX_M = 0.12
GRIPPER_SATURATION_SCHEMA = "piper_gripper_saturation_v1"

PHASE_POLICY = "policy"
PHASE_POLICY_PAUSED = "policy_paused"
PHASE_POLICY_RESUMING = "policy_resuming"
PHASE_STANDBY = "standby"
PHASE_WAITING_TEACH = "waiting_teach"
PHASE_WAITING_OPERATOR_CONFIRMATION = "waiting_operator_confirmation"
PHASE_ALIGNING = "aligning"
PHASE_READY_FOR_COMMIT = "ready_for_commit"
PHASE_HUMAN = "human"
PHASE_RESET = "reset"
PHASE_FAULT = "fault"
PHASE_CLOSED = "closed"


def _is_finite_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


def _validate_vector(values: Sequence[float], length: int, name: str) -> Tuple[float, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError(f"{name} must be a sequence")
    converted = tuple(float(value) for value in values)
    if len(converted) != length or not all(math.isfinite(value) for value in converted):
        raise ValueError(f"{name} must contain {length} finite values")
    return converted


def _validate_positive(value: float, name: str, *, allow_zero: bool = False) -> None:
    valid = _is_finite_number(value) and (value >= 0 if allow_zero else value > 0)
    if not valid:
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {qualifier}")


def _saturate_command_grippers(
    action: Sequence[float],
) -> Tuple[Tuple[float, ...], Dict[str, Any]]:
    """Clip only gripper dimensions into the Piper command range.

    Feedback is allowed through 0.12 m, but an emitted SDK/ROS command must be
    in [0, 0.1] m.  Returning detached audit metadata lets the client preserve
    the feedback-derived proposal separately from the command actually sent.
    """

    raw = _validate_vector(action, ACTION_DIM, "Piper action")
    result = list(raw)
    for index in GRIPPER_INDICES:
        result[index] = min(GRIPPER_COMMAND_MAX_M, max(GRIPPER_COMMAND_MIN_M, raw[index]))
    command = tuple(result)
    input_grippers = [raw[index] for index in GRIPPER_INDICES]
    output_grippers = [command[index] for index in GRIPPER_INDICES]
    metadata = {
        "schema_version": GRIPPER_SATURATION_SCHEMA,
        "indices": list(GRIPPER_INDICES),
        "units": "m",
        "minimum_m": GRIPPER_COMMAND_MIN_M,
        "maximum_m": GRIPPER_COMMAND_MAX_M,
        "input_gripper_m": input_grippers,
        "output_gripper_m": output_grippers,
        "clipped": [input_grippers[index] != output_grippers[index] for index in range(len(input_grippers))],
    }
    return command, metadata


@dataclass(frozen=True)
class BridgeConfig:
    """Timing and safety limits for one bridge instance."""

    active_sides: Tuple[str, ...] = ("right",)
    policy_target_left: str = "/tailrl/policy_target_left"
    policy_target_right: str = "/tailrl/policy_target_right"
    reset_target_left: str = "/tailrl/reset_target_left"
    reset_target_right: str = "/tailrl/reset_target_right"
    reset_applied: str = "/tailrl/reset_applied"
    puppet_command_left: str = "/master/joint_left"
    puppet_command_right: str = "/master/joint_right"
    servo_rate_hz: float = 100.0
    minimum_feedback_hz: float = 60.0
    feedback_timeout_seconds: float = 0.1
    standby_stable_seconds: float = 0.2
    teach_stable_seconds: float = 0.3
    heartbeat_period_seconds: float = 0.1
    alignment_settle_seconds: float = 0.2
    alignment_start_joint_error_rad: float = math.radians(30.0)
    alignment_joint_speed_rad_per_second: float = math.radians(8.0)
    alignment_gripper_speed_m_per_second: float = 0.02
    alignment_master_motion_joint_rad: float = math.radians(10.0)
    alignment_master_motion_gripper_m: float = 0.003
    alignment_settle_joint_error_rad: float = math.radians(1.0)
    alignment_settle_gripper_error_m: float = 0.003
    human_follow_joint_error_rad: float = math.radians(60.0)
    allow_policy_return: bool = False

    def __post_init__(self) -> None:
        sides = tuple(self.active_sides)
        if not sides or len(sides) != len(set(sides)) or not set(sides).issubset(set(SIDE_ORDER)):
            raise ValueError("active_sides must contain one or two unique values from ('left', 'right')")
        object.__setattr__(self, "active_sides", tuple(side for side in SIDE_ORDER if side in sides))

        topic_names = (
            "policy_target_left",
            "policy_target_right",
            "reset_target_left",
            "reset_target_right",
            "reset_applied",
            "puppet_command_left",
            "puppet_command_right",
        )
        for name in topic_names:
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty topic name")
            if not value.startswith("/"):
                raise ValueError(f"{name} must be an absolute ROS topic beginning with '/'")
        for side in SIDE_ORDER:
            if getattr(self, f"policy_target_{side}") == getattr(self, f"puppet_command_{side}"):
                raise ValueError(f"{side} policy input and puppet command topics must differ")
        if len({getattr(self, name) for name in topic_names}) != len(topic_names):
            raise ValueError("all four policy input and puppet command topics must be globally distinct")

        _validate_positive(self.servo_rate_hz, "servo_rate_hz")
        if not math.isclose(self.servo_rate_hz, 100.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("the validated Piper servo contract requires exactly 100 Hz")
        _validate_positive(self.minimum_feedback_hz, "minimum_feedback_hz", allow_zero=True)
        if self.minimum_feedback_hz < 60.0:
            raise ValueError("minimum_feedback_hz must be at least 60; observed feedback must be strictly faster")

        positive_names = (
            "feedback_timeout_seconds",
            "standby_stable_seconds",
            "teach_stable_seconds",
            "heartbeat_period_seconds",
            "alignment_settle_seconds",
            "alignment_start_joint_error_rad",
            "alignment_joint_speed_rad_per_second",
            "alignment_gripper_speed_m_per_second",
            "alignment_master_motion_joint_rad",
            "alignment_master_motion_gripper_m",
            "alignment_settle_joint_error_rad",
            "alignment_settle_gripper_error_m",
            "human_follow_joint_error_rad",
        )
        for name in positive_names:
            _validate_positive(getattr(self, name), name)
        if not isinstance(self.allow_policy_return, bool):
            raise ValueError("allow_policy_return must be bool")


@dataclass(frozen=True)
class MasterFeedback:
    """One master arm sample, stamped on receipt with the bridge clock."""

    joints_rad: Tuple[float, ...]
    gripper_m: float
    timestamp: float
    feedback_rate_hz: float
    ctrl_mode: int
    teach_status: int
    healthy: bool = True
    fault: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "joints_rad", _validate_vector(self.joints_rad, 6, "master joints_rad"))
        for name in ("gripper_m", "timestamp", "feedback_rate_hz"):
            value = getattr(self, name)
            if not _is_finite_number(value):
                raise ValueError(f"master {name} must be finite")
            object.__setattr__(self, name, float(value))
        if not GRIPPER_COMMAND_MIN_M <= self.gripper_m <= GRIPPER_FEEDBACK_MAX_M:
            raise ValueError("master gripper_m feedback must be within [0, 0.12] metres")
        if self.feedback_rate_hz < 0:
            raise ValueError("master feedback_rate_hz must be non-negative")
        if isinstance(self.ctrl_mode, bool) or not isinstance(self.ctrl_mode, int):
            raise ValueError("master ctrl_mode must be int")
        if isinstance(self.teach_status, bool) or not isinstance(self.teach_status, int):
            raise ValueError("master teach_status must be int")
        if not isinstance(self.healthy, bool) or not isinstance(self.fault, str):
            raise ValueError("master healthy/fault fields have invalid types")


@dataclass(frozen=True)
class PuppetFeedback:
    """One commanded (puppet) arm sample, stamped on receipt."""

    joints_rad: Tuple[float, ...]
    gripper_m: float
    timestamp: float
    feedback_rate_hz: float
    healthy: bool = True
    fault: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "joints_rad", _validate_vector(self.joints_rad, 6, "puppet joints_rad"))
        for name in ("gripper_m", "timestamp", "feedback_rate_hz"):
            value = getattr(self, name)
            if not _is_finite_number(value):
                raise ValueError(f"puppet {name} must be finite")
            object.__setattr__(self, name, float(value))
        if not GRIPPER_COMMAND_MIN_M <= self.gripper_m <= GRIPPER_FEEDBACK_MAX_M:
            raise ValueError("puppet gripper_m feedback must be within [0, 0.12] metres")
        if self.feedback_rate_hz < 0:
            raise ValueError("puppet feedback_rate_hz must be non-negative")
        if not isinstance(self.healthy, bool) or not isinstance(self.fault, str):
            raise ValueError("puppet healthy/fault fields have invalid types")


@dataclass(frozen=True)
class ServoIntent:
    """A 14-D command for the hardware process to send at this tick."""

    action: Optional[Tuple[float, ...]]
    source: str
    timestamp: float
    fail_closed: bool = False
    policy_source_session: Optional[str] = None
    policy_source_sequence: Optional[int] = None
    reset_source_session: Optional[str] = None
    reset_transaction_id: Optional[str] = None
    reset_source_sequence: Optional[int] = None
    reset_attempt_number: Optional[int] = None
    reset_config_id: Optional[str] = None
    reset_config_hash: Optional[str] = None
    reset_bridge_epoch: Optional[str] = None
    reset_final: Optional[bool] = None
    transition_request_id: Optional[int] = None
    transition_attempt_number: Optional[int] = None
    transition_requested_command_seq: Optional[int] = None
    transition_intervention_id: Optional[str] = None
    transition_phase: Optional[str] = None


@dataclass(frozen=True)
class TickResult:
    """Pure-data output from one state-machine/servo tick."""

    phase: str
    servo_intent: Optional[ServoIntent]
    standby_sides: Tuple[str, ...]
    outbound_messages: Tuple[Dict[str, Any], ...]


@dataclass(frozen=True)
class _PendingRequest:
    request_id: int
    attempt_number: int
    target_state: str
    requested_command_seq: int
    intervention_id: Optional[str]


@dataclass(frozen=True)
class _PendingReset:
    round_id: str
    group_id: str
    episode_id: str
    initial_config_id: str
    member_index: int
    attempt_number: int
    reset_transaction_id: str
    reset_config_hash: str
    reset_source_session: str
    policy_source_session: str
    bridge_epoch: str


class BridgeCore:
    """Thread-safe, hardware-independent Piper bridge state machine."""

    def __init__(
        self,
        config: BridgeConfig,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config
        self._clock = clock
        self._lock = threading.RLock()

        self._phase = PHASE_POLICY
        self._detail = "policy servo enabled"
        self._fault = ""
        self._pending: Optional[_PendingRequest] = None

        self._master_feedback: Dict[str, MasterFeedback] = {}
        self._puppet_feedback: Dict[str, PuppetFeedback] = {}
        self._policy_action: Optional[Tuple[float, ...]] = None
        self._policy_action_timestamp: Optional[float] = None
        self._policy_action_generation = 0
        self._policy_source_session: Optional[str] = None
        self._policy_source_sequence: Optional[int] = None
        self._hold_action: Optional[Tuple[float, ...]] = None
        self._last_servo_action: Optional[Tuple[float, ...]] = None
        self._last_applied_action: Optional[Tuple[float, ...]] = None
        self._last_applied_policy_source_session: Optional[str] = None
        self._last_applied_policy_source_sequence: Optional[int] = None
        self._last_bridge_command_sequence: Optional[int] = None
        self._pending_servo_intent: Optional[ServoIntent] = None
        self._policy_pause_generation = 0
        self._policy_pause_action_generation: Optional[int] = None
        self._policy_pause_source_session: Optional[str] = None
        self._policy_pause_source_sequence: Optional[int] = None
        self._pending_policy_resume_source_session: Optional[str] = None
        self._pending_policy_resume_source_sequence: Optional[int] = None
        self._last_resumed_policy_pause_generation = 0
        self._last_resumed_policy_source_session: Optional[str] = None
        self._last_resumed_policy_source_sequence: Optional[int] = None
        self._pending_human_commit: Optional[_PendingRequest] = None
        self._pending_hold_ack: Optional[_PendingRequest] = None
        self._pending_hold_reset: Optional[_PendingReset] = None
        self._pending_hold_reason: Optional[str] = None

        # Bound by BridgeService before the first status or hardware write.
        # This process epoch is then pinned into every source acknowledgement.
        self._bridge_session_id: Optional[str] = None
        self._puppet_command_session_id: Optional[str] = None
        self._previous_bridge_session_id: Optional[str] = None

        self._pending_reset: Optional[_PendingReset] = None
        self._reset_action: Optional[Tuple[float, ...]] = None
        self._reset_action_timestamp: Optional[float] = None
        self._reset_source_session: Optional[str] = None
        self._reset_transaction_id: Optional[str] = None
        self._reset_source_sequence: Optional[int] = None
        self._reset_final: Optional[bool] = None
        self._last_applied_reset_source_session: Optional[str] = None
        self._last_applied_reset_transaction_id: Optional[str] = None
        self._last_applied_reset_source_sequence: Optional[int] = None
        self._last_applied_reset_bridge_command_sequence: Optional[int] = None
        self._last_applied_reset_action: Optional[Tuple[float, ...]] = None
        self._last_applied_reset_final = False
        self._last_completed_reset: Optional[Dict[str, Any]] = None

        self._standby_stable_since: Optional[float] = None
        self._teach_stable_since: Optional[float] = None
        self._alignment_settled_since: Optional[float] = None
        self._alignment_anchor_master: Optional[Tuple[float, ...]] = None
        self._alignment_command: Optional[Tuple[float, ...]] = None

        self._pending_standby_sides: Tuple[str, ...] = ()
        self._next_servo_at: Optional[float] = None
        self._force_servo = False
        self._last_status_at: Optional[float] = None
        self._status_dirty = True
        self._human_sequence = 0
        self._transition_sequence = 0

    @property
    def config(self) -> BridgeConfig:
        return self._config

    @property
    def phase(self) -> str:
        with self._lock:
            return self._phase

    @property
    def fault(self) -> str:
        with self._lock:
            return self._fault

    def bind_bridge_epoch(self, bridge_session_id: str, puppet_command_session_id: str) -> None:
        """Pin the hardware-process epoch before publishing any status."""

        bridge = self._validate_bridge_epoch(bridge_session_id)
        command = f"tailrl_bridge_command:{bridge}"
        if puppet_command_session_id != command:
            raise ValueError("puppet command session does not match the bridge epoch")
        with self._lock:
            current = (self._bridge_session_id, self._puppet_command_session_id)
            wanted = (bridge, command)
            if current != (None, None) and current != wanted:
                self._enter_fault("bridge epoch changed while the core was running")
                raise ValueError("bridge epoch changed while the core was running")
            self._bridge_session_id, self._puppet_command_session_id = wanted
            self._status_dirty = True

    def set_reset_action(
        self,
        action: Sequence[float],
        timestamp: Optional[float],
        *,
        reset_source_session: str,
        reset_transaction_id: str,
        reset_source_sequence: int,
        attempt_number: int,
        reset_config_id: str,
        reset_config_hash: str,
        bridge_epoch: str,
        final: bool,
    ) -> None:
        """Accept exactly one new paired RESET target for the active transaction."""

        now = self._resolve_time(timestamp)
        converted = _validate_vector(action, ACTION_DIM, "reset action")
        session = self._validate_identifier(reset_source_session, "reset_source_session")
        transaction = self._validate_identifier(reset_transaction_id, "reset_transaction_id")
        config_id = self._validate_identifier(reset_config_id, "reset_config_id")
        config_hash = self._validate_sha256(reset_config_hash, "reset_config_hash")
        epoch = self._validate_bridge_epoch(bridge_epoch)
        if isinstance(reset_source_sequence, bool) or not isinstance(reset_source_sequence, int):
            raise ValueError("reset_source_sequence must be an integer")
        if not 1 <= reset_source_sequence <= 2**32 - 1:
            raise ValueError("reset_source_sequence must be in [1, 2^32-1]")
        if isinstance(attempt_number, bool) or not isinstance(attempt_number, int) or attempt_number <= 0:
            raise ValueError("reset attempt_number must be positive")
        if not isinstance(final, bool):
            raise ValueError("reset final must be bool")
        with self._lock:
            pending = self._pending_reset
            if self._phase != PHASE_RESET or pending is None:
                self._enter_fault("RESET target arrived without an active reset transaction")
                raise ValueError("RESET target arrived without an active reset transaction")
            expected = (
                pending.reset_source_session,
                pending.reset_transaction_id,
                pending.attempt_number,
                pending.initial_config_id,
                pending.reset_config_hash,
                pending.bridge_epoch,
            )
            received = (session, transaction, attempt_number, config_id, config_hash, epoch)
            if received != expected:
                self._enter_fault("RESET target identity does not match reset_prepare")
                raise ValueError("RESET target identity does not match reset_prepare")
            previous = self._reset_source_sequence or 0
            if reset_source_sequence != previous + 1:
                self._enter_fault(
                    "RESET source sequence must be contiguous ({} != {})".format(
                        reset_source_sequence,
                        previous + 1,
                    )
                )
                raise ValueError("RESET source sequence must be contiguous")
            if self._reset_final is True:
                self._enter_fault("RESET target arrived after the final source token")
                raise ValueError("RESET target arrived after the final source token")
            if self._pending_servo_intent is not None:
                self._enter_fault("RESET target arrived before the prior hardware apply completed")
                raise ValueError("RESET target arrived before the prior hardware apply completed")
            self._reset_action = converted
            self._reset_action_timestamp = now
            self._reset_source_session = session
            self._reset_transaction_id = transaction
            self._reset_source_sequence = reset_source_sequence
            self._reset_final = final
            self._force_servo = True
            self._status_dirty = True

    def set_policy_action(
        self,
        action: Sequence[float],
        timestamp: Optional[float],
        source_session: str,
        source_sequence: int,
    ) -> None:
        """Record the latest 14-D policy target.

        The target is frozen at HUMAN prepare time.  Later policy updates do
        not move either arm while takeover is pending or committed.
        """

        now = self._resolve_time(timestamp)
        try:
            converted = _validate_vector(action, ACTION_DIM, "policy action")
            session, sequence = self._validate_policy_source_token(source_session, source_sequence)
        except (TypeError, ValueError) as exc:
            with self._lock:
                self._enter_fault(f"invalid policy action: {exc}")
            raise
        with self._lock:
            if self._phase in (PHASE_FAULT, PHASE_CLOSED):
                return
            if self._phase == PHASE_RESET:
                self._enter_fault("POLICY target arrived while RESET owns the command source")
                raise ValueError("POLICY target arrived while RESET owns the command source")
            if self._policy_source_session is not None and session != self._policy_source_session:
                self._enter_fault("policy source session changed without a bridge restart")
                raise ValueError("policy source session changed without a bridge restart")
            if self._policy_source_sequence is not None and sequence <= self._policy_source_sequence:
                self._enter_fault(
                    f"policy source sequence must strictly increase ({sequence} <= {self._policy_source_sequence})"
                )
                raise ValueError(
                    f"policy source sequence must strictly increase ({sequence} <= {self._policy_source_sequence})"
                )
            self._policy_action = converted
            self._policy_action_timestamp = now
            self._policy_action_generation += 1
            self._policy_source_session = session
            self._policy_source_sequence = sequence
            if self._phase in (PHASE_POLICY_PAUSED, PHASE_POLICY_RESUMING):
                # Publish a prompt status ACK for a post-pause no-motion seed.
                self._status_dirty = True

    def update_master_feedback(self, side: str, feedback: MasterFeedback) -> None:
        """Store one master feedback sample; out-of-order data faults closed."""

        self._validate_side(side)
        if not isinstance(feedback, MasterFeedback):
            raise TypeError("feedback must be MasterFeedback")
        with self._lock:
            previous = self._master_feedback.get(side)
            if previous is not None and feedback.timestamp < previous.timestamp:
                self._enter_fault(f"{side} master feedback timestamp moved backwards")
                return
            self._master_feedback[side] = feedback
            if side in self._config.active_sides and (not feedback.healthy or feedback.fault):
                reason = feedback.fault or "unhealthy feedback"
                self._enter_fault(f"{side} master fault: {reason}")

    def update_puppet_feedback(self, side: str, feedback: PuppetFeedback) -> None:
        """Store one puppet feedback sample; out-of-order data faults closed."""

        self._validate_side(side)
        if not isinstance(feedback, PuppetFeedback):
            raise TypeError("feedback must be PuppetFeedback")
        with self._lock:
            previous = self._puppet_feedback.get(side)
            if previous is not None and feedback.timestamp < previous.timestamp:
                self._enter_fault(f"{side} puppet feedback timestamp moved backwards")
                return
            self._puppet_feedback[side] = feedback
            if side in self._config.active_sides and (not feedback.healthy or feedback.fault):
                reason = feedback.fault or "unhealthy feedback"
                self._enter_fault(f"{side} puppet fault: {reason}")

    def handle_client_message(self, payload: Mapping[str, Any], now: Optional[float] = None) -> Dict[str, Any]:
        """Apply one decoded JSON object and return an immediate status reply.

        Protocol errors never escape into the socket loop: they transition the
        bridge to ``fault`` so the next tick carries a fail-closed intent.
        """

        current_time = self._resolve_time(now)
        with self._lock:
            if self._phase in (PHASE_FAULT, PHASE_CLOSED):
                return self._emit_status(current_time)
            try:
                self._handle_client_message(payload, current_time)
            except (KeyError, TypeError, ValueError) as exc:
                self._enter_fault(f"protocol error: {exc}")
            return self._emit_status(current_time)

    def status_message(self, now: Optional[float] = None) -> Dict[str, Any]:
        """Build a status snapshot without changing heartbeat scheduling."""

        current_time = self._resolve_time(now)
        with self._lock:
            return self._build_status(current_time)

    def report_fault(self, reason: str, now: Optional[float] = None) -> Dict[str, Any]:
        """Let the hardware process fail closed after an SDK/transport error."""

        current_time = self._resolve_time(now)
        with self._lock:
            self._enter_fault(str(reason).strip() or "unspecified hardware fault")
            return self._emit_status(current_time)

    def close(self, reason: str = "bridge closed", now: Optional[float] = None) -> Dict[str, Any]:
        """Permanently close this core and request fail-closed hardware handling."""

        current_time = self._resolve_time(now)
        with self._lock:
            self._enter_closed(str(reason).strip() or "bridge closed")
            return self._emit_status(current_time)

    def tick(self, now: Optional[float] = None) -> TickResult:
        """Advance safety state and, when due, produce one 100 Hz servo intent."""

        current_time = self._resolve_time(now)
        with self._lock:
            self._advance_state(current_time)

            standby_sides = self._pending_standby_sides
            self._pending_standby_sides = ()

            servo_intent = None
            if self._force_servo or self._servo_due(current_time):
                if self._pending_servo_intent is not None:
                    self._enter_fault("previous servo intent has no successful hardware.apply acknowledgement")
                servo_intent = self._make_servo_intent(current_time)
                if servo_intent is not None and not servo_intent.fail_closed:
                    self._pending_servo_intent = servo_intent
                self._force_servo = False
                self._next_servo_at = current_time + 1.0 / self._config.servo_rate_hz

            messages = []
            heartbeat_due = (
                self._last_status_at is None
                or current_time - self._last_status_at >= self._config.heartbeat_period_seconds
            )
            if self._status_dirty or heartbeat_due:
                messages.append(self._emit_status(current_time))

            return TickResult(
                phase=self._phase,
                servo_intent=servo_intent,
                standby_sides=standby_sides,
                outbound_messages=tuple(messages),
            )

    def confirm_hardware_apply(
        self,
        intent: ServoIntent,
        apply_metadata: Mapping[str, Any],
        policy_applied_metadata: Optional[Mapping[str, Any]] = None,
        now: Optional[float] = None,
        reset_applied_metadata: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], ...]:
        """Commit one intent only after the backend proves both SDK writes.

        ``tick`` proposes an intent; this method is the sole point that makes
        it an applied command in the protocol state.  The service calls it
        synchronously after ``hardware.apply`` returns and before publishing
        any IPC messages derived from that tick.
        """

        current_time = self._resolve_time(now)
        with self._lock:
            if not isinstance(intent, ServoIntent) or intent != self._pending_servo_intent:
                raise ValueError("hardware apply acknowledgement does not match the pending servo intent")
            normalized_apply = self._validate_hardware_apply_metadata(apply_metadata, intent.source)
            command_sequence = normalized_apply["bridge_command_sequence"]
            if (
                self._last_bridge_command_sequence is not None
                and command_sequence <= self._last_bridge_command_sequence
            ):
                raise ValueError("hardware apply bridge command sequence did not strictly advance")
            normalized_policy = None
            normalized_reset = None
            if intent.source == "policy":
                token_is_new = (intent.policy_source_session, intent.policy_source_sequence) != (
                    self._last_applied_policy_source_session,
                    self._last_applied_policy_source_sequence,
                )
                if token_is_new:
                    normalized_policy = self._validate_policy_applied_metadata(policy_applied_metadata, intent)
                    if normalized_policy["puppet_command_sequence"] != normalized_apply["bridge_command_sequence"]:
                        raise ValueError("policy and hardware apply acknowledgements identify different commands")
                    if normalized_policy["driver_boot_ids"] != normalized_apply["driver_boot_ids"]:
                        raise ValueError("policy and hardware apply acknowledgements identify different driver boots")
                    if (
                        normalized_policy["driver_ack_receipt_monotonic"]
                        != normalized_apply["driver_ack_receipt_monotonic"]
                    ):
                        raise ValueError(
                            "policy and hardware apply acknowledgements identify different driver receipts"
                        )
                if self._phase == PHASE_POLICY_RESUMING:
                    expected = (
                        self._pending_policy_resume_source_session,
                        self._pending_policy_resume_source_sequence,
                    )
                    actual = (intent.policy_source_session, intent.policy_source_sequence)
                    if actual != expected:
                        raise ValueError("applied POLICY resume token differs from the requested seed token")
            elif intent.source == "reset":
                normalized_reset = self._validate_reset_applied_metadata(reset_applied_metadata, intent)
                if normalized_reset["bridge_command_sequence"] != normalized_apply["bridge_command_sequence"]:
                    raise ValueError("RESET and hardware apply acknowledgements identify different commands")
                if normalized_reset["hardware_apply"] != normalized_apply:
                    raise ValueError("RESET applied metadata does not contain the exact hardware apply evidence")

            self._pending_servo_intent = None
            self._last_applied_action = intent.action
            self._last_bridge_command_sequence = command_sequence
            messages = []
            if intent.source == "policy":
                if token_is_new:
                    self._last_applied_policy_source_session = intent.policy_source_session
                    self._last_applied_policy_source_sequence = intent.policy_source_sequence
                    self._status_dirty = True
                if self._phase == PHASE_POLICY_RESUMING:
                    self._last_resumed_policy_pause_generation = self._policy_pause_generation
                    self._last_resumed_policy_source_session = intent.policy_source_session
                    self._last_resumed_policy_source_sequence = intent.policy_source_sequence
                    self._pending_policy_resume_source_session = None
                    self._pending_policy_resume_source_sequence = None
                    self._policy_pause_action_generation = None
                    self._policy_pause_source_session = None
                    self._policy_pause_source_sequence = None
                    self._hold_action = None
                    self._set_phase(PHASE_POLICY, "POLICY resumed after the exact no-motion seed was applied")
                    messages.append(self._emit_status(current_time))
            elif intent.source == "reset":
                assert normalized_reset is not None
                self._last_applied_reset_source_session = intent.reset_source_session
                self._last_applied_reset_transaction_id = intent.reset_transaction_id
                self._last_applied_reset_source_sequence = intent.reset_source_sequence
                self._last_applied_reset_bridge_command_sequence = command_sequence
                self._last_applied_reset_action = intent.action
                self._last_applied_reset_final = bool(intent.reset_final)
                self._status_dirty = True
            elif intent.source == "human":
                human_message = self._human_command_message(intent, normalized_apply)
                pending_commit = self._pending_human_commit
                if pending_commit is not None:
                    messages.append(self._human_commit_ack_message(pending_commit, intent, normalized_apply))
                    human_message["commit_request_id"] = pending_commit.request_id
                    human_message["commit_requested_command_seq"] = pending_commit.requested_command_seq
                    human_message["commit_intervention_id"] = pending_commit.intervention_id
                    self._pending_human_commit = None
                messages.append(human_message)
            elif intent.transition_request_id is not None:
                messages.append(self._transition_command_message(intent, normalized_apply))
            return tuple(messages)

    def confirm_fail_closed(self, now: Optional[float] = None) -> Tuple[Dict[str, Any], ...]:
        """ACK a client hold only after backend fail-closed completed.

        ``handle_client_message`` merely latches the request and faults the
        state machine.  The service calls this method after
        ``hardware.fail_closed`` returns successfully, which makes the ACK a
        proof of both the final TRANSITION watermark and safe ownership
        revocation.
        """

        current_time = self._resolve_time(now)
        with self._lock:
            reason = self._pending_hold_reason
            if reason is None:
                return ()
            request = self._pending_hold_ack
            reset = self._pending_hold_reset
            message: Dict[str, Any] = {
                "protocol_version": PROTOCOL_VERSION,
                "message_type": "hold_ack",
                "phase": PHASE_FAULT,
                "fault": self._fault,
                "reason": reason,
                "ack_timestamp": current_time,
                "bridge_session_id": self._bridge_session_id,
                "puppet_command_session_id": self._puppet_command_session_id,
                "last_transition_sequence": self._transition_sequence,
                "last_bridge_command_sequence": self._last_bridge_command_sequence or 0,
                "last_reset_source_sequence": self._last_applied_reset_source_sequence or 0,
                "last_reset_bridge_command_sequence": self._last_applied_reset_bridge_command_sequence or 0,
                "hardware_fail_closed": True,
                "ack_semantics": "hardware_fail_closed_returned_without_exception",
                "active_sides": list(self._config.active_sides),
            }
            if request is not None:
                message.update(
                    {
                        "request_id": request.request_id,
                        "attempt_number": request.attempt_number,
                        "target_state": request.target_state,
                        "requested_command_seq": request.requested_command_seq,
                        "intervention_id": request.intervention_id,
                    }
                )
            if reset is not None:
                message.update(self._reset_identity_payload(reset))
            self._pending_hold_ack = None
            self._pending_hold_reset = None
            self._pending_hold_reason = None
            return (message,)

    def _handle_client_message(self, payload: Mapping[str, Any], now: float) -> None:
        if not isinstance(payload, Mapping):
            raise TypeError("client message must be a JSON object")
        if payload.get("protocol_version") != PROTOCOL_VERSION:
            raise ValueError("protocol_version mismatch")
        message_type = payload.get("message_type")
        if not isinstance(message_type, str):
            raise ValueError("message_type must be a string")
        if message_type == "client_close":
            self._enter_closed("client requested close")
            return
        if message_type == "hold":
            if "active_sides" in payload:
                self._validate_active_sides(payload.get("active_sides"))
            reason = payload.get("reason", "client requested hold")
            if not isinstance(reason, str):
                raise ValueError("hold reason must be a string")
            normalized_reason = reason.strip() or "no reason supplied"
            self._pending_hold_ack = self._pending
            self._pending_hold_reset = self._pending_reset
            self._pending_hold_reason = normalized_reason
            self._enter_fault(f"client hold: {normalized_reason}")
            return

        if message_type == "audit_resume":
            self._validate_active_sides(payload.get("active_sides"))
            self._handle_audit_resume(payload)
            return

        if message_type in ("reset_prepare", "reset_complete"):
            self._validate_active_sides(payload.get("active_sides"))
            pending = self._reset_from_payload(payload)
            if message_type == "reset_prepare":
                self._handle_reset_prepare(pending, now)
            else:
                self._handle_reset_complete(pending, payload, now)
            return

        if message_type in ("policy_pause", "policy_resume"):
            self._validate_active_sides(payload.get("active_sides"))
            generation = payload.get("pause_generation")
            if isinstance(generation, bool) or not isinstance(generation, int) or generation <= 0:
                raise ValueError("pause_generation must be a positive integer")
            if message_type == "policy_pause":
                reason = payload.get("reason")
                if not isinstance(reason, str) or not reason.strip():
                    raise ValueError("policy_pause reason must be a non-empty string")
                self._handle_policy_pause(generation, reason.strip(), now)
            else:
                session, sequence = self._validate_policy_source_token(
                    payload.get("expected_policy_source_session"),
                    payload.get("expected_policy_source_sequence"),
                )
                self._handle_policy_resume(generation, session, sequence, now)
            return

        self._validate_active_sides(payload.get("active_sides"))
        request = self._request_from_payload(payload)
        if message_type == "prepare":
            self._handle_prepare(request, now)
        elif message_type == "operator_confirm":
            self._handle_operator_confirm(request, now)
        elif message_type == "commit":
            self._handle_commit(request, now)
        else:
            raise ValueError(f"unsupported message_type {message_type!r}")

    def _handle_audit_resume(self, payload: Mapping[str, Any]) -> None:
        """Continue the collection-global TRANSITION sequence on a fresh bridge.

        A replacement bridge has no command state yet.  It may inherit only
        the audit counter from a durably held predecessor; hardware command
        counters remain process-local and restart at one.
        """

        if self._phase != PHASE_POLICY:
            raise ValueError("audit_resume is only valid in the initial POLICY phase")
        if (
            self._policy_action is not None
            or self._last_applied_action is not None
            or self._pending is not None
            or self._pending_reset is not None
            or self._transition_sequence != 0
            or self._previous_bridge_session_id is not None
        ):
            raise ValueError("audit_resume must precede every command and control request")
        previous_epoch = self._validate_bridge_epoch(payload.get("previous_bridge_session_id"))
        if previous_epoch == self._bridge_session_id:
            raise ValueError("replacement bridge epoch must differ from its predecessor")
        sequence = payload.get("previous_transition_sequence")
        if isinstance(sequence, bool) or not isinstance(sequence, int) or not 0 <= sequence <= 2**32 - 1:
            raise ValueError("previous_transition_sequence must be an integer in [0, 2^32-1]")
        self._previous_bridge_session_id = previous_epoch
        self._transition_sequence = sequence
        self._set_phase(PHASE_POLICY, "replacement bridge inherited the durable TRANSITION audit watermark")

    def _handle_reset_prepare(self, reset: _PendingReset, now: float) -> None:
        if self._bridge_session_id is None or self._puppet_command_session_id is None:
            raise ValueError("bridge epoch is not bound")
        if reset.bridge_epoch != self._bridge_session_id:
            raise ValueError("reset_prepare bridge epoch does not match this bridge process")
        if self._pending is not None or self._pending_human_commit is not None or self._pending_reset is not None:
            raise ValueError("reset_prepare is invalid while another request is pending")
        if self._phase not in (PHASE_POLICY, PHASE_POLICY_PAUSED):
            raise ValueError("reset_prepare is only valid from policy or policy_paused")
        problem = self._feedback_problem(now)
        if problem:
            raise ValueError(problem)

        if self._phase == PHASE_POLICY:
            self._policy_pause_generation += 1
            self._policy_pause_action_generation = self._policy_action_generation
            if self._last_applied_policy_source_session is None:
                # Initial startup has no unrecorded seed.  Reserve a recoverable
                # baseline in the environment's policy session at sequence 0;
                # the first post-reset seed must therefore be exact sequence 1.
                if self._last_applied_action is not None:
                    raise ValueError("applied POLICY action is missing its source token")
                self._policy_pause_source_session = reset.policy_source_session
                self._policy_pause_source_sequence = 0
            else:
                if self._last_applied_policy_source_session != reset.policy_source_session:
                    raise ValueError("reset_prepare policy source session differs from the applied POLICY source")
                self._policy_pause_source_session = self._last_applied_policy_source_session
                self._policy_pause_source_sequence = self._last_applied_policy_source_sequence
        else:
            if self._policy_pause_source_session != reset.policy_source_session:
                raise ValueError("reset_prepare policy source session differs from the active pause")

        self._pending_reset = reset
        self._reset_action = None
        self._reset_action_timestamp = None
        self._reset_source_session = None
        self._reset_transaction_id = None
        self._reset_source_sequence = None
        self._reset_final = None
        self._last_applied_reset_source_session = None
        self._last_applied_reset_transaction_id = None
        self._last_applied_reset_source_sequence = None
        self._last_applied_reset_bridge_command_sequence = None
        self._last_applied_reset_action = None
        self._last_applied_reset_final = False
        self._last_completed_reset = None
        self._hold_action = None
        self._set_phase(PHASE_RESET, "transactional RESET prepared; awaiting the first sequenced target")

    def _handle_reset_complete(
        self,
        reset: _PendingReset,
        payload: Mapping[str, Any],
        now: float,
    ) -> None:
        if self._phase != PHASE_RESET or self._pending_reset is None:
            raise ValueError("reset_complete requires an active RESET transaction")
        if reset != self._pending_reset:
            raise ValueError("reset_complete identity differs from reset_prepare")
        if self._pending_servo_intent is not None:
            raise ValueError("reset_complete cannot race an unacknowledged hardware intent")
        source_sequence = payload.get("final_reset_source_sequence")
        bridge_sequence = payload.get("final_bridge_command_sequence")
        final_action = _validate_vector(payload.get("final_action"), ACTION_DIM, "reset final_action")
        if (
            isinstance(source_sequence, bool)
            or not isinstance(source_sequence, int)
            or source_sequence <= 0
            or isinstance(bridge_sequence, bool)
            or not isinstance(bridge_sequence, int)
            or bridge_sequence <= 0
        ):
            raise ValueError("reset_complete watermarks must be positive integers")
        if self._reset_source_sequence != self._last_applied_reset_source_sequence:
            raise ValueError("reset_complete has a received RESET target that was not applied")
        expected = (
            self._last_applied_reset_source_session,
            self._last_applied_reset_transaction_id,
            self._last_applied_reset_source_sequence,
            self._last_applied_reset_bridge_command_sequence,
            self._last_applied_reset_action,
            self._last_applied_reset_final,
        )
        actual = (
            reset.reset_source_session,
            reset.reset_transaction_id,
            source_sequence,
            bridge_sequence,
            final_action,
            True,
        )
        if expected != actual:
            raise ValueError("reset_complete does not match the exact final applied RESET command")
        self._last_completed_reset = {
            "reset_transaction_id": reset.reset_transaction_id,
            "attempt_number": reset.attempt_number,
            "reset_source_session": reset.reset_source_session,
            "final_reset_source_sequence": source_sequence,
            "final_bridge_command_sequence": bridge_sequence,
            "reset_config_id": reset.initial_config_id,
            "reset_config_hash": reset.reset_config_hash,
            "bridge_epoch": reset.bridge_epoch,
            "final_action": list(final_action),
            "completed_at": now,
        }
        # RESET prepare deliberately clears the earlier POLICY hold.  Once the
        # exact final RESET command is acknowledged, preserve that same action
        # as the 100 Hz paused hold until an exact no-motion POLICY seed resumes
        # the bridge.  Hold intents write puppets only; masters keep their last
        # successfully returned JointCtrl targets.
        if self._last_applied_reset_action is None:  # pragma: no cover - guarded by exact match above
            raise ValueError("reset_complete has no final applied action to hold")
        self._hold_action = self._last_applied_reset_action
        self._pending_reset = None
        self._reset_action = None
        self._reset_action_timestamp = None
        self._reset_final = None
        self._set_phase(PHASE_POLICY_PAUSED, "RESET completed at an exact durable watermark; POLICY remains paused")

    def _handle_policy_pause(self, generation: int, reason: str, now: float) -> None:
        if self._pending is not None or self._pending_human_commit is not None:
            raise ValueError("policy_pause is invalid while a control request is pending")
        if self._phase != PHASE_POLICY:
            raise ValueError("policy_pause is only valid from policy")
        if generation != self._policy_pause_generation + 1:
            raise ValueError(
                f"pause_generation must advance exactly once from {self._policy_pause_generation} "
                f"to {self._policy_pause_generation + 1}"
            )
        if self._last_applied_action is None:
            raise ValueError("policy_pause requires a successfully applied policy command")
        if self._last_applied_policy_source_session is None or self._last_applied_policy_source_sequence is None:
            raise ValueError("policy_pause requires a successfully applied policy source token")
        problem = self._feedback_problem(now)
        if problem:
            raise ValueError(problem)
        self._policy_pause_generation = generation
        self._policy_pause_action_generation = self._policy_action_generation
        self._policy_pause_source_session = self._last_applied_policy_source_session
        self._policy_pause_source_sequence = self._last_applied_policy_source_sequence
        self._hold_action = self._last_applied_action
        self._set_phase(PHASE_POLICY_PAUSED, f"POLICY paused at an applied command boundary: {reason}")

    def _handle_policy_resume(
        self,
        generation: int,
        expected_source_session: str,
        expected_source_sequence: int,
        now: float,
    ) -> None:
        if self._pending is not None or self._pending_human_commit is not None:
            raise ValueError("policy_resume is invalid while a control request is pending")
        if self._phase != PHASE_POLICY_PAUSED:
            raise ValueError("policy_resume is only valid from policy_paused")
        if generation != self._policy_pause_generation:
            raise ValueError("policy_resume pause_generation does not match the active pause")
        if self._policy_action is None or self._policy_source_session is None or self._policy_source_sequence is None:
            raise ValueError("policy_resume has no finite sequenced policy target")
        received = (self._policy_source_session, self._policy_source_sequence)
        expected = (expected_source_session, expected_source_sequence)
        if received != expected:
            raise ValueError("policy_resume expected seed token does not match the latest received policy target")
        paused = (self._policy_pause_source_session, self._policy_pause_source_sequence)
        if paused[0] != expected_source_session or paused[1] is None or expected_source_sequence <= paused[1]:
            raise ValueError("policy_resume seed token must be newer than the successfully applied pause token")
        problem = self._feedback_problem(now)
        if problem:
            raise ValueError(problem)
        self._pending_policy_resume_source_session = expected_source_session
        self._pending_policy_resume_source_sequence = expected_source_sequence
        self._set_phase(PHASE_POLICY_RESUMING, "applying the exact no-motion seed before POLICY resume ACK")

    def _handle_prepare(self, request: _PendingRequest, now: float) -> None:
        if self._pending is not None:
            raise ValueError("a control request is already pending")
        if request.target_state == PHASE_HUMAN:
            if self._phase != PHASE_POLICY:
                raise ValueError("HUMAN prepare is only valid from policy")
            problem = self._feedback_problem(now)
            if problem:
                raise ValueError(problem)
            if self._last_applied_action is None:
                raise ValueError("no previously applied policy action is available to freeze")
            self._pending = request
            # A ROS callback may have received the next target after the last
            # 100 Hz hardware tick.  Freeze the target that actually crossed
            # that tick, never the merely received target, so prepare cannot
            # jump one unaccounted POLICY command ahead of the runner's
            # durable boundary.
            self._hold_action = self._last_applied_action
            self._standby_stable_since = None
            self._teach_stable_since = None
            self._alignment_settled_since = None
            self._alignment_anchor_master = None
            self._alignment_command = None
            self._pending_standby_sides = self._config.active_sides
            self._set_phase(PHASE_STANDBY, "requested active masters enter standby")
            return

        if request.target_state != PHASE_POLICY:
            raise ValueError("target_state must be 'human' or 'policy'")
        if not self._config.allow_policy_return:
            raise ValueError("HUMAN -> POLICY is disabled until the physical return sequence is validated")
        if self._phase != PHASE_HUMAN:
            raise ValueError("POLICY prepare is only valid from human")
        self._pending = request
        self._hold_action = self._last_servo_action
        self._set_phase(PHASE_READY_FOR_COMMIT, "opt-in POLICY return is ready for commit")

    def _handle_operator_confirm(self, request: _PendingRequest, now: float) -> None:
        self._require_matching_request(request)
        if request.target_state != PHASE_HUMAN:
            raise ValueError("operator_confirm is only valid for HUMAN takeover")
        if self._phase != PHASE_WAITING_OPERATOR_CONFIRMATION:
            raise ValueError("operator_confirm requires waiting_operator_confirmation")
        problem = self._feedback_problem(now)
        if problem:
            raise ValueError(problem)
        if not self._all_teach_active():
            raise ValueError("active master is not in exact teach state ctrl_mode=2 and teach_status=1")
        start_problem = self._alignment_start_problem()
        if start_problem:
            raise ValueError(start_problem)

        # Movement detection uses unsaturated feedback so motion above the
        # physical command ceiling cannot be hidden by the actuator clamp.
        self._alignment_anchor_master = self._raw_master_target_action()
        self._alignment_command = self._puppet_pose_action()
        self._alignment_settled_since = None
        self._set_phase(PHASE_ALIGNING, "operator confirmed; rate-limited puppet alignment in progress")

    def _handle_commit(self, request: _PendingRequest, now: float) -> None:
        self._require_matching_request(request)
        if self._phase != PHASE_READY_FOR_COMMIT:
            raise ValueError("commit requires ready_for_commit")
        if request.target_state == PHASE_HUMAN:
            problem = self._precommit_problem(now)
            if problem:
                raise ValueError(problem)
            self._set_phase(PHASE_HUMAN, "HUMAN servo committed at 100 Hz")
            self._human_sequence = 0
            self._pending_human_commit = request
        elif request.target_state == PHASE_POLICY and self._config.allow_policy_return:
            self._set_phase(PHASE_POLICY, "POLICY servo committed")
            self._hold_action = None
        else:
            raise ValueError("unsupported commit target")
        self._pending = None

    def _advance_state(self, now: float) -> None:
        if self._phase in (PHASE_POLICY, PHASE_POLICY_RESUMING):
            if self._policy_action is not None:
                problem = self._feedback_problem(now)
                if problem:
                    self._enter_fault(problem)
            return
        if self._phase in (PHASE_FAULT, PHASE_CLOSED):
            return
        if (
            self._phase == PHASE_READY_FOR_COMMIT
            and self._pending is not None
            and self._pending.target_state == PHASE_POLICY
        ):
            return

        problem = self._feedback_problem(now)
        if problem:
            self._enter_fault(problem)
            return

        if self._phase == PHASE_POLICY_PAUSED:
            return

        if self._phase == PHASE_RESET:
            return

        if self._phase == PHASE_STANDBY:
            if self._all_standby():
                if self._standby_stable_since is None:
                    self._standby_stable_since = now
                elif now - self._standby_stable_since >= self._config.standby_stable_seconds:
                    self._teach_stable_since = None
                    self._set_phase(PHASE_WAITING_TEACH, "standby stable; waiting for exact active teach feedback")
            else:
                self._standby_stable_since = None
            return

        if self._phase == PHASE_WAITING_TEACH:
            if self._all_teach_active():
                if self._teach_stable_since is None:
                    self._teach_stable_since = now
                elif now - self._teach_stable_since >= self._config.teach_stable_seconds:
                    self._set_phase(
                        PHASE_WAITING_OPERATOR_CONFIRMATION,
                        "teach feedback stable; explicit operator confirmation required",
                    )
            else:
                self._teach_stable_since = None
            return

        if not self._all_teach_active():
            self._enter_fault("active master left exact teach state ctrl_mode=2 and teach_status=1")
            return

        if self._phase == PHASE_WAITING_OPERATOR_CONFIRMATION:
            return

        if self._phase in (PHASE_ALIGNING, PHASE_READY_FOR_COMMIT):
            movement_problem = self._alignment_master_motion_problem()
            if movement_problem:
                self._enter_fault(movement_problem)
                return
            if self._is_alignment_settled():
                if self._alignment_settled_since is None:
                    self._alignment_settled_since = now
                elif now - self._alignment_settled_since >= self._config.alignment_settle_seconds:
                    self._set_phase(PHASE_READY_FOR_COMMIT, "puppet alignment settled; awaiting client commit")
            else:
                self._alignment_settled_since = None
                if self._phase == PHASE_READY_FOR_COMMIT:
                    self._set_phase(PHASE_ALIGNING, "alignment moved outside settle tolerance")
            return

        if self._phase == PHASE_HUMAN:
            follow_problem = self._human_follow_problem()
            if follow_problem:
                self._enter_fault(follow_problem)

    def _make_servo_intent(self, now: float) -> Optional[ServoIntent]:
        if self._phase in (PHASE_POLICY, PHASE_POLICY_RESUMING):
            action = self._policy_action
            source = "policy"
            fail_closed = False
        elif self._phase in (
            PHASE_POLICY_PAUSED,
            PHASE_STANDBY,
            PHASE_WAITING_TEACH,
            PHASE_WAITING_OPERATOR_CONFIRMATION,
        ):
            action = self._hold_action
            source = "hold"
            fail_closed = False
        elif self._phase in (PHASE_ALIGNING, PHASE_READY_FOR_COMMIT):
            action = self._next_alignment_action()
            source = "alignment"
            fail_closed = False
        elif self._phase == PHASE_HUMAN:
            action = self._master_target_action()
            source = "human"
            fail_closed = False
        elif self._phase == PHASE_RESET:
            token = (
                self._reset_source_session,
                self._reset_transaction_id,
                self._reset_source_sequence,
            )
            applied = (
                self._last_applied_reset_source_session,
                self._last_applied_reset_transaction_id,
                self._last_applied_reset_source_sequence,
            )
            if self._reset_action is None or token == applied:
                return None
            action = self._reset_action
            source = "reset"
            fail_closed = False
        else:
            # Never turn a merely received policy target into a command while
            # failing closed. Only a successfully applied target is safe to
            # retain while the backend moves its masters to standby.
            action = self._last_applied_action or self._hold_action
            source = "fail_closed"
            fail_closed = True

        if action is None and not fail_closed:
            return None
        if action is not None:
            self._last_servo_action = action
        transition_request = None
        if self._pending is not None and self._pending.target_state == PHASE_HUMAN and source in ("hold", "alignment"):
            transition_request = self._pending
        return ServoIntent(
            action=action,
            source=source,
            timestamp=now,
            fail_closed=fail_closed,
            policy_source_session=self._policy_source_session if source == "policy" else None,
            policy_source_sequence=self._policy_source_sequence if source == "policy" else None,
            reset_source_session=self._reset_source_session if source == "reset" else None,
            reset_transaction_id=self._reset_transaction_id if source == "reset" else None,
            reset_source_sequence=self._reset_source_sequence if source == "reset" else None,
            reset_attempt_number=(
                self._pending_reset.attempt_number if source == "reset" and self._pending_reset is not None else None
            ),
            reset_config_id=(
                self._pending_reset.initial_config_id if source == "reset" and self._pending_reset is not None else None
            ),
            reset_config_hash=(
                self._pending_reset.reset_config_hash if source == "reset" and self._pending_reset is not None else None
            ),
            reset_bridge_epoch=(
                self._pending_reset.bridge_epoch if source == "reset" and self._pending_reset is not None else None
            ),
            reset_final=self._reset_final if source == "reset" else None,
            transition_request_id=None if transition_request is None else transition_request.request_id,
            transition_attempt_number=None if transition_request is None else transition_request.attempt_number,
            transition_requested_command_seq=(
                None if transition_request is None else transition_request.requested_command_seq
            ),
            transition_intervention_id=(None if transition_request is None else transition_request.intervention_id),
            transition_phase=None if transition_request is None else self._phase,
        )

    def _next_alignment_action(self) -> Tuple[float, ...]:
        current = self._alignment_command
        if current is None:
            current = self._puppet_pose_action()
        target = self._master_target_action()
        result = list(current)
        max_joint_step = self._config.alignment_joint_speed_rad_per_second / self._config.servo_rate_hz
        max_gripper_step = self._config.alignment_gripper_speed_m_per_second / self._config.servo_rate_hz
        for side in self._config.active_sides:
            offset = self._side_offset(side)
            for index in range(6):
                result[offset + index] = self._step_toward(
                    current[offset + index],
                    target[offset + index],
                    max_joint_step,
                )
            result[offset + 6] = self._step_toward(
                current[offset + 6],
                target[offset + 6],
                max_gripper_step,
            )
        self._alignment_command = tuple(result)
        return self._alignment_command

    def _feedback_problem(self, now: float) -> str:
        for side in self._config.active_sides:
            master = self._master_feedback.get(side)
            puppet = self._puppet_feedback.get(side)
            if master is None:
                return f"{side} master feedback is missing"
            if puppet is None:
                return f"{side} puppet feedback is missing"
            for kind, feedback in (("master", master), ("puppet", puppet)):
                if not feedback.healthy or feedback.fault:
                    return "{} {} feedback reports fault: {}".format(
                        side,
                        kind,
                        feedback.fault or "unhealthy",
                    )
                age = now - feedback.timestamp
                if age < -1e-6:
                    return f"{side} {kind} feedback timestamp is in the future"
                if age > self._config.feedback_timeout_seconds:
                    return f"{side} {kind} feedback is stale ({age:.3f}s)"
                if feedback.feedback_rate_hz <= self._config.minimum_feedback_hz:
                    return (
                        f"{side} {kind} feedback rate {feedback.feedback_rate_hz:.1f} Hz is not > "
                        f"{self._config.minimum_feedback_hz:.1f} Hz"
                    )
        return ""

    def _precommit_problem(self, now: float) -> str:
        problem = self._feedback_problem(now)
        if problem:
            return problem
        if not self._all_teach_active():
            return "active master is not in exact teach state ctrl_mode=2 and teach_status=1"
        problem = self._alignment_master_motion_problem()
        if problem:
            return problem
        if not self._is_alignment_settled():
            return "puppet is outside alignment settle tolerance"
        return ""

    def _alignment_start_problem(self) -> str:
        for side in self._config.active_sides:
            master = self._master_feedback[side]
            puppet = self._puppet_feedback[side]
            maximum_error = max(abs(master.joints_rad[index] - puppet.joints_rad[index]) for index in range(6))
            if maximum_error > self._config.alignment_start_joint_error_rad:
                return (
                    f"{side} alignment start error {math.degrees(maximum_error):.1f} deg exceeds "
                    f"{math.degrees(self._config.alignment_start_joint_error_rad):.1f} deg"
                )
        return ""

    def _alignment_master_motion_problem(self) -> str:
        anchor = self._alignment_anchor_master
        if anchor is None:
            return "alignment master anchor is missing"
        current = self._raw_master_target_action()
        for side in self._config.active_sides:
            offset = self._side_offset(side)
            maximum_joint_motion = max(abs(current[offset + index] - anchor[offset + index]) for index in range(6))
            if maximum_joint_motion > self._config.alignment_master_motion_joint_rad:
                return (
                    f"{side} master moved {math.degrees(maximum_joint_motion):.1f} deg during alignment "
                    f"(limit {math.degrees(self._config.alignment_master_motion_joint_rad):.1f} deg)"
                )
            gripper_motion = abs(current[offset + 6] - anchor[offset + 6])
            if gripper_motion > self._config.alignment_master_motion_gripper_m:
                return (
                    f"{side} master gripper moved {gripper_motion:.4f} m during alignment "
                    f"(limit {self._config.alignment_master_motion_gripper_m:.4f} m)"
                )
        return ""

    def _is_alignment_settled(self) -> bool:
        for side in self._config.active_sides:
            master = self._master_feedback[side]
            puppet = self._puppet_feedback[side]
            if any(
                abs(master.joints_rad[index] - puppet.joints_rad[index]) > self._config.alignment_settle_joint_error_rad
                for index in range(6)
            ):
                return False
            master_gripper = min(GRIPPER_COMMAND_MAX_M, max(GRIPPER_COMMAND_MIN_M, master.gripper_m))
            puppet_gripper = min(GRIPPER_COMMAND_MAX_M, max(GRIPPER_COMMAND_MIN_M, puppet.gripper_m))
            if abs(master_gripper - puppet_gripper) > self._config.alignment_settle_gripper_error_m:
                return False
        return True

    def _human_follow_problem(self) -> str:
        for side in self._config.active_sides:
            master = self._master_feedback[side]
            puppet = self._puppet_feedback[side]
            maximum_error = max(abs(master.joints_rad[index] - puppet.joints_rad[index]) for index in range(6))
            if maximum_error > self._config.human_follow_joint_error_rad:
                return (
                    f"{side} HUMAN follow error {math.degrees(maximum_error):.1f} deg exceeds "
                    f"{math.degrees(self._config.human_follow_joint_error_rad):.1f} deg"
                )
        return ""

    def _raw_master_target_action(self) -> Tuple[float, ...]:
        base = self._hold_action or self._last_servo_action or self._policy_action
        if base is None:
            raise RuntimeError("no base action is available")
        result = list(base)
        for side in self._config.active_sides:
            feedback = self._master_feedback[side]
            offset = self._side_offset(side)
            result[offset : offset + 6] = feedback.joints_rad
            result[offset + 6] = feedback.gripper_m
        return tuple(result)

    def _master_target_action(self) -> Tuple[float, ...]:
        command, _metadata = _saturate_command_grippers(self._raw_master_target_action())
        return command

    def _puppet_pose_action(self) -> Tuple[float, ...]:
        base = self._hold_action or self._last_servo_action or self._policy_action
        if base is None:
            raise RuntimeError("no base action is available")
        result = list(base)
        for side in self._config.active_sides:
            feedback = self._puppet_feedback[side]
            offset = self._side_offset(side)
            result[offset : offset + 6] = feedback.joints_rad
            result[offset + 6] = feedback.gripper_m
        command, _metadata = _saturate_command_grippers(tuple(result))
        return command

    def _all_standby(self) -> bool:
        return all(self._master_feedback[side].ctrl_mode == 0 for side in self._config.active_sides)

    def _all_teach_active(self) -> bool:
        return all(
            self._master_feedback[side].ctrl_mode == 2 and self._master_feedback[side].teach_status == 1
            for side in self._config.active_sides
        )

    @staticmethod
    def _validate_policy_source_token(session: Any, sequence: Any) -> Tuple[str, int]:
        if not isinstance(session, str) or not session.strip() or len(session) > 160:
            raise ValueError("policy source session must be a non-empty bounded string")
        if isinstance(sequence, bool) or not isinstance(sequence, int) or not 1 <= sequence <= 2**32 - 1:
            raise ValueError("policy source sequence must be an integer in [1, 2^32-1]")
        return session, sequence

    @staticmethod
    def _validate_driver_evidence(
        boot_ids: Any,
        receipts: Any,
    ) -> Tuple[Dict[str, str], Dict[str, float]]:
        if not isinstance(boot_ids, Mapping) or set(boot_ids) != set(SIDE_ORDER):
            raise ValueError("hardware apply driver_boot_ids must contain left and right")
        normalized_boots = {}
        for side in SIDE_ORDER:
            value = boot_ids[side]
            if (
                not isinstance(value, str)
                or len(value) != 32
                or any(character not in "0123456789abcdef" for character in value)
            ):
                raise ValueError(f"hardware apply {side} driver boot ID is invalid")
            normalized_boots[side] = value
        if not isinstance(receipts, Mapping) or set(receipts) != set(SIDE_ORDER):
            raise ValueError("hardware apply driver receipts must contain left and right")
        normalized_receipts = {}
        for side in SIDE_ORDER:
            value = receipts[side]
            if not _is_finite_number(value):
                raise ValueError(f"hardware apply {side} driver receipt is invalid")
            normalized_receipts[side] = float(value)
        return normalized_boots, normalized_receipts

    def _validate_hardware_apply_metadata(self, metadata: Any, source: str) -> Dict[str, Any]:
        if not isinstance(metadata, Mapping):
            raise ValueError("hardware apply metadata must be a mapping")
        required = {
            "source",
            "bridge_session_id",
            "puppet_command_session_id",
            "bridge_command_sequence",
            "driver_boot_ids",
            "driver_ack_receipt_monotonic",
            "active_master_sides",
            "master_jointctrl_returned",
            "ack_semantics",
        }
        if set(metadata) != required or metadata.get("source") != source:
            raise ValueError("hardware apply metadata schema/source mismatch")
        bridge_session = self._validate_bridge_epoch(metadata.get("bridge_session_id"))
        command_session = metadata.get("puppet_command_session_id")
        if (
            bridge_session != self._bridge_session_id
            or command_session != self._puppet_command_session_id
            or command_session != f"tailrl_bridge_command:{bridge_session}"
        ):
            raise ValueError("hardware apply metadata belongs to a different bridge epoch")
        command_sequence = metadata.get("bridge_command_sequence")
        if (
            isinstance(command_sequence, bool)
            or not isinstance(command_sequence, int)
            or not 1 <= command_sequence <= 2**32 - 1
        ):
            raise ValueError("hardware apply bridge command sequence is invalid")
        boots, receipts = self._validate_driver_evidence(
            metadata.get("driver_boot_ids"),
            metadata.get("driver_ack_receipt_monotonic"),
        )
        active_master_sides = metadata.get("active_master_sides")
        master_write = metadata.get("master_jointctrl_returned")
        if source in ("policy", "reset"):
            if active_master_sides != list(self._config.active_sides) or master_write is not True:
                raise ValueError("active-master apply metadata is missing JointCtrl evidence")
            expected_semantics = (
                "active_master_and_both_puppet_sdk_writes_returned_without_exception_not_physical_settle"
            )
        else:
            if active_master_sides != [] or master_write is not False:
                raise ValueError("non-POLICY apply metadata must prove that no master position write occurred")
            expected_semantics = (
                "both_puppet_sdk_writes_returned_without_exception_no_master_position_write_not_physical_settle"
            )
        if metadata.get("ack_semantics") != expected_semantics:
            raise ValueError("hardware apply acknowledgement semantics mismatch")
        return {
            "source": source,
            "bridge_session_id": bridge_session,
            "puppet_command_session_id": command_session,
            "bridge_command_sequence": command_sequence,
            "driver_boot_ids": boots,
            "driver_ack_receipt_monotonic": receipts,
            "active_master_sides": list(active_master_sides),
            "master_jointctrl_returned": master_write,
            "ack_semantics": expected_semantics,
        }

    def _validate_policy_applied_metadata(
        self,
        metadata: Any,
        intent: ServoIntent,
    ) -> Dict[str, Any]:
        if not isinstance(metadata, Mapping):
            raise ValueError("POLICY applied metadata must be a mapping")
        required = {
            "schema_version",
            "policy_source_session",
            "policy_source_sequence",
            "bridge_session_id",
            "puppet_command_session_id",
            "puppet_command_sequence",
            "driver_boot_ids",
            "driver_ack_receipt_monotonic",
            "active_master_sides",
            "master_jointctrl_returned",
            "applied_action",
            "ack_semantics",
        }
        if set(metadata) != required or metadata.get("schema_version") != "tailrl_policy_applied_v2":
            raise ValueError("POLICY applied metadata schema mismatch")
        session, sequence = self._validate_policy_source_token(
            metadata.get("policy_source_session"),
            metadata.get("policy_source_sequence"),
        )
        if (session, sequence) != (intent.policy_source_session, intent.policy_source_sequence):
            raise ValueError("POLICY applied metadata does not match the pending source token")
        bridge_session = metadata.get("bridge_session_id")
        if (
            not isinstance(bridge_session, str)
            or len(bridge_session) != 32
            or any(character not in "0123456789abcdef" for character in bridge_session)
        ):
            raise ValueError("POLICY applied bridge session ID is invalid")
        command_session = metadata.get("puppet_command_session_id")
        if command_session != f"tailrl_bridge_command:{bridge_session}":
            raise ValueError("POLICY applied puppet command session does not match the bridge session")
        if bridge_session != self._bridge_session_id or command_session != self._puppet_command_session_id:
            raise ValueError("POLICY applied acknowledgement belongs to a different bridge epoch")
        command_sequence = metadata.get("puppet_command_sequence")
        if (
            isinstance(command_sequence, bool)
            or not isinstance(command_sequence, int)
            or not 1 <= command_sequence <= 2**32 - 1
        ):
            raise ValueError("POLICY applied puppet command sequence is invalid")
        boots, receipts = self._validate_driver_evidence(
            metadata.get("driver_boot_ids"),
            metadata.get("driver_ack_receipt_monotonic"),
        )
        expected_semantics = "active_master_and_both_puppet_sdk_writes_returned_without_exception_not_physical_settle"
        if (
            metadata.get("active_master_sides") != list(self._config.active_sides)
            or metadata.get("master_jointctrl_returned") is not True
            or metadata.get("ack_semantics") != expected_semantics
        ):
            raise ValueError("POLICY applied active-master evidence is invalid")
        applied_action = _validate_vector(metadata.get("applied_action"), ACTION_DIM, "POLICY applied_action")
        if applied_action != intent.action:
            raise ValueError("POLICY applied action does not match the pending hardware intent")
        return {
            "schema_version": "tailrl_policy_applied_v2",
            "policy_source_session": session,
            "policy_source_sequence": sequence,
            "bridge_session_id": bridge_session,
            "puppet_command_session_id": command_session,
            "puppet_command_sequence": command_sequence,
            "driver_boot_ids": boots,
            "driver_ack_receipt_monotonic": receipts,
            "active_master_sides": list(self._config.active_sides),
            "master_jointctrl_returned": True,
            "applied_action": list(applied_action),
            "ack_semantics": expected_semantics,
        }

    def _validate_reset_applied_metadata(
        self,
        metadata: Any,
        intent: ServoIntent,
    ) -> Dict[str, Any]:
        if not isinstance(metadata, Mapping):
            raise ValueError("RESET applied metadata must be a mapping")
        required = {
            "schema_version",
            "reset_source_session",
            "reset_transaction_id",
            "reset_source_sequence",
            "attempt_number",
            "reset_config_id",
            "reset_config_hash",
            "bridge_epoch",
            "bridge_command_sequence",
            "final",
            "applied_action",
            "hardware_apply",
        }
        if set(metadata) != required or metadata.get("schema_version") != "tailrl_reset_applied_v1":
            raise ValueError("RESET applied metadata schema mismatch")
        action = _validate_vector(metadata.get("applied_action"), ACTION_DIM, "RESET applied_action")
        expected_identity = (
            intent.reset_source_session,
            intent.reset_transaction_id,
            intent.reset_source_sequence,
            intent.reset_attempt_number,
            intent.reset_config_id,
            intent.reset_config_hash,
            intent.reset_bridge_epoch,
            intent.reset_final,
            intent.action,
        )
        received_identity = (
            metadata.get("reset_source_session"),
            metadata.get("reset_transaction_id"),
            metadata.get("reset_source_sequence"),
            metadata.get("attempt_number"),
            metadata.get("reset_config_id"),
            metadata.get("reset_config_hash"),
            metadata.get("bridge_epoch"),
            metadata.get("final"),
            action,
        )
        if received_identity != expected_identity:
            raise ValueError("RESET applied metadata does not match the pending source token")
        hardware_apply = self._validate_hardware_apply_metadata(metadata.get("hardware_apply"), "reset")
        bridge_sequence = metadata.get("bridge_command_sequence")
        if bridge_sequence != hardware_apply["bridge_command_sequence"]:
            raise ValueError("RESET applied bridge command watermark disagrees with hardware evidence")
        if metadata.get("bridge_epoch") != hardware_apply["bridge_session_id"]:
            raise ValueError("RESET applied bridge epoch disagrees with hardware evidence")
        return {
            "schema_version": "tailrl_reset_applied_v1",
            "reset_source_session": intent.reset_source_session,
            "reset_transaction_id": intent.reset_transaction_id,
            "reset_source_sequence": intent.reset_source_sequence,
            "attempt_number": intent.reset_attempt_number,
            "reset_config_id": intent.reset_config_id,
            "reset_config_hash": intent.reset_config_hash,
            "bridge_epoch": intent.reset_bridge_epoch,
            "bridge_command_sequence": bridge_sequence,
            "final": intent.reset_final,
            "applied_action": list(action),
            "hardware_apply": hardware_apply,
        }

    def _human_command_message(
        self,
        intent: ServoIntent,
        apply_metadata: Mapping[str, Any],
    ) -> Dict[str, Any]:
        if intent.action is None:
            raise RuntimeError("HUMAN intent must contain an action")
        raw_master_action = self._raw_master_target_action()
        applied_action, saturation = _saturate_command_grippers(raw_master_action)
        if applied_action != intent.action:
            raise RuntimeError("HUMAN audit action differs from the action applied this tick")
        self._human_sequence += 1
        ack_timestamp = max(apply_metadata["driver_ack_receipt_monotonic"].values())
        return {
            "protocol_version": PROTOCOL_VERSION,
            "message_type": "human_command",
            "action": list(intent.action),
            "raw_master_action": list(raw_master_action),
            "gripper_saturation": saturation,
            "hardware_command_timestamp": ack_timestamp,
            "hardware_apply": dict(apply_metadata),
            "sequence": self._human_sequence,
            "servo_rate_hz": self._config.servo_rate_hz,
            "master_feedback_timestamps": {
                side: self._master_feedback[side].timestamp for side in self._config.active_sides
            },
            "active_sides": list(self._config.active_sides),
        }

    def _transition_command_message(
        self,
        intent: ServoIntent,
        apply_metadata: Mapping[str, Any],
    ) -> Dict[str, Any]:
        """Audit one applied POLICY-to-HUMAN hold/alignment command."""

        pending = self._pending
        if pending is None or pending.target_state != PHASE_HUMAN:
            raise RuntimeError("TRANSITION intent has no pending HUMAN request")
        identity = (
            intent.transition_request_id,
            intent.transition_attempt_number,
            intent.transition_requested_command_seq,
            intent.transition_intervention_id,
        )
        expected_identity = (
            pending.request_id,
            pending.attempt_number,
            pending.requested_command_seq,
            pending.intervention_id,
        )
        if identity != expected_identity:
            raise RuntimeError("TRANSITION intent request identity changed before hardware acknowledgement")
        phase = intent.transition_phase
        if intent.source == "hold":
            allowed_phases = {
                PHASE_STANDBY,
                PHASE_WAITING_TEACH,
                PHASE_WAITING_OPERATOR_CONFIRMATION,
            }
        elif intent.source == "alignment":
            allowed_phases = {PHASE_ALIGNING, PHASE_READY_FOR_COMMIT}
        else:
            raise RuntimeError("TRANSITION intent source must be hold or alignment")
        if phase not in allowed_phases:
            raise RuntimeError("TRANSITION intent phase/source combination is invalid")
        if intent.action is None:
            raise RuntimeError("TRANSITION intent must contain an action")
        self._transition_sequence += 1
        ack_timestamp = max(apply_metadata["driver_ack_receipt_monotonic"].values())
        if ack_timestamp < intent.timestamp:
            raise RuntimeError("TRANSITION hardware ACK predates its servo intent")
        command_id = "transition:{}:{}:{}".format(
            pending.attempt_number,
            pending.request_id,
            self._transition_sequence,
        )
        return {
            "protocol_version": PROTOCOL_VERSION,
            "message_type": "transition_command",
            "request_id": pending.request_id,
            "attempt_number": pending.attempt_number,
            "target_state": pending.target_state,
            "requested_command_seq": pending.requested_command_seq,
            "intervention_id": pending.intervention_id,
            "phase": phase,
            "intent_source": intent.source,
            "control_source": "transition",
            "action": list(intent.action),
            "observation_timestamp": intent.timestamp,
            "hardware_command_timestamp": ack_timestamp,
            "hardware_apply": dict(apply_metadata),
            "sequence": self._transition_sequence,
            "command_id": command_id,
            "ever_intervened": True,
            "training_eligible": False,
            "correction_exclusion_reason": "transition_control",
            "servo_rate_hz": self._config.servo_rate_hz,
            "active_sides": list(self._config.active_sides),
        }

    def _human_commit_ack_message(
        self,
        request: _PendingRequest,
        intent: ServoIntent,
        apply_metadata: Mapping[str, Any],
    ) -> Dict[str, Any]:
        """Build the ACK that service sends only after this intent is applied."""

        ack_timestamp = max(apply_metadata["driver_ack_receipt_monotonic"].values())
        return {
            "protocol_version": PROTOCOL_VERSION,
            "message_type": "commit_ack",
            "request_id": request.request_id,
            "attempt_number": request.attempt_number,
            "target_state": request.target_state,
            "requested_command_seq": request.requested_command_seq,
            "intervention_id": request.intervention_id,
            "hardware_command_timestamp": ack_timestamp,
            "hardware_apply": dict(apply_metadata),
            "human_sequence": self._human_sequence,
            "last_transition_sequence": self._transition_sequence,
            "active_sides": list(self._config.active_sides),
        }

    def _build_status(self, now: float) -> Dict[str, Any]:
        message = {
            "protocol_version": PROTOCOL_VERSION,
            "message_type": "status",
            "active_sides": list(self._config.active_sides),
            "topics": {
                "policy_target_left": self._config.policy_target_left,
                "policy_target_right": self._config.policy_target_right,
                "reset_target_left": self._config.reset_target_left,
                "reset_target_right": self._config.reset_target_right,
                "reset_applied": self._config.reset_applied,
                "puppet_command_left": self._config.puppet_command_left,
                "puppet_command_right": self._config.puppet_command_right,
            },
            "bridge_session_id": self._bridge_session_id,
            "puppet_command_session_id": self._puppet_command_session_id,
            "phase": self._phase,
            "detail": self._detail,
            "status_timestamp": now,
            "servo_rate_hz": self._config.servo_rate_hz,
            "policy_action_generation": self._policy_action_generation,
            "policy_source_session": self._policy_source_session,
            "policy_source_sequence": self._policy_source_sequence,
            "last_applied_policy_source_session": self._last_applied_policy_source_session,
            "last_applied_policy_source_sequence": self._last_applied_policy_source_sequence,
            "policy_pause_generation": self._policy_pause_generation,
            "policy_pause_source_session": self._policy_pause_source_session,
            "policy_pause_source_sequence": self._policy_pause_source_sequence,
            "last_resumed_policy_pause_generation": self._last_resumed_policy_pause_generation,
            "last_resumed_policy_source_session": self._last_resumed_policy_source_session,
            "last_resumed_policy_source_sequence": self._last_resumed_policy_source_sequence,
            "pending_policy_resume_source_session": self._pending_policy_resume_source_session,
            "pending_policy_resume_source_sequence": self._pending_policy_resume_source_sequence,
            # This watermark is present on every status, including the
            # immediate fail-closed reply to ``hold``.  TCP ordering then
            # proves that all preceding TRANSITION command messages are the
            # complete durable tail that the client must persist.
            "last_transition_sequence": self._transition_sequence,
            "last_applied_reset_source_session": self._last_applied_reset_source_session,
            "last_applied_reset_transaction_id": self._last_applied_reset_transaction_id,
            "last_applied_reset_source_sequence": self._last_applied_reset_source_sequence,
            "last_applied_reset_bridge_command_sequence": self._last_applied_reset_bridge_command_sequence,
        }
        if self._previous_bridge_session_id is not None:
            message["previous_bridge_session_id"] = self._previous_bridge_session_id
        if self._policy_pause_action_generation is not None:
            message["policy_pause_action_generation"] = self._policy_pause_action_generation
        if self._fault:
            message["fault"] = self._fault
        if self._pending is not None:
            message.update(
                {
                    "request_id": self._pending.request_id,
                    "attempt_number": self._pending.attempt_number,
                    "target_state": self._pending.target_state,
                    "requested_command_seq": self._pending.requested_command_seq,
                    "intervention_id": self._pending.intervention_id,
                }
            )
        if self._pending_reset is not None:
            message.update(self._reset_identity_payload(self._pending_reset))
        if self._last_completed_reset is not None:
            message["last_completed_reset"] = dict(self._last_completed_reset)
        return message

    def _emit_status(self, now: float) -> Dict[str, Any]:
        message = self._build_status(now)
        self._last_status_at = now
        self._status_dirty = False
        return message

    def _request_from_payload(self, payload: Mapping[str, Any]) -> _PendingRequest:
        values = {}
        for name in ("request_id", "attempt_number", "requested_command_seq"):
            value = payload.get(name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
            values[name] = value
        target_state = payload.get("target_state")
        if target_state not in (PHASE_HUMAN, PHASE_POLICY):
            raise ValueError("target_state must be 'human' or 'policy'")
        intervention_id = payload.get("intervention_id")
        if target_state == PHASE_HUMAN:
            if not isinstance(intervention_id, str) or not intervention_id.strip() or len(intervention_id) > 160:
                raise ValueError("HUMAN request intervention_id must be a non-empty bounded string")
        elif intervention_id is not None:
            raise ValueError("POLICY request must not carry intervention_id")
        return _PendingRequest(target_state=target_state, intervention_id=intervention_id, **values)

    def _reset_from_payload(self, payload: Mapping[str, Any]) -> _PendingReset:
        member_index = payload.get("member_index")
        attempt_number = payload.get("attempt_number")
        if isinstance(member_index, bool) or not isinstance(member_index, int) or member_index < 0:
            raise ValueError("reset member_index must be a non-negative integer")
        if isinstance(attempt_number, bool) or not isinstance(attempt_number, int) or attempt_number <= 0:
            raise ValueError("reset attempt_number must be a positive integer")
        return _PendingReset(
            round_id=self._validate_identifier(payload.get("round_id"), "round_id"),
            group_id=self._validate_identifier(payload.get("group_id"), "group_id"),
            episode_id=self._validate_identifier(payload.get("episode_id"), "episode_id"),
            initial_config_id=self._validate_identifier(
                payload.get("initial_config_id"),
                "initial_config_id",
            ),
            member_index=member_index,
            attempt_number=attempt_number,
            reset_transaction_id=self._validate_identifier(
                payload.get("reset_transaction_id"),
                "reset_transaction_id",
            ),
            reset_config_hash=self._validate_sha256(payload.get("reset_config_hash"), "reset_config_hash"),
            reset_source_session=self._validate_identifier(
                payload.get("reset_source_session"),
                "reset_source_session",
            ),
            policy_source_session=self._validate_identifier(
                payload.get("policy_source_session"),
                "policy_source_session",
            ),
            bridge_epoch=self._validate_bridge_epoch(payload.get("bridge_epoch")),
        )

    @staticmethod
    def _reset_identity_payload(reset: _PendingReset) -> Dict[str, Any]:
        return {
            "round_id": reset.round_id,
            "group_id": reset.group_id,
            "episode_id": reset.episode_id,
            "initial_config_id": reset.initial_config_id,
            "member_index": reset.member_index,
            "attempt_number": reset.attempt_number,
            "reset_transaction_id": reset.reset_transaction_id,
            "reset_config_hash": reset.reset_config_hash,
            "reset_source_session": reset.reset_source_session,
            "policy_source_session": reset.policy_source_session,
            "bridge_epoch": reset.bridge_epoch,
        }

    @staticmethod
    def _validate_identifier(value: Any, name: str) -> str:
        if not isinstance(value, str):
            raise ValueError(f"{name} must be a string")
        normalized = value.strip()
        if not normalized or len(normalized) > 256:
            raise ValueError(f"{name} must be a non-empty bounded string")
        if any(ord(character) < 0x21 or ord(character) > 0x7E for character in normalized):
            raise ValueError(f"{name} contains unsafe characters")
        return normalized

    @staticmethod
    def _validate_sha256(value: Any, name: str) -> str:
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise ValueError(f"{name} must be a lowercase SHA-256 hex digest")
        return value

    @staticmethod
    def _validate_bridge_epoch(value: Any) -> str:
        if (
            not isinstance(value, str)
            or len(value) != 32
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise ValueError("bridge epoch must be a lowercase 32-character hex ID")
        return value

    def _require_matching_request(self, request: _PendingRequest) -> None:
        if self._pending is None or request != self._pending:
            raise ValueError("message does not match the pending request")

    def _validate_active_sides(self, value: Any) -> None:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise ValueError("active_sides must be a JSON list")
        sides = tuple(value)
        if len(sides) != len(set(sides)) or set(sides) != set(self._config.active_sides):
            raise ValueError("active_sides do not match bridge configuration")

    @staticmethod
    def _validate_side(side: str) -> None:
        if side not in SIDE_ORDER:
            raise ValueError("side must be 'left' or 'right'")

    @staticmethod
    def _side_offset(side: str) -> int:
        return 0 if side == "left" else 7

    @staticmethod
    def _step_toward(current: float, target: float, maximum_delta: float) -> float:
        delta = target - current
        if abs(delta) <= maximum_delta:
            return target
        return current + math.copysign(maximum_delta, delta)

    def _servo_due(self, now: float) -> bool:
        return self._next_servo_at is None or now + 1e-12 >= self._next_servo_at

    def _set_phase(self, phase: str, detail: str) -> None:
        if phase != self._phase or detail != self._detail:
            self._phase = phase
            self._detail = detail
            self._status_dirty = True

    def _enter_fault(self, reason: str) -> None:
        if self._phase == PHASE_CLOSED:
            return
        if self._phase != PHASE_FAULT:
            self._fault = reason
            self._pending = None
            self._pending_human_commit = None
            self._pending_policy_resume_source_session = None
            self._pending_policy_resume_source_sequence = None
            self._pending_servo_intent = None
            self._set_phase(PHASE_FAULT, f"fail-closed: {reason}")
            self._pending_standby_sides = self._config.active_sides
            self._force_servo = True

    def _enter_closed(self, reason: str) -> None:
        self._fault = reason
        self._pending = None
        self._pending_human_commit = None
        self._pending_policy_resume_source_session = None
        self._pending_policy_resume_source_sequence = None
        self._pending_servo_intent = None
        self._set_phase(PHASE_CLOSED, f"fail-closed: {reason}")
        self._pending_standby_sides = self._config.active_sides
        self._force_servo = True

    def _resolve_time(self, value: Optional[float]) -> float:
        timestamp = self._clock() if value is None else value
        if not _is_finite_number(timestamp):
            raise ValueError("time must be finite")
        return float(timestamp)


__all__ = [
    "ACTION_DIM",
    "PHASE_ALIGNING",
    "PHASE_CLOSED",
    "PHASE_FAULT",
    "PHASE_HUMAN",
    "PHASE_POLICY",
    "PHASE_POLICY_PAUSED",
    "PHASE_POLICY_RESUMING",
    "PHASE_RESET",
    "PHASE_READY_FOR_COMMIT",
    "PHASE_STANDBY",
    "PHASE_WAITING_OPERATOR_CONFIRMATION",
    "PHASE_WAITING_TEACH",
    "PROTOCOL_VERSION",
    "BridgeConfig",
    "BridgeCore",
    "MasterFeedback",
    "PuppetFeedback",
    "ServoIntent",
    "TickResult",
]
