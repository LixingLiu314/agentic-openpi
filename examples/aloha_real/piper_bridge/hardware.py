"""Lazy, testable Piper SDK and ROS I/O for the standalone bridge.

The bridge's hardware contract is deliberately small::

    snapshot = backend.refresh()
    backend.standby(tick_result.standby_sides)
    backend.apply(tick_result.servo_intent)

The process driving this module calls ``apply`` at 100 Hz.  Identical actions
are intentionally published again on every call; this module never de-duplicates
servo commands.

Action vectors are always left-first and use SI units::

    [left joints 0..5 in rad, left gripper in m,
     right joints 0..5 in rad, right gripper in m]

Neither :mod:`rospy` nor :mod:`piper_sdk` is imported at module import time.
Production dependencies are loaded only when a backend is constructed, and
tests can inject complete fakes.

Each puppet command topic must have exactly one consumer: this repository's
``puppet_driver.py`` supervised MoveJ driver (0x00).  Never run a legacy slave
or ``start_ms_piper.launch`` / MIT mode (0xAD) beside this bridge.
"""

from __future__ import annotations

# ``typing.Tuple``/``Optional`` are intentional: this file must parse and run
# under the Python 3.8 environment used by the robot computer.
# UP038's suggested ``X | Y`` runtime unions also require Python 3.10.
# ruff: noqa: UP006, UP007, UP035, UP038
from collections import deque
from contextlib import suppress
from dataclasses import dataclass
from dataclasses import field
import json
import math
import threading
import time
from typing import Any, Callable, Deque, Dict, Mapping, Optional, Protocol, Sequence, Tuple, runtime_checkable
import uuid

from .core import ACTION_DIM
from .core import SIDE_ORDER
from .core import MasterFeedback
from .core import PuppetFeedback
from .core import ServoIntent

SERVO_RATE_HZ = 100.0
JOINTS_PER_ARM = 6
ARM_ACTION_DIM = 7
JOINT_LIMIT_RAD = 2.0 * math.pi
GRIPPER_COMMAND_MAX_M = 0.1
# One float32 round-trip turns exact 0.1 into 0.10000000149... . This tiny
# representation error is accepted and canonicalised; materially larger
# commands remain invalid.
GRIPPER_COMMAND_FLOAT32_TOLERANCE_M = 2e-9
# Feedback may contain the legacy 0.11004 m calibration range.  This wider
# bound applies only to measurements; commands remain strictly <= 0.1 m.
GRIPPER_FEEDBACK_MAX_M = 0.12
MILLI_DEGREES_PER_RADIAN = 180_000.0 / math.pi
MICROMETRES_PER_METRE = 1_000_000.0
PUPPET_HEALTH_SCHEMA = "tailrl_piper_puppet_health_v1"
UINT32_MAX = 2**32 - 1

# The validated robot script treats every value except NORMAL as unsafe.  In
# particular, teaching record/execution values are not accepted as healthy.
_SAFE_ARM_STATUS = (0x00,)
_DRIVER_FAULT_FIELDS = (
    "voltage_too_low",
    "motor_overheating",
    "driver_overcurrent",
    "driver_overheating",
    "collision_status",
    "driver_error_status",
    "stall_status",
)
_GRIPPER_FAULT_FIELDS = (
    "voltage_too_low",
    "motor_overheating",
    "driver_overcurrent",
    "driver_overheating",
    "sensor_status",
    "driver_error_status",
)


class HardwareIOError(RuntimeError):
    """An SDK, ROS, validation, or freshness failure."""


@dataclass(frozen=True)
class HardwareConfig:
    """Physical endpoints and fail-closed timing limits.

    ``master_can_names`` is required only for ``active_sides``.  A backend
    opens no CAN interface for an inactive side.
    """

    active_sides: Tuple[str, ...] = ("right",)
    master_can_names: Mapping[str, str] = field(default_factory=dict)
    policy_target_left: str = "/tailrl/policy_target_left"
    policy_target_right: str = "/tailrl/policy_target_right"
    reset_target_left: str = "/tailrl/reset_target_left"
    reset_target_right: str = "/tailrl/reset_target_right"
    puppet_feedback_left: str = "/puppet/joint_left"
    puppet_feedback_right: str = "/puppet/joint_right"
    puppet_command_left: str = "/master/joint_left"
    puppet_command_right: str = "/master/joint_right"
    puppet_health_left: str = "/tailrl/puppet_health_left"
    puppet_health_right: str = "/tailrl/puppet_health_right"
    puppet_ack_left: str = "/tailrl/puppet_ack_left"
    puppet_ack_right: str = "/tailrl/puppet_ack_right"
    policy_applied: str = "/tailrl/policy_applied"
    reset_applied: str = "/tailrl/reset_applied"
    puppet_slave_node_prefix_left: str = "tailrl_puppet_left"
    puppet_slave_node_prefix_right: str = "tailrl_puppet_right"
    policy_publisher_node_prefix: str = "piper_real_env"
    speed_percent: int = 100
    master_gripper_effort: int = 1000
    servo_rate_hz: float = SERVO_RATE_HZ
    minimum_feedback_hz: float = 60.0
    minimum_diagnostic_hz: float = 0.0
    feedback_timeout_seconds: float = 0.1
    diagnostic_timeout_seconds: float = 1.0
    puppet_health_timeout_seconds: float = 0.2
    command_ack_timeout_seconds: float = 0.05
    startup_pair_max_delta_rad: float = math.radians(10.0)
    runtime_pair_max_delta_rad: float = math.radians(60.0)
    # A cached action chunk updates this target at 30 Hz, but every new VLA
    # inference creates an intentional gap.  Keep repeating the last validated
    # target during that gap; a 100 ms watchdog would fail closed at every
    # chunk boundary on a real model.  Client disconnect and feedback
    # watchdogs remain independently active at the 100 Hz bridge rate.
    policy_timeout_seconds: float = 5.0
    policy_pair_max_skew_seconds: float = 0.03
    reset_timeout_seconds: float = 0.1
    reset_pair_max_skew_seconds: float = 0.03
    topic_graph_check_period_seconds: float = 1.0
    ros_node_name: str = "tailrl_piper_bridge"
    init_ros_node: bool = True

    def __post_init__(self) -> None:
        sides = tuple(self.active_sides)
        if not sides or len(sides) != len(set(sides)) or not set(sides).issubset(set(SIDE_ORDER)):
            raise ValueError("active_sides must contain one or two unique values from ('left', 'right')")
        ordered_sides = tuple(side for side in SIDE_ORDER if side in sides)
        object.__setattr__(self, "active_sides", ordered_sides)

        can_names = dict(self.master_can_names)
        unknown_sides = set(can_names) - set(SIDE_ORDER)
        if unknown_sides:
            raise ValueError("master_can_names contains an unknown side")
        for side in ordered_sides:
            value = can_names.get(side)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"master_can_names must provide a non-empty CAN name for {side}")
        object.__setattr__(self, "master_can_names", can_names)

        topic_names = (
            self.policy_target_left,
            self.policy_target_right,
            self.reset_target_left,
            self.reset_target_right,
            self.puppet_feedback_left,
            self.puppet_feedback_right,
            self.puppet_command_left,
            self.puppet_command_right,
            self.puppet_health_left,
            self.puppet_health_right,
            self.puppet_ack_left,
            self.puppet_ack_right,
            self.policy_applied,
            self.reset_applied,
        )
        if any(not isinstance(topic, str) or not topic.strip() for topic in topic_names):
            raise ValueError("all ROS topics must be non-empty strings")
        if len(set(topic_names)) != len(topic_names):
            raise ValueError("policy, feedback, and command topics must all be distinct")
        for side in SIDE_ORDER:
            prefix = getattr(self, f"puppet_slave_node_prefix_{side}")
            if not isinstance(prefix, str) or not prefix.strip() or "/" in prefix:
                raise ValueError(f"puppet_slave_node_prefix_{side} must be a non-empty ROS basename prefix")
        if (
            not isinstance(self.policy_publisher_node_prefix, str)
            or not self.policy_publisher_node_prefix.strip()
            or "/" in self.policy_publisher_node_prefix
        ):
            raise ValueError("policy_publisher_node_prefix must be a non-empty ROS basename prefix")

        if isinstance(self.speed_percent, bool) or not isinstance(self.speed_percent, int):
            raise ValueError("speed_percent must be an integer")
        if not 1 <= self.speed_percent <= 100:
            raise ValueError("speed_percent must be in [1, 100]")
        if isinstance(self.master_gripper_effort, bool) or not isinstance(self.master_gripper_effort, int):
            raise ValueError("master_gripper_effort must be an integer")
        if not 0 <= self.master_gripper_effort <= 5000:
            raise ValueError("master_gripper_effort must be in [0, 5000]")
        if not math.isclose(float(self.servo_rate_hz), SERVO_RATE_HZ, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("the Piper hardware contract requires exactly 100 Hz")
        if not math.isfinite(float(self.minimum_feedback_hz)) or self.minimum_feedback_hz < 60.0:
            raise ValueError("minimum_feedback_hz must be finite and at least 60")
        if not math.isfinite(float(self.minimum_diagnostic_hz)) or self.minimum_diagnostic_hz < 0.0:
            raise ValueError("minimum_diagnostic_hz must be finite and non-negative")
        for name in (
            "feedback_timeout_seconds",
            "diagnostic_timeout_seconds",
            "puppet_health_timeout_seconds",
            "command_ack_timeout_seconds",
            "policy_timeout_seconds",
            "policy_pair_max_skew_seconds",
            "reset_timeout_seconds",
            "reset_pair_max_skew_seconds",
            "topic_graph_check_period_seconds",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if (
            not math.isfinite(float(self.startup_pair_max_delta_rad))
            or self.startup_pair_max_delta_rad <= 0
            or self.startup_pair_max_delta_rad > math.pi
        ):
            raise ValueError("startup_pair_max_delta_rad must be finite and in (0, pi]")
        if (
            not math.isfinite(float(self.runtime_pair_max_delta_rad))
            or self.runtime_pair_max_delta_rad <= 0
            or self.runtime_pair_max_delta_rad > math.pi
        ):
            raise ValueError("runtime_pair_max_delta_rad must be finite and in (0, pi]")
        if not isinstance(self.ros_node_name, str) or not self.ros_node_name.strip():
            raise ValueError("ros_node_name must be a non-empty string")
        if not isinstance(self.init_ros_node, bool):
            raise ValueError("init_ros_node must be bool")

    def topic(self, family: str, side: str) -> str:
        _validate_side(side)
        if family not in (
            "policy_target",
            "reset_target",
            "puppet_feedback",
            "puppet_command",
            "puppet_health",
            "puppet_ack",
        ):
            raise ValueError(f"unknown topic family {family!r}")
        return str(getattr(self, f"{family}_{side}"))


@dataclass(frozen=True)
class MasterDiagnostics:
    """Status fields captured from the same SDK polling transaction."""

    arm_status: int
    err_code: int
    motor_enabled: Tuple[bool, ...]
    motor_faults: Tuple[Tuple[str, ...], ...]
    gripper_enabled: bool
    gripper_faults: Tuple[str, ...]
    fault: str
    source_timestamps: Mapping[str, float]
    source_receipts: Mapping[str, float]
    source_rates_hz: Mapping[str, float]


@dataclass(frozen=True)
class MasterSample:
    feedback: MasterFeedback
    diagnostics: MasterDiagnostics


@dataclass(frozen=True)
class HardwareSnapshot:
    """One non-blocking input snapshot for ``BridgeCore``.

    ``policy_action`` is non-``None`` only when both left and right topics have
    delivered a sample newer than the last emitted pair and their local/header
    timestamps satisfy ``policy_pair_max_skew_seconds``.
    """

    policy_action: Optional[Tuple[float, ...]]
    policy_action_timestamp: Optional[float]
    policy_source_sequence: Optional[int]
    policy_source_session: Optional[str]
    reset_action: Optional[Tuple[float, ...]]
    reset_action_timestamp: Optional[float]
    reset_source_sequence: Optional[int]
    reset_source_session: Optional[str]
    reset_transaction_id: Optional[str]
    reset_attempt_number: Optional[int]
    reset_config_id: Optional[str]
    reset_config_hash: Optional[str]
    reset_bridge_epoch: Optional[str]
    reset_final: Optional[bool]
    bridge_session_id: str
    puppet_command_session_id: str
    master_feedback: Mapping[str, MasterFeedback]
    puppet_feedback: Mapping[str, PuppetFeedback]
    master_diagnostics: Mapping[str, MasterDiagnostics]


@runtime_checkable
class HardwareBackendProtocol(Protocol):
    """Interface consumed by the standalone JSON/TCP service."""

    def refresh(self) -> HardwareSnapshot: ...

    def preflight_puppets(self, timeout_seconds: float = 2.0) -> None: ...

    def initialize_policy_masters(self, timeout_seconds: float = 2.0) -> None: ...

    def standby(self, sides: Sequence[str]) -> None: ...

    def apply(self, intent: Optional[ServoIntent]) -> None: ...

    def fail_closed(self, reason: str = "") -> None: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class RosBindings:
    """Injectable ROS surface; production bindings are loaded lazily."""

    api: Any
    joint_state_type: Any
    string_type: Any
    uint64_type: Any
    topic_publishers: Callable[[], Mapping[str, Sequence[str]]]
    topic_subscribers: Callable[[], Mapping[str, Sequence[str]]]


def _load_sdk_factory() -> Callable[..., Any]:
    try:
        from piper_sdk import C_PiperInterface
    except ImportError as exc:  # pragma: no cover - exercised on the robot
        raise HardwareIOError("piper_sdk is required to open master CAN interfaces") from exc
    return C_PiperInterface


def _load_ros_bindings() -> RosBindings:
    try:
        import rosgraph
        import rospy
        from sensor_msgs.msg import JointState
        from std_msgs.msg import String
        from std_msgs.msg import UInt64
    except ImportError as exc:  # pragma: no cover - exercised on the robot
        raise HardwareIOError("rospy, rosgraph, and sensor_msgs are required for Piper ROS I/O") from exc

    def topic_publishers() -> Mapping[str, Sequence[str]]:
        publishers, _subscribers, _services = rosgraph.Master(rospy.get_name()).getSystemState()
        return {str(topic): tuple(str(node) for node in nodes) for topic, nodes in publishers}

    def topic_subscribers() -> Mapping[str, Sequence[str]]:
        _publishers, subscribers, _services = rosgraph.Master(rospy.get_name()).getSystemState()
        return {str(topic): tuple(str(node) for node in nodes) for topic, nodes in subscribers}

    return RosBindings(
        api=rospy,
        joint_state_type=JointState,
        string_type=String,
        uint64_type=UInt64,
        topic_publishers=topic_publishers,
        topic_subscribers=topic_subscribers,
    )


def radians_to_millidegrees(values: Sequence[float]) -> Tuple[int, ...]:
    """Convert exactly six finite radians to Piper's 0.001-degree integers."""

    joints = _validate_joints(values, "joint command")
    return tuple(round(value * MILLI_DEGREES_PER_RADIAN) for value in joints)


def millidegrees_to_radians(values: Sequence[int]) -> Tuple[float, ...]:
    """Convert exactly six Piper 0.001-degree values to radians."""

    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or len(values) != JOINTS_PER_ARM:
        raise ValueError("joint feedback must contain exactly 6 values")
    converted = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError("joint feedback must contain finite numeric values")
        converted.append(float(value) / MILLI_DEGREES_PER_RADIAN)
    return tuple(converted)


def metres_to_micrometres(value: float) -> int:
    """Convert a physical gripper command in [0, 0.1] m to SDK units."""

    converted = _validate_gripper_command(value, "gripper command")
    return round(converted * MICROMETRES_PER_METRE)


def micrometres_to_metres(value: float) -> float:
    """Convert Piper's 0.001-mm gripper feedback to metres."""

    converted = _finite_float(value, "gripper feedback") / MICROMETRES_PER_METRE
    if not 0.0 <= converted <= GRIPPER_FEEDBACK_MAX_M:
        raise ValueError("gripper feedback is outside [0, 0.12] metres")
    return converted


def validate_action14(action: Sequence[float]) -> Tuple[float, ...]:
    """Validate the strict left-first radian/metre command contract."""

    if isinstance(action, (str, bytes)) or not isinstance(action, Sequence):
        raise ValueError("action must be a sequence with shape (14,)")
    if len(action) != ACTION_DIM:
        raise ValueError(f"action must have shape (14,), got ({len(action)},)")
    converted = [_finite_float(value, "action") for value in action]
    _validate_joints(converted[0:6], "left joint command")
    converted[6] = _validate_gripper_command(converted[6], "left gripper command")
    _validate_joints(converted[7:13], "right joint command")
    converted[13] = _validate_gripper_command(converted[13], "right gripper command")
    return tuple(converted)


class PiperMasterArm:
    """One direct-SDK master arm with receipt-based freshness tracking."""

    def __init__(
        self,
        side: str,
        can_name: str,
        speed_percent: int,
        sdk_factory: Optional[Callable[..., Any]] = None,
        clock: Callable[[], float] = time.monotonic,
        gripper_effort: int = 1000,
    ) -> None:
        _validate_side(side)
        self.side = side
        self.can_name = can_name
        self._speed_percent = speed_percent
        self._gripper_effort = gripper_effort
        self._clock = clock
        self._lock = threading.RLock()
        self._last_source_timestamp: Dict[str, float] = {}
        self._local_receipt: Dict[str, float] = {}
        self._standby = False
        self._policy_control_initialized = False
        self._control_writes_started = False
        self._closed = False

        factory = sdk_factory or _load_sdk_factory()
        try:
            # These arguments are safety-critical: do not let the SDK auto-init
            # or run PiperInit while attaching to a master used for teaching.
            self._sdk = factory(can_name=can_name, can_auto_init=False)
            self._sdk.ConnectPort(piper_init=False)
        except Exception as exc:
            sdk = getattr(self, "_sdk", None)
            if sdk is not None:
                with suppress(Exception):
                    sdk.DisconnectPort()
            raise HardwareIOError(f"failed to connect {side} master on {can_name}: {exc}") from exc

    def read_feedback(self) -> Optional[MasterSample]:
        """Poll cached SDK messages and stamp only genuinely new CAN data.

        Calling an SDK getter repeatedly must not make dead CAN feedback look
        fresh.  A local monotonic receipt is advanced only when that getter's
        SDK ``time_stamp`` changes.
        """

        with self._lock:
            self._ensure_open()
            try:
                joint_wrapper = self._sdk.GetArmJointMsgs()
                gripper_wrapper = self._sdk.GetArmGripperMsgs()
                status_wrapper = self._sdk.GetArmStatus()
                low_speed_wrapper = self._sdk.GetArmLowSpdInfoMsgs()
            except Exception as exc:
                raise HardwareIOError(f"{self.side} master feedback read failed: {exc}") from exc

            receipt = _clock_value(self._clock())
            wrappers = {
                "joint": joint_wrapper,
                "gripper": gripper_wrapper,
                "status": status_wrapper,
                "low_speed": low_speed_wrapper,
            }
            for name, wrapper in wrappers.items():
                self._observe_sdk_source(name, wrapper, receipt)
            if any(name not in self._local_receipt for name in wrappers):
                return None

            try:
                joint_state = joint_wrapper.joint_state
                joints = millidegrees_to_radians(tuple(getattr(joint_state, f"joint_{index}") for index in range(1, 7)))
                gripper_state = gripper_wrapper.gripper_state
                gripper_m = micrometres_to_metres(gripper_state.grippers_angle)
                arm_status = status_wrapper.arm_status
                ctrl_mode = int(arm_status.ctrl_mode)
                teach_status = int(arm_status.teach_status)
                arm_status_code = int(arm_status.arm_status)
                err_code = int(arm_status.err_code)
                source_timestamps = {
                    name: _finite_float(wrapper.time_stamp, f"{name} SDK timestamp")
                    for name, wrapper in wrappers.items()
                }
                source_rates = {name: _wrapper_rate(wrapper) for name, wrapper in wrappers.items()}
                feedback_rate_hz = min(source_rates[name] for name in ("joint", "gripper"))
                diagnostics = _master_diagnostics(
                    arm_status_code,
                    err_code,
                    low_speed_wrapper,
                    gripper_state,
                    source_timestamps=source_timestamps,
                    source_receipts=dict(self._local_receipt),
                    source_rates_hz=source_rates,
                )
            except (AttributeError, TypeError, ValueError) as exc:
                raise HardwareIOError(f"{self.side} master SDK feedback has an invalid schema: {exc}") from exc

            local_timestamp = min(self._local_receipt[name] for name in ("joint", "gripper"))
            feedback = MasterFeedback(
                joints_rad=joints,
                gripper_m=gripper_m,
                timestamp=local_timestamp,
                feedback_rate_hz=feedback_rate_hz,
                ctrl_mode=ctrl_mode,
                teach_status=teach_status,
                healthy=not bool(diagnostics.fault),
                fault=diagnostics.fault,
            )
            return MasterSample(feedback=feedback, diagnostics=diagnostics)

    def command_policy_action(self, joints_rad: Sequence[float], gripper_m: float) -> None:
        """Send one POLICY/RESET target to all six joints and the gripper."""

        raw_joints = radians_to_millidegrees(joints_rad)
        raw_gripper = metres_to_micrometres(gripper_m)
        with self._lock:
            self._ensure_open()
            if self._standby:
                raise HardwareIOError(f"{self.side} master is in standby; policy commands are blocked")
            if not self._policy_control_initialized:
                raise HardwareIOError(f"{self.side} master policy control was not explicitly initialized")
            self._send_policy_joints(raw_joints)
            try:
                self._sdk.GripperCtrl(raw_gripper, self._gripper_effort, 0x01, 0x00)
            except Exception as exc:
                raise HardwareIOError(f"{self.side} master gripper policy command failed: {exc}") from exc

    def _send_policy_joints(self, raw_joints: Sequence[int]) -> None:
        try:
            self._control_writes_started = True
            self._sdk.MotionCtrl_2(0x01, 0x01, self._speed_percent, 0x00)
            self._sdk.JointCtrl(*raw_joints)
        except Exception as exc:
            raise HardwareIOError(f"{self.side} master policy command failed: {exc}") from exc

    def initialize_policy_control(
        self,
        timeout_seconds: float,
        *,
        minimum_feedback_hz: float = 60.0,
        minimum_diagnostic_hz: float = 0.0,
        feedback_timeout_seconds: float = 0.1,
        diagnostic_timeout_seconds: float = 1.0,
        poll_interval_seconds: float = 0.02,
        sleep: Callable[[float], None] = time.sleep,
    ) -> MasterSample:
        """Explicitly and motionlessly prepare this master for POLICY mirroring.

        This is never called by the constructor.  The caller must opt in after
        checking the physical workspace.  Before any control write, a complete
        post-attach SDK update must be fresh and above the minimum feedback
        rate, and active teach mode must have been exited with the physical
        button.  The current six-joint pose is then latched before any enable
        request, so enabling cannot introduce a target jump.  The master
        gripper is deliberately absent from the entire sequence.
        """

        timeout = _positive_float(timeout_seconds, "initialization timeout")
        poll_interval = _positive_float(poll_interval_seconds, "initialization poll interval")
        minimum_rate = _finite_float(minimum_feedback_hz, "minimum feedback rate")
        minimum_diagnostic_rate = _finite_float(minimum_diagnostic_hz, "minimum diagnostic rate")
        feedback_timeout = _positive_float(feedback_timeout_seconds, "feedback timeout")
        diagnostic_timeout = _positive_float(diagnostic_timeout_seconds, "diagnostic timeout")
        if minimum_rate < 60.0:
            raise ValueError("minimum feedback rate must be at least 60 Hz")
        if minimum_diagnostic_rate < 0.0:
            raise ValueError("minimum diagnostic rate must be non-negative")

        with self._lock:
            self._ensure_open()
            if self._standby:
                raise HardwareIOError(f"{self.side} master cannot initialize after standby")

            deadline = _clock_value(self._clock()) + timeout
            initial = self._wait_for_ready_initialization_sample(
                deadline,
                poll_interval,
                sleep,
                minimum_rate=minimum_rate,
                minimum_diagnostic_rate=minimum_diagnostic_rate,
                feedback_timeout=feedback_timeout,
                diagnostic_timeout=diagnostic_timeout,
            )
            # Revalidate the exact sample whose pose will be latched.  No SDK
            # control method may run before all of these checks pass.
            self._validate_initialization_safety(initial, partial_state="is only partially enabled")
            self._validate_initialization_sample(
                initial,
                minimum_rate=minimum_rate,
                minimum_diagnostic_rate=minimum_diagnostic_rate,
                feedback_timeout=feedback_timeout,
                diagnostic_timeout=diagnostic_timeout,
            )
            if initial.feedback.ctrl_mode == 0x02 and initial.feedback.teach_status == 0x02:
                initial = self._exit_ended_teach_latch(
                    initial,
                    deadline,
                    poll_interval,
                    sleep,
                    minimum_rate=minimum_rate,
                    minimum_diagnostic_rate=minimum_diagnostic_rate,
                    feedback_timeout=feedback_timeout,
                    diagnostic_timeout=diagnostic_timeout,
                )
            enabled = initial.diagnostics.motor_enabled

            latched_joints = initial.feedback.joints_rad
            raw_latched_joints = radians_to_millidegrees(latched_joints)
            # Prime the controller with the measured target before enable.
            # There is never an implicit zero/reset target in this sequence.
            self._send_policy_joints(raw_latched_joints)
            sample = initial
            while not (all(enabled) and sample.feedback.ctrl_mode == 0x01):
                try:
                    self._sdk.EnableArm(7)
                except Exception as exc:
                    raise HardwareIOError(f"{self.side} master EnableArm(7) failed: {exc}") from exc
                # The verified Piper sequence repeats EnableArm and the exact
                # latched target approximately every 100 ms until all six
                # motor enable bits are observed in a new diagnostic frame.
                self._send_policy_joints(raw_latched_joints)
                now = _clock_value(self._clock())
                if now >= deadline:
                    raise HardwareIOError(f"{self.side} master policy initialization timed out")
                sleep(min(max(poll_interval, 0.1), deadline - now))
                sample = self.read_feedback()
                if sample is None:
                    continue
                self._validate_initialization_safety(sample, partial_state="became partially enabled")
                self._validate_initialization_sample(
                    sample,
                    minimum_rate=minimum_rate,
                    minimum_diagnostic_rate=minimum_diagnostic_rate,
                    feedback_timeout=feedback_timeout,
                    diagnostic_timeout=diagnostic_timeout,
                )
                enabled = sample.diagnostics.motor_enabled

            # Firmware may accept EnableArm while retaining the previous mode
            # target.  Reassert MoveJ + the same measured pose at least three
            # times and require fresh healthy feedback between writes before
            # exposing the arm to normal POLICY commands.
            latest = sample
            for index in range(3):
                self._send_policy_joints(raw_latched_joints)
                if index == 2:
                    break
                now = _clock_value(self._clock())
                if now >= deadline:
                    raise HardwareIOError(f"{self.side} master post-enable stabilization timed out")
                sleep(min(max(poll_interval, 0.1), deadline - now))
                refreshed = self.read_feedback()
                if refreshed is None:
                    raise HardwareIOError(f"{self.side} master post-enable feedback is missing")
                self._validate_initialization_safety(refreshed, partial_state="became partially enabled")
                self._validate_initialization_sample(
                    refreshed,
                    minimum_rate=minimum_rate,
                    minimum_diagnostic_rate=minimum_diagnostic_rate,
                    feedback_timeout=feedback_timeout,
                    diagnostic_timeout=diagnostic_timeout,
                )
                if not all(refreshed.diagnostics.motor_enabled) or refreshed.feedback.ctrl_mode != 0x01:
                    raise HardwareIOError(f"{self.side} master lost enable/CAN mode during stabilization")
                latest = refreshed
            self._policy_control_initialized = True
            return latest

    def _wait_for_ready_initialization_sample(
        self,
        deadline: float,
        poll_interval: float,
        sleep: Callable[[float], None],
        *,
        minimum_rate: float,
        minimum_diagnostic_rate: float,
        feedback_timeout: float,
        diagnostic_timeout: float,
    ) -> MasterSample:
        first_source_timestamps: Optional[Mapping[str, float]] = None
        last_wait_reason = "complete feedback was unavailable"
        while True:
            sample = self.read_feedback()
            if sample is not None:
                self._validate_initialization_safety(sample, partial_state="is only partially enabled")
                if first_source_timestamps is None:
                    # The SDK may expose a complete but cached snapshot as soon
                    # as the port opens.  Observe one subsequent update from
                    # every source before trusting its pose or reported FPS.
                    first_source_timestamps = dict(sample.diagnostics.source_timestamps)
                    last_wait_reason = "feedback did not update after the initial SDK snapshot"
                elif not all(
                    sample.diagnostics.source_timestamps[name] > first_source_timestamps[name]
                    for name in ("joint", "gripper", "status", "low_speed")
                ):
                    last_wait_reason = "feedback did not update after the initial SDK snapshot"
                else:
                    try:
                        self._validate_initialization_sample(
                            sample,
                            minimum_rate=minimum_rate,
                            minimum_diagnostic_rate=minimum_diagnostic_rate,
                            feedback_timeout=feedback_timeout,
                            diagnostic_timeout=diagnostic_timeout,
                        )
                        return sample
                    except HardwareIOError as exc:
                        last_wait_reason = str(exc)
            now = _clock_value(self._clock())
            if now >= deadline:
                raise HardwareIOError(
                    f"{self.side} master initialization timed out before a fresh, stable sample: {last_wait_reason}"
                )
            sleep(min(poll_interval, deadline - now))

    def _validate_initialization_safety(self, sample: MasterSample, *, partial_state: str) -> None:
        if sample.feedback.teach_status == 0x01:
            raise HardwareIOError(
                f"{self.side} master is still in active teach mode "
                f"(ctrl_mode={sample.feedback.ctrl_mode}, teach_status=1); "
                "press the physical gravity-compensation/teach button to exit teach mode before policy initialization"
            )
        mode_teach = (sample.feedback.ctrl_mode, sample.feedback.teach_status)
        if mode_teach not in ((0x00, 0x00), (0x00, 0x02), (0x01, 0x00), (0x01, 0x02), (0x02, 0x02)):
            raise HardwareIOError(
                f"{self.side} master has unsupported ctrl/teach state "
                f"({sample.feedback.ctrl_mode}, {sample.feedback.teach_status})"
            )
        if not sample.feedback.healthy or sample.feedback.fault:
            raise HardwareIOError(
                "{} master cannot initialize with fault: {}".format(
                    self.side,
                    sample.feedback.fault or "unhealthy feedback",
                )
            )
        enabled = sample.diagnostics.motor_enabled
        if any(enabled) and not all(enabled):
            raise HardwareIOError(f"{self.side} master {partial_state}")

    def _validate_initialization_sample(
        self,
        sample: MasterSample,
        *,
        minimum_rate: float,
        minimum_diagnostic_rate: float,
        feedback_timeout: float,
        diagnostic_timeout: float,
    ) -> None:
        now = _clock_value(self._clock())
        for name in ("joint", "gripper", "status", "low_speed"):
            timeout = feedback_timeout if name in ("joint", "gripper") else diagnostic_timeout
            minimum = minimum_rate if name in ("joint", "gripper") else minimum_diagnostic_rate
            age = now - sample.diagnostics.source_receipts[name]
            if age < -1e-6 or age > timeout:
                raise HardwareIOError(f"{self.side} master initialization {name} feedback is stale")
            rate = sample.diagnostics.source_rates_hz[name]
            if rate <= minimum:
                raise HardwareIOError(
                    f"{self.side} master initialization {name} feedback rate {rate:.1f} Hz is not > {minimum:.1f} Hz"
                )

    def _exit_ended_teach_latch(
        self,
        initial: MasterSample,
        deadline: float,
        poll_interval: float,
        sleep: Callable[[float], None],
        *,
        minimum_rate: float,
        minimum_diagnostic_rate: float,
        feedback_timeout: float,
        diagnostic_timeout: float,
    ) -> MasterSample:
        """Clear ended-teach using the sequence validated on this Piper rig."""

        latest = initial
        for _attempt in range(5):
            try:
                self._control_writes_started = True
                self._sdk.MotionCtrl_1(0x00, 0x00, 0x02)
                self._sdk.MotionCtrl_2(0x00, 0x01, self._speed_percent, 0x00)
            except Exception as exc:
                raise HardwareIOError(f"{self.side} master standby after ended teach failed: {exc}") from exc
            now = _clock_value(self._clock())
            if now >= deadline:
                raise HardwareIOError(f"{self.side} master ended-teach latch did not settle in standby")
            sleep(min(max(poll_interval, 0.1), deadline - now))
            sample = self.read_feedback()
            if sample is None:
                continue
            self._validate_initialization_safety(sample, partial_state="became partially enabled")
            self._validate_initialization_sample(
                sample,
                minimum_rate=minimum_rate,
                minimum_diagnostic_rate=minimum_diagnostic_rate,
                feedback_timeout=feedback_timeout,
                diagnostic_timeout=diagnostic_timeout,
            )
            latest = sample
        if latest.feedback.teach_status == 0x01:
            raise HardwareIOError(f"{self.side} master remains in active teach mode after standby sequence")
        return latest

    def standby(self) -> None:
        """Enter standby once and block every later JointCtrl call."""

        with self._lock:
            if self._closed or self._standby:
                return
            if not self._control_writes_started:
                self._standby = True
                self._policy_control_initialized = False
                return
            try:
                self._sdk.MotionCtrl_2(0x00, 0x01, self._speed_percent, 0x00)
            except Exception as exc:
                raise HardwareIOError(f"{self.side} master standby failed: {exc}") from exc
            self._standby = True
            self._policy_control_initialized = False

    def close(self) -> None:
        """Best-effort standby followed by one SDK disconnect."""

        with self._lock:
            if self._closed:
                return
            with suppress(HardwareIOError):
                self.standby()
            with suppress(Exception):
                self._sdk.DisconnectPort()
            self._closed = True

    def _observe_sdk_source(self, name: str, wrapper: Any, receipt: float) -> None:
        source_timestamp = _finite_float(wrapper.time_stamp, f"{name} SDK timestamp")
        if source_timestamp <= 0:
            return
        previous = self._last_source_timestamp.get(name)
        if previous is not None and source_timestamp < previous:
            raise HardwareIOError(f"{self.side} master {name} SDK timestamp moved backwards")
        if previous is None or source_timestamp > previous:
            self._last_source_timestamp[name] = source_timestamp
            self._local_receipt[name] = receipt

    def _ensure_open(self) -> None:
        if self._closed:
            raise HardwareIOError(f"{self.side} master is closed")


@dataclass(frozen=True)
class _RosArmSample:
    values: Tuple[float, ...]
    receipt_timestamp: float
    header_timestamp: Optional[float]
    sequence: int
    source_sequence: int
    source_session: str
    feedback_rate_hz: float


@dataclass(frozen=True)
class _ResetDescriptor:
    reset_source_session: str
    reset_transaction_id: str
    attempt_number: int
    reset_config_id: str
    reset_config_hash: str
    bridge_epoch: str
    final: bool


@dataclass(frozen=True)
class _ResetArmSample:
    values: Tuple[float, ...]
    receipt_timestamp: float
    header_timestamp: Optional[float]
    source_sequence: int
    descriptor: _ResetDescriptor


@dataclass(frozen=True)
class _RosSnapshot:
    policy_action: Optional[Tuple[float, ...]]
    policy_action_timestamp: Optional[float]
    policy_source_sequence: Optional[int]
    policy_source_session: Optional[str]
    reset_action: Optional[Tuple[float, ...]]
    reset_action_timestamp: Optional[float]
    reset_source_sequence: Optional[int]
    reset_descriptor: Optional[_ResetDescriptor]
    puppet_feedback: Mapping[str, PuppetFeedback]


@dataclass(frozen=True)
class _PuppetHealthSample:
    receipt_timestamp: float
    boot_id: str
    command_session_id: str
    watchdog_holding: bool
    last_command_sequence: int
    last_applied_sequence: int
    healthy: bool
    fault: str
    ctrl_mode: int
    motor_enabled: Tuple[bool, ...]
    gripper_enabled: bool
    source_rates_hz: Mapping[str, float]


@dataclass(frozen=True)
class _AckSample:
    receipt_timestamp: float
    driver_boot_id: str
    command_session_id: str
    sequence: int


class _ReceiptRate:
    def __init__(self, window_size: int = 20) -> None:
        self._last: Optional[float] = None
        self._intervals: Deque[float] = deque(maxlen=window_size)

    def observe(self, timestamp: float) -> float:
        if self._last is not None:
            interval = timestamp - self._last
            if interval <= 0:
                raise HardwareIOError("ROS receipt timestamp did not increase")
            self._intervals.append(interval)
        self._last = timestamp
        if not self._intervals:
            return 0.0
        return len(self._intervals) / sum(self._intervals)


class RosPuppetIO:
    """ROS transport for policy targets and supervised puppet drivers."""

    def __init__(
        self,
        config: HardwareConfig,
        bindings: Optional[RosBindings] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config
        self._bindings = bindings or _load_ros_bindings()
        self._ros = self._bindings.api
        self._joint_state_type = self._bindings.joint_state_type
        self._clock = clock
        self._lock = threading.RLock()
        self._closed = False
        self._fault = ""
        self._sequence = 0
        self._bridge_session_id = uuid.uuid4().hex
        self._command_session_id = f"tailrl_bridge_command:{self._bridge_session_id}"
        self._command_sequence = 0
        self._policy_samples: Dict[str, _RosArmSample] = {}
        self._policy_source_session = ""
        self._consumed_policy_source_sequence = 0
        self._reset_samples: Dict[str, _ResetArmSample] = {}
        self._consumed_reset_source_sequence = 0
        self._reset_identity: Optional[Tuple[str, str]] = None
        self._puppet_samples: Dict[str, _RosArmSample] = {}
        self._puppet_health: Dict[str, _PuppetHealthSample] = {}
        self._ack_samples: Dict[str, _AckSample] = {}
        self._ack_condition = threading.Condition(self._lock)
        self._feedback_rates: Dict[str, _ReceiptRate] = {side: _ReceiptRate() for side in SIDE_ORDER}

        if config.init_ros_node and not _ros_is_initialized(self._ros):
            self._ros.init_node(config.ros_node_name, anonymous=False, disable_signals=True)

        self._publishers: Dict[str, Any] = {}
        self._subscribers = []
        try:
            for side in SIDE_ORDER:
                self._publishers[side] = self._ros.Publisher(
                    config.topic("puppet_command", side),
                    self._joint_state_type,
                    queue_size=1,
                )
            self._policy_applied_publisher = self._ros.Publisher(
                config.policy_applied,
                self._bindings.string_type,
                queue_size=10,
            )
            self._reset_applied_publisher = self._ros.Publisher(
                config.reset_applied,
                self._bindings.string_type,
                queue_size=10,
            )
            for side in SIDE_ORDER:
                self._subscribers.append(
                    self._ros.Subscriber(
                        config.topic("reset_target", side),
                        self._joint_state_type,
                        self._make_reset_callback(side),
                        queue_size=1,
                        tcp_nodelay=True,
                    )
                )
                self._subscribers.append(
                    self._ros.Subscriber(
                        config.topic("policy_target", side),
                        self._joint_state_type,
                        self._make_policy_callback(side),
                        queue_size=1,
                        tcp_nodelay=True,
                    )
                )
                self._subscribers.append(
                    self._ros.Subscriber(
                        config.topic("puppet_health", side),
                        self._bindings.string_type,
                        self._make_health_callback(side),
                        queue_size=1,
                        tcp_nodelay=True,
                    )
                )
                self._subscribers.append(
                    self._ros.Subscriber(
                        config.topic("puppet_ack", side),
                        self._bindings.string_type,
                        self._make_ack_callback(side),
                        queue_size=10,
                        tcp_nodelay=True,
                    )
                )
                self._subscribers.append(
                    self._ros.Subscriber(
                        config.topic("puppet_feedback", side),
                        self._joint_state_type,
                        self._make_feedback_callback(side),
                        queue_size=1,
                        tcp_nodelay=True,
                    )
                )
        except Exception as exc:
            self.close()
            raise HardwareIOError(f"failed to create Piper ROS endpoints: {exc}") from exc

    @property
    def bridge_session_id(self) -> str:
        return self._bridge_session_id

    @property
    def puppet_command_session_id(self) -> str:
        return self._command_session_id

    def snapshot(self) -> _RosSnapshot:
        with self._lock:
            self._ensure_healthy()
            policy_action = None
            policy_timestamp = None
            policy_source_sequence = None
            policy_source_session = None
            if all(side in self._policy_samples for side in SIDE_ORDER):
                left = self._policy_samples["left"]
                right = self._policy_samples["right"]
                sources_match = (
                    left.source_sequence == right.source_sequence and left.source_session == right.source_session
                )
                both_new = sources_match and left.source_sequence > self._consumed_policy_source_sequence
                receipt_skew = abs(left.receipt_timestamp - right.receipt_timestamp)
                headers_synchronised = _headers_synchronised(
                    left.header_timestamp,
                    right.header_timestamp,
                    self._config.policy_pair_max_skew_seconds,
                )
                if both_new and receipt_skew <= self._config.policy_pair_max_skew_seconds and headers_synchronised:
                    policy_action = left.values + right.values
                    policy_timestamp = min(left.receipt_timestamp, right.receipt_timestamp)
                    policy_source_sequence = left.source_sequence
                    policy_source_session = left.source_session
                    self._consumed_policy_source_sequence = left.source_sequence

            reset_action = None
            reset_timestamp = None
            reset_source_sequence = None
            reset_descriptor = None
            if all(side in self._reset_samples for side in SIDE_ORDER):
                left_reset = self._reset_samples["left"]
                right_reset = self._reset_samples["right"]
                reset_sources_match = (
                    left_reset.source_sequence == right_reset.source_sequence
                    and left_reset.descriptor == right_reset.descriptor
                )
                reset_both_new = (
                    reset_sources_match and left_reset.source_sequence > self._consumed_reset_source_sequence
                )
                reset_receipt_skew = abs(left_reset.receipt_timestamp - right_reset.receipt_timestamp)
                reset_headers_synchronised = _headers_synchronised(
                    left_reset.header_timestamp,
                    right_reset.header_timestamp,
                    self._config.reset_pair_max_skew_seconds,
                )
                if (
                    reset_both_new
                    and reset_receipt_skew <= self._config.reset_pair_max_skew_seconds
                    and reset_headers_synchronised
                ):
                    reset_action = left_reset.values + right_reset.values
                    reset_timestamp = min(
                        left_reset.receipt_timestamp,
                        right_reset.receipt_timestamp,
                    )
                    reset_source_sequence = left_reset.source_sequence
                    reset_descriptor = left_reset.descriptor
                    self._consumed_reset_source_sequence = left_reset.source_sequence

            puppet_feedback = {}
            for side, sample in self._puppet_samples.items():
                puppet_feedback[side] = PuppetFeedback(
                    joints_rad=sample.values[:6],
                    gripper_m=sample.values[6],
                    timestamp=sample.receipt_timestamp,
                    feedback_rate_hz=sample.feedback_rate_hz,
                )
            return _RosSnapshot(
                policy_action=policy_action,
                policy_action_timestamp=policy_timestamp,
                policy_source_sequence=policy_source_sequence,
                policy_source_session=policy_source_session,
                reset_action=reset_action,
                reset_action_timestamp=reset_timestamp,
                reset_source_sequence=reset_source_sequence,
                reset_descriptor=reset_descriptor,
                puppet_feedback=puppet_feedback,
            )

    def publish_action(self, action: Sequence[float]) -> int:
        """Publish both halves under one unique bridge command sequence."""

        converted = validate_action14(action)
        with self._lock:
            self._ensure_healthy()
            if self._command_sequence >= UINT32_MAX:
                raise HardwareIOError("puppet command sequence exhausted; restart the bridge")
            self._command_sequence += 1
            sequence = self._command_sequence
            for side, values in (
                ("left", converted[:7]),
                ("right", converted[7:]),
            ):
                message = self._joint_state_type()
                message.name = [f"joint{index}" for index in range(7)]
                message.position = list(values)
                if hasattr(message, "header"):
                    message.header.seq = sequence
                    message.header.stamp = self._ros.Time.now()
                    message.header.frame_id = self._command_session_id
                self._publishers[side].publish(message)
            return sequence

    def wait_for_command_acks(self, sequence: int) -> Mapping[str, _AckSample]:
        """Wait until both supervised drivers ACK this exact SDK write."""

        expected = _uint32_sequence(sequence, "puppet command sequence")
        deadline = time.monotonic() + self._config.command_ack_timeout_seconds
        with self._ack_condition:
            while True:
                self._ensure_healthy()
                matched = {}
                for side in SIDE_ORDER:
                    sample = self._ack_samples.get(side)
                    if sample is None:
                        continue
                    if sample.command_session_id != self._command_session_id:
                        raise HardwareIOError(
                            f"{side} puppet ACK belongs to command session {sample.command_session_id!r}, "
                            f"expected {self._command_session_id!r}"
                        )
                    if sample.sequence > expected:
                        raise HardwareIOError(
                            f"{side} puppet ACK skipped expected sequence {expected} with {sample.sequence}"
                        )
                    if sample.sequence == expected:
                        matched[side] = sample
                if len(matched) == len(SIDE_ORDER):
                    return matched
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    missing = ", ".join(side for side in SIDE_ORDER if side not in matched)
                    raise HardwareIOError(
                        f"puppet SDK-write ACK timeout for command sequence {expected}; missing {missing}"
                    )
                self._ack_condition.wait(timeout=remaining)

    def publish_policy_applied(
        self,
        *,
        policy_source_session: str,
        policy_source_sequence: int,
        puppet_command_sequence: int,
        applied_action: Sequence[float],
        acknowledgements: Mapping[str, _AckSample],
        active_master_sides: Sequence[str],
    ) -> Mapping[str, Any]:
        """Publish an end-to-end policy-source ACK after both SDK writes."""

        payload = {
            "schema_version": "tailrl_policy_applied_v2",
            "policy_source_session": _policy_session_id(policy_source_session),
            "policy_source_sequence": _uint32_sequence(policy_source_sequence, "policy source sequence"),
            "bridge_session_id": self._bridge_session_id,
            "puppet_command_session_id": self._command_session_id,
            "puppet_command_sequence": _uint32_sequence(puppet_command_sequence, "puppet command sequence"),
            "driver_boot_ids": {side: acknowledgements[side].driver_boot_id for side in SIDE_ORDER},
            "driver_ack_receipt_monotonic": {side: acknowledgements[side].receipt_timestamp for side in SIDE_ORDER},
            "active_master_sides": list(active_master_sides),
            "master_jointctrl_returned": True,
            "applied_action": list(validate_action14(applied_action)),
            "ack_semantics": (
                "active_master_and_both_puppet_sdk_writes_returned_without_exception_not_physical_settle"
            ),
        }
        message = self._bindings.string_type()
        message.data = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        self._policy_applied_publisher.publish(message)
        return payload

    def publish_reset_applied(
        self,
        *,
        descriptor: _ResetDescriptor,
        reset_source_sequence: int,
        action: Sequence[float],
        hardware_apply: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        """Publish one exact RESET token ACK after all SDK writes return."""

        if descriptor.bridge_epoch != self._bridge_session_id:
            raise HardwareIOError("RESET descriptor bridge epoch does not match this bridge process")
        command_sequence = hardware_apply.get("bridge_command_sequence")
        payload = {
            "schema_version": "tailrl_reset_applied_v1",
            "reset_source_session": descriptor.reset_source_session,
            "reset_transaction_id": descriptor.reset_transaction_id,
            "reset_source_sequence": _uint32_sequence(
                reset_source_sequence,
                "reset source sequence",
            ),
            "attempt_number": descriptor.attempt_number,
            "reset_config_id": descriptor.reset_config_id,
            "reset_config_hash": descriptor.reset_config_hash,
            "bridge_epoch": descriptor.bridge_epoch,
            "bridge_command_sequence": _uint32_sequence(
                command_sequence,
                "reset bridge command sequence",
            ),
            "final": descriptor.final,
            "applied_action": list(validate_action14(action)),
            "hardware_apply": dict(hardware_apply),
        }
        message = self._bindings.string_type()
        message.data = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        self._reset_applied_publisher.publish(message)
        return payload

    def validate_puppet_health(
        self,
        side: str,
        now: float,
        *,
        require_watchdog_holding: bool = False,
    ) -> None:
        _validate_side(side)
        with self._lock:
            self._ensure_healthy()
            sample = self._puppet_health.get(side)
            if sample is None:
                raise HardwareIOError(f"{side} supervised puppet health is missing")
            age = now - sample.receipt_timestamp
            if age < -1e-6 or age > self._config.puppet_health_timeout_seconds:
                raise HardwareIOError(f"{side} supervised puppet health is stale ({age:.3f}s)")
            if not sample.healthy or sample.fault:
                raise HardwareIOError(f"{side} supervised puppet health reports fault: {sample.fault or 'unhealthy'}")
            if require_watchdog_holding and not sample.watchdog_holding:
                raise HardwareIOError(f"{side} supervised puppet has not entered measured-pose watchdog HOLD")
            if sample.ctrl_mode != 0x01:
                raise HardwareIOError(f"{side} supervised puppet ctrl_mode is not CAN mode 1")
            if len(sample.motor_enabled) != JOINTS_PER_ARM or not all(sample.motor_enabled):
                raise HardwareIOError(f"{side} supervised puppet does not report all six motors enabled")
            if not sample.gripper_enabled:
                raise HardwareIOError(f"{side} supervised puppet gripper is disabled")
            for name in ("joint", "gripper"):
                rate = sample.source_rates_hz.get(name, -1.0)
                if rate <= self._config.minimum_feedback_hz:
                    raise HardwareIOError(
                        f"{side} supervised puppet {name} rate {rate:.1f} Hz is not > "
                        f"{self._config.minimum_feedback_hz:.1f} Hz"
                    )
            for name in ("status", "low_speed"):
                rate = sample.source_rates_hz.get(name, -1.0)
                if rate <= self._config.minimum_diagnostic_hz:
                    raise HardwareIOError(
                        f"{side} supervised puppet {name} rate {rate:.1f} Hz is not > "
                        f"{self._config.minimum_diagnostic_hz:.1f} Hz"
                    )

    def validate_topic_graph(self, *, require_policy_publishers: bool = True) -> None:
        """Enforce one GUI, one bridge, and one supervised driver per side."""

        with self._lock:
            self._ensure_healthy()
            try:
                publishers = self._bindings.topic_publishers()
                subscribers = self._bindings.topic_subscribers()
                self_node = str(self._ros.get_name())
            except Exception as exc:
                raise HardwareIOError(f"failed to inspect ROS topic publishers: {exc}") from exc

            policy_nodes = []
            reset_nodes = []
            for side in SIDE_ORDER:
                command_topic = self._config.topic("puppet_command", side)
                command_publishers = tuple(str(node) for node in publishers.get(command_topic, ()))
                if command_publishers != (self_node,):
                    raise HardwareIOError(
                        "supervised puppet command topic {} must have exactly the bridge publisher {}; found {}".format(
                            command_topic,
                            self_node,
                            ", ".join(command_publishers) if command_publishers else "none",
                        )
                    )
                command_subscribers = tuple(str(node) for node in subscribers.get(command_topic, ()))
                if len(command_subscribers) != 1:
                    shown_nodes = ", ".join(command_subscribers) if command_subscribers else "none"
                    raise HardwareIOError(
                        f"supervised puppet command topic {command_topic} must have exactly one repository "
                        f"puppet_driver.py subscriber; found {len(command_subscribers)}: {shown_nodes}"
                    )
                subscriber = command_subscribers[0]
                subscriber_basename = subscriber.rsplit("/", 1)[-1]
                expected_driver = str(getattr(self._config, f"puppet_slave_node_prefix_{side}"))
                if subscriber_basename != expected_driver:
                    raise HardwareIOError(
                        f"supervised puppet command topic {command_topic} subscriber {subscriber!r} does not match "
                        f"repository driver node {expected_driver!r}"
                    )

                for family in ("puppet_feedback", "puppet_health", "puppet_ack"):
                    topic = self._config.topic(family, side)
                    nodes = tuple(str(node) for node in publishers.get(topic, ()))
                    if len(nodes) != 1 or nodes[0].rsplit("/", 1)[-1] != expected_driver:
                        shown = ", ".join(nodes) if nodes else "none"
                        raise HardwareIOError(
                            f"{topic} must have exactly repository driver {expected_driver!r} as publisher; "
                            f"found {shown}"
                        )

                if require_policy_publishers:
                    policy_topic = self._config.topic("policy_target", side)
                    nodes = tuple(str(node) for node in publishers.get(policy_topic, ()))
                    if len(nodes) != 1:
                        shown = ", ".join(nodes) if nodes else "none"
                        raise HardwareIOError(
                            f"policy target {policy_topic} must have exactly one GUI/env publisher; found {shown}"
                        )
                    basename = nodes[0].rsplit("/", 1)[-1]
                    if not basename.startswith(self._config.policy_publisher_node_prefix):
                        raise HardwareIOError(
                            f"policy target {policy_topic} publisher {nodes[0]!r} does not match expected prefix "
                            f"{self._config.policy_publisher_node_prefix!r}"
                        )
                    policy_nodes.append(nodes[0])

                    reset_topic = self._config.topic("reset_target", side)
                    reset_publishers = tuple(str(node) for node in publishers.get(reset_topic, ()))
                    if len(reset_publishers) != 1:
                        shown = ", ".join(reset_publishers) if reset_publishers else "none"
                        raise HardwareIOError(
                            f"reset target {reset_topic} must have exactly one GUI/env publisher; found {shown}"
                        )
                    reset_basename = reset_publishers[0].rsplit("/", 1)[-1]
                    if not reset_basename.startswith(self._config.policy_publisher_node_prefix):
                        raise HardwareIOError(
                            f"reset target {reset_topic} publisher {reset_publishers[0]!r} does not match "
                            f"expected prefix {self._config.policy_publisher_node_prefix!r}"
                        )
                    reset_nodes.append(reset_publishers[0])

            if require_policy_publishers and policy_nodes[0] != policy_nodes[1]:
                raise HardwareIOError(
                    f"left/right policy targets must come from the same GUI/env node; found {policy_nodes}"
                )
            if require_policy_publishers and (reset_nodes[0] != reset_nodes[1] or reset_nodes[0] != policy_nodes[0]):
                raise HardwareIOError(
                    "policy and reset left/right targets must come from the same GUI/env node; "
                    f"found policy={policy_nodes}, reset={reset_nodes}"
                )
            applied_publishers = tuple(str(node) for node in publishers.get(self._config.policy_applied, ()))
            if applied_publishers != (self_node,):
                raise HardwareIOError(
                    f"policy applied topic must have exactly bridge publisher {self_node}; "
                    f"found {applied_publishers or ('none',)}"
                )
            reset_applied_publishers = tuple(str(node) for node in publishers.get(self._config.reset_applied, ()))
            if reset_applied_publishers != (self_node,):
                raise HardwareIOError(
                    f"reset applied topic must have exactly bridge publisher {self_node}; "
                    f"found {reset_applied_publishers or ('none',)}"
                )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            handles = (
                tuple(self._subscribers)
                + tuple(self._publishers.values())
                + (self._policy_applied_publisher, self._reset_applied_publisher)
            )
            for handle in handles:
                with suppress(Exception):
                    handle.unregister()
            self._closed = True

    def _make_policy_callback(self, side: str) -> Callable[[Any], None]:
        def callback(message: Any) -> None:
            try:
                values = _validate_arm_values(message.position, f"{side} policy target", command=True)
                receipt = _clock_value(self._clock())
                header_timestamp = _message_header_seconds(message)
                source_sequence = _uint32_sequence(getattr(message.header, "seq", 0), "policy header.seq")
                source_session = _policy_session_id(getattr(message.header, "frame_id", ""))
                with self._lock:
                    previous = self._policy_samples.get(side)
                    if previous is not None:
                        if source_session != previous.source_session:
                            raise HardwareIOError("policy source session changed while the bridge was running")
                        if source_sequence <= previous.source_sequence:
                            raise HardwareIOError(
                                f"{side} policy source sequence must strictly increase "
                                f"({source_sequence} <= {previous.source_sequence})"
                            )
                    if self._policy_source_session and source_session != self._policy_source_session:
                        raise HardwareIOError("left/right policy source sessions disagree")
                    self._policy_source_session = source_session
                    self._sequence += 1
                    self._policy_samples[side] = _RosArmSample(
                        values=values,
                        receipt_timestamp=receipt,
                        header_timestamp=header_timestamp,
                        sequence=self._sequence,
                        source_sequence=source_sequence,
                        source_session=source_session,
                        feedback_rate_hz=0.0,
                    )
            except Exception as exc:
                with self._lock:
                    self._fault = f"invalid {side} policy target: {exc}"

        return callback

    def _make_reset_callback(self, side: str) -> Callable[[Any], None]:
        def callback(message: Any) -> None:
            try:
                values = _validate_arm_values(message.position, f"{side} reset target", command=True)
                receipt = _clock_value(self._clock())
                header_timestamp = _message_header_seconds(message)
                source_sequence = _uint32_sequence(getattr(message.header, "seq", 0), "reset header.seq")
                descriptor = _parse_reset_descriptor(getattr(message.header, "frame_id", ""))
                identity = (descriptor.reset_source_session, descriptor.reset_transaction_id)
                with self._lock:
                    if self._reset_identity != identity:
                        self._reset_samples.clear()
                        self._consumed_reset_source_sequence = 0
                        self._reset_identity = identity
                    previous = self._reset_samples.get(side)
                    if previous is not None and source_sequence != previous.source_sequence + 1:
                        raise HardwareIOError(
                            f"{side} reset source sequence must be contiguous "
                            f"({source_sequence} != {previous.source_sequence + 1})"
                        )
                    other = self._reset_samples.get("right" if side == "left" else "left")
                    if (
                        other is not None
                        and other.source_sequence == source_sequence
                        and other.descriptor != descriptor
                    ):
                        raise HardwareIOError("left/right RESET descriptors disagree for the same sequence")
                    self._reset_samples[side] = _ResetArmSample(
                        values=values,
                        receipt_timestamp=receipt,
                        header_timestamp=header_timestamp,
                        source_sequence=source_sequence,
                        descriptor=descriptor,
                    )
            except Exception as exc:
                with self._lock:
                    self._fault = f"invalid {side} reset target: {exc}"

        return callback

    def _make_feedback_callback(self, side: str) -> Callable[[Any], None]:
        def callback(message: Any) -> None:
            try:
                values = _validate_arm_values(message.position, f"{side} puppet feedback", command=False)
                receipt = _clock_value(self._clock())
                header_timestamp = _message_header_seconds(message)
                with self._lock:
                    rate = self._feedback_rates[side].observe(receipt)
                    self._sequence += 1
                    self._puppet_samples[side] = _RosArmSample(
                        values=values,
                        receipt_timestamp=receipt,
                        header_timestamp=header_timestamp,
                        sequence=self._sequence,
                        source_sequence=0,
                        source_session="",
                        feedback_rate_hz=rate,
                    )
            except Exception as exc:
                with self._lock:
                    self._fault = f"invalid {side} puppet feedback: {exc}"

        return callback

    def _make_health_callback(self, side: str) -> Callable[[Any], None]:
        def callback(message: Any) -> None:
            try:
                payload = json.loads(message.data)
                sample = _parse_puppet_health(payload, side=side, receipt=_clock_value(self._clock()))
                with self._lock:
                    previous = self._puppet_health.get(side)
                    if previous is not None and sample.boot_id != previous.boot_id:
                        raise HardwareIOError(f"{side} puppet driver boot ID changed while bridge was running")
                    self._puppet_health[side] = sample
            except Exception as exc:
                with self._lock:
                    self._fault = f"invalid {side} supervised puppet health: {exc}"
                    self._ack_condition.notify_all()

        return callback

    def _make_ack_callback(self, side: str) -> Callable[[Any], None]:
        def callback(message: Any) -> None:
            try:
                payload = json.loads(message.data)
                sample = _parse_puppet_ack(payload, receipt=_clock_value(self._clock()))
                with self._ack_condition:
                    health = self._puppet_health.get(side)
                    if health is None or sample.driver_boot_id != health.boot_id:
                        raise HardwareIOError(f"{side} puppet ACK driver boot ID does not match health")
                    previous = self._ack_samples.get(side)
                    if previous is not None:
                        if sample.command_session_id != previous.command_session_id:
                            raise HardwareIOError(f"{side} puppet ACK command session changed")
                        if sample.sequence <= previous.sequence:
                            raise HardwareIOError(f"{side} puppet ACK sequence is duplicate or out of order")
                    if sample.command_session_id != self._command_session_id:
                        raise HardwareIOError(f"{side} puppet ACK belongs to an unknown bridge session")
                    if sample.sequence > self._command_sequence:
                        raise HardwareIOError(f"{side} puppet ACK sequence was never published by this bridge")
                    self._ack_samples[side] = sample
                    self._ack_condition.notify_all()
            except Exception as exc:
                with self._ack_condition:
                    self._fault = f"invalid {side} supervised puppet ACK: {exc}"
                    self._ack_condition.notify_all()

        return callback

    def _ensure_healthy(self) -> None:
        if self._closed:
            raise HardwareIOError("ROS Piper I/O is closed")
        if self._fault:
            raise HardwareIOError(self._fault)


class HardwareBackend:
    """Concrete fail-closed SDK/ROS backend for ``BridgeCore``."""

    def __init__(
        self,
        config: HardwareConfig,
        sdk_factory: Optional[Callable[..., Any]] = None,
        ros_bindings: Optional[RosBindings] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(config, HardwareConfig):
            raise TypeError("config must be HardwareConfig")
        self.config = config
        self._clock = clock
        self._lock = threading.RLock()
        self._closed = False
        self._failed = False
        self._last_fault = ""
        self._standby_sides = set()
        self._policy_initialized_sides = set()
        self._latest_policy_timestamp: Optional[float] = None
        self._latest_policy_source_sequence: Optional[int] = None
        self._latest_policy_source_session: Optional[str] = None
        self._latest_policy_action: Optional[Tuple[float, ...]] = None
        self._latest_reset_timestamp: Optional[float] = None
        self._latest_reset_source_sequence: Optional[int] = None
        self._latest_reset_descriptor: Optional[_ResetDescriptor] = None
        self._latest_reset_action: Optional[Tuple[float, ...]] = None
        self._last_policy_applied: Optional[Tuple[str, int]] = None
        self._last_policy_applied_metadata: Optional[Mapping[str, Any]] = None
        self._last_reset_applied_metadata: Optional[Mapping[str, Any]] = None
        self._last_apply_metadata: Optional[Mapping[str, Any]] = None
        self._startup_pair_gate_passed = False
        self._latest_master: Dict[str, MasterFeedback] = {}
        self._latest_puppet: Dict[str, PuppetFeedback] = {}
        self._latest_diagnostics: Dict[str, MasterDiagnostics] = {}
        self._last_graph_check: Optional[float] = None
        self._masters: Dict[str, PiperMasterArm] = {}

        self._ros = RosPuppetIO(config, bindings=ros_bindings, clock=clock)
        try:
            for side in config.active_sides:
                self._masters[side] = PiperMasterArm(
                    side=side,
                    can_name=config.master_can_names[side],
                    speed_percent=config.speed_percent,
                    sdk_factory=sdk_factory,
                    clock=clock,
                    gripper_effort=config.master_gripper_effort,
                )
        except Exception:
            for master in self._masters.values():
                master.close()
            self._ros.close()
            raise

    @property
    def last_fault(self) -> str:
        with self._lock:
            return self._last_fault

    @property
    def last_policy_applied_metadata(self) -> Optional[Mapping[str, Any]]:
        with self._lock:
            return None if self._last_policy_applied_metadata is None else dict(self._last_policy_applied_metadata)

    @property
    def last_reset_applied_metadata(self) -> Optional[Mapping[str, Any]]:
        with self._lock:
            return None if self._last_reset_applied_metadata is None else dict(self._last_reset_applied_metadata)

    @property
    def bridge_session_id(self) -> str:
        return self._ros.bridge_session_id

    @property
    def puppet_command_session_id(self) -> str:
        return self._ros.puppet_command_session_id

    @property
    def last_apply_metadata(self) -> Optional[Mapping[str, Any]]:
        with self._lock:
            return None if self._last_apply_metadata is None else dict(self._last_apply_metadata)

    def refresh(self) -> HardwareSnapshot:
        """Poll master SDK caches and snapshot callback-owned ROS inputs."""

        with self._lock:
            self._ensure_operational()
            try:
                ros_snapshot = self._ros.snapshot()
                if ros_snapshot.policy_action is not None:
                    self._latest_policy_timestamp = ros_snapshot.policy_action_timestamp
                    self._latest_policy_source_sequence = ros_snapshot.policy_source_sequence
                    self._latest_policy_source_session = ros_snapshot.policy_source_session
                    self._latest_policy_action = ros_snapshot.policy_action
                if ros_snapshot.reset_action is not None:
                    self._latest_reset_timestamp = ros_snapshot.reset_action_timestamp
                    self._latest_reset_source_sequence = ros_snapshot.reset_source_sequence
                    self._latest_reset_descriptor = ros_snapshot.reset_descriptor
                    self._latest_reset_action = ros_snapshot.reset_action
                self._latest_puppet.update(ros_snapshot.puppet_feedback)

                for side, master in self._masters.items():
                    sample = master.read_feedback()
                    if sample is not None:
                        self._latest_master[side] = sample.feedback
                        self._latest_diagnostics[side] = sample.diagnostics
            except Exception as exc:
                self.fail_closed(f"feedback refresh failed: {exc}")
                if isinstance(exc, HardwareIOError):
                    raise
                raise HardwareIOError(f"feedback refresh failed: {exc}") from exc

            return HardwareSnapshot(
                policy_action=ros_snapshot.policy_action,
                policy_action_timestamp=ros_snapshot.policy_action_timestamp,
                policy_source_sequence=ros_snapshot.policy_source_sequence,
                policy_source_session=ros_snapshot.policy_source_session,
                reset_action=ros_snapshot.reset_action,
                reset_action_timestamp=ros_snapshot.reset_action_timestamp,
                reset_source_sequence=ros_snapshot.reset_source_sequence,
                reset_source_session=(
                    None
                    if ros_snapshot.reset_descriptor is None
                    else ros_snapshot.reset_descriptor.reset_source_session
                ),
                reset_transaction_id=(
                    None
                    if ros_snapshot.reset_descriptor is None
                    else ros_snapshot.reset_descriptor.reset_transaction_id
                ),
                reset_attempt_number=(
                    None if ros_snapshot.reset_descriptor is None else ros_snapshot.reset_descriptor.attempt_number
                ),
                reset_config_id=(
                    None if ros_snapshot.reset_descriptor is None else ros_snapshot.reset_descriptor.reset_config_id
                ),
                reset_config_hash=(
                    None if ros_snapshot.reset_descriptor is None else ros_snapshot.reset_descriptor.reset_config_hash
                ),
                reset_bridge_epoch=(
                    None if ros_snapshot.reset_descriptor is None else ros_snapshot.reset_descriptor.bridge_epoch
                ),
                reset_final=(None if ros_snapshot.reset_descriptor is None else ros_snapshot.reset_descriptor.final),
                bridge_session_id=self.bridge_session_id,
                puppet_command_session_id=self.puppet_command_session_id,
                master_feedback=dict(self._latest_master),
                puppet_feedback=dict(self._latest_puppet),
                master_diagnostics=dict(self._latest_diagnostics),
            )

    def preflight_puppets(
        self,
        timeout_seconds: float = 2.0,
        *,
        poll_interval_seconds: float = 0.02,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Read-only gate before the first master control write.

        This verifies both supervised driver owners, true-CAN feedback rate,
        and fresh health without requiring the policy GUI to have started.
        A failure transitions the backend fail-closed, but an as-yet untouched
        master is only disconnected: no standby/MotionCtrl frame is emitted.
        """

        timeout = _positive_float(timeout_seconds, "puppet preflight timeout")
        interval = _positive_float(poll_interval_seconds, "puppet preflight poll interval")
        deadline = _clock_value(self._clock()) + timeout
        last_reason = "supervised puppet feedback is incomplete"
        while True:
            try:
                with self._lock:
                    self._ensure_operational()
                    self._ros.validate_topic_graph(require_policy_publishers=False)
                    ros_snapshot = self._ros.snapshot()
                    self._latest_puppet.update(ros_snapshot.puppet_feedback)
                    now = _clock_value(self._clock())
                    for side in SIDE_ORDER:
                        self._validate_feedback(side, "puppet", self._latest_puppet.get(side), now)
                        self._ros.validate_puppet_health(side, now, require_watchdog_holding=True)
                    return
            except HardwareIOError as exc:
                last_reason = str(exc)
            now = _clock_value(self._clock())
            if now >= deadline:
                reason = f"supervised puppet preflight timed out: {last_reason}"
                self.fail_closed(reason)
                raise HardwareIOError(reason)
            sleep(min(interval, deadline - now))

    def initialize_policy_masters(
        self,
        timeout_seconds: float = 2.0,
        *,
        poll_interval_seconds: float = 0.02,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Explicitly initialize active masters without changing their pose."""

        with self._lock:
            self._ensure_operational()
            try:
                for side in self.config.active_sides:
                    sample = self._masters[side].initialize_policy_control(
                        timeout_seconds,
                        minimum_feedback_hz=self.config.minimum_feedback_hz,
                        minimum_diagnostic_hz=self.config.minimum_diagnostic_hz,
                        feedback_timeout_seconds=self.config.feedback_timeout_seconds,
                        diagnostic_timeout_seconds=self.config.diagnostic_timeout_seconds,
                        poll_interval_seconds=poll_interval_seconds,
                        sleep=sleep,
                    )
                    self._latest_master[side] = sample.feedback
                    self._latest_diagnostics[side] = sample.diagnostics
                    self._policy_initialized_sides.add(side)
            except Exception as exc:
                self.fail_closed(f"master policy initialization failed: {exc}")
                if isinstance(exc, HardwareIOError):
                    raise
                raise HardwareIOError(f"master policy initialization failed: {exc}") from exc

    def standby(self, sides: Sequence[str]) -> None:
        """Put selected active masters in standby and permanently stop JointCtrl."""

        if isinstance(sides, (str, bytes)) or not isinstance(sides, Sequence):
            raise ValueError("sides must be a sequence")
        requested = tuple(sides)
        if len(requested) != len(set(requested)) or not set(requested).issubset(set(self.config.active_sides)):
            raise ValueError("standby sides must be unique configured active sides")
        with self._lock:
            self._ensure_operational()
            try:
                for side in requested:
                    self._masters[side].standby()
                    self._standby_sides.add(side)
            except Exception as exc:
                self.fail_closed(f"master standby failed: {exc}")
                if isinstance(exc, HardwareIOError):
                    raise
                raise HardwareIOError(f"master standby failed: {exc}") from exc

    def validate_ready(
        self,
        now: Optional[float] = None,
        *,
        require_policy_target: bool = False,
        require_reset_target: bool = False,
    ) -> None:
        """Validate topic ownership plus active master/puppet freshness."""

        current_time = _clock_value(self._clock() if now is None else now)
        with self._lock:
            self._ensure_operational()
            if (
                self._last_graph_check is None
                or current_time - self._last_graph_check >= self.config.topic_graph_check_period_seconds
            ):
                self._ros.validate_topic_graph()
                self._last_graph_check = current_time

            for side in self.config.active_sides:
                self._validate_feedback(side, "master", self._latest_master.get(side), current_time)
                self._validate_master_diagnostics(side, current_time)
            # POLICY always drives both physical puppets even when only one
            # master side participates in HUMAN takeover.  Both puppets must
            # therefore remain fresh and healthy for every output source.
            for side in SIDE_ORDER:
                self._validate_feedback(side, "puppet", self._latest_puppet.get(side), current_time)
                self._ros.validate_puppet_health(side, current_time)
            if require_policy_target:
                if self._latest_policy_timestamp is None:
                    raise HardwareIOError("synchronised left/right policy target is missing")
                age = current_time - self._latest_policy_timestamp
                if age < -1e-6:
                    raise HardwareIOError("policy target receipt timestamp is in the future")
                if age > self.config.policy_timeout_seconds:
                    raise HardwareIOError(f"policy target is stale ({age:.3f}s)")
            if require_reset_target:
                if self._latest_reset_timestamp is None:
                    raise HardwareIOError("synchronised left/right reset target is missing")
                age = current_time - self._latest_reset_timestamp
                if age < -1e-6:
                    raise HardwareIOError("reset target receipt timestamp is in the future")
                if age > self.config.reset_timeout_seconds:
                    raise HardwareIOError(f"reset target is stale ({age:.3f}s)")

    def apply(self, intent: Optional[ServoIntent]) -> None:
        """Apply one 100 Hz intent; unchanged puppet actions are re-published."""

        if intent is None:
            return
        if not isinstance(intent, ServoIntent):
            raise TypeError("intent must be ServoIntent or None")
        if intent.fail_closed:
            self.fail_closed("core requested fail-closed output")
            return

        try:
            if intent.action is None:
                raise HardwareIOError("non-fault servo intent is missing its action")
            if intent.source not in ("policy", "reset", "hold", "alignment", "human"):
                raise HardwareIOError(f"unsupported servo intent source {intent.source!r}")
            action = validate_action14(intent.action)
            if intent.source in ("policy", "reset"):
                with self._lock:
                    self._ensure_operational()
                    missing_initialization = set(self.config.active_sides) - self._policy_initialized_sides
                    if missing_initialization:
                        raise HardwareIOError(
                            "policy masters were not explicitly initialized: {}".format(
                                ", ".join(sorted(missing_initialization))
                            )
                        )
            self.validate_ready(
                require_policy_target=intent.source == "policy",
                require_reset_target=intent.source == "reset",
            )
            with self._lock:
                self._ensure_operational()
                if intent.source in ("policy", "reset") and self._standby_sides:
                    raise HardwareIOError(f"{intent.source} JointCtrl requested after master standby")
                if intent.source in ("policy", "reset"):
                    for side in self.config.active_sides:
                        feedback = self._latest_master[side]
                        diagnostics = self._latest_diagnostics[side]
                        if feedback.ctrl_mode != 0x01 or not all(diagnostics.motor_enabled):
                            raise HardwareIOError(
                                f"{side} {intent.source} master must remain ctrl_mode=1 with all six joints enabled"
                            )
                    if intent.source == "policy":
                        if self._latest_policy_action != action:
                            raise HardwareIOError("policy servo intent does not match the latest sequenced ROS source")
                        if self._latest_policy_source_sequence is None or self._latest_policy_source_session is None:
                            raise HardwareIOError("policy servo intent is missing its source session/sequence")
                    else:
                        descriptor = self._latest_reset_descriptor
                        if self._latest_reset_action != action or descriptor is None:
                            raise HardwareIOError("reset servo intent does not match the latest sequenced ROS source")
                        reset_identity = (
                            intent.reset_source_session,
                            intent.reset_transaction_id,
                            intent.reset_source_sequence,
                            intent.reset_attempt_number,
                            intent.reset_config_id,
                            intent.reset_config_hash,
                            intent.reset_bridge_epoch,
                            intent.reset_final,
                        )
                        latest_identity = (
                            descriptor.reset_source_session,
                            descriptor.reset_transaction_id,
                            self._latest_reset_source_sequence,
                            descriptor.attempt_number,
                            descriptor.reset_config_id,
                            descriptor.reset_config_hash,
                            descriptor.bridge_epoch,
                            descriptor.final,
                        )
                        if reset_identity != latest_identity:
                            raise HardwareIOError("reset servo intent token does not match the latest ROS source")
                    if not self._startup_pair_gate_passed:
                        self._validate_pair_separation(
                            self.config.startup_pair_max_delta_rad,
                            phase="startup",
                        )
                        self._startup_pair_gate_passed = True
                    # SDK return ACKs do not prove physical motion.  Check the
                    # newest actual master/puppet feedback on every POLICY
                    # cycle so a blocked or unpowered arm cannot diverge
                    # indefinitely before a future human takeover.
                    self._validate_pair_separation(
                        self.config.runtime_pair_max_delta_rad,
                        phase="runtime",
                    )

                # The repository-owned supervised drivers consume both
                # topics.  One bridge session/sequence is shared by the pair.
                puppet_command_sequence = self._ros.publish_action(action)

                # In HUMAN/alignment/hold the masters are feedback devices.
                # POLICY/RESET drive the active master arm and gripper from the
                # same left-first 7-D target used by its physical puppet.
                if intent.source in ("policy", "reset"):
                    for side in self.config.active_sides:
                        offset = 0 if side == "left" else 7
                        self._masters[side].command_policy_action(
                            action[offset : offset + 6],
                            action[offset + 6],
                        )

                acknowledgements = self._ros.wait_for_command_acks(puppet_command_sequence)
                self._last_apply_metadata = {
                    "source": intent.source,
                    "bridge_session_id": self.bridge_session_id,
                    "puppet_command_session_id": self.puppet_command_session_id,
                    "bridge_command_sequence": puppet_command_sequence,
                    "driver_boot_ids": {side: acknowledgements[side].driver_boot_id for side in SIDE_ORDER},
                    "driver_ack_receipt_monotonic": {
                        side: acknowledgements[side].receipt_timestamp for side in SIDE_ORDER
                    },
                    "active_master_sides": (
                        list(self.config.active_sides) if intent.source in ("policy", "reset") else []
                    ),
                    "master_jointctrl_returned": intent.source in ("policy", "reset"),
                    "ack_semantics": (
                        "active_master_and_both_puppet_sdk_writes_returned_without_exception_not_physical_settle"
                        if intent.source in ("policy", "reset")
                        else (
                            "both_puppet_sdk_writes_returned_without_exception_"
                            "no_master_position_write_not_physical_settle"
                        )
                    ),
                }
                if intent.source == "policy":
                    policy_identity = (
                        self._latest_policy_source_session,
                        self._latest_policy_source_sequence,
                    )
                    if self._last_policy_applied != policy_identity:
                        metadata = self._ros.publish_policy_applied(
                            policy_source_session=self._latest_policy_source_session,
                            policy_source_sequence=self._latest_policy_source_sequence,
                            puppet_command_sequence=puppet_command_sequence,
                            applied_action=action,
                            acknowledgements=acknowledgements,
                            active_master_sides=self.config.active_sides,
                        )
                        self._last_policy_applied = policy_identity
                        self._last_policy_applied_metadata = metadata
                elif intent.source == "reset":
                    assert self._latest_reset_descriptor is not None
                    self._last_reset_applied_metadata = self._ros.publish_reset_applied(
                        descriptor=self._latest_reset_descriptor,
                        reset_source_sequence=self._latest_reset_source_sequence,
                        action=action,
                        hardware_apply=self._last_apply_metadata,
                    )
        except Exception as exc:
            self.fail_closed(f"servo apply failed: {exc}")
            if isinstance(exc, HardwareIOError):
                raise
            raise HardwareIOError(f"servo apply failed: {exc}") from exc

    def fail_closed(self, reason: str = "") -> None:
        """Stop ROS output and put every opened master in standby, once."""

        with self._lock:
            if self._closed or self._failed:
                return
            self._failed = True
            self._last_fault = str(reason).strip() or "hardware backend failed closed"
            for side, master in self._masters.items():
                try:
                    master.standby()
                    self._standby_sides.add(side)
                except Exception as exc:
                    self._last_fault += f"; {side} standby error: {exc}"

    def close(self) -> None:
        """Idempotently fail closed, unregister ROS, and disconnect every SDK."""

        with self._lock:
            if self._closed:
                return
            self.fail_closed("hardware backend closed")
            self._ros.close()
            for master in self._masters.values():
                master.close()
            self._closed = True

    def _validate_feedback(
        self,
        side: str,
        kind: str,
        feedback: Optional[Any],
        now: float,
    ) -> None:
        if feedback is None:
            raise HardwareIOError(f"{side} {kind} feedback is missing")
        if not feedback.healthy or feedback.fault:
            raise HardwareIOError("{} {} feedback reports fault: {}".format(side, kind, feedback.fault or "unhealthy"))
        age = now - feedback.timestamp
        if age < -1e-6:
            raise HardwareIOError(f"{side} {kind} feedback timestamp is in the future")
        if age > self.config.feedback_timeout_seconds:
            raise HardwareIOError(f"{side} {kind} feedback is stale ({age:.3f}s)")
        if feedback.feedback_rate_hz <= self.config.minimum_feedback_hz:
            raise HardwareIOError(
                f"{side} {kind} feedback rate {feedback.feedback_rate_hz:.1f} Hz is not > "
                f"{self.config.minimum_feedback_hz:.1f} Hz"
            )

    def _validate_master_diagnostics(self, side: str, now: float) -> None:
        diagnostics = self._latest_diagnostics.get(side)
        if diagnostics is None:
            raise HardwareIOError(f"{side} master diagnostics are missing")
        for name in ("status", "low_speed"):
            receipt = diagnostics.source_receipts.get(name)
            rate = diagnostics.source_rates_hz.get(name)
            if receipt is None or rate is None:
                raise HardwareIOError(f"{side} master {name} diagnostics are incomplete")
            age = now - receipt
            if age < -1e-6 or age > self.config.diagnostic_timeout_seconds:
                raise HardwareIOError(f"{side} master {name} diagnostics are stale ({age:.3f}s)")
            if rate <= self.config.minimum_diagnostic_hz:
                raise HardwareIOError(
                    f"{side} master {name} rate {rate:.1f} Hz is not > {self.config.minimum_diagnostic_hz:.1f} Hz"
                )

    def _validate_pair_separation(self, limit: float, *, phase: str) -> None:
        """Reject POLICY before writes when actual active pairs diverge."""

        for side in self.config.active_sides:
            master = self._latest_master.get(side)
            puppet = self._latest_puppet.get(side)
            if master is None or puppet is None:
                raise HardwareIOError(f"{side} {phase} pair feedback is missing")
            deltas = tuple(abs(master.joints_rad[index] - puppet.joints_rad[index]) for index in range(6))
            if any(delta > limit for delta in deltas):
                degrees = tuple(math.degrees(delta) for delta in deltas)
                raise HardwareIOError(
                    f"{side} master/puppet {phase} separation exceeds {math.degrees(limit):.1f} deg/joint: "
                    + ", ".join(f"J{index + 1}={value:.1f}deg" for index, value in enumerate(degrees))
                )

    def _ensure_operational(self) -> None:
        if self._closed:
            raise HardwareIOError("hardware backend is closed")
        if self._failed:
            raise HardwareIOError(f"hardware backend is fail-closed: {self._last_fault}")


def _master_diagnostics(
    arm_status: int,
    err_code: int,
    low_speed_wrapper: Any,
    gripper_state: Any,
    *,
    source_timestamps: Mapping[str, float],
    source_receipts: Mapping[str, float],
    source_rates_hz: Mapping[str, float],
) -> MasterDiagnostics:
    motor_enabled = []
    motor_faults = []
    fault_parts = []
    for index in range(1, 7):
        motor = getattr(low_speed_wrapper, f"motor_{index}")
        foc_status = motor.foc_status
        motor_enabled.append(bool(foc_status.driver_enable_status))
        faults = tuple(name for name in _DRIVER_FAULT_FIELDS if bool(getattr(foc_status, name, False)))
        motor_faults.append(faults)
        if faults:
            fault_parts.append("motor{}:{}".format(index, ",".join(faults)))

    gripper_status = gripper_state.foc_status
    gripper_enabled = bool(gripper_status.driver_enable_status)
    gripper_faults = tuple(name for name in _GRIPPER_FAULT_FIELDS if bool(getattr(gripper_status, name, False)))
    if gripper_faults:
        fault_parts.append("gripper:{}".format(",".join(gripper_faults)))
    if arm_status not in _SAFE_ARM_STATUS:
        fault_parts.append(f"arm_status=0x{arm_status:02X}")
    if err_code:
        fault_parts.append(f"err_code=0x{err_code:04X}")
    return MasterDiagnostics(
        arm_status=arm_status,
        err_code=err_code,
        motor_enabled=tuple(motor_enabled),
        motor_faults=tuple(motor_faults),
        gripper_enabled=gripper_enabled,
        gripper_faults=gripper_faults,
        fault="; ".join(fault_parts),
        source_timestamps=dict(source_timestamps),
        source_receipts=dict(source_receipts),
        source_rates_hz=dict(source_rates_hz),
    )


def _validate_side(side: str) -> None:
    if side not in SIDE_ORDER:
        raise ValueError("side must be 'left' or 'right'")


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite")
    return converted


def _positive_float(value: Any, name: str) -> float:
    converted = _finite_float(value, name)
    if converted <= 0:
        raise ValueError(f"{name} must be positive")
    return converted


def _clock_value(value: Any) -> float:
    converted = _finite_float(value, "monotonic clock")
    if converted < 0:
        raise HardwareIOError("monotonic clock must be non-negative")
    return converted


def _validate_joints(values: Sequence[float], name: str) -> Tuple[float, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or len(values) != JOINTS_PER_ARM:
        raise ValueError(f"{name} must contain exactly 6 values")
    converted = tuple(_finite_float(value, name) for value in values)
    if any(abs(value) > JOINT_LIMIT_RAD for value in converted):
        raise ValueError(f"{name} must be radians within [-2*pi, 2*pi]")
    return converted


def _validate_gripper_command(value: float, name: str) -> float:
    converted = _finite_float(value, name)
    if not 0.0 <= converted <= GRIPPER_COMMAND_MAX_M + GRIPPER_COMMAND_FLOAT32_TOLERANCE_M:
        raise ValueError(f"{name} must be metres within [0, 0.1]")
    return min(converted, GRIPPER_COMMAND_MAX_M)


def _validate_arm_values(values: Sequence[float], name: str, *, command: bool) -> Tuple[float, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or len(values) != ARM_ACTION_DIM:
        raise ValueError(f"{name} must contain exactly 7 values")
    converted = [_finite_float(value, name) for value in values]
    _validate_joints(converted[:6], name)
    if command:
        converted[6] = _validate_gripper_command(converted[6], name)
    elif not 0.0 <= converted[6] <= GRIPPER_FEEDBACK_MAX_M:
        raise ValueError(f"{name} gripper must be within [0, 0.12] metres")
    return tuple(converted)


def _wrapper_rate(wrapper: Any) -> float:
    rate = _finite_float(wrapper.Hz, "SDK feedback rate")
    if rate < 0:
        raise ValueError("SDK feedback rate must be non-negative")
    return rate


def _message_header_seconds(message: Any) -> Optional[float]:
    header = getattr(message, "header", None)
    stamp = getattr(header, "stamp", None)
    if stamp is None:
        return None
    if hasattr(stamp, "to_sec"):
        value = stamp.to_sec()
    elif hasattr(stamp, "secs") and hasattr(stamp, "nsecs"):
        value = float(stamp.secs) + float(stamp.nsecs) / 1_000_000_000.0
    elif isinstance(stamp, (int, float)) and not isinstance(stamp, bool):
        value = stamp
    else:
        return None
    converted = _finite_float(value, "ROS header timestamp")
    # A zero ROS stamp conventionally means "unstamped".
    return converted if converted > 0 else None


def _headers_synchronised(
    left: Optional[float],
    right: Optional[float],
    maximum_skew: float,
) -> bool:
    if left is None or right is None:
        return True
    return abs(left - right) <= maximum_skew


def _uint32_sequence(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= UINT32_MAX:
        raise HardwareIOError(f"{name} must be an integer in [1, 2^32-1]")
    return value


def _policy_session_id(value: Any) -> str:
    if not isinstance(value, str):
        raise HardwareIOError("policy header.frame_id must carry a source session")
    session = value.strip()
    prefix = "tailrl_policy_source:"
    if not session.startswith(prefix) or len(session) <= len(prefix) or len(session) > 160:
        raise HardwareIOError("policy header.frame_id must use tailrl_policy_source:<session>")
    if any(
        character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789:_-." for character in session
    ):
        raise HardwareIOError("policy source session contains unsafe characters")
    return session


def _bounded_identifier(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise HardwareIOError(f"{name} must be a string")
    normalized = value.strip()
    if not normalized or len(normalized) > 256:
        raise HardwareIOError(f"{name} must be a non-empty bounded string")
    if any(ord(character) < 0x21 or ord(character) > 0x7E for character in normalized):
        raise HardwareIOError(f"{name} contains unsafe characters")
    return normalized


def _parse_reset_descriptor(value: Any) -> _ResetDescriptor:
    if not isinstance(value, str):
        raise HardwareIOError("reset header.frame_id must contain a JSON descriptor")
    try:
        payload = json.loads(value)
    except (TypeError, ValueError) as exc:
        raise HardwareIOError("reset header.frame_id is not valid JSON") from exc
    required = {
        "schema_version",
        "reset_source_session",
        "reset_transaction_id",
        "attempt_number",
        "reset_config_id",
        "reset_config_hash",
        "bridge_epoch",
        "final",
    }
    if not isinstance(payload, Mapping) or set(payload) != required:
        raise HardwareIOError("reset header descriptor schema mismatch")
    if payload.get("schema_version") != "tailrl_reset_target_v1":
        raise HardwareIOError("reset target schema version mismatch")
    attempt = payload.get("attempt_number")
    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt <= 0:
        raise HardwareIOError("reset target attempt_number must be positive")
    config_hash = payload.get("reset_config_hash")
    if (
        not isinstance(config_hash, str)
        or len(config_hash) != 64
        or any(character not in "0123456789abcdef" for character in config_hash)
    ):
        raise HardwareIOError("reset target reset_config_hash must be lowercase SHA-256 hex")
    epoch = payload.get("bridge_epoch")
    if (
        not isinstance(epoch, str)
        or len(epoch) != 32
        or any(character not in "0123456789abcdef" for character in epoch)
    ):
        raise HardwareIOError("reset target bridge_epoch must be lowercase 32-character hex")
    final = payload.get("final")
    if not isinstance(final, bool):
        raise HardwareIOError("reset target final must be bool")
    return _ResetDescriptor(
        reset_source_session=_bounded_identifier(payload.get("reset_source_session"), "reset_source_session"),
        reset_transaction_id=_bounded_identifier(payload.get("reset_transaction_id"), "reset_transaction_id"),
        attempt_number=attempt,
        reset_config_id=_bounded_identifier(payload.get("reset_config_id"), "reset_config_id"),
        reset_config_hash=config_hash,
        bridge_epoch=epoch,
        final=final,
    )


def _parse_puppet_health(payload: Any, *, side: str, receipt: float) -> _PuppetHealthSample:
    if not isinstance(payload, Mapping):
        raise HardwareIOError("health payload must be a JSON object")
    required = {
        "schema_version",
        "boot_id",
        "side",
        "state",
        "healthy",
        "fault",
        "watchdog_holding",
        "source_timestamps",
        "source_rates_hz",
        "ctrl_mode",
        "teach_status",
        "arm_status",
        "err_code",
        "motor_enabled",
        "motor_can_ids",
        "motor_faults",
        "gripper_enabled",
        "gripper_faults",
        "last_command_sequence",
        "last_applied_sequence",
        "command_session_id",
        "ack_semantics",
    }
    if set(payload) != required:
        raise HardwareIOError("health payload schema keys do not match")
    if payload.get("schema_version") != PUPPET_HEALTH_SCHEMA or payload.get("side") != side:
        raise HardwareIOError("health schema or side mismatch")
    boot_id = payload.get("boot_id")
    if (
        not isinstance(boot_id, str)
        or len(boot_id) != 32
        or any(character not in "0123456789abcdef" for character in boot_id)
    ):
        raise HardwareIOError("health boot_id must be 32 lowercase hex characters")
    healthy = payload.get("healthy")
    fault = payload.get("fault")
    if not isinstance(healthy, bool) or not isinstance(fault, str):
        raise HardwareIOError("health healthy/fault fields are invalid")
    ctrl_mode = payload.get("ctrl_mode")
    if isinstance(ctrl_mode, bool) or not isinstance(ctrl_mode, int):
        raise HardwareIOError("health ctrl_mode must be an integer")
    motor_enabled_raw = payload.get("motor_enabled")
    if (
        not isinstance(motor_enabled_raw, list)
        or len(motor_enabled_raw) != JOINTS_PER_ARM
        or any(not isinstance(value, bool) for value in motor_enabled_raw)
    ):
        raise HardwareIOError("health motor_enabled must contain six booleans")
    gripper_enabled = payload.get("gripper_enabled")
    if not isinstance(gripper_enabled, bool):
        raise HardwareIOError("health gripper_enabled must be bool")
    rates_raw = payload.get("source_rates_hz")
    if not isinstance(rates_raw, Mapping) or set(rates_raw) != {"joint", "gripper", "status", "low_speed"}:
        raise HardwareIOError("health source_rates_hz schema mismatch")
    rates = {name: _nonnegative_rate(value, f"health {name} rate") for name, value in rates_raw.items()}
    command_session_id = payload.get("command_session_id")
    if not isinstance(command_session_id, str):
        raise HardwareIOError("health command_session_id must be a string")
    watchdog_holding = payload.get("watchdog_holding")
    if not isinstance(watchdog_holding, bool):
        raise HardwareIOError("health watchdog_holding must be bool")
    last_command_sequence = payload.get("last_command_sequence")
    last_applied_sequence = payload.get("last_applied_sequence")
    if (
        isinstance(last_command_sequence, bool)
        or not isinstance(last_command_sequence, int)
        or last_command_sequence < 0
        or isinstance(last_applied_sequence, bool)
        or not isinstance(last_applied_sequence, int)
        or not 0 <= last_applied_sequence <= last_command_sequence
    ):
        raise HardwareIOError("health command/application watermarks are invalid")
    return _PuppetHealthSample(
        receipt_timestamp=receipt,
        boot_id=boot_id,
        command_session_id=command_session_id,
        watchdog_holding=watchdog_holding,
        last_command_sequence=last_command_sequence,
        last_applied_sequence=last_applied_sequence,
        healthy=healthy,
        fault=fault,
        ctrl_mode=ctrl_mode,
        motor_enabled=tuple(motor_enabled_raw),
        gripper_enabled=gripper_enabled,
        source_rates_hz=rates,
    )


def _parse_puppet_ack(payload: Any, *, receipt: float) -> _AckSample:
    if not isinstance(payload, Mapping):
        raise HardwareIOError("ACK payload must be a JSON object")
    required = {
        "schema_version",
        "driver_boot_id",
        "command_session_id",
        "sequence",
        "ack_semantics",
    }
    if set(payload) != required or payload.get("schema_version") != "tailrl_piper_puppet_ack_v1":
        raise HardwareIOError("ACK payload schema mismatch")
    if payload.get("ack_semantics") != "piper_sdk_write_returned_without_exception_not_physical_settle":
        raise HardwareIOError("ACK semantics mismatch")
    boot_id = payload.get("driver_boot_id")
    if (
        not isinstance(boot_id, str)
        or len(boot_id) != 32
        or any(character not in "0123456789abcdef" for character in boot_id)
    ):
        raise HardwareIOError("ACK driver_boot_id is invalid")
    session = payload.get("command_session_id")
    if not isinstance(session, str) or not session.startswith("tailrl_bridge_command:"):
        raise HardwareIOError("ACK command_session_id is invalid")
    return _AckSample(
        receipt_timestamp=receipt,
        driver_boot_id=boot_id,
        command_session_id=session,
        sequence=_uint32_sequence(payload.get("sequence"), "ACK sequence"),
    )


def _nonnegative_rate(value: Any, name: str) -> float:
    converted = _finite_float(value, name)
    if converted < 0:
        raise HardwareIOError(f"{name} must be non-negative")
    return converted


def _ros_is_initialized(ros: Any) -> bool:
    core = getattr(ros, "core", None)
    checker = getattr(core, "is_initialized", None)
    return bool(checker()) if callable(checker) else False


__all__ = [
    "ARM_ACTION_DIM",
    "GRIPPER_COMMAND_MAX_M",
    "GRIPPER_FEEDBACK_MAX_M",
    "SERVO_RATE_HZ",
    "HardwareBackend",
    "HardwareBackendProtocol",
    "HardwareConfig",
    "HardwareIOError",
    "HardwareSnapshot",
    "MasterDiagnostics",
    "MasterSample",
    "PiperMasterArm",
    "RosBindings",
    "RosPuppetIO",
    "metres_to_micrometres",
    "micrometres_to_metres",
    "millidegrees_to_radians",
    "radians_to_millidegrees",
    "validate_action14",
]
