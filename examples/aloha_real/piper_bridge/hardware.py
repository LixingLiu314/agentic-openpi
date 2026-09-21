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

Each legacy puppet command topic must have exactly one consumer: the ordinary
``piper_start_slave_node.py`` MoveJ node in position/velocity mode (0x00).
Never run ``start_ms_piper.launch`` / MIT mode (0xAD) beside this bridge.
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
import math
import threading
import time
from typing import Any, Callable, Deque, Dict, Mapping, Optional, Protocol, Sequence, Tuple, runtime_checkable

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
    puppet_feedback_left: str = "/puppet/joint_left"
    puppet_feedback_right: str = "/puppet/joint_right"
    puppet_command_left: str = "/master/joint_left"
    puppet_command_right: str = "/master/joint_right"
    puppet_slave_node_prefix_left: str = "piper_slave_left"
    puppet_slave_node_prefix_right: str = "piper_slave_right"
    speed_percent: int = 100
    servo_rate_hz: float = SERVO_RATE_HZ
    minimum_feedback_hz: float = 60.0
    feedback_timeout_seconds: float = 0.1
    # A cached action chunk updates this target at 30 Hz, but every new VLA
    # inference creates an intentional gap.  Keep repeating the last validated
    # target during that gap; a 100 ms watchdog would fail closed at every
    # chunk boundary on a real model.  Client disconnect and feedback
    # watchdogs remain independently active at the 100 Hz bridge rate.
    policy_timeout_seconds: float = 5.0
    policy_pair_max_skew_seconds: float = 0.03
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
            self.puppet_feedback_left,
            self.puppet_feedback_right,
            self.puppet_command_left,
            self.puppet_command_right,
        )
        if any(not isinstance(topic, str) or not topic.strip() for topic in topic_names):
            raise ValueError("all ROS topics must be non-empty strings")
        if len(set(topic_names)) != len(topic_names):
            raise ValueError("policy, feedback, and command topics must all be distinct")
        for side in SIDE_ORDER:
            prefix = getattr(self, f"puppet_slave_node_prefix_{side}")
            if not isinstance(prefix, str) or not prefix.strip() or "/" in prefix:
                raise ValueError(f"puppet_slave_node_prefix_{side} must be a non-empty ROS basename prefix")

        if isinstance(self.speed_percent, bool) or not isinstance(self.speed_percent, int):
            raise ValueError("speed_percent must be an integer")
        if not 1 <= self.speed_percent <= 100:
            raise ValueError("speed_percent must be in [1, 100]")
        if not math.isclose(float(self.servo_rate_hz), SERVO_RATE_HZ, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("the Piper hardware contract requires exactly 100 Hz")
        if not math.isfinite(float(self.minimum_feedback_hz)) or self.minimum_feedback_hz < 60.0:
            raise ValueError("minimum_feedback_hz must be finite and at least 60")
        for name in (
            "feedback_timeout_seconds",
            "policy_timeout_seconds",
            "policy_pair_max_skew_seconds",
            "topic_graph_check_period_seconds",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not isinstance(self.ros_node_name, str) or not self.ros_node_name.strip():
            raise ValueError("ros_node_name must be a non-empty string")
        if not isinstance(self.init_ros_node, bool):
            raise ValueError("init_ros_node must be bool")

    def topic(self, family: str, side: str) -> str:
        _validate_side(side)
        if family not in ("policy_target", "puppet_feedback", "puppet_command"):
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
    master_feedback: Mapping[str, MasterFeedback]
    puppet_feedback: Mapping[str, PuppetFeedback]
    master_diagnostics: Mapping[str, MasterDiagnostics]


@runtime_checkable
class HardwareBackendProtocol(Protocol):
    """Interface consumed by the standalone JSON/TCP service."""

    def refresh(self) -> HardwareSnapshot: ...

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
    ) -> None:
        _validate_side(side)
        self.side = side
        self.can_name = can_name
        self._speed_percent = speed_percent
        self._clock = clock
        self._lock = threading.RLock()
        self._last_source_timestamp: Dict[str, float] = {}
        self._local_receipt: Dict[str, float] = {}
        self._standby = False
        self._policy_control_initialized = False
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
                rates = tuple(_wrapper_rate(wrapper) for wrapper in wrappers.values())
                feedback_rate_hz = min(rates)
                diagnostics = _master_diagnostics(
                    arm_status_code,
                    err_code,
                    low_speed_wrapper,
                    gripper_state,
                )
            except (AttributeError, TypeError, ValueError) as exc:
                raise HardwareIOError(f"{self.side} master SDK feedback has an invalid schema: {exc}") from exc

            local_timestamp = min(self._local_receipt[name] for name in wrappers)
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

    def command_policy_joints(self, joints_rad: Sequence[float]) -> None:
        """Send MoveJ position mode and six joints; never command the gripper."""

        raw_joints = radians_to_millidegrees(joints_rad)
        with self._lock:
            self._ensure_open()
            if self._standby:
                raise HardwareIOError(f"{self.side} master is in standby; JointCtrl is blocked")
            if not self._policy_control_initialized:
                raise HardwareIOError(f"{self.side} master policy control was not explicitly initialized")
            self._send_policy_joints(raw_joints)

    def _send_policy_joints(self, raw_joints: Sequence[int]) -> None:
        try:
            self._sdk.MotionCtrl_2(0x01, 0x01, self._speed_percent, 0x00)
            self._sdk.JointCtrl(*raw_joints)
        except Exception as exc:
            raise HardwareIOError(f"{self.side} master policy command failed: {exc}") from exc

    def initialize_policy_control(
        self,
        timeout_seconds: float,
        *,
        minimum_feedback_hz: float = 60.0,
        feedback_timeout_seconds: float = 0.1,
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
        feedback_timeout = _positive_float(feedback_timeout_seconds, "feedback timeout")
        if minimum_rate < 60.0:
            raise ValueError("minimum feedback rate must be at least 60 Hz")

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
                feedback_timeout=feedback_timeout,
            )
            # Revalidate the exact sample whose pose will be latched.  No SDK
            # control method may run before all of these checks pass.
            self._validate_initialization_safety(initial, partial_state="is only partially enabled")
            self._validate_initialization_sample(
                initial,
                minimum_rate=minimum_rate,
                feedback_timeout=feedback_timeout,
            )
            enabled = initial.diagnostics.motor_enabled

            latched_joints = initial.feedback.joints_rad
            raw_latched_joints = radians_to_millidegrees(latched_joints)
            initial_receipt = initial.feedback.timestamp
            self._send_policy_joints(raw_latched_joints)
            if not all(enabled):
                try:
                    self._sdk.EnableArm(7)
                except Exception as exc:
                    raise HardwareIOError(f"{self.side} master EnableArm(7) failed: {exc}") from exc
                # Repeat exactly the latched target after the enable frame.
                self._send_policy_joints(raw_latched_joints)

            while True:
                now = _clock_value(self._clock())
                if now >= deadline:
                    raise HardwareIOError(f"{self.side} master policy initialization timed out")
                sleep(min(poll_interval, deadline - now))
                sample = self.read_feedback()
                if sample is None or sample.feedback.timestamp <= initial_receipt:
                    continue
                self._validate_initialization_safety(sample, partial_state="became partially enabled")
                self._validate_initialization_sample(
                    sample,
                    minimum_rate=minimum_rate,
                    feedback_timeout=feedback_timeout,
                )
                enabled = sample.diagnostics.motor_enabled
                if all(enabled) and sample.feedback.ctrl_mode == 0x01:
                    self._policy_control_initialized = True
                    return sample

    def _wait_for_ready_initialization_sample(
        self,
        deadline: float,
        poll_interval: float,
        sleep: Callable[[float], None],
        *,
        minimum_rate: float,
        feedback_timeout: float,
    ) -> MasterSample:
        first_complete_receipt: Optional[float] = None
        last_wait_reason = "complete feedback was unavailable"
        while True:
            sample = self.read_feedback()
            if sample is not None:
                self._validate_initialization_safety(sample, partial_state="is only partially enabled")
                if first_complete_receipt is None:
                    # The SDK may expose a complete but cached snapshot as soon
                    # as the port opens.  Observe one subsequent update from
                    # every source before trusting its pose or reported FPS.
                    first_complete_receipt = sample.feedback.timestamp
                    last_wait_reason = "feedback did not update after the initial SDK snapshot"
                elif sample.feedback.timestamp <= first_complete_receipt:
                    last_wait_reason = "feedback did not update after the initial SDK snapshot"
                else:
                    now = _clock_value(self._clock())
                    age = now - sample.feedback.timestamp
                    if age < -1e-6:
                        raise HardwareIOError(f"{self.side} master initialization feedback timestamp is in the future")
                    if age > feedback_timeout:
                        last_wait_reason = "updated feedback was stale"
                    elif sample.feedback.feedback_rate_hz <= minimum_rate:
                        last_wait_reason = (
                            f"feedback rate did not become > {minimum_rate:.1f} Hz "
                            f"(last {sample.feedback.feedback_rate_hz:.1f} Hz)"
                        )
                    else:
                        return sample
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
        feedback_timeout: float,
    ) -> None:
        now = _clock_value(self._clock())
        age = now - sample.feedback.timestamp
        if age < -1e-6 or age > feedback_timeout:
            raise HardwareIOError(f"{self.side} master initialization feedback is stale")
        if sample.feedback.feedback_rate_hz <= minimum_rate:
            raise HardwareIOError(f"{self.side} master initialization feedback rate is not > {minimum_rate:.1f} Hz")

    def standby(self) -> None:
        """Enter standby once and block every later JointCtrl call."""

        with self._lock:
            if self._closed or self._standby:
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
    feedback_rate_hz: float


@dataclass(frozen=True)
class _RosSnapshot:
    policy_action: Optional[Tuple[float, ...]]
    policy_action_timestamp: Optional[float]
    puppet_feedback: Mapping[str, PuppetFeedback]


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
    """ROS subscribers/publishers for policy targets and ordinary slave nodes."""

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
        self._policy_samples: Dict[str, _RosArmSample] = {}
        self._consumed_policy_sequence: Dict[str, int] = dict.fromkeys(SIDE_ORDER, 0)
        self._puppet_samples: Dict[str, _RosArmSample] = {}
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
            for side in SIDE_ORDER:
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

    def snapshot(self) -> _RosSnapshot:
        with self._lock:
            self._ensure_healthy()
            policy_action = None
            policy_timestamp = None
            if all(side in self._policy_samples for side in SIDE_ORDER):
                left = self._policy_samples["left"]
                right = self._policy_samples["right"]
                both_new = all(
                    self._policy_samples[side].sequence > self._consumed_policy_sequence[side] for side in SIDE_ORDER
                )
                receipt_skew = abs(left.receipt_timestamp - right.receipt_timestamp)
                headers_synchronised = _headers_synchronised(
                    left.header_timestamp,
                    right.header_timestamp,
                    self._config.policy_pair_max_skew_seconds,
                )
                if both_new and receipt_skew <= self._config.policy_pair_max_skew_seconds and headers_synchronised:
                    policy_action = left.values + right.values
                    policy_timestamp = min(left.receipt_timestamp, right.receipt_timestamp)
                    for side in SIDE_ORDER:
                        self._consumed_policy_sequence[side] = self._policy_samples[side].sequence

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
                puppet_feedback=puppet_feedback,
            )

    def publish_action(self, action: Sequence[float]) -> None:
        """Publish both 7-D halves every call, including identical actions."""

        converted = validate_action14(action)
        with self._lock:
            self._ensure_healthy()
            for side, values in (
                ("left", converted[:7]),
                ("right", converted[7:]),
            ):
                message = self._joint_state_type()
                message.name = [f"joint{index}" for index in range(7)]
                message.position = list(values)
                if hasattr(message, "header"):
                    message.header.stamp = self._ros.Time.now()
                self._publishers[side].publish(message)

    def validate_topic_graph(self) -> None:
        """Enforce exclusive bridge -> ordinary MoveJ slave topic ownership."""

        with self._lock:
            self._ensure_healthy()
            try:
                publishers = self._bindings.topic_publishers()
                subscribers = self._bindings.topic_subscribers()
                self_node = str(self._ros.get_name())
            except Exception as exc:
                raise HardwareIOError(f"failed to inspect ROS topic publishers: {exc}") from exc

            for side in SIDE_ORDER:
                command_topic = self._config.topic("puppet_command", side)
                other_publishers = tuple(
                    str(node) for node in publishers.get(command_topic, ()) if str(node) != self_node
                )
                if other_publishers:
                    raise HardwareIOError(
                        "legacy puppet command topic {} has competing publishers: {}".format(
                            command_topic,
                            ", ".join(other_publishers),
                        )
                    )
                command_subscribers = tuple(str(node) for node in subscribers.get(command_topic, ()))
                if len(command_subscribers) != 1:
                    shown_nodes = ", ".join(command_subscribers) if command_subscribers else "none"
                    raise HardwareIOError(
                        f"legacy puppet command topic {command_topic} must have exactly one ordinary "
                        "piper_start_slave_node.py MoveJ position/velocity (0x00) subscriber; "
                        f"do not run start_ms_piper.launch / MIT (0xAD); found {len(command_subscribers)}: {shown_nodes}"
                    )
                subscriber = command_subscribers[0]
                subscriber_basename = subscriber.rsplit("/", 1)[-1]
                expected_prefix = str(getattr(self._config, f"puppet_slave_node_prefix_{side}"))
                if not subscriber_basename.startswith(expected_prefix):
                    raise HardwareIOError(
                        f"legacy puppet command topic {command_topic} subscriber {subscriber!r} does not match "
                        f"ordinary slave node prefix {expected_prefix!r}; use piper_start_slave_node.py MoveJ "
                        "position/velocity (0x00), not start_ms_piper.launch / MIT (0xAD)"
                    )
                for family in ("policy_target", "puppet_feedback"):
                    input_topic = self._config.topic(family, side)
                    input_publishers = tuple(str(node) for node in publishers.get(input_topic, ()))
                    if self_node in input_publishers:
                        raise HardwareIOError(f"ROS publisher loop: bridge node publishes its own input {input_topic}")

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            for handle in tuple(self._subscribers) + tuple(self._publishers.values()):
                with suppress(Exception):
                    handle.unregister()
            self._closed = True

    def _make_policy_callback(self, side: str) -> Callable[[Any], None]:
        def callback(message: Any) -> None:
            try:
                values = _validate_arm_values(message.position, f"{side} policy target", command=True)
                receipt = _clock_value(self._clock())
                header_timestamp = _message_header_seconds(message)
                with self._lock:
                    self._sequence += 1
                    self._policy_samples[side] = _RosArmSample(
                        values=values,
                        receipt_timestamp=receipt,
                        header_timestamp=header_timestamp,
                        sequence=self._sequence,
                        feedback_rate_hz=0.0,
                    )
            except Exception as exc:
                with self._lock:
                    self._fault = f"invalid {side} policy target: {exc}"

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
                        feedback_rate_hz=rate,
                    )
            except Exception as exc:
                with self._lock:
                    self._fault = f"invalid {side} puppet feedback: {exc}"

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

    def refresh(self) -> HardwareSnapshot:
        """Poll master SDK caches and snapshot callback-owned ROS inputs."""

        with self._lock:
            self._ensure_operational()
            try:
                ros_snapshot = self._ros.snapshot()
                if ros_snapshot.policy_action is not None:
                    self._latest_policy_timestamp = ros_snapshot.policy_action_timestamp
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
                master_feedback=dict(self._latest_master),
                puppet_feedback=dict(self._latest_puppet),
                master_diagnostics=dict(self._latest_diagnostics),
            )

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
                        feedback_timeout_seconds=self.config.feedback_timeout_seconds,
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
                self._validate_feedback(side, "puppet", self._latest_puppet.get(side), current_time)
            if require_policy_target:
                if self._latest_policy_timestamp is None:
                    raise HardwareIOError("synchronised left/right policy target is missing")
                age = current_time - self._latest_policy_timestamp
                if age < -1e-6:
                    raise HardwareIOError("policy target receipt timestamp is in the future")
                if age > self.config.policy_timeout_seconds:
                    raise HardwareIOError(f"policy target is stale ({age:.3f}s)")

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
            if intent.source not in ("policy", "hold", "alignment", "human"):
                raise HardwareIOError(f"unsupported servo intent source {intent.source!r}")
            action = validate_action14(intent.action)
            if intent.source == "policy":
                with self._lock:
                    self._ensure_operational()
                    missing_initialization = set(self.config.active_sides) - self._policy_initialized_sides
                    if missing_initialization:
                        raise HardwareIOError(
                            "policy masters were not explicitly initialized: {}".format(
                                ", ".join(sorted(missing_initialization))
                            )
                        )
            self.validate_ready(require_policy_target=intent.source == "policy")
            with self._lock:
                self._ensure_operational()
                if intent.source == "policy" and self._standby_sides:
                    raise HardwareIOError("policy JointCtrl requested after master standby")
                if intent.source == "policy":
                    for side in self.config.active_sides:
                        feedback = self._latest_master[side]
                        diagnostics = self._latest_diagnostics[side]
                        if feedback.ctrl_mode != 0x01 or not all(diagnostics.motor_enabled):
                            raise HardwareIOError(
                                f"{side} policy master must remain ctrl_mode=1 with all six joints enabled"
                            )

                # The ordinary MoveJ slave nodes consume these two legacy
                # topics.  This backend is their sole publisher.
                self._ros.publish_action(action)

                # In HUMAN/alignment/hold the masters are feedback devices.
                # Only POLICY sends their six arm joints, and never GripperCtrl.
                if intent.source == "policy":
                    for side in self.config.active_sides:
                        offset = 0 if side == "left" else 7
                        self._masters[side].command_policy_joints(action[offset : offset + 6])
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
                except Exception as exc:  # noqa: PERF203 - every arm must be attempted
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
                f"{side} {kind} feedback rate {feedback.feedback_rate_hz:.1f} Hz is not > {self.config.minimum_feedback_hz:.1f} Hz"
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
