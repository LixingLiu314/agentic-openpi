"""
AgiLex Piper real-robot environment for openpi evaluation.

Drop-in replacement for examples/aloha_real/real_env.py targeting the
cobot_magic / Piper stack instead of Trossen/Interbotix VX300S.
Exposes the same make_real_env() factory and RealEnv-compatible interface
so that piper_env.py (and transitively piper_main.py) can use it unchanged.

ROS topics (cobot_magic defaults):
  cam_high         <- /camera_f/color/image_raw   (sensor_msgs/Image, rgb8)
  cam_left_wrist   <- /camera_l/color/image_raw
  cam_right_wrist  <- /camera_r/color/image_raw
  puppet_left_js   <- /puppet/joint_left    (sensor_msgs/JointState, 7-dim)
  puppet_right_js  <- /puppet/joint_right
  cmd_left         -> /master/joint_left    (sensor_msgs/JointState)
  cmd_right        -> /master/joint_right

14-dim state / action layout (matches pi05_aloha_banana training convention):
  [left_arm_joint(6 rad), left_gripper(1 m),
   right_arm_joint(6 rad), right_gripper(1 m)]

Piper arm values are radians. Gripper values are physical opening distances in
metres: the ROS driver converts between metres and the SDK's micrometre command.
The pi05_aloha_banana server pipeline (adapt_to_pi + AbsoluteActions transform)
returns absolute actions in this same robot-facing space.
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Mapping
import contextlib
from dataclasses import dataclass
import json
import math
import threading
import time
from typing import Any, ClassVar
import uuid

import dm_env
import numpy as np

# Reset trajectory control rate (Hz)
_RESET_HZ = 50
_RESET_DT = 1.0 / _RESET_HZ

# This legacy default is intentionally preserved for compatibility with existing
# policy metadata. Real deployments should pass the reset pose used to collect
# their dataset explicitly; it must contain exactly six joint angles in radians.
DEFAULT_RESET_POSITION: list[float] = [0.0, -1.5, 1.5, 0.0, 0.0, 0.0]

ACTION_DIM = 14
ARM_DOF = 6
SIDE_COMMAND_DIM = 7
LEFT_ARM_SLICE = slice(0, 6)
LEFT_GRIPPER_INDEX = 6
RIGHT_ARM_SLICE = slice(7, 13)
RIGHT_GRIPPER_INDEX = 13

# Piper_ros converts gripper metres to SDK micrometres and clamps the command to
# [0, 100_000] um. Some legacy demonstrations contain values up to 0.112 m;
# those exceed the physical command boundary and must be explicitly corrected
# upstream. This environment rejects them instead of silently relying on the
# driver's clamp, so the command recorded by TailRL matches the command contract.
PIPER_GRIPPER_MIN_M = 0.0
PIPER_GRIPPER_MAX_M = 0.1
LEGACY_DATA_GRIPPER_MAX_M = 0.112
# ``np.float32(0.1)`` is 0.10000000149... . Accept exactly that unavoidable
# wire/preprocessing quantisation, then canonicalise it back to mathematical
# 0.1 before publishing. Values such as 0.1001 remain invalid.
PIPER_GRIPPER_COMMAND_FLOAT32_TOLERANCE_M = float(np.float32(PIPER_GRIPPER_MAX_M)) - PIPER_GRIPPER_MAX_M
# Feedback is not a command: this rig has reported openings slightly above the
# driver's 0.1 m command clamp. Preserve those measured states for the policy,
# while retaining the validated takeover tool's 120 mm gross corruption guard.
PIPER_GRIPPER_FEEDBACK_MAX_M = 0.12
DEFAULT_GRIPPER_OPEN: float = PIPER_GRIPPER_MAX_M
DEFAULT_GRIPPER_CLOSE: float = PIPER_GRIPPER_MIN_M

# A generous sanity envelope, not a replacement for the Piper firmware's
# per-joint limits. It admits all normal Piper poses while rejecting values that
# are almost certainly degrees, corrupt data, or a transform-space action.
MAX_ABS_JOINT_RAD = 2.0 * math.pi

CAPTURE_TIMING_SCHEMA_VERSION = "piper_capture_timing_v1"
CAPTURE_BUNDLE_SEMANTICS = "latest_sample_bundle_not_hardware_synchronized"
POLICY_APPLIED_SCHEMA_VERSION = "tailrl_policy_applied_v2"
RESET_APPLIED_SCHEMA_VERSION = "tailrl_reset_applied_v1"
POLICY_SOURCE_PREFIX = "tailrl_policy_source:"
RESET_SOURCE_PREFIX = "tailrl_reset_source:"
DIRECT_COMMAND_PREFIX = "tailrl_bridge_command:direct_env_"
_CAPTURE_SOURCE_NAMES = (
    "cam_high",
    "cam_left_wrist",
    "cam_right_wrist",
    "puppet_left_js",
    "puppet_right_js",
)


@dataclass(frozen=True)
class _RosBindings:
    """ROS dependencies, injectable so contract tests do not require ROS."""

    api: Any
    bridge_factory: Callable[[], Any]
    image_type: type
    joint_state_type: type
    string_type: type


@dataclass(frozen=True)
class PolicyCommandToken:
    """Identity of one paired left/right policy publication."""

    source_session: str
    sequence: int
    publish_monotonic_seconds: float


@dataclass(frozen=True)
class PolicyAppliedReceipt:
    """Receipt of exact active-master plus dual-puppet SDK-write evidence."""

    token: PolicyCommandToken
    ack_receipt_monotonic_seconds: float
    bridge_payload: Mapping[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "piper_env_command_ack_v1",
            "source_session": self.token.source_session,
            "source_sequence": self.token.sequence,
            "publish_monotonic_seconds": self.token.publish_monotonic_seconds,
            "ack_receipt_monotonic_seconds": self.ack_receipt_monotonic_seconds,
            "ack_semantics": self.bridge_payload.get("ack_semantics", ""),
            "bridge": dict(self.bridge_payload),
        }


@dataclass(frozen=True)
class ResetStepIntent:
    """Pre-publication identity, observation, and action for one RESET point."""

    reset_source_session: str
    reset_transaction_id: str
    sequence: int
    action: np.ndarray
    observation: Mapping[str, Any]
    observation_timestamp: float
    input_conversion: Mapping[str, Any]
    scheduled_publish_monotonic_seconds: float
    final: bool


@dataclass(frozen=True)
class ResetAppliedReceipt:
    """Exact bridge/driver proof for one RESET point."""

    reset_source_session: str
    reset_transaction_id: str
    sequence: int
    publish_monotonic_seconds: float
    ack_receipt_monotonic_seconds: float
    bridge_payload: Mapping[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "piper_env_reset_ack_v1",
            "reset_source_session": self.reset_source_session,
            "reset_transaction_id": self.reset_transaction_id,
            "reset_source_sequence": self.sequence,
            "publish_monotonic_seconds": self.publish_monotonic_seconds,
            "ack_receipt_monotonic_seconds": self.ack_receipt_monotonic_seconds,
            "bridge": dict(self.bridge_payload),
        }


def _load_ros_bindings() -> _RosBindings:
    try:
        from cv_bridge import CvBridge
        import rospy
        from sensor_msgs.msg import Image
        from sensor_msgs.msg import JointState
        from std_msgs.msg import String
    except ModuleNotFoundError as exc:  # pragma: no cover - exercised on the robot host
        raise RuntimeError(
            "PiperRealEnv requires ROS Noetic Python packages. Source the ROS and Piper workspaces, "
            "or inject _ros_bindings in a pure-CPU test."
        ) from exc
    return _RosBindings(
        api=rospy,
        bridge_factory=CvBridge,
        image_type=Image,
        joint_state_type=JointState,
        string_type=String,
    )


def _as_finite_vector(value: Any, *, shape: tuple[int, ...], name: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric with shape {shape}") from exc
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def _validate_arm_vector(value: Any, *, name: str) -> np.ndarray:
    joints = _as_finite_vector(value, shape=(ARM_DOF,), name=name)
    if np.any(np.abs(joints) > MAX_ABS_JOINT_RAD):
        maximum = float(np.max(np.abs(joints)))
        raise ValueError(
            f"{name} joints must be radians within +/-{MAX_ABS_JOINT_RAD:.6f}; maximum absolute value is {maximum:.6f}"
        )
    return joints.astype(np.float32)


def _validate_gripper_value(value: Any, *, name: str) -> float:
    try:
        gripper = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric opening distance in metres") from exc
    if not math.isfinite(gripper):
        raise ValueError(f"{name} must be finite")
    if not PIPER_GRIPPER_MIN_M <= gripper <= (PIPER_GRIPPER_MAX_M + PIPER_GRIPPER_COMMAND_FLOAT32_TOLERANCE_M):
        raise ValueError(
            f"{name} must be a physical opening distance in metres within "
            f"[{PIPER_GRIPPER_MIN_M:.3f}, {PIPER_GRIPPER_MAX_M:.3f}], got {gripper}"
        )
    return min(gripper, PIPER_GRIPPER_MAX_M)


def _validate_side_command(value: Any, *, name: str) -> np.ndarray:
    side = _as_finite_vector(value, shape=(SIDE_COMMAND_DIM,), name=name)
    _validate_arm_vector(side[:ARM_DOF], name=f"{name} arm")
    side[ARM_DOF] = _validate_gripper_value(side[ARM_DOF], name=f"{name} gripper")
    return side


def _validate_side_feedback(value: Any, *, name: str) -> np.ndarray:
    side = _as_finite_vector(value, shape=(SIDE_COMMAND_DIM,), name=name)
    _validate_arm_vector(side[:ARM_DOF], name=f"{name} arm")
    gripper = float(side[ARM_DOF])
    if not PIPER_GRIPPER_MIN_M <= gripper <= PIPER_GRIPPER_FEEDBACK_MAX_M:
        raise ValueError(
            f"{name} gripper feedback must be in metres within "
            f"[{PIPER_GRIPPER_MIN_M:.3f}, {PIPER_GRIPPER_FEEDBACK_MAX_M:.3f}], got {gripper}"
        )
    return side.astype(np.float32)


def _header_stamp_seconds(message: Any) -> float | None:
    """Return a finite ROS header stamp in seconds, or ``None`` when absent.

    ROS 1 ``genpy.Time`` exposes ``to_sec()``, while the small fakes used by
    contract tests often expose either a number or ``secs``/``nsecs``.  Header
    time is audit evidence only: freshness always uses this process's monotonic
    receipt clock and therefore does not require RTC/NTP synchronisation.
    """

    header = getattr(message, "header", None)
    stamp = getattr(header, "stamp", None)
    if stamp is None:
        return None
    try:
        to_sec = getattr(stamp, "to_sec", None)
        if callable(to_sec):
            value = float(to_sec())
        elif hasattr(stamp, "secs"):
            value = float(stamp.secs) + float(getattr(stamp, "nsecs", 0)) * 1e-9
        else:
            value = float(stamp)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def validate_action14(action: Any) -> np.ndarray:
    """Validate and return one canonical float64 Piper command.

    Layout: ``[left J1..J6 rad, left gripper m, right J1..J6 rad,
    right gripper m]``. A float32 representation of exactly 0.1 m is
    canonicalised to 0.1; materially out-of-range commands are rejected.
    """

    command = _as_finite_vector(action, shape=(ACTION_DIM,), name="action")
    arm_values = np.concatenate((command[LEFT_ARM_SLICE], command[RIGHT_ARM_SLICE]))
    if np.any(np.abs(arm_values) > MAX_ABS_JOINT_RAD):
        maximum = float(np.max(np.abs(arm_values)))
        raise ValueError(
            f"action arm joints must be radians within +/-{MAX_ABS_JOINT_RAD:.6f}; "
            f"maximum absolute value is {maximum:.6f}"
        )
    for index, side in ((LEFT_GRIPPER_INDEX, "left"), (RIGHT_GRIPPER_INDEX, "right")):
        command[index] = _validate_gripper_value(command[index], name=f"action {side} gripper")
    return command


class PiperRealEnv:
    """
    Environment for AgiLex Piper bi-manual manipulation.

    Action space:
      [left_arm_joint(6 rad), left_gripper(1 m),
       right_arm_joint(6 rad), right_gripper(1 m)]
      — absolute, left-first targets in robot-facing units.

    Observation space:
      {"qpos":   np.ndarray (14,) float32  — same layout as action space
       "qvel":   np.ndarray (14,) float32  — zero-padded if driver omits velocity
       "images": {"cam_high":        (H, W, 3) uint8 RGB
                  "cam_left_wrist":  (H, W, 3) uint8 RGB
                  "cam_right_wrist": (H, W, 3) uint8 RGB}
       "capture_timing": strict-JSON monotonic receipt/header audit metadata}

    ``capture_timing`` describes a latest-sample bundle.  It is not a claim
    that the camera and joint messages were sampled synchronously in hardware.
    """

    def __init__(
        self,
        init_node: bool,  # noqa: FBT001 - retained for the established make_real_env API
        *,
        reset_position: list[float] | None = None,
        # ROS topic overrides
        img_front_topic: str = "/camera_f/color/image_raw",
        img_left_topic: str = "/camera_l/color/image_raw",
        img_right_topic: str = "/camera_r/color/image_raw",
        joint_left_topic: str = "/puppet/joint_left",
        joint_right_topic: str = "/puppet/joint_right",
        cmd_left_topic: str = "/master/joint_left",
        cmd_right_topic: str = "/master/joint_right",
        policy_applied_topic: str = "/tailrl/policy_applied",
        reset_target_left_topic: str = "/tailrl/reset_target_left",
        reset_target_right_topic: str = "/tailrl/reset_target_right",
        reset_applied_topic: str = "/tailrl/reset_applied",
        require_policy_applied_ack: bool = False,
        require_reset_applied_ack: bool = False,
        policy_apply_timeout_seconds: float = 0.25,
        reset_apply_timeout_seconds: float = 0.25,
        expected_active_master_sides: tuple[str, ...] = ("right",),
        gripper_open: float = DEFAULT_GRIPPER_OPEN,
        gripper_close: float = DEFAULT_GRIPPER_CLOSE,
        reset_move_time: float = 2.0,
        topic_wait_timeout: float = 120.0,
        ros_disable_signals: bool = False,
        dry_run: bool = False,
        _ros_bindings: _RosBindings | None = None,
        _monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        reset = DEFAULT_RESET_POSITION if reset_position is None else reset_position
        self._reset_position = _validate_arm_vector(reset, name="reset_position").tolist()
        self._gripper_open = _validate_gripper_value(gripper_open, name="gripper_open")
        self._gripper_close = _validate_gripper_value(gripper_close, name="gripper_close")
        if not math.isfinite(reset_move_time) or reset_move_time < 0:
            raise ValueError("reset_move_time must be finite and non-negative")
        if not math.isfinite(topic_wait_timeout) or topic_wait_timeout < 0:
            raise ValueError("topic_wait_timeout must be finite and non-negative")
        if not math.isfinite(policy_apply_timeout_seconds) or policy_apply_timeout_seconds <= 0:
            raise ValueError("policy_apply_timeout_seconds must be finite and positive")
        if not math.isfinite(reset_apply_timeout_seconds) or reset_apply_timeout_seconds <= 0:
            raise ValueError("reset_apply_timeout_seconds must be finite and positive")
        if not isinstance(policy_applied_topic, str) or not policy_applied_topic.startswith("/"):
            raise ValueError("policy_applied_topic must be an absolute ROS topic")
        reset_topics = (reset_target_left_topic, reset_target_right_topic, reset_applied_topic)
        if any(not isinstance(topic, str) or not topic.startswith("/") for topic in reset_topics):
            raise ValueError("reset topics must be absolute ROS topics")
        all_command_topics = (
            cmd_left_topic,
            cmd_right_topic,
            policy_applied_topic,
            *reset_topics,
        )
        if len(set(all_command_topics)) != len(all_command_topics):
            raise ValueError("policy/reset command and applied topics must be distinct")
        expected_sides = tuple(expected_active_master_sides)
        if (
            not expected_sides
            or len(expected_sides) != len(set(expected_sides))
            or any(side not in ("left", "right") for side in expected_sides)
        ):
            raise ValueError("expected_active_master_sides must contain unique left/right sides")
        expected_sides = tuple(side for side in ("left", "right") if side in expected_sides)
        self._reset_move_time = float(reset_move_time)
        self._dry_run = bool(dry_run)
        self._require_policy_applied_ack = bool(require_policy_applied_ack)
        self._require_reset_applied_ack = bool(require_reset_applied_ack)
        self._policy_apply_timeout_seconds = float(policy_apply_timeout_seconds)
        self._reset_apply_timeout_seconds = float(reset_apply_timeout_seconds)
        self._expected_active_master_sides = expected_sides

        bindings = _load_ros_bindings() if _ros_bindings is None else _ros_bindings
        self._ros = bindings.api
        self._joint_state_type = bindings.joint_state_type
        self._bridge = bindings.bridge_factory()
        self._lock = threading.RLock()
        self._command_condition = threading.Condition(self._lock)
        self._monotonic = _monotonic
        session_uuid = uuid.uuid4().hex
        self._command_frame_id = (
            f"{POLICY_SOURCE_PREFIX}{session_uuid}"
            if self._require_policy_applied_ack
            else f"{DIRECT_COMMAND_PREFIX}{session_uuid}"
        )
        self._reset_source_session = f"{RESET_SOURCE_PREFIX}{uuid.uuid4().hex}"
        self._policy_sequence = 0
        self._last_published_sequence = 0
        self._last_applied_sequence = 0
        self._last_applied_puppet_command_sequence = 0
        self._bridge_session_id = ""
        self._retired_bridge_session_ids: set[str] = set()
        self._driver_boot_ids: dict[str, str] = {}
        self._policy_ack_fault = ""
        self._policy_applied_receipts: dict[int, tuple[dict[str, Any], float]] = {}
        self._published_policy_actions: dict[int, tuple[float, ...]] = {}
        self._last_command_receipt: PolicyAppliedReceipt | None = None
        self._active_reset_transaction_id: str | None = None
        self._reset_sequence = 0
        self._last_reset_applied_sequence = 0
        self._last_reset_bridge_command_sequence = 0
        self._reset_ack_fault = ""
        self._reset_applied_receipts: dict[tuple[str, int], tuple[dict[str, Any], float]] = {}
        self._last_reset_command_receipt: ResetAppliedReceipt | None = None

        self._img_high: np.ndarray | None = None
        self._img_left: np.ndarray | None = None
        self._img_right: np.ndarray | None = None
        self._js_left: Any | None = None
        self._js_right: Any | None = None
        self._source_timing: dict[str, tuple[float, float | None] | None] = dict.fromkeys(_CAPTURE_SOURCE_NAMES)
        self._topic_names = {
            "cam_high": img_front_topic,
            "cam_left_wrist": img_left_topic,
            "cam_right_wrist": img_right_topic,
            "puppet_left_js": joint_left_topic,
            "puppet_right_js": joint_right_topic,
        }
        self._subscribers = []
        self._publishers = []

        if init_node and not self._ros.core.is_initialized():
            disable_signals = bool(ros_disable_signals) or threading.current_thread() is not threading.main_thread()
            self._ros.init_node("piper_real_env", anonymous=True, disable_signals=disable_signals)

        self._subscribers = [
            self._ros.Subscriber(
                img_front_topic, bindings.image_type, self._cb_img_high, queue_size=1, tcp_nodelay=True
            ),
            self._ros.Subscriber(
                img_left_topic, bindings.image_type, self._cb_img_left, queue_size=1, tcp_nodelay=True
            ),
            self._ros.Subscriber(
                img_right_topic, bindings.image_type, self._cb_img_right, queue_size=1, tcp_nodelay=True
            ),
            self._ros.Subscriber(
                joint_left_topic, bindings.joint_state_type, self._cb_jsl, queue_size=1, tcp_nodelay=True
            ),
            self._ros.Subscriber(
                joint_right_topic, bindings.joint_state_type, self._cb_jsr, queue_size=1, tcp_nodelay=True
            ),
        ]
        if self._require_policy_applied_ack:
            self._subscribers.append(
                self._ros.Subscriber(
                    policy_applied_topic,
                    bindings.string_type,
                    self._cb_policy_applied,
                    queue_size=10,
                    tcp_nodelay=True,
                )
            )
        if self._require_reset_applied_ack:
            self._subscribers.append(
                self._ros.Subscriber(
                    reset_applied_topic,
                    bindings.string_type,
                    self._cb_reset_applied,
                    queue_size=10,
                    tcp_nodelay=True,
                )
            )

        self._pub_left = self._ros.Publisher(cmd_left_topic, bindings.joint_state_type, queue_size=10)
        self._pub_right = self._ros.Publisher(cmd_right_topic, bindings.joint_state_type, queue_size=10)
        self._pub_reset_left = self._ros.Publisher(
            reset_target_left_topic,
            bindings.joint_state_type,
            queue_size=10,
        )
        self._pub_reset_right = self._ros.Publisher(
            reset_target_right_topic,
            bindings.joint_state_type,
            queue_size=10,
        )
        self._publishers = [
            self._pub_left,
            self._pub_right,
            self._pub_reset_left,
            self._pub_reset_right,
        ]

        self._ros.loginfo("[PiperRealEnv] Waiting for all topics (timeout=%.0fs)...", topic_wait_timeout)
        try:
            self._wait_for_topics(timeout=topic_wait_timeout)
        except Exception:
            self.close()
            raise
        self._ros.loginfo("[PiperRealEnv] All topics ready.")

    # ------------------------------------------------------------------ #
    # ROS callbacks
    # ------------------------------------------------------------------ #

    def _cb_img_high(self, msg: Any) -> None:
        receipt = float(self._monotonic())
        header = _header_stamp_seconds(msg)
        image = self._bridge.imgmsg_to_cv2(msg, "rgb8")
        with self._lock:
            self._img_high = image
            self._source_timing["cam_high"] = (receipt, header)

    def _cb_img_left(self, msg: Any) -> None:
        receipt = float(self._monotonic())
        header = _header_stamp_seconds(msg)
        image = self._bridge.imgmsg_to_cv2(msg, "rgb8")
        with self._lock:
            self._img_left = image
            self._source_timing["cam_left_wrist"] = (receipt, header)

    def _cb_img_right(self, msg: Any) -> None:
        receipt = float(self._monotonic())
        header = _header_stamp_seconds(msg)
        image = self._bridge.imgmsg_to_cv2(msg, "rgb8")
        with self._lock:
            self._img_right = image
            self._source_timing["cam_right_wrist"] = (receipt, header)

    def _cb_jsl(self, msg: Any) -> None:
        receipt = float(self._monotonic())
        header = _header_stamp_seconds(msg)
        with self._lock:
            self._js_left = msg
            self._source_timing["puppet_left_js"] = (receipt, header)

    def _cb_jsr(self, msg: Any) -> None:
        receipt = float(self._monotonic())
        header = _header_stamp_seconds(msg)
        with self._lock:
            self._js_right = msg
            self._source_timing["puppet_right_js"] = (receipt, header)

    def _cb_policy_applied(self, msg: Any) -> None:
        """Accept only this environment session's strict, monotonic ACKs."""

        try:
            raw = json.loads(msg.data)
            if not isinstance(raw, dict):
                raise ValueError("policy-applied payload must be a JSON object")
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
            if set(raw) != required or raw.get("schema_version") != POLICY_APPLIED_SCHEMA_VERSION:
                raise ValueError("policy-applied payload schema mismatch")
            session = raw.get("policy_source_session")
            if session != self._command_frame_id:
                # A delayed ACK from a prior environment process can never
                # satisfy a current wait.  Ignore it without poisoning this
                # unique source session.
                return
            sequence = raw.get("policy_source_sequence")
            if isinstance(sequence, bool) or not isinstance(sequence, int) or not 1 <= sequence <= 2**32 - 1:
                raise ValueError("policy-applied source sequence is invalid")
            if raw.get("ack_semantics") != (
                "active_master_and_both_puppet_sdk_writes_returned_without_exception_not_physical_settle"
            ):
                raise ValueError("policy-applied ACK semantics mismatch")
            active_master_sides = raw.get("active_master_sides")
            if (
                not isinstance(active_master_sides, list)
                or tuple(active_master_sides) != self._expected_active_master_sides
                or raw.get("master_jointctrl_returned") is not True
            ):
                raise ValueError("policy-applied active-master write evidence is invalid")
            command_sequence = raw.get("puppet_command_sequence")
            if (
                isinstance(command_sequence, bool)
                or not isinstance(command_sequence, int)
                or not 1 <= command_sequence <= 2**32 - 1
            ):
                raise ValueError("policy-applied puppet command sequence is invalid")
            bridge_session_id = raw.get("bridge_session_id")
            if (
                not isinstance(bridge_session_id, str)
                or len(bridge_session_id) != 32
                or any(character not in "0123456789abcdef" for character in bridge_session_id)
            ):
                raise ValueError("policy-applied bridge session ID is invalid")
            if raw.get("puppet_command_session_id") != f"tailrl_bridge_command:{bridge_session_id}":
                raise ValueError("policy-applied puppet command session does not match bridge session")
            boot_ids = raw.get("driver_boot_ids")
            receipts = raw.get("driver_ack_receipt_monotonic")
            if not isinstance(boot_ids, dict) or set(boot_ids) != {"left", "right"}:
                raise ValueError("policy-applied driver_boot_ids must contain left and right")
            if not all(
                isinstance(value, str)
                and len(value) == 32
                and all(character in "0123456789abcdef" for character in value)
                for value in boot_ids.values()
            ):
                raise ValueError("policy-applied driver boot ID is invalid")
            if not isinstance(receipts, dict) or set(receipts) != {"left", "right"}:
                raise ValueError("policy-applied driver receipts must contain left and right")
            if not all(
                isinstance(value, int | float)
                and not isinstance(value, bool)
                and math.isfinite(float(value))
                and float(value) >= 0
                for value in receipts.values()
            ):
                raise ValueError("policy-applied driver receipt is invalid")
            receipt = float(self._monotonic())
            if not math.isfinite(receipt):
                raise ValueError("monotonic clock returned a non-finite ACK receipt")
            with self._command_condition:
                if bridge_session_id in self._retired_bridge_session_ids:
                    return
                if sequence > self._last_published_sequence:
                    raise ValueError(
                        f"policy-applied sequence {sequence} was never published "
                        f"(latest {self._last_published_sequence})"
                    )
                if sequence <= self._last_applied_sequence:
                    raise ValueError(
                        f"policy-applied sequence must increase ({sequence} <= {self._last_applied_sequence})"
                    )
                expected_action = self._published_policy_actions.get(sequence)
                applied_action = tuple(
                    float(value)
                    for value in _as_finite_vector(
                        raw.get("applied_action"),
                        shape=(ACTION_DIM,),
                        name="policy-applied applied_action",
                    )
                )
                if expected_action is None or applied_action != expected_action:
                    raise ValueError("policy-applied action does not match the exact published command")
                if command_sequence <= self._last_applied_puppet_command_sequence:
                    raise ValueError("policy-applied puppet command sequence is stale or out of order")
                if self._bridge_session_id and bridge_session_id != self._bridge_session_id:
                    raise ValueError("policy-applied bridge session changed while environment was running")
                if self._driver_boot_ids and boot_ids != self._driver_boot_ids:
                    raise ValueError("policy-applied puppet driver boot ID changed")
                self._last_applied_sequence = sequence
                self._last_applied_puppet_command_sequence = command_sequence
                self._bridge_session_id = bridge_session_id
                self._driver_boot_ids = dict(boot_ids)
                self._policy_applied_receipts[sequence] = (dict(raw), receipt)
                self._command_condition.notify_all()
        except Exception as exc:
            with self._command_condition:
                self._policy_ack_fault = f"invalid policy-applied ACK: {exc}"
                self._command_condition.notify_all()

    def _cb_reset_applied(self, msg: Any) -> None:
        """Accept only the active transaction's next exact RESET ACK."""

        try:
            raw = json.loads(msg.data)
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
            if (
                not isinstance(raw, dict)
                or set(raw) != required
                or raw.get("schema_version") != RESET_APPLIED_SCHEMA_VERSION
            ):
                raise ValueError("reset-applied payload schema mismatch")
            if raw.get("reset_source_session") != self._reset_source_session:
                return
            transaction = raw.get("reset_transaction_id")
            with self._command_condition:
                if transaction != self._active_reset_transaction_id:
                    return
            sequence = raw.get("reset_source_sequence")
            if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence <= 0:
                raise ValueError("reset-applied source sequence is invalid")
            if not isinstance(raw.get("final"), bool):
                raise ValueError("reset-applied final flag is invalid")
            action = validate_action14(raw.get("applied_action"))
            hardware = raw.get("hardware_apply")
            hardware_keys = {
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
            if not isinstance(hardware, dict) or set(hardware) != hardware_keys:
                raise ValueError("reset-applied hardware evidence schema mismatch")
            if hardware.get("source") != "reset":
                raise ValueError("reset-applied hardware source mismatch")
            epoch = raw.get("bridge_epoch")
            if (
                not isinstance(epoch, str)
                or len(epoch) != 32
                or any(character not in "0123456789abcdef" for character in epoch)
                or hardware.get("bridge_session_id") != epoch
                or hardware.get("puppet_command_session_id") != f"tailrl_bridge_command:{epoch}"
            ):
                raise ValueError("reset-applied bridge epoch evidence is invalid")
            bridge_sequence = raw.get("bridge_command_sequence")
            if (
                isinstance(bridge_sequence, bool)
                or not isinstance(bridge_sequence, int)
                or bridge_sequence <= 0
                or hardware.get("bridge_command_sequence") != bridge_sequence
            ):
                raise ValueError("reset-applied bridge command sequence is invalid")
            if (
                hardware.get("active_master_sides") != list(self._expected_active_master_sides)
                or hardware.get("master_jointctrl_returned") is not True
                or hardware.get("ack_semantics")
                != "active_master_and_both_puppet_sdk_writes_returned_without_exception_not_physical_settle"
            ):
                raise ValueError("reset-applied active-master evidence is invalid")
            boot_ids = hardware.get("driver_boot_ids")
            receipts = hardware.get("driver_ack_receipt_monotonic")
            if not isinstance(boot_ids, dict) or set(boot_ids) != {"left", "right"}:
                raise ValueError("reset-applied driver boot IDs are invalid")
            if not all(
                isinstance(value, str)
                and len(value) == 32
                and all(character in "0123456789abcdef" for character in value)
                for value in boot_ids.values()
            ):
                raise ValueError("reset-applied driver boot ID is invalid")
            if not isinstance(receipts, dict) or set(receipts) != {"left", "right"}:
                raise ValueError("reset-applied driver receipts are invalid")
            if not all(
                isinstance(value, int | float)
                and not isinstance(value, bool)
                and math.isfinite(float(value))
                and float(value) >= 0
                for value in receipts.values()
            ):
                raise ValueError("reset-applied driver receipt is invalid")
            receipt = float(self._monotonic())
            if not math.isfinite(receipt):
                raise ValueError("monotonic clock returned a non-finite reset ACK receipt")
            with self._command_condition:
                if sequence > self._reset_sequence:
                    raise ValueError("reset-applied ACK identifies an unpublished source sequence")
                if sequence != self._last_reset_applied_sequence + 1:
                    raise ValueError("reset-applied source sequence is missing, duplicate, or out of order")
                if bridge_sequence <= self._last_reset_bridge_command_sequence:
                    raise ValueError("reset-applied bridge command sequence did not strictly increase")
                if self._bridge_session_id and epoch != self._bridge_session_id:
                    raise ValueError("reset-applied bridge epoch changed")
                if self._driver_boot_ids and boot_ids != self._driver_boot_ids:
                    raise ValueError("reset-applied puppet driver boot ID changed")
                raw["applied_action"] = action.tolist()
                self._bridge_session_id = epoch
                self._driver_boot_ids = dict(boot_ids)
                self._last_reset_applied_sequence = sequence
                self._last_reset_bridge_command_sequence = bridge_sequence
                self._reset_applied_receipts[(transaction, sequence)] = (dict(raw), receipt)
                self._command_condition.notify_all()
        except Exception as exc:
            with self._command_condition:
                self._reset_ack_fault = f"invalid reset-applied ACK: {exc}"
                self._command_condition.notify_all()

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _all_ready(self) -> bool:
        return all(
            x is not None
            for x in (
                self._img_high,
                self._img_left,
                self._img_right,
                self._js_left,
                self._js_right,
            )
        )

    def _missing_topics(self) -> list[str]:
        with self._lock:
            missing = []
            if self._img_high is None:
                missing.append(f"cam_high={self._topic_names['cam_high']}")
            if self._img_left is None:
                missing.append(f"cam_left_wrist={self._topic_names['cam_left_wrist']}")
            if self._img_right is None:
                missing.append(f"cam_right_wrist={self._topic_names['cam_right_wrist']}")
            if self._js_left is None:
                missing.append(f"puppet_left_js={self._topic_names['puppet_left_js']}")
            if self._js_right is None:
                missing.append(f"puppet_right_js={self._topic_names['puppet_right_js']}")
        return missing

    def _wait_for_topics(self, timeout: float = 120.0) -> None:
        deadline = time.time() + timeout
        while not self._ros.is_shutdown():
            if self._all_ready():
                return
            if time.time() > deadline:
                missing = ", ".join(self._missing_topics()) or "unknown"
                raise RuntimeError(
                    f"[PiperRealEnv] Timed out waiting for ROS topics after {timeout:.0f}s. "
                    f"Missing: {missing}. "
                    "Check that the robot stack is running: "
                    "bash examples/Aloha/eval_files/start_robot_stack.sh --validate-only"
                )
            time.sleep(0.05)
        missing = ", ".join(self._missing_topics()) or "unknown"
        raise RuntimeError(f"[PiperRealEnv] ROS shutdown while waiting for topics. Missing: {missing}.")

    def close(self) -> None:
        for sub in self._subscribers:
            with contextlib.suppress(Exception):
                sub.unregister()
        self._subscribers = []
        for pub in self._publishers:
            with contextlib.suppress(Exception):
                pub.unregister()
        self._publishers = []

    def _snapshot(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float], list[float], list[float], list[float], dict[str, Any]]:
        """Copy the latest sample from every source and expose its timing.

        Locking makes the Python bundle internally consistent, but it does not
        make the underlying camera/joint measurements simultaneous.  The
        returned receipt ages/skew make that distinction explicit and allow the
        TailRL runner to reject unsafe samples without relying on wall clocks.
        """
        with self._lock:
            high = self._img_high.copy()
            left = self._img_left.copy()
            right = self._img_right.copy()
            jsl_pos = list(self._js_left.position)
            jsr_pos = list(self._js_right.position)
            jsl_vel = list(self._js_left.velocity) if self._js_left.velocity else []
            jsr_vel = list(self._js_right.velocity) if self._js_right.velocity else []
            source_timing = dict(self._source_timing)
            # Timestamp after copying so source ages conservatively include the
            # local work required to materialise this exact bundle.
            snapshot_monotonic = float(self._monotonic())
        if not math.isfinite(snapshot_monotonic):
            raise RuntimeError("monotonic clock returned a non-finite snapshot timestamp")
        if any(value is None for value in source_timing.values()):
            missing = sorted(name for name, value in source_timing.items() if value is None)
            raise RuntimeError(f"sensor timing is unavailable for ready sources: {missing}")
        receipts = [value[0] for value in source_timing.values() if value is not None]
        if not all(math.isfinite(receipt) for receipt in receipts):
            raise RuntimeError("monotonic clock returned a non-finite source receipt timestamp")
        sources = {
            name: {
                "receipt_monotonic_seconds": float(value[0]),
                "ros_header_stamp_seconds": value[1],
                "age_seconds": float(snapshot_monotonic - value[0]),
            }
            for name, value in source_timing.items()
            if value is not None
        }
        capture_timing = {
            "schema_version": CAPTURE_TIMING_SCHEMA_VERSION,
            "bundle_semantics": CAPTURE_BUNDLE_SEMANTICS,
            "snapshot_monotonic_seconds": snapshot_monotonic,
            "sources": sources,
            "max_receipt_skew_seconds": float(max(receipts) - min(receipts)),
        }
        return high, left, right, jsl_pos, jsr_pos, jsl_vel, jsr_vel, capture_timing

    # Piper joint names expected by the arm driver
    _JOINT_NAMES: ClassVar[list[str]] = [
        "joint0",
        "joint1",
        "joint2",
        "joint3",
        "joint4",
        "joint5",
        "joint6",
    ]

    def _publish_cmd(
        self,
        left_cmd: np.ndarray,
        right_cmd: np.ndarray,
        *,
        wait_for_apply: bool = True,
    ) -> PolicyCommandToken | None:
        """Publish one paired command and optionally wait for its exact ACK.

        The ACK proves only that both supervised puppet drivers returned from
        their SDK write calls.  Physical convergence must still be determined
        from fresh feedback.  ``dry_run`` performs neither publication nor
        waiting and returns ``None``.
        """
        left = _validate_side_command(left_cmd, name="left command")
        right = _validate_side_command(right_cmd, name="right command")
        if self._dry_run:
            self._ros.logdebug("[PiperRealEnv] dry_run: suppressed command publish.")
            return None
        with self._command_condition:
            if self._policy_ack_fault:
                raise RuntimeError(self._policy_ack_fault)
            if self._policy_sequence >= 2**32 - 1:
                raise RuntimeError("policy source sequence exhausted; restart the environment for a new session")
            self._policy_sequence += 1
            sequence = self._policy_sequence
            published = float(self._monotonic())
            if not math.isfinite(published):
                raise RuntimeError("monotonic clock returned a non-finite command publish timestamp")
            token = PolicyCommandToken(self._command_frame_id, sequence, published)
            self._last_published_sequence = sequence
            self._published_policy_actions[sequence] = tuple(float(value) for value in np.concatenate((left, right)))
        for pub, cmd in ((self._pub_left, left), (self._pub_right, right)):
            msg = self._joint_state_type()
            msg.header.seq = sequence
            msg.header.stamp = self._ros.Time.now()
            msg.header.frame_id = self._command_frame_id
            msg.name = self._JOINT_NAMES
            msg.position = cmd.tolist()
            pub.publish(msg)

        if not self._require_policy_applied_ack or not wait_for_apply:
            return token
        deadline = time.monotonic() + self._policy_apply_timeout_seconds
        with self._command_condition:
            while True:
                if self._policy_ack_fault:
                    raise RuntimeError(self._policy_ack_fault)
                applied = self._policy_applied_receipts.pop(sequence, None)
                if applied is not None:
                    payload, receipt_monotonic = applied
                    receipt = PolicyAppliedReceipt(token, receipt_monotonic, payload)
                    self._last_command_receipt = receipt
                    self._published_policy_actions.pop(sequence, None)
                    return token
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError(
                        "timed out waiting for exact dual-puppet SDK-write ACK for "
                        f"{self._command_frame_id} sequence {sequence}"
                    )
                self._command_condition.wait(timeout=remaining)

    def publish_policy_seed(self, action: np.ndarray) -> PolicyCommandToken | None:
        """Publish a paused-policy seed without waiting for bridge application.

        The returned session/sequence token must be supplied to the bridge
        resume protocol.  Resume is successful only after that exact seed is
        applied and acknowledged there; this method itself is not execution
        evidence.
        """

        command = validate_action14(action)
        return self._publish_cmd(
            command[:SIDE_COMMAND_DIM],
            command[SIDE_COMMAND_DIM:],
            wait_for_apply=False,
        )

    def wait_policy_applied(self, token: PolicyCommandToken) -> dict[str, Any]:
        """Wait for and return the exact hardware ACK for a published seed.

        ``publish_policy_seed`` cannot wait while the bridge is paused.  The
        caller must first pass the returned token to the acknowledged bridge
        resume protocol, then call this method to make the resulting
        active-master and dual-puppet write durable before starting a RESET
        reservation's rollout.
        """

        if not isinstance(token, PolicyCommandToken):
            raise TypeError("policy applied wait requires a PolicyCommandToken")
        if token.source_session != self._command_frame_id:
            raise RuntimeError("policy applied wait token belongs to another source session")
        if (
            isinstance(token.sequence, bool)
            or not isinstance(token.sequence, int)
            or not 1 <= token.sequence <= 2**32 - 1
        ):
            raise RuntimeError("policy applied wait token sequence is invalid")
        if not math.isfinite(token.publish_monotonic_seconds):
            raise RuntimeError("policy applied wait token publication timestamp is invalid")
        with self._command_condition:
            if token.sequence != self._last_published_sequence:
                raise RuntimeError("policy applied wait token is not the latest command published by this env")
        deadline = time.monotonic() + self._policy_apply_timeout_seconds
        with self._command_condition:
            while True:
                if self._policy_ack_fault:
                    raise RuntimeError(self._policy_ack_fault)
                applied = self._policy_applied_receipts.pop(token.sequence, None)
                if applied is not None:
                    payload, receipt_monotonic = applied
                    receipt = PolicyAppliedReceipt(token, receipt_monotonic, payload)
                    self._last_command_receipt = receipt
                    self._published_policy_actions.pop(token.sequence, None)
                    return receipt.as_dict()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError(
                        "timed out waiting for exact active-master/dual-puppet SDK-write ACK for "
                        f"POLICY seed {token.source_session} sequence {token.sequence}"
                    )
                self._command_condition.wait(timeout=remaining)

    @property
    def policy_source_session(self) -> str:
        return self._command_frame_id

    @property
    def reset_source_session(self) -> str:
        return self._reset_source_session

    def rebind_bridge_epoch(self, *, expected_previous_epoch: str, replacement_epoch: str) -> None:
        """Rotate only bridge-local ACK state while preserving rollout source IDs.

        The collection, policy source sequence, and artifact counters remain
        monotonic across a bridge-process restart. Delayed ACKs from the
        durably retired epoch are ignored and can never satisfy a new wait.
        """

        def _epoch(value: str, name: str) -> str:
            if (
                not isinstance(value, str)
                or len(value) != 32
                or any(character not in "0123456789abcdef" for character in value)
            ):
                raise ValueError(f"{name} must be a lowercase 32-character hex ID")
            return value

        previous = _epoch(expected_previous_epoch, "expected_previous_epoch")
        replacement = _epoch(replacement_epoch, "replacement_epoch")
        if previous == replacement:
            raise ValueError("replacement bridge epoch must differ from the retired epoch")
        with self._command_condition:
            if self._active_reset_transaction_id is not None:
                raise RuntimeError("cannot rebind the bridge during a transactional RESET")
            if self._bridge_session_id != previous:
                raise RuntimeError("environment bridge epoch does not match the epoch being retired")
            self._retired_bridge_session_ids.add(previous)
            self._bridge_session_id = replacement
            self._last_applied_puppet_command_sequence = 0
            self._last_reset_bridge_command_sequence = 0
            self._policy_ack_fault = ""
            self._reset_ack_fault = ""
            self._policy_applied_receipts.clear()
            self._reset_applied_receipts.clear()
            self._published_policy_actions.clear()
            self._last_command_receipt = None
            self._last_reset_command_receipt = None
            self._command_condition.notify_all()

    def reset_program_config(self, initial_config_metadata: Mapping[str, Any]) -> dict[str, Any]:
        """Return the exact physical program used by transactional RESET."""

        return {
            "initial_config_metadata": dict(initial_config_metadata),
            "reset_pose_rad": list(self._reset_position),
            "gripper_open_m": self._gripper_open,
            "move_time_seconds": self._reset_move_time,
            "control_rate_hz": _RESET_HZ,
            "action_layout": "left_joints_6_gripper_m_right_joints_6_gripper_m",
        }

    @property
    def last_command_ack_metadata(self) -> dict[str, Any] | None:
        """Return a copy of the latest normal step/reset ACK metadata."""

        with self._lock:
            return None if self._last_command_receipt is None else self._last_command_receipt.as_dict()

    @property
    def last_reset_command_ack_metadata(self) -> dict[str, Any] | None:
        with self._lock:
            receipt = self._last_reset_command_receipt
            return None if receipt is None else receipt.as_dict()

    def _publish_reset_cmd(
        self,
        intent: ResetStepIntent,
        *,
        attempt_number: int,
        reset_config_id: str,
        reset_config_hash: str,
        bridge_epoch: str,
    ) -> dict[str, Any]:
        if self._dry_run:
            raise RuntimeError("transactional RESET is unavailable in dry_run")
        action = validate_action14(intent.action)
        descriptor = {
            "schema_version": "tailrl_reset_target_v1",
            "reset_source_session": intent.reset_source_session,
            "reset_transaction_id": intent.reset_transaction_id,
            "attempt_number": attempt_number,
            "reset_config_id": reset_config_id,
            "reset_config_hash": reset_config_hash,
            "bridge_epoch": bridge_epoch,
            "final": intent.final,
        }
        frame_id = json.dumps(descriptor, sort_keys=True, separators=(",", ":"))
        published = float(self._monotonic())
        if not math.isfinite(published):
            raise RuntimeError("monotonic clock returned a non-finite RESET publish timestamp")
        for publisher, command in (
            (self._pub_reset_left, action[:SIDE_COMMAND_DIM]),
            (self._pub_reset_right, action[SIDE_COMMAND_DIM:]),
        ):
            message = self._joint_state_type()
            message.header.seq = intent.sequence
            message.header.stamp = self._ros.Time.now()
            message.header.frame_id = frame_id
            message.name = self._JOINT_NAMES
            message.position = command.tolist()
            publisher.publish(message)

        deadline = time.monotonic() + self._reset_apply_timeout_seconds
        with self._command_condition:
            while True:
                if self._reset_ack_fault:
                    raise RuntimeError(self._reset_ack_fault)
                applied = self._reset_applied_receipts.pop(
                    (intent.reset_transaction_id, intent.sequence),
                    None,
                )
                if applied is not None:
                    payload, receipt_monotonic = applied
                    if tuple(payload.get("applied_action", ())) != tuple(action):
                        raise RuntimeError("RESET applied ACK action differs from the published command")
                    if payload.get("final") is not intent.final:
                        raise RuntimeError("RESET applied ACK final flag differs from the published command")
                    receipt = ResetAppliedReceipt(
                        reset_source_session=intent.reset_source_session,
                        reset_transaction_id=intent.reset_transaction_id,
                        sequence=intent.sequence,
                        publish_monotonic_seconds=published,
                        ack_receipt_monotonic_seconds=receipt_monotonic,
                        bridge_payload=payload,
                    )
                    self._last_reset_command_receipt = receipt
                    return receipt.as_dict()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError(
                        "timed out waiting for exact RESET active-master/dual-puppet SDK-write ACK for "
                        f"{intent.reset_transaction_id} sequence {intent.sequence}"
                    )
                self._command_condition.wait(timeout=remaining)

    @staticmethod
    def _build_state14(pos_l: list, pos_r: list) -> np.ndarray:
        """Pack exact 7-dim left/right feedback without changing units."""
        left = _validate_side_feedback(pos_l, name="left feedback")
        right = _validate_side_feedback(pos_r, name="right feedback")
        return np.concatenate((left, right), dtype=np.float32)

    @staticmethod
    def _build_vel14(vel_l: list, vel_r: list) -> np.ndarray:
        """Pack velocities into 14-dim vector; zero-fills missing dims."""
        vl = (vel_l + [0.0] * 7)[:7]
        vr = (vel_r + [0.0] * 7)[:7]
        return np.array(vl[:6] + [vl[6]] + vr[:6] + [vr[6]], dtype=np.float32)

    # ------------------------------------------------------------------ #
    # Observation / reward
    # ------------------------------------------------------------------ #

    def get_observation(self) -> dict:
        high, left, right, jsl_pos, jsr_pos, jsl_vel, jsr_vel, capture_timing = self._snapshot()
        obs = collections.OrderedDict()
        obs["qpos"] = self._build_state14(jsl_pos, jsr_pos)
        obs["qvel"] = self._build_vel14(jsl_vel, jsr_vel)
        obs["images"] = {
            "cam_high": high,
            "cam_left_wrist": left,
            "cam_right_wrist": right,
        }
        obs["capture_timing"] = capture_timing
        return obs

    def get_reward(self) -> float:
        return 0.0

    # ------------------------------------------------------------------ #
    # Reset
    # ------------------------------------------------------------------ #

    def _move_to_position(
        self,
        target_arm: list[float],
        gripper_val: float,
        move_time: float,
    ) -> None:
        """Linearly interpolate both arms from current qpos to target."""
        _, _, _, jsl_pos, jsr_pos, _, _, _ = self._snapshot()
        curr_qpos = self._build_state14(jsl_pos, jsr_pos)

        curr_left_arm = curr_qpos[LEFT_ARM_SLICE]
        curr_left_grip = float(np.clip(curr_qpos[LEFT_GRIPPER_INDEX], PIPER_GRIPPER_MIN_M, PIPER_GRIPPER_MAX_M))
        curr_right_arm = curr_qpos[RIGHT_ARM_SLICE]
        curr_right_grip = float(np.clip(curr_qpos[RIGHT_GRIPPER_INDEX], PIPER_GRIPPER_MIN_M, PIPER_GRIPPER_MAX_M))

        n = max(1, int(move_time * _RESET_HZ))
        target = _validate_arm_vector(target_arm, name="reset target")
        gripper_val = _validate_gripper_value(gripper_val, name="reset gripper")

        left_arm_traj = np.linspace(curr_left_arm, target, n)
        right_arm_traj = np.linspace(curr_right_arm, target, n)
        left_grip_traj = np.linspace(curr_left_grip, gripper_val, n)
        right_grip_traj = np.linspace(curr_right_grip, gripper_val, n)

        for i in range(n):
            left_cmd = np.concatenate([left_arm_traj[i], [left_grip_traj[i]]]).astype(np.float32)
            right_cmd = np.concatenate([right_arm_traj[i], [right_grip_traj[i]]]).astype(np.float32)
            self._publish_cmd(left_cmd, right_cmd)
            time.sleep(_RESET_DT)

    def _move_to_position_transactional(
        self,
        *,
        reset_transaction_id: str,
        attempt_number: int,
        reset_config_id: str,
        reset_config_hash: str,
        bridge_epoch: str,
        before_reset_step: Callable[[ResetStepIntent], None],
        after_reset_step: Callable[[ResetStepIntent, Mapping[str, Any]], None],
    ) -> None:
        start_observation = self.get_observation()
        try:
            raw_start_qpos = np.asarray(start_observation["qpos"], dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise RuntimeError("RESET start observation qpos must be a finite 14-vector") from exc
        if raw_start_qpos.shape != (ACTION_DIM,) or not np.isfinite(raw_start_qpos).all():
            raise RuntimeError("RESET start observation qpos must be a finite 14-vector")
        _validate_arm_vector(raw_start_qpos[LEFT_ARM_SLICE], name="RESET left start feedback")
        _validate_arm_vector(raw_start_qpos[RIGHT_ARM_SLICE], name="RESET right start feedback")
        curr_qpos = raw_start_qpos.copy()
        raw_grippers = {
            "left": float(curr_qpos[LEFT_GRIPPER_INDEX]),
            "right": float(curr_qpos[RIGHT_GRIPPER_INDEX]),
        }
        clipped_grippers = {
            side: float(np.clip(value, PIPER_GRIPPER_MIN_M, PIPER_GRIPPER_MAX_M))
            for side, value in raw_grippers.items()
        }
        curr_qpos[LEFT_GRIPPER_INDEX] = clipped_grippers["left"]
        curr_qpos[RIGHT_GRIPPER_INDEX] = clipped_grippers["right"]
        input_conversion = {
            "schema_version": "piper_reset_feedback_gripper_clip_v1",
            "left": {
                "raw_m": raw_grippers["left"],
                "clipped_m": clipped_grippers["left"],
                "clipped": raw_grippers["left"] != clipped_grippers["left"],
            },
            "right": {
                "raw_m": raw_grippers["right"],
                "clipped_m": clipped_grippers["right"],
                "clipped": raw_grippers["right"] != clipped_grippers["right"],
            },
        }
        n = max(1, int(self._reset_move_time * _RESET_HZ))
        target = _validate_arm_vector(self._reset_position, name="reset target")
        left_arm_traj = np.linspace(curr_qpos[LEFT_ARM_SLICE], target, n)
        right_arm_traj = np.linspace(curr_qpos[RIGHT_ARM_SLICE], target, n)
        left_grip_traj = np.linspace(
            min(float(curr_qpos[LEFT_GRIPPER_INDEX]), PIPER_GRIPPER_MAX_M),
            self._gripper_open,
            n,
        )
        right_grip_traj = np.linspace(
            min(float(curr_qpos[RIGHT_GRIPPER_INDEX]), PIPER_GRIPPER_MAX_M),
            self._gripper_open,
            n,
        )

        with self._command_condition:
            if self._active_reset_transaction_id is not None:
                raise RuntimeError("a transactional RESET is already active")
            self._active_reset_transaction_id = reset_transaction_id
            self._reset_sequence = 0
            self._last_reset_applied_sequence = 0
            self._last_reset_bridge_command_sequence = 0
            self._reset_ack_fault = ""
            self._reset_applied_receipts.clear()
            self._last_reset_command_receipt = None
        program_started = float(self._monotonic())
        if not math.isfinite(program_started):
            raise RuntimeError("monotonic clock returned a non-finite RESET schedule timestamp")
        last_publish: float | None = None
        try:
            for index in range(n):
                # The first durable artifact must be the exact same feedback
                # snapshot that defines the np.linspace start point.  Taking a
                # second sample here would make normal sensor noise look like a
                # forged trajectory to the live/offline validators.
                observation = start_observation if index == 0 else self.get_observation()
                capture_timing = observation.get("capture_timing")
                if not isinstance(capture_timing, Mapping):
                    raise RuntimeError("RESET pre-command observation omitted capture_timing")
                observation_timestamp = capture_timing.get("snapshot_monotonic_seconds")
                if (
                    isinstance(observation_timestamp, bool)
                    or not isinstance(observation_timestamp, int | float)
                    or not math.isfinite(observation_timestamp)
                ):
                    raise RuntimeError("RESET pre-command observation timestamp is invalid")
                action = np.concatenate(
                    (
                        left_arm_traj[index],
                        [left_grip_traj[index]],
                        right_arm_traj[index],
                        [right_grip_traj[index]],
                    )
                ).astype(np.float64)
                with self._command_condition:
                    self._reset_sequence += 1
                    sequence = self._reset_sequence
                intent = ResetStepIntent(
                    reset_source_session=self._reset_source_session,
                    reset_transaction_id=reset_transaction_id,
                    sequence=sequence,
                    action=action,
                    observation=observation,
                    observation_timestamp=float(observation_timestamp),
                    input_conversion=input_conversion,
                    scheduled_publish_monotonic_seconds=program_started + index * _RESET_DT,
                    final=index == n - 1,
                )
                # Durability gate: no target publication is allowed until the
                # exact pre-command observation artifact is safely written.
                before_reset_step(intent)
                earliest_publish = intent.scheduled_publish_monotonic_seconds
                if last_publish is not None:
                    earliest_publish = max(earliest_publish, last_publish + _RESET_DT)
                now = float(self._monotonic())
                if not math.isfinite(now):
                    raise RuntimeError("monotonic clock returned a non-finite RESET pacing timestamp")
                if now < earliest_publish:
                    time.sleep(earliest_publish - now)
                acknowledgement = self._publish_reset_cmd(
                    intent,
                    attempt_number=attempt_number,
                    reset_config_id=reset_config_id,
                    reset_config_hash=reset_config_hash,
                    bridge_epoch=bridge_epoch,
                )
                published = acknowledgement.get("publish_monotonic_seconds")
                if (
                    isinstance(published, bool)
                    or not isinstance(published, int | float)
                    or not math.isfinite(published)
                ):
                    raise RuntimeError("RESET acknowledgement omitted its finite publication timestamp")
                if last_publish is not None and float(published) < last_publish + _RESET_DT - 1e-9:
                    raise RuntimeError("RESET publication cadence attempted a catch-up burst")
                last_publish = float(published)
                # A subsequent trajectory point is forbidden until the ACKed
                # command is durably recorded by the collection session.
                after_reset_step(intent, acknowledgement)
        finally:
            with self._command_condition:
                self._active_reset_transaction_id = None

    def reset(
        self,
        *,
        fake: bool = False,
        reset_transaction: Mapping[str, Any] | None = None,
        before_reset_step: Callable[[ResetStepIntent], None] | None = None,
        after_reset_step: Callable[[ResetStepIntent, Mapping[str, Any]], None] | None = None,
    ) -> dm_env.TimeStep:
        if not fake and not self._dry_run:
            if reset_transaction is None:
                if self._require_reset_applied_ack:
                    raise RuntimeError("strict Piper RESET requires a reserved transaction and audit callbacks")
                self._move_to_position(
                    self._reset_position,
                    self._gripper_open,
                    self._reset_move_time,
                )
            else:
                if not self._require_reset_applied_ack:
                    raise RuntimeError("transactional RESET requires reset_applied ACK support")
                if not callable(before_reset_step) or not callable(after_reset_step):
                    raise RuntimeError("transactional RESET requires before/after durability callbacks")
                required = {
                    "reset_transaction_id",
                    "attempt_number",
                    "reset_config_id",
                    "reset_config_hash",
                    "bridge_epoch",
                    "reset_source_session",
                }
                if not isinstance(reset_transaction, Mapping) or set(reset_transaction) != required:
                    raise ValueError("reset_transaction schema mismatch")
                if reset_transaction.get("reset_source_session") != self._reset_source_session:
                    raise ValueError("reset transaction source session differs from this environment")
                self._move_to_position_transactional(
                    reset_transaction_id=str(reset_transaction["reset_transaction_id"]),
                    attempt_number=int(reset_transaction["attempt_number"]),
                    reset_config_id=str(reset_transaction["reset_config_id"]),
                    reset_config_hash=str(reset_transaction["reset_config_hash"]),
                    bridge_epoch=str(reset_transaction["bridge_epoch"]),
                    before_reset_step=before_reset_step,
                    after_reset_step=after_reset_step,
                )
        return dm_env.TimeStep(
            step_type=dm_env.StepType.FIRST,
            reward=self.get_reward(),
            discount=None,
            observation=self.get_observation(),
        )

    # ------------------------------------------------------------------ #
    # Step
    # ------------------------------------------------------------------ #

    def step(self, action: np.ndarray) -> dm_env.TimeStep:
        """
        Apply a 14-dim absolute joint action and return the next timestep.

        action layout and units:
          [left_arm(6 rad), left_grip(1 m), right_arm(6 rad), right_grip(1 m)]

        The openpi server-side AbsoluteActions transform has already converted
        delta actions to absolute targets before this is called.
        """
        action = validate_action14(action)
        self._publish_cmd(action[:SIDE_COMMAND_DIM], action[SIDE_COMMAND_DIM:])
        return dm_env.TimeStep(
            step_type=dm_env.StepType.MID,
            reward=self.get_reward(),
            discount=None,
            observation=self.get_observation(),
        )


def make_real_env(
    init_node: bool,  # noqa: FBT001 - retained for callers shared with Aloha RealEnv
    *,
    reset_position: list[float] | None = None,
    **kwargs,
) -> PiperRealEnv:
    """Factory matching the signature used by AlohaRealEnvironment in env.py."""
    return PiperRealEnv(init_node, reset_position=reset_position, **kwargs)
