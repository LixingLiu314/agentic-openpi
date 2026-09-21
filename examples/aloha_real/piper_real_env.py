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
from collections.abc import Callable
import contextlib
from dataclasses import dataclass
import math
import threading
import time
from typing import Any, ClassVar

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


def _load_ros_bindings() -> _RosBindings:
    try:
        from cv_bridge import CvBridge
        import rospy
        from sensor_msgs.msg import Image
        from sensor_msgs.msg import JointState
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
        self._reset_move_time = float(reset_move_time)
        self._dry_run = bool(dry_run)

        bindings = _load_ros_bindings() if _ros_bindings is None else _ros_bindings
        self._ros = bindings.api
        self._joint_state_type = bindings.joint_state_type
        self._bridge = bindings.bridge_factory()
        self._lock = threading.Lock()
        self._monotonic = _monotonic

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

        self._pub_left = self._ros.Publisher(cmd_left_topic, bindings.joint_state_type, queue_size=10)
        self._pub_right = self._ros.Publisher(cmd_right_topic, bindings.joint_state_type, queue_size=10)
        self._publishers = [self._pub_left, self._pub_right]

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

    def _publish_cmd(self, left_cmd: np.ndarray, right_cmd: np.ndarray) -> None:
        """Publish two validated ``[J1..J6 rad, gripper m]`` commands."""
        left = _validate_side_command(left_cmd, name="left command")
        right = _validate_side_command(right_cmd, name="right command")
        if self._dry_run:
            self._ros.logdebug("[PiperRealEnv] dry_run: suppressed command publish.")
            return
        for pub, cmd in ((self._pub_left, left), (self._pub_right, right)):
            msg = self._joint_state_type()
            msg.header.stamp = self._ros.Time.now()
            msg.name = self._JOINT_NAMES
            msg.position = cmd.tolist()
            pub.publish(msg)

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

    def reset(self, *, fake: bool = False) -> dm_env.TimeStep:
        if not fake and not self._dry_run:
            self._move_to_position(
                self._reset_position,
                self._gripper_open,
                self._reset_move_time,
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
