#!/usr/bin/env python3
"""Supervised Piper puppet driver for the TailRL robot stack.

This file is intentionally executable with the ROS Noetic Python 3.8
interpreter.  Importing it does not import ROS or ``piper_sdk`` and therefore
does not open a CAN interface.  The production dependencies are loaded only
by :func:`main` after the explicit ``--execute`` boundary.

The acknowledgement published by this driver means only that the SDK write
methods returned successfully.  It is *not* evidence that the physical arm
has reached the requested pose; fresh CAN feedback remains the source of
truth for the measured pose.
"""

from __future__ import annotations

# Keep runtime annotations valid in the robot's CPython 3.8 environment.
# ruff: noqa: UP006, UP007, UP035, UP038
import argparse
from contextlib import suppress
from dataclasses import dataclass
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple
import uuid

HEALTH_SCHEMA = "tailrl_piper_puppet_health_v1"
ACK_SCHEMA = "tailrl_piper_puppet_ack_v1"
JOINTS_PER_ARM = 6
ARM_COMMAND_DIM = 7
MILLI_DEGREES_PER_RADIAN = 180_000.0 / math.pi
MICROMETRES_PER_METRE = 1_000_000.0
GRIPPER_COMMAND_MAX_M = 0.1
GRIPPER_FEEDBACK_MAX_M = 0.12
GRIPPER_FLOAT32_TOLERANCE_M = 2e-9
UINT32_MAX = 2**32 - 1
PUPPET_SERIAL_BY_SIDE = {
    "left": "001A00245631511920313857",
    "right": "002200325443571620393433",
}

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
_SOURCE_NAMES = ("joint", "gripper", "status", "low_speed")


class PuppetDriverError(RuntimeError):
    """The driver cannot safely issue another hardware command."""


class _FeedbackNotReadyError(PuppetDriverError):
    """Transient post-connect state: SDK has not received every CAN source."""


class _RoleLock:
    """Process-lifetime nonblocking lock acquired before any SDK/CAN open."""

    def __init__(self, side: str) -> None:
        serial = PUPPET_SERIAL_BY_SIDE[side]
        self.path = f"/tmp/openpi-tailrl-piper-puppet-{side}-{serial}.lock"
        flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        self._fd = os.open(self.path, flags, 0o600)
        try:
            fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(self._fd)
            self._fd = -1
            raise PuppetDriverError(f"{side} puppet role lock is already held for immutable serial {serial}") from exc

    def close(self) -> None:
        if self._fd < 0:
            return
        with suppress(OSError):
            fcntl.flock(self._fd, fcntl.LOCK_UN)
        with suppress(OSError):
            os.close(self._fd)
        self._fd = -1


def verify_can_role(
    side: str,
    can_name: str,
    *,
    sys_class_net: Path = Path("/sys/class/net"),
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> None:
    """Read-only immutable USB-serial check immediately before SDK open."""

    interface_path = sys_class_net / can_name
    if not interface_path.exists():
        raise PuppetDriverError(f"CAN interface does not exist for {side} puppet: {can_name}")
    try:
        result = run(
            ["udevadm", "info", "--query=property", f"--path={interface_path}"],
            check=False,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise PuppetDriverError(f"cannot verify immutable serial for {can_name}: {exc}") from exc
    if result.returncode != 0:
        raise PuppetDriverError(f"udevadm could not verify immutable serial for {can_name}")
    serial = ""
    for line in result.stdout.splitlines():
        key, separator, value = line.partition("=")
        if separator and key == "ID_SERIAL_SHORT":
            serial = value.strip()
            break
    expected = PUPPET_SERIAL_BY_SIDE[side]
    if serial != expected:
        shown = serial or "missing"
        raise PuppetDriverError(
            f"{side} puppet CAN {can_name} has USB serial {shown}, expected immutable serial {expected}"
        )


@dataclass(frozen=True)
class DriverConfig:
    side: str
    can_name: str
    node_name: str
    command_topic: str
    feedback_topic: str
    health_topic: str
    ack_topic: str
    speed_percent: int = 100
    control_rate_hz: float = 100.0
    minimum_feedback_hz: float = 60.0
    minimum_diagnostic_hz: float = 0.0
    feedback_timeout_seconds: float = 0.1
    diagnostic_timeout_seconds: float = 1.0
    command_timeout_seconds: float = 0.1
    initialization_timeout_seconds: float = 5.0
    initialization_poll_seconds: float = 0.01
    health_rate_hz: float = 20.0
    gripper_effort: int = 1000

    def __post_init__(self) -> None:
        if self.side not in ("left", "right"):
            raise ValueError("side must be 'left' or 'right'")
        for name in ("can_name", "node_name"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip() or "/" in value:
                raise ValueError(f"{name} must be a non-empty basename")
        topics = (self.command_topic, self.feedback_topic, self.health_topic, self.ack_topic)
        if any(not isinstance(topic, str) or not topic.startswith("/") for topic in topics):
            raise ValueError("driver topics must be non-empty absolute ROS names")
        if len(set(topics)) != len(topics):
            raise ValueError("driver topics must be distinct")
        if isinstance(self.speed_percent, bool) or not isinstance(self.speed_percent, int):
            raise ValueError("speed_percent must be an integer")
        if not 1 <= self.speed_percent <= 100:
            raise ValueError("speed_percent must be in [1, 100]")
        if isinstance(self.gripper_effort, bool) or not isinstance(self.gripper_effort, int):
            raise ValueError("gripper_effort must be an integer")
        if not 0 <= self.gripper_effort <= 5000:
            raise ValueError("gripper_effort must be in [0, 5000]")
        for name in (
            "control_rate_hz",
            "minimum_feedback_hz",
            "diagnostic_timeout_seconds",
            "feedback_timeout_seconds",
            "command_timeout_seconds",
            "initialization_timeout_seconds",
            "initialization_poll_seconds",
            "health_rate_hz",
        ):
            value = _finite_float(getattr(self, name), name)
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if not math.isclose(self.control_rate_hz, 100.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("Piper puppet control_rate_hz must be exactly 100")
        if self.minimum_feedback_hz < 60.0:
            raise ValueError("minimum_feedback_hz must be at least 60")
        if not math.isfinite(self.minimum_diagnostic_hz) or self.minimum_diagnostic_hz < 0:
            raise ValueError("minimum_diagnostic_hz must be finite and non-negative")
        if self.health_rate_hz > self.control_rate_hz:
            raise ValueError("health_rate_hz cannot exceed control_rate_hz")


@dataclass(frozen=True)
class PuppetDiagnostics:
    ctrl_mode: int
    teach_status: int
    arm_status: int
    err_code: int
    motor_enabled: Tuple[bool, ...]
    motor_can_ids: Tuple[int, ...]
    motor_faults: Tuple[Tuple[str, ...], ...]
    gripper_enabled: bool
    gripper_faults: Tuple[str, ...]
    fault: str


@dataclass(frozen=True)
class PuppetFeedbackSample:
    joints_rad: Tuple[float, ...]
    gripper_m: float
    gripper_effort: float
    source_timestamps: Mapping[str, float]
    source_rates_hz: Mapping[str, float]
    source_receipts: Mapping[str, float]
    diagnostics: PuppetDiagnostics


@dataclass(frozen=True)
class PuppetCommand:
    session_id: str
    sequence: int
    values: Tuple[float, ...]
    receipt_timestamp: float


@dataclass(frozen=True)
class DriverHealth:
    schema_version: str
    boot_id: str
    side: str
    state: str
    healthy: bool
    fault: str
    watchdog_holding: bool
    source_timestamps: Mapping[str, float]
    source_rates_hz: Mapping[str, float]
    ctrl_mode: int
    teach_status: int
    arm_status: int
    err_code: int
    motor_enabled: Tuple[bool, ...]
    motor_can_ids: Tuple[int, ...]
    motor_faults: Tuple[Tuple[str, ...], ...]
    gripper_enabled: bool
    gripper_faults: Tuple[str, ...]
    last_command_sequence: int
    last_applied_sequence: int
    command_session_id: str

    def as_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "boot_id": self.boot_id,
            "side": self.side,
            "state": self.state,
            "healthy": self.healthy,
            "fault": self.fault,
            "watchdog_holding": self.watchdog_holding,
            "source_timestamps": dict(self.source_timestamps),
            "source_rates_hz": dict(self.source_rates_hz),
            "ctrl_mode": self.ctrl_mode,
            "teach_status": self.teach_status,
            "arm_status": self.arm_status,
            "err_code": self.err_code,
            "motor_enabled": list(self.motor_enabled),
            "motor_can_ids": list(self.motor_can_ids),
            "motor_faults": [list(faults) for faults in self.motor_faults],
            "gripper_enabled": self.gripper_enabled,
            "gripper_faults": list(self.gripper_faults),
            "last_command_sequence": self.last_command_sequence,
            "last_applied_sequence": self.last_applied_sequence,
            "command_session_id": self.command_session_id,
            "ack_semantics": "piper_sdk_write_returned_without_exception_not_physical_settle",
        }


@dataclass(frozen=True)
class DriverCycle:
    feedback: Optional[PuppetFeedbackSample]
    health: DriverHealth
    ack_sequence: Optional[int]
    ack_session_id: Optional[str]


class PiperPuppetDriver:
    """Single-threaded SDK owner with a command watchdog and latched faults."""

    def __init__(
        self,
        config: DriverConfig,
        *,
        sdk_factory: Optional[Callable[..., Any]] = None,
        role_lock_factory: Callable[[str], Any] = _RoleLock,
        role_verifier: Callable[[str, str], None] = verify_can_role,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(config, DriverConfig):
            raise TypeError("config must be DriverConfig")
        self.config = config
        self._clock = clock
        self._lock = threading.RLock()
        self._boot_id = uuid.uuid4().hex
        self._closed = False
        self._initialized = False
        self._fault = ""
        self._state = "ATTACHING"
        self._latest_snapshot: Optional[PuppetFeedbackSample] = None
        self._latest_command: Optional[PuppetCommand] = None
        self._command_session_id = ""
        self._last_applied_sequence = 0
        self._last_source_timestamp: Dict[str, float] = {}
        self._source_receipt: Dict[str, float] = {}
        self._last_published_timestamp: Dict[str, float] = {}
        self._hold_target: Optional[Tuple[float, ...]] = None
        self._watchdog_holding = True

        # The immutable role lock closes the ps-preflight TOCTOU window.  It is
        # held for the entire SDK lifetime and acquired before even creating a
        # C_PiperInterface object, so lock contention is a zero-CAN-write path.
        self._role_lock = role_lock_factory(config.side)
        try:
            role_verifier(config.side, config.can_name)
            factory = sdk_factory or _load_sdk_factory()
            self._sdk = factory(can_name=config.can_name, can_auto_init=False)
            self._sdk.ConnectPort(piper_init=False)
        except Exception as exc:
            sdk = getattr(self, "_sdk", None)
            if sdk is not None:
                with suppress(Exception):
                    sdk.DisconnectPort()
            self._role_lock.close()
            raise PuppetDriverError(f"failed to connect {config.side} puppet on {config.can_name}: {exc}") from exc

    @property
    def fault(self) -> str:
        with self._lock:
            return self._fault

    @property
    def initialized(self) -> bool:
        with self._lock:
            return self._initialized

    def receive_command(
        self,
        sequence: int,
        values: Sequence[float],
        receipt_timestamp: Optional[float] = None,
        session_id: str = "test-session",
    ) -> None:
        """Store a ROS command; SDK writes remain confined to :meth:`step`."""

        seq = _sequence(sequence)
        session = _session_id(session_id)
        command = _validate_arm_command(values)
        receipt = _clock_value(self._clock() if receipt_timestamp is None else receipt_timestamp)
        with self._lock:
            self._ensure_open()
            if self._fault:
                raise PuppetDriverError(f"driver is fail-closed: {self._fault}")
            previous = self._latest_command
            if self._command_session_id and session != self._command_session_id:
                previous_is_stale = previous is None or (
                    receipt - previous.receipt_timestamp > self.config.command_timeout_seconds
                )
                if not self._watchdog_holding or not previous_is_stale:
                    self._trip(
                        "new command session is forbidden until the old session is stale and measured-pose HOLD is active"
                    )
                    raise PuppetDriverError(self._fault)
                self._latest_command = None
                self._last_applied_sequence = 0
                previous = None
            self._command_session_id = session
            if previous is not None and seq == previous.sequence and command == previous.values:
                # A byte-identical ROS retry is idempotent.  It does not renew
                # the watchdog receipt and cannot keep an abandoned command
                # alive indefinitely.
                return
            if previous is not None and seq <= previous.sequence:
                self._trip(f"command sequence must strictly increase (received {seq}, previous {previous.sequence})")
                raise PuppetDriverError(self._fault)
            self._latest_command = PuppetCommand(session, seq, command, receipt)

    def reject_command(self, reason: str) -> None:
        with self._lock:
            self._trip(f"invalid ROS command: {reason!s}")

    def initialize(
        self,
        *,
        sleep: Callable[[float], None] = time.sleep,
    ) -> PuppetFeedbackSample:
        """Latch current feedback before enabling, without commanding zero.

        No ``MotionCtrl_2``, ``JointCtrl``, ``GripperCtrl``, or ``EnableArm``
        call is made until all four SDK sources have advanced beyond an
        initial complete snapshot, report sufficient rate, and pass fault,
        teaching, and partial-enable checks.
        """

        with self._lock:
            self._ensure_open()
            if self._initialized:
                if self._latest_snapshot is None:
                    raise PuppetDriverError("initialized driver has no feedback snapshot")
                return self._latest_snapshot
            if self._fault:
                raise PuppetDriverError(f"driver is fail-closed: {self._fault}")
            self._state = "INITIALIZING"

        try:
            ready = self._wait_for_precommand_sample(sleep)
            latched = (*ready.joints_rad, min(ready.gripper_m, GRIPPER_COMMAND_MAX_M))
            with self._lock:
                self._hold_target = latched

            # The target written before EnableArm is the measured pose/opening,
            # never an implicit zero or reset pose.
            self._write_target(latched)
            if not all(ready.diagnostics.motor_enabled):
                self._sdk.EnableArm(7)

            enabled = self._wait_for_enabled_sample(latched, sleep)
            enabled = self._stabilize_enabled_target(latched, enabled, sleep)
            with self._lock:
                self._latest_snapshot = enabled
                self._initialized = True
                self._state = "HOLD"
                self._watchdog_holding = True
                self._hold_target = (*enabled.joints_rad, min(enabled.gripper_m, GRIPPER_COMMAND_MAX_M))
            return enabled
        except Exception as exc:
            with self._lock:
                self._trip(f"initialization failed: {exc}")
            if isinstance(exc, PuppetDriverError):
                raise
            raise PuppetDriverError(f"initialization failed: {exc}") from exc

    def step(self) -> DriverCycle:
        """Run one 100 Hz feedback, safety, watchdog, and SDK-write cycle."""

        with self._lock:
            self._ensure_open()
            if not self._initialized:
                raise PuppetDriverError("driver must be explicitly initialized before step")
            if self._fault:
                return DriverCycle(None, self.health(), None, None)

        try:
            snapshot = self._poll_feedback()
            now = _clock_value(self._clock())
            self._validate_runtime_sample(snapshot, now)
            feedback = self._feedback_if_new(snapshot)

            with self._lock:
                command = self._latest_command
                command_fresh = command is not None and 0.0 <= now - command.receipt_timestamp <= (
                    self.config.command_timeout_seconds
                )
                if command_fresh:
                    target = command.values
                    self._watchdog_holding = False
                    self._state = "COMMAND"
                else:
                    if not self._watchdog_holding or self._hold_target is None:
                        # Latch measured, fresh feedback at the watchdog edge;
                        # do not reuse the last requested target.
                        self._hold_target = (*snapshot.joints_rad, min(snapshot.gripper_m, GRIPPER_COMMAND_MAX_M))
                    target = self._hold_target
                    self._watchdog_holding = True
                    self._state = "HOLD"

            if target is None:
                raise PuppetDriverError("watchdog has no fresh measured pose to hold")
            self._write_target(target)

            ack = None
            if command_fresh and command is not None:
                with self._lock:
                    if command.sequence > self._last_applied_sequence:
                        self._last_applied_sequence = command.sequence
                        ack = command.sequence
            return DriverCycle(feedback, self.health(), ack, None if ack is None else command.session_id)
        except Exception as exc:
            with self._lock:
                self._trip(f"runtime safety failure: {exc}")
            return DriverCycle(None, self.health(), None, None)

    def health(self) -> DriverHealth:
        with self._lock:
            snapshot = self._latest_snapshot
            diagnostics = None if snapshot is None else snapshot.diagnostics
            source_timestamps = {} if snapshot is None else dict(snapshot.source_timestamps)
            source_rates = {} if snapshot is None else dict(snapshot.source_rates_hz)
            return DriverHealth(
                schema_version=HEALTH_SCHEMA,
                boot_id=self._boot_id,
                side=self.config.side,
                state="FAULT" if self._fault else self._state,
                healthy=self._initialized and not bool(self._fault),
                fault=self._fault,
                watchdog_holding=self._watchdog_holding,
                source_timestamps=source_timestamps,
                source_rates_hz=source_rates,
                ctrl_mode=0 if diagnostics is None else diagnostics.ctrl_mode,
                teach_status=0 if diagnostics is None else diagnostics.teach_status,
                arm_status=0 if diagnostics is None else diagnostics.arm_status,
                err_code=0 if diagnostics is None else diagnostics.err_code,
                motor_enabled=() if diagnostics is None else diagnostics.motor_enabled,
                motor_can_ids=() if diagnostics is None else diagnostics.motor_can_ids,
                motor_faults=() if diagnostics is None else diagnostics.motor_faults,
                gripper_enabled=False if diagnostics is None else diagnostics.gripper_enabled,
                gripper_faults=() if diagnostics is None else diagnostics.gripper_faults,
                last_command_sequence=0 if self._latest_command is None else self._latest_command.sequence,
                last_applied_sequence=self._last_applied_sequence,
                command_session_id=self._command_session_id,
            )

    def close(self) -> None:
        """Best-effort measured-pose hold, then disconnect without disabling.

        A process exit must not leave a still-connected controller pursuing the
        last (possibly distant) command.  We therefore issue exactly one hold
        at the latest *measured* pose when, and only when, every source remains
        fresh and healthy.  Stale/faulted feedback is a zero-write path because
        manufacturing a hold from cached data would be less safe than simply
        disconnecting.  ``DisableArm`` is deliberately never used here: an
        uncommanded disable can let a loaded arm fall.
        """

        with self._lock:
            if self._closed:
                return
            snapshot = self._latest_snapshot
            if self._initialized and not self._fault and snapshot is not None:
                try:
                    now = _clock_value(self._clock())
                    self._validate_runtime_sample(snapshot, now)
                    measured_hold = (
                        *snapshot.joints_rad,
                        min(snapshot.gripper_m, GRIPPER_COMMAND_MAX_M),
                    )
                    self._write_target(measured_hold)
                    self._hold_target = measured_hold
                    self._watchdog_holding = True
                except Exception:
                    # Shutdown remains best-effort.  In particular, never
                    # substitute a cached target after a freshness failure.
                    pass
            self._closed = True
            self._state = "CLOSED"
            with suppress(Exception):
                self._sdk.DisconnectPort()
            with suppress(Exception):
                self._role_lock.close()

    def _wait_for_precommand_sample(self, sleep: Callable[[float], None]) -> PuppetFeedbackSample:
        deadline = _clock_value(self._clock()) + self.config.initialization_timeout_seconds
        baseline: Optional[Mapping[str, float]] = None
        last_reason = "SDK sources did not produce a complete snapshot"
        while True:
            try:
                snapshot = self._poll_feedback()
            except _FeedbackNotReadyError as exc:
                last_reason = str(exc)
                if _clock_value(self._clock()) >= deadline:
                    raise PuppetDriverError(last_reason) from exc
                sleep(self.config.initialization_poll_seconds)
                continue
            self._validate_precommand_safety(snapshot)
            if baseline is None:
                baseline = dict(snapshot.source_timestamps)
                last_reason = "SDK sources did not all advance after attach"
            else:
                all_advanced = all(snapshot.source_timestamps[name] > baseline[name] for name in _SOURCE_NAMES)
                rates_ready = self._rates_ready(snapshot)
                now = _clock_value(self._clock())
                fresh = all(
                    0.0 <= now - snapshot.source_receipts[name] <= self._source_timeout(name) for name in _SOURCE_NAMES
                )
                if all_advanced and rates_ready and fresh:
                    return snapshot
                if not rates_ready:
                    last_reason = f"SDK feedback rates did not become > {self.config.minimum_feedback_hz:.1f} Hz"
                elif not all_advanced:
                    last_reason = "SDK sources did not all advance after attach"
                else:
                    last_reason = "SDK feedback did not become fresh"
            if _clock_value(self._clock()) >= deadline:
                raise PuppetDriverError(last_reason)
            sleep(self.config.initialization_poll_seconds)

    def _wait_for_enabled_sample(
        self,
        target: Tuple[float, ...],
        sleep: Callable[[float], None],
    ) -> PuppetFeedbackSample:
        deadline = _clock_value(self._clock()) + self.config.initialization_timeout_seconds
        initial_timestamps = dict(self._latest_snapshot.source_timestamps) if self._latest_snapshot else {}
        last_reason = "enable feedback did not arrive"
        while True:
            now = _clock_value(self._clock())
            if now >= deadline:
                raise PuppetDriverError(last_reason)
            sleep(min(max(self.config.initialization_poll_seconds, 0.1), deadline - now))
            try:
                snapshot = self._poll_feedback()
            except _FeedbackNotReadyError as exc:
                last_reason = str(exc)
                if _clock_value(self._clock()) >= deadline:
                    raise PuppetDriverError(last_reason) from exc
                continue
            self._validate_precommand_safety(snapshot)
            now = _clock_value(self._clock())
            fresh = all(
                0.0 <= now - snapshot.source_receipts[name] <= self._source_timeout(name) for name in _SOURCE_NAMES
            )
            rates_ready = self._rates_ready(snapshot)
            advanced = not initial_timestamps or all(
                snapshot.source_timestamps[name] > initial_timestamps.get(name, -1.0) for name in _SOURCE_NAMES
            )
            diagnostics = snapshot.diagnostics
            if (
                advanced
                and fresh
                and rates_ready
                and all(diagnostics.motor_enabled)
                and diagnostics.gripper_enabled
                and diagnostics.ctrl_mode == 0x01
            ):
                return snapshot
            if not all(diagnostics.motor_enabled):
                last_reason = "all six joint motors did not become enabled"
            elif not diagnostics.gripper_enabled:
                last_reason = "gripper did not become enabled"
            elif diagnostics.ctrl_mode != 0x01:
                last_reason = "controller did not enter CAN control mode"
            elif not rates_ready:
                last_reason = "SDK feedback rates did not remain above threshold"
            elif not advanced or not fresh:
                last_reason = "fresh post-enable feedback did not arrive"
            if _clock_value(self._clock()) >= deadline:
                raise PuppetDriverError(last_reason)
            # Reassert only the already-latched measured pose/opening.  Never
            # replace it with zero while enable feedback is warming up.
            if not all(diagnostics.motor_enabled):
                try:
                    self._sdk.EnableArm(7)
                except Exception as exc:
                    raise PuppetDriverError(f"EnableArm(7) retry failed: {exc}") from exc
            self._write_target(target)

    def _stabilize_enabled_target(
        self,
        target: Tuple[float, ...],
        initial: PuppetFeedbackSample,
        sleep: Callable[[float], None],
    ) -> PuppetFeedbackSample:
        """Reassert latched MoveJ/gripper three times after enable feedback."""

        deadline = _clock_value(self._clock()) + self.config.initialization_timeout_seconds
        latest = initial
        for index in range(3):
            self._write_target(target)
            if index == 2:
                break
            now = _clock_value(self._clock())
            if now >= deadline:
                raise PuppetDriverError("post-enable stabilization timed out")
            sleep(min(max(self.config.initialization_poll_seconds, 0.1), deadline - now))
            latest = self._poll_feedback()
            self._validate_runtime_sample(latest, _clock_value(self._clock()))
        return latest

    def _poll_feedback(self) -> PuppetFeedbackSample:
        try:
            wrappers = {
                "joint": self._sdk.GetArmJointMsgs(),
                "gripper": self._sdk.GetArmGripperMsgs(),
                "status": self._sdk.GetArmStatus(),
                "low_speed": self._sdk.GetArmLowSpdInfoMsgs(),
            }
        except Exception as exc:
            raise PuppetDriverError(f"SDK feedback read failed: {exc}") from exc

        receipt = _clock_value(self._clock())
        source_timestamps = {}
        source_rates = {}
        for name, wrapper in wrappers.items():
            timestamp = _source_timestamp_or_not_ready(getattr(wrapper, "time_stamp", None), name)
            rate = _nonnegative_float(getattr(wrapper, "Hz", None), f"{name} SDK rate")
            previous = self._last_source_timestamp.get(name)
            if previous is not None and timestamp < previous:
                raise PuppetDriverError(f"{name} SDK timestamp moved backwards ({timestamp} < {previous})")
            if previous is None or timestamp > previous:
                self._last_source_timestamp[name] = timestamp
                self._source_receipt[name] = receipt
            source_timestamps[name] = timestamp
            source_rates[name] = rate
        if any(name not in self._source_receipt for name in _SOURCE_NAMES):
            raise PuppetDriverError("SDK feedback sources are incomplete")

        try:
            joints = tuple(
                float(getattr(wrappers["joint"].joint_state, f"joint_{index}")) / MILLI_DEGREES_PER_RADIAN
                for index in range(1, 7)
            )
            _validate_joints(joints)
            gripper_state = wrappers["gripper"].gripper_state
            gripper_m = _feedback_gripper(float(gripper_state.grippers_angle) / MICROMETRES_PER_METRE)
            gripper_effort = _finite_float(gripper_state.grippers_effort, "gripper effort") / 1000.0
            status = wrappers["status"].arm_status
            diagnostics = _diagnostics(status, wrappers["low_speed"], gripper_state)
        except (AttributeError, TypeError, ValueError) as exc:
            raise PuppetDriverError(f"SDK feedback schema is invalid: {exc}") from exc

        snapshot = PuppetFeedbackSample(
            joints_rad=joints,
            gripper_m=gripper_m,
            gripper_effort=gripper_effort,
            source_timestamps=source_timestamps,
            source_rates_hz=source_rates,
            source_receipts=dict(self._source_receipt),
            diagnostics=diagnostics,
        )
        with self._lock:
            self._latest_snapshot = snapshot
        return snapshot

    def _validate_precommand_safety(self, snapshot: PuppetFeedbackSample) -> None:
        diagnostics = snapshot.diagnostics
        if diagnostics.fault:
            raise PuppetDriverError(diagnostics.fault)
        if diagnostics.ctrl_mode == 0x02 or diagnostics.teach_status == 0x01:
            raise PuppetDriverError("puppet is in active teach/gravity-compensation mode")
        enabled_count = sum(diagnostics.motor_enabled)
        if enabled_count not in (0, JOINTS_PER_ARM):
            raise PuppetDriverError(f"puppet joint motors are only partially enabled ({enabled_count}/6)")

    def _validate_runtime_sample(self, snapshot: PuppetFeedbackSample, now: float) -> None:
        self._validate_precommand_safety(snapshot)
        diagnostics = snapshot.diagnostics
        if not all(diagnostics.motor_enabled):
            raise PuppetDriverError("one or more puppet joint motors are disabled")
        if not diagnostics.gripper_enabled:
            raise PuppetDriverError("puppet gripper is disabled")
        if diagnostics.ctrl_mode != 0x01:
            raise PuppetDriverError(f"puppet ctrl_mode is {diagnostics.ctrl_mode}, expected CAN mode 1")
        for name in _SOURCE_NAMES:
            age = now - snapshot.source_receipts[name]
            if age < -1e-6:
                raise PuppetDriverError(f"{name} SDK receipt is in the future")
            if age > self._source_timeout(name):
                raise PuppetDriverError(f"{name} SDK feedback is stale ({age:.3f}s)")
            rate = snapshot.source_rates_hz[name]
            minimum_rate = self._source_minimum_rate(name)
            if rate <= minimum_rate:
                raise PuppetDriverError(f"{name} SDK feedback rate {rate:.1f} Hz is not > {minimum_rate:.1f} Hz")

    def _rates_ready(self, snapshot: PuppetFeedbackSample) -> bool:
        return all(snapshot.source_rates_hz[name] > self._source_minimum_rate(name) for name in _SOURCE_NAMES)

    def _source_minimum_rate(self, name: str) -> float:
        return self.config.minimum_feedback_hz if name in ("joint", "gripper") else self.config.minimum_diagnostic_hz

    def _source_timeout(self, name: str) -> float:
        return (
            self.config.feedback_timeout_seconds
            if name in ("joint", "gripper")
            else self.config.diagnostic_timeout_seconds
        )

    def _feedback_if_new(self, snapshot: PuppetFeedbackSample) -> Optional[PuppetFeedbackSample]:
        # A 7-D JointState combines joints and gripper, so publish it only once
        # both real CAN source timestamps have advanced since the last publish.
        if not all(
            snapshot.source_timestamps[name] > self._last_published_timestamp.get(name, -1.0)
            for name in ("joint", "gripper")
        ):
            return None
        for name in ("joint", "gripper"):
            self._last_published_timestamp[name] = snapshot.source_timestamps[name]
        return snapshot

    def _write_target(self, values: Sequence[float]) -> None:
        command = _validate_arm_command(values)
        joints = tuple(round(value * MILLI_DEGREES_PER_RADIAN) for value in command[:6])
        gripper = round(command[6] * MICROMETRES_PER_METRE)
        try:
            self._sdk.MotionCtrl_2(0x01, 0x01, self.config.speed_percent, 0x00)
            self._sdk.JointCtrl(*joints)
            self._sdk.GripperCtrl(gripper, self.config.gripper_effort, 0x01, 0x00)
        except Exception as exc:
            raise PuppetDriverError(f"SDK target write failed: {exc}") from exc

    def _trip(self, reason: str) -> None:
        if not self._fault:
            self._fault = str(reason).strip() or "unspecified puppet driver fault"
        self._state = "FAULT"

    def _ensure_open(self) -> None:
        if self._closed:
            raise PuppetDriverError("driver is closed")


@dataclass(frozen=True)
class RosBindings:
    api: Any
    joint_state_type: Any
    string_type: Any
    uint64_type: Any


def _load_ros_bindings() -> RosBindings:
    try:
        import rospy
        from sensor_msgs.msg import JointState
        from std_msgs.msg import String
        from std_msgs.msg import UInt64
    except ImportError as exc:  # pragma: no cover - robot dependency
        raise PuppetDriverError("rospy, sensor_msgs, and std_msgs are required") from exc
    return RosBindings(rospy, JointState, String, UInt64)


def _load_sdk_factory() -> Callable[..., Any]:
    try:
        from piper_sdk import C_PiperInterface
    except ImportError as exc:  # pragma: no cover - robot dependency
        raise PuppetDriverError("piper_sdk is required") from exc
    return C_PiperInterface


class RosPuppetDriverNode:
    """Thin ROS transport around :class:`PiperPuppetDriver`."""

    def __init__(
        self,
        config: DriverConfig,
        *,
        bindings: Optional[RosBindings] = None,
        sdk_factory: Optional[Callable[..., Any]] = None,
        role_lock_factory: Callable[[str], Any] = _RoleLock,
        role_verifier: Callable[[str, str], None] = verify_can_role,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self._bindings = bindings or _load_ros_bindings()
        self._ros = self._bindings.api
        self._clock = clock
        self._closed = False
        self._feedback_sequence = 0
        self._last_health_publish = float("-inf")
        self._last_health_payload = ""
        self._handles = []
        # Acquire the immutable role lock and verify the USB serial before a
        # fixed ROS node name is registered.  Otherwise a duplicate process
        # could make ROS master evict the healthy owner and only then discover
        # that it cannot acquire the CAN lock.
        self._controller = PiperPuppetDriver(
            config,
            sdk_factory=sdk_factory,
            role_lock_factory=role_lock_factory,
            role_verifier=role_verifier,
            clock=clock,
        )
        try:
            if not _ros_is_initialized(self._ros):
                self._ros.init_node(config.node_name, anonymous=False, disable_signals=True)
            self._feedback_pub = self._ros.Publisher(
                config.feedback_topic,
                self._bindings.joint_state_type,
                queue_size=1,
            )
            self._health_pub = self._ros.Publisher(config.health_topic, self._bindings.string_type, queue_size=1)
            self._ack_pub = self._ros.Publisher(config.ack_topic, self._bindings.string_type, queue_size=10)
            self._handles.extend((self._feedback_pub, self._health_pub, self._ack_pub))
            subscriber = self._ros.Subscriber(
                config.command_topic,
                self._bindings.joint_state_type,
                self._command_callback,
                queue_size=1,
                tcp_nodelay=True,
            )
            self._handles.append(subscriber)
        except Exception:
            self.close()
            raise

    @property
    def controller(self) -> PiperPuppetDriver:
        return self._controller

    def initialize(self, *, sleep: Callable[[float], None] = time.sleep) -> None:
        try:
            self._controller.initialize(sleep=sleep)
        finally:
            self._publish_health(force=True)

    def spin_once(self) -> DriverCycle:
        cycle = self._controller.step()
        if cycle.feedback is not None:
            self._publish_feedback(cycle.feedback)
        if cycle.ack_sequence is not None:
            message = self._bindings.string_type()
            message.data = json.dumps(
                {
                    "schema_version": ACK_SCHEMA,
                    "driver_boot_id": cycle.health.boot_id,
                    "command_session_id": cycle.ack_session_id,
                    "sequence": cycle.ack_sequence,
                    "ack_semantics": "piper_sdk_write_returned_without_exception_not_physical_settle",
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            self._ack_pub.publish(message)
        self._publish_health(force=not cycle.health.healthy)
        return cycle

    def run(self, *, stop_requested: Optional[Callable[[], bool]] = None) -> None:
        self.initialize()
        rate = self._ros.Rate(self.config.control_rate_hz)
        try:
            should_stop = stop_requested or (lambda: False)
            while not self._ros.is_shutdown() and not should_stop():
                cycle = self.spin_once()
                if not cycle.health.healthy:
                    raise PuppetDriverError(cycle.health.fault or "puppet driver became unhealthy")
                rate.sleep()
        finally:
            self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for handle in self._handles:
            with suppress(Exception):
                handle.unregister()
        self._controller.close()

    def _command_callback(self, message: Any) -> None:
        try:
            header = getattr(message, "header", None)
            sequence = getattr(header, "seq", 0)
            session_id = getattr(header, "frame_id", "")
            self._controller.receive_command(sequence, message.position, self._clock(), session_id)
        except Exception as exc:
            self._controller.reject_command(str(exc))
            self._publish_health(force=True)

    def _publish_feedback(self, snapshot: PuppetFeedbackSample) -> None:
        self._feedback_sequence += 1
        message = self._bindings.joint_state_type()
        message.header.seq = self._feedback_sequence
        # python-can supplies the kernel CAN receipt timestamp.  Do not replace
        # it with rospy.Time.now(), which would make an SDK cache look fresh.
        source_stamp = min(snapshot.source_timestamps["joint"], snapshot.source_timestamps["gripper"])
        message.header.stamp = self._ros.Time.from_sec(source_stamp)
        message.header.frame_id = f"piper_{self.config.side}_real_can_feedback"
        message.name = [f"joint{index}" for index in range(7)]
        message.position = [*snapshot.joints_rad, snapshot.gripper_m]
        message.velocity = [0.0] * 7
        message.effort = [0.0] * 6 + [snapshot.gripper_effort]
        self._feedback_pub.publish(message)

    def _publish_health(self, *, force: bool) -> None:
        now = _clock_value(self._clock())
        health = self._controller.health()
        payload = json.dumps(health.as_dict(), sort_keys=True, separators=(",", ":"))
        due = now - self._last_health_publish >= 1.0 / self.config.health_rate_hz
        if not force and not due and payload == self._last_health_payload:
            return
        message = self._bindings.string_type()
        message.data = payload
        self._health_pub.publish(message)
        self._last_health_publish = now
        self._last_health_payload = payload


def _diagnostics(status: Any, low_speed: Any, gripper_state: Any) -> PuppetDiagnostics:
    ctrl_mode = int(status.ctrl_mode)
    teach_status = int(status.teach_status)
    arm_status = int(status.arm_status)
    err_code = int(status.err_code)
    motor_enabled = []
    motor_can_ids = []
    motor_faults = []
    fault_parts = []
    for index in range(1, 7):
        motor = getattr(low_speed, f"motor_{index}")
        can_id = int(motor.can_id)
        expected_can_id = 0x260 + index
        motor_can_ids.append(can_id)
        if can_id != expected_can_id:
            fault_parts.append(f"motor{index}:missing_can_id_0x{expected_can_id:03X}")
        foc = motor.foc_status
        enabled = bool(foc.driver_enable_status)
        motor_enabled.append(enabled)
        faults = tuple(name for name in _DRIVER_FAULT_FIELDS if bool(getattr(foc, name, False)))
        motor_faults.append(faults)
        if faults:
            fault_parts.append("motor{}:{}".format(index, ",".join(faults)))

    gripper_foc = gripper_state.foc_status
    gripper_enabled = bool(gripper_foc.driver_enable_status)
    gripper_faults = tuple(name for name in _GRIPPER_FAULT_FIELDS if bool(getattr(gripper_foc, name, False)))
    if gripper_faults:
        fault_parts.append("gripper:{}".format(",".join(gripper_faults)))
    if arm_status != 0:
        fault_parts.append(f"arm_status=0x{arm_status:02X}")
    if err_code:
        fault_parts.append(f"err_code=0x{err_code:04X}")
    return PuppetDiagnostics(
        ctrl_mode=ctrl_mode,
        teach_status=teach_status,
        arm_status=arm_status,
        err_code=err_code,
        motor_enabled=tuple(motor_enabled),
        motor_can_ids=tuple(motor_can_ids),
        motor_faults=tuple(motor_faults),
        gripper_enabled=gripper_enabled,
        gripper_faults=gripper_faults,
        fault="; ".join(fault_parts),
    )


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite")
    return converted


def _nonnegative_float(value: Any, name: str) -> float:
    converted = _finite_float(value, name)
    if converted < 0:
        raise ValueError(f"{name} must be non-negative")
    return converted


def _clock_value(value: Any) -> float:
    return _nonnegative_float(value, "monotonic clock")


def _source_timestamp_or_not_ready(value: Any, name: str) -> float:
    if value is None:
        raise _FeedbackNotReadyError(f"{name} SDK source is not initialized")
    converted = _finite_float(value, f"{name} SDK timestamp")
    if converted == 0:
        raise _FeedbackNotReadyError(f"{name} SDK timestamp is not initialized")
    if converted < 0:
        raise PuppetDriverError(f"{name} SDK timestamp is negative")
    return converted


def _sequence(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= UINT32_MAX:
        raise ValueError("command header.seq must be an integer in [1, 2^32-1]")
    return value


def _session_id(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("command header.frame_id must carry a session string")
    session = value.strip()
    prefix = "tailrl_bridge_command:"
    if session == "test-session":
        return session
    if not session.startswith(prefix) or len(session) <= len(prefix) or len(session) > 160:
        raise ValueError("command header.frame_id must use tailrl_bridge_command:<session>")
    if any(
        character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789:_-." for character in session
    ):
        raise ValueError("command session contains unsafe characters")
    return session


def _validate_joints(values: Sequence[float]) -> Tuple[float, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or len(values) != JOINTS_PER_ARM:
        raise ValueError("joint vector must contain exactly six values")
    converted = tuple(_finite_float(value, "joint") for value in values)
    if any(abs(value) > 2.0 * math.pi for value in converted):
        raise ValueError("joint values must be radians within [-2*pi, 2*pi]")
    return converted


def _validate_arm_command(values: Sequence[float]) -> Tuple[float, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or len(values) != ARM_COMMAND_DIM:
        raise ValueError("puppet command must contain six joints and one gripper")
    joints = _validate_joints(values[:6])
    gripper = _finite_float(values[6], "gripper command")
    if not 0.0 <= gripper <= GRIPPER_COMMAND_MAX_M + GRIPPER_FLOAT32_TOLERANCE_M:
        raise ValueError("gripper command must be metres within [0, 0.1]")
    return (*joints, min(gripper, GRIPPER_COMMAND_MAX_M))


def _feedback_gripper(value: float) -> float:
    converted = _finite_float(value, "gripper feedback")
    if not 0.0 <= converted <= GRIPPER_FEEDBACK_MAX_M:
        raise ValueError("gripper feedback must be metres within [0, 0.12]")
    return converted


def _ros_is_initialized(ros: Any) -> bool:
    core = getattr(ros, "core", None)
    checker = getattr(core, "is_initialized", None)
    return bool(checker()) if callable(checker) else False


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Supervised TailRL Piper puppet driver")
    parser.add_argument("--execute", action="store_true", help="open CAN and run after safety initialization")
    parser.add_argument("--side", choices=("left", "right"), required=True)
    parser.add_argument("--can-name", required=True)
    parser.add_argument("--node-name", required=True)
    parser.add_argument("--command-topic", required=True)
    parser.add_argument("--feedback-topic", required=True)
    parser.add_argument("--health-topic", required=True)
    parser.add_argument("--ack-topic", required=True)
    parser.add_argument("--speed-percent", type=int, default=100)
    parser.add_argument("--minimum-feedback-hz", type=float, default=60.0)
    parser.add_argument("--feedback-timeout", type=float, default=0.1)
    parser.add_argument("--command-timeout", type=float, default=0.1)
    parser.add_argument("--initialization-timeout", type=float, default=5.0)
    return parser


def config_from_args(args: argparse.Namespace) -> DriverConfig:
    return DriverConfig(
        side=args.side,
        can_name=args.can_name,
        node_name=args.node_name,
        command_topic=args.command_topic,
        feedback_topic=args.feedback_topic,
        health_topic=args.health_topic,
        ack_topic=args.ack_topic,
        speed_percent=args.speed_percent,
        minimum_feedback_hz=args.minimum_feedback_hz,
        feedback_timeout_seconds=args.feedback_timeout,
        command_timeout_seconds=args.command_timeout,
        initialization_timeout_seconds=args.initialization_timeout,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_argument_parser().parse_args(argv)
    config = config_from_args(args)
    if not args.execute:
        print(
            f"Validated {config.side} puppet driver: CAN={config.can_name} command={config.command_topic} feedback={config.feedback_topic}; no CAN interface was opened."
        )
        return 0

    bindings = _load_ros_bindings()
    node = RosPuppetDriverNode(config, bindings=bindings)
    bindings.api.on_shutdown(node.close)
    shutdown_requested = threading.Event()

    def request_shutdown(signum: int, _frame: Any) -> None:
        shutdown_requested.set()
        with suppress(Exception):
            bindings.api.signal_shutdown(f"received signal {signum}; entering measured-pose safe shutdown")

    # rospy signal handling is intentionally disabled so these handlers remain
    # ours.  They ask the normal run/finally path to execute the bounded fresh
    # measured-pose hold before CAN disconnect.
    signal.signal(signal.SIGINT, request_shutdown)
    signal.signal(signal.SIGTERM, request_shutdown)
    try:
        node.run(stop_requested=shutdown_requested.is_set)
    except PuppetDriverError as exc:
        bindings.api.logfatal("TailRL %s puppet driver failed closed: %s", config.side, exc)
        return 4
    finally:
        node.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
