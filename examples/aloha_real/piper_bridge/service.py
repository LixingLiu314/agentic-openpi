"""Single-client JSON service that drives the pure Piper bridge core.

This module is Python 3.8 compatible and has no ROS or Piper SDK import.  The
hardware implementation is injected, which keeps socket/state-machine tests
portable and lets the production node run in AgileX's ROS Noetic environment.
"""

# ruff: noqa: UP006, UP007, UP035

import contextlib
from dataclasses import dataclass
import json
import math
import socket
import threading
import time
from typing import Any, Callable, Iterable, Mapping, Optional, Protocol, Sequence, Tuple

from .core import BridgeCore
from .core import MasterFeedback
from .core import PuppetFeedback
from .core import ServoIntent


class BridgeServiceError(RuntimeError):
    """The IPC or hardware service could not safely continue."""


class HardwareSnapshot(Protocol):
    """Structural snapshot returned by the ROS/SDK backend."""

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


class HardwareBackend(Protocol):
    @property
    def bridge_session_id(self) -> str: ...

    @property
    def puppet_command_session_id(self) -> str: ...

    def validate_ready(self, now: Optional[float] = None) -> None: ...

    def refresh(self) -> HardwareSnapshot: ...

    def standby(self, sides: Sequence[str]) -> None: ...

    def apply(self, intent: ServoIntent) -> None: ...

    @property
    def last_apply_metadata(self) -> Optional[Mapping[str, Any]]: ...

    @property
    def last_policy_applied_metadata(self) -> Optional[Mapping[str, Any]]: ...

    @property
    def last_reset_applied_metadata(self) -> Optional[Mapping[str, Any]]: ...

    def fail_closed(self, reason: str = "") -> None: ...

    def close(self) -> None: ...


class ClientTransport(Protocol):
    @property
    def connected(self) -> bool: ...

    def receive(self) -> Tuple[Mapping[str, Any], ...]: ...

    def send(self, messages: Iterable[Mapping[str, Any]]) -> None: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class ServiceConfig:
    minimum_loop_rate_hz: float = 60.0
    loop_rate_window_seconds: float = 2.0
    startup_grace_seconds: float = 0.75
    hardware_ready_timeout_seconds: float = 5.0

    def __post_init__(self) -> None:
        for name in (
            "minimum_loop_rate_hz",
            "loop_rate_window_seconds",
            "startup_grace_seconds",
            "hardware_ready_timeout_seconds",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            if name == "startup_grace_seconds":
                if value < 0:
                    raise ValueError("startup_grace_seconds must be non-negative")
            elif value <= 0:
                raise ValueError(f"{name} must be positive")


class BridgeService:
    """Orders feedback, state transitions, hardware writes, then audit IPC."""

    def __init__(
        self,
        core: BridgeCore,
        hardware: HardwareBackend,
        client: ClientTransport,
        *,
        config: Optional[ServiceConfig] = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._core = core
        self._hardware = hardware
        self._client = client
        self._config = ServiceConfig() if config is None else config
        self._clock = clock
        self._sleep = sleep
        self._stop = threading.Event()
        self._started = False
        self._closed = False
        self._rate_window_started: Optional[float] = None
        self._rate_window_iterations = 0

    def start(self) -> None:
        if self._closed:
            raise BridgeServiceError("bridge service is closed")
        if self._started:
            return
        now = self._clock()
        try:
            if not self._client.connected:
                raise BridgeServiceError("openpi client is not connected")
            self._core.bind_bridge_epoch(
                self._hardware.bridge_session_id,
                self._hardware.puppet_command_session_id,
            )
            deadline = now + self._config.hardware_ready_timeout_seconds
            while True:
                snapshot = self._hardware.refresh()
                self._ingest_snapshot(snapshot)
                now = self._clock()
                try:
                    self._hardware.validate_ready(now)
                except Exception:
                    if now >= deadline:
                        raise
                    self._sleep(0.01)
                    continue
                break
            self._client.send((self._core.status_message(now),))
        except Exception as exc:
            self._hardware.fail_closed(f"bridge service start failed: {exc}")
            if isinstance(exc, BridgeServiceError):
                raise
            raise BridgeServiceError("bridge service start failed") from exc
        self._rate_window_started = now
        self._rate_window_iterations = 0
        self._started = True

    def step(self) -> None:
        if not self._started or self._closed:
            raise BridgeServiceError("bridge service is not running")
        loop_started_at = self._clock()
        if not self._client.connected:
            self._fail_closed("openpi client disconnected", loop_started_at)
            raise BridgeServiceError("openpi client disconnected")

        pending_replies = []
        try:
            snapshot = self._hardware.refresh()
            self._ingest_snapshot(snapshot)
            # Hardware refresh stamps newly received feedback.  Re-sample the
            # clock afterwards so the core can never compare that feedback to
            # an earlier cycle timestamp and misclassify it as being from the
            # future.  Keep the pre-refresh timestamp only for loop-rate
            # accounting.
            now = self._clock()

            pending_replies.extend(self._core.handle_client_message(payload, now) for payload in self._client.receive())

            self._check_loop_rate(loop_started_at)
            result = self._core.tick(now)
            if result.standby_sides:
                self._hardware.standby(result.standby_sides)
            # Any status constructed by ``tick`` describes the state before
            # this cycle's hardware write is confirmed.  Queue it before the
            # confirmation messages so a resume-complete status cannot be
            # overwritten at the client by an older ``policy_resuming`` one.
            # Nothing is sent until after a successful apply below.
            pending_replies.extend(result.outbound_messages)
            if result.servo_intent is not None:
                if result.servo_intent.fail_closed:
                    self._hardware.fail_closed(self._core.fault or "bridge core fail-closed")
                    confirm_fail_closed = getattr(self._core, "confirm_fail_closed", None)
                    if callable(confirm_fail_closed):
                        pending_replies.extend(confirm_fail_closed(self._clock()))
                else:
                    self._hardware.apply(result.servo_intent)
                    apply_messages = self._core.confirm_hardware_apply(
                        result.servo_intent,
                        self._hardware.last_apply_metadata,
                        self._hardware.last_policy_applied_metadata,
                        self._clock(),
                        reset_applied_metadata=self._hardware.last_reset_applied_metadata,
                    )
                    pending_replies.extend(apply_messages)

            # A HUMAN action becomes observable to the learner only after the
            # corresponding hardware write succeeds.  Never send any queued
            # messages from a failed SDK/ROS cycle.
            if pending_replies:
                self._client.send(pending_replies)
        except Exception as exc:
            self._fail_closed(f"bridge cycle failed: {exc}", self._clock())
            if isinstance(exc, BridgeServiceError):
                raise
            raise BridgeServiceError("bridge cycle failed") from exc

    def run(self) -> None:
        self.start()
        period = 1.0 / self._core.config.servo_rate_hz
        next_tick = self._clock()
        try:
            while not self._stop.is_set():
                self.step()
                next_tick += period
                now = self._clock()
                if now > next_tick + period:
                    next_tick = now
                self._sleep(max(0.0, next_tick - now))
        finally:
            self.close()

    def request_stop(self) -> None:
        self._stop.set()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        try:
            self._core.close("bridge service closed", self._clock())
            self._hardware.fail_closed("bridge service closed")
        finally:
            try:
                self._client.close()
            finally:
                self._hardware.close()

    def _check_loop_rate(self, now: float) -> None:
        started = self._rate_window_started
        if started is None:
            self._rate_window_started = now
            return
        self._rate_window_iterations += 1
        elapsed = now - started
        if elapsed < self._config.startup_grace_seconds:
            return
        if elapsed < self._config.loop_rate_window_seconds:
            return
        measured = self._rate_window_iterations / elapsed
        self._rate_window_started = now
        self._rate_window_iterations = 0
        if measured <= self._config.minimum_loop_rate_hz:
            raise BridgeServiceError(
                f"bridge loop rate {measured:.1f} Hz is not > {self._config.minimum_loop_rate_hz:.1f} Hz"
            )

    def _ingest_snapshot(self, snapshot: HardwareSnapshot) -> None:
        self._core.bind_bridge_epoch(
            snapshot.bridge_session_id,
            snapshot.puppet_command_session_id,
        )
        if snapshot.policy_action is not None:
            if snapshot.policy_action_timestamp is None:
                raise BridgeServiceError("hardware snapshot omitted policy_action_timestamp")
            if snapshot.policy_source_session is None or snapshot.policy_source_sequence is None:
                raise BridgeServiceError("hardware snapshot omitted the policy source session/sequence")
            self._core.set_policy_action(
                snapshot.policy_action,
                snapshot.policy_action_timestamp,
                snapshot.policy_source_session,
                snapshot.policy_source_sequence,
            )
        elif snapshot.policy_source_session is not None or snapshot.policy_source_sequence is not None:
            raise BridgeServiceError("hardware snapshot exposed a policy source token without an action")
        if snapshot.reset_action is not None:
            required = (
                snapshot.reset_action_timestamp,
                snapshot.reset_source_sequence,
                snapshot.reset_source_session,
                snapshot.reset_transaction_id,
                snapshot.reset_attempt_number,
                snapshot.reset_config_id,
                snapshot.reset_config_hash,
                snapshot.reset_bridge_epoch,
                snapshot.reset_final,
            )
            if any(value is None for value in required):
                raise BridgeServiceError("hardware snapshot omitted RESET source metadata")
            self._core.set_reset_action(
                snapshot.reset_action,
                snapshot.reset_action_timestamp,
                reset_source_session=snapshot.reset_source_session,
                reset_transaction_id=snapshot.reset_transaction_id,
                reset_source_sequence=snapshot.reset_source_sequence,
                attempt_number=snapshot.reset_attempt_number,
                reset_config_id=snapshot.reset_config_id,
                reset_config_hash=snapshot.reset_config_hash,
                bridge_epoch=snapshot.reset_bridge_epoch,
                final=snapshot.reset_final,
            )
        elif any(
            value is not None
            for value in (
                snapshot.reset_action_timestamp,
                snapshot.reset_source_sequence,
                snapshot.reset_source_session,
                snapshot.reset_transaction_id,
                snapshot.reset_attempt_number,
                snapshot.reset_config_id,
                snapshot.reset_config_hash,
                snapshot.reset_bridge_epoch,
                snapshot.reset_final,
            )
        ):
            raise BridgeServiceError("hardware snapshot exposed RESET metadata without an action")
        for side, feedback in snapshot.master_feedback.items():
            self._core.update_master_feedback(side, feedback)
        for side, feedback in snapshot.puppet_feedback.items():
            self._core.update_puppet_feedback(side, feedback)

    def _fail_closed(self, reason: str, now: float) -> None:
        self._core.report_fault(reason, now)
        self._hardware.fail_closed(reason)
        if self._client.connected:
            with contextlib.suppress(Exception):
                self._client.send((self._core.status_message(now),))


@dataclass(frozen=True)
class SocketConfig:
    host: str = "127.0.0.1"
    port: int = 8765
    accept_timeout_seconds: float = 30.0
    maximum_message_bytes: int = 1_048_576

    def __post_init__(self) -> None:
        if self.host not in ("127.0.0.1", "::1", "localhost"):
            raise ValueError("Piper bridge IPC must bind to localhost")
        if isinstance(self.port, bool) or not isinstance(self.port, int) or not 1 <= self.port <= 65535:
            raise ValueError("port must be an integer in [1, 65535]")
        if not math.isfinite(self.accept_timeout_seconds) or self.accept_timeout_seconds <= 0:
            raise ValueError("accept_timeout_seconds must be finite and positive")
        if (
            isinstance(self.maximum_message_bytes, bool)
            or not isinstance(self.maximum_message_bytes, int)
            or self.maximum_message_bytes <= 0
        ):
            raise ValueError("maximum_message_bytes must be a positive integer")


class JsonLineSocketTransport:
    """One localhost TCP client using newline-delimited JSON objects."""

    def __init__(self, connection: socket.socket, config: SocketConfig) -> None:
        self._connection = connection
        self._config = config
        self._connection.setblocking(False)  # noqa: FBT003 - socket API uses a positional bool
        self._buffer = bytearray()
        self._connected = True
        self._send_lock = threading.Lock()

    @classmethod
    def accept_one(cls, config: Optional[SocketConfig] = None) -> "JsonLineSocketTransport":
        config = SocketConfig() if config is None else config
        family = socket.AF_INET6 if config.host == "::1" else socket.AF_INET
        listener = socket.socket(family, socket.SOCK_STREAM)
        try:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((config.host, config.port))
            listener.listen(1)
            listener.settimeout(config.accept_timeout_seconds)
            connection, peer = listener.accept()
            peer_host = peer[0]
            if peer_host not in ("127.0.0.1", "::1"):
                connection.close()
                raise BridgeServiceError(f"refusing non-local Piper bridge client {peer_host!r}")
            return cls(connection, config)
        finally:
            listener.close()

    @property
    def connected(self) -> bool:
        return self._connected

    def receive(self) -> Tuple[Mapping[str, Any], ...]:
        if not self._connected:
            raise ConnectionError("Piper bridge client is disconnected")
        while True:
            try:
                chunk = self._connection.recv(65536)
            except (BlockingIOError, InterruptedError):
                break
            if not chunk:
                self._connected = False
                raise ConnectionError("Piper bridge client closed the socket")
            self._buffer.extend(chunk)
            if len(self._buffer) > self._config.maximum_message_bytes and b"\n" not in self._buffer:
                raise BridgeServiceError("Piper bridge client message exceeds the size limit")

        messages = []
        while b"\n" in self._buffer:
            raw, _, remainder = self._buffer.partition(b"\n")
            self._buffer = bytearray(remainder)
            if not raw.strip():
                continue
            if len(raw) > self._config.maximum_message_bytes:
                raise BridgeServiceError("Piper bridge client message exceeds the size limit")
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise BridgeServiceError("Piper bridge client sent invalid JSON") from exc
            if not isinstance(payload, dict):
                raise BridgeServiceError("Piper bridge client messages must be JSON objects")
            messages.append(payload)
        return tuple(messages)

    def send(self, messages: Iterable[Mapping[str, Any]]) -> None:
        if not self._connected:
            raise ConnectionError("Piper bridge client is disconnected")
        encoded = bytearray()
        for message in messages:
            encoded.extend(json.dumps(dict(message), allow_nan=False, separators=(",", ":")).encode("utf-8"))
            encoded.extend(b"\n")
        if not encoded:
            return
        with self._send_lock:
            try:
                self._connection.sendall(encoded)
            except OSError:
                self._connected = False
                raise

    def close(self) -> None:
        self._connected = False
        with contextlib.suppress(OSError):
            self._connection.shutdown(socket.SHUT_RDWR)
        self._connection.close()


__all__ = [
    "BridgeService",
    "BridgeServiceError",
    "ClientTransport",
    "HardwareBackend",
    "HardwareSnapshot",
    "JsonLineSocketTransport",
    "ServiceConfig",
    "SocketConfig",
]
