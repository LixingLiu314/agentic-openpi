"""Portable client adapter for the out-of-process TailRL Piper bridge.

The physical bridge intentionally runs in the ROS Noetic / Piper SDK Python
environment, while openpi may run under a newer Python.  This module contains
no ROS or Piper SDK import; it speaks a small newline-delimited JSON protocol
over localhost TCP and implements the generic collection ``ControllerAdapter``
contract.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import contextlib
from dataclasses import dataclass
import json
import math
import socket
import threading
import time
from typing import Any, Protocol

from openpi.training.tailrl.collection import ControllerCommand
from openpi.training.tailrl.collection import ControllerConfirmation
from openpi.training.tailrl.collection import ControllerUnavailableError
from openpi.training.tailrl.intervention import ControlState
from openpi.training.tailrl.intervention import StateChangeRequest

PIPER_BRIDGE_PROTOCOL_VERSION = "tailrl_piper_bridge_v2"
PIPER_ACTION_DIM = 14
PIPER_SIDES = frozenset({"left", "right"})
PIPER_GRIPPER_INDICES = (6, 13)
PIPER_GRIPPER_COMMAND_MIN_M = 0.0
PIPER_GRIPPER_COMMAND_MAX_M = 0.1
PIPER_GRIPPER_SATURATION_SCHEMA = "piper_gripper_saturation_v1"
PIPER_TOPIC_KEYS = (
    "policy_target_left",
    "policy_target_right",
    "puppet_command_left",
    "puppet_command_right",
)


class PiperBridgeProtocolError(RuntimeError):
    """The bridge violated the versioned IPC contract."""


def _validated_action14(value: Any, *, name: str) -> tuple[float, ...]:
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        raise PiperBridgeProtocolError(f"{name} must be a sequence")
    if any(isinstance(item, bool) for item in value):
        raise PiperBridgeProtocolError(f"{name} must contain 14 finite values")
    try:
        action = tuple(float(item) for item in value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PiperBridgeProtocolError(f"{name} must contain 14 finite values") from exc
    if len(action) != PIPER_ACTION_DIM or not all(math.isfinite(item) for item in action):
        raise PiperBridgeProtocolError(f"{name} must contain 14 finite values")
    return action


def _validated_human_saturation(
    payload: Mapping[str, Any],
    *,
    action: tuple[float, ...],
) -> tuple[tuple[float, ...], dict[str, Any]]:
    """Verify that the bridge reported exactly the command it saturated."""

    raw = _validated_action14(payload.get("raw_master_action"), name="Piper raw_master_action")
    if any(not 0.0 <= raw[index] <= 0.12 for index in PIPER_GRIPPER_INDICES):
        raise PiperBridgeProtocolError("Piper raw_master_action grippers must be feedback in [0, 0.12] metres")
    expected = list(raw)
    for index in PIPER_GRIPPER_INDICES:
        expected[index] = min(
            PIPER_GRIPPER_COMMAND_MAX_M,
            max(PIPER_GRIPPER_COMMAND_MIN_M, raw[index]),
        )
    if any(
        not math.isclose(actual, wanted, rel_tol=0.0, abs_tol=1e-12)
        for actual, wanted in zip(action, expected, strict=True)
    ):
        raise PiperBridgeProtocolError("Piper HUMAN action does not equal saturated raw_master_action")

    metadata = payload.get("gripper_saturation")
    if not isinstance(metadata, Mapping):
        raise PiperBridgeProtocolError("Piper HUMAN command is missing gripper_saturation metadata")
    required_keys = {
        "schema_version",
        "indices",
        "units",
        "minimum_m",
        "maximum_m",
        "input_gripper_m",
        "output_gripper_m",
        "clipped",
    }
    if set(metadata) != required_keys:
        raise PiperBridgeProtocolError("Piper HUMAN gripper_saturation metadata has an invalid schema")
    if metadata.get("schema_version") != PIPER_GRIPPER_SATURATION_SCHEMA:
        raise PiperBridgeProtocolError("Piper HUMAN gripper saturation schema version mismatch")
    if metadata.get("indices") != list(PIPER_GRIPPER_INDICES) or metadata.get("units") != "m":
        raise PiperBridgeProtocolError("Piper HUMAN gripper saturation layout mismatch")
    minimum = metadata.get("minimum_m")
    maximum = metadata.get("maximum_m")
    if (
        isinstance(minimum, bool)
        or not isinstance(minimum, int | float)
        or isinstance(maximum, bool)
        or not isinstance(maximum, int | float)
        or not math.isfinite(float(minimum))
        or not math.isfinite(float(maximum))
        or float(minimum) != PIPER_GRIPPER_COMMAND_MIN_M
        or float(maximum) != PIPER_GRIPPER_COMMAND_MAX_M
    ):
        raise PiperBridgeProtocolError("Piper HUMAN gripper saturation bounds mismatch")

    expected_inputs = [raw[index] for index in PIPER_GRIPPER_INDICES]
    expected_outputs = [expected[index] for index in PIPER_GRIPPER_INDICES]
    input_values = metadata.get("input_gripper_m")
    output_values = metadata.get("output_gripper_m")
    clipped = metadata.get("clipped")
    if (
        not isinstance(input_values, list)
        or not isinstance(output_values, list)
        or len(input_values) != 2
        or len(output_values) != 2
        or not all(not isinstance(item, bool) and isinstance(item, int | float) for item in input_values)
        or not all(not isinstance(item, bool) and isinstance(item, int | float) for item in output_values)
        or not all(math.isfinite(float(item)) for item in input_values + output_values)
    ):
        raise PiperBridgeProtocolError("Piper HUMAN gripper saturation values are invalid")
    if any(
        not math.isclose(float(actual), wanted, rel_tol=0.0, abs_tol=1e-12)
        for actual, wanted in zip(input_values, expected_inputs, strict=True)
    ) or any(
        not math.isclose(float(actual), wanted, rel_tol=0.0, abs_tol=1e-12)
        for actual, wanted in zip(output_values, expected_outputs, strict=True)
    ):
        raise PiperBridgeProtocolError("Piper HUMAN gripper saturation metadata disagrees with its actions")
    expected_clipped = [before != after for before, after in zip(expected_inputs, expected_outputs, strict=True)]
    if (
        not isinstance(clipped, list)
        or any(not isinstance(item, bool) for item in clipped)
        or clipped != expected_clipped
    ):
        raise PiperBridgeProtocolError("Piper HUMAN gripper saturation clipped flags are invalid")

    return raw, dict(metadata)


@dataclass(frozen=True)
class PiperControllerConfig:
    """Connection and fail-closed timing for one bridge client."""

    host: str = "127.0.0.1"
    port: int = 8765
    active_sides: tuple[str, ...] = ("right",)
    connect_timeout_seconds: float = 5.0
    status_timeout_seconds: float = 0.5
    human_command_timeout_seconds: float = 0.1
    allow_policy_return: bool = False
    policy_target_left_topic: str = "/tailrl/policy_target_left"
    policy_target_right_topic: str = "/tailrl/policy_target_right"
    puppet_command_left_topic: str = "/master/joint_left"
    puppet_command_right_topic: str = "/master/joint_right"

    def __post_init__(self) -> None:
        if not self.host.strip():
            raise ValueError("Piper bridge host must be non-empty")
        if isinstance(self.port, bool) or not 1 <= self.port <= 65535:
            raise ValueError("Piper bridge port must be in [1, 65535]")
        if not self.active_sides or len(set(self.active_sides)) != len(self.active_sides):
            raise ValueError("active_sides must contain one or two unique sides")
        if not set(self.active_sides) <= PIPER_SIDES:
            raise ValueError(f"active_sides must be a subset of {sorted(PIPER_SIDES)}")
        for name in (
            "connect_timeout_seconds",
            "status_timeout_seconds",
            "human_command_timeout_seconds",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        topics = self.topic_contract
        if any(not value.strip() or not value.startswith("/") for value in topics.values()):
            raise ValueError("Piper bridge topics must be non-empty absolute ROS topic names")
        if len(set(topics.values())) != len(topics):
            raise ValueError("Piper bridge policy inputs and puppet outputs must be four distinct topics")

    @property
    def topic_contract(self) -> dict[str, str]:
        return {
            "policy_target_left": self.policy_target_left_topic,
            "policy_target_right": self.policy_target_right_topic,
            "puppet_command_left": self.puppet_command_left_topic,
            "puppet_command_right": self.puppet_command_right_topic,
        }


@dataclass(frozen=True)
class ReceivedBridgeMessage:
    payload: Mapping[str, Any]
    received_at: float


class PiperBridgeTransport(Protocol):
    """Injectable transport used by the adapter and its CPU-only tests."""

    @property
    def connected(self) -> bool: ...

    def connect(self, *, timeout_seconds: float) -> None: ...

    def send(self, payload: Mapping[str, Any]) -> None: ...

    def latest_status(self) -> ReceivedBridgeMessage | None: ...

    def latest_human_command(self) -> ReceivedBridgeMessage | None: ...

    def latest_commit_ack(self) -> ReceivedBridgeMessage | None: ...

    def close(self) -> None: ...


class JsonSocketPiperBridgeTransport:
    """Thread-safe newline-delimited JSON client for the local bridge."""

    def __init__(
        self,
        host: str,
        port: int,
        *,
        clock=time.monotonic,
    ) -> None:
        self._host = str(host)
        self._port = int(port)
        self._clock = clock
        self._socket: socket.socket | None = None
        self._reader: threading.Thread | None = None
        self._stop = threading.Event()
        self._send_lock = threading.Lock()
        self._message_lock = threading.Lock()
        self._status: ReceivedBridgeMessage | None = None
        self._human_command: ReceivedBridgeMessage | None = None
        self._commit_ack: ReceivedBridgeMessage | None = None
        self._reader_error: BaseException | None = None

    @property
    def connected(self) -> bool:
        reader = self._reader
        return (
            self._socket is not None
            and reader is not None
            and reader.is_alive()
            and self._reader_error is None
            and not self._stop.is_set()
        )

    def connect(self, *, timeout_seconds: float) -> None:
        if self._socket is not None:
            raise RuntimeError("Piper bridge transport is already connected")
        sock = socket.create_connection((self._host, self._port), timeout=timeout_seconds)
        sock.settimeout(0.25)
        self._socket = sock
        self._stop.clear()
        self._reader_error = None
        self._reader = threading.Thread(
            target=self._read_loop,
            daemon=True,
            name="tailrl-piper-bridge-reader",
        )
        self._reader.start()

    def _read_loop(self) -> None:
        sock = self._socket
        if sock is None:  # pragma: no cover - thread construction invariant
            return
        buffer = bytearray()
        try:
            while not self._stop.is_set():
                try:
                    chunk = sock.recv(65536)
                except TimeoutError:
                    continue
                if not chunk:
                    raise ConnectionError("Piper bridge closed the connection")
                buffer.extend(chunk)
                while b"\n" in buffer:
                    raw, _, remainder = buffer.partition(b"\n")
                    buffer = bytearray(remainder)
                    if not raw.strip():
                        continue
                    decoded = json.loads(raw)
                    if not isinstance(decoded, dict):
                        raise PiperBridgeProtocolError("bridge messages must be JSON objects")
                    message = ReceivedBridgeMessage(decoded, self._clock())
                    message_type = decoded.get("message_type")
                    with self._message_lock:
                        if message_type == "status":
                            self._status = message
                        elif message_type == "human_command":
                            self._human_command = message
                        elif message_type == "commit_ack":
                            self._commit_ack = message
                        else:
                            raise PiperBridgeProtocolError(f"unknown bridge message_type {message_type!r}")
        except Exception as exc:
            if not self._stop.is_set():
                self._reader_error = exc

    def send(self, payload: Mapping[str, Any]) -> None:
        if self._reader_error is not None:
            raise ConnectionError("Piper bridge reader failed") from self._reader_error
        sock = self._socket
        if sock is None or not self.connected:
            raise ConnectionError("Piper bridge is not connected")
        encoded = json.dumps(dict(payload), allow_nan=False, separators=(",", ":")).encode() + b"\n"
        with self._send_lock:
            sock.sendall(encoded)

    def latest_status(self) -> ReceivedBridgeMessage | None:
        with self._message_lock:
            return self._status

    def latest_human_command(self) -> ReceivedBridgeMessage | None:
        with self._message_lock:
            return self._human_command

    def latest_commit_ack(self) -> ReceivedBridgeMessage | None:
        with self._message_lock:
            return self._commit_ack

    def close(self) -> None:
        self._stop.set()
        sock = self._socket
        self._socket = None
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
            sock.close()
        reader = self._reader
        if reader is not None and reader is not threading.current_thread():
            reader.join(timeout=1.0)
        self._reader = None


class PiperBridgeControllerAdapter:
    """Two-phase collection adapter backed by the physical Piper bridge."""

    def __init__(
        self,
        config: PiperControllerConfig,
        *,
        transport: PiperBridgeTransport | None = None,
        clock=time.monotonic,
        sleep=time.sleep,
    ) -> None:
        self._config = config
        self._clock = clock
        self._sleep = sleep
        self._transport = transport or JsonSocketPiperBridgeTransport(
            config.host,
            config.port,
            clock=clock,
        )
        self._lock = threading.RLock()
        self._pending_request: StateChangeRequest | None = None
        self._ready_confirmation: ControllerConfirmation | None = None
        self._operator_confirm_sent_for_request: int | None = None
        self._connected = False
        self._hold_sent = False
        self._policy_pause_generation = 0
        self._policy_pause_action_generation: int | None = None
        self._policy_paused = False

    @property
    def executes_human_commands(self) -> bool:
        """The bridge, not the 30 Hz GUI loop, owns HUMAN command transport."""

        return True

    @property
    def supports_policy_return(self) -> bool:
        return self._config.allow_policy_return

    @property
    def supports_policy_pause(self) -> bool:
        return True

    @property
    def policy_paused(self) -> bool:
        return self._policy_paused

    def connect(self) -> None:
        self._transport.connect(timeout_seconds=self._config.connect_timeout_seconds)
        deadline = self._clock() + self._config.connect_timeout_seconds
        while self._clock() < deadline:
            if self.available:
                status = self._validated_status(require_fresh=True)
                if status is not None and status.payload.get("phase") == "policy":
                    self._connected = True
                    self._hold_sent = False
                    self._policy_pause_generation = int(status.payload.get("policy_pause_generation", 0))
                    self._policy_pause_action_generation = None
                    self._policy_paused = False
                    return
            self._sleep(0.01)
        self._transport.close()
        raise ControllerUnavailableError(
            f"Piper bridge at {self._config.host}:{self._config.port} did not publish a valid heartbeat"
        )

    def _validated_status(self, *, require_fresh: bool) -> ReceivedBridgeMessage | None:
        message = self._transport.latest_status()
        if message is None:
            return None
        payload = message.payload
        if payload.get("protocol_version") != PIPER_BRIDGE_PROTOCOL_VERSION:
            raise PiperBridgeProtocolError(
                f"bridge protocol {payload.get('protocol_version')!r} does not match {PIPER_BRIDGE_PROTOCOL_VERSION!r}"
            )
        sides = payload.get("active_sides")
        if not isinstance(sides, list) or set(sides) != set(self._config.active_sides):
            raise PiperBridgeProtocolError(
                f"bridge active_sides {sides!r} do not match configured {list(self._config.active_sides)!r}"
            )
        topics = payload.get("topics")
        if not isinstance(topics, Mapping) or dict(topics) != self._config.topic_contract:
            raise PiperBridgeProtocolError(
                f"bridge topics {topics!r} do not match configured {self._config.topic_contract!r}"
            )
        if require_fresh and self._clock() - message.received_at > self._config.status_timeout_seconds:
            raise ControllerUnavailableError("Piper bridge heartbeat is stale")
        phase = payload.get("phase")
        if phase in ("fault", "closed"):
            raise ControllerUnavailableError(f"Piper bridge {phase}: {payload.get('fault', 'unknown fault')}")
        for key in (
            "policy_action_generation",
            "policy_pause_generation",
            "last_resumed_policy_pause_generation",
        ):
            value = payload.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise PiperBridgeProtocolError(f"bridge status {key} must be a non-negative integer")
        return message

    @property
    def available(self) -> bool:
        if self._hold_sent or not self._transport.connected:
            return False
        try:
            return self._validated_status(require_fresh=True) is not None
        except (ControllerUnavailableError, PiperBridgeProtocolError):
            return False

    @property
    def status(self) -> str:
        try:
            message = self._validated_status(require_fresh=False)
        except (ControllerUnavailableError, PiperBridgeProtocolError) as exc:
            return str(exc)
        if message is None:
            return f"Piper bridge {self._config.host}:{self._config.port}: no heartbeat"
        payload = message.payload
        phase = payload.get("phase", "unknown")
        detail = payload.get("detail")
        return f"Piper bridge phase={phase}" + (f" ({detail})" if detail else "")

    def assert_policy_ready(self) -> None:
        """Require a fresh, non-fault heartbeat in the executable POLICY phase."""

        with self._lock:
            if self._hold_sent:
                raise ControllerUnavailableError("Piper bridge is in a fail-closed hold")
            if not self._transport.connected:
                raise ControllerUnavailableError("Piper bridge is not connected")
            message = self._validated_status(require_fresh=True)
            if message is None:
                raise ControllerUnavailableError("Piper bridge has not published a status heartbeat")
            phase = message.payload.get("phase")
            if phase != "policy":
                raise ControllerUnavailableError(f"Piper bridge is not POLICY-ready (phase={phase!r})")
            if self._policy_paused:
                raise ControllerUnavailableError("Piper bridge pause state disagrees with its POLICY heartbeat")

    def assert_policy_paused(self) -> None:
        """Require a fresh heartbeat for this adapter's acknowledged pause."""

        with self._lock:
            if self._hold_sent:
                raise ControllerUnavailableError("Piper bridge is in a fail-closed hold")
            if not self._transport.connected:
                raise ControllerUnavailableError("Piper bridge is not connected")
            message = self._validated_status(require_fresh=True)
            if message is None:
                raise ControllerUnavailableError("Piper bridge has not published a status heartbeat")
            payload = message.payload
            if not self._policy_paused or payload.get("phase") != "policy_paused":
                raise ControllerUnavailableError(
                    f"Piper bridge is not in the acknowledged POLICY pause (phase={payload.get('phase')!r})"
                )
            if payload.get("policy_pause_generation") != self._policy_pause_generation:
                raise PiperBridgeProtocolError("Piper bridge pause generation changed unexpectedly")

    def pause_policy(self, reason: str) -> None:
        """Enter a recoverable 100 Hz hold, acknowledged by bridge generation."""

        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Piper POLICY pause reason must be non-empty")
        with self._lock:
            if self._pending_request is not None:
                raise RuntimeError("cannot pause POLICY while a control handover is pending")
            try:
                self.assert_policy_ready()
                generation = self._policy_pause_generation + 1
                self._transport.send(
                    {
                        "protocol_version": PIPER_BRIDGE_PROTOCOL_VERSION,
                        "message_type": "policy_pause",
                        "pause_generation": generation,
                        "reason": reason.strip(),
                        "active_sides": list(self._config.active_sides),
                    }
                )
                deadline = self._clock() + self._config.status_timeout_seconds
                while self._clock() < deadline:
                    if not self._transport.connected:
                        raise ControllerUnavailableError("Piper bridge disconnected during POLICY pause")
                    message = self._validated_status(require_fresh=True)
                    if message is not None:
                        payload = message.payload
                        phase = payload.get("phase")
                        if phase == "policy_paused":
                            if payload.get("policy_pause_generation") != generation:
                                raise PiperBridgeProtocolError("POLICY pause ACK generation mismatch")
                            baseline = payload.get("policy_pause_action_generation")
                            current = payload.get("policy_action_generation")
                            if (
                                isinstance(baseline, bool)
                                or not isinstance(baseline, int)
                                or baseline < 1
                                or isinstance(current, bool)
                                or not isinstance(current, int)
                                or current != baseline
                            ):
                                raise PiperBridgeProtocolError("POLICY pause ACK has invalid action generation")
                            self._policy_pause_generation = generation
                            self._policy_pause_action_generation = baseline
                            self._policy_paused = True
                            return
                        if phase != "policy":
                            raise PiperBridgeProtocolError(f"unexpected bridge phase during POLICY pause: {phase!r}")
                    self._sleep(0.01)
                raise ControllerUnavailableError("timed out waiting for POLICY pause acknowledgement")
            except Exception as exc:
                self._fail_closed_lifecycle("POLICY pause failed", exc)

    def resume_policy(self) -> None:
        """Resume only after a post-pause ROS seed and an applied resume ACK."""

        with self._lock:
            if not self._policy_paused or self._policy_pause_action_generation is None:
                raise RuntimeError("Piper POLICY is not paused")
            generation = self._policy_pause_generation
            baseline = self._policy_pause_action_generation
            try:
                deadline = self._clock() + self._config.status_timeout_seconds
                while self._clock() < deadline:
                    self.assert_policy_paused()
                    status = self._validated_status(require_fresh=True)
                    assert status is not None
                    action_generation = status.payload.get("policy_action_generation")
                    if (
                        not isinstance(action_generation, bool)
                        and isinstance(action_generation, int)
                        and action_generation > baseline
                    ):
                        break
                    self._sleep(0.01)
                else:
                    raise ControllerUnavailableError("timed out waiting for the post-pause POLICY seed")

                self._transport.send(
                    {
                        "protocol_version": PIPER_BRIDGE_PROTOCOL_VERSION,
                        "message_type": "policy_resume",
                        "pause_generation": generation,
                        "active_sides": list(self._config.active_sides),
                    }
                )
                deadline = self._clock() + self._config.status_timeout_seconds
                while self._clock() < deadline:
                    if not self._transport.connected:
                        raise ControllerUnavailableError("Piper bridge disconnected during POLICY resume")
                    message = self._validated_status(require_fresh=True)
                    if message is not None:
                        payload = message.payload
                        phase = payload.get("phase")
                        if phase == "policy":
                            if payload.get("last_resumed_policy_pause_generation") != generation:
                                raise PiperBridgeProtocolError("POLICY resume ACK generation mismatch")
                            self._policy_paused = False
                            self._policy_pause_action_generation = None
                            self.assert_policy_ready()
                            return
                        if phase != "policy_paused":
                            raise PiperBridgeProtocolError(f"unexpected bridge phase during POLICY resume: {phase!r}")
                    self._sleep(0.01)
                raise ControllerUnavailableError("timed out waiting for POLICY resume acknowledgement")
            except Exception as exc:
                self._fail_closed_lifecycle("POLICY resume failed", exc)

    def _fail_closed_lifecycle(self, context: str, cause: BaseException) -> None:
        reason = f"{context}: {cause}"
        if not self._hold_sent and self._transport.connected:
            with contextlib.suppress(Exception):
                self._transport.send(
                    {
                        "protocol_version": PIPER_BRIDGE_PROTOCOL_VERSION,
                        "message_type": "hold",
                        "reason": reason,
                        "active_sides": list(self._config.active_sides),
                    }
                )
        self._hold_sent = True
        self._policy_paused = False
        self._policy_pause_action_generation = None
        self._pending_request = None
        self._ready_confirmation = None
        self._operator_confirm_sent_for_request = None
        raise ControllerUnavailableError(reason) from cause

    @property
    def waiting_for_operator_confirmation(self) -> bool:
        try:
            message = self._validated_status(require_fresh=True)
        except (ControllerUnavailableError, PiperBridgeProtocolError):
            return False
        if message is None or self._pending_request is None:
            return False
        return (
            self._pending_request.target_state is ControlState.HUMAN
            and message.payload.get("request_id") == self._pending_request.request_id
            and message.payload.get("phase") == "waiting_operator_confirmation"
        )

    def request_state_change(self, request: StateChangeRequest) -> None:
        with self._lock:
            if self._hold_sent:
                raise ControllerUnavailableError("Piper bridge is in a fail-closed hold")
            if not self.available:
                raise ControllerUnavailableError(self.status)
            if self._pending_request is not None:
                raise RuntimeError("a Piper bridge control request is already pending")
            if request.target_state not in (ControlState.HUMAN, ControlState.POLICY):
                raise ValueError("Piper bridge only supports POLICY/HUMAN state changes")
            if request.target_state is ControlState.POLICY and not self._config.allow_policy_return:
                raise ControllerUnavailableError(
                    "HUMAN -> POLICY is disabled until the physical return sequence is validated"
                )
            self._transport.send(self._request_payload("prepare", request))
            self._pending_request = request
            self._ready_confirmation = None
            self._operator_confirm_sent_for_request = None

    def confirm_master_is_light(self) -> None:
        """Operator's explicit equivalent of the validated test program's F key."""

        with self._lock:
            request = self._pending_request
            if request is None or request.target_state is not ControlState.HUMAN:
                raise RuntimeError("no HUMAN takeover is waiting for operator confirmation")
            if not self.waiting_for_operator_confirmation:
                raise RuntimeError("master teach feedback is not ready for operator confirmation")
            if self._operator_confirm_sent_for_request == request.request_id:
                raise RuntimeError("operator confirmation was already sent for this request")
            self._transport.send(self._request_payload("operator_confirm", request))
            self._operator_confirm_sent_for_request = request.request_id

    def poll_confirmation(self) -> ControllerConfirmation | None:
        with self._lock:
            if self._ready_confirmation is not None:
                return self._ready_confirmation
            request = self._pending_request
            if request is None:
                return None
            message = self._validated_status(require_fresh=True)
            if message is None:
                return None
            payload = message.payload
            if payload.get("request_id") != request.request_id:
                return None
            if payload.get("target_state") != request.target_state.value:
                raise PiperBridgeProtocolError("bridge ready target differs from the pending request")
            if payload.get("phase") != "ready_for_commit":
                return None
            self._ready_confirmation = ControllerConfirmation(
                request_id=request.request_id,
                target_state=request.target_state,
                effective_at=max(request.requested_at, message.received_at),
                # EvalRunner freezes all commands as soon as the request is
                # accepted, so the request sequence is also the commit boundary.
                effective_command_seq=request.requested_command_seq,
            )
            return self._ready_confirmation

    def confirmation_applied(self, confirmation: ControllerConfirmation) -> None:
        with self._lock:
            if confirmation != self._ready_confirmation or self._pending_request is None:
                raise ValueError("Piper bridge confirmation is not the pending ready confirmation")
            request = self._pending_request
            try:
                self._transport.send(self._request_payload("commit", request))
                deadline = self._clock() + self._config.status_timeout_seconds
                while self._clock() < deadline:
                    if not self._transport.connected:
                        raise ControllerUnavailableError("Piper bridge disconnected during HUMAN commit")
                    status = self._validated_status(require_fresh=True)
                    if status is not None and status.payload.get("phase") not in ("ready_for_commit", "human"):
                        raise PiperBridgeProtocolError(
                            f"unexpected bridge phase during HUMAN commit: {status.payload.get('phase')!r}"
                        )
                    ack = self._transport.latest_commit_ack()
                    human = self._transport.latest_human_command()
                    if ack is not None and human is not None:
                        self._validate_human_commit_ack(ack, human, request)
                        if status is None or status.payload.get("phase") != "human":
                            raise PiperBridgeProtocolError("HUMAN commit ACK arrived without a HUMAN status")
                        self._pending_request = None
                        self._ready_confirmation = None
                        self._operator_confirm_sent_for_request = None
                        return
                    self._sleep(0.01)
                raise ControllerUnavailableError("timed out waiting for first applied HUMAN command ACK")
            except Exception as exc:
                self._fail_closed_lifecycle("HUMAN commit failed", exc)

    def _validate_human_commit_ack(
        self,
        ack: ReceivedBridgeMessage,
        human: ReceivedBridgeMessage,
        request: StateChangeRequest,
    ) -> None:
        now = self._clock()
        for name, message in (("commit ACK", ack), ("first HUMAN command", human)):
            age = now - message.received_at
            if age < -1e-6 or age > self._config.status_timeout_seconds:
                raise ControllerUnavailableError(f"Piper {name} is stale ({age:.3f}s)")
            if message.payload.get("protocol_version") != PIPER_BRIDGE_PROTOCOL_VERSION:
                raise PiperBridgeProtocolError(f"Piper {name} protocol version mismatch")
        ack_payload = ack.payload
        expected_ack = {
            "request_id": request.request_id,
            "attempt_number": request.attempt_number,
            "target_state": request.target_state.value,
            "requested_command_seq": request.requested_command_seq,
            "active_sides": list(self._config.active_sides),
        }
        if any(ack_payload.get(key) != value for key, value in expected_ack.items()):
            raise PiperBridgeProtocolError("Piper HUMAN commit ACK does not match the pending request")
        if ack_payload.get("human_sequence") != 1:
            raise PiperBridgeProtocolError("Piper HUMAN commit ACK must identify human_sequence=1")
        timestamp = ack_payload.get("hardware_command_timestamp")
        if isinstance(timestamp, bool) or not isinstance(timestamp, int | float) or not math.isfinite(timestamp):
            raise PiperBridgeProtocolError("Piper HUMAN commit ACK timestamp must be finite")

        human_payload = human.payload
        if human_payload.get("sequence") != 1:
            raise PiperBridgeProtocolError("first HUMAN command ACK must have sequence=1")
        if human_payload.get("commit_request_id") != request.request_id:
            raise PiperBridgeProtocolError("first HUMAN command request_id mismatch")
        if human_payload.get("commit_requested_command_seq") != request.requested_command_seq:
            raise PiperBridgeProtocolError("first HUMAN command sequence boundary mismatch")
        human_timestamp = human_payload.get("hardware_command_timestamp")
        if (
            isinstance(human_timestamp, bool)
            or not isinstance(human_timestamp, int | float)
            or not math.isfinite(human_timestamp)
            or not math.isclose(float(human_timestamp), float(timestamp), rel_tol=0.0, abs_tol=1e-12)
        ):
            raise PiperBridgeProtocolError("HUMAN commit ACK and command timestamps differ")

    def read_human_command(self, observation: Mapping[str, Any]) -> ControllerCommand:
        del observation
        if self._hold_sent:
            raise ControllerUnavailableError("Piper bridge is in a fail-closed hold")
        status = self._validated_status(require_fresh=True)
        if status is None or status.payload.get("phase") != "human":
            phase = None if status is None else status.payload.get("phase")
            raise ControllerUnavailableError(f"Piper bridge is not in the committed HUMAN phase (phase={phase!r})")
        message = self._transport.latest_human_command()
        if message is None:
            raise ControllerUnavailableError("Piper bridge has not published a HUMAN command")
        age = self._clock() - message.received_at
        if age > self._config.human_command_timeout_seconds:
            raise ControllerUnavailableError(f"Piper HUMAN command is stale ({age:.3f}s)")
        payload = message.payload
        if payload.get("protocol_version") != PIPER_BRIDGE_PROTOCOL_VERSION:
            raise PiperBridgeProtocolError("HUMAN command protocol version mismatch")
        action = _validated_action14(payload.get("action"), name="Piper HUMAN action")
        raw_master_action, saturation = _validated_human_saturation(payload, action=action)
        command_timestamp = payload.get("hardware_command_timestamp")
        if not isinstance(command_timestamp, int | float) or not math.isfinite(command_timestamp):
            raise PiperBridgeProtocolError("Piper HUMAN command timestamp must be finite")
        conversion = {
            "name": "piper_absolute_joint_and_gripper",
            "layout": "left_joints_6_gripper_m_right_joints_6_gripper_m",
            "joint_units": "rad",
            "gripper_units": "m",
            "bridge_sequence": payload.get("sequence"),
            "servo_rate_hz": payload.get("servo_rate_hz"),
            "master_feedback_timestamps": payload.get("master_feedback_timestamps"),
            "active_sides": list(self._config.active_sides),
            "raw_master_action": list(raw_master_action),
            "gripper_saturation": saturation,
        }
        return ControllerCommand(
            action=action,
            command_timestamp=float(command_timestamp),
            conversion=conversion,
        )

    def hold(self, reason: str) -> None:
        """Stop servo ownership fail-closed; restarting the bridge is required.

        The first production integration deliberately makes pause/end/reset in
        HUMAN irreversible for the current bridge process. HUMAN -> POLICY has
        not yet passed a physical round-trip validation, so silently resuming
        either source would be unsafe.
        """

        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Piper bridge hold reason must be non-empty")
        with self._lock:
            if self._hold_sent:
                return
            if not self._transport.connected:
                raise ControllerUnavailableError("Piper bridge is not connected")
            self._transport.send(
                {
                    "protocol_version": PIPER_BRIDGE_PROTOCOL_VERSION,
                    "message_type": "hold",
                    "reason": reason.strip(),
                    "active_sides": list(self._config.active_sides),
                }
            )
            self._hold_sent = True
            self._policy_paused = False
            self._policy_pause_action_generation = None
            self._pending_request = None
            self._ready_confirmation = None
            self._operator_confirm_sent_for_request = None

    def _request_payload(self, message_type: str, request: StateChangeRequest) -> dict[str, Any]:
        return {
            "protocol_version": PIPER_BRIDGE_PROTOCOL_VERSION,
            "message_type": message_type,
            "request_id": request.request_id,
            "attempt_number": request.attempt_number,
            "target_state": request.target_state.value,
            "requested_command_seq": request.requested_command_seq,
            "active_sides": list(self._config.active_sides),
        }

    def close(self) -> None:
        if self._transport.connected:
            with contextlib.suppress(Exception):
                self._transport.send(
                    {
                        "protocol_version": PIPER_BRIDGE_PROTOCOL_VERSION,
                        "message_type": "client_close",
                    }
                )
        self._transport.close()
        with self._lock:
            self._connected = False
            self._hold_sent = False
            self._policy_pause_generation = 0
            self._policy_pause_action_generation = None
            self._policy_paused = False
            self._pending_request = None
            self._ready_confirmation = None
            self._operator_confirm_sent_for_request = None


__all__ = [
    "PIPER_ACTION_DIM",
    "PIPER_BRIDGE_PROTOCOL_VERSION",
    "PIPER_TOPIC_KEYS",
    "JsonSocketPiperBridgeTransport",
    "PiperBridgeControllerAdapter",
    "PiperBridgeProtocolError",
    "PiperBridgeTransport",
    "PiperControllerConfig",
    "ReceivedBridgeMessage",
]
