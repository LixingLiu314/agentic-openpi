"""Portable client adapter for the out-of-process TailRL Piper bridge.

The physical bridge intentionally runs in the ROS Noetic / Piper SDK Python
environment, while openpi may run under a newer Python.  This module contains
no ROS or Piper SDK import; it speaks a small newline-delimited JSON protocol
over localhost TCP and implements the generic collection ``ControllerAdapter``
contract.
"""

from __future__ import annotations

from collections import OrderedDict
from collections import deque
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

PIPER_BRIDGE_PROTOCOL_VERSION = "tailrl_piper_bridge_v5"
PIPER_ACTION_DIM = 14
PIPER_SIDES = frozenset({"left", "right"})
PIPER_GRIPPER_INDICES = (6, 13)
PIPER_GRIPPER_COMMAND_MIN_M = 0.0
PIPER_GRIPPER_COMMAND_MAX_M = 0.1
PIPER_GRIPPER_SATURATION_SCHEMA = "piper_gripper_saturation_v1"
PIPER_NON_POLICY_ACK_SEMANTICS = (
    "both_puppet_sdk_writes_returned_without_exception_no_master_position_write_not_physical_settle"
)
PIPER_TOPIC_KEYS = (
    "policy_target_left",
    "policy_target_right",
    "reset_target_left",
    "reset_target_right",
    "reset_applied",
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


def _validated_optional_policy_token(
    payload: Mapping[str, Any],
    *,
    session_key: str,
    sequence_key: str,
    allow_zero: bool = False,
) -> tuple[str, int] | None:
    if session_key not in payload or sequence_key not in payload:
        raise PiperBridgeProtocolError(f"bridge status omitted {session_key}/{sequence_key}")
    session = payload.get(session_key)
    sequence = payload.get(sequence_key)
    if session is None and sequence is None:
        return None
    if not isinstance(session, str) or not session.strip() or len(session) > 160:
        raise PiperBridgeProtocolError(f"bridge status {session_key} is invalid")
    minimum = 0 if allow_zero else 1
    if isinstance(sequence, bool) or not isinstance(sequence, int) or not minimum <= sequence <= 2**32 - 1:
        raise PiperBridgeProtocolError(f"bridge status {sequence_key} is invalid")
    return session, sequence


def _validated_hardware_apply(
    value: Any,
    *,
    expected_source: str,
    expected_bridge_epoch: str,
    expected_active_sides: Sequence[str] = (),
) -> dict[str, Any]:
    """Validate per-tick evidence returned by both puppet SDK writers."""

    if not isinstance(value, Mapping):
        raise PiperBridgeProtocolError("Piper command is missing hardware_apply metadata")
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
    if set(value) != required or value.get("source") != expected_source:
        raise PiperBridgeProtocolError("Piper hardware_apply metadata has an invalid schema/source")
    if (
        value.get("bridge_session_id") != expected_bridge_epoch
        or value.get("puppet_command_session_id") != f"tailrl_bridge_command:{expected_bridge_epoch}"
    ):
        raise PiperBridgeProtocolError("Piper hardware_apply belongs to a different bridge epoch")
    sequence = value.get("bridge_command_sequence")
    if isinstance(sequence, bool) or not isinstance(sequence, int) or not 1 <= sequence <= 2**32 - 1:
        raise PiperBridgeProtocolError("Piper hardware_apply bridge command sequence is invalid")

    boot_ids = value.get("driver_boot_ids")
    if not isinstance(boot_ids, Mapping) or set(boot_ids) != PIPER_SIDES:
        raise PiperBridgeProtocolError("Piper hardware_apply driver boot IDs are invalid")
    normalized_boots = {}
    for side in sorted(PIPER_SIDES):
        boot_id = boot_ids[side]
        if (
            not isinstance(boot_id, str)
            or len(boot_id) != 32
            or any(character not in "0123456789abcdef" for character in boot_id)
        ):
            raise PiperBridgeProtocolError(f"Piper hardware_apply {side} driver boot ID is invalid")
        normalized_boots[side] = boot_id

    receipts = value.get("driver_ack_receipt_monotonic")
    if not isinstance(receipts, Mapping) or set(receipts) != PIPER_SIDES:
        raise PiperBridgeProtocolError("Piper hardware_apply driver ACK receipts are invalid")
    normalized_receipts = {}
    for side in sorted(PIPER_SIDES):
        receipt = receipts[side]
        if isinstance(receipt, bool) or not isinstance(receipt, int | float) or not math.isfinite(receipt):
            raise PiperBridgeProtocolError(f"Piper hardware_apply {side} driver ACK receipt is invalid")
        normalized_receipts[side] = float(receipt)

    active_source = expected_source in ("policy", "reset")
    expected_sides = list(expected_active_sides) if active_source else []
    expected_write = active_source
    expected_semantics = (
        "active_master_and_both_puppet_sdk_writes_returned_without_exception_not_physical_settle"
        if active_source
        else PIPER_NON_POLICY_ACK_SEMANTICS
    )
    if (
        value.get("active_master_sides") != expected_sides
        or value.get("master_jointctrl_returned") is not expected_write
        or value.get("ack_semantics") != expected_semantics
    ):
        raise PiperBridgeProtocolError("Piper hardware_apply active-master evidence is invalid")
    return {
        "source": expected_source,
        "bridge_session_id": expected_bridge_epoch,
        "puppet_command_session_id": f"tailrl_bridge_command:{expected_bridge_epoch}",
        "bridge_command_sequence": sequence,
        "driver_boot_ids": normalized_boots,
        "driver_ack_receipt_monotonic": normalized_receipts,
        "active_master_sides": expected_sides,
        "master_jointctrl_returned": expected_write,
        "ack_semantics": expected_semantics,
    }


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
    connect_timeout_seconds: float = 15.0
    status_timeout_seconds: float = 0.5
    human_command_timeout_seconds: float = 0.1
    allow_policy_return: bool = False
    policy_target_left_topic: str = "/tailrl/policy_target_left"
    policy_target_right_topic: str = "/tailrl/policy_target_right"
    reset_target_left_topic: str = "/tailrl/reset_target_left"
    reset_target_right_topic: str = "/tailrl/reset_target_right"
    reset_applied_topic: str = "/tailrl/reset_applied"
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
        object.__setattr__(
            self,
            "active_sides",
            tuple(side for side in ("left", "right") if side in self.active_sides),
        )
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
            "reset_target_left": self.reset_target_left_topic,
            "reset_target_right": self.reset_target_right_topic,
            "reset_applied": self.reset_applied_topic,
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

    def take_next_human_command(self, after_sequence: int) -> ReceivedBridgeMessage | None: ...

    def take_next_transition_command(self, after_sequence: int) -> ReceivedBridgeMessage | None: ...

    def drain_transition_hardware_commands(self) -> tuple[ReceivedBridgeMessage, ...]: ...

    def prime_transition_sequence(self, sequence: int) -> None: ...

    def latest_commit_ack(self) -> ReceivedBridgeMessage | None: ...

    def latest_hold_ack(self) -> ReceivedBridgeMessage | None: ...

    def take_human_command_for_commit(
        self,
        request_id: int,
        human_sequence: int,
    ) -> ReceivedBridgeMessage | None: ...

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
        self._connection_lock = threading.RLock()
        self._send_lock = threading.Lock()
        self._message_lock = threading.Lock()
        self._status: ReceivedBridgeMessage | None = None
        self._human_command: ReceivedBridgeMessage | None = None
        self._human_commands: deque[ReceivedBridgeMessage] = deque()
        self._last_received_human_sequence = 0
        self._transition_commands: deque[ReceivedBridgeMessage] = deque()
        self._transition_audit_commands: deque[ReceivedBridgeMessage] = deque()
        self._last_received_transition_sequence = 0
        self._commit_ack: ReceivedBridgeMessage | None = None
        self._hold_ack: ReceivedBridgeMessage | None = None
        self._commit_human_commands: OrderedDict[tuple[int, int], ReceivedBridgeMessage] = OrderedDict()
        self._reader_error: BaseException | None = None

    @property
    def connected(self) -> bool:
        with self._connection_lock:
            reader = self._reader
            return (
                self._socket is not None
                and reader is not None
                and reader.is_alive()
                and self._reader_error is None
                and not self._stop.is_set()
            )

    def connect(self, *, timeout_seconds: float) -> None:
        with self._connection_lock:
            if self._socket is not None or (self._reader is not None and self._reader.is_alive()):
                raise RuntimeError("Piper bridge transport is already connected")
        self._clear_received_state()
        with self._connection_lock:
            sock = socket.create_connection((self._host, self._port), timeout=timeout_seconds)
            sock.settimeout(0.25)
            self._socket = sock
            self._stop.clear()
            self._reader_error = None
            reader = threading.Thread(
                target=self._read_loop,
                daemon=True,
                name="tailrl-piper-bridge-reader",
            )
            self._reader = reader
        reader.start()

    def _read_loop(self) -> None:
        with self._connection_lock:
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
                        elif message_type == "transition_command":
                            transition_sequence = decoded.get("sequence")
                            if (
                                isinstance(transition_sequence, bool)
                                or not isinstance(transition_sequence, int)
                                or transition_sequence != self._last_received_transition_sequence + 1
                            ):
                                raise PiperBridgeProtocolError(
                                    "TRANSITION command sequence is invalid, missing, duplicate, or out of order"
                                )
                            if len(self._transition_commands) >= 512 or len(self._transition_audit_commands) >= 512:
                                raise PiperBridgeProtocolError("TRANSITION command audit queue overflow")
                            self._last_received_transition_sequence = transition_sequence
                            self._transition_commands.append(message)
                            self._transition_audit_commands.append(message)
                        elif message_type == "human_command":
                            human_sequence = decoded.get("sequence")
                            if (
                                isinstance(human_sequence, bool)
                                or not isinstance(human_sequence, int)
                                or human_sequence <= self._last_received_human_sequence
                            ):
                                raise PiperBridgeProtocolError(
                                    "HUMAN command sequence is invalid, duplicate, or out of order"
                                )
                            if len(self._human_commands) >= 512:
                                raise PiperBridgeProtocolError("HUMAN command audit queue overflow")
                            self._last_received_human_sequence = human_sequence
                            self._human_command = message
                            self._human_commands.append(message)
                            request_id = decoded.get("commit_request_id")
                            if request_id is not None:
                                if (
                                    isinstance(request_id, bool)
                                    or not isinstance(request_id, int)
                                    or request_id < 0
                                    or isinstance(human_sequence, bool)
                                    or not isinstance(human_sequence, int)
                                    or human_sequence <= 0
                                ):
                                    raise PiperBridgeProtocolError(
                                        "commit-bound HUMAN command has invalid request/sequence identity"
                                    )
                                key = (request_id, human_sequence)
                                if key in self._commit_human_commands:
                                    raise PiperBridgeProtocolError("duplicate commit-bound HUMAN command identity")
                                self._commit_human_commands[key] = message
                                while len(self._commit_human_commands) > 64:
                                    self._commit_human_commands.popitem(last=False)
                        elif message_type == "commit_ack":
                            self._commit_ack = message
                        elif message_type == "hold_ack":
                            self._hold_ack = message
                        else:
                            raise PiperBridgeProtocolError(f"unknown bridge message_type {message_type!r}")
        except Exception as exc:
            if not self._stop.is_set():
                self._abort_socket(exc, expected_socket=sock)

    def send(self, payload: Mapping[str, Any]) -> None:
        encoded = json.dumps(dict(payload), allow_nan=False, separators=(",", ":")).encode() + b"\n"
        with self._send_lock:
            with self._connection_lock:
                reader_error = self._reader_error
                sock = self._socket
                reader = self._reader
                stopped = self._stop.is_set()
            if reader_error is not None:
                raise ConnectionError("Piper bridge reader failed") from reader_error
            if sock is None or reader is None or not reader.is_alive() or stopped:
                error = ConnectionError("Piper bridge is not connected")
                self._abort_socket(error, expected_socket=sock)
                raise error
            try:
                sock.sendall(encoded)
            except OSError as exc:
                self._abort_socket(exc, expected_socket=sock)
                raise ConnectionError("Piper bridge send failed") from exc

    def latest_status(self) -> ReceivedBridgeMessage | None:
        with self._message_lock:
            return self._status

    def latest_human_command(self) -> ReceivedBridgeMessage | None:
        with self._message_lock:
            return self._human_command

    def take_next_human_command(self, after_sequence: int) -> ReceivedBridgeMessage | None:
        with self._message_lock:
            while self._human_commands:
                message = self._human_commands.popleft()
                sequence = message.payload.get("sequence")
                if isinstance(sequence, int) and not isinstance(sequence, bool) and sequence > after_sequence:
                    return message
            return None

    def take_next_transition_command(self, after_sequence: int) -> ReceivedBridgeMessage | None:
        with self._message_lock:
            while self._transition_commands:
                message = self._transition_commands.popleft()
                sequence = message.payload.get("sequence")
                if isinstance(sequence, int) and not isinstance(sequence, bool) and sequence > after_sequence:
                    return message
            return None

    def drain_transition_hardware_commands(self) -> tuple[ReceivedBridgeMessage, ...]:
        with self._message_lock:
            messages = tuple(self._transition_audit_commands)
            self._transition_audit_commands.clear()
            return messages

    def prime_transition_sequence(self, sequence: int) -> None:
        """Set the predecessor's durable audit watermark before a rebind."""

        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
            raise ValueError("transition sequence floor must be a non-negative integer")
        with self._message_lock:
            if self._transition_commands or self._transition_audit_commands:
                raise RuntimeError("cannot prime a transport after TRANSITION messages arrived")
            if self._last_received_transition_sequence != 0:
                raise RuntimeError("transport TRANSITION sequence is already active")
            self._last_received_transition_sequence = sequence

    def latest_commit_ack(self) -> ReceivedBridgeMessage | None:
        with self._message_lock:
            return self._commit_ack

    def latest_hold_ack(self) -> ReceivedBridgeMessage | None:
        with self._message_lock:
            return self._hold_ack

    def take_human_command_for_commit(
        self,
        request_id: int,
        human_sequence: int,
    ) -> ReceivedBridgeMessage | None:
        with self._message_lock:
            return self._commit_human_commands.pop((request_id, human_sequence), None)

    def close(self) -> None:
        self._stop.set()
        with self._connection_lock:
            sock = self._socket
            self._socket = None
            reader = self._reader
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
            with contextlib.suppress(OSError):
                sock.close()
        if reader is not None and reader is not threading.current_thread():
            reader.join(timeout=1.0)
        with self._connection_lock:
            if self._reader is reader:
                self._reader = None
        self._clear_received_state()

    def _abort_socket(self, error: BaseException, *, expected_socket: socket.socket | None) -> None:
        """Make any transport failure visible to the peer as an immediate EOF."""

        with self._connection_lock:
            if self._socket is not expected_socket:
                return
            if self._reader_error is None:
                self._reader_error = error
            self._stop.set()
            sock = self._socket
            self._socket = None
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
            with contextlib.suppress(OSError):
                sock.close()

    def _clear_received_state(self) -> None:
        with self._message_lock:
            self._status = None
            self._human_command = None
            self._commit_ack = None
            self._hold_ack = None
            self._human_commands.clear()
            self._commit_human_commands.clear()
            self._last_received_human_sequence = 0
            self._transition_commands.clear()
            self._transition_audit_commands.clear()
            self._last_received_transition_sequence = 0
        with self._connection_lock:
            self._reader_error = None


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
        self._policy_pause_source_session: str | None = None
        self._policy_pause_source_sequence: int | None = None
        self._policy_paused = False
        self._last_human_sequence = 0
        self._last_human_bridge_command_sequence = 0
        self._last_transition_sequence = 0
        self._last_transition_bridge_command_sequence = 0
        self._last_transition_audit_sequence = 0
        self._last_transition_audit_bridge_command_sequence = 0
        self._validated_transition_audit_commands: deque[ControllerCommand] = deque()
        self._hold_transition_watermark: int | None = None
        self._last_hold_ack_metadata: dict[str, Any] | None = None
        self._bridge_epoch: str | None = None
        self._puppet_command_session_id: str | None = None
        self._pending_reset: dict[str, Any] | None = None

    @property
    def executes_human_commands(self) -> bool:
        """The bridge, not the 30 Hz GUI loop, owns HUMAN command transport."""

        return True

    @property
    def executes_transition_commands(self) -> bool:
        """The bridge applies and audits takeover hold/alignment commands."""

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

    @property
    def last_hold_ack_metadata(self) -> Mapping[str, Any] | None:
        return None if self._last_hold_ack_metadata is None else dict(self._last_hold_ack_metadata)

    @property
    def bridge_epoch(self) -> str:
        return self._require_bridge_epoch()

    def _require_bridge_epoch(self) -> str:
        epoch = self._bridge_epoch
        if epoch is None:
            raise PiperBridgeProtocolError("Piper bridge epoch is not pinned")
        return epoch

    def connect(self) -> None:
        self._bridge_epoch = None
        self._puppet_command_session_id = None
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
                    self._policy_pause_source_session = None
                    self._policy_pause_source_sequence = None
                    self._policy_paused = False
                    self._last_human_sequence = 0
                    self._last_human_bridge_command_sequence = 0
                    self._last_transition_sequence = 0
                    self._last_transition_bridge_command_sequence = 0
                    self._last_transition_audit_sequence = 0
                    self._last_transition_audit_bridge_command_sequence = 0
                    self._validated_transition_audit_commands.clear()
                    self._hold_transition_watermark = None
                    self._last_hold_ack_metadata = None
                    self._pending_reset = None
                    return
            self._sleep(0.01)
        self._transport.close()
        raise ControllerUnavailableError(
            f"Piper bridge at {self._config.host}:{self._config.port} did not publish a valid heartbeat"
        )

    def connect_replacement(
        self,
        *,
        previous_bridge_session_id: str,
        previous_transition_sequence: int,
    ) -> str:
        """Connect a fresh bridge without resetting collection-global audit IDs."""

        if (
            not isinstance(previous_bridge_session_id, str)
            or len(previous_bridge_session_id) != 32
            or any(character not in "0123456789abcdef" for character in previous_bridge_session_id)
        ):
            raise ValueError("previous bridge session ID must be 32 lowercase hex characters")
        if (
            isinstance(previous_transition_sequence, bool)
            or not isinstance(previous_transition_sequence, int)
            or not 0 <= previous_transition_sequence <= 2**32 - 1
        ):
            raise ValueError("previous transition sequence must be in [0, 2^32-1]")
        try:
            self.connect()
            replacement_epoch = self._require_bridge_epoch()
            if replacement_epoch == previous_bridge_session_id:
                raise PiperBridgeProtocolError("replacement bridge reused the retired process epoch")
            self._transport.send(
                {
                    "protocol_version": PIPER_BRIDGE_PROTOCOL_VERSION,
                    "message_type": "audit_resume",
                    "active_sides": list(self._config.active_sides),
                    "previous_bridge_session_id": previous_bridge_session_id,
                    "previous_transition_sequence": previous_transition_sequence,
                }
            )
            deadline = self._clock() + self._config.status_timeout_seconds
            while self._clock() < deadline:
                status = self._validated_status(require_fresh=True)
                if status is not None and (
                    status.payload.get("previous_bridge_session_id") == previous_bridge_session_id
                    and status.payload.get("last_transition_sequence") == previous_transition_sequence
                    and status.payload.get("phase") == "policy"
                ):
                    self._transport.prime_transition_sequence(previous_transition_sequence)
                    self._last_transition_sequence = previous_transition_sequence
                    self._last_transition_audit_sequence = previous_transition_sequence
                    self._last_transition_bridge_command_sequence = 0
                    self._last_transition_audit_bridge_command_sequence = 0
                    return replacement_epoch
                self._sleep(0.001)
            raise ControllerUnavailableError("replacement bridge did not acknowledge its audit watermark")
        except Exception:
            self.close()
            raise

    def _validated_status(
        self,
        *,
        require_fresh: bool,
        allow_terminal: bool = False,
    ) -> ReceivedBridgeMessage | None:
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
        epoch = payload.get("bridge_session_id")
        command_session = payload.get("puppet_command_session_id")
        if (
            not isinstance(epoch, str)
            or len(epoch) != 32
            or any(character not in "0123456789abcdef" for character in epoch)
            or command_session != f"tailrl_bridge_command:{epoch}"
        ):
            raise PiperBridgeProtocolError("bridge status epoch/session identity is invalid")
        if self._bridge_epoch is None:
            self._bridge_epoch = epoch
            self._puppet_command_session_id = command_session
        elif epoch != self._bridge_epoch or command_session != self._puppet_command_session_id:
            raise PiperBridgeProtocolError("bridge epoch changed during this client connection")
        if require_fresh and self._clock() - message.received_at > self._config.status_timeout_seconds:
            raise ControllerUnavailableError("Piper bridge heartbeat is stale")
        phase = payload.get("phase")
        if phase in ("fault", "closed") and not allow_terminal:
            raise ControllerUnavailableError(f"Piper bridge {phase}: {payload.get('fault', 'unknown fault')}")
        for key in (
            "policy_action_generation",
            "policy_pause_generation",
            "last_resumed_policy_pause_generation",
            "last_transition_sequence",
        ):
            value = payload.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise PiperBridgeProtocolError(f"bridge status {key} must be a non-negative integer")
        received_token = _validated_optional_policy_token(
            payload,
            session_key="policy_source_session",
            sequence_key="policy_source_sequence",
        )
        applied_token = _validated_optional_policy_token(
            payload,
            session_key="last_applied_policy_source_session",
            sequence_key="last_applied_policy_source_sequence",
        )
        pause_token = _validated_optional_policy_token(
            payload,
            session_key="policy_pause_source_session",
            sequence_key="policy_pause_source_sequence",
            allow_zero=phase in ("reset", "policy_paused", "policy_resuming"),
        )
        resumed_token = _validated_optional_policy_token(
            payload,
            session_key="last_resumed_policy_source_session",
            sequence_key="last_resumed_policy_source_sequence",
        )
        pending_resume_token = _validated_optional_policy_token(
            payload,
            session_key="pending_policy_resume_source_session",
            sequence_key="pending_policy_resume_source_sequence",
        )
        if applied_token is not None:
            if received_token is None or applied_token[0] != received_token[0] or applied_token[1] > received_token[1]:
                raise PiperBridgeProtocolError("bridge applied POLICY token is ahead of/inconsistent with reception")
        if phase in ("reset", "policy_paused", "policy_resuming"):
            if pause_token is None:
                raise PiperBridgeProtocolError("bridge reset/pause status omitted its POLICY baseline token")
            if pause_token[1] == 0:
                if applied_token is not None:
                    raise PiperBridgeProtocolError("zero POLICY baseline conflicts with an applied token")
            elif pause_token != applied_token:
                raise PiperBridgeProtocolError("bridge POLICY pause token is not its last applied source token")
        if phase == "policy_resuming":
            if pending_resume_token is None or received_token != pending_resume_token:
                raise PiperBridgeProtocolError("bridge POLICY resume token is not its latest received source token")
        elif pending_resume_token is not None:
            raise PiperBridgeProtocolError("bridge exposed a pending POLICY resume token outside policy_resuming")
        if resumed_token is not None and applied_token is not None:
            if resumed_token[0] != applied_token[0] or resumed_token[1] > applied_token[1]:
                raise PiperBridgeProtocolError("bridge resumed POLICY token is not an applied token")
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
            pause_token = _validated_optional_policy_token(
                payload,
                session_key="policy_pause_source_session",
                sequence_key="policy_pause_source_sequence",
                allow_zero=True,
            )
            if pause_token != (self._policy_pause_source_session, self._policy_pause_source_sequence):
                raise PiperBridgeProtocolError("Piper bridge pause source token changed unexpectedly")

    def assert_reset_ready(self) -> None:
        """Require a fresh bridge phase from which a reserved RESET may begin."""

        with self._lock:
            if self._hold_sent or not self._transport.connected:
                raise ControllerUnavailableError("Piper bridge is not available for RESET")
            status = self._validated_status(require_fresh=True)
            if status is None:
                raise ControllerUnavailableError("Piper bridge has no fresh RESET readiness status")
            phase = status.payload.get("phase")
            if phase not in ("policy", "policy_paused"):
                raise ControllerUnavailableError(f"Piper bridge cannot begin RESET from phase={phase!r}")
            if phase == "policy_paused" and not self._policy_paused:
                raise ControllerUnavailableError("Piper bridge pause state disagrees with the adapter")

    def prepare_reset(
        self,
        *,
        round_id: str,
        group_id: str,
        episode_id: str,
        initial_config_id: str,
        member_index: int,
        attempt_number: int,
        reset_transaction_id: str,
        reset_config_hash: str,
        reset_source_session: str,
        policy_source_session: str,
        bridge_epoch: str,
    ) -> None:
        """Bind one reserved collection identity to the bridge RESET owner."""

        payload = {
            "round_id": round_id,
            "group_id": group_id,
            "episode_id": episode_id,
            "initial_config_id": initial_config_id,
            "member_index": member_index,
            "attempt_number": attempt_number,
            "reset_transaction_id": reset_transaction_id,
            "reset_config_hash": reset_config_hash,
            "reset_source_session": reset_source_session,
            "policy_source_session": policy_source_session,
            "bridge_epoch": bridge_epoch,
        }
        if bridge_epoch != self._require_bridge_epoch():
            raise ValueError("RESET bridge epoch differs from the connected bridge")
        if self._pending_request is not None or self._pending_reset is not None:
            raise RuntimeError("cannot begin RESET while another request is pending")
        with self._lock:
            try:
                self.assert_reset_ready()
                self._transport.send(
                    {
                        "protocol_version": PIPER_BRIDGE_PROTOCOL_VERSION,
                        "message_type": "reset_prepare",
                        "active_sides": list(self._config.active_sides),
                        **payload,
                    }
                )
                deadline = self._clock() + self._config.status_timeout_seconds
                while self._clock() < deadline:
                    status = self._validated_status(require_fresh=True)
                    if status is not None and status.payload.get("phase") == "reset":
                        if any(status.payload.get(key) != value for key, value in payload.items()):
                            raise PiperBridgeProtocolError("RESET prepare status identity mismatch")
                        pause_token = _validated_optional_policy_token(
                            status.payload,
                            session_key="policy_pause_source_session",
                            sequence_key="policy_pause_source_sequence",
                            allow_zero=True,
                        )
                        if pause_token is None or pause_token[0] != policy_source_session:
                            raise PiperBridgeProtocolError("RESET prepare did not establish a POLICY baseline")
                        self._policy_pause_generation = int(status.payload["policy_pause_generation"])
                        self._policy_pause_action_generation = int(
                            status.payload.get("policy_pause_action_generation", 0)
                        )
                        self._policy_pause_source_session, self._policy_pause_source_sequence = pause_token
                        self._pending_reset = dict(payload)
                        self._policy_paused = False
                        return
                    self._sleep(0.001)
                raise ControllerUnavailableError("timed out waiting for RESET prepare acknowledgement")
            except Exception as exc:
                self._fail_closed_lifecycle("RESET prepare failed", exc)

    def complete_reset(
        self,
        *,
        final_reset_source_sequence: int,
        final_bridge_command_sequence: int,
        final_action: Sequence[float],
    ) -> Mapping[str, Any]:
        """Close RESET at exact source/hardware watermarks and remain paused."""

        with self._lock:
            pending = self._pending_reset
            if pending is None:
                raise RuntimeError("no RESET transaction is pending")
            action = _validated_action14(final_action, name="RESET final_action")
            completion = {
                **pending,
                "final_reset_source_sequence": final_reset_source_sequence,
                "final_bridge_command_sequence": final_bridge_command_sequence,
                "final_action": list(action),
            }
            try:
                self._transport.send(
                    {
                        "protocol_version": PIPER_BRIDGE_PROTOCOL_VERSION,
                        "message_type": "reset_complete",
                        "active_sides": list(self._config.active_sides),
                        **completion,
                    }
                )
                deadline = self._clock() + self._config.status_timeout_seconds
                while self._clock() < deadline:
                    status = self._validated_status(require_fresh=True)
                    if status is None:
                        self._sleep(0.001)
                        continue
                    phase = status.payload.get("phase")
                    if phase == "policy_paused":
                        completed = status.payload.get("last_completed_reset")
                        expected = {
                            "reset_transaction_id": pending["reset_transaction_id"],
                            "attempt_number": pending["attempt_number"],
                            "reset_source_session": pending["reset_source_session"],
                            "final_reset_source_sequence": final_reset_source_sequence,
                            "final_bridge_command_sequence": final_bridge_command_sequence,
                            "reset_config_id": pending["initial_config_id"],
                            "reset_config_hash": pending["reset_config_hash"],
                            "bridge_epoch": pending["bridge_epoch"],
                            "final_action": list(action),
                        }
                        if not isinstance(completed, Mapping) or any(
                            completed.get(key) != value for key, value in expected.items()
                        ):
                            raise PiperBridgeProtocolError("RESET completion status watermark mismatch")
                        completed_at = completed.get("completed_at")
                        if (
                            isinstance(completed_at, bool)
                            or not isinstance(completed_at, int | float)
                            or not math.isfinite(completed_at)
                        ):
                            raise PiperBridgeProtocolError("RESET completion timestamp is invalid")
                        pause_token = _validated_optional_policy_token(
                            status.payload,
                            session_key="policy_pause_source_session",
                            sequence_key="policy_pause_source_sequence",
                            allow_zero=True,
                        )
                        if pause_token is None or pause_token[0] != pending["policy_source_session"]:
                            raise PiperBridgeProtocolError("RESET completion lost its POLICY pause baseline")
                        self._policy_pause_source_session, self._policy_pause_source_sequence = pause_token
                        self._policy_paused = True
                        self._pending_reset = None
                        return dict(completed)
                    if phase != "reset":
                        raise PiperBridgeProtocolError(f"unexpected bridge phase during RESET completion: {phase!r}")
                    self._sleep(0.001)
                raise ControllerUnavailableError("timed out waiting for RESET completion acknowledgement")
            except Exception as exc:
                self._fail_closed_lifecycle("RESET completion failed", exc)

    def fail_reset(self, reason: str) -> int:
        if self._pending_reset is None:
            raise RuntimeError("no RESET transaction is pending")
        return self.hold(f"RESET failed: {reason}")

    def pause_policy(self, reason: str) -> None:
        """Enter a recoverable 100 Hz hold, acknowledged by bridge generation."""

        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Piper POLICY pause reason must be non-empty")
        with self._lock:
            if self._pending_request is not None or self._pending_reset is not None:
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
                            pause_token = _validated_optional_policy_token(
                                payload,
                                session_key="policy_pause_source_session",
                                sequence_key="policy_pause_source_sequence",
                            )
                            if pause_token is None:
                                raise PiperBridgeProtocolError("POLICY pause ACK omitted its applied source token")
                            self._policy_pause_source_session, self._policy_pause_source_sequence = pause_token
                            self._policy_paused = True
                            return
                        if phase != "policy":
                            raise PiperBridgeProtocolError(f"unexpected bridge phase during POLICY pause: {phase!r}")
                    self._sleep(0.01)
                raise ControllerUnavailableError("timed out waiting for POLICY pause acknowledgement")
            except Exception as exc:
                self._fail_closed_lifecycle("POLICY pause failed", exc)

    def resume_policy(self, *, expected_source_session: str, expected_source_sequence: int) -> None:
        """Apply and acknowledge exactly the post-pause no-motion seed."""

        with self._lock:
            if (
                not self._policy_paused
                or self._policy_pause_action_generation is None
                or self._policy_pause_source_session is None
                or self._policy_pause_source_sequence is None
            ):
                raise RuntimeError("Piper POLICY is not paused")
            if not isinstance(expected_source_session, str) or not expected_source_session.strip():
                raise ValueError("expected POLICY source session must be non-empty")
            if (
                isinstance(expected_source_sequence, bool)
                or not isinstance(expected_source_sequence, int)
                or not 1 <= expected_source_sequence <= 2**32 - 1
            ):
                raise ValueError("expected POLICY source sequence is invalid")
            if (
                expected_source_session != self._policy_pause_source_session
                or expected_source_sequence <= self._policy_pause_source_sequence
            ):
                raise ValueError("resume seed token must be newer than the paused applied token in the same session")

            generation = self._policy_pause_generation
            expected_token = (expected_source_session, expected_source_sequence)
            try:
                # ROS target publication and TCP lifecycle messages are
                # independent transports.  Wait until a fresh heartbeat says
                # the bridge received this exact seed before sending resume.
                deadline = self._clock() + self._config.status_timeout_seconds
                while self._clock() < deadline:
                    self.assert_policy_paused()
                    status = self._validated_status(require_fresh=True)
                    assert status is not None
                    received_token = _validated_optional_policy_token(
                        status.payload,
                        session_key="policy_source_session",
                        sequence_key="policy_source_sequence",
                    )
                    if received_token == expected_token:
                        break
                    if received_token is not None and (
                        received_token[0] != expected_source_session or received_token[1] > expected_source_sequence
                    ):
                        raise PiperBridgeProtocolError(
                            "bridge received a POLICY token that cannot match the requested resume seed"
                        )
                    self._sleep(0.01)
                else:
                    raise ControllerUnavailableError("timed out waiting for the exact post-pause POLICY seed")

                self._transport.send(
                    {
                        "protocol_version": PIPER_BRIDGE_PROTOCOL_VERSION,
                        "message_type": "policy_resume",
                        "pause_generation": generation,
                        "expected_policy_source_session": expected_source_session,
                        "expected_policy_source_sequence": expected_source_sequence,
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
                            applied_token = _validated_optional_policy_token(
                                payload,
                                session_key="last_applied_policy_source_session",
                                sequence_key="last_applied_policy_source_sequence",
                            )
                            resumed_token = _validated_optional_policy_token(
                                payload,
                                session_key="last_resumed_policy_source_session",
                                sequence_key="last_resumed_policy_source_sequence",
                            )
                            if applied_token != expected_token or resumed_token != expected_token:
                                raise PiperBridgeProtocolError("POLICY resume ACK did not apply the exact seed token")
                            self._policy_paused = False
                            self._policy_pause_action_generation = None
                            self._policy_pause_source_session = None
                            self._policy_pause_source_sequence = None
                            self.assert_policy_ready()
                            return
                        if phase not in ("policy_paused", "policy_resuming"):
                            raise PiperBridgeProtocolError(f"unexpected bridge phase during POLICY resume: {phase!r}")
                    self._sleep(0.01)
                raise ControllerUnavailableError("timed out waiting for POLICY resume acknowledgement")
            except Exception as exc:
                self._fail_closed_lifecycle("POLICY resume failed", exc)

    def _fail_closed_lifecycle(self, context: str, cause: BaseException) -> None:
        reason = f"{context}: {cause}"
        hold_error = None
        if not self._hold_sent:
            try:
                self.hold(reason)
            except Exception as exc:  # noqa: BLE001 - preserve the lifecycle cause below
                hold_error = exc
                # An unacknowledged hold is not a safe state.  Closing the
                # socket forces bridge-side EOF fail-closed instead of leaving
                # a live HUMAN/POLICY owner behind a dead client reader.
                self._transport.close()
                self._hold_sent = True
        self._policy_paused = False
        self._policy_pause_action_generation = None
        self._policy_pause_source_session = None
        self._policy_pause_source_sequence = None
        self._ready_confirmation = None
        self._operator_confirm_sent_for_request = None
        if hold_error is not None:
            reason = f"{reason}; fail-closed hold acknowledgement failed: {hold_error}"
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

    def confirmation_applied(self, confirmation: ControllerConfirmation) -> ControllerConfirmation:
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
                    human = None
                    if ack is not None:
                        ack_sequence = ack.payload.get("human_sequence")
                        if ack.payload.get("request_id") != request.request_id:
                            raise PiperBridgeProtocolError("Piper HUMAN commit ACK request_id mismatch")
                        if isinstance(ack_sequence, bool) or not isinstance(ack_sequence, int) or ack_sequence <= 0:
                            raise PiperBridgeProtocolError("Piper HUMAN commit ACK sequence is invalid")
                        human = self._transport.take_human_command_for_commit(request.request_id, ack_sequence)
                    if ack is not None and human is not None:
                        hardware_timestamp, transition_watermark, commit_proof = self._validate_human_commit_ack(
                            ack,
                            human,
                            request,
                        )
                        if status is None or status.payload.get("phase") != "human":
                            raise PiperBridgeProtocolError("HUMAN commit ACK arrived without a HUMAN status")
                        if hardware_timestamp < confirmation.effective_at:
                            raise PiperBridgeProtocolError(
                                "HUMAN hardware apply timestamp predates its ready confirmation"
                            )
                        applied = ControllerConfirmation(
                            request_id=confirmation.request_id,
                            target_state=confirmation.target_state,
                            effective_at=hardware_timestamp,
                            effective_command_seq=confirmation.effective_command_seq,
                            transition_watermark=transition_watermark,
                            hardware_commit_proof=commit_proof,
                        )
                        self._validated_transition_audit_commands.extend(
                            self._drain_transition_hardware_commands_for_request(request)
                        )
                        if self._last_transition_audit_sequence != transition_watermark:
                            raise PiperBridgeProtocolError(
                                "HUMAN commit watermark is ahead of the validated TRANSITION audit stream"
                            )
                        self._pending_request = None
                        self._ready_confirmation = None
                        self._operator_confirm_sent_for_request = None
                        return applied
                    self._sleep(0.01)
                raise ControllerUnavailableError("timed out waiting for first applied HUMAN command ACK")
            except Exception as exc:
                self._fail_closed_lifecycle("HUMAN commit failed", exc)

    def _validate_human_commit_ack(
        self,
        ack: ReceivedBridgeMessage,
        human: ReceivedBridgeMessage,
        request: StateChangeRequest,
    ) -> tuple[float, int, dict[str, Any]]:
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
            "intervention_id": request.intervention_id,
            "active_sides": list(self._config.active_sides),
        }
        if any(ack_payload.get(key) != value for key, value in expected_ack.items()):
            raise PiperBridgeProtocolError("Piper HUMAN commit ACK does not match the pending request")
        if ack_payload.get("human_sequence") != 1:
            raise PiperBridgeProtocolError("Piper HUMAN commit ACK must identify human_sequence=1")
        transition_watermark = ack_payload.get("last_transition_sequence")
        if (
            isinstance(transition_watermark, bool)
            or not isinstance(transition_watermark, int)
            or transition_watermark <= 0
        ):
            raise PiperBridgeProtocolError("Piper HUMAN commit ACK has no positive TRANSITION watermark")
        ack_apply = _validated_hardware_apply(
            ack_payload.get("hardware_apply"),
            expected_source="human",
            expected_bridge_epoch=self._require_bridge_epoch(),
        )
        timestamp = ack_payload.get("hardware_command_timestamp")
        if isinstance(timestamp, bool) or not isinstance(timestamp, int | float) or not math.isfinite(timestamp):
            raise PiperBridgeProtocolError("Piper HUMAN commit ACK timestamp must be finite")
        if not math.isclose(
            float(timestamp),
            max(ack_apply["driver_ack_receipt_monotonic"].values()),
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise PiperBridgeProtocolError("Piper HUMAN commit timestamp is not its driver ACK boundary")

        human_payload = human.payload
        if human_payload.get("sequence") != 1:
            raise PiperBridgeProtocolError("first HUMAN command ACK must have sequence=1")
        if human_payload.get("commit_request_id") != request.request_id:
            raise PiperBridgeProtocolError("first HUMAN command request_id mismatch")
        if human_payload.get("commit_requested_command_seq") != request.requested_command_seq:
            raise PiperBridgeProtocolError("first HUMAN command sequence boundary mismatch")
        if human_payload.get("commit_intervention_id") != request.intervention_id:
            raise PiperBridgeProtocolError("first HUMAN command intervention_id mismatch")
        if human_payload.get("active_sides") != list(self._config.active_sides):
            raise PiperBridgeProtocolError("first HUMAN command active_sides mismatch")
        human_apply = _validated_hardware_apply(
            human_payload.get("hardware_apply"),
            expected_source="human",
            expected_bridge_epoch=self._require_bridge_epoch(),
        )
        if human_apply != ack_apply:
            raise PiperBridgeProtocolError("HUMAN commit ACK and first command identify different hardware writes")
        human_timestamp = human_payload.get("hardware_command_timestamp")
        if (
            isinstance(human_timestamp, bool)
            or not isinstance(human_timestamp, int | float)
            or not math.isfinite(human_timestamp)
            or not math.isclose(float(human_timestamp), float(timestamp), rel_tol=0.0, abs_tol=1e-12)
        ):
            raise PiperBridgeProtocolError("HUMAN commit ACK and command timestamps differ")
        try:
            proof = json.loads(
                json.dumps(
                    {
                        "schema_version": "tailrl_human_commit_proof_v1",
                        "commit_ack": dict(ack_payload),
                        "first_human_command": dict(human_payload),
                    },
                    allow_nan=False,
                )
            )
        except (TypeError, ValueError) as exc:  # pragma: no cover - validated payload is JSON wire data
            raise PiperBridgeProtocolError("HUMAN commit proof is not canonical JSON") from exc
        return float(timestamp), transition_watermark, proof

    def read_human_command(self, observation: Mapping[str, Any]) -> ControllerCommand:
        if self._hold_sent:
            raise ControllerUnavailableError("Piper bridge is in a fail-closed hold")
        not_before = -math.inf
        capture_timing = observation.get("capture_timing")
        if isinstance(capture_timing, Mapping) and "snapshot_monotonic_seconds" in capture_timing:
            raw_not_before = capture_timing.get("snapshot_monotonic_seconds")
            if (
                isinstance(raw_not_before, bool)
                or not isinstance(raw_not_before, int | float)
                or not math.isfinite(raw_not_before)
            ):
                raise PiperBridgeProtocolError("HUMAN observation snapshot timestamp is invalid")
            not_before = float(raw_not_before)

        deadline = self._clock() + self._config.human_command_timeout_seconds
        search_after = self._last_human_sequence
        while self._clock() < deadline:
            status = self._validated_status(require_fresh=True)
            if status is None or status.payload.get("phase") != "human":
                phase = None if status is None else status.payload.get("phase")
                raise ControllerUnavailableError(f"Piper bridge is not in the committed HUMAN phase (phase={phase!r})")
            message = self._transport.take_next_human_command(search_after)
            if message is None:
                self._sleep(0.001)
                continue
            command = self._decode_human_command(message)
            sequence = int(command.conversion["bridge_sequence"])
            bridge_sequence = int(command.conversion["hardware_apply"]["bridge_command_sequence"])
            if sequence <= self._last_human_sequence:
                raise PiperBridgeProtocolError("Piper HUMAN command sequence did not strictly advance")
            if bridge_sequence <= self._last_human_bridge_command_sequence:
                raise PiperBridgeProtocolError("Piper HUMAN hardware command sequence did not strictly advance")
            search_after = sequence
            if command.command_timestamp < not_before:
                continue
            self._last_human_sequence = sequence
            self._last_human_bridge_command_sequence = bridge_sequence
            return command
        raise ControllerUnavailableError("timed out waiting for the first applied HUMAN command after observation")

    def read_transition_command(self, observation: Mapping[str, Any]) -> ControllerCommand:
        """Return the first applied transition command after this observation."""

        if self._hold_sent:
            raise ControllerUnavailableError("Piper bridge is in a fail-closed hold")
        request = self._pending_request
        if request is None or request.target_state is not ControlState.HUMAN:
            raise ControllerUnavailableError("Piper bridge has no pending HUMAN transition")
        not_before = self._observation_not_before(observation, source="TRANSITION")
        deadline = self._clock() + self._config.human_command_timeout_seconds
        search_after = self._last_transition_sequence
        while self._clock() < deadline:
            status = self._validated_status(require_fresh=True)
            phase = None if status is None else status.payload.get("phase")
            if phase not in {
                "standby",
                "waiting_teach",
                "waiting_operator_confirmation",
                "aligning",
                "ready_for_commit",
            }:
                raise ControllerUnavailableError(f"Piper bridge is not in a HUMAN transition phase (phase={phase!r})")
            message = self._transport.take_next_transition_command(search_after)
            if message is None:
                self._sleep(0.001)
                continue
            command = self._decode_transition_command(message, request)
            conversion = command.conversion
            assert conversion is not None
            sequence = int(conversion["transition_sequence"])
            bridge_sequence = int(conversion["hardware_apply"]["bridge_command_sequence"])
            if sequence <= self._last_transition_sequence:
                raise PiperBridgeProtocolError("Piper TRANSITION command sequence did not strictly advance")
            if bridge_sequence <= self._last_transition_bridge_command_sequence:
                raise PiperBridgeProtocolError("Piper TRANSITION hardware command sequence did not strictly advance")
            search_after = sequence
            if command.command_timestamp < not_before:
                continue
            self._last_transition_sequence = sequence
            self._last_transition_bridge_command_sequence = bridge_sequence
            return command
        raise ControllerUnavailableError("timed out waiting for the first applied TRANSITION command after observation")

    def drain_transition_hardware_commands(self) -> tuple[ControllerCommand, ...]:
        """Decode the independent 100 Hz audit stream without consuming 30 Hz samples."""

        request = self._pending_request
        result = list(self._validated_transition_audit_commands)
        self._validated_transition_audit_commands.clear()
        if request is None or request.target_state is not ControlState.HUMAN:
            return tuple(result)
        result.extend(self._drain_transition_hardware_commands_for_request(request))
        return tuple(result)

    def _drain_transition_hardware_commands_for_request(
        self,
        request: StateChangeRequest,
    ) -> tuple[ControllerCommand, ...]:
        result = []
        for message in self._transport.drain_transition_hardware_commands():
            command = self._decode_transition_command(message, request)
            conversion = command.conversion
            assert conversion is not None
            sequence = int(conversion["transition_sequence"])
            bridge_sequence = int(conversion["hardware_apply"]["bridge_command_sequence"])
            if sequence != self._last_transition_audit_sequence + 1:
                raise PiperBridgeProtocolError("Piper TRANSITION audit sequence is not contiguous")
            if bridge_sequence <= self._last_transition_audit_bridge_command_sequence:
                raise PiperBridgeProtocolError("Piper TRANSITION audit hardware sequence did not strictly advance")
            self._last_transition_audit_sequence = sequence
            self._last_transition_audit_bridge_command_sequence = bridge_sequence
            result.append(command)
        return tuple(result)

    @staticmethod
    def _observation_not_before(observation: Mapping[str, Any], *, source: str) -> float:
        not_before = -math.inf
        capture_timing = observation.get("capture_timing")
        if isinstance(capture_timing, Mapping) and "snapshot_monotonic_seconds" in capture_timing:
            raw_not_before = capture_timing.get("snapshot_monotonic_seconds")
            if (
                isinstance(raw_not_before, bool)
                or not isinstance(raw_not_before, int | float)
                or not math.isfinite(raw_not_before)
            ):
                raise PiperBridgeProtocolError(f"{source} observation snapshot timestamp is invalid")
            not_before = float(raw_not_before)
        return not_before

    def _decode_transition_command(
        self,
        message: ReceivedBridgeMessage,
        request: StateChangeRequest,
    ) -> ControllerCommand:
        age = self._clock() - message.received_at
        if age < -1e-6 or age > self._config.human_command_timeout_seconds:
            raise ControllerUnavailableError(f"Piper TRANSITION command is stale ({age:.3f}s)")
        payload = message.payload
        if payload.get("protocol_version") != PIPER_BRIDGE_PROTOCOL_VERSION:
            raise PiperBridgeProtocolError("TRANSITION command protocol version mismatch")
        expected_request = {
            "request_id": request.request_id,
            "attempt_number": request.attempt_number,
            "target_state": ControlState.HUMAN.value,
            "requested_command_seq": request.requested_command_seq,
            "intervention_id": request.intervention_id,
            "active_sides": list(self._config.active_sides),
            "control_source": ControlState.TRANSITION.value,
            "ever_intervened": True,
            "training_eligible": False,
            "correction_exclusion_reason": "transition_control",
        }
        if any(payload.get(key) != value for key, value in expected_request.items()):
            raise PiperBridgeProtocolError("TRANSITION command does not match the pending HUMAN request")
        sequence = payload.get("sequence")
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence <= 0:
            raise PiperBridgeProtocolError("Piper TRANSITION command sequence must be positive")
        command_id = payload.get("command_id")
        if not isinstance(command_id, str) or not command_id.strip():
            raise PiperBridgeProtocolError("Piper TRANSITION command_id must be non-empty")
        phase = payload.get("phase")
        intent_source = payload.get("intent_source")
        allowed_source = {
            "standby": "hold",
            "waiting_teach": "hold",
            "waiting_operator_confirmation": "hold",
            "aligning": "alignment",
            "ready_for_commit": "alignment",
        }
        if allowed_source.get(phase) != intent_source:
            raise PiperBridgeProtocolError("Piper TRANSITION phase/intent source is invalid")
        action = _validated_action14(payload.get("action"), name="Piper TRANSITION action")
        hardware_apply = _validated_hardware_apply(
            payload.get("hardware_apply"),
            expected_source=intent_source,
            expected_bridge_epoch=self._require_bridge_epoch(),
        )
        observation_timestamp = payload.get("observation_timestamp")
        command_timestamp = payload.get("hardware_command_timestamp")
        if (
            isinstance(observation_timestamp, bool)
            or not isinstance(observation_timestamp, int | float)
            or not math.isfinite(observation_timestamp)
            or isinstance(command_timestamp, bool)
            or not isinstance(command_timestamp, int | float)
            or not math.isfinite(command_timestamp)
            or float(command_timestamp) < float(observation_timestamp)
        ):
            raise PiperBridgeProtocolError("Piper TRANSITION command timestamps are invalid")
        if not math.isclose(
            float(command_timestamp),
            max(hardware_apply["driver_ack_receipt_monotonic"].values()),
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise PiperBridgeProtocolError("Piper TRANSITION timestamp is not its driver ACK boundary")
        conversion = {
            "name": "piper_transition_hold_alignment",
            "layout": "left_joints_6_gripper_m_right_joints_6_gripper_m",
            "joint_units": "rad",
            "gripper_units": "m",
            "transition_sequence": sequence,
            "transition_command_id": command_id.strip(),
            "observation_timestamp": float(observation_timestamp),
            "phase": phase,
            "intent_source": intent_source,
            "request_id": request.request_id,
            "attempt_number": request.attempt_number,
            "requested_command_seq": request.requested_command_seq,
            "intervention_id": request.intervention_id,
            "servo_rate_hz": payload.get("servo_rate_hz"),
            "active_sides": list(self._config.active_sides),
            "training_eligible": False,
            "correction_exclusion_reason": "transition_control",
            "hardware_apply": hardware_apply,
        }
        return ControllerCommand(
            action=action,
            command_timestamp=float(command_timestamp),
            conversion=conversion,
        )

    def _decode_human_command(self, message: ReceivedBridgeMessage) -> ControllerCommand:
        age = self._clock() - message.received_at
        if age < -1e-6 or age > self._config.human_command_timeout_seconds:
            raise ControllerUnavailableError(f"Piper HUMAN command is stale ({age:.3f}s)")
        payload = message.payload
        if payload.get("protocol_version") != PIPER_BRIDGE_PROTOCOL_VERSION:
            raise PiperBridgeProtocolError("HUMAN command protocol version mismatch")
        sequence = payload.get("sequence")
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence <= 0:
            raise PiperBridgeProtocolError("Piper HUMAN command sequence must be positive")
        if payload.get("active_sides") != list(self._config.active_sides):
            raise PiperBridgeProtocolError("Piper HUMAN command active_sides mismatch")
        action = _validated_action14(payload.get("action"), name="Piper HUMAN action")
        raw_master_action, saturation = _validated_human_saturation(payload, action=action)
        hardware_apply = _validated_hardware_apply(
            payload.get("hardware_apply"),
            expected_source="human",
            expected_bridge_epoch=self._require_bridge_epoch(),
        )
        command_timestamp = payload.get("hardware_command_timestamp")
        if (
            isinstance(command_timestamp, bool)
            or not isinstance(command_timestamp, int | float)
            or not math.isfinite(command_timestamp)
        ):
            raise PiperBridgeProtocolError("Piper HUMAN command timestamp must be finite")
        if not math.isclose(
            float(command_timestamp),
            max(hardware_apply["driver_ack_receipt_monotonic"].values()),
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise PiperBridgeProtocolError("Piper HUMAN command timestamp is not its driver ACK boundary")
        conversion = {
            "name": "piper_absolute_joint_and_gripper",
            "layout": "left_joints_6_gripper_m_right_joints_6_gripper_m",
            "joint_units": "rad",
            "gripper_units": "m",
            "bridge_sequence": sequence,
            "servo_rate_hz": payload.get("servo_rate_hz"),
            "master_feedback_timestamps": payload.get("master_feedback_timestamps"),
            "active_sides": list(self._config.active_sides),
            "raw_master_action": list(raw_master_action),
            "gripper_saturation": saturation,
            "hardware_apply": hardware_apply,
        }
        return ControllerCommand(
            action=action,
            command_timestamp=float(command_timestamp),
            conversion=conversion,
        )

    def hold(self, reason: str) -> int:
        """Enter irreversible hold and prove its final audit watermark."""

        try:
            return self._hold_and_wait_locked(reason)
        except Exception:
            # Every ambiguous protocol/I/O failure must become peer-visible
            # EOF so the bridge independently revokes servo ownership.
            self._transport.close()
            raise

    def _hold_and_wait_locked(self, reason: str) -> int:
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
                return 0 if self._hold_transition_watermark is None else self._hold_transition_watermark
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
            deadline = self._clock() + self._config.status_timeout_seconds
            hold_ack = None
            while self._clock() < deadline:
                if not self._transport.connected:
                    raise ControllerUnavailableError("Piper bridge disconnected before acknowledging hold")
                hold_ack = self._transport.latest_hold_ack()
                if hold_ack is not None:
                    break
                self._sleep(0.001)
            if hold_ack is None:
                self._transport.close()
                raise ControllerUnavailableError("timed out waiting for Piper fail-closed hold acknowledgement")
            age = self._clock() - hold_ack.received_at
            ack_payload = hold_ack.payload
            request = self._pending_request
            expected_request = {}
            if request is not None:
                expected_request = {
                    "request_id": request.request_id,
                    "attempt_number": request.attempt_number,
                    "target_state": request.target_state.value,
                    "requested_command_seq": request.requested_command_seq,
                    "intervention_id": request.intervention_id,
                }
            reset = self._pending_reset
            if reset is not None:
                expected_request.update(reset)
            expected_keys = {
                "protocol_version",
                "message_type",
                "phase",
                "fault",
                "reason",
                "ack_timestamp",
                "bridge_session_id",
                "puppet_command_session_id",
                "last_transition_sequence",
                "last_bridge_command_sequence",
                "last_reset_source_sequence",
                "last_reset_bridge_command_sequence",
                "hardware_fail_closed",
                "ack_semantics",
                "active_sides",
                *expected_request,
            }
            if (
                age < -1e-6
                or age > self._config.status_timeout_seconds
                or set(ack_payload) != expected_keys
                or ack_payload.get("protocol_version") != PIPER_BRIDGE_PROTOCOL_VERSION
                or ack_payload.get("message_type") != "hold_ack"
                or ack_payload.get("phase") != "fault"
                or ack_payload.get("reason") != reason.strip()
                or ack_payload.get("bridge_session_id") != self._require_bridge_epoch()
                or ack_payload.get("puppet_command_session_id") != self._puppet_command_session_id
                or ack_payload.get("active_sides") != list(self._config.active_sides)
                or ack_payload.get("hardware_fail_closed") is not True
                or ack_payload.get("ack_semantics") != "hardware_fail_closed_returned_without_exception"
                or any(ack_payload.get(key) != value for key, value in expected_request.items())
            ):
                self._transport.close()
                raise PiperBridgeProtocolError("Piper hold acknowledgement does not match the safety request")
            bridge_watermark = ack_payload.get("last_bridge_command_sequence")
            transition_watermark = ack_payload.get("last_transition_sequence")
            reset_source_watermark = ack_payload.get("last_reset_source_sequence")
            reset_bridge_watermark = ack_payload.get("last_reset_bridge_command_sequence")
            if (
                isinstance(bridge_watermark, bool)
                or not isinstance(bridge_watermark, int)
                or bridge_watermark < 0
                or isinstance(transition_watermark, bool)
                or not isinstance(transition_watermark, int)
                or transition_watermark < self._last_transition_audit_sequence
                or isinstance(reset_source_watermark, bool)
                or not isinstance(reset_source_watermark, int)
                or reset_source_watermark < 0
                or isinstance(reset_bridge_watermark, bool)
                or not isinstance(reset_bridge_watermark, int)
                or reset_bridge_watermark < 0
            ):
                self._transport.close()
                raise PiperBridgeProtocolError("Piper hold acknowledgement has an invalid TRANSITION watermark")
            if request is not None and request.target_state is ControlState.HUMAN:
                self._validated_transition_audit_commands.extend(
                    self._drain_transition_hardware_commands_for_request(request)
                )
                if self._last_transition_audit_sequence != transition_watermark:
                    self._transport.close()
                    raise PiperBridgeProtocolError(
                        "Piper hold acknowledgement arrived before its TRANSITION audit tail"
                    )
            self._hold_sent = True
            self._hold_transition_watermark = transition_watermark
            self._last_hold_ack_metadata = dict(ack_payload)
            self._policy_paused = False
            self._last_human_sequence = 0
            self._last_human_bridge_command_sequence = 0
            self._policy_pause_action_generation = None
            self._policy_pause_source_session = None
            self._policy_pause_source_sequence = None
            self._ready_confirmation = None
            self._operator_confirm_sent_for_request = None
            return transition_watermark

    def _request_payload(self, message_type: str, request: StateChangeRequest) -> dict[str, Any]:
        return {
            "protocol_version": PIPER_BRIDGE_PROTOCOL_VERSION,
            "message_type": message_type,
            "request_id": request.request_id,
            "attempt_number": request.attempt_number,
            "target_state": request.target_state.value,
            "requested_command_seq": request.requested_command_seq,
            "intervention_id": request.intervention_id,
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
            self._policy_pause_source_session = None
            self._policy_pause_source_sequence = None
            self._policy_paused = False
            self._last_human_sequence = 0
            self._last_human_bridge_command_sequence = 0
            self._last_transition_sequence = 0
            self._last_transition_bridge_command_sequence = 0
            self._last_transition_audit_sequence = 0
            self._last_transition_audit_bridge_command_sequence = 0
            self._validated_transition_audit_commands.clear()
            self._hold_transition_watermark = None
            self._last_hold_ack_metadata = None
            self._bridge_epoch = None
            self._puppet_command_session_id = None
            self._pending_reset = None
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
