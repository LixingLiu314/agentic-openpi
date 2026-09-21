"""CPU-only ordering and fail-closed tests for the Piper bridge service."""

# ruff: noqa: PLR2004

from dataclasses import dataclass
import json
import socket
from types import SimpleNamespace

import pytest

from examples.aloha_real.piper_bridge.core import BridgeConfig
from examples.aloha_real.piper_bridge.core import BridgeCore
from examples.aloha_real.piper_bridge.core import MasterFeedback
from examples.aloha_real.piper_bridge.core import PuppetFeedback
from examples.aloha_real.piper_bridge.core import ServoIntent
from examples.aloha_real.piper_bridge.core import TickResult
from examples.aloha_real.piper_bridge.service import BridgeService
from examples.aloha_real.piper_bridge.service import BridgeServiceError
from examples.aloha_real.piper_bridge.service import JsonLineSocketTransport
from examples.aloha_real.piper_bridge.service import ServiceConfig
from examples.aloha_real.piper_bridge.service import SocketConfig


class _Clock:
    def __init__(self) -> None:
        self.value = 10.0

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


@dataclass(frozen=True)
class _Snapshot:
    policy_action: tuple[float, ...] | None
    policy_action_timestamp: float | None
    master_feedback: dict
    puppet_feedback: dict


class _Hardware:
    def __init__(self, snapshot: _Snapshot, events: list | None = None) -> None:
        self.snapshot = snapshot
        self.events = [] if events is None else events
        self.apply_error = None
        self.closed = False

    def validate_ready(self, now=None) -> None:
        self.events.append(("validate", now))

    def refresh(self):
        self.events.append(("refresh",))
        return self.snapshot

    def standby(self, sides) -> None:
        self.events.append(("standby", tuple(sides)))

    def apply(self, intent) -> None:
        self.events.append(("apply", intent.source))
        if self.apply_error is not None:
            raise self.apply_error

    def fail_closed(self, reason="") -> None:
        self.events.append(("fail_closed", reason))

    def close(self) -> None:
        self.closed = True
        self.events.append(("hardware_close",))


class _Client:
    def __init__(self, events: list | None = None) -> None:
        self.is_connected = True
        self.incoming = []
        self.sent = []
        self.events = [] if events is None else events
        self.closed = False

    @property
    def connected(self) -> bool:
        return self.is_connected

    def receive(self):
        values = tuple(self.incoming)
        self.incoming.clear()
        return values

    def send(self, messages) -> None:
        values = tuple(dict(message) for message in messages)
        self.sent.extend(values)
        self.events.append(("send", tuple(value["message_type"] for value in values)))

    def close(self) -> None:
        self.closed = True
        self.is_connected = False


def _feedback(clock: _Clock):
    master = MasterFeedback(
        joints_rad=(0.0,) * 6,
        gripper_m=0.0,
        timestamp=clock(),
        feedback_rate_hz=100.0,
        ctrl_mode=0,
        teach_status=0,
    )
    puppet = PuppetFeedback(
        joints_rad=(0.0,) * 6,
        gripper_m=0.0,
        timestamp=clock(),
        feedback_rate_hz=100.0,
    )
    return master, puppet


def test_real_core_policy_cycle_refreshes_feedback_then_applies() -> None:
    clock = _Clock()
    master, puppet = _feedback(clock)
    snapshot = _Snapshot((0.0,) * 14, clock(), {"right": master}, {"right": puppet})
    hardware = _Hardware(snapshot)
    client = _Client()
    core = BridgeCore(BridgeConfig(), clock=clock)
    service = BridgeService(core, hardware, client, clock=clock)

    service.start()
    service.step()

    assert hardware.events[:2] == [("refresh",), ("validate", clock())]
    assert ("apply", "policy") in hardware.events
    assert client.sent[0]["message_type"] == "status"
    assert core.phase == "policy"


class _CoreWithHumanTick:
    def __init__(self) -> None:
        self.config = SimpleNamespace(servo_rate_hz=100.0)
        self.fault = ""

    def status_message(self, now):
        return {"message_type": "status", "phase": "human", "status_timestamp": now}

    def set_policy_action(self, action, timestamp):
        del action, timestamp

    def update_master_feedback(self, side, feedback):
        del side, feedback

    def update_puppet_feedback(self, side, feedback):
        del side, feedback

    def handle_client_message(self, payload, now):
        del payload
        return self.status_message(now)

    def tick(self, now):
        action = (0.0,) * 14
        return TickResult(
            phase="human",
            servo_intent=ServoIntent(action=action, source="human", timestamp=now),
            standby_sides=(),
            outbound_messages=(
                {
                    "message_type": "commit_ack",
                    "request_id": 7,
                    "requested_command_seq": 42,
                    "hardware_command_timestamp": now,
                },
                {
                    "message_type": "human_command",
                    "action": list(action),
                    "hardware_command_timestamp": now,
                },
            ),
        )

    def report_fault(self, reason, now):
        self.fault = reason
        return self.status_message(now)

    def close(self, reason, now):
        self.fault = reason
        return self.status_message(now)


def test_human_message_is_sent_only_after_hardware_apply() -> None:
    events = []
    clock = _Clock()
    hardware = _Hardware(_Snapshot(None, None, {}, {}), events)
    client = _Client(events)
    service = BridgeService(_CoreWithHumanTick(), hardware, client, clock=clock)
    service.start()
    events.clear()

    service.step()

    assert events == [
        ("refresh",),
        ("apply", "human"),
        ("send", ("commit_ack", "human_command")),
    ]


def test_failed_hardware_apply_never_emits_human_command() -> None:
    events = []
    clock = _Clock()
    hardware = _Hardware(_Snapshot(None, None, {}, {}), events)
    hardware.apply_error = RuntimeError("SDK write failed")
    client = _Client(events)
    service = BridgeService(_CoreWithHumanTick(), hardware, client, clock=clock)
    service.start()
    client.sent.clear()
    events.clear()

    with pytest.raises(BridgeServiceError, match="bridge cycle failed"):
        service.step()

    assert not any(message["message_type"] in ("commit_ack", "human_command") for message in client.sent)
    assert events[0:2] == [("refresh",), ("apply", "human")]
    assert events[2][0] == "fail_closed"


def test_slow_service_loop_faults_closed() -> None:
    clock = _Clock()
    hardware = _Hardware(_Snapshot(None, None, {}, {}))
    client = _Client()
    service = BridgeService(
        _CoreWithHumanTick(),
        hardware,
        client,
        config=ServiceConfig(loop_rate_window_seconds=1.0, startup_grace_seconds=0.0),
        clock=clock,
    )
    service.start()
    clock.advance(1.0)

    with pytest.raises(BridgeServiceError, match="loop rate"):
        service.step()

    assert any(event[0] == "fail_closed" for event in hardware.events)


def test_disconnected_client_faults_closed_and_close_is_idempotent() -> None:
    clock = _Clock()
    hardware = _Hardware(_Snapshot(None, None, {}, {}))
    client = _Client()
    service = BridgeService(_CoreWithHumanTick(), hardware, client, clock=clock)
    service.start()
    client.is_connected = False

    with pytest.raises(BridgeServiceError, match="disconnected"):
        service.step()
    service.close()
    service.close()

    assert hardware.closed
    assert client.closed
    assert sum(event[0] == "hardware_close" for event in hardware.events) == 1


def test_json_line_transport_decodes_partial_messages_and_rejects_invalid_json() -> None:
    first, second = socket.socketpair()
    transport = JsonLineSocketTransport(first, SocketConfig())
    try:
        second.sendall(b'{"message_type":"prepare"}')
        assert transport.receive() == ()
        second.sendall(b'\n{"message_type":"commit"}\n')
        assert transport.receive() == (
            {"message_type": "prepare"},
            {"message_type": "commit"},
        )
        second.sendall(b"not-json\n")
        with pytest.raises(BridgeServiceError, match="invalid JSON"):
            transport.receive()
    finally:
        transport.close()
        second.close()


def test_json_line_transport_sends_compact_newline_delimited_objects() -> None:
    first, second = socket.socketpair()
    transport = JsonLineSocketTransport(first, SocketConfig())
    second.settimeout(1.0)
    try:
        transport.send(({"message_type": "status", "phase": "policy"},))
        payload = second.recv(4096)
        assert payload.endswith(b"\n")
        assert json.loads(payload) == {"message_type": "status", "phase": "policy"}
    finally:
        transport.close()
        second.close()


def test_socket_config_refuses_non_local_binding() -> None:
    with pytest.raises(ValueError, match="localhost"):
        SocketConfig(host="0.0.0.0")
