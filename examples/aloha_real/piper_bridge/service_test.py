"""CPU-only ordering and fail-closed tests for the Piper bridge service."""

# ruff: noqa: PLR2004

from dataclasses import dataclass
import json
import socket
from types import SimpleNamespace

import pytest

from examples.aloha_real.piper_bridge.core import PROTOCOL_VERSION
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
    policy_source_session: str | None = None
    policy_source_sequence: int | None = None
    reset_action: tuple[float, ...] | None = None
    reset_action_timestamp: float | None = None
    reset_source_sequence: int | None = None
    reset_source_session: str | None = None
    reset_transaction_id: str | None = None
    reset_attempt_number: int | None = None
    reset_config_id: str | None = None
    reset_config_hash: str | None = None
    reset_bridge_epoch: str | None = None
    reset_final: bool | None = None
    bridge_session_id: str = "a" * 32
    puppet_command_session_id: str = f"tailrl_bridge_command:{'a' * 32}"


class _Hardware:
    def __init__(self, snapshot: _Snapshot, events: list | None = None) -> None:
        self.snapshot = snapshot
        self.events = [] if events is None else events
        self.apply_error = None
        self.fail_closed_error = None
        self.closed = False
        self.command_sequence = 0
        self.policy_ack_updates = 0
        self._last_apply_metadata = None
        self._last_policy_applied_metadata = None
        self._last_reset_applied_metadata = None
        self._policy_snapshot_consumed = False

    @property
    def bridge_session_id(self):
        return "a" * 32

    @property
    def puppet_command_session_id(self):
        return f"tailrl_bridge_command:{'a' * 32}"

    def validate_ready(self, now=None) -> None:
        self.events.append(("validate", now))

    def refresh(self):
        self.events.append(("refresh",))
        if self.snapshot.policy_action is not None and self._policy_snapshot_consumed:
            return _Snapshot(None, None, self.snapshot.master_feedback, self.snapshot.puppet_feedback)
        self._policy_snapshot_consumed = self.snapshot.policy_action is not None
        return self.snapshot

    def standby(self, sides) -> None:
        self.events.append(("standby", tuple(sides)))

    def apply(self, intent) -> None:
        self.events.append(("apply", intent.source))
        if self.apply_error is not None:
            raise self.apply_error
        self.command_sequence += 1
        writes_master = intent.source in ("policy", "reset")
        receipts = {"left": 10.0 + self.command_sequence, "right": 10.5 + self.command_sequence}
        semantics = (
            "active_master_and_both_puppet_sdk_writes_returned_without_exception_not_physical_settle"
            if writes_master
            else "both_puppet_sdk_writes_returned_without_exception_no_master_position_write_not_physical_settle"
        )
        self._last_apply_metadata = {
            "source": intent.source,
            "bridge_session_id": self.bridge_session_id,
            "puppet_command_session_id": self.puppet_command_session_id,
            "bridge_command_sequence": self.command_sequence,
            "driver_boot_ids": {"left": "1" * 32, "right": "2" * 32},
            "driver_ack_receipt_monotonic": receipts,
            "active_master_sides": ["right"] if writes_master else [],
            "master_jointctrl_returned": writes_master,
            "ack_semantics": semantics,
        }
        token = (intent.policy_source_session, intent.policy_source_sequence)
        previous = None
        if self._last_policy_applied_metadata is not None:
            previous = (
                self._last_policy_applied_metadata["policy_source_session"],
                self._last_policy_applied_metadata["policy_source_sequence"],
            )
        if intent.source == "policy" and token != previous:
            self.policy_ack_updates += 1
            self._last_policy_applied_metadata = {
                "schema_version": "tailrl_policy_applied_v2",
                "policy_source_session": intent.policy_source_session,
                "policy_source_sequence": intent.policy_source_sequence,
                "bridge_session_id": "a" * 32,
                "puppet_command_session_id": f"tailrl_bridge_command:{'a' * 32}",
                "puppet_command_sequence": self.command_sequence,
                "driver_boot_ids": {"left": "1" * 32, "right": "2" * 32},
                "driver_ack_receipt_monotonic": receipts,
                "active_master_sides": ["right"],
                "master_jointctrl_returned": True,
                "applied_action": list(intent.action),
                "ack_semantics": semantics,
            }

    @property
    def last_apply_metadata(self):
        return self._last_apply_metadata

    @property
    def last_policy_applied_metadata(self):
        return self._last_policy_applied_metadata

    @property
    def last_reset_applied_metadata(self):
        return self._last_reset_applied_metadata

    def fail_closed(self, reason="") -> None:
        self.events.append(("fail_closed", reason))
        if self.fail_closed_error is not None:
            raise self.fail_closed_error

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
    snapshot = _Snapshot(
        (0.0,) * 14,
        clock(),
        {"right": master},
        {"right": puppet},
        "tailrl_policy_source:service-test",
        1,
    )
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


def test_cycle_timestamp_is_sampled_after_refresh_feedback() -> None:
    """A receipt created inside refresh must not look newer than core time."""

    clock = _Clock()

    class _RefreshAdvancesClock(_Hardware):
        def refresh(self):
            clock.advance(0.001)
            master, puppet = _feedback(clock)
            self.snapshot = _Snapshot(
                (0.0,) * 14,
                clock(),
                {"right": master},
                {"right": puppet},
                "tailrl_policy_source:refresh-clock-test",
                1,
            )
            return super().refresh()

    master, puppet = _feedback(clock)
    hardware = _RefreshAdvancesClock(
        _Snapshot(
            (0.0,) * 14,
            clock(),
            {"right": master},
            {"right": puppet},
            "tailrl_policy_source:refresh-clock-test",
            1,
        )
    )
    service = BridgeService(BridgeCore(BridgeConfig(), clock=clock), hardware, _Client(), clock=clock)

    service.start()
    service.step()

    assert ("apply", "policy") in hardware.events


def test_same_policy_token_repeats_four_driver_writes_but_one_source_ack() -> None:
    clock = _Clock()
    master, puppet = _feedback(clock)
    hardware = _Hardware(
        _Snapshot(
            (0.0,) * 14,
            clock(),
            {"right": master},
            {"right": puppet},
            "tailrl_policy_source:service-repeat",
            1,
        )
    )
    service = BridgeService(BridgeCore(BridgeConfig(), clock=clock), hardware, _Client(), clock=clock)
    service.start()

    for _ in range(4):
        service.step()
        clock.advance(0.01)

    assert hardware.command_sequence == 4
    assert hardware.policy_ack_updates == 1


class _CoreWithHumanTick:
    def __init__(self) -> None:
        self.config = SimpleNamespace(servo_rate_hz=100.0)
        self.fault = ""

    def bind_bridge_epoch(self, bridge_session_id, puppet_command_session_id):
        del bridge_session_id, puppet_command_session_id

    def status_message(self, now):
        return {"message_type": "status", "phase": "human", "status_timestamp": now}

    def set_policy_action(self, action, timestamp, source_session, source_sequence):
        del action, timestamp, source_session, source_sequence

    def set_reset_action(self, *args, **kwargs):
        del args, kwargs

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
            outbound_messages=(),
        )

    def confirm_hardware_apply(
        self,
        intent,
        apply_metadata,
        policy_applied_metadata,
        now,
        *,
        reset_applied_metadata=None,
    ):
        del intent, policy_applied_metadata, reset_applied_metadata
        return (
            {
                "message_type": "commit_ack",
                "request_id": 7,
                "requested_command_seq": 42,
                "hardware_command_timestamp": now,
                "hardware_apply": dict(apply_metadata),
            },
            {
                "message_type": "human_command",
                "action": [0.0] * 14,
                "hardware_command_timestamp": now,
                "hardware_apply": dict(apply_metadata),
            },
        )

    def report_fault(self, reason, now):
        self.fault = reason
        return self.status_message(now)

    def close(self, reason, now):
        self.fault = reason
        return self.status_message(now)


class _CoreWithResumeTick(_CoreWithHumanTick):
    def status_message(self, now):
        return {"message_type": "status", "phase": "policy_resuming", "status_timestamp": now}

    def tick(self, now):
        return TickResult(
            phase="policy_resuming",
            servo_intent=ServoIntent(
                action=(0.0,) * 14,
                source="policy",
                timestamp=now,
                policy_source_session="tailrl_policy_source:resume-order",
                policy_source_sequence=2,
            ),
            standby_sides=(),
            outbound_messages=({"message_type": "status", "phase": "policy_resuming", "status_timestamp": now},),
        )

    def confirm_hardware_apply(
        self,
        intent,
        apply_metadata,
        policy_applied_metadata,
        now,
        *,
        reset_applied_metadata=None,
    ):
        del intent, apply_metadata, policy_applied_metadata, reset_applied_metadata
        return ({"message_type": "status", "phase": "policy", "status_timestamp": now},)


def test_resume_confirmation_status_is_last_in_service_batch() -> None:
    events = []
    clock = _Clock()
    hardware = _Hardware(_Snapshot(None, None, {}, {}), events)
    client = _Client(events)
    service = BridgeService(_CoreWithResumeTick(), hardware, client, clock=clock)
    service.start()
    client.sent.clear()
    events.clear()

    service.step()

    statuses = [message for message in client.sent if message["message_type"] == "status"]
    assert [status["phase"] for status in statuses] == ["policy_resuming", "policy"]
    assert statuses[-1]["phase"] == "policy"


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


def test_hold_ack_is_sent_after_fail_closed_and_transition_tail() -> None:
    events = []
    clock = _Clock()
    master, puppet = _feedback(clock)
    hardware = _Hardware(
        _Snapshot(
            (0.0,) * 14,
            clock(),
            {"right": master},
            {"right": puppet},
            "tailrl_policy_source:hold-order",
            1,
        ),
        events,
    )
    client = _Client(events)
    service = BridgeService(BridgeCore(BridgeConfig(), clock=clock), hardware, client, clock=clock)
    service.start()
    service.step()
    client.incoming.append(
        {
            "protocol_version": PROTOCOL_VERSION,
            "message_type": "prepare",
            "request_id": 7,
            "attempt_number": 1,
            "target_state": "human",
            "requested_command_seq": 42,
            "intervention_id": "intervention-1-1",
            "active_sides": ["right"],
        }
    )
    clock.advance(0.01)
    service.step()
    assert any(message["message_type"] == "transition_command" for message in client.sent)

    events.clear()
    client.sent.clear()
    client.incoming.append(
        {
            "protocol_version": PROTOCOL_VERSION,
            "message_type": "hold",
            "reason": "operator stop",
            "active_sides": ["right"],
        }
    )
    clock.advance(0.01)
    service.step()

    assert events[0] == ("refresh",)
    assert events[-2][0] == "fail_closed"
    assert events[-1][0] == "send"
    hold_ack = next(message for message in client.sent if message["message_type"] == "hold_ack")
    assert hold_ack["phase"] == "fault"
    assert hold_ack["request_id"] == 7
    assert hold_ack["intervention_id"] == "intervention-1-1"
    assert hold_ack["last_transition_sequence"] >= 1
    assert hold_ack["last_bridge_command_sequence"] >= hold_ack["last_transition_sequence"]


def test_failed_transition_apply_emits_no_transition_command() -> None:
    clock = _Clock()
    master, puppet = _feedback(clock)
    hardware = _Hardware(
        _Snapshot(
            (0.0,) * 14,
            clock(),
            {"right": master},
            {"right": puppet},
            "tailrl_policy_source:transition-failure",
            1,
        )
    )
    client = _Client()
    service = BridgeService(BridgeCore(BridgeConfig(), clock=clock), hardware, client, clock=clock)
    service.start()
    service.step()
    client.sent.clear()
    hardware.apply_error = RuntimeError("transition SDK write failed")
    client.incoming.append(
        {
            "protocol_version": PROTOCOL_VERSION,
            "message_type": "prepare",
            "request_id": 7,
            "attempt_number": 1,
            "target_state": "human",
            "requested_command_seq": 42,
            "intervention_id": "intervention-1-1",
            "active_sides": ["right"],
        }
    )

    clock.advance(0.01)
    with pytest.raises(BridgeServiceError, match="bridge cycle failed"):
        service.step()

    assert not any(message["message_type"] == "transition_command" for message in client.sent)


def test_failed_fail_closed_never_emits_hold_ack() -> None:
    clock = _Clock()
    hardware = _Hardware(_Snapshot(None, None, {}, {}))
    hardware.fail_closed_error = RuntimeError("standby SDK failed")
    client = _Client()
    service = BridgeService(BridgeCore(BridgeConfig(), clock=clock), hardware, client, clock=clock)
    service.start()
    client.sent.clear()
    client.incoming.append(
        {
            "protocol_version": PROTOCOL_VERSION,
            "message_type": "hold",
            "reason": "operator stop",
            "active_sides": ["right"],
        }
    )

    with pytest.raises(RuntimeError, match="standby SDK failed"):
        service.step()

    assert not any(message["message_type"] == "hold_ack" for message in client.sent)


def test_prepare_and_hold_same_batch_acks_zero_transition_writes() -> None:
    clock = _Clock()
    master, puppet = _feedback(clock)
    hardware = _Hardware(
        _Snapshot(
            (0.0,) * 14,
            clock(),
            {"right": master},
            {"right": puppet},
            "tailrl_policy_source:zero-transition",
            1,
        )
    )
    client = _Client()
    service = BridgeService(BridgeCore(BridgeConfig(), clock=clock), hardware, client, clock=clock)
    service.start()
    service.step()
    client.sent.clear()
    prepare = {
        "protocol_version": PROTOCOL_VERSION,
        "message_type": "prepare",
        "request_id": 9,
        "attempt_number": 1,
        "target_state": "human",
        "requested_command_seq": 0,
        "intervention_id": "intervention-1-1",
        "active_sides": ["right"],
    }
    client.incoming.extend(
        (
            prepare,
            {
                "protocol_version": PROTOCOL_VERSION,
                "message_type": "hold",
                "reason": "immediate end",
                "active_sides": ["right"],
            },
        )
    )

    service.step()

    assert not any(message["message_type"] == "transition_command" for message in client.sent)
    hold_ack = next(message for message in client.sent if message["message_type"] == "hold_ack")
    assert hold_ack["request_id"] == 9
    assert hold_ack["last_transition_sequence"] == 0
    assert hold_ack["last_bridge_command_sequence"] == 1
    assert hold_ack["hardware_fail_closed"] is True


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
