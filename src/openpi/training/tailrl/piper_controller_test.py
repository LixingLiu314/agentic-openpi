from __future__ import annotations

from collections.abc import Mapping
import socket

import pytest

from openpi.training.tailrl.collection import ControllerUnavailableError
from openpi.training.tailrl.intervention import ControlState
from openpi.training.tailrl.intervention import StateChangeRequest
from openpi.training.tailrl.piper_controller import PIPER_BRIDGE_PROTOCOL_VERSION
from openpi.training.tailrl.piper_controller import JsonSocketPiperBridgeTransport
from openpi.training.tailrl.piper_controller import PiperBridgeControllerAdapter
from openpi.training.tailrl.piper_controller import PiperBridgeProtocolError
from openpi.training.tailrl.piper_controller import PiperControllerConfig
from openpi.training.tailrl.piper_controller import ReceivedBridgeMessage

POLICY_SOURCE_SESSION = "tailrl_policy_source:controller-test"
BRIDGE_EPOCH = "a" * 32
PUPPET_COMMAND_SESSION = f"tailrl_bridge_command:{BRIDGE_EPOCH}"
NON_POLICY_ACK_SEMANTICS = (
    "both_puppet_sdk_writes_returned_without_exception_no_master_position_write_not_physical_settle"
)


def _human_apply_metadata(*, sequence: int = 1, timestamp: float = 10.0) -> dict:
    return {
        "source": "human",
        "bridge_session_id": BRIDGE_EPOCH,
        "puppet_command_session_id": PUPPET_COMMAND_SESSION,
        "bridge_command_sequence": sequence,
        "driver_boot_ids": {"left": "1" * 32, "right": "2" * 32},
        "driver_ack_receipt_monotonic": {"left": timestamp, "right": timestamp},
        "active_master_sides": [],
        "master_jointctrl_returned": False,
        "ack_semantics": NON_POLICY_ACK_SEMANTICS,
    }


def _transition_apply_metadata(*, source: str = "hold", sequence: int = 1, timestamp: float = 10.0) -> dict:
    return {
        "source": source,
        "bridge_session_id": BRIDGE_EPOCH,
        "puppet_command_session_id": PUPPET_COMMAND_SESSION,
        "bridge_command_sequence": sequence,
        "driver_boot_ids": {"left": "1" * 32, "right": "2" * 32},
        "driver_ack_receipt_monotonic": {"left": timestamp, "right": timestamp},
        "active_master_sides": [],
        "master_jointctrl_returned": False,
        "ack_semantics": NON_POLICY_ACK_SEMANTICS,
    }


class _Clock:
    def __init__(self) -> None:
        self.value = 10.0

    def __call__(self) -> float:
        return self.value

    def advance(self, amount: float = 0.01) -> float:
        self.value += amount
        return self.value


class _Transport:
    def __init__(self, clock: _Clock) -> None:
        self.clock = clock
        self.is_connected = False
        self.sent: list[dict] = []
        self.status = None
        self.command = None
        self.commands: list[ReceivedBridgeMessage] = []
        self.transition_commands: list[ReceivedBridgeMessage] = []
        self.transition_audit_commands: list[ReceivedBridgeMessage] = []
        self.last_transition_sequence = 0
        self.commit_ack = None
        self.hold_ack = None
        self.commit_commands: dict[tuple[int, int], ReceivedBridgeMessage] = {}
        self.auto_lifecycle_ack = True
        self.auto_commit_ack = True
        self.pending_request = None
        self.topics = PiperControllerConfig().topic_contract

    @property
    def connected(self) -> bool:
        return self.is_connected

    def connect(self, *, timeout_seconds: float) -> None:
        assert timeout_seconds > 0
        self.is_connected = True

    def send(self, payload: Mapping) -> None:
        self.sent.append(dict(payload))
        if payload.get("message_type") == "prepare":
            self.pending_request = dict(payload)
        if payload.get("message_type") == "policy_pause" and self.auto_lifecycle_ack:
            generation = payload["pause_generation"]
            current = self.status.payload.get("policy_action_generation", 1)
            self.set_status(
                "policy_paused",
                policy_action_generation=current,
                policy_pause_generation=generation,
                policy_pause_action_generation=current,
            )
        elif payload.get("message_type") == "policy_resume" and self.auto_lifecycle_ack:
            generation = payload["pause_generation"]
            current = self.status.payload.get("policy_action_generation", 1)
            session = payload["expected_policy_source_session"]
            sequence = payload["expected_policy_source_sequence"]
            self.set_status(
                "policy",
                policy_action_generation=current,
                policy_pause_generation=generation,
                last_resumed_policy_pause_generation=generation,
                policy_source_session=session,
                policy_source_sequence=sequence,
                last_applied_policy_source_session=session,
                last_applied_policy_source_sequence=sequence,
                policy_pause_source_session=None,
                policy_pause_source_sequence=None,
                last_resumed_policy_source_session=session,
                last_resumed_policy_source_sequence=sequence,
            )
        elif payload.get("message_type") == "commit" and self.auto_commit_ack:
            if not self.transition_audit_commands:
                self.set_transition(payload, sequence=1)
            self.set_status("human", request_id=payload["request_id"], target_state="human")
            self.set_command(
                [0.0] * 14,
                sequence=1,
                commit_request_id=payload["request_id"],
                commit_requested_command_seq=payload["requested_command_seq"],
                commit_intervention_id=payload["intervention_id"],
            )
            self.set_commit_ack(payload)
        elif payload.get("message_type") == "hold" and self.auto_lifecycle_ack:
            transition_watermark = self.last_transition_sequence
            self.set_status(
                "fault",
                fault=f"client hold: {payload['reason']}",
                last_transition_sequence=transition_watermark,
            )
            pending = self.pending_request
            self.hold_ack = ReceivedBridgeMessage(
                {
                    "protocol_version": PIPER_BRIDGE_PROTOCOL_VERSION,
                    "message_type": "hold_ack",
                    "phase": "fault",
                    "fault": f"client hold: {payload['reason']}",
                    "reason": payload["reason"],
                    "ack_timestamp": self.clock(),
                    "bridge_session_id": BRIDGE_EPOCH,
                    "puppet_command_session_id": PUPPET_COMMAND_SESSION,
                    "last_transition_sequence": transition_watermark,
                    "last_bridge_command_sequence": transition_watermark,
                    "last_reset_source_sequence": 0,
                    "last_reset_bridge_command_sequence": 0,
                    "hardware_fail_closed": True,
                    "ack_semantics": "hardware_fail_closed_returned_without_exception",
                    "active_sides": ["right"],
                    **(
                        {
                            "request_id": pending["request_id"],
                            "attempt_number": pending["attempt_number"],
                            "target_state": pending["target_state"],
                            "requested_command_seq": pending["requested_command_seq"],
                            "intervention_id": pending["intervention_id"],
                        }
                        if pending is not None
                        else {}
                    ),
                },
                self.clock(),
            )
        elif payload.get("message_type") == "audit_resume" and self.auto_lifecycle_ack:
            self.set_status(
                "policy",
                policy_action_generation=0,
                policy_source_session=None,
                policy_source_sequence=None,
                last_applied_policy_source_session=None,
                last_applied_policy_source_sequence=None,
                last_transition_sequence=payload["previous_transition_sequence"],
                previous_bridge_session_id=payload["previous_bridge_session_id"],
            )

    def latest_status(self):
        return self.status

    def latest_human_command(self):
        return self.command

    def take_next_human_command(self, after_sequence: int):
        while self.commands:
            command = self.commands.pop(0)
            if command.payload["sequence"] > after_sequence:
                return command
        return None

    def take_next_transition_command(self, after_sequence: int):
        while self.transition_commands:
            command = self.transition_commands.pop(0)
            if command.payload["sequence"] > after_sequence:
                return command
        return None

    def drain_transition_hardware_commands(self):
        commands = tuple(self.transition_audit_commands)
        self.transition_audit_commands.clear()
        return commands

    def prime_transition_sequence(self, sequence: int) -> None:
        assert self.last_transition_sequence == 0
        self.last_transition_sequence = sequence

    def latest_commit_ack(self):
        return self.commit_ack

    def latest_hold_ack(self):
        return self.hold_ack

    def take_human_command_for_commit(self, request_id: int, human_sequence: int):
        return self.commit_commands.pop((request_id, human_sequence), None)

    def close(self) -> None:
        self.is_connected = False

    def set_status(self, phase: str, **extra) -> None:
        policy_action_generation = extra.pop("policy_action_generation", 1)
        policy_pause_generation = extra.pop("policy_pause_generation", 0)
        last_resumed = extra.pop("last_resumed_policy_pause_generation", 0)
        received_session = extra.pop("policy_source_session", POLICY_SOURCE_SESSION)
        received_sequence = extra.pop("policy_source_sequence", policy_action_generation)
        applied_session = extra.pop("last_applied_policy_source_session", POLICY_SOURCE_SESSION)
        applied_sequence = extra.pop("last_applied_policy_source_sequence", 1)
        pause_session = extra.pop(
            "policy_pause_source_session",
            applied_session if phase in ("policy_paused", "policy_resuming") else None,
        )
        pause_sequence = extra.pop(
            "policy_pause_source_sequence",
            applied_sequence if phase in ("policy_paused", "policy_resuming") else None,
        )
        resumed_session = extra.pop("last_resumed_policy_source_session", None)
        resumed_sequence = extra.pop("last_resumed_policy_source_sequence", None)
        pending_session = extra.pop(
            "pending_policy_resume_source_session",
            received_session if phase == "policy_resuming" else None,
        )
        pending_sequence = extra.pop(
            "pending_policy_resume_source_sequence",
            received_sequence if phase == "policy_resuming" else None,
        )
        last_transition_sequence = extra.pop(
            "last_transition_sequence",
            self.last_transition_sequence,
        )
        self.status = ReceivedBridgeMessage(
            {
                "protocol_version": PIPER_BRIDGE_PROTOCOL_VERSION,
                "message_type": "status",
                "bridge_session_id": extra.pop("bridge_session_id", BRIDGE_EPOCH),
                "puppet_command_session_id": extra.pop(
                    "puppet_command_session_id",
                    PUPPET_COMMAND_SESSION,
                ),
                "active_sides": ["right"],
                "phase": phase,
                "topics": dict(self.topics),
                "policy_action_generation": policy_action_generation,
                "policy_pause_generation": policy_pause_generation,
                "last_resumed_policy_pause_generation": last_resumed,
                "policy_source_session": received_session,
                "policy_source_sequence": received_sequence,
                "last_applied_policy_source_session": applied_session,
                "last_applied_policy_source_sequence": applied_sequence,
                "policy_pause_source_session": pause_session,
                "policy_pause_source_sequence": pause_sequence,
                "last_resumed_policy_source_session": resumed_session,
                "last_resumed_policy_source_sequence": resumed_sequence,
                "pending_policy_resume_source_session": pending_session,
                "pending_policy_resume_source_sequence": pending_sequence,
                "last_transition_sequence": last_transition_sequence,
                **extra,
            },
            self.clock(),
        )

    def set_commit_ack(self, request: Mapping, **extra) -> None:
        hardware_apply = extra.pop(
            "hardware_apply",
            None if self.command is None else self.command.payload["hardware_apply"],
        )
        if hardware_apply is None:
            hardware_apply = _human_apply_metadata(timestamp=self.clock())
        timestamp = max(hardware_apply["driver_ack_receipt_monotonic"].values())
        self.commit_ack = ReceivedBridgeMessage(
            {
                "protocol_version": PIPER_BRIDGE_PROTOCOL_VERSION,
                "message_type": "commit_ack",
                "request_id": request["request_id"],
                "attempt_number": request["attempt_number"],
                "target_state": request["target_state"],
                "requested_command_seq": request["requested_command_seq"],
                "intervention_id": request["intervention_id"],
                "hardware_command_timestamp": timestamp,
                "hardware_apply": hardware_apply,
                "human_sequence": 1,
                "last_transition_sequence": max(
                    self.last_transition_sequence,
                    1,
                ),
                "active_sides": ["right"],
                **extra,
            },
            self.clock(),
        )

    def set_command(self, action, **extra) -> None:
        raw_master_action = extra.pop("raw_master_action", action if len(action) == 14 else [0.0] * 14)
        raw_grippers = [raw_master_action[6], raw_master_action[13]]
        output_grippers = [min(0.1, max(0.0, float(value))) for value in raw_grippers]
        saturation = extra.pop(
            "gripper_saturation",
            {
                "schema_version": "piper_gripper_saturation_v1",
                "indices": [6, 13],
                "units": "m",
                "minimum_m": 0.0,
                "maximum_m": 0.1,
                "input_gripper_m": raw_grippers,
                "output_gripper_m": output_grippers,
                "clipped": [before != after for before, after in zip(raw_grippers, output_grippers, strict=True)],
            },
        )
        hardware_apply = extra.pop("hardware_apply", _human_apply_metadata(timestamp=self.clock()))
        timestamp = max(hardware_apply["driver_ack_receipt_monotonic"].values())
        self.command = ReceivedBridgeMessage(
            {
                "protocol_version": PIPER_BRIDGE_PROTOCOL_VERSION,
                "message_type": "human_command",
                "action": action,
                "raw_master_action": raw_master_action,
                "gripper_saturation": saturation,
                "hardware_command_timestamp": timestamp,
                "hardware_apply": hardware_apply,
                "sequence": 7,
                "servo_rate_hz": 100.0,
                "master_feedback_timestamps": {"right": 123.0},
                "active_sides": ["right"],
                **extra,
            },
            self.clock(),
        )
        self.commands.append(self.command)
        request_id = self.command.payload.get("commit_request_id")
        if request_id is not None:
            self.commit_commands[(request_id, self.command.payload["sequence"])] = self.command

    def set_transition(self, request: Mapping, *, sequence: int, phase: str = "ready_for_commit") -> None:
        intent_source = "alignment" if phase in ("aligning", "ready_for_commit") else "hold"
        hardware_apply = _transition_apply_metadata(
            source=intent_source,
            sequence=sequence,
            timestamp=self.clock(),
        )
        message = ReceivedBridgeMessage(
            {
                "protocol_version": PIPER_BRIDGE_PROTOCOL_VERSION,
                "message_type": "transition_command",
                "request_id": request["request_id"],
                "attempt_number": request["attempt_number"],
                "target_state": "human",
                "requested_command_seq": request["requested_command_seq"],
                "intervention_id": request["intervention_id"],
                "phase": phase,
                "intent_source": intent_source,
                "control_source": "transition",
                "action": [0.0] * 14,
                "observation_timestamp": self.clock(),
                "hardware_command_timestamp": self.clock(),
                "hardware_apply": hardware_apply,
                "sequence": sequence,
                "command_id": (f"transition:{request['attempt_number']}:{request['request_id']}:{sequence}"),
                "ever_intervened": True,
                "training_eligible": False,
                "correction_exclusion_reason": "transition_control",
                "servo_rate_hz": 100.0,
                "active_sides": ["right"],
            },
            self.clock(),
        )
        self.transition_commands.append(message)
        self.transition_audit_commands.append(message)
        self.last_transition_sequence = sequence


def _request(target: ControlState, *, request_id: int = 1) -> StateChangeRequest:
    return StateChangeRequest(
        request_id=request_id,
        attempt_number=3,
        from_state=ControlState.POLICY if target is ControlState.HUMAN else ControlState.HUMAN,
        target_state=target,
        intervention_id="intervention-3-1" if target is ControlState.HUMAN else None,
        requested_at=10.0,
        requested_command_seq=12,
        reason="test",
        generation_token=2,
    )


def _adapter(clock: _Clock, transport: _Transport, **overrides) -> PiperBridgeControllerAdapter:
    config = PiperControllerConfig(**overrides)
    transport.is_connected = True
    transport.topics = config.topic_contract
    transport.set_status("policy")
    return PiperBridgeControllerAdapter(
        config,
        transport=transport,
        clock=clock,
        sleep=lambda duration: clock.advance(duration),
    )


def test_takeover_requires_teach_and_explicit_operator_confirmation():
    clock = _Clock()
    transport = _Transport(clock)
    adapter = _adapter(clock, transport)
    request = _request(ControlState.HUMAN)

    adapter.request_state_change(request)
    assert transport.sent[-1]["message_type"] == "prepare"
    assert transport.sent[-1]["intervention_id"] == request.intervention_id
    assert adapter.poll_confirmation() is None

    transport.set_status(
        "waiting_operator_confirmation",
        request_id=request.request_id,
        target_state="human",
    )
    assert adapter.waiting_for_operator_confirmation
    adapter.confirm_master_is_light()
    assert transport.sent[-1]["message_type"] == "operator_confirm"
    with pytest.raises(RuntimeError, match="already sent"):
        adapter.confirm_master_is_light()

    transport.set_status(
        "ready_for_commit",
        request_id=request.request_id,
        target_state="human",
    )
    ready = adapter.poll_confirmation()
    assert ready is not None
    assert ready.effective_command_seq == request.requested_command_seq
    assert adapter.poll_confirmation() == ready

    clock.advance(0.02)
    applied = adapter.confirmation_applied(ready)
    assert applied.effective_at == pytest.approx(clock())
    assert applied.effective_at > ready.effective_at
    assert transport.sent[-1]["message_type"] == "commit"
    assert adapter.poll_confirmation() is None


def test_transition_read_is_causal_and_hold_drains_through_terminal_watermark() -> None:
    clock = _Clock()
    transport = _Transport(clock)
    adapter = _adapter(clock, transport)
    request = _request(ControlState.HUMAN)
    adapter.request_state_change(request)
    transport.set_transition(request.__dict__, sequence=1, phase="standby")
    clock.advance(0.01)
    transport.set_transition(request.__dict__, sequence=2, phase="waiting_operator_confirmation")
    transport.set_status(
        "waiting_operator_confirmation",
        request_id=request.request_id,
        target_state="human",
        last_transition_sequence=2,
    )

    command = adapter.read_transition_command({"capture_timing": {"snapshot_monotonic_seconds": 10.005}})
    assert command.conversion["transition_sequence"] == 2
    assert command.command_timestamp == pytest.approx(10.01)

    watermark = adapter.hold("operator ended transition")
    assert watermark == 2
    audited = adapter.drain_transition_hardware_commands()
    assert [item.conversion["transition_sequence"] for item in audited] == [1, 2]
    assert transport.sent[-1]["message_type"] == "hold"


def test_malformed_hold_ack_closes_transport() -> None:
    clock = _Clock()
    transport = _Transport(clock)
    transport.auto_lifecycle_ack = False
    adapter = _adapter(clock, transport)
    transport.hold_ack = ReceivedBridgeMessage(
        {
            "protocol_version": PIPER_BRIDGE_PROTOCOL_VERSION,
            "message_type": "hold_ack",
            "phase": "fault",
            "reason": "test malformed hold",
            "last_transition_sequence": 0,
            "last_bridge_command_sequence": 0,
            "hardware_fail_closed": False,
            "active_sides": ["right"],
        },
        clock(),
    )

    with pytest.raises(PiperBridgeProtocolError, match="does not match"):
        adapter.hold("test malformed hold")

    assert not transport.connected


def test_policy_pause_and_resume_require_generation_ack_and_post_pause_seed():
    clock = _Clock()
    transport = _Transport(clock)
    adapter = _adapter(clock, transport)

    adapter.assert_policy_ready()
    adapter.pause_policy("operator paused")

    assert adapter.policy_paused
    assert transport.sent[-1]["message_type"] == "policy_pause"
    assert transport.sent[-1]["pause_generation"] == 1
    adapter.assert_policy_paused()

    transport.set_status(
        "policy_paused",
        policy_action_generation=2,
        policy_pause_generation=1,
        policy_pause_action_generation=1,
    )
    adapter.resume_policy(expected_source_session=POLICY_SOURCE_SESSION, expected_source_sequence=2)

    assert not adapter.policy_paused
    assert transport.sent[-1]["message_type"] == "policy_resume"
    assert transport.sent[-1]["pause_generation"] == 1
    assert transport.sent[-1]["expected_policy_source_session"] == POLICY_SOURCE_SESSION
    assert transport.sent[-1]["expected_policy_source_sequence"] == 2
    adapter.assert_policy_ready()


def test_policy_pause_timeout_sends_irreversible_hold():
    clock = _Clock()
    transport = _Transport(clock)
    transport.auto_lifecycle_ack = False
    adapter = _adapter(clock, transport, status_timeout_seconds=0.03)

    with pytest.raises(ControllerUnavailableError, match="POLICY pause failed"):
        adapter.pause_policy("operator paused")

    assert transport.sent[-1]["message_type"] == "hold"
    assert not adapter.available
    assert not transport.connected
    with pytest.raises(ControllerUnavailableError, match="fail-closed hold"):
        adapter.assert_policy_ready()


def test_human_commit_waits_for_matching_applied_ack_and_fails_closed_on_timeout():
    clock = _Clock()
    transport = _Transport(clock)
    transport.auto_commit_ack = False
    adapter = _adapter(clock, transport, status_timeout_seconds=0.03)
    request = _request(ControlState.HUMAN)
    adapter.request_state_change(request)
    transport.set_status(
        "ready_for_commit",
        request_id=request.request_id,
        target_state="human",
    )
    ready = adapter.poll_confirmation()
    assert ready is not None

    with pytest.raises(ControllerUnavailableError, match="HUMAN commit failed"):
        adapter.confirmation_applied(ready)

    assert [item["message_type"] for item in transport.sent[-2:]] == ["commit", "hold"]


def test_policy_return_is_fail_closed_until_enabled():
    clock = _Clock()
    transport = _Transport(clock)
    adapter = _adapter(clock, transport)

    with pytest.raises(ControllerUnavailableError, match="disabled until the physical return sequence is validated"):
        adapter.request_state_change(_request(ControlState.POLICY))
    assert [message for message in transport.sent if message["message_type"] == "prepare"] == []


def test_human_command_preserves_left_right_rad_and_meter_contract():
    clock = _Clock()
    transport = _Transport(clock)
    adapter = _adapter(clock, transport)
    transport.set_status("human")
    action = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.0595, -0.1, -0.2, -0.3, -0.4, -0.5, -0.6, 0.048]
    transport.set_command(action)

    command = adapter.read_human_command({})

    assert tuple(command.action) == pytest.approx(action)
    assert command.conversion["layout"] == "left_joints_6_gripper_m_right_joints_6_gripper_m"
    assert command.conversion["joint_units"] == "rad"
    assert command.conversion["gripper_units"] == "m"
    assert command.conversion["raw_master_action"] == action
    assert command.conversion["gripper_saturation"]["clipped"] == [False, False]
    assert command.conversion["hardware_apply"]["bridge_command_sequence"] == 1


def test_human_command_round_trip_preserves_raw_and_reports_applied_saturation():
    clock = _Clock()
    transport = _Transport(clock)
    adapter = _adapter(clock, transport)
    transport.set_status("human")
    raw = [0.01 * index for index in range(14)]
    raw[6] = 0.0595
    raw[13] = 0.11004
    applied = list(raw)
    applied[13] = 0.1
    transport.set_command(applied, raw_master_action=raw)

    command = adapter.read_human_command({})

    assert tuple(command.action) == pytest.approx(applied)
    assert command.conversion["raw_master_action"] == pytest.approx(raw)
    assert command.conversion["gripper_saturation"]["input_gripper_m"] == pytest.approx([0.0595, 0.11004])
    assert command.conversion["gripper_saturation"]["output_gripper_m"] == pytest.approx([0.0595, 0.1])
    assert command.conversion["gripper_saturation"]["clipped"] == [False, True]


def test_human_command_waits_for_first_strictly_new_sequence_after_observation() -> None:
    clock = _Clock()
    transport = _Transport(clock)
    config = PiperControllerConfig(human_command_timeout_seconds=0.05)
    transport.is_connected = True
    transport.topics = config.topic_contract
    transport.set_status("human")
    transport.set_command(
        [0.0] * 14,
        sequence=7,
        hardware_apply=_human_apply_metadata(sequence=1, timestamp=clock()),
    )
    observation_timestamp = clock() + 0.01
    delivered = False

    def sleep_and_deliver(duration: float) -> None:
        nonlocal delivered
        clock.advance(duration)
        if not delivered:
            delivered = True
            timestamp = observation_timestamp + 0.01
            clock.value = timestamp
            transport.set_status("human")
            transport.set_command(
                [0.02] * 14,
                sequence=8,
                hardware_apply=_human_apply_metadata(sequence=2, timestamp=timestamp),
            )

    adapter = PiperBridgeControllerAdapter(config, transport=transport, clock=clock, sleep=sleep_and_deliver)
    command = adapter.read_human_command({"capture_timing": {"snapshot_monotonic_seconds": observation_timestamp}})

    assert command.conversion["bridge_sequence"] == 8
    assert command.conversion["hardware_apply"]["bridge_command_sequence"] == 2
    assert command.command_timestamp == pytest.approx(observation_timestamp + 0.01)


def test_human_command_times_out_when_only_pre_observation_command_exists() -> None:
    clock = _Clock()
    transport = _Transport(clock)
    config = PiperControllerConfig(human_command_timeout_seconds=0.01)
    transport.is_connected = True
    transport.topics = config.topic_contract
    transport.set_status("human")
    transport.set_command([0.0] * 14, sequence=7)
    adapter = PiperBridgeControllerAdapter(
        config,
        transport=transport,
        clock=clock,
        sleep=lambda duration: clock.advance(duration),
    )

    with pytest.raises(ControllerUnavailableError, match="first applied HUMAN command after observation"):
        adapter.read_human_command({"capture_timing": {"snapshot_monotonic_seconds": clock() + 0.001}})


def test_human_command_rejects_saturation_metadata_or_joint_mismatch():
    clock = _Clock()
    transport = _Transport(clock)
    adapter = _adapter(clock, transport)
    transport.set_status("human")
    raw = [0.0] * 14
    raw[13] = 0.11004
    applied = list(raw)
    applied[13] = 0.1
    bad_metadata = {
        "schema_version": "piper_gripper_saturation_v1",
        "indices": [6, 13],
        "units": "m",
        "minimum_m": 0.0,
        "maximum_m": 0.1,
        "input_gripper_m": [0.0, 0.11004],
        "output_gripper_m": [0.0, 0.1],
        "clipped": [False, False],
    }
    transport.set_command(applied, raw_master_action=raw, gripper_saturation=bad_metadata)
    with pytest.raises(PiperBridgeProtocolError, match="clipped flags"):
        adapter.read_human_command({})

    applied[0] = 0.01
    transport.set_command(applied, raw_master_action=raw)
    with pytest.raises(PiperBridgeProtocolError, match="does not equal"):
        adapter.read_human_command({})


@pytest.mark.parametrize("action", [[0.0] * 13, [0.0] * 13 + [float("nan")]])
def test_invalid_human_action_fails_closed(action):
    clock = _Clock()
    transport = _Transport(clock)
    adapter = _adapter(clock, transport)
    transport.set_status("human")
    transport.set_command(action)

    with pytest.raises(PiperBridgeProtocolError, match="14 finite values"):
        adapter.read_human_command({})


def test_stale_human_command_fails_closed():
    clock = _Clock()
    transport = _Transport(clock)
    adapter = _adapter(clock, transport)
    transport.set_status("human")
    transport.set_command([0.0] * 14)
    clock.advance(0.2)
    transport.set_status("human")

    with pytest.raises(ControllerUnavailableError, match="HUMAN command is stale"):
        adapter.read_human_command({})


def test_stale_status_fails_closed():
    clock = _Clock()
    transport = _Transport(clock)
    adapter = _adapter(clock, transport)
    clock.advance(0.6)

    assert not adapter.available


def test_strict_policy_ready_rejects_disconnect_and_fault_phase():
    clock = _Clock()
    transport = _Transport(clock)
    adapter = _adapter(clock, transport)

    transport.is_connected = False
    with pytest.raises(ControllerUnavailableError, match="not connected"):
        adapter.assert_policy_ready()

    transport.is_connected = True
    transport.set_status("fault", fault="hardware write failed")
    with pytest.raises(ControllerUnavailableError, match="hardware write failed"):
        adapter.assert_policy_ready()


def test_bridge_side_contract_must_match_configuration():
    clock = _Clock()
    transport = _Transport(clock)
    adapter = _adapter(clock, transport, active_sides=("left", "right"))

    assert not adapter.available
    with pytest.raises(ControllerUnavailableError, match="active_sides"):
        adapter.request_state_change(_request(ControlState.HUMAN))


def test_bridge_topic_contract_must_match_configuration():
    clock = _Clock()
    transport = _Transport(clock)
    adapter = _adapter(clock, transport)
    bad_topics = PiperControllerConfig().topic_contract
    bad_topics["puppet_command_right"] = "/tailrl/policy_target_right"
    transport.set_status("policy", topics=bad_topics)

    assert not adapter.available
    with pytest.raises(ControllerUnavailableError, match="topics"):
        adapter.request_state_change(_request(ControlState.HUMAN))


def test_config_rejects_topic_alias_that_would_create_a_control_loop():
    with pytest.raises(ValueError, match="four distinct topics"):
        PiperControllerConfig(puppet_command_right_topic="/tailrl/policy_target_right")


def test_human_command_is_rejected_before_hardware_commit():
    clock = _Clock()
    transport = _Transport(clock)
    adapter = _adapter(clock, transport)
    transport.set_command([0.0] * 14)

    with pytest.raises(ControllerUnavailableError, match="not in the committed HUMAN phase"):
        adapter.read_human_command({})


def test_close_sends_fail_safe_client_close():
    clock = _Clock()
    transport = _Transport(clock)
    adapter = _adapter(clock, transport)

    adapter.close()

    assert transport.sent[-1]["message_type"] == "client_close"
    assert not transport.connected


def test_hold_is_fail_closed_idempotent_and_blocks_later_commands():
    clock = _Clock()
    transport = _Transport(clock)
    adapter = _adapter(clock, transport)
    adapter.connect()

    adapter.hold("episode ended in HUMAN")
    adapter.hold("duplicate")

    holds = [message for message in transport.sent if message["message_type"] == "hold"]
    assert holds == [
        {
            "protocol_version": PIPER_BRIDGE_PROTOCOL_VERSION,
            "message_type": "hold",
            "reason": "episode ended in HUMAN",
            "active_sides": ["right"],
        }
    ]
    with pytest.raises(ControllerUnavailableError, match="fail-closed hold"):
        adapter.request_state_change(_request(ControlState.HUMAN))
    with pytest.raises(ControllerUnavailableError, match="fail-closed hold"):
        adapter.read_human_command({})


def test_resume_waits_for_exact_seed_across_transport_reordering() -> None:
    clock = _Clock()
    transport = _Transport(clock)
    adapter = _adapter(clock, transport)
    adapter.pause_policy("test ordering")
    sleep_count = 0

    def advance_and_deliver(_duration: float) -> None:
        nonlocal sleep_count
        assert not any(message["message_type"] == "policy_resume" for message in transport.sent)
        sleep_count += 1
        clock.advance(0.01)
        sequence = 2 if sleep_count == 1 else 3
        transport.set_status(
            "policy_paused",
            policy_action_generation=sequence,
            policy_pause_generation=1,
            policy_pause_action_generation=1,
            policy_source_sequence=sequence,
            last_applied_policy_source_sequence=1,
        )

    adapter._sleep = advance_and_deliver
    adapter.resume_policy(expected_source_session=POLICY_SOURCE_SESSION, expected_source_sequence=3)

    assert sleep_count == 2
    assert transport.sent[-1]["message_type"] == "policy_resume"
    assert transport.sent[-1]["expected_policy_source_sequence"] == 3


def test_resume_rejects_token_newer_than_expected_and_holds() -> None:
    clock = _Clock()
    transport = _Transport(clock)
    adapter = _adapter(clock, transport)
    adapter.pause_policy("test ordering")
    transport.set_status(
        "policy_paused",
        policy_action_generation=4,
        policy_pause_generation=1,
        policy_pause_action_generation=1,
        policy_source_sequence=4,
        last_applied_policy_source_sequence=1,
    )

    with pytest.raises(ControllerUnavailableError, match="cannot match"):
        adapter.resume_policy(expected_source_session=POLICY_SOURCE_SESSION, expected_source_sequence=3)
    assert transport.sent[-1]["message_type"] == "hold"


def test_connect_default_allows_status_after_more_than_five_seconds() -> None:
    clock = _Clock()
    transport = _Transport(clock)
    config = PiperControllerConfig()
    transport.topics = config.topic_contract

    def advance_until_ready(_duration: float) -> None:
        clock.advance(1.0)
        if clock() >= 16.0 and transport.status is None:
            transport.set_status("policy")

    adapter = PiperBridgeControllerAdapter(
        config,
        transport=transport,
        clock=clock,
        sleep=advance_until_ready,
    )
    adapter.connect()

    assert config.connect_timeout_seconds == 15.0
    assert adapter.available


def test_replacement_connect_preserves_transition_audit_watermark() -> None:
    clock = _Clock()
    transport = _Transport(clock)
    transport.set_status(
        "policy",
        policy_action_generation=0,
        policy_source_session=None,
        policy_source_sequence=None,
        last_applied_policy_source_session=None,
        last_applied_policy_source_sequence=None,
    )
    adapter = PiperBridgeControllerAdapter(PiperControllerConfig(), transport=transport, clock=clock)

    epoch = adapter.connect_replacement(
        previous_bridge_session_id="b" * 32,
        previous_transition_sequence=7,
    )

    assert epoch == BRIDGE_EPOCH
    assert transport.last_transition_sequence == 7
    assert transport.sent[-1]["message_type"] == "audit_resume"


def test_commit_uses_bound_first_human_command_when_latest_is_already_sequence_two() -> None:
    clock = _Clock()
    transport = _Transport(clock)
    transport.auto_commit_ack = False
    adapter = _adapter(clock, transport)
    request = _request(ControlState.HUMAN)
    adapter.request_state_change(request)
    transport.set_status("ready_for_commit", request_id=request.request_id, target_state="human")
    ready = adapter.poll_confirmation()
    assert ready is not None

    transport.set_command(
        [0.0] * 14,
        sequence=1,
        commit_request_id=request.request_id,
        commit_requested_command_seq=request.requested_command_seq,
        commit_intervention_id=request.intervention_id,
    )
    transport.set_transition(request.__dict__, sequence=1)
    transport.set_commit_ack(request.__dict__)
    transport.set_command([0.01] * 14, sequence=2)
    transport.set_status("human", request_id=request.request_id, target_state="human")

    adapter.confirmation_applied(ready)

    assert transport.command is not None
    assert transport.command.payload["sequence"] == 2
    assert adapter.poll_confirmation() is None


@pytest.mark.parametrize(
    "wire_payload",
    [
        b"{not-json}\n",
        (b'{"message_type":"human_command","sequence":1}\n{"message_type":"human_command","sequence":1}\n'),
        b"".join(f'{{"message_type":"human_command","sequence":{sequence}}}\n'.encode() for sequence in range(1, 514)),
    ],
    ids=("malformed-json", "out-of-order-human-command", "human-command-queue-overflow"),
)
def test_json_transport_protocol_failure_closes_peer(
    monkeypatch: pytest.MonkeyPatch,
    wire_payload: bytes,
) -> None:
    client, peer = socket.socketpair()
    monkeypatch.setattr(socket, "create_connection", lambda *_args, **_kwargs: client)
    transport = JsonSocketPiperBridgeTransport("127.0.0.1", 8765)
    try:
        transport.connect(timeout_seconds=1.0)
        peer.settimeout(2.0)
        peer.sendall(wire_payload)

        assert peer.recv(1) == b""
        assert not transport.connected
        assert transport._reader_error is not None
    finally:
        transport.close()
        transport.close()
        peer.close()


def test_json_transport_close_and_reconnect_clear_all_received_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    peers: list[socket.socket] = []

    def create_socket(*_args, **_kwargs) -> socket.socket:
        client, peer = socket.socketpair()
        peers.append(peer)
        return client

    monkeypatch.setattr(socket, "create_connection", create_socket)
    transport = JsonSocketPiperBridgeTransport("127.0.0.1", 8765)
    stale = ReceivedBridgeMessage({"message_type": "status"}, 1.0)

    def populate_stale_state() -> None:
        with transport._message_lock:
            transport._status = stale
            transport._human_command = stale
            transport._commit_ack = stale
            transport._human_commands.append(stale)
            transport._commit_human_commands[(1, 1)] = stale
            transport._last_received_human_sequence = 1
        with transport._connection_lock:
            transport._reader_error = RuntimeError("stale reader failure")

    try:
        populate_stale_state()
        transport.connect(timeout_seconds=1.0)
        assert transport.latest_status() is None
        assert transport.latest_human_command() is None
        assert transport.latest_commit_ack() is None
        assert transport.take_next_human_command(0) is None
        assert transport.take_human_command_for_commit(1, 1) is None
        assert transport._reader_error is None

        populate_stale_state()
        transport.close()
        assert transport.latest_status() is None
        assert transport.latest_human_command() is None
        assert transport.latest_commit_ack() is None
        assert transport._reader_error is None

        populate_stale_state()
        transport.connect(timeout_seconds=1.0)
        assert transport.latest_status() is None
        assert transport.latest_human_command() is None
        assert transport.latest_commit_ack() is None
        assert transport.take_next_human_command(0) is None
        assert transport.take_human_command_for_commit(1, 1) is None
        assert transport._reader_error is None
    finally:
        transport.close()
        for peer in peers:
            peer.close()


def test_json_transport_send_failure_aborts_socket() -> None:
    class FailingSocket:
        def __init__(self) -> None:
            self.shutdown_calls: list[int] = []
            self.closed = False

        def sendall(self, _payload: bytes) -> None:
            raise TimeoutError("injected send timeout")

        def shutdown(self, how: int) -> None:
            self.shutdown_calls.append(how)

        def close(self) -> None:
            self.closed = True

    class AliveReader:
        def is_alive(self) -> bool:
            return True

        def join(self, timeout: float) -> None:
            assert timeout > 0

    transport = JsonSocketPiperBridgeTransport("127.0.0.1", 8765)
    failing_socket = FailingSocket()
    with transport._connection_lock:
        transport._socket = failing_socket
        transport._reader = AliveReader()
        transport._stop.clear()

    with pytest.raises(ConnectionError, match="send failed"):
        transport.send({"message_type": "hold"})

    assert failing_socket.shutdown_calls == [socket.SHUT_RDWR]
    assert failing_socket.closed
    assert not transport.connected
    assert isinstance(transport._reader_error, TimeoutError)
    transport.close()
