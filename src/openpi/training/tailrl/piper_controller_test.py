from __future__ import annotations

from collections.abc import Mapping

import pytest

from openpi.training.tailrl.collection import ControllerUnavailableError
from openpi.training.tailrl.intervention import ControlState
from openpi.training.tailrl.intervention import StateChangeRequest
from openpi.training.tailrl.piper_controller import PIPER_BRIDGE_PROTOCOL_VERSION
from openpi.training.tailrl.piper_controller import PiperBridgeControllerAdapter
from openpi.training.tailrl.piper_controller import PiperBridgeProtocolError
from openpi.training.tailrl.piper_controller import PiperControllerConfig
from openpi.training.tailrl.piper_controller import ReceivedBridgeMessage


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
        self.topics = PiperControllerConfig().topic_contract

    @property
    def connected(self) -> bool:
        return self.is_connected

    def connect(self, *, timeout_seconds: float) -> None:
        assert timeout_seconds > 0
        self.is_connected = True

    def send(self, payload: Mapping) -> None:
        self.sent.append(dict(payload))

    def latest_status(self):
        return self.status

    def latest_human_command(self):
        return self.command

    def close(self) -> None:
        self.is_connected = False

    def set_status(self, phase: str, **extra) -> None:
        self.status = ReceivedBridgeMessage(
            {
                "protocol_version": PIPER_BRIDGE_PROTOCOL_VERSION,
                "message_type": "status",
                "active_sides": ["right"],
                "phase": phase,
                "topics": dict(self.topics),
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
        self.command = ReceivedBridgeMessage(
            {
                "protocol_version": PIPER_BRIDGE_PROTOCOL_VERSION,
                "message_type": "human_command",
                "action": action,
                "raw_master_action": raw_master_action,
                "gripper_saturation": saturation,
                "hardware_command_timestamp": self.clock(),
                "sequence": 7,
                "servo_rate_hz": 100.0,
                "master_feedback_timestamps": {"right": 123.0},
                **extra,
            },
            self.clock(),
        )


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
        sleep=lambda _: None,
    )


def test_takeover_requires_teach_and_explicit_operator_confirmation():
    clock = _Clock()
    transport = _Transport(clock)
    adapter = _adapter(clock, transport)
    request = _request(ControlState.HUMAN)

    adapter.request_state_change(request)
    assert transport.sent[-1]["message_type"] == "prepare"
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

    adapter.confirmation_applied(ready)
    assert transport.sent[-1]["message_type"] == "commit"
    assert adapter.poll_confirmation() is None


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
