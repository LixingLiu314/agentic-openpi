"""CPU-only tests for the Piper bridge safety core."""

# Numeric safety limits are intentionally asserted as literals in this test.
# ruff: noqa: E402, I001, PLR2004

import math
from pathlib import Path
import sys
from dataclasses import replace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core import PHASE_ALIGNING
from core import PHASE_CLOSED
from core import PHASE_FAULT
from core import PHASE_HUMAN
from core import PHASE_POLICY
from core import PHASE_POLICY_PAUSED
from core import PHASE_POLICY_RESUMING
from core import PHASE_READY_FOR_COMMIT
from core import PHASE_STANDBY
from core import PHASE_WAITING_OPERATOR_CONFIRMATION
from core import PHASE_WAITING_TEACH
from core import PROTOCOL_VERSION
from core import BridgeConfig
from core import BridgeCore
from core import MasterFeedback
from core import PuppetFeedback


SERVO_PERIOD = 0.01
POLICY_SOURCE_SESSION = "tailrl_policy_source:test-core"
RESET_SOURCE_SESSION = "tailrl_reset_source:test-core"
BRIDGE_SESSION_ID = "a" * 32
PUPPET_COMMAND_SESSION_ID = f"tailrl_bridge_command:{BRIDGE_SESSION_ID}"
DRIVER_BOOT_IDS = {"left": "1" * 32, "right": "2" * 32}
POLICY_ACK_SEMANTICS = "active_master_and_both_puppet_sdk_writes_returned_without_exception_not_physical_settle"
NON_POLICY_ACK_SEMANTICS = (
    "both_puppet_sdk_writes_returned_without_exception_no_master_position_write_not_physical_settle"
)


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class CpuFakeRig:
    """Feedback producer whose puppet can perfectly execute core intents."""

    def __init__(self, active_sides=("right",)) -> None:
        self.active_sides = tuple(active_sides)
        self.master_joints = {side: [0.0] * 6 for side in self.active_sides}
        self.master_grippers = dict.fromkeys(self.active_sides, 0.0)
        self.puppet_joints = {side: [0.0] * 6 for side in self.active_sides}
        self.puppet_grippers = dict.fromkeys(self.active_sides, 0.0)
        self.ctrl_modes = dict.fromkeys(self.active_sides, 0)
        self.teach_statuses = dict.fromkeys(self.active_sides, 0)
        self.master_rates = dict.fromkeys(self.active_sides, 100.0)
        self.puppet_rates = dict.fromkeys(self.active_sides, 100.0)

    def publish(self, core: BridgeCore, clock: FakeClock) -> None:
        for side in self.active_sides:
            core.update_master_feedback(
                side,
                MasterFeedback(
                    joints_rad=tuple(self.master_joints[side]),
                    gripper_m=self.master_grippers[side],
                    timestamp=clock(),
                    feedback_rate_hz=self.master_rates[side],
                    ctrl_mode=self.ctrl_modes[side],
                    teach_status=self.teach_statuses[side],
                ),
            )
            core.update_puppet_feedback(
                side,
                PuppetFeedback(
                    joints_rad=tuple(self.puppet_joints[side]),
                    gripper_m=self.puppet_grippers[side],
                    timestamp=clock(),
                    feedback_rate_hz=self.puppet_rates[side],
                ),
            )

    def apply_servo(self, action) -> None:
        if action is None:
            return
        for side in self.active_sides:
            offset = 0 if side == "left" else 7
            self.puppet_joints[side] = list(action[offset : offset + 6])
            self.puppet_grippers[side] = action[offset + 6]

    def enter_teach(self) -> None:
        for side in self.active_sides:
            self.ctrl_modes[side] = 2
            self.teach_statuses[side] = 1


def request_payload(message_type, request_id=7, target_state="human", active_sides=("right",)):
    return {
        "protocol_version": PROTOCOL_VERSION,
        "message_type": message_type,
        "request_id": request_id,
        "attempt_number": 1,
        "target_state": target_state,
        "requested_command_seq": 42,
        "intervention_id": "intervention-1-1" if target_state == "human" else None,
        "active_sides": list(active_sides),
    }


def policy_lifecycle_payload(
    message_type,
    generation=1,
    active_sides=("right",),
    expected_session=POLICY_SOURCE_SESSION,
    expected_sequence=2,
):
    payload = {
        "protocol_version": PROTOCOL_VERSION,
        "message_type": message_type,
        "pause_generation": generation,
        "active_sides": list(active_sides),
    }
    if message_type == "policy_pause":
        payload["reason"] = "operator pause"
    else:
        payload["expected_policy_source_session"] = expected_session
        payload["expected_policy_source_sequence"] = expected_sequence
    return payload


def set_policy(core, clock, action, *, sequence=None):
    if sequence is None:
        sequence = getattr(core, "_test_policy_sequence", 0) + 1
    core._test_policy_sequence = sequence
    core.set_policy_action(action, clock(), POLICY_SOURCE_SESSION, sequence)
    return POLICY_SOURCE_SESSION, sequence


def _apply_metadata(core, clock, intent):
    sequence = getattr(core, "_test_bridge_command_sequence", 0) + 1
    core._test_bridge_command_sequence = sequence
    receipts = {"left": clock(), "right": clock()}
    writes_master = intent.source in ("policy", "reset")
    apply_metadata = {
        "source": intent.source,
        "bridge_session_id": BRIDGE_SESSION_ID,
        "puppet_command_session_id": PUPPET_COMMAND_SESSION_ID,
        "bridge_command_sequence": sequence,
        "driver_boot_ids": dict(DRIVER_BOOT_IDS),
        "driver_ack_receipt_monotonic": receipts,
        "active_master_sides": list(core.config.active_sides) if writes_master else [],
        "master_jointctrl_returned": writes_master,
        "ack_semantics": POLICY_ACK_SEMANTICS if writes_master else NON_POLICY_ACK_SEMANTICS,
    }
    policy_metadata = None
    if intent.source == "policy":
        policy_metadata = {
            "schema_version": "tailrl_policy_applied_v2",
            "policy_source_session": intent.policy_source_session,
            "policy_source_sequence": intent.policy_source_sequence,
            "bridge_session_id": BRIDGE_SESSION_ID,
            "puppet_command_session_id": PUPPET_COMMAND_SESSION_ID,
            "puppet_command_sequence": sequence,
            "driver_boot_ids": dict(DRIVER_BOOT_IDS),
            "driver_ack_receipt_monotonic": receipts,
            "active_master_sides": list(core.config.active_sides),
            "master_jointctrl_returned": True,
            "applied_action": list(intent.action),
            "ack_semantics": POLICY_ACK_SEMANTICS,
        }
    reset_metadata = None
    if intent.source == "reset":
        reset_metadata = {
            "schema_version": "tailrl_reset_applied_v1",
            "reset_source_session": intent.reset_source_session,
            "reset_transaction_id": intent.reset_transaction_id,
            "reset_source_sequence": intent.reset_source_sequence,
            "attempt_number": intent.reset_attempt_number,
            "reset_config_id": intent.reset_config_id,
            "reset_config_hash": intent.reset_config_hash,
            "bridge_epoch": intent.reset_bridge_epoch,
            "bridge_command_sequence": sequence,
            "final": intent.reset_final,
            "applied_action": list(intent.action),
            "hardware_apply": dict(apply_metadata),
        }
    return apply_metadata, policy_metadata, reset_metadata


def tick_and_confirm(core, clock, rig=None, *, follow_servo=False):
    result = core.tick()
    intent = result.servo_intent
    if intent is None or intent.fail_closed:
        return result
    if follow_servo and rig is not None:
        rig.apply_servo(intent.action)
    apply_metadata, policy_metadata, reset_metadata = _apply_metadata(core, clock, intent)
    messages = core.confirm_hardware_apply(
        intent,
        apply_metadata,
        policy_metadata,
        clock(),
        reset_applied_metadata=reset_metadata,
    )
    return replace(
        result,
        phase=core.phase,
        outbound_messages=(*result.outbound_messages, *messages),
    )


def run_until_phase(core, clock, rig, expected_phase, *, follow_servo=False, timeout_seconds=3.0):
    steps = math.ceil(timeout_seconds / SERVO_PERIOD) + 1
    latest = None
    for _ in range(steps):
        rig.publish(core, clock)
        latest = tick_and_confirm(core, clock, rig, follow_servo=follow_servo)
        if core.phase == expected_phase:
            return latest
        clock.advance(SERVO_PERIOD)
    raise AssertionError(f"phase did not reach {expected_phase!r}; current={core.phase!r}")


def make_core(active_sides=("right",)):
    clock = FakeClock()
    core = BridgeCore(BridgeConfig(active_sides=tuple(active_sides)), clock=clock)
    core.bind_bridge_epoch(BRIDGE_SESSION_ID, PUPPET_COMMAND_SESSION_ID)
    rig = CpuFakeRig(active_sides)
    return core, clock, rig


def test_fresh_bridge_resumes_only_the_collection_transition_watermark() -> None:
    core, _clock, _rig = make_core()

    status = core.handle_client_message(
        {
            "protocol_version": PROTOCOL_VERSION,
            "message_type": "audit_resume",
            "active_sides": ["right"],
            "previous_bridge_session_id": "b" * 32,
            "previous_transition_sequence": 9,
        }
    )

    assert status["phase"] == PHASE_POLICY
    assert status["previous_bridge_session_id"] == "b" * 32
    assert status["last_transition_sequence"] == 9
    assert core.tick().servo_intent is None


def reach_waiting_operator(core, clock, rig, policy_action=None):
    if policy_action is None:
        policy_action = (0.0,) * 14
    set_policy(core, clock, policy_action)
    rig.publish(core, clock)
    applied = tick_and_confirm(core, clock, rig)
    assert applied.servo_intent is not None
    assert applied.servo_intent.source == "policy"
    status = core.handle_client_message(request_payload("prepare", active_sides=rig.active_sides))
    assert status["phase"] == PHASE_STANDBY

    first_tick = tick_and_confirm(core, clock, rig)
    assert first_tick.standby_sides == tuple(side for side in ("left", "right") if side in rig.active_sides)
    run_until_phase(core, clock, rig, PHASE_WAITING_TEACH)
    rig.enter_teach()
    run_until_phase(core, clock, rig, PHASE_WAITING_OPERATOR_CONFIRMATION)


def test_prepare_freezes_last_applied_policy_target_not_new_unapplied_target() -> None:
    core, clock, rig = make_core()
    applied_action = (0.01,) * 14
    received_only_action = (0.02,) * 14

    set_policy(core, clock, applied_action)
    rig.publish(core, clock)
    applied = tick_and_confirm(core, clock, rig)
    assert applied.servo_intent is not None
    assert applied.servo_intent.action == applied_action
    rig.apply_servo(applied.servo_intent.action)

    # Simulate a ROS callback racing ahead of the next hardware tick.  The
    # prepare boundary must keep the command that hardware already received.
    set_policy(core, clock, received_only_action)
    status = core.handle_client_message(request_payload("prepare"))
    assert status["phase"] == PHASE_STANDBY
    clock.advance(SERVO_PERIOD)
    rig.publish(core, clock)
    frozen = tick_and_confirm(core, clock, rig)

    assert frozen.servo_intent is not None
    assert frozen.servo_intent.source == "hold"
    assert frozen.servo_intent.action == applied_action


def test_transition_commands_are_emitted_only_after_applied_hold_and_alignment() -> None:
    core, clock, rig = make_core()
    policy_action = (0.0,) * 14
    set_policy(core, clock, policy_action)
    rig.publish(core, clock)
    tick_and_confirm(core, clock, rig)

    core.handle_client_message(request_payload("prepare"))
    clock.advance(SERVO_PERIOD)
    rig.publish(core, clock)
    hold = tick_and_confirm(core, clock, rig)
    hold_message = next(
        message for message in hold.outbound_messages if message["message_type"] == "transition_command"
    )
    assert hold_message["request_id"] == 7
    assert hold_message["attempt_number"] == 1
    assert hold_message["requested_command_seq"] == 42
    assert hold_message["target_state"] == "human"
    assert hold_message["intervention_id"] == "intervention-1-1"
    assert hold_message["phase"] == PHASE_STANDBY
    assert hold_message["intent_source"] == "hold"
    assert hold_message["control_source"] == "transition"
    assert hold_message["ever_intervened"] is True
    assert hold_message["training_eligible"] is False
    assert hold_message["correction_exclusion_reason"] == "transition_control"
    assert hold_message["action"] == list(policy_action)
    assert hold_message["observation_timestamp"] <= hold_message["hardware_command_timestamp"]
    assert hold_message["hardware_command_timestamp"] == clock()
    assert hold_message["hardware_apply"]["source"] == "hold"
    assert hold_message["sequence"] == 1
    assert hold_message["command_id"] == "transition:1:7:1"

    run_until_phase(core, clock, rig, PHASE_WAITING_TEACH)
    rig.enter_teach()
    run_until_phase(core, clock, rig, PHASE_WAITING_OPERATOR_CONFIRMATION)
    core.handle_client_message(request_payload("operator_confirm"))
    clock.advance(SERVO_PERIOD)
    rig.publish(core, clock)
    alignment = tick_and_confirm(core, clock, rig, follow_servo=True)
    alignment_message = next(
        message for message in alignment.outbound_messages if message["message_type"] == "transition_command"
    )
    assert alignment_message["phase"] == PHASE_ALIGNING
    assert alignment_message["intent_source"] == "alignment"
    assert alignment_message["sequence"] > hold_message["sequence"]
    assert alignment_message["hardware_apply"]["source"] == "alignment"


def reach_ready(core, clock, rig, policy_action=None):
    reach_waiting_operator(core, clock, rig, policy_action)
    status = core.handle_client_message(request_payload("operator_confirm", active_sides=rig.active_sides))
    assert status["phase"] == PHASE_ALIGNING
    run_until_phase(core, clock, rig, PHASE_READY_FOR_COMMIT, follow_servo=True)


def reach_human(core, clock, rig, policy_action=None):
    reach_ready(core, clock, rig, policy_action)
    status = core.handle_client_message(request_payload("commit", active_sides=rig.active_sides))
    assert status["phase"] == PHASE_HUMAN


def test_right_only_two_phase_takeover_and_left_first_human_command() -> None:
    core, clock, rig = make_core()
    frozen_left = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.02)
    policy_action = frozen_left + (0.0,) * 7
    rig.master_joints["right"] = [0.04, -0.03, 0.02, -0.01, 0.03, -0.02]
    rig.master_grippers["right"] = 0.004

    reach_waiting_operator(core, clock, rig, policy_action)
    confirm_status = core.handle_client_message(request_payload("operator_confirm"))
    assert confirm_status["phase"] == PHASE_ALIGNING

    precommit_messages = []
    while core.phase != PHASE_READY_FOR_COMMIT:
        rig.publish(core, clock)
        result = tick_and_confirm(core, clock, rig)
        precommit_messages.extend(result.outbound_messages)
        if result.servo_intent is not None:
            assert result.servo_intent.source == "alignment"
            rig.apply_servo(result.servo_intent.action)
        clock.advance(SERVO_PERIOD)
    assert not any(message["message_type"] == "human_command" for message in precommit_messages)

    commit_status = core.handle_client_message(request_payload("commit"))
    assert commit_status["phase"] == PHASE_HUMAN
    clock.advance(SERVO_PERIOD)
    rig.master_joints["right"] = [0.05, -0.02, 0.01, 0.0, 0.02, -0.01]
    rig.master_grippers["right"] = 0.005
    rig.publish(core, clock)
    result = tick_and_confirm(core, clock, rig)

    assert result.servo_intent is not None
    assert result.servo_intent.source == "human"
    assert result.servo_intent.action[:7] == frozen_left
    assert result.servo_intent.action[7:13] == tuple(rig.master_joints["right"])
    assert result.servo_intent.action[13] == rig.master_grippers["right"]
    human = [message for message in result.outbound_messages if message["message_type"] == "human_command"]
    commit_ack = [message for message in result.outbound_messages if message["message_type"] == "commit_ack"]
    assert len(commit_ack) == 1
    expected_commit = {
        "protocol_version": PROTOCOL_VERSION,
        "message_type": "commit_ack",
        "request_id": 7,
        "attempt_number": 1,
        "target_state": "human",
        "requested_command_seq": 42,
        "hardware_command_timestamp": clock(),
        "human_sequence": 1,
        "active_sides": ["right"],
    }
    assert all(commit_ack[0].get(key) == value for key, value in expected_commit.items())
    assert commit_ack[0]["hardware_apply"]["source"] == "human"
    assert len(human) == 1
    assert human[0]["action"] == list(result.servo_intent.action)
    assert human[0]["raw_master_action"] == list(result.servo_intent.action)
    assert human[0]["gripper_saturation"] == {
        "schema_version": "piper_gripper_saturation_v1",
        "indices": [6, 13],
        "units": "m",
        "minimum_m": 0.0,
        "maximum_m": 0.1,
        "input_gripper_m": [0.02, 0.005],
        "output_gripper_m": [0.02, 0.005],
        "clipped": [False, False],
    }
    assert human[0]["sequence"] == 1
    assert human[0]["servo_rate_hz"] == 100.0
    assert human[0]["master_feedback_timestamps"] == {"right": clock()}
    assert human[0]["commit_request_id"] == 7
    assert human[0]["commit_requested_command_seq"] == 42
    assert human[0]["hardware_apply"] == commit_ack[0]["hardware_apply"]

    clock.advance(SERVO_PERIOD)
    rig.publish(core, clock)
    later = tick_and_confirm(core, clock, rig)
    assert not any(message["message_type"] == "commit_ack" for message in later.outbound_messages)
    later_human = next(message for message in later.outbound_messages if message["message_type"] == "human_command")
    assert "commit_request_id" not in later_human


def test_policy_pause_holds_last_applied_target_and_requires_post_pause_seed() -> None:
    core, clock, rig = make_core()
    first = (0.02,) * 14
    set_policy(core, clock, first)
    rig.publish(core, clock)
    applied = tick_and_confirm(core, clock, rig)
    assert applied.servo_intent is not None
    assert applied.servo_intent.source == "policy"

    status = core.handle_client_message(policy_lifecycle_payload("policy_pause"))
    assert status["phase"] == PHASE_POLICY_PAUSED
    assert status["policy_pause_generation"] == 1
    assert status["policy_pause_action_generation"] == 1

    for _ in range(3):
        clock.advance(SERVO_PERIOD)
        rig.publish(core, clock)
        held = tick_and_confirm(core, clock, rig)
        assert held.servo_intent is not None
        assert held.servo_intent.source == "hold"
        assert held.servo_intent.action == first

    # A resume without a target received after the pause is a protocol fault,
    # never an optimistic return to POLICY.
    status = core.handle_client_message(policy_lifecycle_payload("policy_resume"))
    assert status["phase"] == PHASE_FAULT
    assert "expected seed token" in status["fault"]

    core, clock, rig = make_core()
    set_policy(core, clock, first)
    rig.publish(core, clock)
    tick_and_confirm(core, clock, rig)
    core.handle_client_message(policy_lifecycle_payload("policy_pause"))
    seed = tuple(0.03 if index not in (6, 13) else 0.1 for index in range(14))
    set_policy(core, clock, seed)
    seeded = core.status_message()
    assert seeded["policy_action_generation"] == 2
    status = core.handle_client_message(policy_lifecycle_payload("policy_resume"))
    assert status["phase"] == PHASE_POLICY_RESUMING
    clock.advance(SERVO_PERIOD)
    rig.publish(core, clock)
    resumed = tick_and_confirm(core, clock, rig)
    assert resumed.servo_intent is not None
    assert resumed.servo_intent.source == "policy"
    assert resumed.servo_intent.action == seed
    assert core.phase == PHASE_POLICY
    final_status = core.status_message()
    assert final_status["last_resumed_policy_pause_generation"] == 1
    assert final_status["last_resumed_policy_source_sequence"] == 2


def test_repeated_policy_token_requires_fresh_driver_ack_but_only_one_source_ack() -> None:
    core, clock, rig = make_core()
    set_policy(core, clock, (0.02,) * 14)

    for tick_index in range(4):
        rig.publish(core, clock)
        result = core.tick()
        assert result.servo_intent is not None
        apply_metadata, policy_metadata, _ = _apply_metadata(core, clock, result.servo_intent)
        # Hardware publishes source-level evidence once, when a new ROS
        # source token is first applied.  Later 100 Hz repeats only carry the
        # fresh per-write driver acknowledgement.
        if tick_index:
            policy_metadata = None
        core.confirm_hardware_apply(result.servo_intent, apply_metadata, policy_metadata, clock())
        clock.advance(SERVO_PERIOD)

    assert core.status_message()["last_applied_policy_source_sequence"] == 1


def test_resume_rejects_delayed_pre_seed_token() -> None:
    core, clock, rig = make_core()
    set_policy(core, clock, (0.01,) * 14, sequence=1)
    rig.publish(core, clock)
    tick_and_confirm(core, clock, rig)
    core.handle_client_message(policy_lifecycle_payload("policy_pause"))

    # A delayed target can arrive after pause, but it is not the exact seed
    # token requested by the client and therefore cannot release the hold.
    set_policy(core, clock, (0.02,) * 14, sequence=2)
    status = core.handle_client_message(policy_lifecycle_payload("policy_resume", expected_sequence=3))
    assert status["phase"] == PHASE_FAULT
    assert "expected seed token" in status["fault"]


def test_policy_pause_generation_and_phase_mismatches_fail_closed() -> None:
    core, clock, rig = make_core()
    set_policy(core, clock, (0.0,) * 14)
    rig.publish(core, clock)
    tick_and_confirm(core, clock, rig)

    status = core.handle_client_message(policy_lifecycle_payload("policy_pause", generation=2))
    assert status["phase"] == PHASE_FAULT
    assert "advance exactly once" in status["fault"]


def test_human_gripper_feedback_is_saturated_before_alignment_and_apply() -> None:
    core, clock, rig = make_core()
    frozen_left = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.02)
    policy_action = frozen_left + (0.0,) * 7
    rig.master_grippers["right"] = 0.11004
    rig.puppet_grippers["right"] = 0.11004

    reach_human(core, clock, rig, policy_action)
    clock.advance(SERVO_PERIOD)
    rig.publish(core, clock)
    result = tick_and_confirm(core, clock, rig)

    assert result.servo_intent is not None
    assert result.servo_intent.source == "human"
    assert result.servo_intent.action[:13] == (*frozen_left, *([0.0] * 6))
    assert result.servo_intent.action[13] == 0.1
    human = [message for message in result.outbound_messages if message["message_type"] == "human_command"]
    assert len(human) == 1
    assert human[0]["action"] == list(result.servo_intent.action)
    assert human[0]["raw_master_action"][13] == 0.11004
    assert human[0]["gripper_saturation"]["input_gripper_m"] == [0.02, 0.11004]
    assert human[0]["gripper_saturation"]["output_gripper_m"] == [0.02, 0.1]
    assert human[0]["gripper_saturation"]["clipped"] == [False, True]


def test_feedback_boundary_allows_point_twelve_but_rejects_nan() -> None:
    feedback = MasterFeedback(
        joints_rad=(0.0,) * 6,
        gripper_m=0.12,
        timestamp=1.0,
        feedback_rate_hz=100.0,
        ctrl_mode=2,
        teach_status=1,
    )
    assert feedback.gripper_m == 0.12
    with pytest.raises(ValueError, match="finite"):
        MasterFeedback(
            joints_rad=(0.0,) * 6,
            gripper_m=math.nan,
            timestamp=1.0,
            feedback_rate_hz=100.0,
            ctrl_mode=2,
            teach_status=1,
        )


def test_both_sides_are_checked_and_emitted_left_first() -> None:
    core, clock, rig = make_core(("right", "left"))
    rig.master_joints["left"] = [0.01] * 6
    rig.master_joints["right"] = [-0.02] * 6
    rig.master_grippers["left"] = 0.001
    rig.master_grippers["right"] = 0.002
    rig.puppet_joints["left"] = list(rig.master_joints["left"])
    rig.puppet_joints["right"] = list(rig.master_joints["right"])
    rig.puppet_grippers.update(rig.master_grippers)

    reach_human(core, clock, rig)
    clock.advance(SERVO_PERIOD)
    rig.publish(core, clock)
    result = tick_and_confirm(core, clock, rig)

    assert core.config.active_sides == ("left", "right")
    assert result.servo_intent is not None
    assert result.servo_intent.action == (
        *tuple(rig.master_joints["left"]),
        rig.master_grippers["left"],
        *tuple(rig.master_joints["right"]),
        rig.master_grippers["right"],
    )


def test_teach_requires_ctrl_mode_two_and_teach_status_one() -> None:
    core, clock, rig = make_core()
    set_policy(core, clock, (0.0,) * 14)
    rig.publish(core, clock)
    tick_and_confirm(core, clock, rig)
    core.handle_client_message(request_payload("prepare"))
    run_until_phase(core, clock, rig, PHASE_WAITING_TEACH)

    rig.ctrl_modes["right"] = 2
    rig.teach_statuses["right"] = 0
    for _ in range(40):
        clock.advance(SERVO_PERIOD)
        rig.publish(core, clock)
        tick_and_confirm(core, clock, rig)
    assert core.phase == PHASE_WAITING_TEACH

    rig.ctrl_modes["right"] = 0
    rig.teach_statuses["right"] = 1
    for _ in range(40):
        clock.advance(SERVO_PERIOD)
        rig.publish(core, clock)
        tick_and_confirm(core, clock, rig)
    assert core.phase == PHASE_WAITING_TEACH

    rig.enter_teach()
    run_until_phase(core, clock, rig, PHASE_WAITING_OPERATOR_CONFIRMATION)


def test_alignment_is_rate_limited_and_requires_settled_puppet_feedback() -> None:
    core, clock, rig = make_core()
    rig.master_joints["right"] = [math.radians(5.0)] * 6
    rig.master_grippers["right"] = 0.01
    reach_waiting_operator(core, clock, rig)
    core.handle_client_message(request_payload("operator_confirm"))

    clock.advance(SERVO_PERIOD)
    rig.publish(core, clock)
    result = tick_and_confirm(core, clock, rig)
    assert result.servo_intent is not None
    assert result.servo_intent.source == "alignment"
    maximum_joint_step = math.radians(8.0) / 100.0
    assert result.servo_intent.action[7:13] == pytest.approx((maximum_joint_step,) * 6)
    assert result.servo_intent.action[13] == pytest.approx(0.02 / 100.0)

    for _ in range(40):
        clock.advance(SERVO_PERIOD)
        rig.publish(core, clock)
        tick_and_confirm(core, clock, rig)
    assert core.phase == PHASE_ALIGNING

    run_until_phase(core, clock, rig, PHASE_READY_FOR_COMMIT, follow_servo=True)


def test_alignment_rejects_large_start_error_and_master_motion() -> None:
    core, clock, rig = make_core()
    rig.master_joints["right"][0] = math.radians(31.0)
    reach_waiting_operator(core, clock, rig)
    status = core.handle_client_message(request_payload("operator_confirm"))
    assert status["phase"] == PHASE_FAULT
    assert "30.0 deg" in status["fault"]

    core, clock, rig = make_core()
    rig.master_joints["right"][0] = math.radians(5.0)
    reach_waiting_operator(core, clock, rig)
    core.handle_client_message(request_payload("operator_confirm"))
    rig.master_joints["right"][0] = math.radians(15.1)
    clock.advance(SERVO_PERIOD)
    rig.publish(core, clock)
    result = tick_and_confirm(core, clock, rig)
    assert result.phase == PHASE_FAULT
    assert result.servo_intent is not None
    assert result.servo_intent.fail_closed


def test_feedback_must_be_fresh_and_strictly_faster_than_sixty_hz() -> None:
    core, clock, rig = make_core()
    set_policy(core, clock, (0.0,) * 14)
    rig.master_rates["right"] = 60.0
    rig.publish(core, clock)
    status = core.handle_client_message(request_payload("prepare"))
    assert status["phase"] == PHASE_FAULT
    assert "not > 60.0 Hz" in status["fault"]

    core, clock, rig = make_core()
    set_policy(core, clock, (0.0,) * 14)
    rig.publish(core, clock)
    tick_and_confirm(core, clock, rig)
    core.handle_client_message(request_payload("prepare"))
    clock.advance(core.config.feedback_timeout_seconds + 0.001)
    result = tick_and_confirm(core, clock, rig)
    assert result.phase == PHASE_FAULT
    assert result.servo_intent is not None
    assert result.servo_intent.fail_closed
    assert "stale" in core.fault


def test_human_follow_error_above_sixty_degrees_faults_closed() -> None:
    core, clock, rig = make_core()
    reach_human(core, clock, rig)
    clock.advance(SERVO_PERIOD)
    rig.master_joints["right"][0] = math.radians(60.1)
    rig.publish(core, clock)
    result = tick_and_confirm(core, clock, rig)

    assert result.phase == PHASE_FAULT
    assert result.servo_intent is not None
    assert result.servo_intent.source == "fail_closed"
    assert result.servo_intent.fail_closed


def test_servo_intents_are_throttled_to_one_hundred_hz() -> None:
    core, clock, rig = make_core()
    set_policy(core, clock, (0.0,) * 14)
    rig.publish(core, clock)
    assert tick_and_confirm(core, clock, rig).servo_intent is not None

    clock.advance(0.005)
    set_policy(core, clock, (0.1,) * 14)
    rig.publish(core, clock)
    assert tick_and_confirm(core, clock, rig).servo_intent is None

    clock.advance(0.005)
    rig.publish(core, clock)
    intent = tick_and_confirm(core, clock, rig).servo_intent
    assert intent is not None
    assert intent.action == (0.1,) * 14


def test_policy_servo_requires_fresh_fast_master_and_puppet_feedback() -> None:
    core, clock, _ = make_core()
    set_policy(core, clock, (0.1,) * 14)
    result = core.tick()
    assert result.phase == PHASE_FAULT
    assert result.servo_intent is not None
    assert result.servo_intent.source == "fail_closed"
    assert result.servo_intent.action is None
    assert result.servo_intent.fail_closed
    assert "feedback is missing" in core.fault

    core, clock, rig = make_core()
    set_policy(core, clock, (0.1,) * 14)
    rig.puppet_rates["right"] = 60.0
    rig.publish(core, clock)
    result = core.tick()
    assert result.phase == PHASE_FAULT
    assert "not > 60.0 Hz" in core.fault

    core, clock, rig = make_core()
    set_policy(core, clock, (0.1,) * 14)
    rig.publish(core, clock)
    clock.advance(core.config.feedback_timeout_seconds + 0.001)
    result = core.tick()
    assert result.phase == PHASE_FAULT
    assert "stale" in core.fault


def test_status_advertises_topic_contract_and_config_prevents_loops() -> None:
    core, clock, _ = make_core()
    status = core.status_message()
    assert status["topics"] == {
        "policy_target_left": "/tailrl/policy_target_left",
        "policy_target_right": "/tailrl/policy_target_right",
        "reset_target_left": "/tailrl/reset_target_left",
        "reset_target_right": "/tailrl/reset_target_right",
        "reset_applied": "/tailrl/reset_applied",
        "puppet_command_left": "/master/joint_left",
        "puppet_command_right": "/master/joint_right",
    }
    assert status["phase"] == PHASE_POLICY
    assert status["status_timestamp"] == clock()

    with pytest.raises(ValueError, match="must differ"):
        BridgeConfig(policy_target_right="/same", puppet_command_right="/same")
    with pytest.raises(ValueError, match="non-empty"):
        BridgeConfig(policy_target_left="")
    with pytest.raises(ValueError, match="absolute ROS topic"):
        BridgeConfig(policy_target_left="tailrl/policy_target_left")
    with pytest.raises(ValueError, match="globally distinct"):
        BridgeConfig(policy_target_left="/shared", puppet_command_right="/shared")


@pytest.mark.parametrize(("message_type", "expected_phase"), [("hold", PHASE_FAULT), ("client_close", PHASE_CLOSED)])
def test_hold_and_close_are_fail_closed(message_type, expected_phase) -> None:
    core, clock, rig = make_core()
    set_policy(core, clock, (0.2,) * 14)
    rig.publish(core, clock)
    assert tick_and_confirm(core, clock, rig).servo_intent is not None
    payload = {"protocol_version": PROTOCOL_VERSION, "message_type": message_type}
    if message_type == "hold":
        payload["reason"] = "pause"
    status = core.handle_client_message(payload)
    result = core.tick()

    assert status["phase"] == expected_phase
    assert result.servo_intent is not None
    assert result.servo_intent.action == (0.2,) * 14
    assert result.servo_intent.source == "fail_closed"
    assert result.servo_intent.fail_closed
    assert result.standby_sides == ("right",)


def test_policy_return_is_disabled_by_default() -> None:
    core, clock, rig = make_core()
    reach_human(core, clock, rig)
    payload = request_payload("prepare", request_id=8, target_state="policy")
    status = core.handle_client_message(payload)
    assert status["phase"] == PHASE_FAULT
    assert "disabled" in status["fault"]


def test_request_identity_and_active_sides_are_fail_closed() -> None:
    core, clock, rig = make_core()
    reach_waiting_operator(core, clock, rig)
    wrong_request = request_payload("operator_confirm", request_id=999)
    status = core.handle_client_message(wrong_request)
    assert status["phase"] == PHASE_FAULT

    core, clock, rig = make_core()
    set_policy(core, clock, (0.0,) * 14)
    rig.publish(core, clock)
    mismatched_sides = request_payload("prepare", active_sides=("left",))
    status = core.handle_client_message(mismatched_sides)
    assert status["phase"] == PHASE_FAULT


def test_feedback_fault_and_timestamp_regression_are_fail_closed() -> None:
    core, clock, rig = make_core()
    rig.publish(core, clock)
    core.update_puppet_feedback(
        "right",
        PuppetFeedback(
            joints_rad=(0.0,) * 6,
            gripper_m=0.0,
            timestamp=clock(),
            feedback_rate_hz=100.0,
            healthy=False,
            fault="motor error",
        ),
    )
    assert core.phase == PHASE_FAULT

    core, clock, rig = make_core()
    rig.publish(core, clock)
    core.update_master_feedback(
        "right",
        MasterFeedback(
            joints_rad=(0.0,) * 6,
            gripper_m=0.0,
            timestamp=clock() - 0.01,
            feedback_rate_hz=100.0,
            ctrl_mode=0,
            teach_status=0,
        ),
    )
    assert core.phase == PHASE_FAULT
