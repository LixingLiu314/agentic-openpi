"""CPU-only safety tests for the repository-owned Piper puppet driver."""

from __future__ import annotations

# Keep this test parseable by the robot's CPython 3.8 too.
# ruff: noqa: UP006, UP007, UP035, UP038
import ast
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional, Sequence

import pytest

from examples.aloha_real.piper_bridge import puppet_driver


class _Clock:
    def __init__(self, value: float = 10.0) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


def _foc(*, enabled: bool, fault: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        voltage_too_low=False,
        motor_overheating=False,
        driver_overcurrent=False,
        driver_overheating=False,
        collision_status=False,
        sensor_status=False,
        driver_error_status=fault,
        driver_enable_status=enabled,
        stall_status=False,
    )


class _Sdk:
    def __init__(self, can_name: str, can_auto_init: bool) -> None:  # noqa: FBT001
        self.constructor_args = (can_name, can_auto_init)
        self.timestamps = dict.fromkeys(("joint", "gripper", "status", "low_speed"), 1000.0)
        self.rates = {"joint": 100.0, "gripper": 100.0, "status": 10.0, "low_speed": 10.0}
        self.raw_joints = (11_000, 22_000, -33_000, 44_000, -55_000, 66_000)
        self.raw_gripper = 61_000
        self.raw_gripper_effort = 321
        self.ctrl_mode = 0
        self.teach_status = 0
        self.arm_status = 0
        self.err_code = 0
        self.motor_foc = [_foc(enabled=False) for _ in range(6)]
        self.gripper_foc = _foc(enabled=False)
        self.connect_calls = []
        self.disconnect_calls = 0
        self.call_log = []
        self.motion_calls = []
        self.joint_calls = []
        self.gripper_calls = []
        self.enable_calls = []

    def ConnectPort(self, **kwargs: Any) -> None:  # noqa: N802
        self.connect_calls.append(kwargs)

    def DisconnectPort(self) -> None:  # noqa: N802
        self.disconnect_calls += 1

    def GetArmJointMsgs(self) -> SimpleNamespace:  # noqa: N802
        state = SimpleNamespace(**{f"joint_{index + 1}": value for index, value in enumerate(self.raw_joints)})
        return SimpleNamespace(time_stamp=self.timestamps["joint"], Hz=self.rates["joint"], joint_state=state)

    def GetArmGripperMsgs(self) -> SimpleNamespace:  # noqa: N802
        state = SimpleNamespace(
            grippers_angle=self.raw_gripper,
            grippers_effort=self.raw_gripper_effort,
            foc_status=self.gripper_foc,
        )
        return SimpleNamespace(
            time_stamp=self.timestamps["gripper"],
            Hz=self.rates["gripper"],
            gripper_state=state,
        )

    def GetArmStatus(self) -> SimpleNamespace:  # noqa: N802
        status = SimpleNamespace(
            ctrl_mode=self.ctrl_mode,
            teach_status=self.teach_status,
            arm_status=self.arm_status,
            err_code=self.err_code,
        )
        return SimpleNamespace(time_stamp=self.timestamps["status"], Hz=self.rates["status"], arm_status=status)

    def GetArmLowSpdInfoMsgs(self) -> SimpleNamespace:  # noqa: N802
        motors = {
            f"motor_{index}": SimpleNamespace(can_id=0x260 + index, foc_status=self.motor_foc[index - 1])
            for index in range(1, 7)
        }
        return SimpleNamespace(
            time_stamp=self.timestamps["low_speed"],
            Hz=self.rates["low_speed"],
            **motors,
        )

    def MotionCtrl_2(self, *args: int) -> None:  # noqa: N802
        self.motion_calls.append(args)
        self.call_log.append(("motion", args))

    def JointCtrl(self, *args: int) -> None:  # noqa: N802
        self.joint_calls.append(args)
        self.call_log.append(("joint", args))

    def GripperCtrl(self, *args: int) -> None:  # noqa: N802
        self.gripper_calls.append(args)
        self.call_log.append(("gripper", args))
        self.gripper_foc = _foc(enabled=True)

    def EnableArm(self, *args: int) -> None:  # noqa: N802
        self.enable_calls.append(args)
        self.call_log.append(("enable", args))
        self.motor_foc = [_foc(enabled=True) for _ in range(6)]
        self.ctrl_mode = 1

    def advance(self, seconds: float = 0.01, *, diagnostics: bool = True) -> None:
        self.timestamps["joint"] += seconds
        self.timestamps["gripper"] += seconds
        if diagnostics:
            self.timestamps["status"] += seconds
            self.timestamps["low_speed"] += seconds


class _Factory:
    def __init__(self) -> None:
        self.calls = []
        self.instances = []

    def __call__(self, **kwargs: Any) -> _Sdk:
        self.calls.append(dict(kwargs))
        sdk = _Sdk(**kwargs)
        self.instances.append(sdk)
        return sdk


def _config(**overrides: Any) -> puppet_driver.DriverConfig:
    values = {
        "side": "right",
        "can_name": "can_puppet_right",
        "node_name": "tailrl_puppet_right",
        "command_topic": "/master/joint_right",
        "feedback_topic": "/puppet/joint_right",
        "health_topic": "/tailrl/puppet_health_right",
        "ack_topic": "/tailrl/puppet_ack_right",
    }
    values.update(overrides)
    return puppet_driver.DriverConfig(**values)


def _initialized_driver() -> tuple:
    clock = _Clock()
    factory = _Factory()
    driver = puppet_driver.PiperPuppetDriver(
        _config(),
        sdk_factory=factory,
        role_verifier=lambda _side, _can: None,
        clock=clock,
    )
    sdk = factory.instances[0]

    def advance(seconds: float) -> None:
        clock.advance(seconds)
        sdk.advance(seconds)

    snapshot = driver.initialize(sleep=advance)
    sdk.call_log.clear()
    sdk.motion_calls.clear()
    sdk.joint_calls.clear()
    sdk.gripper_calls.clear()
    sdk.enable_calls.clear()
    return driver, sdk, clock, snapshot


def test_source_parses_as_python_38_without_importing_ros_or_sdk() -> None:
    source = Path(puppet_driver.__file__)
    ast.parse(source.read_text(encoding="utf-8"), filename=str(source), feature_version=(3, 8))


def test_initialization_latches_measured_pose_and_gripper_before_enable() -> None:
    clock = _Clock()
    factory = _Factory()
    driver = puppet_driver.PiperPuppetDriver(
        _config(),
        sdk_factory=factory,
        role_verifier=lambda _side, _can: None,
        clock=clock,
    )
    sdk = factory.instances[0]

    def advance(seconds: float) -> None:
        clock.advance(seconds)
        sdk.advance(seconds)

    sample = driver.initialize(sleep=advance)

    assert factory.calls == [{"can_name": "can_puppet_right", "can_auto_init": False}]
    assert sdk.connect_calls == [{"piper_init": False}]
    expected_joints = tuple(round(value) for value in sdk.raw_joints)
    assert sdk.call_log[:4] == [
        ("motion", (0x01, 0x01, 100, 0x00)),
        ("joint", expected_joints),
        ("gripper", (61_000, 1000, 0x01, 0x00)),
        ("enable", (7,)),
    ]
    assert sample.gripper_m == pytest.approx(0.061)
    assert all(sample.diagnostics.motor_enabled)
    assert sample.diagnostics.gripper_enabled
    assert driver.health().healthy
    driver.close()
    assert sdk.disconnect_calls == 1
    assert not hasattr(sdk, "DisableArm")


def test_initialization_retries_zero_sdk_timestamps_then_uses_only_measured_target() -> None:
    clock = _Clock()
    factory = _Factory()
    driver = puppet_driver.PiperPuppetDriver(
        _config(initialization_timeout_seconds=1.0),
        sdk_factory=factory,
        role_verifier=lambda _side, _can: None,
        clock=clock,
    )
    sdk = factory.instances[0]
    sdk.timestamps = dict.fromkeys(sdk.timestamps, 0.0)
    polls = 0

    def warm_up(seconds: float) -> None:
        nonlocal polls
        polls += 1
        clock.advance(seconds)
        if polls == 3:
            sdk.timestamps = dict.fromkeys(sdk.timestamps, 1000.0)
        elif polls > 3:
            sdk.advance(seconds)

    driver.initialize(sleep=warm_up)

    assert polls >= 4
    assert sdk.enable_calls == [(7,)]
    assert len(sdk.joint_calls) >= 4  # pre-enable latch plus 3 post-enable reassertions
    assert all(command == sdk.raw_joints for command in sdk.joint_calls)
    assert all(command[0] == sdk.raw_gripper for command in sdk.gripper_calls)
    driver.close()


def test_initialization_retries_enable_and_reasserts_only_measured_pose() -> None:
    clock = _Clock()
    factory = _Factory()
    driver = puppet_driver.PiperPuppetDriver(
        _config(initialization_timeout_seconds=1.0),
        sdk_factory=factory,
        role_verifier=lambda _side, _can: None,
        clock=clock,
    )
    sdk = factory.instances[0]

    def delayed_enable(*args: int) -> None:
        sdk.enable_calls.append(args)
        sdk.call_log.append(("enable", args))
        if len(sdk.enable_calls) >= 3:
            sdk.motor_foc = [_foc(enabled=True) for _ in range(6)]
            sdk.ctrl_mode = 1

    sdk.EnableArm = delayed_enable

    def advance(seconds: float) -> None:
        clock.advance(seconds)
        sdk.advance(seconds)

    driver.initialize(sleep=advance)

    assert sdk.enable_calls == [(7,)] * 3
    assert len(sdk.joint_calls) >= 6
    assert all(command == sdk.raw_joints for command in sdk.joint_calls)
    assert all(command[0] == sdk.raw_gripper for command in sdk.gripper_calls)
    driver.close()


def test_permanently_uninitialized_sdk_timestamps_timeout_with_zero_writes() -> None:
    clock = _Clock()
    factory = _Factory()
    driver = puppet_driver.PiperPuppetDriver(
        _config(initialization_timeout_seconds=0.03),
        sdk_factory=factory,
        role_verifier=lambda _side, _can: None,
        clock=clock,
    )
    sdk = factory.instances[0]
    sdk.timestamps = dict.fromkeys(sdk.timestamps, 0.0)

    with pytest.raises(puppet_driver.PuppetDriverError, match="timestamp is not initialized"):
        driver.initialize(sleep=clock.advance)

    assert sdk.motion_calls == []
    assert sdk.joint_calls == []
    assert sdk.gripper_calls == []
    assert sdk.enable_calls == []
    driver.close()


def test_immutable_role_lock_is_acquired_before_sdk_factory_and_released_on_close() -> None:
    events = []

    class Lock:
        def __init__(self, side: str) -> None:
            events.append(("lock", side))

        def close(self) -> None:
            events.append(("unlock", "right"))

    factory = _Factory()

    def ordered_factory(**kwargs: Any) -> _Sdk:
        events.append(("sdk", kwargs["can_name"]))
        return factory(**kwargs)

    driver = puppet_driver.PiperPuppetDriver(
        _config(),
        sdk_factory=ordered_factory,
        role_lock_factory=Lock,
        role_verifier=lambda _side, _can: None,
    )
    assert events[:2] == [("lock", "right"), ("sdk", "can_puppet_right")]
    driver.close()
    assert events[-1] == ("unlock", "right")


def test_role_lock_failure_opens_no_sdk_or_can() -> None:
    factory = _Factory()

    def refuse(_side: str) -> Any:
        raise puppet_driver.PuppetDriverError("role lock held")

    with pytest.raises(puppet_driver.PuppetDriverError, match="role lock held"):
        puppet_driver.PiperPuppetDriver(
            _config(),
            sdk_factory=factory,
            role_lock_factory=refuse,
            role_verifier=lambda _side, _can: None,
        )
    assert factory.calls == []


def test_direct_driver_verifies_immutable_usb_serial_before_sdk_open(tmp_path: Path) -> None:
    sysfs = tmp_path / "sys" / "class" / "net"
    (sysfs / "can_puppet_right").mkdir(parents=True)
    calls = []

    def run(command: Sequence[str], **kwargs: Any) -> SimpleNamespace:
        calls.append((command, kwargs))
        return SimpleNamespace(
            returncode=0,
            stdout="ID_SERIAL_SHORT=wrong-adapter\n",
        )

    factory = _Factory()

    def verifier(side: str, can_name: str) -> None:
        puppet_driver.verify_can_role(side, can_name, sys_class_net=sysfs, run=run)

    with pytest.raises(puppet_driver.PuppetDriverError, match="expected immutable serial"):
        puppet_driver.PiperPuppetDriver(
            _config(),
            sdk_factory=factory,
            role_verifier=verifier,
        )

    assert factory.calls == []
    assert calls[0][0][:3] == ["udevadm", "info", "--query=property"]
    assert calls[0][1] == {"check": False, "capture_output": True, "text": True}


def test_cached_sdk_feedback_is_not_republished_and_fast_source_stale_faults() -> None:
    driver, sdk, clock, _snapshot = _initialized_driver()

    first = driver.step()
    assert first.feedback is not None
    writes_after_first = len(sdk.joint_calls)
    clock.advance(0.05)
    cached = driver.step()
    assert cached.feedback is None
    assert cached.health.healthy
    assert len(sdk.joint_calls) == writes_after_first + 1  # measured-pose hold repeats

    clock.advance(0.06)
    stale = driver.step()
    assert stale.feedback is None
    assert not stale.health.healthy
    assert "joint SDK feedback is stale" in stale.health.fault
    assert len(sdk.joint_calls) == writes_after_first + 1
    driver.close()


def test_slow_diagnostics_are_valid_but_stale_diagnostics_fail_closed() -> None:
    driver, sdk, clock, _snapshot = _initialized_driver()
    # Fast joint/gripper sources continue at 100 Hz.  The 10 Hz diagnostic
    # sources may remain cached for less than their independent 1 s timeout.
    for _ in range(20):
        clock.advance(0.01)
        sdk.advance(0.01, diagnostics=False)
        cycle = driver.step()
        assert cycle.health.healthy

    writes = len(sdk.joint_calls)
    clock.advance(0.81)
    sdk.advance(0.81, diagnostics=False)
    cycle = driver.step()
    assert not cycle.health.healthy
    assert "status SDK feedback is stale" in cycle.health.fault
    assert len(sdk.joint_calls) == writes
    driver.close()


def test_command_ack_follows_sdk_write_and_watchdog_holds_fresh_measured_pose() -> None:
    driver, sdk, clock, _snapshot = _initialized_driver()
    command = (0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.08)
    driver.receive_command(41, command)
    clock.advance(0.01)
    sdk.advance(0.01)

    applied = driver.step()

    assert applied.ack_sequence == 41
    assert applied.health.last_applied_sequence == 41
    assert sdk.joint_calls[-1] == tuple(round(value * puppet_driver.MILLI_DEGREES_PER_RADIAN) for value in command[:6])
    assert sdk.gripper_calls[-1][0] == 80_000

    # The command expires while real feedback remains fresh at a deliberately
    # different pose.  HOLD must latch that measured pose, not the old target.
    sdk.raw_joints = (7_000, 8_000, 9_000, 10_000, 11_000, 12_000)
    sdk.raw_gripper = 52_000
    clock.advance(0.11)
    sdk.advance(0.11)
    holding = driver.step()

    assert holding.ack_sequence is None
    assert holding.health.healthy
    assert holding.health.watchdog_holding
    assert sdk.joint_calls[-1] == sdk.raw_joints
    assert sdk.gripper_calls[-1][0] == 52_000
    driver.close()


def test_close_writes_one_fresh_measured_hold_before_disconnect() -> None:
    driver, sdk, clock, _snapshot = _initialized_driver()
    sdk.raw_joints = (1_000, -2_000, 3_000, -4_000, 5_000, -6_000)
    sdk.raw_gripper = 47_000
    clock.advance(0.01)
    sdk.advance(0.01)
    driver.step()
    writes_before_close = len(sdk.joint_calls)

    driver.close()

    assert len(sdk.joint_calls) == writes_before_close + 1
    assert sdk.joint_calls[-1] == sdk.raw_joints
    assert sdk.gripper_calls[-1][0] == 47_000
    assert sdk.disconnect_calls == 1


@pytest.mark.parametrize("unsafe", ["stale", "fault"])
def test_close_never_writes_hold_from_stale_or_faulted_feedback(unsafe: str) -> None:
    driver, sdk, clock, _snapshot = _initialized_driver()
    clock.advance(0.01)
    sdk.advance(0.01)
    driver.step()
    if unsafe == "stale":
        clock.advance(0.11)
    else:
        sdk.motor_foc[0] = _foc(enabled=True, fault=True)
        clock.advance(0.01)
        sdk.advance(0.01)
        assert not driver.step().health.healthy
    writes_before_close = len(sdk.joint_calls)

    driver.close()

    assert len(sdk.joint_calls) == writes_before_close
    assert sdk.disconnect_calls == 1


@pytest.mark.parametrize("failure", [("partial_enable",), ("driver_fault",)])
def test_runtime_partial_enable_or_fault_stops_all_writes(failure: str) -> None:
    driver, sdk, clock, _snapshot = _initialized_driver()
    if failure == "partial_enable":
        sdk.motor_foc[0] = _foc(enabled=False)
    else:
        sdk.motor_foc[0] = _foc(enabled=True, fault=True)
    clock.advance(0.01)
    sdk.advance(0.01)

    cycle = driver.step()

    assert not cycle.health.healthy
    assert sdk.motion_calls == []
    assert sdk.joint_calls == []
    assert sdk.gripper_calls == []
    assert sdk.enable_calls == []
    driver.close()


def test_duplicate_or_out_of_order_command_sequence_latches_fault() -> None:
    driver, _sdk, _clock, _snapshot = _initialized_driver()
    action = (0.0,) * 6 + (0.05,)
    driver.receive_command(9, action)
    driver.receive_command(9, action)  # byte-identical retry is idempotent
    assert driver.health().healthy
    with pytest.raises(puppet_driver.PuppetDriverError, match="strictly increase"):
        driver.receive_command(9, (0.0,) * 6 + (0.06,))
    assert not driver.health().healthy
    driver.close()


def test_new_command_session_requires_stale_measured_hold() -> None:
    driver, sdk, clock, _snapshot = _initialized_driver()
    action = (0.0,) * 6 + (0.05,)
    old_session = "tailrl_bridge_command:old"
    new_session = "tailrl_bridge_command:new"
    driver.receive_command(10, action, session_id=old_session)
    clock.advance(0.01)
    sdk.advance(0.01)
    assert driver.step().ack_sequence == 10

    with pytest.raises(puppet_driver.PuppetDriverError, match="old session is stale"):
        driver.receive_command(1, action, session_id=new_session)
    assert not driver.health().healthy
    driver.close()


def test_new_command_session_can_reset_sequence_after_watchdog_hold() -> None:
    driver, sdk, clock, _snapshot = _initialized_driver()
    action = (0.0,) * 6 + (0.05,)
    driver.receive_command(10, action, session_id="tailrl_bridge_command:old")
    clock.advance(0.01)
    sdk.advance(0.01)
    driver.step()
    clock.advance(0.11)
    sdk.advance(0.11)
    assert driver.step().health.watchdog_holding

    driver.receive_command(1, action, session_id="tailrl_bridge_command:new")
    clock.advance(0.01)
    sdk.advance(0.01)
    cycle = driver.step()
    assert cycle.ack_sequence == 1
    assert cycle.ack_session_id == "tailrl_bridge_command:new"
    driver.close()


class _Stamp:
    def __init__(self, value: float = 0.0) -> None:
        self.value = value

    def to_sec(self) -> float:
        return self.value


class _Header:
    def __init__(self) -> None:
        self.seq = 0
        self.stamp = _Stamp()
        self.frame_id = ""


class _JointState:
    def __init__(
        self,
        values: Optional[Sequence[float]] = None,
        sequence: int = 0,
        frame_id: str = "tailrl_bridge_command:test",
    ) -> None:
        self.header = _Header()
        self.header.seq = sequence
        self.header.frame_id = frame_id
        self.name = []
        self.position = [] if values is None else list(values)
        self.velocity = []
        self.effort = []


class _String:
    def __init__(self) -> None:
        self.data = ""


class _UInt64:
    def __init__(self) -> None:
        self.data = 0


class _Handle:
    def __init__(self) -> None:
        self.unregistered = False

    def unregister(self) -> None:
        self.unregistered = True


class _Publisher(_Handle):
    def __init__(self, topic: str) -> None:
        super().__init__()
        self.topic = topic
        self.messages = []

    def publish(self, message: Any) -> None:
        self.messages.append(message)


class _Subscriber(_Handle):
    def __init__(self, topic: str, callback: Any) -> None:
        super().__init__()
        self.topic = topic
        self.callback = callback


class _Ros:
    def __init__(self) -> None:
        self.core = SimpleNamespace(is_initialized=lambda: True)
        self.Time = SimpleNamespace(from_sec=lambda value: _Stamp(value))
        self.publishers: Dict[str, _Publisher] = {}
        self.subscribers: Dict[str, _Subscriber] = {}
        self.init_calls = []

    def init_node(self, *args: Any, **kwargs: Any) -> None:
        self.init_calls.append((args, kwargs))

    def Publisher(self, topic: str, _message_type: Any, **_kwargs: Any) -> _Publisher:  # noqa: N802
        publisher = _Publisher(topic)
        self.publishers[topic] = publisher
        return publisher

    def Subscriber(  # noqa: N802
        self,
        topic: str,
        _message_type: Any,
        callback: Any,
        **_kwargs: Any,
    ) -> _Subscriber:
        subscriber = _Subscriber(topic, callback)
        self.subscribers[topic] = subscriber
        return subscriber


def test_fake_ros_node_preserves_can_stamp_publishes_ack_and_cleans_up() -> None:
    clock = _Clock()
    factory = _Factory()
    ros = _Ros()
    bindings = puppet_driver.RosBindings(ros, _JointState, _String, _UInt64)
    config = _config()
    node = puppet_driver.RosPuppetDriverNode(
        config,
        bindings=bindings,
        sdk_factory=factory,
        role_verifier=lambda _side, _can: None,
        clock=clock,
    )
    sdk = factory.instances[0]

    def advance(seconds: float) -> None:
        clock.advance(seconds)
        sdk.advance(seconds)

    node.initialize(sleep=advance)
    command = (0.0,) * 6 + (0.04,)
    ros.subscribers[config.command_topic].callback(_JointState(command, sequence=123))
    clock.advance(0.01)
    sdk.advance(0.01)
    cycle = node.spin_once()

    assert cycle.ack_sequence == 123
    feedback_message = ros.publishers[config.feedback_topic].messages[-1]
    assert feedback_message.header.stamp.to_sec() == pytest.approx(sdk.timestamps["joint"])
    ack_payload = json.loads(ros.publishers[config.ack_topic].messages[-1].data)
    assert ack_payload["schema_version"] == puppet_driver.ACK_SCHEMA
    assert ack_payload["sequence"] == 123
    assert ack_payload["command_session_id"] == "tailrl_bridge_command:test"
    health_payload = json.loads(ros.publishers[config.health_topic].messages[-1].data)
    assert health_payload["schema_version"] == puppet_driver.HEALTH_SCHEMA
    assert health_payload["ack_semantics"].endswith("not_physical_settle")

    handles = [*ros.publishers.values(), *ros.subscribers.values()]
    node.close()
    node.close()
    assert all(handle.unregistered for handle in handles)
    assert sdk.disconnect_calls == 1


def test_duplicate_role_lock_fails_before_fixed_ros_node_registration() -> None:
    ros = _Ros()
    ros.core = SimpleNamespace(is_initialized=lambda: False)
    factory = _Factory()

    def refuse(_side: str) -> Any:
        raise puppet_driver.PuppetDriverError("role lock held")

    with pytest.raises(puppet_driver.PuppetDriverError, match="role lock held"):
        puppet_driver.RosPuppetDriverNode(
            _config(),
            bindings=puppet_driver.RosBindings(ros, _JointState, _String, _UInt64),
            sdk_factory=factory,
            role_lock_factory=refuse,
            role_verifier=lambda _side, _can: None,
        )

    assert ros.init_calls == []
    assert ros.publishers == {}
    assert ros.subscribers == {}
    assert factory.calls == []
