"""Pure-CPU contract tests for :mod:`piper_bridge.hardware`."""

from __future__ import annotations

# Keep this test file parseable by the robot's Python 3.8 interpreter too.
# UP038's suggested ``X | Y`` runtime unions also require Python 3.10.
# ruff: noqa: UP006, UP007, UP035, UP038
import ast
import math
from pathlib import Path
import struct
from types import SimpleNamespace
from typing import Any, Dict, Optional, Sequence

import pytest

from examples.aloha_real.piper_bridge import hardware
from examples.aloha_real.piper_bridge.core import ServoIntent


class _FakeClock:
    def __init__(self, value: float = 10.0) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


class _FakeStamp:
    def __init__(self, value: float = 0.0) -> None:
        self.value = value

    def to_sec(self) -> float:
        return self.value


class _FakeJointState:
    def __init__(self, position: Optional[Sequence[float]] = None, stamp: float = 0.0) -> None:
        self.header = SimpleNamespace(stamp=_FakeStamp(stamp))
        self.name = []
        self.position = [] if position is None else list(position)
        self.velocity = []
        self.effort = []


class _FakeHandle:
    def __init__(self) -> None:
        self.unregistered = False

    def unregister(self) -> None:
        self.unregistered = True


class _FakePublisher(_FakeHandle):
    def __init__(self, topic: str) -> None:
        super().__init__()
        self.topic = topic
        self.messages = []

    def publish(self, message: _FakeJointState) -> None:
        self.messages.append(message)


class _FakeSubscriber(_FakeHandle):
    def __init__(self, topic: str, callback: Any) -> None:
        super().__init__()
        self.topic = topic
        self.callback = callback


class _FakeRos:
    def __init__(self) -> None:
        self.node_name = "/tailrl_piper_bridge"
        self.core = SimpleNamespace(is_initialized=lambda: True)
        self.Time = SimpleNamespace(now=lambda: _FakeStamp(123.0))
        self.publishers: Dict[str, _FakePublisher] = {}
        self.subscribers: Dict[str, _FakeSubscriber] = {}
        self.graph: Dict[str, Sequence[str]] = {}
        self.graph_subscribers: Dict[str, Sequence[str]] = {
            "/master/joint_left": ("/piper_slave_left",),
            "/master/joint_right": ("/piper_slave_right",),
        }
        self.init_calls = []

    def init_node(self, *args: Any, **kwargs: Any) -> None:
        self.init_calls.append((args, kwargs))

    def Publisher(self, topic: str, _message_type: Any, **kwargs: Any) -> _FakePublisher:  # noqa: N802
        assert kwargs == {"queue_size": 1}
        publisher = _FakePublisher(topic)
        self.publishers[topic] = publisher
        return publisher

    def Subscriber(  # noqa: N802
        self,
        topic: str,
        _message_type: Any,
        callback: Any,
        **kwargs: Any,
    ) -> _FakeSubscriber:
        assert kwargs == {"queue_size": 1, "tcp_nodelay": True}
        subscriber = _FakeSubscriber(topic, callback)
        self.subscribers[topic] = subscriber
        return subscriber

    def get_name(self) -> str:
        return self.node_name

    def emit(self, topic: str, values: Sequence[float], stamp: float = 0.0) -> None:
        self.subscribers[topic].callback(_FakeJointState(values, stamp))


def _ros_bindings(ros: _FakeRos) -> hardware.RosBindings:
    return hardware.RosBindings(
        api=ros,
        joint_state_type=_FakeJointState,
        topic_publishers=lambda: dict(ros.graph),
        topic_subscribers=lambda: dict(ros.graph_subscribers),
    )


def _fake_foc(**overrides: bool) -> SimpleNamespace:
    values = {
        "voltage_too_low": False,
        "motor_overheating": False,
        "driver_overcurrent": False,
        "driver_overheating": False,
        "collision_status": False,
        "sensor_status": False,
        "driver_error_status": False,
        "driver_enable_status": True,
        "stall_status": False,
        "homing_status": True,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class _FakeSdk:
    def __init__(self, can_name: str, can_auto_init: bool) -> None:  # noqa: FBT001
        self.constructor_args = (can_name, can_auto_init)
        self.source_timestamp = 1.0
        self.rate_hz = 100.0
        self.raw_joints = (1000, -2000, 3000, -4000, 5000, -6000)
        self.raw_gripper = 110_040
        self.ctrl_mode = 1
        self.teach_status = 0
        self.arm_status_code = 0
        self.err_code = 0
        self.motor_foc = [_fake_foc() for _ in range(6)]
        self.gripper_foc = _fake_foc()
        self.connect_calls = []
        self.disconnect_calls = 0
        self.motion_calls = []
        self.joint_calls = []
        self.gripper_calls = []
        self.enable_calls = []
        self.call_log = []

    def ConnectPort(self, **kwargs: Any) -> None:  # noqa: N802
        self.connect_calls.append(kwargs)

    def DisconnectPort(self) -> None:  # noqa: N802
        self.disconnect_calls += 1

    def GetArmJointMsgs(self) -> SimpleNamespace:  # noqa: N802
        state = SimpleNamespace(**{f"joint_{i + 1}": value for i, value in enumerate(self.raw_joints)})
        return SimpleNamespace(time_stamp=self.source_timestamp, Hz=self.rate_hz, joint_state=state)

    def GetArmGripperMsgs(self) -> SimpleNamespace:  # noqa: N802
        state = SimpleNamespace(grippers_angle=self.raw_gripper, foc_status=self.gripper_foc)
        return SimpleNamespace(time_stamp=self.source_timestamp, Hz=self.rate_hz, gripper_state=state)

    def GetArmStatus(self) -> SimpleNamespace:  # noqa: N802
        state = SimpleNamespace(
            ctrl_mode=self.ctrl_mode,
            teach_status=self.teach_status,
            arm_status=self.arm_status_code,
            err_code=self.err_code,
        )
        return SimpleNamespace(time_stamp=self.source_timestamp, Hz=self.rate_hz, arm_status=state)

    def GetArmLowSpdInfoMsgs(self) -> SimpleNamespace:  # noqa: N802
        motors = {f"motor_{index + 1}": SimpleNamespace(foc_status=foc) for index, foc in enumerate(self.motor_foc)}
        return SimpleNamespace(time_stamp=self.source_timestamp, Hz=self.rate_hz, **motors)

    def MotionCtrl_2(self, *args: int) -> None:  # noqa: N802
        self.motion_calls.append(args)
        self.call_log.append(("motion", args))

    def JointCtrl(self, *args: int) -> None:  # noqa: N802
        self.joint_calls.append(args)
        self.call_log.append(("joint", args))

    def GripperCtrl(self, *args: int) -> None:  # noqa: N802
        self.gripper_calls.append(args)
        self.call_log.append(("gripper", args))

    def EnableArm(self, *args: int) -> None:  # noqa: N802
        self.enable_calls.append(args)
        self.call_log.append(("enable", args))

    def advance_source(self, seconds: float = 0.01) -> None:
        self.source_timestamp += seconds


class _FakeSdkFactory:
    def __init__(self) -> None:
        self.calls = []
        self.instances = []

    def __call__(self, **kwargs: Any) -> _FakeSdk:
        self.calls.append(dict(kwargs))
        sdk = _FakeSdk(**kwargs)
        self.instances.append(sdk)
        return sdk


def _config(**overrides: Any) -> hardware.HardwareConfig:
    values = {
        "active_sides": ("right",),
        "master_can_names": {"right": "can_master_right"},
    }
    values.update(overrides)
    return hardware.HardwareConfig(**values)


def _action() -> tuple:
    return (
        0.10,
        -0.20,
        0.30,
        -0.40,
        0.50,
        -0.60,
        0.061,
        -0.70,
        0.80,
        -0.90,
        1.00,
        -1.10,
        1.20,
        0.072,
    )


def _arm_feedback(side: str) -> tuple:
    if side == "left":
        return (0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.04)
    return (-0.01, -0.02, -0.03, -0.04, -0.05, -0.06, 0.05)


def _make_ready_backend() -> tuple:
    clock = _FakeClock()
    ros = _FakeRos()
    factory = _FakeSdkFactory()
    config = _config()
    backend = hardware.HardwareBackend(
        config,
        sdk_factory=factory,
        ros_bindings=_ros_bindings(ros),
        clock=clock,
    )
    sdk = factory.instances[0]

    # Two locally received puppet samples establish an observed >60 Hz rate.
    for side in hardware.SIDE_ORDER:
        ros.emit(config.topic("puppet_feedback", side), _arm_feedback(side), stamp=100.0)
    backend.refresh()
    clock.advance(0.01)
    sdk.advance_source()
    for side in hardware.SIDE_ORDER:
        ros.emit(config.topic("puppet_feedback", side), _arm_feedback(side), stamp=100.01)

    # A policy target is usable only after one new sample from each side.
    ros.emit(config.policy_target_left, _action()[:7], stamp=200.0)
    clock.advance(0.001)
    ros.emit(config.policy_target_right, _action()[7:], stamp=200.001)
    snapshot = backend.refresh()
    assert snapshot.policy_action == _action()

    def advance_initialization(seconds: float) -> None:
        clock.advance(seconds)
        sdk.advance_source(seconds)
        sdk.ctrl_mode = 1

    backend.initialize_policy_masters(0.2, poll_interval_seconds=0.01, sleep=advance_initialization)
    sdk.motion_calls.clear()
    sdk.joint_calls.clear()
    sdk.enable_calls.clear()
    sdk.gripper_calls.clear()
    sdk.call_log.clear()
    return backend, clock, ros, factory, sdk, config, snapshot


def test_source_parses_as_python_38_and_import_needs_no_ros_or_sdk() -> None:
    source_path = Path(hardware.__file__)
    ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path), feature_version=(3, 8))


def test_units_and_strict_left_first_action_contract() -> None:
    radians = (0.0, math.pi / 2, -math.pi / 2, math.pi, -math.pi, 0.123)
    raw = hardware.radians_to_millidegrees(radians)
    assert raw[:5] == (0, 90_000, -90_000, 180_000, -180_000)
    assert hardware.millidegrees_to_radians(raw) == pytest.approx(radians, abs=1e-5)
    assert hardware.metres_to_micrometres(0.1) == 100_000
    assert hardware.micrometres_to_metres(110_040) == pytest.approx(0.11004)
    assert hardware.validate_action14(_action()) == _action()
    with pytest.raises(ValueError, match="shape"):
        hardware.validate_action14(_action()[:13])
    with pytest.raises(ValueError, match="finite"):
        hardware.validate_action14(_action()[:3] + (math.nan,) + _action()[4:])
    with pytest.raises(ValueError, match="0.1"):
        hardware.validate_action14(_action()[:6] + (0.11004,) + _action()[7:])


def test_float32_point_one_is_canonicalized_across_ros_and_sdk_boundaries() -> None:
    float32_point_one = struct.unpack("f", struct.pack("f", 0.1))[0]
    assert float32_point_one > 0.1
    action = list(_action())
    action[6] = float32_point_one
    action[13] = float32_point_one

    canonical = hardware.validate_action14(action)

    assert canonical[6] == 0.1
    assert canonical[13] == 0.1
    assert hardware.metres_to_micrometres(float32_point_one) == 100_000
    with pytest.raises(ValueError, match="0.1"):
        hardware.validate_action14(action[:13] + [0.1001])

    clock = _FakeClock()
    ros = _FakeRos()
    config = _config()
    io = hardware.RosPuppetIO(config, bindings=_ros_bindings(ros), clock=clock)
    ros.emit(config.policy_target_left, action[:7], stamp=1.0)
    ros.emit(config.policy_target_right, action[7:], stamp=1.0)
    snapshot = io.snapshot()
    assert snapshot.policy_action is not None
    assert snapshot.policy_action[6] == 0.1
    assert snapshot.policy_action[13] == 0.1
    io.close()


def test_master_uses_safe_sdk_construction_and_real_receipt_freshness() -> None:
    clock = _FakeClock()
    factory = _FakeSdkFactory()
    master = hardware.PiperMasterArm(
        "right",
        "can_master_right",
        80,
        sdk_factory=factory,
        clock=clock,
    )
    sdk = factory.instances[0]

    first = master.read_feedback()
    assert first is not None
    assert factory.calls == [{"can_name": "can_master_right", "can_auto_init": False}]
    assert sdk.connect_calls == [{"piper_init": False}]
    assert first.feedback.joints_rad == pytest.approx(tuple(value * math.pi / 180_000.0 for value in sdk.raw_joints))
    assert first.feedback.gripper_m == pytest.approx(0.11004)
    assert first.feedback.timestamp == 10.0
    assert first.diagnostics.motor_enabled == (True,) * 6

    # Polling unchanged SDK cache objects cannot refresh the local receipt.
    clock.advance(0.2)
    unchanged = master.read_feedback()
    assert unchanged is not None
    assert unchanged.feedback.timestamp == 10.0
    sdk.advance_source()
    changed = master.read_feedback()
    assert changed is not None
    assert changed.feedback.timestamp == pytest.approx(10.2)
    master.close()
    assert sdk.motion_calls[-1] == (0x00, 0x01, 80, 0x00)
    assert sdk.disconnect_calls == 1


def test_master_reports_enable_arm_and_driver_errors() -> None:
    clock = _FakeClock()
    factory = _FakeSdkFactory()
    master = hardware.PiperMasterArm("right", "can1", 100, sdk_factory=factory, clock=clock)
    sdk = factory.instances[0]
    sdk.motor_foc[0] = _fake_foc(driver_enable_status=False, driver_error_status=True)
    sdk.err_code = 0x0002

    sample = master.read_feedback()

    assert sample is not None
    assert sample.diagnostics.motor_enabled[0] is False
    assert sample.diagnostics.err_code == 0x0002
    assert "driver_error_status" in sample.diagnostics.fault
    assert "err_code=0x0002" in sample.diagnostics.fault
    assert sample.feedback.healthy is False
    master.close()


def test_initialize_policy_control_latches_before_enable_and_never_commands_gripper() -> None:
    clock = _FakeClock()
    factory = _FakeSdkFactory()
    master = hardware.PiperMasterArm("right", "can1", 80, sdk_factory=factory, clock=clock)
    sdk = factory.instances[0]
    sdk.motor_foc = [_fake_foc(driver_enable_status=False) for _ in range(6)]

    def advance_feedback(seconds: float) -> None:
        clock.advance(seconds)
        sdk.advance_source(seconds)
        sdk.ctrl_mode = 1
        if sdk.enable_calls:
            sdk.motor_foc = [_fake_foc(driver_enable_status=True) for _ in range(6)]

    sample = master.initialize_policy_control(0.2, poll_interval_seconds=0.01, sleep=advance_feedback)

    expected_joints = hardware.radians_to_millidegrees(sample.feedback.joints_rad)
    assert sdk.call_log[:5] == [
        ("motion", (0x01, 0x01, 80, 0x00)),
        ("joint", expected_joints),
        ("enable", (7,)),
        ("motion", (0x01, 0x01, 80, 0x00)),
        ("joint", expected_joints),
    ]
    assert sdk.gripper_calls == []
    master.close()


def test_initialize_policy_control_rejects_partial_enable_and_nonzero_arm_status() -> None:
    for partial, arm_status, message in (
        (True, 0x00, "partially enabled"),
        (False, 0x0B, "arm_status=0x0B"),
    ):
        clock = _FakeClock()
        factory = _FakeSdkFactory()
        master = hardware.PiperMasterArm("right", "can1", 100, sdk_factory=factory, clock=clock)
        sdk = factory.instances[0]
        if partial:
            sdk.motor_foc[0] = _fake_foc(driver_enable_status=False)
        sdk.arm_status_code = arm_status

        with pytest.raises(hardware.HardwareIOError, match=message):
            master.initialize_policy_control(
                0.1,
                sleep=lambda seconds, current_clock=clock: current_clock.advance(seconds),
            )

        assert sdk.enable_calls == []
        assert sdk.motion_calls == []
        assert sdk.joint_calls == []
        assert sdk.gripper_calls == []
        master.close()


def test_initialize_policy_control_rejects_active_teach_without_any_control_call() -> None:
    clock = _FakeClock()
    factory = _FakeSdkFactory()
    master = hardware.PiperMasterArm("right", "can1", 100, sdk_factory=factory, clock=clock)
    sdk = factory.instances[0]
    sdk.ctrl_mode = 2
    sdk.teach_status = 1

    with pytest.raises(hardware.HardwareIOError, match="physical gravity-compensation/teach button"):
        master.initialize_policy_control(
            0.1,
            sleep=lambda seconds: clock.advance(seconds),
        )

    assert sdk.motion_calls == []
    assert sdk.joint_calls == []
    assert sdk.enable_calls == []
    assert sdk.gripper_calls == []
    master.close()


def test_initialize_policy_control_waits_for_sdk_rate_warmup_and_allows_exited_teach() -> None:
    clock = _FakeClock()
    factory = _FakeSdkFactory()
    master = hardware.PiperMasterArm("right", "can1", 100, sdk_factory=factory, clock=clock)
    sdk = factory.instances[0]
    sdk.rate_hz = 0.0
    sdk.ctrl_mode = 2
    sdk.teach_status = 2

    def advance_feedback(seconds: float) -> None:
        clock.advance(seconds)
        sdk.advance_source(seconds)
        sdk.rate_hz = 100.0
        if sdk.joint_calls:
            sdk.ctrl_mode = 1

    sample = master.initialize_policy_control(0.2, poll_interval_seconds=0.01, sleep=advance_feedback)

    assert sample.feedback.feedback_rate_hz == 100.0
    assert sdk.joint_calls != []
    assert sdk.enable_calls == []
    assert sdk.gripper_calls == []
    master.close()


def test_initialize_policy_control_times_out_on_permanent_low_rate_without_control_call() -> None:
    clock = _FakeClock()
    factory = _FakeSdkFactory()
    master = hardware.PiperMasterArm("right", "can1", 100, sdk_factory=factory, clock=clock)
    sdk = factory.instances[0]
    sdk.rate_hz = 0.0

    def advance_low_rate_feedback(seconds: float) -> None:
        clock.advance(seconds)
        sdk.advance_source(seconds)

    with pytest.raises(hardware.HardwareIOError, match="feedback rate did not become > 60.0 Hz"):
        master.initialize_policy_control(0.05, poll_interval_seconds=0.01, sleep=advance_low_rate_feedback)

    assert sdk.motion_calls == []
    assert sdk.joint_calls == []
    assert sdk.enable_calls == []
    assert sdk.gripper_calls == []
    master.close()


def test_initialize_policy_control_times_out_on_cached_snapshot_without_control_call() -> None:
    clock = _FakeClock()
    factory = _FakeSdkFactory()
    master = hardware.PiperMasterArm("right", "can1", 100, sdk_factory=factory, clock=clock)
    sdk = factory.instances[0]

    with pytest.raises(hardware.HardwareIOError, match="did not update after the initial SDK snapshot"):
        master.initialize_policy_control(
            0.05,
            poll_interval_seconds=0.01,
            sleep=lambda seconds: clock.advance(seconds),
        )

    assert sdk.motion_calls == []
    assert sdk.joint_calls == []
    assert sdk.enable_calls == []
    assert sdk.gripper_calls == []
    master.close()


def test_backend_policy_master_initialization_is_explicit_not_constructor_side_effect() -> None:
    clock = _FakeClock()
    ros = _FakeRos()
    factory = _FakeSdkFactory()
    backend = hardware.HardwareBackend(
        _config(),
        sdk_factory=factory,
        ros_bindings=_ros_bindings(ros),
        clock=clock,
    )
    sdk = factory.instances[0]
    assert sdk.motion_calls == []
    assert sdk.enable_calls == []

    def advance_feedback(seconds: float) -> None:
        clock.advance(seconds)
        sdk.advance_source(seconds)
        sdk.ctrl_mode = 1

    backend.initialize_policy_masters(0.2, poll_interval_seconds=0.01, sleep=advance_feedback)

    assert sdk.motion_calls == [(0x01, 0x01, 100, 0x00)]
    assert len(sdk.joint_calls) == 1
    assert sdk.enable_calls == []
    assert sdk.gripper_calls == []
    backend.close()


def test_policy_apply_refuses_backend_that_was_not_explicitly_initialized() -> None:
    clock = _FakeClock()
    ros = _FakeRos()
    factory = _FakeSdkFactory()
    backend = hardware.HardwareBackend(
        _config(),
        sdk_factory=factory,
        ros_bindings=_ros_bindings(ros),
        clock=clock,
    )
    sdk = factory.instances[0]

    with pytest.raises(hardware.HardwareIOError, match="not explicitly initialized"):
        backend.apply(ServoIntent(action=_action(), source="policy", timestamp=clock()))

    assert sdk.joint_calls == []
    assert sdk.gripper_calls == []
    assert sdk.motion_calls == [(0x00, 0x01, 100, 0x00)]
    backend.close()


def test_policy_pair_requires_both_new_and_bounded_receipt_and_header_skew() -> None:
    clock = _FakeClock()
    ros = _FakeRos()
    config = _config()
    io = hardware.RosPuppetIO(config, bindings=_ros_bindings(ros), clock=clock)

    ros.emit(config.policy_target_left, _action()[:7], stamp=1.0)
    clock.advance(0.04)
    ros.emit(config.policy_target_right, _action()[7:], stamp=1.04)
    assert io.snapshot().policy_action is None

    # Refreshing the lagging side makes both as-yet-unconsumed samples coherent.
    ros.emit(config.policy_target_left, _action()[:7], stamp=1.04)
    paired = io.snapshot()
    assert paired.policy_action == _action()
    assert paired.policy_action_timestamp == pytest.approx(10.04)

    clock.advance(0.01)
    ros.emit(config.policy_target_left, _action()[:7], stamp=1.05)
    assert io.snapshot().policy_action is None
    ros.emit(config.policy_target_right, _action()[7:], stamp=1.05)
    assert io.snapshot().policy_action == _action()
    io.close()


def test_apply_is_left_first_repeats_ros_and_only_moves_active_master_joints() -> None:
    backend, _clock, ros, _factory, sdk, config, _snapshot = _make_ready_backend()
    intent = ServoIntent(action=_action(), source="policy", timestamp=10.011)

    backend.apply(intent)
    backend.apply(intent)

    left_messages = ros.publishers[config.puppet_command_left].messages
    right_messages = ros.publishers[config.puppet_command_right].messages
    assert len(left_messages) == 2
    assert len(right_messages) == 2
    assert tuple(left_messages[0].position) == _action()[:7]
    assert tuple(right_messages[0].position) == _action()[7:]
    assert sdk.motion_calls == [(0x01, 0x01, 100, 0x00)] * 2
    assert sdk.joint_calls == [hardware.radians_to_millidegrees(_action()[7:13])] * 2
    assert sdk.gripper_calls == []
    backend.close()


def test_standby_exact_command_blocks_jointctrl_but_hold_still_reaches_puppet() -> None:
    backend, _clock, ros, _factory, sdk, config, _snapshot = _make_ready_backend()

    backend.standby(("right",))
    backend.apply(ServoIntent(action=_action(), source="hold", timestamp=10.011))

    assert sdk.motion_calls == [(0x00, 0x01, 100, 0x00)]
    assert sdk.joint_calls == []
    assert len(ros.publishers[config.puppet_command_left].messages) == 1
    assert len(ros.publishers[config.puppet_command_right].messages) == 1
    with pytest.raises(hardware.HardwareIOError, match="standby"):
        backend.apply(ServoIntent(action=_action(), source="policy", timestamp=10.011))
    assert sdk.joint_calls == []
    backend.close()


def test_competing_legacy_publisher_faults_closed_before_publish() -> None:
    backend, _clock, ros, _factory, sdk, config, _snapshot = _make_ready_backend()
    ros.graph[config.puppet_command_right] = (ros.node_name, "/someone_else")

    with pytest.raises(hardware.HardwareIOError, match="competing publishers"):
        backend.apply(ServoIntent(action=_action(), source="policy", timestamp=10.011))

    assert sdk.motion_calls[-1] == (0x00, 0x01, 100, 0x00)
    assert sdk.joint_calls == []
    assert ros.publishers[config.puppet_command_left].messages == []
    assert "competing publishers" in backend.last_fault
    backend.close()


def test_self_published_feedback_topic_is_rejected_as_loop() -> None:
    backend, _clock, ros, _factory, sdk, config, _snapshot = _make_ready_backend()
    ros.graph[config.puppet_feedback_right] = (ros.node_name,)

    with pytest.raises(hardware.HardwareIOError, match="publisher loop"):
        backend.apply(ServoIntent(action=_action(), source="human", timestamp=10.011))

    assert sdk.motion_calls[-1] == (0x00, 0x01, 100, 0x00)
    backend.close()


@pytest.mark.parametrize(
    "subscriber_nodes",
    [(), ("/piper_slave_right", "/start_ms_piper_right")],
)
def test_legacy_command_requires_exactly_one_ordinary_slave_subscriber(subscriber_nodes: tuple) -> None:
    backend, _clock, ros, _factory, sdk, config, _snapshot = _make_ready_backend()
    ros.graph_subscribers[config.puppet_command_right] = subscriber_nodes

    with pytest.raises(hardware.HardwareIOError, match="exactly one ordinary") as error:
        backend.apply(ServoIntent(action=_action(), source="human", timestamp=10.011))

    assert "start_ms_piper.launch" in str(error.value)
    assert "0xAD" in str(error.value)
    if subscriber_nodes:
        assert "/start_ms_piper_right" in str(error.value)
    assert sdk.motion_calls[-1] == (0x00, 0x01, 100, 0x00)
    backend.close()


def test_single_ms_subscriber_is_rejected_by_configurable_node_prefix() -> None:
    backend, _clock, ros, _factory, sdk, config, _snapshot = _make_ready_backend()
    ros.graph_subscribers[config.puppet_command_right] = ("/piper_right_314159",)

    with pytest.raises(hardware.HardwareIOError, match="does not match") as error:
        backend.apply(ServoIntent(action=_action(), source="human", timestamp=10.011))

    assert "/piper_right_314159" in str(error.value)
    assert "piper_slave_right" in str(error.value)
    assert "0xAD" in str(error.value)
    assert sdk.motion_calls[-1] == (0x00, 0x01, 100, 0x00)
    backend.close()


def test_stale_real_receipts_fail_closed_and_publish_nothing() -> None:
    backend, clock, ros, _factory, sdk, config, _snapshot = _make_ready_backend()
    clock.advance(0.11)

    with pytest.raises(hardware.HardwareIOError, match="stale"):
        backend.apply(ServoIntent(action=_action(), source="human", timestamp=clock()))

    assert sdk.motion_calls[-1] == (0x00, 0x01, 100, 0x00)
    assert sdk.joint_calls == []
    assert ros.publishers[config.puppet_command_left].messages == []
    assert ros.publishers[config.puppet_command_right].messages == []
    backend.close()


def test_fail_closed_intent_and_close_are_idempotent() -> None:
    backend, _clock, ros, _factory, sdk, _config_value, _snapshot = _make_ready_backend()
    handles = tuple(ros.subscribers.values()) + tuple(ros.publishers.values())
    intent = ServoIntent(action=_action(), source="fail_closed", timestamp=10.011, fail_closed=True)

    backend.apply(intent)
    backend.fail_closed("again")
    backend.close()
    backend.close()

    assert sdk.motion_calls == [(0x00, 0x01, 100, 0x00)]
    assert sdk.joint_calls == []
    assert sdk.gripper_calls == []
    assert sdk.disconnect_calls == 1
    assert all(handle.unregistered for handle in handles)


def test_invalid_action_faults_closed_before_any_ros_or_joint_command() -> None:
    backend, _clock, ros, _factory, sdk, config, _snapshot = _make_ready_backend()
    bad = ServoIntent(action=tuple([0.0] * 13), source="policy", timestamp=10.011)

    with pytest.raises(hardware.HardwareIOError, match="shape"):
        backend.apply(bad)

    assert sdk.joint_calls == []
    assert sdk.motion_calls == [(0x00, 0x01, 100, 0x00)]
    assert ros.publishers[config.puppet_command_left].messages == []
    assert ros.publishers[config.puppet_command_right].messages == []
    backend.close()


def test_topics_must_be_distinct_and_active_side_needs_can_name() -> None:
    with pytest.raises(ValueError, match="CAN name"):
        hardware.HardwareConfig(active_sides=("right",), master_can_names={})
    with pytest.raises(ValueError, match="distinct"):
        _config(policy_target_right="/master/joint_right")
