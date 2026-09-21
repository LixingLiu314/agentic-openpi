from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from examples.aloha_real import piper_real_env


class _FakeImage:
    def __init__(self, value: int, stamp=None) -> None:
        self.array = np.full((2, 3, 3), value, dtype=np.uint8)
        self.header = SimpleNamespace(stamp=stamp)


class _FakeJointState:
    def __init__(self, position=None, velocity=None) -> None:
        self.header = SimpleNamespace(stamp=None)
        self.name = []
        self.position = [] if position is None else list(position)
        self.velocity = [] if velocity is None else list(velocity)
        self.effort = []


class _FakeBridge:
    def imgmsg_to_cv2(self, message: _FakeImage, encoding: str) -> np.ndarray:
        assert encoding == "rgb8"
        return message.array.copy()


class _FakeHandle:
    def __init__(self) -> None:
        self.unregistered = False

    def unregister(self) -> None:
        self.unregistered = True


class _FakePublisher(_FakeHandle):
    def __init__(self) -> None:
        super().__init__()
        self.messages = []

    def publish(self, message: _FakeJointState) -> None:
        self.messages.append(message)


class _FakeRos:
    class Time:
        @staticmethod
        def now() -> float:
            return 123.0

    class _Core:
        @staticmethod
        def is_initialized() -> bool:
            return True

    def __init__(self) -> None:
        self.core = self._Core()
        self.publishers: dict[str, _FakePublisher] = {}
        left = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.04]
        right = [-0.7, 0.8, -0.9, 1.0, -1.1, 1.2, 0.07]
        self.messages = {
            "/camera_f/color/image_raw": _FakeImage(1),
            "/camera_l/color/image_raw": _FakeImage(2),
            "/camera_r/color/image_raw": _FakeImage(3),
            "/puppet/joint_left": _FakeJointState(left, [0.0] * 7),
            "/puppet/joint_right": _FakeJointState(right, [0.0] * 7),
        }

    def init_node(self, *args, **kwargs) -> None:
        del args, kwargs

    def Subscriber(self, topic, message_type, callback, **kwargs):  # noqa: N802
        del message_type, kwargs
        handle = _FakeHandle()
        callback(self.messages[topic])
        return handle

    def Publisher(self, topic, message_type, **kwargs):  # noqa: N802
        del message_type, kwargs
        publisher = _FakePublisher()
        self.publishers[topic] = publisher
        return publisher

    def is_shutdown(self) -> bool:
        return False

    def loginfo(self, *args) -> None:
        del args

    def logdebug(self, *args) -> None:
        del args


def _make_env(*, dry_run: bool = False, monotonic=None, **kwargs):
    ros = _FakeRos()
    bindings = piper_real_env._RosBindings(  # noqa: SLF001 - explicit pure-CPU dependency injection
        api=ros,
        bridge_factory=_FakeBridge,
        image_type=_FakeImage,
        joint_state_type=_FakeJointState,
    )
    environment = piper_real_env.PiperRealEnv(
        init_node=False,
        dry_run=dry_run,
        topic_wait_timeout=0.0,
        _ros_bindings=bindings,
        **({} if monotonic is None else {"_monotonic": monotonic}),
        **kwargs,
    )
    return environment, ros


def _valid_action() -> np.ndarray:
    return np.array(
        [
            0.11,
            -0.12,
            0.13,
            -0.14,
            0.15,
            -0.16,
            0.061,
            -0.21,
            0.22,
            -0.23,
            0.24,
            -0.25,
            0.26,
            0.072,
        ],
        dtype=np.float64,
    )


def test_contract_constants_document_physical_gripper_boundary() -> None:
    assert piper_real_env.DEFAULT_GRIPPER_OPEN == 0.1
    assert piper_real_env.DEFAULT_GRIPPER_CLOSE == 0.0
    assert piper_real_env.PIPER_GRIPPER_MAX_M == 0.1
    assert piper_real_env.LEGACY_DATA_GRIPPER_MAX_M == 0.112
    assert piper_real_env.DEFAULT_RESET_POSITION == [0.0, -1.5, 1.5, 0.0, 0.0, 0.0]


def test_build_state14_is_left_first_and_preserves_rad_and_metre_values() -> None:
    left = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.061]
    right = [-0.1, -0.2, -0.3, -0.4, -0.5, -0.6, 0.072]

    state = piper_real_env.PiperRealEnv._build_state14(left, right)  # noqa: SLF001 - contract unit test

    np.testing.assert_allclose(state, np.array(left + right, dtype=np.float32))


def test_feedback_preserves_measured_gripper_above_command_clamp() -> None:
    left = [0.0] * 6 + [0.11004]
    right = [0.0] * 6 + [0.12]

    state = piper_real_env.PiperRealEnv._build_state14(left, right)  # noqa: SLF001

    assert state[6] == pytest.approx(0.11004)
    assert state[13] == pytest.approx(0.12)
    with pytest.raises(ValueError, match="feedback"):
        piper_real_env.PiperRealEnv._build_state14([0.0] * 6 + [0.12001], right)  # noqa: SLF001


def test_step_publishes_exact_left_first_seven_dimensional_commands() -> None:
    environment, ros = _make_env()
    action = _valid_action()

    timestep = environment.step(action)

    left_messages = ros.publishers["/master/joint_left"].messages
    right_messages = ros.publishers["/master/joint_right"].messages
    assert len(left_messages) == 1
    assert len(right_messages) == 1
    np.testing.assert_allclose(left_messages[0].position, action[:7], rtol=0, atol=1e-7)
    np.testing.assert_allclose(right_messages[0].position, action[7:], rtol=0, atol=1e-7)
    assert left_messages[0].name == [f"joint{i}" for i in range(7)]
    assert right_messages[0].name == [f"joint{i}" for i in range(7)]
    assert left_messages[0].header.stamp == 123.0
    assert timestep.step_type == piper_real_env.dm_env.StepType.MID


def test_float32_point_one_is_canonicalized_before_ros_publish() -> None:
    environment, ros = _make_env()
    action = _valid_action().astype(np.float32)
    action[[6, 13]] = np.float32(0.1)
    assert float(action[6]) > 0.1

    canonical = piper_real_env.validate_action14(action)
    environment.step(action)

    assert canonical.dtype == np.float64
    assert canonical[6] == 0.1
    assert canonical[13] == 0.1
    assert ros.publishers["/master/joint_left"].messages[0].position[6] == 0.1
    assert ros.publishers["/master/joint_right"].messages[0].position[6] == 0.1


def test_float32_tolerance_does_not_admit_a_real_overrange_command() -> None:
    action = _valid_action()
    action[13] = 0.1001

    with pytest.raises(ValueError, match="metres"):
        piper_real_env.validate_action14(action)


@pytest.mark.parametrize(
    ("bad_action", "message"),
    [
        (np.zeros(13), "shape"),
        (np.zeros(15), "shape"),
        (np.zeros((1, 14)), "shape"),
        (np.array([0.0] * 5 + [np.nan] + [0.0] * 8), "finite"),
        (np.array([0.0] * 12 + [np.inf, 0.0]), "finite"),
        (np.array([2 * np.pi + 0.01] + [0.0] * 13), "radians"),
        (np.array([0.0] * 6 + [-0.001] + [0.0] * 7), "metres"),
        (np.array([0.0] * 13 + [0.10001]), "metres"),
        (np.array([0.0] * 6 + [0.11004] + [0.0] * 7), "metres"),
    ],
)
def test_step_rejects_invalid_action_before_any_publish(bad_action, message: str) -> None:
    environment, ros = _make_env()

    with pytest.raises(ValueError, match=message):
        environment.step(bad_action)

    assert ros.publishers["/master/joint_left"].messages == []
    assert ros.publishers["/master/joint_right"].messages == []


def test_dry_run_still_validates_but_never_publishes() -> None:
    environment, ros = _make_env(dry_run=True)

    environment.step(_valid_action())
    environment.reset()
    with pytest.raises(ValueError, match="shape"):
        environment.step(np.zeros(12))

    assert ros.publishers["/master/joint_left"].messages == []
    assert ros.publishers["/master/joint_right"].messages == []


def test_reset_position_is_explicit_six_joint_radian_vector() -> None:
    with pytest.raises(ValueError, match="shape"):
        _make_env(reset_position=[0.0] * 7)
    with pytest.raises(ValueError, match="radians"):
        _make_env(reset_position=[0.0, 0.0, 0.0, 0.0, 0.0, 90.0])


def test_close_is_idempotent_with_fake_ros() -> None:
    environment, ros = _make_env()
    subscribers = list(environment._subscribers)  # noqa: SLF001 - verify owned resources are released
    publishers = list(ros.publishers.values())

    environment.close()
    environment.close()

    assert all(handle.unregistered for handle in subscribers)
    assert all(handle.unregistered for handle in publishers)


def test_observation_exposes_monotonic_latest_sample_bundle_timing() -> None:
    ticks = iter([10.00, 10.01, 10.02, 10.03, 10.04, 10.10])
    environment, _ = _make_env(monotonic=lambda: next(ticks))

    observation = environment.get_observation()

    timing = observation["capture_timing"]
    assert timing["schema_version"] == "piper_capture_timing_v1"
    assert timing["bundle_semantics"] == "latest_sample_bundle_not_hardware_synchronized"
    assert timing["snapshot_monotonic_seconds"] == pytest.approx(10.10)
    assert list(timing["sources"]) == [
        "cam_high",
        "cam_left_wrist",
        "cam_right_wrist",
        "puppet_left_js",
        "puppet_right_js",
    ]
    receipts = [source["receipt_monotonic_seconds"] for source in timing["sources"].values()]
    assert receipts == sorted(receipts)
    assert timing["sources"]["cam_high"]["age_seconds"] == pytest.approx(0.10)
    assert timing["sources"]["puppet_right_js"]["age_seconds"] == pytest.approx(0.06)
    assert timing["max_receipt_skew_seconds"] == pytest.approx(0.04)
    assert all(source["ros_header_stamp_seconds"] is None for source in timing["sources"].values())


def test_callbacks_record_available_ros_headers_without_using_them_for_age() -> None:
    ticks = iter([20.00, 20.01, 20.02, 20.03, 20.04, 20.10, 20.11])
    environment, ros = _make_env(monotonic=lambda: next(ticks))
    ros_stamp = SimpleNamespace(secs=123, nsecs=456_000_000)
    environment._cb_img_high(_FakeImage(9, stamp=ros_stamp))  # noqa: SLF001 - callback contract
    environment._cb_jsl(_FakeJointState([0.0] * 7, [0.0] * 7))  # noqa: SLF001

    # Supply snapshot time after the two explicit callbacks above.
    environment._monotonic = lambda: 20.20  # noqa: SLF001 - deterministic timing contract
    timing = environment.get_observation()["capture_timing"]

    assert timing["sources"]["cam_high"]["ros_header_stamp_seconds"] == pytest.approx(123.456)
    assert timing["sources"]["puppet_left_js"]["ros_header_stamp_seconds"] is None
    assert timing["sources"]["cam_high"]["age_seconds"] == pytest.approx(0.10)
