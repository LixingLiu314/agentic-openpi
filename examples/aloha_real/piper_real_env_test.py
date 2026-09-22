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
        self.header = SimpleNamespace(stamp=None, seq=0, frame_id="")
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
    def __init__(self, ros, topic: str) -> None:
        super().__init__()
        self.ros = ros
        self.topic = topic
        self.messages = []

    def publish(self, message: _FakeJointState) -> None:
        self.messages.append(message)
        self.ros.maybe_publish_ack(self.topic, message)


class _FakeString:
    def __init__(self, data: str = "") -> None:
        self.data = data


class _FakeRos:
    class Time:
        @staticmethod
        def now() -> float:
            return 123.0

    class _Core:
        @staticmethod
        def is_initialized() -> bool:
            return True

    def __init__(self, *, auto_ack: bool = True) -> None:
        self.core = self._Core()
        self.publishers: dict[str, _FakePublisher] = {}
        self.subscribers = {}
        self.auto_ack = auto_ack
        self.ack_active_master_sides = ["right"]
        self.ack_bridge_session_id = "b" * 32
        self.last_policy_left = [0.0] * 7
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
        self.subscribers[topic] = callback
        if topic in self.messages:
            callback(self.messages[topic])
        return handle

    def Publisher(self, topic, message_type, **kwargs):  # noqa: N802
        del message_type, kwargs
        publisher = _FakePublisher(self, topic)
        self.publishers[topic] = publisher
        return publisher

    def maybe_publish_ack(self, topic, message) -> None:
        callback = self.subscribers.get("/tailrl/policy_applied")
        if topic.endswith("left"):
            self.last_policy_left = list(message.position)
            return
        if not self.auto_ack or callback is None or not topic.endswith("right"):
            return
        payload = {
            "schema_version": "tailrl_policy_applied_v2",
            "policy_source_session": message.header.frame_id,
            "policy_source_sequence": message.header.seq,
            "bridge_session_id": self.ack_bridge_session_id,
            "puppet_command_session_id": "tailrl_bridge_command:" + self.ack_bridge_session_id,
            "puppet_command_sequence": message.header.seq + 100,
            "driver_boot_ids": {"left": "d" * 32, "right": "e" * 32},
            "driver_ack_receipt_monotonic": {"left": 30.1, "right": 30.2},
            "active_master_sides": list(self.ack_active_master_sides),
            "master_jointctrl_returned": True,
            "applied_action": self.last_policy_left + list(message.position),
            "ack_semantics": (
                "active_master_and_both_puppet_sdk_writes_returned_without_exception_not_physical_settle"
            ),
        }
        callback(_FakeString(piper_real_env.json.dumps(payload)))

    def is_shutdown(self) -> bool:
        return False

    def loginfo(self, *args) -> None:
        del args

    def logdebug(self, *args) -> None:
        del args


def _make_env(*, dry_run: bool = False, monotonic=None, auto_ack: bool = True, **kwargs):
    ros = _FakeRos(auto_ack=auto_ack)
    bindings = piper_real_env._RosBindings(  # noqa: SLF001 - explicit pure-CPU dependency injection
        api=ros,
        bridge_factory=_FakeBridge,
        image_type=_FakeImage,
        joint_state_type=_FakeJointState,
        string_type=_FakeString,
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
    assert left_messages[0].header.seq == right_messages[0].header.seq == 1
    assert left_messages[0].header.frame_id == right_messages[0].header.frame_id
    assert left_messages[0].header.frame_id.startswith("tailrl_bridge_command:direct_env_")
    assert timestep.step_type == piper_real_env.dm_env.StepType.MID


def test_bridge_step_waits_for_exact_applied_ack_and_exposes_local_receipt_metadata() -> None:
    ticks = iter([10.0, 10.01, 10.02, 10.03, 10.04, 20.0, 20.1, 20.2])
    environment, ros = _make_env(
        monotonic=lambda: next(ticks),
        cmd_left_topic="/tailrl/policy_target_left",
        cmd_right_topic="/tailrl/policy_target_right",
        require_policy_applied_ack=True,
    )

    timestep = environment.step(_valid_action())

    left = ros.publishers["/tailrl/policy_target_left"].messages[-1]
    right = ros.publishers["/tailrl/policy_target_right"].messages[-1]
    assert left.header.seq == right.header.seq == 1
    assert left.header.frame_id == right.header.frame_id
    assert left.header.frame_id.startswith("tailrl_policy_source:")
    metadata = environment.last_command_ack_metadata
    assert metadata is not None
    assert metadata["source_session"] == left.header.frame_id
    assert metadata["source_sequence"] == 1
    assert metadata["publish_monotonic_seconds"] == pytest.approx(20.0)
    assert metadata["ack_receipt_monotonic_seconds"] == pytest.approx(20.1)
    assert metadata["bridge"]["driver_boot_ids"] == {"left": "d" * 32, "right": "e" * 32}
    assert timestep.step_type == piper_real_env.dm_env.StepType.MID


def test_bridge_epoch_rebind_preserves_policy_source_but_accepts_new_ack_epoch() -> None:
    environment, ros = _make_env(
        cmd_left_topic="/tailrl/policy_target_left",
        cmd_right_topic="/tailrl/policy_target_right",
        require_policy_applied_ack=True,
    )
    environment.step(_valid_action())
    source_session = environment.policy_source_session

    environment.rebind_bridge_epoch(
        expected_previous_epoch="b" * 32,
        replacement_epoch="c" * 32,
    )
    ros.ack_bridge_session_id = "c" * 32
    environment.step(_valid_action())

    metadata = environment.last_command_ack_metadata
    assert metadata["source_session"] == source_session
    assert metadata["source_sequence"] == 2
    assert metadata["bridge"]["bridge_session_id"] == "c" * 32


def test_publish_policy_seed_returns_exact_token_without_waiting_for_apply() -> None:
    environment, ros = _make_env(
        auto_ack=False,
        cmd_left_topic="/tailrl/policy_target_left",
        cmd_right_topic="/tailrl/policy_target_right",
        require_policy_applied_ack=True,
    )

    token = environment.publish_policy_seed(_valid_action())

    assert token is not None
    assert token.sequence == 1
    assert token.source_session.startswith("tailrl_policy_source:")
    assert ros.publishers["/tailrl/policy_target_left"].messages[-1].header.seq == token.sequence
    assert ros.publishers["/tailrl/policy_target_right"].messages[-1].header.frame_id == token.source_session
    assert environment.last_command_ack_metadata is None


def test_missing_combined_applied_ack_times_out_fail_closed() -> None:
    environment, _ros = _make_env(
        auto_ack=False,
        cmd_left_topic="/tailrl/policy_target_left",
        cmd_right_topic="/tailrl/policy_target_right",
        require_policy_applied_ack=True,
        policy_apply_timeout_seconds=0.01,
    )

    with pytest.raises(RuntimeError, match="timed out waiting for exact dual-puppet"):
        environment.step(_valid_action())


def test_wrong_or_duplicate_applied_ack_latches_fault() -> None:
    environment, ros = _make_env(
        cmd_left_topic="/tailrl/policy_target_left",
        cmd_right_topic="/tailrl/policy_target_right",
        require_policy_applied_ack=True,
    )
    environment.step(_valid_action())
    prior = environment.last_command_ack_metadata
    right = ros.publishers["/tailrl/policy_target_right"].messages[-1]
    ros.maybe_publish_ack("/tailrl/policy_target_right", right)

    with pytest.raises(RuntimeError, match="must increase"):
        environment.step(_valid_action())
    assert environment.last_command_ack_metadata == prior


def test_policy_ack_rejects_wrong_deployment_master_sides() -> None:
    environment, ros = _make_env(
        cmd_left_topic="/tailrl/policy_target_left",
        cmd_right_topic="/tailrl/policy_target_right",
        require_policy_applied_ack=True,
        expected_active_master_sides=("right",),
    )
    ros.ack_active_master_sides = ["left"]

    with pytest.raises(RuntimeError, match="active-master write evidence"):
        environment.step(_valid_action())


def test_delayed_ack_from_old_environment_session_cannot_satisfy_current_step() -> None:
    environment, ros = _make_env(
        cmd_left_topic="/tailrl/policy_target_left",
        cmd_right_topic="/tailrl/policy_target_right",
        require_policy_applied_ack=True,
    )
    stale = _FakeJointState()
    stale.header.seq = 1
    stale.header.frame_id = "tailrl_policy_source:old_process"
    ros.maybe_publish_ack("/tailrl/policy_target_right", stale)

    environment.step(_valid_action())

    assert environment.last_command_ack_metadata["source_session"] != stale.header.frame_id
    assert environment.last_command_ack_metadata["source_sequence"] == 1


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


def test_transactional_reset_reuses_the_trajectory_start_snapshot_for_step_zero(monkeypatch) -> None:
    environment, _ = _make_env(reset_move_time=0.04, monotonic=lambda: 10.0)
    first_qpos = np.array([0.01] * 6 + [0.11] + [0.02] * 6 + [0.12], dtype=np.float64)
    noisy_qpos = first_qpos.copy()
    noisy_qpos[0] += 1e-4
    observations = [
        {"qpos": first_qpos.copy(), "capture_timing": {"snapshot_monotonic_seconds": 9.0}},
        {"qpos": noisy_qpos.copy(), "capture_timing": {"snapshot_monotonic_seconds": 9.1}},
    ]
    captured = []
    monkeypatch.setattr(environment, "get_observation", lambda: observations.pop(0))
    monkeypatch.setattr(piper_real_env.time, "sleep", lambda _duration: None)
    monkeypatch.setattr(
        environment,
        "_publish_reset_cmd",
        lambda intent, **_kwargs: {
            "publish_monotonic_seconds": intent.scheduled_publish_monotonic_seconds,
        },
    )

    environment._move_to_position_transactional(  # noqa: SLF001 - CPU-only contract regression
        reset_transaction_id="reset:test",
        attempt_number=1,
        reset_config_id="fixture-a",
        reset_config_hash="a" * 64,
        bridge_epoch="b" * 32,
        before_reset_step=captured.append,
        after_reset_step=lambda _intent, _ack: None,
    )

    assert observations == []
    np.testing.assert_array_equal(captured[0].observation["qpos"], first_qpos)
    expected_start = first_qpos.copy()
    expected_start[[6, 13]] = 0.1
    np.testing.assert_array_equal(captured[0].action, expected_start)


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
