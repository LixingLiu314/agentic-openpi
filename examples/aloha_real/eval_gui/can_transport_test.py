"""Transmit-fault replay tests. No real ROS publishers or CAN writes are created."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from .can_transport import CANTransportError, CANTransportGuard, QueueProgress


def samples(packets=100, drops=10, qlen=0):
    return {
        side: {"iface": "can_" + side + "_0", "ifindex": 33 + index,
               "up": True, "state": "ERROR-ACTIVE", "bitrate": 1000000,
               "packets": packets, "drops": drops, "qlen": qlen}
        for index, side in enumerate(("left", "right"))
    }


class QueueTests(unittest.TestCase):
    def test_historical_drops_and_transient_backlog_are_allowed(self):
        watch = QueueProgress()
        watch.observe(samples(), 0.0)
        watch.observe(samples(packets=110, qlen=5), 0.1)
        watch.observe(samples(packets=120), 0.2)
        self.assertIsNone(watch.failure)

    def test_new_drop_latches_even_when_link_is_error_active(self):
        watch = QueueProgress()
        watch.observe(samples(), 0.0)
        faulty = samples()
        faulty["right"].update(drops=11, qlen=97)
        with self.assertRaisesRegex(CANTransportError, "right.*丢帧"):
            watch.observe(faulty, 0.1)
        with self.assertRaises(CANTransportError):
            watch.observe(samples(packets=200), 1.0)

    def test_queue_with_no_transmit_progress_stops(self):
        watch = QueueProgress()
        watch.observe(samples(), 0.0)
        faulty = samples()
        faulty["right"]["qlen"] = 97
        watch.observe(faulty, 0.1)
        with self.assertRaisesRegex(CANTransportError, "积压 97"):
            watch.observe(faulty, 0.61)

    def test_busy_queue_with_progress_does_not_stop(self):
        watch = QueueProgress()
        for index in range(12):
            watch.observe(samples(packets=100 + index, qlen=5), index * 0.2)
        self.assertIsNone(watch.failure)

    def test_interface_replacement_and_counter_reset_stop(self):
        for field, value in (("ifindex", 99), ("packets", 0), ("drops", 0)):
            with self.subTest(field=field):
                watch = QueueProgress()
                watch.observe(samples(), 0.0)
                faulty = samples()
                faulty["right"][field] = value
                with self.assertRaises(CANTransportError):
                    watch.observe(faulty, 0.1)

    def test_can_bus_fault_stops(self):
        watch = QueueProgress()
        faulty = samples()
        faulty["right"]["state"] = "BUS-OFF"
        with self.assertRaises(CANTransportError):
            watch.observe(faulty, 0.0)

    def test_reader_failure_latches(self):
        reader = mock.Mock(side_effect=[OSError("missing tc"), samples()])
        guard = CANTransportGuard(reader=reader)
        with self.assertRaises(CANTransportError):
            guard.check()
        with self.assertRaises(CANTransportError):
            guard.check()
        self.assertEqual(reader.call_count, 1)

    def test_identity_failure_latches(self):
        reader = mock.Mock(side_effect=CANTransportError("serial changed"))
        guard = CANTransportGuard(reader=reader)
        with self.assertRaises(CANTransportError):
            guard.check()
        with self.assertRaises(CANTransportError):
            guard.check()
        self.assertEqual(reader.call_count, 1)


class RunnerReplayTests(unittest.TestCase):
    def setUp(self):
        # Importing classes does not construct any actuator connection.
        from examples.aloha_real import piper_real_env
        from . import eval_runner, modes
        from .automatic_thinking import AutomaticThinkingMode
        self.real, self.module, self.modes = piper_real_env, eval_runner, modes
        self.handler = AutomaticThinkingMode()
        root = Path(__file__).resolve().parents[3] / "tmp"
        root.mkdir(exist_ok=True)
        self.folder = tempfile.TemporaryDirectory(prefix="can-replay-", dir=str(root))
        self.addCleanup(self.folder.cleanup)
        cfg = eval_runner.RunnerConfig(max_steps=2000, max_hz=1000000,
                                       log_model_inputs=False, dump_dir=self.folder.name)
        runtime = modes.RuntimeState(mode="eai_auto", task="Construct EAI")
        self.events = []
        self.runner = eval_runner.EvalRunner(cfg, runtime, self.handler,
                                            on_event=lambda *event: self.events.append(event))
        self.env = object.__new__(piper_real_env.PiperRealEnv)
        self.env._pub_left = mock.Mock()
        self.env._pub_right = mock.Mock()
        self.env._dry_run = False
        self.env.reset = mock.Mock()
        self.env.get_observation = mock.Mock(return_value={"qpos": np.zeros(14),
                                                           "images": {}, "telemetry": {"sensors": {
                                                               key: {"receive_age_s": 0.01, "source_age_s": 0.01}
                                                               for key in ("cam_high", "cam_left_wrist", "cam_right_wrist", "puppet_left_js", "puppet_right_js")}}})
        self.runner._env = self.env
        self.runner._broker = mock.Mock()
        self.runner._broker.infer.return_value = {"actions": np.zeros(14)}
        self.runner._running.set()

    def run_replay(self, failure=None):
        def read():
            count = self.runner._step_count
            value = samples(packets=100 + min(count, 700) * 6 if failure == "stall"
                            else 100 + count * 6)
            if count >= 700:
                if failure == "drop":
                    value["right"].update(drops=11, qlen=97)
                elif failure == "stall":
                    value["right"]["qlen"] = 97
            return value
        self.env._transport_guard = CANTransportGuard(reader=read,
                                                      clock=lambda: self.runner._step_count / 30)
        with mock.patch.object(self.real.rospy.Time, "now", return_value=self.real.rospy.Time(0)):
            self.runner._run_loop()

    def test_right_send_drop_stops_both_without_retry(self):
        self.run_replay("drop")
        self.assertGreaterEqual(self.runner._step_count, 700)
        self.assertLess(self.runner._step_count, 710)
        self.assertTrue(self.runner._stop_evt.is_set())
        self.assertFalse(self.runner._running.is_set())
        self.assertEqual(self.env._pub_left.publish.call_count, self.runner._step_count)
        self.assertEqual(self.env._pub_right.publish.call_count, self.runner._step_count)
        fault = json.loads(next(Path(self.folder.name).glob("*_fault.json")).read_text())
        self.assertTrue(fault["publishing_stopped"])
        self.assertFalse(fault["physical_completion_confirmed"])
        self.assertEqual(fault["transport"]["interfaces"]["right"]["qlen"], 97)
        with self.assertRaises(CANTransportError):
            self.env._publish_cmd(np.zeros(7), np.zeros(7))
        self.assertEqual(self.env._pub_left.publish.call_count, self.runner._step_count)

    def test_queue_stall_stops_both_within_half_second_plus_poll(self):
        self.run_replay("stall")
        self.assertGreaterEqual(self.runner._step_count, 700)
        self.assertLessEqual(self.runner._step_count, 725)
        self.assertEqual(self.env._pub_left.publish.call_count, self.env._pub_right.publish.call_count)

    def test_healthy_run_passes_1000_and_completes_2000(self):
        self.run_replay()
        self.assertEqual(self.runner._step_count, 2000)
        self.assertEqual(self.env._pub_left.publish.call_count, 2000)
        self.assertEqual(self.env._pub_right.publish.call_count, 2000)
        self.assertFalse(list(Path(self.folder.name).glob("*_fault.json")))

    def test_stale_camera_stops_before_any_arm_publication(self):
        self.env._transport_guard = CANTransportGuard(reader=samples)
        observation = self.env.get_observation.return_value
        observation["telemetry"]["sensors"]["cam_high"]["source_age_s"] = 2.0
        with self.assertRaisesRegex(RuntimeError, "freshness"):
            self.env._publish_cmd(np.zeros(7), np.zeros(7))
        self.env._pub_left.publish.assert_not_called()
        self.env._pub_right.publish.assert_not_called()

    def test_hint_selection_cancellation_replans_without_fault(self):
        first = [True]
        def infer(_):
            if first[0]:
                first[0] = False
                raise InterruptedError("hint selection changed")
            return {"actions": np.zeros(14)}
        self.runner._broker.infer.side_effect = infer
        self.run_replay()
        self.assertEqual(self.runner._step_count, 2000)
        self.assertFalse(list(Path(self.folder.name).glob("*_fault.json")))

    def test_model_exception_stops_instead_of_retrying(self):
        self.runner._broker.infer.side_effect = ValueError("invalid model output")
        self.run_replay()
        self.assertEqual(self.runner._broker.infer.call_count, 1)
        self.env._pub_left.publish.assert_not_called()
        self.env._pub_right.publish.assert_not_called()
        self.assertTrue(self.runner._stop_evt.is_set())

    def test_existing_backlog_prevents_first_arm_command(self):
        value = [0.0]
        def sleep(seconds):
            value[0] += seconds
        self.env._transport_guard = CANTransportGuard(
            reader=lambda: samples(qlen=97), clock=lambda: value[0], sleep=sleep)
        with self.assertRaises(CANTransportError):
            self.env._publish_cmd(np.zeros(7), np.zeros(7))
        self.env._pub_left.publish.assert_not_called()
        self.env._pub_right.publish.assert_not_called()

    def test_reset_fault_stops_before_any_arm_command(self):
        self.env._transport_guard = CANTransportGuard(reader=samples)
        self.env.reset.side_effect = CANTransportError("blocked before reset")
        self.runner._run_loop()
        self.env._pub_left.publish.assert_not_called()
        self.env._pub_right.publish.assert_not_called()
        self.assertTrue(self.runner._stop_evt.is_set())
        fault = json.loads(next(Path(self.folder.name).glob("*_fault.json")).read_text())
        self.assertEqual(fault["phase"], "reset")


if __name__ == "__main__":
    unittest.main()
