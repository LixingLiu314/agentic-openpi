"""Deployment regressions for the EAI harness. Uses recorded-shaped inputs and no ROS I/O."""

import unittest
from unittest import mock

import numpy as np
from openpi_client.action_chunk_broker import ActionChunkBroker
from examples.aloha_real import piper_real_env
from examples.aloha_real.eval_gui.eval_runner import EvalRunner, RunnerConfig, _BrokerAdapter
from examples.aloha_real.eval_gui.modes import RuntimeState
from examples.aloha_real.eai_harness.gui_mode import HarnessMode, PlannerFinished, PROTOCOL


class DeploymentTest(unittest.TestCase):
    def setUp(self):
        self.mode = HarnessMode()
        self.runtime = RuntimeState(mode=self.mode.name, task="Construct EAI")
        self.runner = EvalRunner(RunnerConfig(dry_run=True, port=8004), self.runtime, self.mode)
        self.runner._running.set()
        self.socket = mock.Mock()
        self.runner._env = mock.Mock()
        self.adapter = _BrokerAdapter(self.socket, self.mode, self.runner._handler_lock, self.runtime, self.runner)
        self.broker = ActionChunkBroker(self.adapter, 4)
        self.raw = {
            "qpos": np.zeros(14),
            "images": {k: np.zeros((48, 64, 3), np.uint8) for k in ("cam_high", "cam_left_wrist", "cam_right_wrist")},
        }

    def reply(self, payload):
        fields = dict(protocol=PROTOCOL, sequence=payload["sequence"], session=payload["session"])
        if payload["sequence"] == 1:
            return dict(fields, resample=True)
        self.assertAlmostEqual(payload["state"][0], 0.1)
        self.assertEqual(payload["execution_mode"], "shadow")
        return dict(
            fields,
            actions=np.zeros((50, 14)),
            selected=["subtask"],
            attempt="a",
            conditioning={"subtask": "construct letter 'E'", "traj_cot": "", "subgoal_images": {}},
        )

    def test_chunk_broker_resamples_and_only_forwards_actions(self):
        self.socket.infer.side_effect = self.reply
        self.runner._env.get_observation.return_value = dict(self.raw, qpos=np.full(14, 0.1))
        first = self.broker.infer(self.raw)
        second = self.broker.infer(self.raw)
        self.assertEqual(set(first), {"actions"})
        self.assertEqual(second["actions"].shape, (14,))
        self.assertIn("subtask: construct letter 'E'", self.runtime.last_prompt)
        self.assertEqual(self.socket.infer.call_count, 2)
        self.assertEqual(self.runner._env.get_observation.call_count, 1)
        self.runner._env.step.assert_not_called()
        old_session = self.mode.session
        self.broker.reset()
        self.assertNotEqual(old_session, self.mode.session)
        self.assertEqual(self.mode.sequence, 0)

    def test_first_reply_reaches_broker_without_another_camera_read(self):
        def ready(payload):
            return dict(
                protocol=PROTOCOL,
                sequence=payload["sequence"],
                session=payload["session"],
                selected=["subtask"],
                attempt="a",
                actions=np.zeros((50, 14)),
                conditioning={"subtask": "construct letter 'E'", "traj_cot": "", "subgoal_images": {}},
            )

        self.socket.infer.side_effect = ready
        self.assertEqual(self.broker.infer(self.raw)["actions"].shape, (14,))
        self.socket.infer.assert_called_once()
        self.runner._env.get_observation.assert_not_called()
        self.runner._env.step.assert_not_called()

    def test_resample_waits_for_new_camera_receipt(self):
        self.raw["telemetry"] = {"sensors": {"cam_high": {"receive_monotonic_s": 1}}}
        old = dict(self.raw, qpos=np.full(14, 0.1))
        fresh = dict(old, telemetry={"sensors": {"cam_high": {"receive_monotonic_s": 2}}})
        self.runner._env.get_observation.side_effect = [old, fresh]
        self.socket.infer.side_effect = self.reply
        self.broker.infer(self.raw)
        self.assertEqual(self.runner._env.get_observation.call_count, 2)
        sent = self.socket.infer.call_args.args[0]
        self.assertEqual(sent["execution_evidence"]["telemetry"]["sensors"]["cam_high"]["receive_monotonic_s"], 2)
        self.runner._env.step.assert_not_called()

    def test_pause_before_reply_discards_it_even_after_resume(self):
        def late_response(payload):
            self.runner.pause()
            self.runner.resume()
            return self.reply(payload)

        self.socket.infer.side_effect = late_response
        with self.assertRaises(InterruptedError):
            self.adapter.infer(self.raw)
        self.runner._env.get_observation.assert_not_called()
        self.runner._env.step.assert_not_called()

    def test_planner_finish_and_transport_failure_have_different_outcomes(self):
        payload = self.mode.build_obs(self.raw, self.runtime)
        result = dict(protocol=PROTOCOL, session=self.mode.session, sequence=1, stop="ending")
        with self.assertRaises(PlannerFinished):
            self.mode.validate_reply(dict(result, finished=True), payload)
        with self.assertRaises(RuntimeError) as caught:
            self.mode.validate_reply(result, payload)
        self.assertNotIsInstance(caught.exception, PlannerFinished)

    @mock.patch("examples.aloha_real.piper_real_env.make_real_env")
    @mock.patch("examples.aloha_real.eval_gui.eval_runner._ws.WebsocketClientPolicy")
    def test_endpoint_and_reset_contract(self, make_policy, env):
        socket = make_policy.return_value
        socket.get_server_metadata.return_value = {"inference_pipeline": "eai_automatic_thinking_v1"}
        with self.assertRaisesRegex(RuntimeError, "matching endpoint"):
            self.runner.connect()
        env.assert_not_called()
        socket.close.assert_called_once()
        socket.get_server_metadata.return_value = {"inference_pipeline": PROTOCOL}
        self.runner.connect()
        options = env.call_args.kwargs
        self.assertEqual(options["reset_position"], [0.0] * 6)
        self.assertEqual(options["reset_max_joint_speed"], 0.25)
        self.assertIsNotNone(options["transport_guard"])
        self.assertTrue(options["dry_run"])
        self.runner.stop()
        self.assertEqual(socket.close.call_count, 2)

    def test_shadow_episode_reset_cannot_publish(self):
        env = object.__new__(piper_real_env.PiperRealEnv)
        env._dry_run = True
        env._move_to_position = mock.Mock()
        env.get_observation = mock.Mock(return_value=self.raw)
        env.get_reward = mock.Mock(return_value=0)
        env.reset()
        env._move_to_position.assert_not_called()


if __name__ == "__main__":
    unittest.main()
