# ruff: noqa: PT009, PT027
"""Automatic EAI selection and exact runner logging checks without robot I/O."""

from itertools import combinations
import threading
from types import SimpleNamespace
import unittest

import numpy as np

from .automatic_thinking import AutomaticThinkingMode
from .eval_runner import _BrokerAdapter
from .modes import RuntimeState


class AutomaticThinkingTest(unittest.TestCase):
    def test_all_combinations_and_condition_switch(self):
        runtime = RuntimeState(mode="eai_auto", task="Construct EAI")
        mode = AutomaticThinkingMode()
        raw = {
            "qpos": np.zeros(14, np.float32),
            "images": {
                key: np.zeros((480, 640, 3), np.uint8) for key in ("cam_high", "cam_left_wrist", "cam_right_wrist")
            },
        }
        for count in (1, 2, 3):
            for selected in combinations(("subtask", "traj", "subgoal"), count):
                runtime.thinking_modalities = selected
                self.assertTrue(mode.before_control_step(raw, runtime, 0))
                self.assertFalse(mode.before_control_step(raw, runtime, 1))
                obs = mode.build_obs(raw, runtime)
                self.assertEqual(obs["thinking_modalities"], list(selected))
                self.assertEqual(obs["prompt"], "Construct EAI")
                self.assertNotIn("subtask", obs)
                self.assertNotIn("traj_cot", obs)
                self.assertNotIn("subgoal_images", obs)

    def test_late_reply_does_not_replace_selected_inputs(self):
        runtime = RuntimeState(mode="eai_auto", task="Construct EAI")
        runtime.thinking_modalities = ("subtask",)
        stale = {"conditioning": {}, "thinking": {"selected": ["subgoal"]}}
        with self.assertRaises(InterruptedError):
            AutomaticThinkingMode().apply_result(stale, {}, runtime)
        self.assertEqual(runtime.last_prompt, "")

    def test_generated_prompt_and_image_reach_recording(self):
        runtime = RuntimeState(mode="eai_auto", task="Construct EAI")
        runtime.thinking_modalities = ("subtask", "subgoal")
        image = np.full((224, 224, 3), 42, np.uint8)
        result = {
            "actions": np.zeros((50, 14), np.float32),
            "conditioning": {
                "prompt": "Construct EAI, subtask: construct letter 'A'",
                "subtask": "construct letter 'A'",
                "traj_cot": "",
                "subgoal_images": {"cam_high": image},
            },
            "thinking": {"selected": ["subtask", "subgoal"], "request_id": 1, "generated": {}},
        }
        snapshots = []

        class FakePolicy:
            def infer(self, obs):
                self.payload = obs
                return result

        runner = SimpleNamespace(
            _pending_dump=False,
            _cache_latest_model_input=lambda payload, raw: snapshots.append(payload.copy()),
        )
        adapter = _BrokerAdapter(FakePolicy(), AutomaticThinkingMode(), threading.Lock(), runtime, runner)
        raw = {
            "qpos": np.zeros(14),
            "images": {
                key: np.zeros((224, 224, 3), np.uint8) for key in ("cam_high", "cam_left_wrist", "cam_right_wrist")
            },
        }
        actual = adapter.infer(raw)
        self.assertIs(actual, result)
        self.assertEqual(snapshots[0]["prompt"], result["conditioning"]["prompt"])
        np.testing.assert_array_equal(snapshots[0]["subgoal_images"]["cam_high"], image)
        self.assertEqual(runtime.last_subtask_label, "construct letter 'A'")
        self.assertFalse(runtime.waiting_for_subtask_input)


if __name__ == "__main__":
    unittest.main()
