# ruff: noqa: SLF001, RUF001
"""Model-generated EAI hints for the existing Aloha evaluation runner."""

from __future__ import annotations

import numpy as np

from .modes import ModeHandler


class AutomaticThinkingMode(ModeHandler):
    name = "eai_auto"

    def __init__(self):
        self._selection = None

    def reset(self):
        self._selection = None

    def before_control_step(self, raw_obs, runtime, loop_step, cancel_check=None):
        with runtime._lock:
            selected = tuple(runtime.thinking_modalities)
        if selected == self._selection:
            return False
        self._selection = selected
        return True

    def build_obs(self, raw_obs, runtime):
        with runtime._lock:
            selected = tuple(runtime.thinking_modalities)
            task = runtime.task
            runtime.manual_traj_override = False
            runtime.waiting_for_subtask_input = False
        if not selected:
            raise ValueError("Select at least one generated hint")
        payload = self._base_obs(raw_obs)
        payload.update(prompt=task, thinking_modalities=list(selected))
        if "subgoal" in selected:
            payload["foreact_image"] = np.asarray(raw_obs["images"]["cam_high"]).copy()
        return payload

    def apply_result(self, result, payload, runtime):
        condition = result["conditioning"]
        selected = set(result["thinking"]["selected"])
        with runtime._lock:
            if selected != set(runtime.thinking_modalities):
                raise InterruptedError("提示组合已经改变，正在重新生成所选提示。")
        payload["prompt"] = condition["prompt"]
        payload["subgoal_images"] = condition["subgoal_images"]
        payload["generated_hints"] = result["thinking"]
        trajectory = condition["traj_cot"] if "traj" in selected else ""
        overlay = None
        if trajectory:
            from .trajectory_visualizer import render_trajectory_overlay

            rgb = np.moveaxis(payload["images"]["cam_high"], 0, -1)
            overlay = render_trajectory_overlay(rgb, trajectory)
        with runtime._lock:
            runtime.last_prompt = condition["prompt"]
            runtime.last_subtask_label = condition["subtask"] if "subtask" in selected else ""
            runtime.last_traj_text = trajectory
            runtime.last_traj_image = overlay
            runtime.last_subgoal_image = condition["subgoal_images"].get("cam_high")
            runtime.waiting_for_subtask_input = False
