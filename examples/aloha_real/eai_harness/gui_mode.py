"""Observation-only transport for the existing robot runner (Python 3.8 client)."""

import uuid
import numpy as np
from examples.aloha_real.eval_gui.modes import ModeHandler

from .protocol import PROTOCOL


class PlannerFinished(RuntimeError):
    """The planner ended the rollout intentionally."""


class HarnessMode(ModeHandler):
    name = "eai_harness"

    def __init__(self):
        self.execution_mode = "shadow"
        self.reset()

    def reset(self):
        self.session = uuid.uuid4().hex
        self.sequence = 0

    def build_obs(self, raw_obs, runtime):
        self.sequence += 1
        payload = self._base_obs(raw_obs)
        with runtime._lock:
            task = runtime.task
        payload.update(
            prompt=task,
            protocol=PROTOCOL,
            execution_mode=self.execution_mode,
            session=self.session,
            sequence=self.sequence,
            foreact_image=np.asarray(raw_obs["images"]["cam_high"]).copy(),
            execution_evidence={**raw_obs.get("execution_evidence", {}), "telemetry": raw_obs.get("telemetry", {})},
        )
        return payload

    def validate_reply(self, result, payload):
        if (
            result.get("protocol") != PROTOCOL
            or result.get("session") != self.session
            or result.get("sequence") != payload["sequence"]
            or self.sequence != payload["sequence"]
        ):
            raise RuntimeError("Harness rejected stale response or incorrect endpoint")
        if "stop" in result:
            if result.get("finished"):
                raise PlannerFinished(str(result["stop"]))
            raise RuntimeError("Harness session ended: " + str(result["stop"]))

    def apply_result(self, result, payload, runtime):
        self.validate_reply(result, payload)
        actions = np.asarray(result["actions"])
        if actions.shape != (50, 14) or not np.isfinite(actions).all():
            raise ValueError("Invalid actions from EAI harness")
        condition = result["conditioning"]
        selected = set(result["selected"])
        present = {
            key
            for key, value in (
                ("subtask", condition["subtask"]),
                ("traj", condition["traj_cot"]),
                ("subgoal", "cam_high" in condition["subgoal_images"]),
            )
            if value
        }
        if selected != present or not selected:
            raise ValueError("Harness returned conditioning inconsistent with its selected modalities")
        for field, label in (("subtask", "subtask"), ("traj_cot", "traj")):
            if condition[field]:
                payload["prompt"] += ", " + label + ": " + condition[field]
        overlay = None
        if condition["traj_cot"]:
            from examples.aloha_real.eval_gui.trajectory_visualizer import render_trajectory_overlay

            overlay = render_trajectory_overlay(
                np.moveaxis(payload["images"]["cam_high"], 0, -1), condition["traj_cot"]
            )
        with runtime._lock:
            runtime.last_traj_image = overlay
            runtime.last_prompt = payload["prompt"]
            runtime.last_subtask_label = condition["subtask"]
            runtime.last_traj_text = condition["traj_cot"]
            runtime.last_subgoal_image = condition["subgoal_images"].get("cam_high")
        payload["generated_hints"] = {"selected": result["selected"], "attempt": result["attempt"],
                                      "events": result.get("events", []), "task_state": result.get("task_state", {}),
                                      "hint_revision": result.get("hint_revision"),
                                      "action_postprocess": result.get("action_postprocess", {})}
        payload["subgoal_images"] = condition["subgoal_images"]
