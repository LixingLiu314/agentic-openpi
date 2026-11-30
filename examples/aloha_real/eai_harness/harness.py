"""Main-agent visual assessment at adjustable action-chunk checkpoints."""

import re
import time
import uuid
import numpy as np

from .agent import PLANNER
from .events import EventMonitor
from .execution import sensor_health
from .tools import MODES, rgb, validate_hint


class SessionEnded(RuntimeError):
    """Stop the caller before dispatching any further action."""


def modes(value, allowed=MODES):
    if (
        not isinstance(value, list)
        or not value
        or any(x not in allowed for x in value)
        or len(set(value)) != len(value)
    ):
        raise ValueError("Expected distinct modalities from " + str(allowed))
    return [x for x in MODES if x in value]


def judgment(value, allowed):
    if (
        value.get("status") not in allowed
        or not isinstance(value.get("evidence"), str)
        or not value["evidence"].strip()
    ):
        raise ValueError("Invalid verdict or missing evidence")
    return {"status": value["status"], "evidence": value["evidence"][:2000]}


class Harness:
    def __init__(
        self, agent, tools, memory, *, mode, verify_every=4, max_chunks=64, max_total_chunks=192,
        trial_skill=None, fixed_modes=None
    ):
        if mode not in ("live", "shadow", "replay") or not 1 <= verify_every <= max_chunks:
            raise ValueError("Invalid run configuration")
        self.agent, self.tools, self.memory = agent, tools, memory
        self.mode, self.verify_every, self.max_chunks = mode, verify_every, max_chunks
        if max_total_chunks < max_chunks:
            raise ValueError("Session budget must cover an attempt")
        self.max_total_chunks, self.total_chunks = max_total_chunks, 0
        self.trial_skill = trial_skill
        self.fixed_modes = modes(fixed_modes) if fixed_modes is not None else None
        self.run = uuid.uuid4().hex
        self.attempt = None
        self.finished = False
        self.planner_finished = False
        self.observations = 0
        self.task = None
        self.first_view = None
        self.recent = []
        self.monitor = EventMonitor()
        self.current_frame = None
        self.last_assessment = None
        self.hint_revision = 0
        self.ledger, self.event_history, self.inspection_views = {}, [], {}
        self.pending_completion = None
        self.pending_action = None

    def ask(self, *args):
        started = time.monotonic()
        try:
            return self.agent.ask(*args)
        finally:
            role = "main"
            self.log(
                "model_call",
                dict(
                    role=role, model=getattr(self.agent, "model", None), ms=round(1000 * (time.monotonic() - started))
                ),
            )

    def log(self, kind, data):
        self.memory.event(self.run, self.attempt, kind, data)

    def close_attempt(self, status, evidence):
        if self.attempt:
            self.memory.outcome(
                self.run, self.attempt, self.task, self.goal_key, self.mode, self.selected, status, evidence
            )
            self.recent.append(dict(goal=self.goal, modes=self.selected, status=status, evidence=evidence))
            self.attempt = None
        self.pending_completion = None

    def stop(self, reason):
        self.pending_action = None
        self.close_attempt("interrupted", reason)
        self.finished = True
        self.log("stop", {"reason": reason})

    def start(self, goal, selected, obs, letter=None):
        if self.attempt or not isinstance(goal, str) or not goal.strip():
            raise ValueError("start requires a new attempt and a visible goal")
        if letter is None:
            letters = re.findall(r"(?<![A-Za-z])[EAI](?![A-Za-z])", goal)
            if letters:
                letter = letters[0]
        if letter not in ("E", "A", "I"):
            raise ValueError("Provide letter E, A or I with the observable subtask goal")
        selected = modes(selected)
        if self.fixed_modes is not None and selected != self.fixed_modes:
            raise ValueError(f"This fixed-combination control requires modes {self.fixed_modes}")
        self.goal_key = "letter " + letter
        self.goal_letter = letter
        self.ledger.pop(letter, None)
        self.selected = selected
        self.attempt = uuid.uuid4().hex
        self.goal, self.hints, self.sources, self.chunks = goal, {}, {}, 0
        self.hint_revision += 1
        self.inspection_views = {}
        self.next_check = self.verify_every
        self.before = rgb(obs["foreact_image"]).copy()
        self.log(
            "start",
            dict(
                goal=goal,
                modes=self.selected,
                before=self.memory.picture(self.before),
                signature=self.memory.signature(obs["state"], self.before),
            ),
        )

    def generate(self, selected, obs):
        selected = modes(selected, self.selected)
        self.pending_completion = None
        self.pending_action = None
        self.hint_revision += 1
        for kind in selected:
            started = time.monotonic()
            value = self.tools.generate(kind, obs)
            validate_hint(kind, value)
            source = rgb(obs["foreact_image"]).copy()
            if kind == "traj":
                self.traj_frame = rgb(obs["images"]["cam_high"]).copy()
            self.hints[kind] = value
            self.sources[kind] = (self.observations, source)
            self.log(
                "generate",
                dict(
                    kind=kind,
                    ms=round(1000 * (time.monotonic() - started)),
                    observation=self.observations,
                    source=self.memory.picture(source),
                    value=self.memory.picture(value) if kind == "subgoal" else value,
                ),
            )

    def inspect(self, obs):
        """Return evidence for the main agent; never call a separate checker."""
        if not self.hints:
            raise ValueError("Generate a hint before inspection")
        detail = {}
        for kind, value in self.hints.items():
            validate_hint(kind, value)
            index, source = self.sources[kind]
            self.inspection_views[f"{kind} source at observation {index}"] = source
            detail[kind] = {"source_observation": index}
            if kind != "subgoal":
                detail[kind]["text"] = value
            if kind == "traj":
                from examples.aloha_real.eval_gui.trajectory_visualizer import render_trajectory_overlay
                self.inspection_views["trajectory on its source image"] = render_trajectory_overlay(self.traj_frame, value)
        result = dict(status="requires_main_assessment", formats_valid=True, hints=detail,
                      hint_revision=self.hint_revision,
                      evidence="Main agent must compare source/current/hints; format validity is not compatibility.")
        self.log("check", result)
        return result

    def skill(self, sid, obs):
        import json

        entries = {s["id"]: s for s in self.memory.skills(self.task, self.goal_key)}
        if sid == self.trial_skill and sid not in entries:
            row = self.memory.db.execute(
                "SELECT id,name,ops FROM skills WHERE id=? AND task=? AND goal=?", (sid, self.task, self.goal_key)
            ).fetchone()
            if row:
                entries[sid] = dict(row)
        if sid not in entries:
            raise ValueError("Unknown skill for this goal")
        outputs = []
        for op in json.loads(entries[sid]["ops"]):
            if op == "check":
                outputs.append(self.inspect(obs))
            elif op == "refresh":
                self.generate(self.selected, obs)
            else:
                raise ValueError("Invalid stored operation")
        self.log("skill_trial", {"id": sid})
        return outputs

    def _confirm(self, scope, choice, obs):
        evidence = choice.get("evidence")
        if choice.get("observed_frame") != self.current_frame or not isinstance(evidence, str) or not evidence.strip():
            raise ValueError("Completion needs evidence and the exact current observed_frame")
        if self.mode == "live" and sensor_health(obs.get("execution_evidence", {}).get("telemetry", {}))["status"] != "fresh":
            raise ValueError("Live completion requires fresh sensor metadata")
        if scope == "task":
            letters = choice.get("letters")
            if not isinstance(letters, dict) or set(letters) != set("EAI") or any(not isinstance(v, str) or not v.strip() for v in letters.values()):
                raise ValueError("Task completion needs separate visible evidence for E, A and I")
            if self.mode == "live" and not np.all(np.asarray(obs["state"])[[6, 13]] >= 0.04):
                raise ValueError("Final live completion requires observed open grippers and visual release evidence")
        prior = self.pending_completion
        if (prior and prior["scope"] == scope and prior["hint_revision"] == self.hint_revision
                and prior["chunks"] == self.total_chunks and prior["frame"] != self.current_frame
                and choice.get("confirm") is True
                and (self.mode != "live" or time.monotonic() - prior["requested_s"] >= 0.25
                     and np.max(np.abs(np.asarray(obs["state"]) - prior["state"])) < 0.01)):
            self.pending_completion = None
            return True
        self.pending_completion = dict(scope=scope, frame=self.current_frame, hint_revision=self.hint_revision,
                                       chunks=self.total_chunks, evidence=evidence, requested_s=time.monotonic(),
                                       state=np.asarray(obs["state"]).tolist())
        self.log("completion_pending", self.pending_completion)
        return False

    def infer(self, obs):
        observation_started = time.monotonic()
        if self.finished:
            raise SessionEnded("Session closed")
        if self.task is not None and self.task != obs["prompt"]:
            self.stop("Global task changed")
            raise SessionEnded("Start a new session for a new global task")
        self.task = obs["prompt"]
        self.observations += 1
        views = {k: rgb(v) for k, v in obs["images"].items()}
        current = rgb(obs.get("foreact_image", views["cam_high"]))
        obs = dict(obs, foreact_image=current)
        state = np.asarray(obs["state"])
        if state.shape != (14,) or not np.isfinite(state).all():
            raise ValueError("Invalid observed joint state")
        camera = obs.get("execution_evidence", {}).get("telemetry", {}).get("sensors", {}).get("cam_high", {})
        frame = str((camera.get("source_stamp_s"), camera.get("receive_monotonic_s"))) if camera else "observation_" + str(self.observations)
        self.current_frame = frame
        self.log("observation", dict(index=self.observations, state=state.tolist(), image=self.memory.picture(current),
                                     execution_evidence=obs.get("execution_evidence", {})))
        if self.first_view is None:
            self.first_view = current.copy()
        events = self.monitor.update(obs, frame_id=frame, observation=self.observations, attempt=self.attempt,
                                     hint_revision=self.hint_revision, goal_letter=self.goal_letter if self.attempt else None,
                                     hints=self.hints if self.attempt else {})
        for event in events:
            self.log("monitor", event)
        self.event_history = (self.event_history + events)[-24:]
        hard = [event for event in events if event["severity"] == "hard_stop"]
        if hard:
            self.stop("Execution fault: " + hard[0]["type"])
            raise SessionEnded("Execution fault: " + hard[0]["type"])
        if self.mode == "live" and sensor_health(obs.get("execution_evidence", {}).get("telemetry", {}))["status"] != "fresh":
            self.stop("Execution fault: missing sensor freshness metadata")
            raise SessionEnded("Execution fault: missing sensor freshness metadata")
        if self.total_chunks >= self.max_total_chunks:
            self.stop("Session action budget exhausted")
            raise SessionEnded("Session action budget exhausted")
        feedback = list(events)
        if self.attempt and self.chunks >= self.max_chunks:
            self.close_attempt("timeout", "Attempt action budget exhausted; not a semantic failure verdict")
            feedback.append({"type": "ATTEMPT_BUDGET_EXHAUSTED"})
        if self.pending_completion and self.pending_completion["frame"] == frame:
            return {"resample": True, "reason": "Wait for a new camera observation before confirmation"}
        pending = self.pending_action
        if pending:
            if pending["frame"] == frame:
                return {"resample": True, "reason": "Wait for a fresh observation after main-agent reasoning"}
            self.pending_action = None
            image_delta = (float(np.mean(np.abs(current.astype(float) - pending["image"]))) / 255
                           if current.shape == pending["image"].shape else 1.0)
            state_delta = float(np.max(np.abs(state - pending["state"])))
            if image_delta < 0.03 and state_delta < 0.025 and pending["revision"] == self.hint_revision and not events:
                return self.execute(obs)
            feedback.append({"type": "SCENE_CHANGED_DURING_REASONING", "image_delta": image_delta,
                             "state_delta": state_delta, "requires_main_assessment": True})
        conflict = self.attempt and self.hints.get("subtask") not in (None, f"construct letter '{self.goal_letter}'")
        if self.attempt and not feedback and self.chunks < self.next_check and not self.pending_completion and not conflict:
            return self.execute(obs)
        previous_assessment = self.last_assessment
        self.last_assessment = dict(frame=frame, observation=self.observations, chunks=self.total_chunks, image=current.copy())
        self.log("assessment_checkpoint", dict(frame_id=frame, observation=self.observations,
                                               total_chunks=self.total_chunks, attempt_chunks=self.chunks if self.attempt else 0))
        calls = []
        for _ in range(12):
            key = self.goal_key if self.attempt else ""
            execution = dict(obs.get("execution_evidence", {}))
            if "samples" in execution:
                execution["samples"] = execution["samples"][-3:]
            context = dict(task=self.task, goal=self.goal if self.attempt else "", current_frame=frame,
                           completed_letters=self.ledger, events=feedback,
                           recent_events=self.event_history, recent=self.recent[-5:],
                           selected=self.selected if self.attempt else [], generated=list(self.hints) if self.attempt else [],
                           text_hints={k: v for k, v in self.hints.items() if k != "subgoal"} if self.attempt else {},
                           hint_revision=self.hint_revision, execution_evidence=execution,
                           attempt_chunks=self.chunks if self.attempt else 0,
                           remaining_attempt_chunks=self.max_chunks - self.chunks if self.attempt else self.max_chunks,
                           remaining_session_chunks=self.max_total_chunks - self.total_chunks,
                           checkpoint=dict(initial_interval_chunks=self.verify_every,
                                           next_check_at_attempt_chunk=self.next_check if self.attempt else None,
                                           chunks_since_previous_assessment=self.total_chunks - previous_assessment["chunks"] if previous_assessment else None,
                                           previous_frame=previous_assessment["frame"] if previous_assessment else None),
                           completion_pending=self.pending_completion, calls=calls[-5:], state=state.tolist(),
                           memory=self.memory.recall(self.task, key, self.mode, self.run, self.memory.signature(state, current)),
                           skills=self.memory.skills(self.task, key))
            if self.fixed_modes is not None:
                context["fixed_modes_required_for_start"] = self.fixed_modes
            if self.trial_skill is not None:
                context["candidate_trial_id"] = self.trial_skill
            decision_views = {**views, "cam_high": current, **self.inspection_views}
            if previous_assessment and previous_assessment["frame"] != frame:
                decision_views["previous main-agent assessment"] = previous_assessment["image"]
            if self.attempt:
                decision_views["attempt start"] = self.before
                if "subgoal" in self.hints:
                    decision_views["generated subgoal"] = self.hints["subgoal"]
            choice = self.ask(PLANNER, context, decision_views)
            if isinstance(choice.get("arguments"), dict):
                choice = {**choice["arguments"], **{k: v for k, v in choice.items() if k != "arguments"}}
            calls.append(choice)
            self.log("choice", dict(choice, grounded_frame=frame))
            op = choice.get("action")
            try:
                if op == "finish":
                    reason = str(choice.get("reason", "main agent finished"))
                    if choice.get("outcome") == "succeeded":
                        if not self._confirm("task", choice, obs):
                            return {"resample": True, "wait_seconds": 0.3, "reason": "Main agent requested final confirmation"}
                        if self.attempt:
                            self.close_attempt("succeeded", choice["letters"][self.goal_letter])
                        self.ledger = {k: dict(evidence=v, frame_id=frame) for k, v in choice["letters"].items()}
                        self.log("task_outcome", dict(status="succeeded", actor="main",
                                                     evidence=choice["evidence"], letters=choice["letters"]))
                    else:
                        self.log("task_outcome", dict(status="stopped", actor="main", evidence=reason))
                    self.planner_finished = True
                    self.stop(reason)
                    raise SessionEnded(reason)
                if op == "observe":
                    return {"resample": True, "reason": "Main agent requested a new observation"}
                if op == "start":
                    self.start(choice.get("goal"), choice.get("modes"), obs, choice.get("letter"))
                elif not self.attempt:
                    raise ValueError("Start an attempt first")
                elif op in ("generate", "refresh"):
                    selected = modes(choice.get("modes"), self.selected)
                    old = {k: self.hints.get(k) for k in selected}
                    try:
                        self.generate(selected, obs)
                    except (RuntimeError, OSError, ValueError) as error:
                        self.log("generator_error", dict(modes=selected, error=str(error)))
                        feedback.append({"unavailable": selected, "reason": str(error)})
                        continue
                    feedback.append({"generated": selected, "identical_to_previous": [
                        k for k in selected if old[k] is not None and np.array_equal(old[k], self.hints[k])]})
                elif op == "check":
                    feedback.append(self.inspect(obs))
                elif op == "skill":
                    feedback.extend(self.skill(choice.get("id"), obs))
                elif op == "retry":
                    status = "abandoned"
                    if choice.get("outcome") == "failed":
                        if choice.get("observed_frame") != frame or not choice.get("evidence"):
                            raise ValueError("A semantic failure needs current observed_frame and evidence")
                        status = "failed"
                    self.close_attempt(status, str(choice.get("evidence", choice.get("reason", "requested retry"))))
                elif op == "complete":
                    if not self._confirm(self.goal_key, choice, obs):
                        return {"resample": True, "wait_seconds": 0.3, "reason": "Main agent requested letter confirmation"}
                    self.ledger[self.goal_letter] = dict(evidence=choice["evidence"], frame_id=frame)
                    self.log("task_state", dict(actor="main", completed_letters=self.ledger))
                    self.close_attempt("succeeded", choice["evidence"])
                elif op == "execute":
                    interval = choice.get("next_check_in_chunks")
                    interval = interval if type(interval) is int and interval > 0 else self.verify_every
                    self.next_check = self.chunks + min(interval, self.max_chunks - self.chunks)
                    self.pending_completion = None
                    if self.mode != "replay" and time.monotonic() - observation_started > 1.0:
                        self.pending_action = dict(frame=frame, image=current.copy(), state=state.copy(), revision=self.hint_revision)
                        return {"resample": True, "reason": "Refresh the observation after main-agent reasoning"}
                    return self.execute(obs)
                else:
                    raise ValueError("Unknown action")
            except ValueError as exc:
                feedback.append({"tool_error": str(exc)})
                self.log("tool_error", feedback[-1])
        self.stop("Main-agent tool-call budget exhausted")
        raise SessionEnded("Main-agent tool-call budget exhausted")

    def execute(self, obs):
        if set(self.hints) != set(self.selected):
            raise ValueError("Generate the complete selected subset before execution")
        label = self.hints.get("subtask")
        if label and label != f"construct letter '{self.goal_letter}'":
            raise ValueError("Semantic hint conflicts with active letter; refresh or retry with a compatible subset")
        started = time.monotonic()
        result = self.tools.predict(obs, self.hints)
        self.chunks += 1
        self.total_chunks += 1
        self.log("prediction", dict(n=self.chunks, total=self.total_chunks, observation=self.observations,
                                    hint_revision=self.hint_revision, ms=round(1000 * (time.monotonic() - started)),
                                    actions=np.asarray(result["actions"]).tolist(),
                                    raw_actions=np.asarray(result.get("raw_actions", result["actions"])).tolist(),
                                    postprocess=result.get("action_postprocess", {})))
        return result
