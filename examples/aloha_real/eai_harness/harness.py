"""One session per rollout, one locked subset per subtask attempt."""

from concurrent.futures import ThreadPoolExecutor
import re
import time
import uuid
import numpy as np

from .agent import PLANNER, CHECK, VERIFY
from .tools import MODES, rgb, validate_hint


# Workers read the memory database independently. Session state and writes stay on the control thread.
_VERIFY_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="eai-verifier")
VERDICTS = ("progressing", "stalled", "succeeded", "failed", "uncertain")


def verify_snapshot(agent, context, pictures, memory):
    started = time.monotonic()
    try:
        context["memory"] = memory.verifier_memory(
            context["task"],
            context["goal_key"],
            context["execution_mode"],
            context["run"],
            memory.signature(context["state"], pictures["current cam_high"]),
        )
        reply = agent.ask(VERIFY, context, pictures)
        result = judgment(reply, VERDICTS)
        interval = reply.get("next_check_in_chunks")
        if type(interval) is int and interval > 0:
            result["next_check_in_chunks"] = interval
        reason = reply.get("schedule_reason")
        if isinstance(reason, str):
            result["schedule_reason"] = reason[:600]
    except Exception as exc:
        result = {"status": "uncertain", "evidence": "Verifier unavailable: " + type(exc).__name__, "error": True}
    return result, round(1000 * (time.monotonic() - started))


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
        self, agent, tools, memory, *, mode, verify_every=4, max_chunks=16, trial_skill=None, fixed_modes=None
    ):
        if mode not in ("live", "shadow", "replay") or not 1 <= verify_every <= max_chunks:
            raise ValueError("Invalid run configuration")
        self.agent, self.tools, self.memory = agent, tools, memory
        self.mode, self.verify_every, self.max_chunks = mode, verify_every, max_chunks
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
        self.verification = None
        self.previous_state = None
        self.previous_actions = None
        self.quiet = [0, 0]

    def ask(self, *args):
        started = time.monotonic()
        try:
            return self.agent.ask(*args)
        finally:
            role = {PLANNER: "planner", CHECK: "check", VERIFY: "verifier"}[args[0]]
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
            self.discard_verification()
            self.memory.outcome(
                self.run, self.attempt, self.task, self.goal_key, self.mode, self.selected, status, evidence
            )
            self.recent.append(dict(goal=self.goal, modes=self.selected, status=status, evidence=evidence))
            self.attempt = None

    def stop(self, reason):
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
        self.goal_key = "letter " + letter
        self.selected = modes(selected)
        if self.fixed_modes is not None and self.selected != self.fixed_modes:
            raise ValueError(f"This fixed-combination control requires modes {self.fixed_modes}")
        self.attempt = uuid.uuid4().hex
        self.goal, self.hints, self.sources, self.chunks = goal, {}, {}, 0
        self.previous_actions = None
        self.quiet = [0, 0]
        self.next_check = self.verify_every
        self.check_history = []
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
        if self.chunks and self.hints:
            self.discard_verification()
            self.next_check = min(self.next_check, self.chunks + 1)
        for kind in modes(selected, self.selected):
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
        if not self.hints:
            raise ValueError("Generate a hint before inspection")
        pictures = {"current cam_high": obs["foreact_image"]}
        detail = {}
        for k, v in self.hints.items():
            idx, source = self.sources[k]
            pictures[f"generation cam_high at observation {idx}"] = source
            detail[k] = {"source_observation": idx}
            if k == "subgoal":
                pictures["attempt start cam_high"] = self.before
                pictures["generated visual subgoal"] = v
            else:
                detail[k]["text"] = v
            if k == "traj":
                from examples.aloha_real.eval_gui.trajectory_visualizer import render_trajectory_overlay

                pictures["generated trajectory on original policy image"] = render_trajectory_overlay(
                    self.traj_frame, v
                )
        reply = self.ask(
            CHECK, dict(task=self.task, goal=self.goal, hints=detail, observation=self.observations), pictures
        )
        result = judgment(reply, ("compatible", "conflict", "uncertain"))
        if "subgoal" in self.hints:
            quality = reply.get("subgoal")
            allowed = {
                "next_step": ("useful", "unhelpful", "uncertain"),
                "sticks": ("preserved", "unexplained_change", "uncertain"),
                "strokes": ("preserved", "none_visible", "unexplained_change", "uncertain"),
            }
            if not isinstance(quality, dict):
                quality = {}
            result["subgoal"] = {
                k: quality[k] if quality.get(k) in values else "uncertain" for k, values in allowed.items()
            }
            findings = result["subgoal"].values()
            if "unhelpful" in findings or "unexplained_change" in findings:
                result["status"] = "conflict"
            elif "uncertain" in findings and result["status"] == "compatible":
                result["status"] = "uncertain"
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

    def discard_verification(self):
        if self.verification is not None:
            self.verification.cancel()
            self.verification = None

    def submit_verification(self, obs, views, motion):
        context = dict(
            scope="subtask",
            task=self.task,
            goal=self.goal,
            attempt=self.attempt,
            selected=list(self.selected),
            observed_chunk=self.chunks,
            remaining_chunks=self.max_chunks - self.chunks,
            joint_evidence=motion,
            recent_checks=self.check_history[-3:],
            recent_attempts=self.recent[-5:],
            run=self.run,
            execution_mode=self.mode,
            goal_key=self.goal_key,
            state=np.asarray(obs["state"]).tolist(),
        )
        pictures = {"attempt start": self.before, "current cam_high": obs["foreact_image"], **views}
        self.verify_chunk = self.chunks
        self.verify_observation = self.observations
        self.verification = _VERIFY_POOL.submit(
            verify_snapshot, self.agent, context, {k: np.array(v, copy=True) for k, v in pictures.items()}, self.memory
        )
        self.log("verify_submitted", dict(chunk=self.chunks, observation=self.observations))

    def take_verification(self):
        verdict, ms = self.verification.result()
        self.verification = None
        interval = verdict.pop("next_check_in_chunks", None)
        delay = min(interval or self.verify_every, max(0, self.max_chunks - self.verify_chunk))
        self.next_check = self.verify_chunk + delay
        verdict.update(
            observed_chunk=self.verify_chunk,
            observed_at=self.verify_observation,
            received_chunk=self.chunks,
            provisional=verdict["status"] in ("succeeded", "failed") and self.verify_chunk < self.chunks,
            requested_interval=interval,
            next_check_in_chunks=delay,
            next_check_at=self.next_check,
        )
        self.log("model_call", dict(role="verifier", model=getattr(self.agent, "model", None), ms=ms))
        self.log("verify", verdict)
        self.check_history.append(verdict)
        return verdict

    def check_progress(self, obs, views, motion):
        """Poll at chunk boundaries. Only a terminal decision or the budget can hold the next action."""
        at_limit = self.chunks >= self.max_chunks
        result = None
        if self.verification is not None and self.verification.done():
            result = self.take_verification()
        late_terminal = (
            result is not None
            and result["status"] in ("succeeded", "failed")
            and result["observed_chunk"] < self.chunks
        )
        if at_limit or late_terminal:
            # Movement since an older snapshot may have undone a stroke. Use the *current boundary*
            # observation already in hand; no GUI resampling or additional actions while finalizing.
            if result is not None and result["observed_chunk"] == self.chunks:
                return result
            self.discard_verification()
            self.submit_verification(obs, views, motion)
            return self.take_verification()
        if self.verification is None and self.chunks >= self.next_check:
            self.submit_verification(obs, views, motion)
        return result

    def infer(self, obs):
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
        self.log("observation", dict(index=self.observations, state=state.tolist(), image=self.memory.picture(current)))
        if self.first_view is None:
            self.first_view = current.copy()
        feedback = []
        motion = {}
        if self.previous_state is not None and self.previous_actions is not None:
            for i, side in enumerate(("left", "right")):
                joints = slice(7 * i, 7 * i + 6)
                delta = float(np.max(np.abs(state[joints] - self.previous_state[joints])))
                gap = float(np.max(np.abs(self.previous_actions[0, joints] - self.previous_state[joints])))
                self.quiet[i] = self.quiet[i] + 1 if delta < 1e-4 and gap > 0.025 else 0
                motion[side] = dict(
                    observed_joint_delta_rad=delta,
                    first_prediction_delta_rad=gap,
                    consecutive_flat_samples=self.quiet[i],
                )
        anomaly = any(n >= 2 for n in self.quiet)
        if anomaly:
            feedback.append({"event": "flat_joint_feedback", "arms": motion})
            self.log("monitor", feedback[-1])
            if self.mode == "live":
                reason = "Repeated unchanged joint feedback despite changing predicted target; inspect robot transport"
                self.stop(reason)
                raise SessionEnded(reason)
        if self.attempt and self.chunks:
            verdict = self.check_progress(obs, views, motion)
            if verdict:
                feedback.append(verdict)
                if verdict["status"] in ("succeeded", "failed"):
                    self.close_attempt(verdict["status"], verdict["evidence"])
                elif self.chunks >= self.max_chunks:
                    self.close_attempt("timeout", verdict["evidence"])
                elif verdict["status"] == "progressing" and not anomaly:
                    return self.execute(obs)
            elif not anomaly:
                return self.execute(obs)
        calls = []
        for _ in range(12):
            goal = self.goal if self.attempt else ""
            key = self.goal_key if self.attempt else ""
            context = dict(
                task=self.task,
                goal=goal,
                recent=self.recent[-5:],
                feedback=feedback,
                selected=self.selected if self.attempt else [],
                generated=list(self.hints) if self.attempt else [],
                calls=calls[-5:],
                text_hints={k: v for k, v in self.hints.items() if k != "subgoal"} if self.attempt else {},
                memory=self.memory.recall(self.task, key, self.mode, self.run, self.memory.signature(state, current)),
                skills=self.memory.skills(self.task, key),
                state=state.tolist(),
            )
            if self.fixed_modes is not None:
                context["fixed_modes_required_for_start"] = self.fixed_modes
            if self.trial_skill is not None:
                context["candidate_trial_id"] = self.trial_skill
            decision_views = dict(views)
            if self.attempt and "subgoal" in self.hints:
                decision_views["generated subgoal"] = self.hints["subgoal"]
            choice = self.ask(PLANNER, context, decision_views)
            args = choice.get("arguments")
            if isinstance(args, dict):
                choice = {**args, **{k: v for k, v in choice.items() if k != "arguments"}}
            calls.append(choice)
            op = choice.get("action")
            self.log("choice", choice)
            try:
                if op == "finish":
                    reason = str(choice.get("reason", "planner finished"))
                    if choice.get("outcome") == "succeeded":
                        final = judgment(
                            self.ask(
                                VERIFY,
                                {"scope": "task", "task": self.task, "goal": self.task},
                                {"start": self.first_view, "end": current},
                            ),
                            ("progressing", "stalled", "succeeded", "failed", "uncertain"),
                        )
                        self.log("task_verification", final)
                        if final["status"] != "succeeded":
                            feedback.append({"completion_not_verified": final})
                            continue
                        self.log("task_outcome", final)
                    else:
                        self.log("task_outcome", {"status": "stopped", "evidence": reason})
                    self.planner_finished = True
                    self.stop(reason)
                    raise SessionEnded(reason)
                if op == "start":
                    self.start(choice.get("goal"), choice.get("modes"), obs, choice.get("letter"))
                elif not self.attempt:
                    raise ValueError("Start an attempt first")
                elif op in ("generate", "refresh"):
                    selected = modes(choice.get("modes"), self.selected)
                    old = {k: self.hints.get(k) for k in selected}
                    try:
                        self.generate(selected, obs)
                    except (RuntimeError, OSError) as error:
                        self.log("generator_error", dict(modes=selected, error=str(error)))
                        feedback.append({"unavailable": selected, "reason": str(error)})
                        continue
                    identical = [k for k in selected if old[k] is not None and np.array_equal(old[k], self.hints[k])]
                    feedback.append({"generated": selected, "identical_to_previous": identical})
                elif op == "check":
                    feedback.append(self.inspect(obs))
                elif op == "skill":
                    feedback.extend(self.skill(choice.get("id"), obs))
                elif op == "retry":
                    self.close_attempt("abandoned", str(choice.get("reason", "requested retry")))
                elif op == "execute":
                    if set(self.hints) != set(self.selected):
                        raise ValueError("Generate the complete selected subset before execution")
                    return self.execute(obs)
                else:
                    raise ValueError("Unknown action")
            except ValueError as exc:
                feedback.append({"tool_error": str(exc)})
                self.log("tool_error", feedback[-1])
        self.stop("Planner tool-call budget exhausted")
        raise SessionEnded("Planner tool-call budget exhausted")

    def execute(self, obs):
        started = time.monotonic()
        result = self.tools.predict(obs, self.hints)
        self.chunks += 1
        self.previous_state = np.asarray(obs["state"]).copy()
        self.previous_actions = np.asarray(result["actions"]).copy()
        self.log(
            "prediction",
            dict(
                n=self.chunks,
                observation=self.observations,
                ms=round(1000 * (time.monotonic() - started)),
                actions=self.previous_actions.tolist(),
            ),
        )
        return result
