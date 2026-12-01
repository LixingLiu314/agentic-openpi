"""Model/GUI bridge for native RPent tools; no planner or model-agent loop."""

import hashlib
import json
import threading
import time
import uuid

import numpy as np

from .execution import sensor_health
from .harness import Harness, SessionEnded
from .tools import rgb
from .action_postprocess import VERSION as ACTION_ADAPTER


class RpentBridge:
    """Serialize RPent commands against the GUI's observation/action handshake."""

    def __init__(
        self,
        tools,
        memory,
        *,
        check_every=4,
        max_chunks=64,
        max_total_chunks=192,
        fixed_modes=None,
        timeout=180,
        experience_profile="default",
    ):
        self.tools, self.memory = tools, memory
        native = getattr(tools, "native", None)
        identity = getattr(native, "metadata", {"models": "unidentified"})
        self.model_profile = hashlib.sha256(
            json.dumps(
                dict(models=identity, action_adapter=ACTION_ADAPTER, experiment=experience_profile),
                sort_keys=True,
                default=str,
                allow_nan=False,
            ).encode()
        ).hexdigest()
        self.settings = dict(
            verify_every=check_every,
            max_chunks=max_chunks,
            max_total_chunks=max_total_chunks,
            fixed_modes=fixed_modes,
        )
        self.timeout = timeout
        self.cv = threading.Condition(threading.RLock())
        self.operation = threading.Lock()
        self.session = self.state = self.obs = self.frame = None
        self.sequence = 0
        self.resample = False
        self.wait_seconds = 0
        self.pending = None
        self.ids = {}
        self.active_ids = {}
        self.condition_frames = {}
        self.reasoning_review = None
        self.review_images = {}
        self.last_agent_image = None
        self.agent_success = False
        self.owner = None
        self.completed_windows = 0

    def _wait(self, predicate, deadline):
        while not predicate():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("RPent bridge timed out waiting for the GUI")
            self.cv.wait(min(remaining, 0.2))

    def _stop(self, reason):
        self._invalidate_review()
        if self.state and not self.state.finished:
            self.state.stop(reason)
        if self.pending:
            self.pending["error"] = reason
        self.cv.notify_all()

    def disconnect(self, session):
        with self.cv:
            if session == self.session:
                self._stop("GUI disconnected")

    def infer(self, obs, *, session, sequence, mode):
        """Called by the GUI after each completed execution window, or resample."""
        with self.cv:
            if session != self.session:
                if sequence != 1:
                    raise ValueError("A new GUI session must start at sequence 1")
                self._stop("GUI started a new session")
                self.session, self.sequence = session, 0
                self.state = Harness(None, self.tools, self.memory, mode=mode, **self.settings)
                self.ids, self.active_ids, self.pending = {}, {}, None
                self.condition_frames = {}
                self._invalidate_review()
                self.last_agent_image = None
                self.agent_success = False
                self.owner = None
                self.completed_windows = 0
                self.resample = False
            if sequence != self.sequence + 1 or mode != self.state.mode:
                raise ValueError("Out-of-order observation or changed execution mode")
            self.sequence = sequence
            state = self.state
            if state.task is not None and state.task != obs["prompt"]:
                self._stop("Global task changed")
            state.task = obs["prompt"]
            state.observations += 1
            q = np.asarray(obs["state"])
            if q.shape != (14,) or not np.isfinite(q).all():
                self._stop("Invalid native14 observation")
                raise ValueError("Expected a finite native14 observation")
            camera = (
                obs.get("execution_evidence", {})
                .get("telemetry", {})
                .get("sensors", {})
                .get("cam_high", {})
            )
            self.frame = (
                str((camera.get("source_stamp_s"), camera.get("receive_monotonic_s")))
                if camera.get("source_stamp_s") is not None
                or camera.get("receive_monotonic_s") is not None
                else f"{session}:{sequence}"
            )
            state.current_frame = self.frame
            self.obs = {
                **obs,
                "foreact_image": rgb(obs.get("foreact_image", obs["images"]["cam_high"])),
            }
            state.log(
                "observation",
                dict(
                    index=state.observations,
                    frame_id=self.frame,
                    sequence=sequence,
                    image=self.memory.picture(self.obs["foreact_image"]),
                    state=q.tolist(),
                    execution_evidence=obs.get("execution_evidence", {}),
                ),
            )
            events = state.monitor.update(
                obs,
                frame_id=self.frame,
                observation=state.observations,
                attempt=state.attempt,
                hint_revision=state.hint_revision,
                goal_letter=state.goal_letter if state.attempt else None,
                hints=state.hints if state.attempt else {},
            )
            for event in events:
                state.log("monitor", event)
                if event["severity"] == "hard_stop":
                    self._stop("Execution fault: " + event["type"])
            if (
                mode == "live"
                and sensor_health(obs.get("execution_evidence", {}).get("telemetry", {}))["status"]
                != "fresh"
            ):
                self._stop("Execution fault: missing sensor freshness metadata")
            pending = self.pending
            if pending and pending["waiting"] and sequence > pending["sent_at"]:
                pending["done"] += 1
                self.completed_windows += 1
                pending["waiting"] = False
                if pending["done"] == pending["count"]:
                    self.pending = None
                    state.log(
                        "assessment_checkpoint",
                        dict(
                            actor="rpent",
                            total_chunks=state.total_chunks,
                            completed_chunk_windows=pending["done"],
                            frame_id=self.frame,
                        ),
                    )
            self.cv.notify_all()
            while True:
                if state is not self.state or state.finished:
                    return dict(stop="RPent session ended", finished=state.planner_finished)
                if self.resample:
                    self.resample = False
                    return dict(
                        resample=True,
                        wait_seconds=self.wait_seconds,
                        reason="Native RPent requested a fresh observation",
                    )
                pending = self.pending
                if pending and not pending["waiting"]:
                    if pending["done"] == 0:
                        image = self.obs["foreact_image"]
                        prior = pending["image"]
                        delta = (
                            float(np.mean(np.abs(image.astype(float) - prior))) / 255
                            if image.shape == prior.shape
                            else 1.0
                        )
                        pose_delta = float(np.max(np.abs(q - pending["state"])))
                        if delta >= 0.03 or pose_delta >= 0.025:
                            self._invalidate_review()
                            self._prepare_review()
                            pending["error"] = (
                                "Observation changed during planning; inspect the new images before executing"
                            )
                            self.pending = None
                            self.cv.notify_all()
                            continue
                    if (
                        state.total_chunks >= state.max_total_chunks
                        or state.chunks >= state.max_chunks
                    ):
                        self._stop("Action budget exhausted")
                        continue
                    try:
                        result = state.execute(self.obs)
                    except Exception:
                        self._stop("Unified VLA inference failed")
                        raise
                    pending["waiting"], pending["sent_at"] = True, sequence
                    return dict(
                        result,
                        attempt=state.attempt,
                        selected=state.selected,
                        hint_revision=state.hint_revision,
                        events=events,
                        task_state=state.ledger,
                        conditioning=dict(
                            subtask=state.hints.get("subtask", ""),
                            traj_cot=state.hints.get("traj", ""),
                            subgoal_images={"cam_high": state.hints["subgoal"]}
                            if "subgoal" in state.hints
                            else {},
                        ),
                    )
                self.cv.wait(0.2)

    def _fresh(self, deadline, wait_seconds=0):
        session, state = self.session, self.state
        before = self.sequence
        self.resample, self.wait_seconds = True, wait_seconds
        self.cv.notify_all()
        self._wait(
            lambda: self.session != session or self.sequence > before or state.finished, deadline
        )
        if self.session != session or state.finished:
            raise SessionEnded("GUI session ended while refreshing observation")

    def _invalidate_review(self):
        self.reasoning_review = None
        self.review_images = {}

    def _prepare_review(self):
        """Package evidence only; the main RPent agent supplies the semantic verdict."""
        state = self.state
        if (
            self.reasoning_review is not None
            or not state.attempt
            or set(self.active_ids) != set(state.selected)
        ):
            return
        from examples.aloha_real.eval_gui.trajectory_visualizer import render_trajectory_overlay

        hints, views = {}, {}
        for kind in state.selected:
            observation, source = state.sources[kind]
            label = f"reasoning source: {kind}"
            views[label] = (state.traj_frame if kind == "traj" else source).copy()
            detail = dict(
                condition_id=self.active_ids[kind],
                source_frame=self.condition_frames[kind],
                source_observation=observation,
                source_image=label,
            )
            if kind == "subgoal":
                views["generated visual condition"] = state.hints[kind].copy()
                detail["generated_image"] = "generated visual condition"
            else:
                detail["text"] = state.hints[kind]
            if kind == "traj":
                label = "reasoning trajectory on its source image"
                views[label] = render_trajectory_overlay(
                    state.traj_frame, state.hints[kind], title="PaliGemma trajectory"
                )
                detail["trajectory_overlay"] = label
            hints[kind] = detail
        self.review_images = views
        self.reasoning_review = dict(
            review_id=uuid.uuid4().hex,
            session=self.session,
            attempt_id=state.attempt,
            condition_ids=dict(self.active_ids),
            observed_frame=self.frame,
            verdict="pending",
            evidence={},
            required_evidence=["scene", *state.selected]
            + (["cross_modal"] if len(state.selected) > 1 else []),
            hints=hints,
            label_source="main_agent_assessment",
            independently_verified=False,
        )
        state.log("reasoning_review_bundle", self.reasoning_review)

    def _review_reasoning(self, params):
        review = self.reasoning_review
        if review is None or params.get("review_id") != review["review_id"]:
            raise ValueError(
                "Inspect the current reasoning_review bundle before submitting its review_id"
            )
        identifiers = params.get("condition_ids")
        if (
            not isinstance(identifiers, list)
            or len(identifiers) != len(self.active_ids)
            or set(identifiers) != set(self.active_ids.values())
            or review["condition_ids"] != self.active_ids
        ):
            raise ValueError(
                "Consistency review must cover the exact current selected condition IDs"
            )
        if (
            params.get("observed_frame") != review["observed_frame"]
            or self.frame != review["observed_frame"]
        ):
            raise ValueError(
                "Consistency review needs its exact inspected observed_frame; call observe again"
            )
        verdict, evidence = params.get("verdict"), params.get("evidence")
        if verdict not in ("consistent", "conflict", "uncertain"):
            raise ValueError("Consistency verdict must be consistent, conflict or uncertain")
        if (
            not isinstance(evidence, dict)
            or set(evidence) != set(review["required_evidence"])
            or any(
                not isinstance(value, str) or not value.strip() or len(value) > 1600
                for value in evidence.values()
            )
        ):
            raise ValueError(
                "Provide nonempty visual evidence (at most 1600 characters each) for scene, every selected mode, and cross_modal when multiple modes are selected"
            )
        if review["verdict"] != "pending":
            if verdict != review["verdict"] or evidence != review["evidence"]:
                raise ValueError(
                    "A submitted review is immutable; refresh conditions or observe for a new review"
                )
            return
        review.update(verdict=verdict, evidence=dict(evidence))
        self.state.log("reasoning_review", dict(review))

    def snapshot(self, record_assessment=False):
        state = self.state
        views = {name: rgb(value).copy() for name, value in self.obs["images"].items()}
        views["cam_high"] = self.obs["foreact_image"].copy()
        if self.last_agent_image is not None:
            views["previous main-agent assessment"] = self.last_agent_image.copy()
        if state.attempt:
            views["attempt start"] = state.before.copy()
        if self.reasoning_review is not None and self.reasoning_review["verdict"] != "consistent":
            views.update({key: value.copy() for key, value in self.review_images.items()})
        if record_assessment:
            self.last_agent_image = self.obs["foreact_image"].copy()
        return dict(
            session=self.session,
            current_frame=self.frame,
            images=views,
            task=state.task,
            execution_mode=state.mode,
            model_profile=self.model_profile,
            run_id=state.run,
            attempt_id=state.attempt,
            recent_outcomes=self.memory.recent_outcomes(state.run),
            goal=state.goal if state.attempt else None,
            selected=state.selected if state.attempt else [],
            condition_ids=dict(self.active_ids),
            reasoning_review=self.reasoning_review,
            completed_letters=state.ledger,
            completion_pending=state.pending_completion,
            total_chunks=state.total_chunks,
            completed_gui_windows=self.completed_windows,
            attempt_chunks=state.chunks if state.attempt else 0,
            initial_interval_chunks=state.verify_every,
            remaining_session_chunks=state.max_total_chunks - state.total_chunks,
            execution_evidence=self.obs.get("execution_evidence", {}),
            agent_claimed_success=self.agent_success,
        )

    def call(self, method, params, session=None, planner=None):
        """Execute a fixed, session-bound command set from RPent's toolkit."""
        if method == "abort":
            with self.cv:
                if session is None or session != self.session:
                    raise ValueError("Cancellation needs the exact active GUI session")
                if planner != self.owner:
                    raise ValueError("Only the owning RPent planner can cancel this session")
                self._stop("RPent planner closed or cancelled")
                return self.snapshot()
        with self.operation, self.cv:
            deadline = time.monotonic() + self.timeout
            self._wait(lambda: self.obs is not None, deadline)
            if session is not None and session != self.session:
                raise ValueError("RPent command belongs to an obsolete GUI session")
            if (
                planner is not None
                and self.owner is None
                and method == "snapshot"
                and session is None
            ):
                self.owner = planner
            if planner != self.owner:
                raise ValueError("The GUI session is owned by another RPent planner")
            state = self.state
            if state.finished and method not in ("snapshot", "finish"):
                raise SessionEnded("RPent GUI session already ended")
            if state.finished and method == "finish" and params.get("status") == "success":
                raise SessionEnded("A stopped execution cannot be relabeled as success")
            state.log("rpent_tool", dict(method=method, params=params, frame_id=self.frame))
            if method == "observe":
                self._fresh(deadline, 0.3 if state.pending_completion else 0)
                self._invalidate_review()
                self._prepare_review()
            elif method == "snapshot":
                pass
            elif method == "start_attempt":
                state.start(params["goal"], params["modes"], self.obs, params["letter"])
                state.log(
                    "selection",
                    dict(
                        reason=params.get("selection_reason", ""),
                        experience_version=params.get("experience_version", ""),
                    ),
                )
                self.ids, self.active_ids = {}, {}
                self.condition_frames = {}
                self._invalidate_review()
            elif method == "generate":
                if not state.attempt:
                    raise ValueError("Start an attempt before generating conditions")
                self._fresh(deadline)
                self._invalidate_review()
                kind = params["kind"]
                state.generate([kind], self.obs)
                identifier = uuid.uuid4().hex
                self.ids[identifier] = (kind, state.attempt)
                self.active_ids[kind] = identifier
                self.condition_frames[kind] = self.frame
                self._prepare_review()
                result = self.snapshot()
                result.update(condition_id=identifier, kind=kind, source_frame=self.frame)
                if kind == "subgoal":
                    result["images"]["generated visual condition"] = state.hints[kind].copy()
                else:
                    result["condition_text"] = state.hints[kind]
                return result
            elif method == "review_reasoning":
                self._review_reasoning(params)
            elif method == "execute":
                identifiers = params["condition_ids"]
                if (
                    not state.attempt
                    or not isinstance(identifiers, list)
                    or not identifiers
                    or len(set(identifiers)) != len(identifiers)
                ):
                    raise ValueError(
                        "Execution requires a current attempt and distinct condition IDs"
                    )
                chosen = []
                for identifier in identifiers:
                    kind, attempt = self.ids.get(identifier, (None, None))
                    if attempt != state.attempt or self.active_ids.get(kind) != identifier:
                        raise ValueError("Unknown, replaced or obsolete condition ID")
                    chosen.append(kind)
                if set(chosen) != set(state.selected):
                    raise ValueError("Condition IDs must match the locked nonempty modality subset")
                label = state.hints.get("subtask")
                if label and label != f"construct letter '{state.goal_letter}'":
                    raise ValueError("Semantic hint conflicts with the active letter")
                review = self.reasoning_review
                if (
                    review is None
                    or review["verdict"] != "consistent"
                    or review["condition_ids"] != self.active_ids
                    or review["attempt_id"] != state.attempt
                    or review["session"] != self.session
                ):
                    raise ValueError(
                        "Main agent must review current reasoning conditions as consistent before execution; inspect reasoning_review and call review_reasoning"
                    )
                count = params.get("chunks")
                count = state.verify_every if count is None else count
                if type(count) is not int or count < 1:
                    raise ValueError("chunks must be a positive integer")
                count = min(
                    count,
                    state.max_chunks - state.chunks,
                    state.max_total_chunks - state.total_chunks,
                )
                if count < 1:
                    raise ValueError("Action budget exhausted; retry or finish")
                pending = dict(
                    count=count,
                    done=0,
                    waiting=False,
                    sent_at=0,
                    error=None,
                    image=self.obs["foreact_image"].copy(),
                    state=np.asarray(self.obs["state"]).copy(),
                )
                self.pending = pending
                state.pending_completion = None
                self.resample, self.wait_seconds = True, 0
                self.cv.notify_all()
                try:
                    self._wait(
                        lambda: (
                            pending["done"] == count
                            or pending["error"]
                            or state.finished
                            or state is not self.state
                        ),
                        deadline,
                    )
                except TimeoutError:
                    self._stop("GUI execution acknowledgement timed out")
                    raise
                if pending["error"] or state.finished or state is not self.state:
                    raise RuntimeError(pending["error"] or "GUI session changed or stopped")
            elif method == "retry":
                evidence = params["evidence"]
                if not state.attempt or not isinstance(evidence, str) or not evidence.strip():
                    raise ValueError("Retry needs an active attempt and visual evidence")
                if params.get("observed_frame") != self.frame:
                    raise ValueError("Retry needs the exact current observed_frame")
                kind = params.get("failure_kind", "unknown")
                status = (
                    "timeout"
                    if kind == "budget"
                    else "interrupted"
                    if kind in ("transport", "sensor")
                    else "failed"
                    if params.get("failed")
                    else "abandoned"
                )
                state.close_attempt(status, evidence)
                self.ids, self.active_ids = {}, {}
                self.condition_frames = {}
                self._invalidate_review()
            elif method in ("complete_letter", "finish"):
                success = method == "complete_letter" or params.get("status") == "success"
                if success:
                    if method == "complete_letter" and not state.attempt:
                        raise ValueError("Letter completion requires an active attempt")
                    scope = state.goal_key if method == "complete_letter" else "task"
                    if not state._confirm(scope, params, self.obs):
                        self._fresh(deadline, 0.3)
                        return self.snapshot()
                    if method == "complete_letter":
                        state.ledger[state.goal_letter] = dict(
                            evidence=params["evidence"], frame_id=self.frame
                        )
                        state.close_attempt("succeeded", params["evidence"])
                        self.ids, self.active_ids = {}, {}
                        self.condition_frames = {}
                        self._invalidate_review()
                    else:
                        state.ledger = {
                            key: dict(evidence=value, frame_id=self.frame)
                            for key, value in params["letters"].items()
                        }
                if method == "finish":
                    if success and state.attempt:
                        state.close_attempt("succeeded", params["letters"][state.goal_letter])
                    self.agent_success = success
                    state.planner_finished = True
                    self._stop(params["summary"])
                    return dict(
                        self.snapshot(),
                        _finish=True,
                        status=params["status"],
                        summary=params["summary"],
                    )
            elif method == "abort":
                self._stop("RPent planner closed or cancelled")
            else:
                raise ValueError("Unsupported RPent bridge method")
            return self.snapshot(record_assessment=method == "snapshot")
