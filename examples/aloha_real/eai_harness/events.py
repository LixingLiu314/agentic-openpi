"""Measurements and candidate events. Only the main agent commits task outcomes."""

from collections import deque
import hashlib
import re

import numpy as np

from .execution import sensor_health


class EventMonitor:
    def __init__(self):
        self.last = {}
        self.stability = {k: 0 for k in "EAI"}
        self.frames = deque(maxlen=7)
        self.previous_grippers = None
        self.last_frame = None
        self.protected = {}
        self.announced = set()
        self.absent = {k: 0 for k in "EAI"}
        self.task_announced = False
        self.task_absent = 0

    def protect(self, letter, scene):
        ids = set(scene["letters"][letter]["strokes"].values()) - {None}
        self.protected[letter] = [s for s in scene["segments"] if s["id"] in ids]
        self.announced.add(letter)

    def update(self, obs, scene, *, observation, attempt, hint_revision, goal_letter=None, hints=None):
        output = []

        def emit(kind, evidence, *, severity="decision", key=None, cooldown=4):
            key = key or kind
            if observation - self.last.get(key, -100) < cooldown:
                return
            self.last[key] = observation
            output.append({"id": hashlib.sha256(f"{attempt}:{observation}:{key}".encode()).hexdigest()[:16],
                           "type": kind, "severity": severity, "frame_id": scene["frame_id"],
                           "attempt": attempt, "hint_revision": hint_revision, "evidence": evidence,
                           "candidate_only": severity != "hard_stop"})

        evidence = obs.get("execution_evidence", {})
        telemetry = evidence.get("telemetry", {})
        health = sensor_health(telemetry)
        if health["status"] == "stale":
            emit("SENSOR_STALE", health, severity="hard_stop", cooldown=0)
        transport = telemetry.get("transport") or {}
        if transport.get("failure"):
            emit("TRANSPORT_FAULT", transport, severity="hard_stop", cooldown=0)
        samples = [sample for sample in evidence.get("samples", []) if sample.get("published")]
        if len(samples) >= 12 and health["status"] == "fresh" and samples[-1]["monotonic_s"] - samples[0]["monotonic_s"] >= 0.5:
            observed = np.asarray([s["observed_after"] for s in samples], float)
            last_target = np.asarray(samples[-1]["target"], float)
            for i, side in enumerate(("left", "right")):
                joints = slice(7 * i, 7 * i + 6)
                if np.max(np.ptp(observed[:, joints], axis=0)) < 1e-4 and np.max(np.abs(last_target[joints] - observed[-1, joints])) > 0.025:
                    emit("TRACKING_FEEDBACK_FAULT", {"arm": side, "window_s": samples[-1]["monotonic_s"] - samples[0]["monotonic_s"],
                         "reason": "Measured feedback stayed flat despite actual published targets; transport/feedback diagnosis required"},
                         severity="hard_stop", cooldown=0)
        hint = (hints or {}).get("subtask")
        match = re.fullmatch(r"construct letter '([EAI])'", hint or "")
        if goal_letter and match and match.group(1) != goal_letter:
            emit("HINT_GOAL_CONFLICT", {"goal_letter": goal_letter, "generated_letter": match.group(1)},
                 key="hint_conflict:" + str(hint_revision))

        grippers = np.asarray(obs["state"], dtype=float)[[6, 13]]
        if self.previous_grippers is not None:
            for i, side in enumerate(("left", "right")):
                before, after = self.previous_grippers[i], grippers[i]
                if before < 0.035 <= 0.045 < after:
                    emit("RELEASE_CHECKPOINT", {"arm": side, "observed_opening_before": float(before),
                                               "observed_opening_after": float(after),
                                               "placement_confirmed": False}, key="release:" + side)
                    if goal_letter and scene["visibility"] == "clear" and not scene["letters"][goal_letter]["candidate"]:
                        emit("PLACEMENT_REVIEW_CANDIDATE", {"letter": goal_letter,
                             "not_confirmed_strokes": scene["letters"][goal_letter]["strokes"],
                             "reason": "Opening observed; geometry does not confirm the active letter. Inspect real images."},
                             key="placement:" + side)
                elif before > 0.045 >= 0.035 > after:
                    emit("GRASP_CHECKPOINT", {"arm": side, "observed_opening_before": float(before),
                                             "observed_opening_after": float(after),
                                             "grasp_confirmed": False}, key="grasp:" + side)
        self.previous_grippers = grippers.copy()

        fresh = scene["frame_id"] != self.last_frame
        self.last_frame = scene["frame_id"]
        if scene["visibility"] != "clear":
            self.stability = {k: 0 for k in "EAI"}
            self.frames.clear()
            emit("VISIBILITY_UNCERTAIN", {"reason": "Tabletop ROI is occluded, invalid or geometrically ambiguous"}, cooldown=8)
            return output
        for letter in "EAI":
            value = scene["letters"][letter]
            if fresh:
                self.stability[letter] = self.stability[letter] + 1 if value["candidate"] else 0
                self.absent[letter] = 0 if value["candidate"] else self.absent[letter] + 1
                if self.absent[letter] >= 3:
                    self.announced.discard(letter)
            if self.stability[letter] >= 2 and letter not in self.announced:
                emit("LETTER_COMPLETE_CANDIDATE", {"letter": letter, "strokes": value["strokes"], "score": value["score"]}, key="letter:" + letter)
                self.announced.add(letter)
        if fresh:
            self.task_absent = 0 if scene.get("task_candidate") else self.task_absent + 1
            if self.task_absent >= 3:
                self.task_announced = False
        if scene.get("task_candidate") and all(n >= 2 for n in self.stability.values()) and not self.task_announced:
            emit("TASK_COMPLETE_CANDIDATE", {"letters": scene["letters"]}, cooldown=8)
            self.task_announced = True
        for letter, strokes in self.protected.items():
            if letter == goal_letter:
                continue
            moved = []
            for old in strokes:
                nearby = [s for s in scene["segments"] if abs((s["angle"] - old["angle"] + 90) % 180 - 90) < 20]
                error = min((np.linalg.norm(np.asarray(s["center"]) - old["center"]) for s in nearby), default=float("inf"))
                if error > 0.20 * old["length"]:
                    moved.append(old["id"])
            if moved:
                emit("COMPLETED_STROKE_CHANGED", {"letter": letter, "unmatched_strokes": moved,
                                                   "possible_occlusion": True}, key="protected:" + letter)
        if fresh:
            self.frames.append({"scores": [scene["letters"][k]["score"] for k in "EAI"],
                                "centers": [s["center"] for s in scene["segments"]],
                                "published": evidence.get("published_steps"), "epoch": evidence.get("epoch")})
        if len(self.frames) == self.frames.maxlen:
            first, last = self.frames[0], self.frames[-1]
            published = (first["published"] is not None and last["published"] is not None
                         and first["epoch"] == last["epoch"] and last["published"] - first["published"] >= 100)
            score_delta = max(abs(a - b) for a, b in zip(first["scores"], last["scores"]))
            centers = first["centers"]
            displacement = max((min((np.linalg.norm(np.asarray(a) - b) for b in last["centers"]), default=1000)
                                for a in centers), default=1000)
            scale = max((s["length"] for s in scene["segments"]), default=1)
            if published and score_delta < 0.05 and displacement < 0.06 * scale:
                emit("NO_PROGRESS_CANDIDATE", {"published_steps_in_window": last["published"] - first["published"],
                                               "score_change": score_delta, "stick_motion_normalized": float(displacement / scale),
                                               "motion_acknowledged": False}, cooldown=7)
        return output
