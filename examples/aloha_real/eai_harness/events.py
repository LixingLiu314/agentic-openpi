"""Local execution faults and hint contracts; visual judgments belong to the main agent."""

import hashlib
import re

import numpy as np

from .execution import sensor_health


class EventMonitor:
    def __init__(self):
        self.last = {}

    def update(self, obs, *, frame_id, observation, attempt, hint_revision, goal_letter=None, hints=None):
        output = []

        def emit(kind, evidence, *, severity="decision", key=None, cooldown=4):
            key = key or kind
            if observation - self.last.get(key, -100) < cooldown:
                return
            self.last[key] = observation
            output.append({"id": hashlib.sha256(f"{attempt}:{observation}:{key}".encode()).hexdigest()[:16],
                           "type": kind, "severity": severity, "frame_id": frame_id,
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
        return output
