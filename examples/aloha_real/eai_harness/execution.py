"""Bounded, observation-grounded execution evidence; no robot or model imports."""

from collections import deque
import copy
import threading
import time

import numpy as np


SENSOR_KEYS = ("cam_high", "cam_left_wrist", "cam_right_wrist", "puppet_left_js", "puppet_right_js")


def sensor_health(telemetry, limit=1.0):
    sensors = telemetry.get("sensors", {})
    missing, stale = [], []
    for key in SENSOR_KEYS:
        value = sensors.get(key)
        if not value:
            missing.append(key)
            continue
        if type(value.get("receive_age_s")) not in (int, float):
            missing.append(key)
            continue
        ages = [value.get("receive_age_s"), value.get("source_age_s")]
        if any(isinstance(age, (float, int)) and (not np.isfinite(age) or age > limit or age < -0.1)
               for age in ages):
            stale.append(key)
    return {"status": "stale" if stale else "unknown" if missing else "fresh", "stale": stale, "missing": missing}


class ExecutionEvidence:
    """Records successful ROS publication, which is NOT an actuator acknowledgement."""

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.lock = threading.Lock()
        self.epoch = 0
        self.reset()

    def reset(self):
        with self.lock:
            self.epoch += 1
            self.published = 0
            self.samples = deque(maxlen=100)

    def record(self, target, before, after, *, published):
        target = np.asarray(target, dtype=float)
        qpos = np.asarray(after["qpos"], dtype=float)
        if target.shape != (14,) or qpos.shape != (14,) or not np.isfinite(target).all() or not np.isfinite(qpos).all():
            raise ValueError("Execution evidence requires finite native14 values")
        with self.lock:
            self.published += int(bool(published))
            self.samples.append({
                "monotonic_s": self.clock(), "published": bool(published),
                "target": target.tolist(), "before": np.asarray(before["qpos"], dtype=float).tolist(),
                "observed_after": qpos.tolist(), "sensors": copy.deepcopy(after.get("telemetry", {}).get("sensors", {})),
            })

    def snapshot(self):
        with self.lock:
            samples = copy.deepcopy(list(self.samples))
            result = {"version": 1, "epoch": self.epoch, "published_steps": self.published,
                      "publication_is_motion_ack": False, "samples": samples}
        if samples:
            q = np.asarray([s["observed_after"] for s in samples])
            result["observed_joint_range"] = np.ptp(q, axis=0).tolist()
            result["last_published_target"] = next((s["target"] for s in reversed(samples) if s["published"]), None)
        return result
