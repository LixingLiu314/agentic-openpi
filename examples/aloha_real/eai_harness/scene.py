"""Conservative 2D stick/letter evidence for the fixed tabletop EAI recording setup.

Geometry is a candidate observation, never a success verdict. No depth, grasp/contact
truth or learned OCR is invented. The configurable ROI must be checked for new scenes.
"""

from dataclasses import asdict, dataclass
import itertools
import math

import cv2
import numpy as np

from .tools import rgb


@dataclass(frozen=True)
class SceneConfig:
    roi: tuple = (0.20, 0.21, 0.72, 0.56)
    dark_threshold: int = 85
    min_length: float = 0.025
    max_length: float = 0.24
    max_width: float = 0.040
    e_gap: float = 0.52
    e_level_error: float = 0.25
    a_apex_gap: float = 0.48

    def __post_init__(self):
        if (len(self.roi) != 4 or not all(math.isfinite(x) and 0 <= x <= 1 for x in self.roi)
                or self.roi[0] >= self.roi[2] or self.roi[1] >= self.roi[3]):
            raise ValueError("ROI must be normalized x0,y0,x1,y1 within the camera image")
        if not 0 < self.dark_threshold < 255 or not 0 < self.min_length < self.max_length < 1:
            raise ValueError("Invalid stick detection bounds")


def angle_distance(a, b):
    return abs((a - b + 90) % 180 - 90)


def segment(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if (a[1], a[0]) > (b[1], b[0]):
        a, b = b, a
    vector = b - a
    return {"a": a, "b": b, "center": (a + b) / 2, "length": float(np.linalg.norm(vector)),
            "angle": math.degrees(math.atan2(vector[1], vector[0])) % 180}


def _merge(lines, width):
    merged = []
    for line in sorted(lines, key=lambda v: -v["length"]):
        for old in merged:
            direction = (old["b"] - old["a"]) / old["length"]
            normal = np.array([-direction[1], direction[0]])
            ends = np.array([old["a"], old["b"], line["a"], line["b"]])
            distance = abs(float(np.dot(line["center"] - old["center"], normal)))
            along = float(np.dot(line["center"] - old["center"], direction))
            if angle_distance(line["angle"], old["angle"]) < 9 and distance < 0.012 * width and abs(along) < (line["length"] + old["length"]) / 2 + 0.04 * width:
                projected = (ends - old["center"]) @ direction
                origin = old["center"] + normal * float(np.dot(line["center"] - old["center"], normal)) / 2
                old.update(segment(origin + projected.min() * direction, origin + projected.max() * direction))
                break
        else:
            merged.append(line)
    return merged


def _detect(image, config):
    height, width = image.shape[:2]
    x0, y0, x1, y1 = [int(v * s) for v, s in zip(config.roi, (width, height, width, height))]
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    crop = gray[y0:y1, x0:x1]
    mask = np.uint8(crop < config.dark_threshold) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lines, large = [], False
    low, high = config.min_length * width, config.max_length * width
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 18:
            continue
        rect = cv2.minAreaRect(contour)
        short, long = sorted(rect[1])
        if contour[:, 0, 1].min() <= 1 and long < 0.075 * width:
            continue  # small clipped round opening at the ROI edge
        if short < 2 or long < low:
            continue
        perimeter = cv2.arcLength(contour, True)
        if perimeter and 4 * math.pi * area / perimeter ** 2 > 0.72:
            continue  # the circular tabletop opening
        if area > 0.016 * width * height:
            large = True
        if low <= long <= high and short <= config.max_width * width and long / short >= 2.4 and area / (long * short) > 0.68:
            points = contour[:, 0, :].astype(float)
            _, vectors = cv2.PCACompute(points, mean=None)
            direction = vectors[0]
            origin = points.mean(axis=0)
            projection = (points - origin) @ direction
            lines.append(segment(origin + projection.min() * direction + [x0, y0], origin + projection.max() * direction + [x0, y0]))
        else:
            # Connected strokes need line evidence; a component is not a stick instance.
            component = np.zeros_like(mask)
            cv2.drawContours(component, [contour], -1, 255, -1)
            skeleton = np.zeros_like(component)
            kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
            for _ in range(40):
                eroded = cv2.erode(component, kernel)
                skeleton |= component - cv2.dilate(eroded, kernel)
                component = eroded
                if not component.any():
                    break
            found = cv2.HoughLinesP(skeleton, 1, np.pi / 180, threshold=8, minLineLength=low, maxLineGap=5)
            if found is not None:
                for (xa, ya, xb, yb), in found:
                    value = segment([xa + x0, ya + y0], [xb + x0, yb + y0])
                    if low <= value["length"] <= high:
                        lines.append(value)
    lines = _merge(lines, width)
    visible = crop.size > 0 and float(np.mean(crop > 120)) > 0.45 and not large and len(lines) <= 14
    return lines, visible


def _fit_letters(lines, config):
    empty = lambda names: {"candidate": False, "score": 0.0, "strokes": {name: None for name in names}}
    letters = {"E": empty(("spine", "top", "middle", "bottom")), "A": empty(("left", "right", "crossbar")), "I": empty(("stem",))}
    vertical = [s for s in lines if angle_distance(s["angle"], 90) < 26]
    horizontal = [s for s in lines if angle_distance(s["angle"], 0) < 26]
    if not vertical:
        return letters
    longest = max(s["length"] for s in vertical)
    vertical = [s for s in vertical if s["length"] > 0.62 * longest]
    best_e = None
    for spine in vertical:
        axis = (spine["b"] - spine["a"]) / spine["length"]
        right = np.array([axis[1], -axis[0]])
        choices = []
        for level in (0, 0.5, 1):
            options = [(None, 0.0)]
            for bar in horizontal:
                ends = sorted((bar["a"], bar["b"]), key=lambda p: float(np.dot(p - spine["a"], right)))
                near = ends[0]
                offset = near - spine["a"]
                gap = float(np.dot(offset, right)) / spine["length"]
                along = float(np.dot(bar["center"] - spine["a"], axis)) / spine["length"]
                error = abs(along - level)
                ratio = bar["length"] / spine["length"]
                if -0.12 <= gap <= config.e_gap and error <= config.e_level_error and 0.20 <= ratio <= 0.9:
                    score = 1 - 0.4 * error / config.e_level_error - 0.3 * max(0, gap) / config.e_gap
                    options.append((bar, score))
            choices.append(options)
        for combination in itertools.product(*choices):
            used = [s["id"] for s, _ in combination if s is not None]
            if len(set(used)) != len(used):
                continue
            # Favor E's left-side spine, without fixed pixel anchors.
            score = (1 + sum(v for _, v in combination)) / 4 - spine["center"][0] * 1e-7
            if best_e is None or score > best_e[0]:
                best_e = score, spine, combination
    if best_e:
        score, spine, combination = best_e
        letters["E"] = {"score": round(score, 4), "candidate": all(s is not None for s, _ in combination),
                        "strokes": dict(spine=spine["id"], **{k: s["id"] if s else None for k, (s, _) in zip(("top", "middle", "bottom"), combination)})}
    e_center = best_e[1]["center"][0] if best_e else -1e9
    best_a = None
    partial_a = None
    slants = [s for s in lines if s["length"] > 0.55 * longest and angle_distance(s["angle"], 90) < 42]
    for left, right in itertools.permutations(slants, 2):
        h = (left["length"] + right["length"]) / 2
        if left["center"][0] <= e_center + 0.45 * h or left["center"][0] >= right["center"][0]:
            continue
        if left["b"][0] >= left["a"][0] - 0.05 * h or right["b"][0] <= right["a"][0] + 0.05 * h:
            continue
        apex = float(np.linalg.norm(left["a"] - right["a"])) / h
        span = (right["b"][0] - left["b"][0]) / h
        if apex > config.a_apex_gap or not 0.35 < span < 1.4:
            continue
        pair_score = 1 - 0.35 * apex / config.a_apex_gap
        if partial_a is None or pair_score > partial_a[0]:
            partial_a = pair_score, left, right
        top = min(left["a"][1], right["a"][1])
        for bar in horizontal:
            t = (bar["center"][1] - top) / h
            if 0.3 <= t <= 1 and left["center"][0] - 0.15 * h <= bar["center"][0] <= right["center"][0] + 0.15 * h and 0.18 <= bar["length"] / h <= 0.8:
                score = pair_score
                if best_a is None or score > best_a[0]:
                    best_a = score, left, right, bar
    if partial_a:
        score, left, right = partial_a
        letters["A"] = {"candidate": False, "score": round(2 * score / 3, 4),
                        "strokes": {"left": left["id"], "right": right["id"], "crossbar": None}}
    if best_a:
        score, left, right, bar = best_a
        letters["A"] = {"candidate": True, "score": round(score, 4), "strokes": {"left": left["id"], "right": right["id"], "crossbar": bar["id"]}}
        used = {left["id"], right["id"]}
        stems = [s for s in vertical if s["id"] not in used and s["center"][0] > right["center"][0] + 0.20 * s["length"] and angle_distance(s["angle"], 90) < 20]
        if stems:
            stem = max(stems, key=lambda s: s["length"])
            letters["I"] = {"candidate": True, "score": 1.0, "strokes": {"stem": stem["id"]}}
    if not best_a and best_e:
        spine = best_e[1]
        stems = [s for s in vertical if s["center"][0] > spine["center"][0] + 1.8 * spine["length"]
                 and angle_distance(s["angle"], 90) < 12]
        if stems:
            stem = max(stems, key=lambda s: s["center"][0])
            letters["I"] = {"candidate": True, "score": 0.7, "strokes": {"stem": stem["id"]}}
    return letters


class SceneObserver:
    def __init__(self, config=None):
        self.config = config or SceneConfig()
        self.previous = []
        self.next_id = 1

    def observe(self, image, frame_id):
        image = rgb(image)
        lines, visible = _detect(image, self.config)
        used = set()
        for value in lines:
            candidates = [(float(np.linalg.norm(value["center"] - old["center"])), old) for old in self.previous
                          if old["id"] not in used and angle_distance(value["angle"], old["angle"]) < 25]
            distance, old = min(candidates, key=lambda item: item[0]) if candidates else (float("inf"), None)
            if distance < 0.12 * image.shape[1]:
                value["id"] = old["id"]
            else:
                value["id"] = "segment_" + str(self.next_id)
                self.next_id += 1
            used.add(value["id"])
        letters = _fit_letters(lines, self.config)
        for value in letters.values():
            value["evidence_status"] = "geometry_candidate" if value["candidate"] else "not_confirmed"
        self.previous = lines
        serialized = [{k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in s.items()} for s in lines]
        assigned = [sid for value in letters.values() for sid in value["strokes"].values() if sid is not None]
        return {"version": 1, "frame_id": frame_id, "visibility": "clear" if visible else "uncertain",
                "segments": serialized, "letters": letters, "task_candidate": visible and len(set(assigned)) == len(assigned) and all(v["candidate"] for v in letters.values()),
                "config": asdict(self.config), "candidate_only": True}
