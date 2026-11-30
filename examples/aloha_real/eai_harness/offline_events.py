"""Audit real recordings without model API calls, policy inference or robot imports.

Doubao labels are historical weak end-state references, not per-frame event truth.
Changing actions cannot change prerecorded observations; this is not a policy rollout.
"""

import argparse
import bisect
from collections import Counter
import datetime
import hashlib
import json
from pathlib import Path
import re

import cv2
import numpy as np

from .events import EventMonitor
from .scene import SceneConfig, SceneObserver


def load_queries(path):
    unique = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("type") == "vla_input":
                unique.setdefault(row["inference_index"], row)
    return sorted(unique.values(), key=lambda row: row["video_frame_index"])


def last_logged_step(path):
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 65536))
        return int(json.loads(stream.read().splitlines()[-1])["step"])


def match_recording(trial, directory):
    """Judge completion can overlap the NEXT trial. Match execution count first."""
    end = datetime.datetime.strptime(trial["timestamp"], "%Y-%m-%d %H:%M:%S")
    candidates = []
    for path in directory.glob("*_log.jsonl"):
        match = re.search(r"_(\d{8}_\d{6})_log.jsonl$", path.name)
        if match:
            start = datetime.datetime.strptime(match.group(1), "%Y%m%d_%H%M%S")
            delay = (end - start).total_seconds()
            step_error = abs(last_logged_step(path) - trial["step"])
            if 0 <= delay < 1800 and step_error <= 3:
                candidates.append((step_error, delay, path))
    if not candidates:
        raise ValueError("No step-aligned source log for trial " + str(trial["trial_index"]))
    error, _, path = min(candidates)
    return path, {"method": "execution_count_then_time", "last_logged_step": last_logged_step(path), "step_error": error}


def audit(stats_path, output, *, sample_hz=2.0, limit=None):
    if sample_hz <= 0 or sample_hz > 10:
        raise ValueError("Use 0 < sample_hz <= 10")
    if output.exists():
        raise FileExistsError("Use a fresh audit output directory")
    output.mkdir(parents=True)
    stats = json.loads(stats_path.read_text())
    history = stats["history"][:limit] if limit else stats["history"]
    if not history or limit is not None and limit <= 0:
        raise ValueError("Audit requires at least one trial")
    config = SceneConfig()
    # Frozen BEFORE any outcomes are compared. No per-trial threshold fitting.
    (output / "config.json").write_text(json.dumps({"scene": config.__dict__, "sample_hz": sample_hz,
                                                   "opencv": cv2.__version__, "numpy": np.__version__,
                                                   "source_sha256": {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                                                                      for name in ("scene.py", "events.py", "execution.py", "offline_events.py")},
                                                   "stats_sha256": hashlib.sha256(stats_path.read_bytes()).hexdigest()}, indent=2))
    rows = []
    for trial in history:
        image_path = Path(trial["image_path"])
        log_path, alignment = match_recording(trial, image_path.parent)
        queries = load_queries(log_path)
        if not queries:
            raise ValueError("No query evidence in " + str(log_path))
        video = log_path.with_name(log_path.name.replace("_log.jsonl", "_video_base.mp4"))
        capture = cv2.VideoCapture(str(video))
        if not capture.isOpened():
            raise ValueError("Unreadable video: " + str(video))
        fps = capture.get(cv2.CAP_PROP_FPS)
        step = max(1, round(fps / sample_hz))
        observer, monitor = SceneObserver(config), EventMonitor()
        counts, sampled, number = Counter(), 0, 0
        frames = [q["video_frame_index"] for q in queries]
        pending = None
        try:
            with (output / f"trial_{trial['trial_index']:03d}_events.jsonl").open("w") as events_file:
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    if number % step:
                        number += 1
                        continue
                    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    index = bisect.bisect_right(frames, number) - 1
                    query = queries[index] if index >= 0 else None
                    state = np.asarray(query["state"], float) if query else np.zeros(14)
                    prompt = query.get("text_prompt", "") if query else ""
                    match = re.search(r"subtask: construct letter '([EAI])'", prompt)
                    scene = observer.observe(image, video.name + ":" + str(number))
                    # Original logs contain VLA inputs, NOT per-publication target/feedback acknowledgements.
                    obs = {"state": state, "execution_evidence": {"telemetry": {}, "provenance": "logged_model_input",
                           "input_age_s": (number - frames[index]) / fps if query else None}}
                    events = monitor.update(obs, scene, observation=sampled + 1, attempt="recorded", hint_revision=index,
                                            goal_letter=match.group(1) if match else None)
                    for event in events:
                        event.update(video_frame=number, video_time_s=round(number / fps, 3),
                                     source_query=index if query else None, decision_owner="main", decision_replayed=False,
                                     goal_source="logged_generated_hint_not_ground_truth")
                        events_file.write(json.dumps(event) + "\n")
                        counts[event["type"]] += 1
                        if event["type"] in ("TASK_COMPLETE_CANDIDATE", "LETTER_COMPLETE_CANDIDATE") and pending is None:
                            pending = image.copy()
                    sampled += 1
                    number += 1
        finally:
            capture.release()
        if pending is not None:
            cv2.imwrite(str(output / f"trial_{trial['trial_index']:03d}_first_candidate.png"), cv2.cvtColor(pending, cv2.COLOR_RGB2BGR))
        # Score the actual Finish still, separately from any earlier video candidate.
        final = cv2.imread(str(image_path))
        if final is None:
            raise ValueError("Missing Finish image " + str(image_path))
        final_scene = SceneObserver(config).observe(cv2.cvtColor(final, cv2.COLOR_BGR2RGB), image_path.name)
        (output / f"trial_{trial['trial_index']:03d}_final_scene.json").write_text(json.dumps(final_scene, indent=2))
        row = {"trial": trial["trial_index"], "reference_letters": trial["letters"],
               "reference_success": trial["success"], "source_log": str(log_path), "source_video": str(video),
               "source_alignment": alignment,
               "source_log_sha256": hashlib.sha256(log_path.read_bytes()).hexdigest(),
               "source_video_sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
               "frames_decoded": number, "sampled_frames": sampled, "events": dict(counts),
               "final_visibility": final_scene["visibility"], "final_candidates": {k: v["candidate"] for k, v in final_scene["letters"].items()},
               "final_task_candidate": final_scene["task_candidate"], "published_action_evidence": "unavailable"}
        rows.append(row)
        (output / "progress.json").write_text(json.dumps(rows, indent=2))
        print(json.dumps({"trial": row["trial"], "sampled": sampled, "events": dict(counts),
                          "final_candidates": row["final_candidates"], "reference": row["reference_letters"]}), flush=True)
    comparable = [r for r in rows if r["final_visibility"] == "clear"]
    result = {"schema": "eai_main_event_audit_v1", "trials": rows,
              "decoded_frames": sum(r["frames_decoded"] for r in rows), "sampled_frames": sum(r["sampled_frames"] for r in rows),
              "clear_finish_frames": len(comparable),
              "unique_source_videos": len({r["source_video"] for r in rows}),
              "finish_reference_agreement": sum(r["final_task_candidate"] == r["reference_success"] for r in comparable),
              "candidate_false_positives_vs_reference": [r["trial"] for r in rows if r["final_task_candidate"] and not r["reference_success"]],
              "candidate_false_negatives_vs_reference": [r["trial"] for r in rows if not r["final_task_candidate"] and r["reference_success"]],
              "robot_commands": 0, "model_api_calls": 0, "policy_inferences": 0,
              "limitations": ["Retrospective recordings; cannot estimate counterfactual task success or routing benefit.",
                              "Historical Doubao labels are not manual per-frame event annotations.",
                              "No publication/feedback receipt telemetry was recorded; no tracking/contact fault claims are made.",
                              "Fixed tabletop ROI and heuristic geometry require review before deployment.",
                              "Main-agent decisions are unit-tested separately; this audit does not claim real-VLM decision validation."]}
    (output / "report.json").write_text(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stats", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sample-hz", type=float, default=2.0)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    audit(args.stats, args.output, sample_hz=args.sample_hz, limit=args.limit)


if __name__ == "__main__":
    main()
