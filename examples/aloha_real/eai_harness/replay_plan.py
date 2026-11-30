"""Ask Astra to route one recorded GUI observation. No action or future reference is read."""

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from examples.aloha_real.eval_gui.modes import to_chw_uint8
from .agent import configured_agent
from .harness import Harness, SessionEnded
from .memory import Memory


class Selected(Exception):
    def __init__(self, keys):
        super().__init__("selection ready for replay_action")
        self.keys = list(keys)


class LoggedGenerators:
    def __init__(self, directory, row):
        self.directory = directory
        self.row = row

    def generate(self, kind, obs):
        if kind == "subgoal":
            path = self.directory / "subgoal.jpg"
            if path.exists():
                with Image.open(path) as im:
                    return np.asarray(im.convert("RGB"))
        elif kind in self.row["generated"]:
            return self.row["generated"][kind]
        raise RuntimeError(f"No recorded generator output for {kind}")

    def predict(self, obs, hints):
        raise Selected(hints)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("record", type=Path)
    p.add_argument("memory", type=Path)
    p.add_argument("selection", type=Path)
    args = p.parse_args()
    row = json.loads((args.record / "record.json").read_text())
    images = {}
    for cam in ("cam_high", "cam_left_wrist", "cam_right_wrist"):
        with Image.open(args.record / (cam + ".jpg")) as im:
            images[cam] = np.array(im.convert("RGB"))
    obs = dict(
        prompt=row["prompt"],
        state=np.array(row["state"]),
        foreact_image=images["cam_high"],
        images={k: to_chw_uint8(v) for k, v in images.items()},
    )
    h = Harness(configured_agent(), LoggedGenerators(args.record, row), Memory(args.memory), mode="replay")
    try:
        result = h.infer(obs)
        if result.get("resample"):
            raise SystemExit("Main agent needs another recorded observation; no action selection was produced")
    except Selected as decision:
        record = dict(run=h.run, selected=decision.keys, goal=h.goal, source="logged automatic hints")
        h.log("replay_selection", record)
        with args.selection.open("x") as out:
            json.dump(record, out, indent=2)
        print(json.dumps(record))
    except SessionEnded as exc:
        raise SystemExit(f"Planner stopped on this recording: {exc}") from exc
    finally:
        if not h.finished:
            h.stop("End of single-observation replay")


if __name__ == "__main__":
    main()
