"""Run the trained consumer on an Astra selection and logged generator outputs."""

import argparse
import dataclasses
import json
from pathlib import Path
import numpy as np
from PIL import Image
from examples.aloha_real.eval_gui.modes import to_chw_uint8
from .tools import condition_payload
from .harness import modes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("record", type=Path)
    p.add_argument("selection", type=Path)
    p.add_argument("checkpoint", type=Path)
    args = p.parse_args()
    from openpi.training.config import get_config
    from openpi.policies.policy_config import create_trained_policy

    cfg = get_config("pi05_aloha_eai_all_cot_dropout")
    cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, pytorch_compile_mode=None))
    policy = create_trained_policy(cfg, args.checkpoint, pytorch_device="cuda:0")
    row = json.loads((args.record / "record.json").read_text())

    def image(k):
        with Image.open(args.record / (k + ".jpg")) as img:
            return np.asarray(img.convert("RGB"))

    selected = modes(json.loads(args.selection.read_text())["selected"])
    obs = dict(
        prompt=row["prompt"],
        state=np.array(row["state"], np.float32),
        images={k: to_chw_uint8(image(k)) for k in ("cam_high", "cam_left_wrist", "cam_right_wrist")},
    )
    hints = {k: image(k) if k == "subgoal" else row["generated"][k] for k in selected}
    result = policy.infer(
        condition_payload(obs, hints), noise=np.random.default_rng(42).standard_normal((50, 32), dtype=np.float32)
    )
    actions = result["actions"]
    if actions.shape != (50, 14) or not np.isfinite(actions).all():
        raise ValueError("Invalid replay prediction")
    print(
        json.dumps(
            dict(
                selected=selected,
                source="archived automatic hints",
                inference_index=row["index"],
                action_shape=list(actions.shape),
                rms=float(np.sqrt(np.mean(actions**2))),
            )
        )
    )


if __name__ == "__main__":
    main()
