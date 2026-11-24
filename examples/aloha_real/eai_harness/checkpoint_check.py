"""Run the seven trained subsets on one real recording, without robot I/O."""

import argparse
import dataclasses
import itertools
import json
from pathlib import Path
import numpy as np
from examples.aloha_real.eai_harness.recording import Recording


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--frame", type=int, default=0)
    args = parser.parse_args()
    from openpi.policies.policy_config import create_trained_policy
    from openpi.training.config import get_config
    from examples.aloha_real.eai_harness.tools import condition_payload

    cfg = get_config("pi05_aloha_eai_all_cot_dropout")
    cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, pytorch_compile_mode=None))
    policy = create_trained_policy(cfg, args.checkpoint, pytorch_device="cuda:0")
    rec = Recording(args.dataset, args.episode)
    obs, hints = rec.observe(args.frame), rec.reference_hints(args.frame)
    mapped = dict(subtask=hints["subtask"], traj=hints["traj_cot"], subgoal=hints["subgoal_images"]["cam_high"])
    noise = np.random.default_rng(42).standard_normal((50, 32), dtype=np.float32)
    for n in (1, 2, 3):
        for keys in itertools.combinations(mapped, n):
            payload = condition_payload(obs, {k: mapped[k] for k in keys})
            actions = policy.infer(payload, noise=noise.copy())["actions"]
            if actions.shape != (50, 14) or not np.isfinite(actions).all():
                raise ValueError(f"Bad policy output for {keys}")
            print(
                json.dumps(
                    dict(
                        subset=keys,
                        shape=list(actions.shape),
                        source="recorded_reference",
                        rms=float(np.sqrt(np.mean(actions**2))),
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
