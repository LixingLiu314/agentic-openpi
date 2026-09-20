"""Serve the 50-episode π0.5 SFT checkpoint with opt-in TailRL Flow-SDE.

This entry point is intentionally separate from ``serve_policy.py``.  It never
loads a default/base policy: the requested checkpoint directory must contain
``model.safetensors`` or startup fails before model construction.
"""

import dataclasses
import logging
import pathlib
import socket

import tyro

from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config as _config
from openpi.training.tailrl import flow_sde

DEFAULT_SFT_CHECKPOINT = (
    "/media/raid/workspace/surongpeng/ws_lixing/openpi-RL/checkpoints/"
    "pi05_aloha_building_block_baseline/building_block_baseline_2500/2500"
)


@dataclasses.dataclass
class Args:
    """Arguments for the dedicated TailRL policy server."""

    config: str = "pi05_aloha_building_block_baseline"
    checkpoint_dir: str = DEFAULT_SFT_CHECKPOINT
    policy_version: str = "building-block-sft50-step2500"
    preprocessing_version: str = "pi05-pytorch-inference-v1"
    action_normalization_id: str = "trossen-building-block-sft50-v1"
    default_prompt: str | None = None
    pytorch_device: str | None = None
    port: int = 8000
    record: bool = False
    num_steps: int = 10
    noise_level: float = 0.4
    ignore_last_step: bool = True
    step_sampling: str = "shared_uniform"
    executed_action_horizon: int = _policy.TAILRL_MAX_EXECUTED_ACTION_HORIZON
    observation_timestamp_key: str | None = None


def require_sft_checkpoint(checkpoint_dir: pathlib.Path | str) -> pathlib.Path:
    """Resolve an exact PyTorch SFT checkpoint, with no base-model fallback."""

    path = pathlib.Path(checkpoint_dir).expanduser().resolve()
    weight_path = path / "model.safetensors"
    if not weight_path.is_file():
        raise FileNotFoundError(
            f"TailRL SFT checkpoint is missing {weight_path}; "
            "the dedicated server will not fall back to π0.5 base weights"
        )
    return path


def create_policy(args: Args) -> _policy.Policy:
    checkpoint_dir = require_sft_checkpoint(args.checkpoint_dir)
    inference_config = _policy.TailRLInferenceConfig(
        flow_sde_config=flow_sde.FlowSDEConfig(
            num_steps=args.num_steps,
            noise_level=args.noise_level,
            ignore_last_step=args.ignore_last_step,
            step_sampling=args.step_sampling,  # type: ignore[arg-type]
            logprob_reduction="sum_valid",
        ),
        policy_version=args.policy_version,
        preprocessing_version=args.preprocessing_version,
        action_normalization_id=args.action_normalization_id,
        executed_action_horizon=args.executed_action_horizon,
        observation_timestamp_key=args.observation_timestamp_key,
    )
    return _policy_config.create_trained_policy(
        _config.get_config(args.config),
        checkpoint_dir,
        default_prompt=args.default_prompt,
        pytorch_device=args.pytorch_device,
        tailrl_inference_config=inference_config,
    )


def main(args: Args) -> None:
    policy = create_policy(args)
    policy_metadata = {
        **policy.metadata,
        "tailrl_inference": {
            "enabled": True,
            "backend": "flow_sde",
            "policy_version": args.policy_version,
            "checkpoint_dir": str(pathlib.Path(args.checkpoint_dir).expanduser().resolve()),
        },
    }
    if args.record:
        policy = _policy.PolicyRecorder(policy, "tailrl_policy_records")

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating TailRL server (host: %s, ip: %s)", hostname, local_ip)
    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=policy_metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
