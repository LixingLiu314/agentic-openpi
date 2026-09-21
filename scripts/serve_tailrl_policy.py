"""Serve the 50-episode π0.5 SFT checkpoint with opt-in TailRL Flow-SDE.

This entry point is intentionally separate from ``serve_policy.py``.  It never
loads a default/base policy: the requested checkpoint directory must contain
``model.safetensors`` or startup fails before model construction.
"""

from collections.abc import Mapping
import dataclasses
import json
import logging
import pathlib
import socket
from typing import Any

import tyro

from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config as _config
from openpi.training.tailrl import flow_sde
from openpi.training.tailrl import flow_sde_codec as _flow_sde_codec

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_SFT_CHECKPOINT = str(
    _REPO_ROOT / "checkpoints" / "pi05_aloha_building_block_baseline" / "building_block_baseline_2500" / "2500"
)
_RUNTIME_FORMAT_VERSION = "tailrl_pi05_runtime_v1"
_DEFAULT_POLICY_VERSION = "building-block-sft50-step2500"
_DEFAULT_PREPROCESSING_VERSION = "pi05-pytorch-inference-v1"
_DEFAULT_ACTION_NORMALIZATION_ID = "trossen-building-block-sft50-v1"
_DEFAULT_IGNORE_LAST_STEP = True


@dataclasses.dataclass
class Args:
    """Arguments for the dedicated TailRL policy server."""

    config: str = "pi05_aloha_building_block_baseline"
    checkpoint_dir: str = DEFAULT_SFT_CHECKPOINT
    policy_version: str | None = None
    preprocessing_version: str | None = None
    action_normalization_id: str | None = None
    sampler_version: str | None = None
    default_prompt: str | None = None
    pytorch_device: str | None = None
    port: int = 8000
    record: bool = False
    num_steps: int | None = None
    noise_level: float | None = None
    ignore_last_step: bool | None = None
    step_sampling: str | None = None
    executed_action_horizon: int | None = None
    observation_timestamp_key: str | None = None


@dataclasses.dataclass(frozen=True)
class ResolvedInferenceContract:
    """Distribution and preprocessing identity used by one policy server."""

    train_config_name: str
    policy_version: str
    preprocessing_version: str
    action_normalization_id: str
    sampler_version: str
    num_steps: int
    noise_level: float
    ignore_last_step: bool
    step_sampling: str
    executed_action_horizon: int
    inherited_from_checkpoint: bool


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


def _strict_json_object(path: pathlib.Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"TailRL checkpoint metadata is not valid JSON: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"TailRL checkpoint metadata must be a JSON object: {path}")
    return value


def _runtime_checkpoint_contract(checkpoint_dir: pathlib.Path) -> dict[str, Any] | None:
    """Read a deployable TailRL lineage without importing the trainer runtime."""

    metadata_path = checkpoint_dir / "metadata.json"
    if not metadata_path.is_file():
        return None
    metadata = _strict_json_object(metadata_path)
    format_version = metadata.get("format_version")
    if format_version is None:
        # A future SFT writer may keep unrelated metadata in the same file.
        return None
    if format_version != _RUNTIME_FORMAT_VERSION:
        raise ValueError(f"unsupported TailRL checkpoint metadata format {format_version!r}")
    required = {
        "train_config_name",
        "policy_version",
        "sampling_contract",
        "sampler_config",
        "experiment_config",
    }
    missing = required.difference(metadata)
    if missing:
        raise ValueError(f"TailRL checkpoint metadata is missing fields: {sorted(missing)}")
    sampling = metadata["sampling_contract"]
    sampler = metadata["sampler_config"]
    experiment = metadata["experiment_config"]
    if not isinstance(sampling, Mapping) or not isinstance(sampler, Mapping) or not isinstance(experiment, Mapping):
        raise ValueError("TailRL checkpoint sampling/config metadata must be JSON objects")
    flow_config = sampling.get("flow_sde_config")
    collected_action_layout = sampling.get("action_layout")
    actions = experiment.get("actions")
    if (
        not isinstance(flow_config, Mapping)
        or not isinstance(collected_action_layout, Mapping)
        or not isinstance(actions, Mapping)
    ):
        raise ValueError("TailRL checkpoint is missing Flow-SDE or action-layout metadata")
    if dict(flow_config) != dict(sampler):
        raise ValueError("TailRL checkpoint sampler_config disagrees with its collected sampling contract")
    if dict(collected_action_layout) != dict(actions):
        raise ValueError("TailRL checkpoint experiment action layout disagrees with its collected contract")
    supported_layout = {
        "network_action_horizon": _policy.TAILRL_NETWORK_ACTION_HORIZON,
        "network_action_dim": _policy.TAILRL_NETWORK_ACTION_DIM,
        "robot_action_dim": _policy.TAILRL_REAL_ACTION_DIM,
    }
    for name, expected in supported_layout.items():
        if actions.get(name) != expected:
            raise ValueError(
                f"TailRL checkpoint {name}={actions.get(name)!r} is incompatible with this policy ({expected})"
            )
    contract = {
        "train_config_name": metadata["train_config_name"],
        "policy_version": metadata["policy_version"],
        "preprocessing_version": sampling.get("preprocessing_version"),
        "action_normalization_id": sampling.get("action_normalization_id"),
        "sampler_version": sampling.get("sampler_version"),
        "num_steps": flow_config.get("num_steps"),
        "noise_level": flow_config.get("noise_level"),
        "ignore_last_step": flow_config.get("ignore_last_step"),
        "step_sampling": flow_config.get("step_sampling"),
        "executed_action_horizon": collected_action_layout.get("execution_chunk_horizon"),
    }
    for name, value in contract.items():
        if value is None:
            raise ValueError(f"TailRL checkpoint contract is missing {name}")
    return contract


def _resolve_value(name: str, override: Any, inherited: Any, default: Any) -> Any:
    if inherited is None:
        return default if override is None else override
    if override is not None and override != inherited:
        raise ValueError(
            f"explicit {name}={override!r} disagrees with checkpoint metadata {inherited!r}; "
            "serve the recorded lineage or start a new policy version"
        )
    return inherited


def resolve_inference_contract(args: Args, checkpoint_dir: pathlib.Path) -> ResolvedInferenceContract:
    """Resolve SFT defaults or inherit every field from a TailRL checkpoint."""

    inherited = _runtime_checkpoint_contract(checkpoint_dir)
    values: Mapping[str, Any] = {} if inherited is None else inherited
    return ResolvedInferenceContract(
        train_config_name=_resolve_value("config", args.config, values.get("train_config_name"), args.config),
        policy_version=_resolve_value(
            "policy_version", args.policy_version, values.get("policy_version"), _DEFAULT_POLICY_VERSION
        ),
        preprocessing_version=_resolve_value(
            "preprocessing_version",
            args.preprocessing_version,
            values.get("preprocessing_version"),
            _DEFAULT_PREPROCESSING_VERSION,
        ),
        action_normalization_id=_resolve_value(
            "action_normalization_id",
            args.action_normalization_id,
            values.get("action_normalization_id"),
            _DEFAULT_ACTION_NORMALIZATION_ID,
        ),
        sampler_version=_resolve_value(
            "sampler_version",
            args.sampler_version,
            values.get("sampler_version"),
            _flow_sde_codec.FLOW_SDE_SAMPLER_VERSION,
        ),
        num_steps=_resolve_value("num_steps", args.num_steps, values.get("num_steps"), 10),
        noise_level=_resolve_value("noise_level", args.noise_level, values.get("noise_level"), 0.4),
        ignore_last_step=_resolve_value(
            "ignore_last_step",
            args.ignore_last_step,
            values.get("ignore_last_step"),
            _DEFAULT_IGNORE_LAST_STEP,
        ),
        step_sampling=_resolve_value(
            "step_sampling", args.step_sampling, values.get("step_sampling"), "shared_uniform"
        ),
        executed_action_horizon=_resolve_value(
            "executed_action_horizon",
            args.executed_action_horizon,
            values.get("executed_action_horizon"),
            _policy.TAILRL_MAX_EXECUTED_ACTION_HORIZON,
        ),
        inherited_from_checkpoint=inherited is not None,
    )


def create_policy(args: Args) -> _policy.Policy:
    checkpoint_dir = require_sft_checkpoint(args.checkpoint_dir)
    contract = resolve_inference_contract(args, checkpoint_dir)
    inference_config = _policy.TailRLInferenceConfig(
        flow_sde_config=flow_sde.FlowSDEConfig(
            num_steps=contract.num_steps,
            noise_level=contract.noise_level,
            ignore_last_step=contract.ignore_last_step,
            step_sampling=contract.step_sampling,  # type: ignore[arg-type]
            logprob_reduction="sum_valid",
        ),
        policy_version=contract.policy_version,
        preprocessing_version=contract.preprocessing_version,
        action_normalization_id=contract.action_normalization_id,
        sampler_version=contract.sampler_version,
        executed_action_horizon=contract.executed_action_horizon,
        observation_timestamp_key=args.observation_timestamp_key,
    )
    return _policy_config.create_trained_policy(
        _config.get_config(contract.train_config_name),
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
            "policy_version": policy.metadata["policy_version"],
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
