"""Offline-only command line entry point for the building-block TailRL loop.

This script never starts the ALOHA environment.  ``collection-update`` means
"consume an already completed collection JSONL and update once"; it does not
collect another round or send a robot command.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import torch

from openpi.training.tailrl.advantages import compute_grouped_tail_advantages
from openpi.training.tailrl.corrections import extract_correction_segments
from openpi.training.tailrl.dataset import load_and_assemble_collection_round
from openpi.training.tailrl.dataset import load_collection_episodes
from openpi.training.tailrl.dataset import validate_rollout_round
from openpi.training.tailrl.demo_source import create_lerobot_demo_source
from openpi.training.tailrl.experiment_config import load_experiment_config
from openpi.training.tailrl.losses import GradientNormReport
from openpi.training.tailrl.losses import suggest_static_weights
from openpi.training.tailrl.runtime import CorrectionFlowMatchingSource
from openpi.training.tailrl.runtime import create_pi05_runtime
from openpi.training.tailrl.runtime import summarize_collection_evaluation
from openpi.training.tailrl.runtime import trainer_config_from_experiment

DEFAULT_EXPERIMENT_CONFIG = "examples/aloha_real/tailrl_building_block.json"


class Dependencies:
    """Small injection surface used by CPU tests and downstream launchers."""

    def __init__(self) -> None:
        self.load_config: Callable[..., Any] = load_experiment_config
        self.load_episodes: Callable[..., Any] = load_collection_episodes
        self.load_assembled: Callable[..., Any] = load_and_assemble_collection_round
        self.validate_round: Callable[..., Any] = validate_rollout_round
        self.create_runtime: Callable[..., Any] = create_pi05_runtime
        self.extract_corrections: Callable[..., Any] = extract_correction_segments
        self.create_demo_source: Callable[..., Any] = create_lerobot_demo_source
        self.summarize_collection_evaluation: Callable[..., Any] = summarize_collection_evaluation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate-data", help="strictly validate one saved round and sidecars")
    _add_config_and_collection(validate)

    advantage = subparsers.add_parser("advantage-only", help="validate and print grouped TailRL weights")
    _add_config_and_collection(advantage)

    for name, help_text in (
        ("offline-one-step", "run one offline 4x8 optimizer step and export a checkpoint"),
        ("collection-update", "update once from an already collected round (no hardware access)"),
        ("diagnose-gradients", "measure per-source gradients without an optimizer step"),
        ("calibrate-weights", "suggest fixed correction/demo weights without updating the actor"),
    ):
        update = subparsers.add_parser(name, help=help_text)
        _add_config_and_collection(update)
        if name not in {"diagnose-gradients", "calibrate-weights"}:
            update.add_argument("--next-policy-version", required=True)
            update.add_argument("--checkpoint-dir", type=Path)
        update.add_argument("--device", default="cuda")
        update.add_argument("--default-prompt")
        update.add_argument("--seed", type=int, default=42)
        update.add_argument("--initial-policy-version")
        update.add_argument("--resume-checkpoint", type=Path)
        if name == "calibrate-weights":
            update.add_argument("--calibration-batches", type=int, default=3)

    evaluate = subparsers.add_parser(
        "eval",
        help="read-only summary of scored, aborted, and interrupted attempts without running a robot",
    )
    evaluate.add_argument("--collection-jsonl", type=Path, required=True)
    return parser


def _add_config_and_collection(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, default=Path(DEFAULT_EXPERIMENT_CONFIG))
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--collection-jsonl", type=Path, required=True)


def main(
    argv: Sequence[str] | None = None,
    *,
    dependencies: Dependencies | None = None,
    output: Any = None,
) -> int:
    args = build_parser().parse_args(argv)
    deps = Dependencies() if dependencies is None else dependencies
    stream = sys.stdout if output is None else output
    if args.command == "eval":
        report = deps.summarize_collection_evaluation(args.collection_jsonl)
    else:
        config = deps.load_config(args.config, repo_root=args.repo_root)
        if args.command == "validate-data":
            report = _validate_data(args, config, deps)
        elif args.command == "advantage-only":
            report = _advantage_only(args, config, deps)
        elif args.command in {"offline-one-step", "collection-update"}:
            report = _update_once(args, config, deps)
        elif args.command == "diagnose-gradients":
            report = _diagnose_gradients(args, config, deps)
        elif args.command == "calibrate-weights":
            report = _calibrate_weights(args, config, deps)
        else:  # pragma: no cover - argparse enforces the choices
            raise AssertionError(f"unhandled TailRL command {args.command!r}")
    stream.write(json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n")
    return 0


def _validate_data(args: argparse.Namespace, config: Any, deps: Dependencies) -> dict[str, Any]:
    config.validate_runtime_paths(
        require_parent_sft=False,
        require_rollouts=False,
        require_demo=config.sources.demo_enabled,
    )
    assembled = deps.load_assembled(
        args.collection_jsonl,
        config=trainer_config_from_experiment(config),
        expected_scoring_version=config.scoring_version,
    )
    observations = assembled.loaded_step_observations
    if observations is None:
        raise ValueError("collection validation did not load lossless observation sidecars")
    return {
        "status": "valid",
        "round_id": assembled.round_id,
        "policy_version": assembled.policy_version,
        "scoring_version": assembled.scoring_version,
        "episodes": len(assembled.episodes),
        "trajectories": len(assembled.trajectories),
        "lossless_step_observations": len(observations),
    }


def _advantage_only(args: argparse.Namespace, config: Any, deps: Dependencies) -> dict[str, Any]:
    episodes = deps.load_episodes(args.collection_jsonl)
    validated = deps.validate_round(
        episodes,
        config=trainer_config_from_experiment(config),
        expected_scoring_version=config.scoring_version,
    )
    rewards = torch.tensor([episode.score.r_autonomous for episode in validated.episodes], dtype=torch.float64)
    keys = [episode.group_key for episode in validated.episodes]
    result = compute_grouped_tail_advantages(rewards, keys, expected_group_size=config.group_size)
    return {
        "round_id": validated.round_id,
        "policy_version": validated.policy_version,
        "zero_signal_group_fraction": result.zero_signal_fraction,
        "groups": [
            {
                "group_key": group.group_id.to_dict(),
                "rewards": group.rewards.tolist(),
                "omega": group.omega.tolist(),
                "advantages": group.advantages.tolist(),
                "zero_signal": group.zero_signal,
            }
            for group in result.groups
        ],
    }


def _update_once(args: argparse.Namespace, config: Any, deps: Dependencies) -> dict[str, Any]:
    assembled, runtime, correction_source, demo_source = _prepare_runtime_inputs(args, config, deps)
    result = runtime.train_round(
        assembled.trajectories,
        next_policy_version=args.next_policy_version,
        checkpoint_dir=args.checkpoint_dir,
        correction_source=correction_source,
        demo_source=demo_source,
        episodes=assembled.episodes,
        source_sampling_metadata=_source_sampling_metadata(args, config, assembled),
    )
    return {
        "status": "updated",
        "checkpoint_dir": str(result.checkpoint_dir),
        **dict(result.log),
    }


def _diagnose_gradients(args: argparse.Namespace, config: Any, deps: Dependencies) -> dict[str, Any]:
    assembled, runtime, correction_source, demo_source = _prepare_runtime_inputs(args, config, deps)
    report = runtime.diagnose_round(
        assembled.trajectories,
        correction_source=correction_source,
        demo_source=demo_source,
    )
    return {
        "status": "diagnosed_without_update",
        "policy_version": runtime.expected_policy_version,
        "raw_gradient_norms": dict(report.raw),
        "weighted_gradient_norms": dict(report.weighted),
        "effective_samples": dict(report.effective_samples),
        "trajectory_reductions": dict(report.trajectory_reductions),
    }


def _calibrate_weights(args: argparse.Namespace, config: Any, deps: Dependencies) -> dict[str, Any]:
    if args.calibration_batches <= 0:
        raise ValueError("calibration_batches must be positive")
    assembled, runtime, correction_source, demo_source = _prepare_runtime_inputs(args, config, deps)
    reports = []
    for _ in range(args.calibration_batches):
        diagnostic = runtime.diagnose_round(
            assembled.trajectories,
            correction_source=correction_source,
            demo_source=demo_source,
        )
        reports.append(
            GradientNormReport(
                raw=diagnostic.raw,
                weighted=diagnostic.weighted,
                joint=0.0,
                effective_samples=diagnostic.effective_samples,
                trajectory_reduction="; ".join(
                    f"{name}: {value}" for name, value in diagnostic.trajectory_reductions.items()
                ),
            )
        )
    suggestion = suggest_static_weights(reports)
    return {
        "status": "calibrated_without_update",
        "policy_version": runtime.expected_policy_version,
        "representative_batches": args.calibration_batches,
        "suggested_lambda_corr": suggestion.lambda_corr,
        "suggested_beta_demo": suggestion.beta_demo,
        "median_raw_gradient_norms": dict(suggestion.median_norms),
        "warnings": list(suggestion.warnings),
        "note": "static engineering suggestion only; values are not applied automatically",
    }


def _prepare_runtime_inputs(
    args: argparse.Namespace,
    config: Any,
    deps: Dependencies,
) -> tuple[Any, Any, Any, Any]:
    config.validate_runtime_paths(
        require_parent_sft=True,
        require_rollouts=False,
        require_demo=config.sources.demo_enabled,
    )
    assembled = deps.load_assembled(
        args.collection_jsonl,
        config=trainer_config_from_experiment(config),
        expected_scoring_version=config.scoring_version,
    )
    runtime, input_pipeline, train_config = deps.create_runtime(
        config,
        device=args.device,
        expected_initial_policy_version=args.initial_policy_version,
        resume_checkpoint=args.resume_checkpoint,
        default_prompt=args.default_prompt,
    )

    correction_source = None
    if config.sources.correction_enabled:
        if assembled.loaded_step_observations is None:
            raise ValueError("enabled correction source requires loaded HUMAN observation sidecars")
        corpus = deps.extract_corrections(assembled.episodes)
        if not corpus.segments:
            raise ValueError("correction source is enabled but this round has no reviewed valid HUMAN segments")
        correction_source = CorrectionFlowMatchingSource(
            corpus,
            assembled.loaded_step_observations,
            input_pipeline,
            batch_size=config.sources.correction_batch_size,
            action_horizon=config.actions.network_action_horizon,
            network_action_dim=config.actions.network_action_dim,
            robot_action_dim=config.actions.robot_action_dim,
            seed=_derive_source_seed(
                args.seed,
                assembled.round_id,
                assembled.policy_version,
                "correction",
            ),
        )

    demo_source = None
    if config.sources.demo_enabled:
        demo_source = deps.create_demo_source(
            train_config,
            parent_sft_checkpoint=config.parent_sft_checkpoint,
            batch_size=config.sources.demo_batch_size,
            network_action_dim=config.actions.network_action_dim,
            robot_action_dim=config.actions.robot_action_dim,
            expected_episodes=config.expected_demo_episodes,
            seed=_derive_source_seed(
                args.seed,
                assembled.round_id,
                assembled.policy_version,
                "demo",
            ),
        )

    return assembled, runtime, correction_source, demo_source


def _derive_source_seed(base_seed: int, round_id: str, policy_version: str, source: str) -> int:
    """Derive a stable per-round/source seed without Python's salted hash."""

    payload = json.dumps(
        {
            "base_seed": base_seed,
            "policy_version": policy_version,
            "round_id": round_id,
            "source": source,
            "version": "tailrl_source_seed_sha256_v1",
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & ((1 << 63) - 1)


def _source_sampling_metadata(args: argparse.Namespace, config: Any, assembled: Any) -> dict[str, Any]:
    return {
        "derivation": "tailrl_source_seed_sha256_v1",
        "base_seed": args.seed,
        "round_id": assembled.round_id,
        "policy_version": assembled.policy_version,
        "correction_seed": (
            _derive_source_seed(args.seed, assembled.round_id, assembled.policy_version, "correction")
            if config.sources.correction_enabled
            else None
        ),
        "demo_seed": (
            _derive_source_seed(args.seed, assembled.round_id, assembled.policy_version, "demo")
            if config.sources.demo_enabled
            else None
        ),
    }


if __name__ == "__main__":
    raise SystemExit(main())
