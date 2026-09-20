"""Versioned experiment configuration for the ALOHA TailRL loop.

The generic TailRL math modules intentionally do not know about local paths.
This module is the explicit boundary for the first building-block experiment:
it records every distribution- or data-defining setting and fails closed when
the parent SFT checkpoint or an enabled data source is missing.  In particular,
there is no fallback from a missing fine-tuned checkpoint to the base model.
"""

from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field
import json
import math
import os
from pathlib import Path
from typing import Any

from openpi.training.tailrl.flow_sde import FlowSDEConfig

EXPERIMENT_CONFIG_VERSION = "aloha-building-block-tailrl-v1"


def _default_sampler() -> FlowSDEConfig:
    return FlowSDEConfig(
        num_steps=10,
        noise_level=0.4,
        ignore_last_step=True,
        step_sampling="shared_uniform",
        logprob_reduction="sum_valid",
    )


@dataclass(frozen=True, kw_only=True)
class ActionLayoutConfig:
    """Network-space and robot-space action boundaries."""

    network_action_horizon: int = 50
    execution_chunk_horizon: int = 25
    network_action_dim: int = 32
    robot_action_dim: int = 14

    def __post_init__(self) -> None:
        for name in (
            "network_action_horizon",
            "execution_chunk_horizon",
            "network_action_dim",
            "robot_action_dim",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.execution_chunk_horizon > self.network_action_horizon:
            raise ValueError("execution_chunk_horizon cannot exceed network_action_horizon")
        if self.robot_action_dim > self.network_action_dim:
            raise ValueError("robot_action_dim cannot exceed network_action_dim")


@dataclass(frozen=True, kw_only=True)
class SourceConfig:
    """Independent correction/demo sampling and loss settings."""

    correction_enabled: bool = True
    demo_enabled: bool = True
    correction_batch_size: int = 8
    demo_batch_size: int = 8
    tail_loss_coef: float = 1.0
    lambda_corr: float = 1.0
    beta_demo: float = 0.2

    def __post_init__(self) -> None:
        for name in ("correction_batch_size", "demo_batch_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("tail_loss_coef", "lambda_corr", "beta_demo"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise TypeError(f"{name} must be a real number")
            if not math.isfinite(float(value)) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        active = self.tail_loss_coef
        active += self.lambda_corr if self.correction_enabled else 0.0
        active += self.beta_demo if self.demo_enabled else 0.0
        if active == 0:
            raise ValueError("at least one enabled loss coefficient must be positive")

    @property
    def actual_loss_weights(self) -> dict[str, float]:
        return {
            "tail_loss_coef": float(self.tail_loss_coef),
            "lambda_corr": float(self.lambda_corr) if self.correction_enabled else 0.0,
            "beta_demo": float(self.beta_demo) if self.demo_enabled else 0.0,
        }


@dataclass(frozen=True, kw_only=True)
class OptimizationConfig:
    """Conservative starting settings, not claimed to be optimal."""

    learning_rate: float = 1e-6
    weight_decay: float = 0.0
    gradient_clip_norm: float | None = 100.0
    trajectory_microbatch_size: int = 4

    def __post_init__(self) -> None:
        for name in ("learning_rate", "weight_decay"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise TypeError(f"{name} must be a real number")
            if not math.isfinite(float(value)) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.learning_rate == 0:
            raise ValueError("learning_rate must be positive")
        if self.gradient_clip_norm is not None and (
            not math.isfinite(self.gradient_clip_norm) or self.gradient_clip_norm <= 0
        ):
            raise ValueError("gradient_clip_norm must be finite and positive when enabled")
        if (
            isinstance(self.trajectory_microbatch_size, bool)
            or not isinstance(self.trajectory_microbatch_size, int)
            or self.trajectory_microbatch_size <= 0
        ):
            raise ValueError("trajectory_microbatch_size must be a positive integer")


@dataclass(frozen=True, kw_only=True)
class TailRLExperimentConfig:
    """Complete, serializable contract for one TailRL experiment."""

    train_config_name: str
    parent_sft_checkpoint: Path
    output_dir: Path
    rollout_dir: Path
    demo_dataset_dir: Path
    scoring_version: str = "staged_terminal_v1"
    group_size: int = 8
    groups_per_round: int = 4
    expected_demo_episodes: int = 50
    sampler: FlowSDEConfig = field(default_factory=_default_sampler)
    actions: ActionLayoutConfig = field(default_factory=ActionLayoutConfig)
    sources: SourceConfig = field(default_factory=SourceConfig)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)
    config_version: str = EXPERIMENT_CONFIG_VERSION

    def __post_init__(self) -> None:
        if self.config_version != EXPERIMENT_CONFIG_VERSION:
            raise ValueError(f"unsupported experiment config version {self.config_version!r}")
        for name in ("train_config_name", "scoring_version"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        for name in ("group_size", "groups_per_round", "expected_demo_episodes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.group_size < 2:
            raise ValueError("group_size must be at least 2")
        for name in ("parent_sft_checkpoint", "output_dir", "rollout_dir", "demo_dataset_dir"):
            value = getattr(self, name)
            if not isinstance(value, Path):
                object.__setattr__(self, name, Path(value))
        self._validate_output_separation()

    @property
    def trajectories_per_round(self) -> int:
        return self.group_size * self.groups_per_round

    def resolved(self, repo_root: str | os.PathLike[str]) -> TailRLExperimentConfig:
        """Return a copy with every path resolved relative to ``repo_root``."""

        root = Path(repo_root).expanduser().resolve(strict=False)

        def resolve(path: Path) -> Path:
            expanded = path.expanduser()
            return (expanded if expanded.is_absolute() else root / expanded).resolve(strict=False)

        return TailRLExperimentConfig(
            train_config_name=self.train_config_name,
            parent_sft_checkpoint=resolve(self.parent_sft_checkpoint),
            output_dir=resolve(self.output_dir),
            rollout_dir=resolve(self.rollout_dir),
            demo_dataset_dir=resolve(self.demo_dataset_dir),
            scoring_version=self.scoring_version,
            group_size=self.group_size,
            groups_per_round=self.groups_per_round,
            expected_demo_episodes=self.expected_demo_episodes,
            sampler=self.sampler,
            actions=self.actions,
            sources=self.sources,
            optimization=self.optimization,
            config_version=self.config_version,
        )

    def validate_runtime_paths(
        self,
        *,
        require_parent_sft: bool = True,
        require_rollouts: bool = True,
        require_demo: bool | None = None,
    ) -> None:
        """Fail closed for every enabled runtime input.

        This method never substitutes ``pi05_base_pytorch`` when the SFT
        checkpoint is absent.  Callers may disable requirements only for
        commands which genuinely do not consume that source (for example an
        advantage-only report does not need model weights).
        """

        self._validate_output_separation()
        if require_parent_sft:
            weights = self.parent_sft_checkpoint / "model.safetensors"
            if not weights.is_file():
                raise FileNotFoundError(
                    "completed 50-episode SFT checkpoint is required; expected "
                    f"{weights}. The base checkpoint will not be used as a fallback."
                )
        if require_rollouts and not self.rollout_dir.is_dir():
            raise FileNotFoundError(f"rollout directory does not exist: {self.rollout_dir}")

        demo_required = self.sources.demo_enabled if require_demo is None else require_demo
        if demo_required:
            info_path = self.demo_dataset_dir / "meta" / "info.json"
            if not info_path.is_file():
                raise FileNotFoundError(f"LeRobot demo metadata does not exist: {info_path}")
            try:
                info = json.loads(info_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"could not read valid LeRobot metadata from {info_path}") from exc
            observed = info.get("total_episodes")
            if observed != self.expected_demo_episodes:
                raise ValueError(
                    f"demo episode count mismatch: expected {self.expected_demo_episodes}, got {observed!r}"
                )

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        for name in ("parent_sft_checkpoint", "output_dir", "rollout_dir", "demo_dataset_dir"):
            value[name] = str(value[name])
        return value

    def _validate_output_separation(self) -> None:
        parent = self.parent_sft_checkpoint.expanduser().resolve(strict=False)
        output = self.output_dir.expanduser().resolve(strict=False)
        if parent == output or parent in output.parents or output in parent.parents:
            raise ValueError("TailRL output_dir and parent_sft_checkpoint must be separate sibling trees")


def load_experiment_config(
    path: str | os.PathLike[str],
    *,
    repo_root: str | os.PathLike[str] | None = None,
) -> TailRLExperimentConfig:
    """Load strict JSON and resolve paths against the repository root."""

    config_path = Path(path).expanduser().resolve(strict=True)
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON experiment config: {config_path}") from exc
    if not isinstance(raw, dict):
        raise ValueError("experiment config root must be a JSON object")
    allowed = {
        "config_version",
        "train_config_name",
        "parent_sft_checkpoint",
        "output_dir",
        "rollout_dir",
        "demo_dataset_dir",
        "scoring_version",
        "group_size",
        "groups_per_round",
        "expected_demo_episodes",
        "sampler",
        "actions",
        "sources",
        "optimization",
    }
    unknown = set(raw).difference(allowed)
    if unknown:
        raise ValueError(f"unknown experiment config fields: {sorted(unknown)}")
    required = {
        "train_config_name",
        "parent_sft_checkpoint",
        "output_dir",
        "rollout_dir",
        "demo_dataset_dir",
    }
    missing = required.difference(raw)
    if missing:
        raise ValueError(f"missing experiment config fields: {sorted(missing)}")

    kwargs = dict(raw)
    kwargs["sampler"] = FlowSDEConfig(**kwargs["sampler"]) if "sampler" in kwargs else _default_sampler()
    kwargs["actions"] = ActionLayoutConfig(**kwargs.get("actions", {}))
    kwargs["sources"] = SourceConfig(**kwargs.get("sources", {}))
    kwargs["optimization"] = OptimizationConfig(**kwargs.get("optimization", {}))
    config = TailRLExperimentConfig(**kwargs)
    return config.resolved(Path.cwd() if repo_root is None else repo_root)


__all__ = [
    "EXPERIMENT_CONFIG_VERSION",
    "ActionLayoutConfig",
    "OptimizationConfig",
    "SourceConfig",
    "TailRLExperimentConfig",
    "load_experiment_config",
]
