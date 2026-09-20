"""Strict synchronous, on-policy TailRL round updates.

This module deliberately contains no rollout collection or model-specific
logic.  The caller owns saved Flow-SDE transition payloads and supplies a
callback that recomputes the log-probability of those exact transitions under
the current policy.  Stored old log-probabilities are used only for the
same-parameter audit; the actor objective is directly ``-A * log p_theta``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, TypeAlias

import torch
from torch import nn

from openpi.training.tailrl.advantages import compute_grouped_tail_advantages
from openpi.training.tailrl.losses import SourceLoss
from openpi.training.tailrl.losses import tail_policy_loss
from openpi.training.tailrl.schema import RolloutGroupKey

CurrentLogProbFn: TypeAlias = Callable[[Sequence["OnPolicyTrajectory"]], torch.Tensor]
AuxiliaryLossFn: TypeAlias = Callable[[], SourceLoss]
PolicyVersionFn: TypeAlias = Callable[[], str]

_CHECKPOINT_FORMAT_VERSION = "tailrl_trainer_v1"


@dataclass(frozen=True)
class TailRLTrainerConfig:
    """Fixed-shape synchronous-round and loss configuration."""

    group_size: int = 8
    groups_per_round: int = 4
    tail_loss_coef: float = 1.0
    lambda_corr: float = 1.0
    beta_demo: float = 0.2
    correction_enabled: bool = False
    demo_enabled: bool = False
    old_logprob_atol: float = 1e-5
    old_logprob_rtol: float = 1e-5

    def __post_init__(self) -> None:
        if self.group_size < 2:
            raise ValueError("group_size must be at least 2")
        if self.groups_per_round <= 0:
            raise ValueError("groups_per_round must be positive")
        for name in ("tail_loss_coef", "lambda_corr", "beta_demo"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        for name in ("old_logprob_atol", "old_logprob_rtol"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        active_weight = self.tail_loss_coef
        active_weight += self.lambda_corr if self.correction_enabled else 0.0
        active_weight += self.beta_demo if self.demo_enabled else 0.0
        if active_weight == 0:
            raise ValueError("at least one enabled loss coefficient must be positive")

    @property
    def trajectories_per_round(self) -> int:
        return self.group_size * self.groups_per_round

    def actual_loss_weights(self) -> dict[str, float]:
        return {
            "tail_loss_coef": self.tail_loss_coef,
            "lambda_corr": self.lambda_corr if self.correction_enabled else 0.0,
            "beta_demo": self.beta_demo if self.demo_enabled else 0.0,
        }


@dataclass(frozen=True)
class OnPolicyTrajectory:
    """One scored trajectory and its saved probability-bearing transitions.

    ``transition_payload`` must contain the saved stochastic denoising
    transition(s), not merely the final action.  Its type is model-specific and
    intentionally opaque to this orchestration layer.
    """

    trajectory_id: str
    group_key: RolloutGroupKey
    reward: float
    transition_payload: object
    saved_old_log_probs: torch.Tensor
    decision_mask: torch.Tensor

    def __post_init__(self) -> None:
        if not isinstance(self.trajectory_id, str) or not self.trajectory_id.strip():
            raise ValueError("trajectory_id must be a non-empty string")
        if not isinstance(self.group_key, RolloutGroupKey):
            raise TypeError("group_key must be a RolloutGroupKey")
        if self.transition_payload is None:
            raise ValueError("transition_payload must contain the saved transition data")
        reward = float(self.reward)
        if not math.isfinite(reward) or not 0.0 <= reward <= 1.0:
            raise ValueError("reward must be finite and in [0, 1]")
        if not isinstance(self.saved_old_log_probs, torch.Tensor):
            raise TypeError("saved_old_log_probs must be a torch.Tensor")
        if self.saved_old_log_probs.ndim != 1:
            raise ValueError("saved_old_log_probs must be rank 1")
        if not isinstance(self.decision_mask, torch.Tensor):
            raise TypeError("decision_mask must be a torch.Tensor")
        if self.decision_mask.dtype != torch.bool or self.decision_mask.shape != self.saved_old_log_probs.shape:
            raise ValueError("decision_mask must be boolean and match saved_old_log_probs")
        if not self.decision_mask.any():
            raise ValueError("a trajectory must contain at least one valid policy decision")
        if not torch.isfinite(self.saved_old_log_probs[self.decision_mask]).all():
            raise ValueError("valid saved_old_log_probs contain NaN or Inf")

        # Probability records are immutable audit data even if the collector
        # later reuses its tensor buffers.
        object.__setattr__(self, "reward", reward)
        object.__setattr__(self, "saved_old_log_probs", self.saved_old_log_probs.detach().clone())
        object.__setattr__(self, "decision_mask", self.decision_mask.detach().clone())


@dataclass(frozen=True)
class RoundUpdateResult:
    round_id: str
    previous_policy_version: str
    policy_version: str
    global_step: int
    completed_rounds: int
    optimizer_steps: int
    raw_losses: Mapping[str, float | None]
    weighted_losses: Mapping[str, float | None]
    actual_loss_weights: Mapping[str, float]
    zero_signal_group_fraction: float


@dataclass(frozen=True)
class TrainerCheckpointMetadata:
    """JSON metadata required to audit or strictly resume a trainer."""

    policy_version: str
    parent_sft_checkpoint: str
    trainer_config: Mapping[str, Any]
    scoring_version: str
    sampler_config: Mapping[str, Any]
    actual_loss_weights: Mapping[str, float]
    global_step: int
    completed_rounds: int
    format_version: str = _CHECKPOINT_FORMAT_VERSION

    def __post_init__(self) -> None:
        if self.format_version != _CHECKPOINT_FORMAT_VERSION:
            raise ValueError(f"unsupported checkpoint format {self.format_version!r}")
        for name in ("policy_version", "parent_sft_checkpoint", "scoring_version"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if self.global_step < 0 or self.completed_rounds < 0:
            raise ValueError("global_step and completed_rounds must be non-negative")
        if self.global_step != self.completed_rounds:
            raise ValueError("strict TailRL training requires one global step per completed round")
        _canonical_json(dict(self.trainer_config), field_name="trainer_config")
        _canonical_json(dict(self.sampler_config), field_name="sampler_config")
        weights = dict(self.actual_loss_weights)
        if set(weights) != {"tail_loss_coef", "lambda_corr", "beta_demo"}:
            raise ValueError("actual_loss_weights has unexpected fields")
        if any(not math.isfinite(float(value)) or float(value) < 0 for value in weights.values()):
            raise ValueError("actual loss weights must be finite and non-negative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": self.format_version,
            "policy_version": self.policy_version,
            "parent_sft_checkpoint": self.parent_sft_checkpoint,
            "trainer_config": dict(self.trainer_config),
            "scoring_version": self.scoring_version,
            "sampler_config": dict(self.sampler_config),
            "actual_loss_weights": dict(self.actual_loss_weights),
            "global_step": self.global_step,
            "completed_rounds": self.completed_rounds,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> TrainerCheckpointMetadata:
        required = {
            "format_version",
            "policy_version",
            "parent_sft_checkpoint",
            "trainer_config",
            "scoring_version",
            "sampler_config",
            "actual_loss_weights",
            "global_step",
            "completed_rounds",
        }
        missing = required.difference(value)
        if missing:
            raise ValueError(f"checkpoint metadata is missing fields: {sorted(missing)}")
        return cls(
            format_version=value["format_version"],
            policy_version=value["policy_version"],
            parent_sft_checkpoint=value["parent_sft_checkpoint"],
            trainer_config=value["trainer_config"],
            scoring_version=value["scoring_version"],
            sampler_config=value["sampler_config"],
            actual_loss_weights=value["actual_loss_weights"],
            global_step=value["global_step"],
            completed_rounds=value["completed_rounds"],
        )


@dataclass(frozen=True)
class ResumeRequirements:
    """Runtime facts that must exactly match a checkpoint before loading."""

    trainer_config: TailRLTrainerConfig
    parent_sft_checkpoint: str
    scoring_version: str
    sampler_config: Mapping[str, Any]


class SynchronousTailRLTrainer:
    """Perform exactly one optimizer step for each complete on-policy round."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        current_logprob_fn: CurrentLogProbFn,
        *,
        policy_version: str,
        config: TailRLTrainerConfig | None = None,
        policy_version_fn: PolicyVersionFn | None = None,
        global_step: int = 0,
        completed_rounds: int = 0,
    ) -> None:
        if not isinstance(policy_version, str) or not policy_version.strip():
            raise ValueError("policy_version must be a non-empty string")
        if global_step < 0 or completed_rounds < 0:
            raise ValueError("global_step and completed_rounds must be non-negative")
        if global_step != completed_rounds:
            raise ValueError("strict TailRL training requires one global step per completed round")
        self.model = model
        self.optimizer = optimizer
        self.current_logprob_fn = current_logprob_fn
        self.config = TailRLTrainerConfig() if config is None else config
        self.policy_version = policy_version
        self.policy_version_fn = policy_version_fn
        self.global_step = global_step
        self.completed_rounds = completed_rounds
        self._round_active = False

    def train_round(
        self,
        trajectories: Sequence[OnPolicyTrajectory],
        *,
        next_policy_version: str,
        microbatch_size: int | None = None,
        correction_loss_fn: AuxiliaryLossFn | None = None,
        demo_loss_fn: AuxiliaryLossFn | None = None,
    ) -> RoundUpdateResult:
        """Train on one complete round, then and only then call ``step`` once."""

        if self._round_active:
            raise RuntimeError("a TailRL round update is already active")
        if not isinstance(next_policy_version, str) or not next_policy_version.strip():
            raise ValueError("next_policy_version must be a non-empty string")
        if next_policy_version == self.policy_version:
            raise ValueError("next_policy_version must differ from the sampled policy version")
        if microbatch_size is None:
            microbatch_size = len(trajectories)
        if microbatch_size <= 0:
            raise ValueError("microbatch_size must be positive")
        self._validate_auxiliary_callbacks(correction_loss_fn, demo_loss_fn)
        round_id, group_keys = self._validate_round(trajectories)

        rewards = torch.tensor([trajectory.reward for trajectory in trajectories], dtype=torch.float64)
        advantage_result = compute_grouped_tail_advantages(
            rewards,
            group_keys,
            expected_group_size=self.config.group_size,
        )
        full_group_sizes = dict.fromkeys(set(group_keys), self.config.group_size)

        expected_policy_version = self.policy_version
        parameter_versions = self._parameter_versions()
        raw_values: dict[str, float | None] = {"tail": 0.0, "correction": None, "demo": None}
        weighted_values: dict[str, float | None] = {"tail": 0.0, "correction": None, "demo": None}
        self._round_active = True
        self.optimizer.zero_grad(set_to_none=True)
        try:
            self._assert_policy_unchanged(expected_policy_version, parameter_versions)
            for start in range(0, len(trajectories), microbatch_size):
                stop = min(start + microbatch_size, len(trajectories))
                microbatch = trajectories[start:stop]
                current_log_probs = self.current_logprob_fn(microbatch)
                self._assert_policy_unchanged(expected_policy_version, parameter_versions)
                old_log_probs, decision_mask = _pad_old_log_probs(microbatch, current_log_probs)
                _validate_same_parameter_log_probs(
                    current_log_probs,
                    old_log_probs,
                    decision_mask,
                    atol=self.config.old_logprob_atol,
                    rtol=self.config.old_logprob_rtol,
                )

                tail = tail_policy_loss(
                    current_log_probs,
                    decision_mask,
                    advantage_result.advantages[start:stop].to(
                        device=current_log_probs.device,
                        dtype=current_log_probs.dtype,
                    ),
                    group_keys[start:stop],
                    full_group_sizes=full_group_sizes,
                    total_group_count=self.config.groups_per_round,
                )
                weighted_tail = tail.value * self.config.tail_loss_coef
                if self.config.tail_loss_coef > 0 and not weighted_tail.requires_grad:
                    raise ValueError("current_logprob_fn must return differentiable current log-probabilities")
                if weighted_tail.requires_grad:
                    weighted_tail.backward()
                raw_values["tail"] += float(tail.value.detach().cpu())
                weighted_values["tail"] += float(weighted_tail.detach().cpu())
                self._assert_policy_unchanged(expected_policy_version, parameter_versions)

            for name, callback, coefficient in (
                ("correction", correction_loss_fn, self.config.lambda_corr),
                ("demo", demo_loss_fn, self.config.beta_demo),
            ):
                if callback is None:
                    continue
                source = callback()
                self._assert_policy_unchanged(expected_policy_version, parameter_versions)
                _validate_source_loss(source, name)
                weighted = source.value * coefficient
                if coefficient > 0 and not weighted.requires_grad:
                    raise ValueError(f"enabled {name} loss must be differentiable")
                if weighted.requires_grad:
                    weighted.backward()
                raw_values[name] = float(source.value.detach().cpu())
                weighted_values[name] = float(weighted.detach().cpu())
                self._assert_policy_unchanged(expected_policy_version, parameter_versions)

            self._assert_policy_unchanged(expected_policy_version, parameter_versions)
            self.optimizer.step()
        except Exception:
            self.optimizer.zero_grad(set_to_none=True)
            raise
        finally:
            self._round_active = False

        self.optimizer.zero_grad(set_to_none=True)
        self.global_step += 1
        self.completed_rounds += 1
        self.policy_version = next_policy_version
        return RoundUpdateResult(
            round_id=round_id,
            previous_policy_version=expected_policy_version,
            policy_version=self.policy_version,
            global_step=self.global_step,
            completed_rounds=self.completed_rounds,
            optimizer_steps=1,
            raw_losses=raw_values,
            weighted_losses=weighted_values,
            actual_loss_weights=self.config.actual_loss_weights(),
            zero_signal_group_fraction=advantage_result.zero_signal_fraction,
        )

    def checkpoint_metadata(
        self,
        *,
        parent_sft_checkpoint: str | os.PathLike[str],
        scoring_version: str,
        sampler_config: Mapping[str, Any],
    ) -> TrainerCheckpointMetadata:
        return TrainerCheckpointMetadata(
            policy_version=self.policy_version,
            parent_sft_checkpoint=_normalized_path(parent_sft_checkpoint),
            trainer_config=asdict(self.config),
            scoring_version=scoring_version,
            sampler_config=dict(sampler_config),
            actual_loss_weights=self.config.actual_loss_weights(),
            global_step=self.global_step,
            completed_rounds=self.completed_rounds,
        )

    def _validate_auxiliary_callbacks(
        self,
        correction_loss_fn: AuxiliaryLossFn | None,
        demo_loss_fn: AuxiliaryLossFn | None,
    ) -> None:
        for name, enabled, callback in (
            ("correction", self.config.correction_enabled, correction_loss_fn),
            ("demo", self.config.demo_enabled, demo_loss_fn),
        ):
            if enabled and callback is None:
                raise ValueError(f"{name} source is enabled but no independent loss callback was supplied")
            if not enabled and callback is not None:
                raise ValueError(f"{name} loss callback was supplied while the source is disabled")

    def _validate_round(self, trajectories: Sequence[OnPolicyTrajectory]) -> tuple[str, list[RolloutGroupKey]]:
        expected = self.config.trajectories_per_round
        if len(trajectories) != expected:
            raise ValueError(f"a round must contain exactly {expected} trajectories, got {len(trajectories)}")
        if any(not isinstance(trajectory, OnPolicyTrajectory) for trajectory in trajectories):
            raise TypeError("all round entries must be OnPolicyTrajectory instances")
        ids = [trajectory.trajectory_id for trajectory in trajectories]
        if len(set(ids)) != len(ids):
            raise ValueError("trajectory_id values must be unique within a round")

        round_ids = {trajectory.group_key.round_id for trajectory in trajectories}
        policy_versions = {trajectory.group_key.policy_version for trajectory in trajectories}
        if len(round_ids) != 1:
            raise ValueError("a synchronous round cannot mix round_id values")
        if policy_versions != {self.policy_version}:
            raise ValueError(
                f"round policy_version must be exactly {self.policy_version!r}, got {sorted(policy_versions)!r}"
            )

        group_keys = [trajectory.group_key for trajectory in trajectories]
        counts: dict[RolloutGroupKey, int] = {}
        for key in group_keys:
            counts[key] = counts.get(key, 0) + 1
        if len(counts) != self.config.groups_per_round:
            raise ValueError(
                f"a round must contain exactly {self.config.groups_per_round} composite groups, got {len(counts)}"
            )
        incomplete = {key: count for key, count in counts.items() if count != self.config.group_size}
        if incomplete:
            summary = {str(key.to_dict()): count for key, count in incomplete.items()}
            raise ValueError(f"all rollout groups must be complete: {summary}")
        return next(iter(round_ids)), group_keys

    def _parameter_versions(self) -> tuple[tuple[int, int], ...]:
        # Tensor's mutation counter is the only cheap way to catch an
        # out-of-band optimizer step without cloning a production-size policy.
        return tuple((id(parameter), parameter._version) for parameter in self.model.parameters())  # noqa: SLF001

    def _assert_policy_unchanged(
        self,
        expected_policy_version: str,
        expected_parameter_versions: tuple[tuple[int, int], ...],
    ) -> None:
        if self.policy_version != expected_policy_version:
            raise RuntimeError("policy_version changed during synchronous round accumulation")
        if self.policy_version_fn is not None and self.policy_version_fn() != expected_policy_version:
            raise RuntimeError("external policy version changed during synchronous round accumulation")
        if self._parameter_versions() != expected_parameter_versions:
            raise RuntimeError("model parameters changed before the round's single optimizer step")


def save_trainer_checkpoint(
    checkpoint_dir: str | os.PathLike[str],
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    metadata: TrainerCheckpointMetadata,
) -> Path:
    """Atomically create an immutable checkpoint directory.

    The output may not be the parent SFT directory or live beneath it, and an
    existing output is never replaced.
    """

    target = Path(checkpoint_dir).expanduser().resolve(strict=False)
    parent_sft = Path(metadata.parent_sft_checkpoint).expanduser().resolve(strict=False)
    if target == parent_sft or parent_sft in target.parents:
        raise ValueError("TailRL output must be separate from the parent SFT checkpoint")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"checkpoint already exists: {target}")

    temporary = Path(tempfile.mkdtemp(prefix=f".{target.name}.tmp-", dir=target.parent))
    try:
        torch.save(model.state_dict(), temporary / "model.pt")
        torch.save(optimizer.state_dict(), temporary / "optimizer.pt")
        metadata_path = temporary / "metadata.json"
        metadata_path.write_text(
            json.dumps(metadata.to_dict(), sort_keys=True, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, target)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return target


def load_trainer_checkpoint(
    checkpoint_dir: str | os.PathLike[str],
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    requirements: ResumeRequirements,
    *,
    map_location: str | torch.device = "cpu",
) -> TrainerCheckpointMetadata:
    """Strictly validate metadata, then restore model and optimizer state."""

    checkpoint = Path(checkpoint_dir).expanduser().resolve(strict=False)
    metadata_path = checkpoint / "metadata.json"
    try:
        raw_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read valid checkpoint metadata from {metadata_path}") from exc
    if not isinstance(raw_metadata, dict):
        raise ValueError("checkpoint metadata must be a JSON object")
    metadata = TrainerCheckpointMetadata.from_dict(raw_metadata)
    _validate_resume_metadata(metadata, requirements)

    model_path = checkpoint / "model.pt"
    optimizer_path = checkpoint / "optimizer.pt"
    if not model_path.is_file() or not optimizer_path.is_file():
        raise ValueError("checkpoint is missing model.pt or optimizer.pt")
    model_state = torch.load(model_path, map_location=map_location, weights_only=True)
    optimizer_state = torch.load(optimizer_path, map_location=map_location, weights_only=True)
    model.load_state_dict(model_state, strict=True)
    optimizer.load_state_dict(optimizer_state)
    return metadata


def _pad_old_log_probs(
    trajectories: Sequence[OnPolicyTrajectory], current_log_probs: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(current_log_probs, torch.Tensor) or current_log_probs.ndim != 2:
        raise ValueError("current_logprob_fn must return a rank-2 tensor [trajectories, decisions]")
    if current_log_probs.shape[0] != len(trajectories):
        raise ValueError(
            f"current_logprob_fn returned {current_log_probs.shape[0]} trajectories, expected {len(trajectories)}"
        )
    expected_decisions = max(trajectory.saved_old_log_probs.numel() for trajectory in trajectories)
    if current_log_probs.shape[1] < expected_decisions:
        raise ValueError(
            f"current_logprob_fn returned {current_log_probs.shape[1]} decisions, expected at least {expected_decisions}"
        )
    old = torch.zeros_like(current_log_probs)
    mask = torch.zeros(current_log_probs.shape, dtype=torch.bool, device=current_log_probs.device)
    for index, trajectory in enumerate(trajectories):
        length = trajectory.saved_old_log_probs.numel()
        old[index, :length] = trajectory.saved_old_log_probs.to(
            device=current_log_probs.device,
            dtype=current_log_probs.dtype,
        )
        mask[index, :length] = trajectory.decision_mask.to(device=current_log_probs.device)
    return old, mask


def _validate_same_parameter_log_probs(
    current: torch.Tensor,
    old: torch.Tensor,
    mask: torch.Tensor,
    *,
    atol: float,
    rtol: float,
) -> None:
    if not torch.isfinite(current[mask]).all():
        raise ValueError("current saved-transition log-probabilities contain NaN or Inf")
    if torch.allclose(current.detach()[mask], old[mask], atol=atol, rtol=rtol):
        return
    maximum_error = float((current.detach()[mask] - old[mask]).abs().max().cpu())
    raise RuntimeError(
        "old/current saved-transition log-probabilities differ before update "
        f"(maximum absolute error {maximum_error:.6g}); refusing the off-policy round"
    )


def _validate_source_loss(source: SourceLoss, name: str) -> None:
    if not isinstance(source, SourceLoss):
        raise TypeError(f"{name} loss callback must return SourceLoss")
    if source.value.numel() != 1 or not torch.isfinite(source.value.detach()).all():
        raise ValueError(f"{name} loss must be a finite scalar")
    if source.effective_samples <= 0 or source.effective_elements <= 0:
        raise ValueError(f"{name} loss must report positive effective sample and element counts")
    if not source.trajectory_reduction:
        raise ValueError(f"{name} loss must describe its independent reduction")


def _validate_resume_metadata(metadata: TrainerCheckpointMetadata, requirements: ResumeRequirements) -> None:
    expected_parent = _normalized_path(requirements.parent_sft_checkpoint)
    checks = {
        "trainer_config": (metadata.trainer_config, asdict(requirements.trainer_config)),
        "parent_sft_checkpoint": (metadata.parent_sft_checkpoint, expected_parent),
        "scoring_version": (metadata.scoring_version, requirements.scoring_version),
        "sampler_config": (metadata.sampler_config, dict(requirements.sampler_config)),
        "actual_loss_weights": (
            metadata.actual_loss_weights,
            requirements.trainer_config.actual_loss_weights(),
        ),
    }
    mismatches = [name for name, (actual, expected) in checks.items() if not _equal_serialized(actual, expected)]
    if mismatches:
        raise ValueError(f"strict resume metadata mismatch: {', '.join(mismatches)}")


def _normalized_path(value: str | os.PathLike[str]) -> str:
    return str(Path(value).expanduser().resolve(strict=False))


def _equal_serialized(actual: object, expected: object) -> bool:
    if isinstance(actual, Mapping) or isinstance(expected, Mapping):
        return _canonical_json(actual, field_name="resume value") == _canonical_json(
            expected, field_name="resume requirement"
        )
    return actual == expected


def _canonical_json(value: object, *, field_name: str) -> str:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be JSON serializable without NaN or Inf") from exc
