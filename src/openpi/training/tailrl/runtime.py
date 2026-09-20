"""Production bridge from persisted TailRL rounds to the PyTorch pi0.5 actor.

The math and synchronous update orchestration intentionally live in the
smaller :mod:`advantages`, :mod:`flow_sde`, :mod:`losses`, and :mod:`trainer`
modules.  This module is the model-specific boundary which:

* loads one explicitly requested, completed SFT checkpoint (never base weights),
* recreates the policy-server input transforms from that checkpoint's assets,
* recomputes the saved Flow-SDE transition probability for every decision,
* supplies independently sampled correction/demo flow-matching losses, and
* atomically exports a deployable safetensors checkpoint after one 4x8 round.

No function in this module collects data or talks to robot hardware.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import copy
from dataclasses import asdict
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import shutil
import tempfile
from typing import Any, Protocol, TypeAlias

import numpy as np
import torch
from torch import nn
import tree

from openpi.training.tailrl.advantages import compute_grouped_tail_advantages
from openpi.training.tailrl.experiment_config import TailRLExperimentConfig
from openpi.training.tailrl.losses import ParameterAudit
from openpi.training.tailrl.losses import SourceLoss
from openpi.training.tailrl.losses import configure_pi05_action_trainable
from openpi.training.tailrl.losses import masked_flow_matching_loss
from openpi.training.tailrl.losses import tail_policy_loss
from openpi.training.tailrl.trainer import OnPolicyTrajectory
from openpi.training.tailrl.trainer import RoundUpdateResult
from openpi.training.tailrl.trainer import SynchronousTailRLTrainer
from openpi.training.tailrl.trainer import TailRLTrainerConfig

_RUNTIME_FORMAT_VERSION = "tailrl_pi05_runtime_v1"
ObservationFactory: TypeAlias = Callable[[dict[str, Any]], object]
RecomputeLogProb: TypeAlias = Callable[[nn.Module, object, object], torch.Tensor]
TransitionToDevice: TypeAlias = Callable[[object, torch.device], object]


@dataclass(frozen=True)
class TransformedInput:
    """One batched model observation and its optional flow target."""

    observation: object
    actions: torch.Tensor | None


class ExactPi05InputPipeline:
    """Apply the same unbatched transforms and batching used by ``Policy``.

    The callable passed to the constructor is built from the training data
    config, but deliberately excludes the LeRobot-only repack transform.  A
    rollout observation is the exact wire payload received by the policy
    server, so applying the dataset repack a second time would corrupt it.
    """

    def __init__(
        self,
        transform: Callable[[dict[str, Any]], dict[str, Any]],
        *,
        device: torch.device | str,
        observation_factory: ObservationFactory | None = None,
    ) -> None:
        if not callable(transform):
            raise TypeError("transform must be callable")
        self._transform = transform
        self.device = torch.device(device)
        if observation_factory is None:
            from openpi.models.model import Observation

            observation_factory = Observation.from_dict
        self._observation_factory = observation_factory

    def transform_one(
        self,
        wire_observation: Mapping[str, Any],
        *,
        actions: torch.Tensor | np.ndarray | None = None,
    ) -> TransformedInput:
        if not isinstance(wire_observation, Mapping):
            raise TypeError("saved wire observation must be a mapping")
        payload = copy.deepcopy(dict(wire_observation))
        if actions is not None:
            if "actions" in payload:
                raise ValueError("saved wire observation unexpectedly already contains actions")
            payload["actions"] = np.asarray(actions.detach().cpu() if isinstance(actions, torch.Tensor) else actions)
        transformed = self._transform(payload)
        if not isinstance(transformed, dict):
            raise TypeError("pi0.5 input transforms must return a dictionary")

        def to_batched_tensor(value: Any) -> torch.Tensor:
            array = np.array(value)
            if array.dtype.hasobject:
                raise ValueError("transformed pi0.5 input contains an object array")
            return torch.from_numpy(array).to(self.device)[None, ...]

        tensors = tree.map_structure(to_batched_tensor, transformed)
        transformed_actions = tensors.pop("actions", None)
        observation = self._observation_factory(tensors)
        return TransformedInput(observation=observation, actions=transformed_actions)


@dataclass(frozen=True)
class FlowMatchingBatch:
    """One independently sampled and explicitly masked SFT source batch."""

    observation: object
    actions: torch.Tensor
    valid_action_mask: torch.Tensor
    sample_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.actions, torch.Tensor) or self.actions.ndim != 3:
            raise ValueError("flow-matching actions must have shape [B,H,A]")
        if (
            not isinstance(self.valid_action_mask, torch.Tensor)
            or self.valid_action_mask.dtype != torch.bool
            or self.valid_action_mask.shape != self.actions.shape
        ):
            raise ValueError("flow-matching valid_action_mask must be boolean and match actions")
        if not self.valid_action_mask.flatten(start_dim=1).any(dim=1).all():
            raise ValueError("every flow-matching sample must contain a valid target")
        if self.sample_ids and len(self.sample_ids) != self.actions.shape[0]:
            raise ValueError("sample_ids must be empty or match the batch size")


class FlowMatchingBatchSource(Protocol):
    def sample(self, *, device: torch.device | str) -> object: ...


class Pi05CurrentLogProb:
    """Recompute each saved stochastic transition under the current actor."""

    def __init__(
        self,
        model: nn.Module,
        input_pipeline: ExactPi05InputPipeline,
        *,
        device: torch.device | str,
        recompute_fn: RecomputeLogProb | None = None,
        transition_to_device: TransitionToDevice | None = None,
    ) -> None:
        self.model = model
        self.input_pipeline = input_pipeline
        self.device = torch.device(device)
        self._recompute_fn = _recompute_pi05_logprob if recompute_fn is None else recompute_fn
        self._transition_to_device = (
            _decision_transition_to_device if transition_to_device is None else transition_to_device
        )

    def __call__(self, trajectories: Sequence[OnPolicyTrajectory]) -> torch.Tensor:
        records = tuple(trajectories)
        if not records:
            raise ValueError("log-probability recomputation requires at least one trajectory")
        rows: list[torch.Tensor] = []
        maximum_decisions = 0
        was_training = self.model.training
        self.model.eval()
        try:
            for trajectory in records:
                decisions = getattr(trajectory.transition_payload, "decisions", None)
                if not isinstance(decisions, tuple) or not decisions:
                    raise TypeError(
                        "trajectory transition_payload must expose a non-empty tuple of saved policy decisions"
                    )
                scores: list[torch.Tensor] = []
                for decision in decisions:
                    wire_observation = getattr(decision, "observation", None)
                    transformed = self.input_pipeline.transform_one(wire_observation)
                    transition = self._transition_to_device(decision, self.device)
                    score = self._recompute_fn(self.model, transformed.observation, transition)
                    if not isinstance(score, torch.Tensor) or score.shape != (1,):
                        raise ValueError("one saved policy decision must recompute to one scalar log-probability")
                    if not torch.isfinite(score).all():
                        raise ValueError("recomputed policy log-probability contains NaN or Inf")
                    scores.append(score[0])
                row = torch.stack(scores)
                maximum_decisions = max(maximum_decisions, row.numel())
                rows.append(row)
        finally:
            self.model.train(was_training)
        return torch.stack([torch.nn.functional.pad(row, (0, maximum_decisions - row.numel())) for row in rows])


class MaskedFlowMatchingLoss:
    """Trainer callback for one independently sampled correction/demo batch."""

    def __init__(
        self,
        model: nn.Module,
        source: FlowMatchingBatchSource | None,
        *,
        device: torch.device | str,
        prepared_batch: FlowMatchingBatch | None = None,
    ) -> None:
        if (source is None) == (prepared_batch is None):
            raise ValueError("provide exactly one of source or prepared_batch")
        self.model = model
        self.source = source
        self.device = torch.device(device)
        self.prepared_batch = prepared_batch
        self.last_loss: SourceLoss | None = None

    def __call__(self) -> SourceLoss:
        if self.prepared_batch is None:
            if self.source is None:  # pragma: no cover - constructor invariant
                raise RuntimeError("flow-matching source is unavailable")
            batch = _coerce_flow_matching_batch(self.source.sample(device=self.device))
        else:
            batch = self.prepared_batch
        actions = batch.actions.to(device=self.device, dtype=torch.float32)
        mask = batch.valid_action_mask.to(device=self.device)
        was_training = self.model.training
        self.model.train()
        try:
            elementwise = self.model(
                batch.observation,
                actions,
                valid_action_mask=mask,
            )
        finally:
            self.model.train(was_training)
        if not isinstance(elementwise, torch.Tensor) or elementwise.shape != actions.shape:
            raise ValueError("pi0.5 forward must return elementwise [B,H,A] flow-matching loss")
        self.last_loss = masked_flow_matching_loss(elementwise, mask)
        return self.last_loss


class GradientClippedAdamW(torch.optim.AdamW):
    """AdamW which records the norm immediately before and after pre-step clip."""

    def __init__(self, parameters: Sequence[nn.Parameter], *, max_grad_norm: float | None, **kwargs: Any) -> None:
        params = tuple(parameters)
        if not params:
            raise ValueError("optimizer requires at least one trainable parameter")
        if max_grad_norm is not None and (not math.isfinite(max_grad_norm) or max_grad_norm <= 0):
            raise ValueError("max_grad_norm must be finite and positive when enabled")
        self._tailrl_parameters = params
        self.max_grad_norm = max_grad_norm
        self.last_pre_clip_grad_norm: float | None = None
        self.last_post_clip_grad_norm: float | None = None
        self.step_calls = 0
        super().__init__(params, **kwargs)

    def step(self, closure: Callable[[], float] | None = None) -> Any:
        self.last_pre_clip_grad_norm = _total_gradient_norm(self._tailrl_parameters)
        if self.max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(self._tailrl_parameters, self.max_grad_norm)
        self.last_post_clip_grad_norm = _total_gradient_norm(self._tailrl_parameters)
        self.step_calls += 1
        return super().step(closure)


@dataclass(frozen=True)
class RuntimeRoundResult:
    update: RoundUpdateResult
    checkpoint_dir: Path
    log: Mapping[str, Any]


@dataclass(frozen=True)
class RuntimeResumeState:
    policy_version: str
    global_step: int
    completed_rounds: int
    metadata: Mapping[str, Any]


@dataclass(frozen=True)
class SourceGradientDiagnostics:
    raw: Mapping[str, float | None]
    weighted: Mapping[str, float | None]
    effective_samples: Mapping[str, int]
    trajectory_reductions: Mapping[str, str]


class TailRLTrainingRuntime:
    """Own the actor, its fresh optimizer, and one-round update/export path."""

    def __init__(
        self,
        *,
        experiment: TailRLExperimentConfig,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        parameter_audit: ParameterAudit,
        current_logprob_fn: Callable[[Sequence[OnPolicyTrajectory]], torch.Tensor],
        device: torch.device | str,
        expected_policy_version: str,
        global_step: int = 0,
        completed_rounds: int = 0,
        resume_checkpoint: str | os.PathLike[str] | None = None,
        sampling_contract: Mapping[str, Any] | None = None,
    ) -> None:
        if not isinstance(expected_policy_version, str) or not expected_policy_version.strip():
            raise ValueError("expected_policy_version must be a non-empty string")
        if global_step < 0 or completed_rounds < 0 or global_step != completed_rounds:
            raise ValueError("TailRL runtime requires one global step per completed round")
        self.experiment = experiment
        self.model = model
        self.optimizer = optimizer
        self.parameter_audit = parameter_audit
        self.current_logprob_fn = current_logprob_fn
        self.device = torch.device(device)
        self.expected_policy_version = expected_policy_version
        self.global_step = global_step
        self.completed_rounds = completed_rounds
        self.resume_checkpoint = (
            None if resume_checkpoint is None else Path(resume_checkpoint).expanduser().resolve(strict=False)
        )
        self.sampling_contract = None if sampling_contract is None else dict(sampling_contract)

    def diagnose_round(
        self,
        trajectories: Sequence[OnPolicyTrajectory],
        *,
        correction_source: FlowMatchingBatchSource | None = None,
        demo_source: FlowMatchingBatchSource | None = None,
    ) -> SourceGradientDiagnostics:
        """Run the per-source diagnostic without changing actor or optimizer state."""

        records = tuple(trajectories)
        versions = {trajectory.group_key.policy_version for trajectory in records}
        if versions != {self.expected_policy_version}:
            raise ValueError("diagnostic collection policy_version does not match the loaded actor weights")
        config = trainer_config_from_experiment(self.experiment)
        return diagnose_source_gradients(
            self.model,
            records,
            self.current_logprob_fn,
            config,
            microbatch_size=self.experiment.optimization.trajectory_microbatch_size,
            correction_batch=_sample_source(correction_source, self.device),
            demo_batch=_sample_source(demo_source, self.device),
            device=self.device,
        )

    def train_round(
        self,
        trajectories: Sequence[OnPolicyTrajectory],
        *,
        next_policy_version: str,
        checkpoint_dir: str | os.PathLike[str] | None = None,
        correction_source: FlowMatchingBatchSource | None = None,
        demo_source: FlowMatchingBatchSource | None = None,
        episodes: Sequence[object] | None = None,
    ) -> RuntimeRoundResult:
        records = tuple(trajectories)
        if not records:
            raise ValueError("a TailRL update requires a complete rollout round")
        sampled_versions = {trajectory.group_key.policy_version for trajectory in records}
        if len(sampled_versions) != 1:
            raise ValueError("runtime cannot initialize a trainer from mixed policy versions")
        sampled_policy_version = next(iter(sampled_versions))
        if sampled_policy_version != self.expected_policy_version:
            raise ValueError(
                "collection policy_version does not match the loaded actor weights: "
                f"{sampled_policy_version!r} != {self.expected_policy_version!r}"
            )
        observed_sampling_contract = _extract_sampling_contract(records)
        if self.sampling_contract is not None and (
            _canonical_json(observed_sampling_contract) != _canonical_json(self.sampling_contract)
        ):
            raise ValueError("collection sampling/preprocessing contract differs from the loaded actor lineage")
        trainer_config = trainer_config_from_experiment(self.experiment)
        prepared_correction = _sample_source(correction_source, self.device)
        prepared_demo = _sample_source(demo_source, self.device)
        gradient_diagnostics = diagnose_source_gradients(
            self.model,
            records,
            self.current_logprob_fn,
            trainer_config,
            microbatch_size=self.experiment.optimization.trajectory_microbatch_size,
            correction_batch=prepared_correction,
            demo_batch=prepared_demo,
            device=self.device,
        )
        trainer = SynchronousTailRLTrainer(
            self.model,
            self.optimizer,
            self.current_logprob_fn,
            policy_version=sampled_policy_version,
            config=trainer_config,
            global_step=self.global_step,
            completed_rounds=self.completed_rounds,
        )
        correction_loss = (
            MaskedFlowMatchingLoss(self.model, None, device=self.device, prepared_batch=prepared_correction)
            if prepared_correction is not None
            else None
        )
        demo_loss = (
            MaskedFlowMatchingLoss(self.model, None, device=self.device, prepared_batch=prepared_demo)
            if prepared_demo is not None
            else None
        )
        update = trainer.train_round(
            records,
            next_policy_version=next_policy_version,
            microbatch_size=self.experiment.optimization.trajectory_microbatch_size,
            correction_loss_fn=correction_loss,
            demo_loss_fn=demo_loss,
        )
        log = build_round_log(
            records,
            update,
            episodes=episodes,
            correction_loss=None if correction_loss is None else correction_loss.last_loss,
            demo_loss=None if demo_loss is None else demo_loss.last_loss,
            optimizer=self.optimizer,
            source_gradient_diagnostics=gradient_diagnostics,
        )
        target = (
            self.experiment.output_dir / next_policy_version
            if checkpoint_dir is None
            else Path(checkpoint_dir).expanduser().resolve(strict=False)
        )
        metadata = {
            "format_version": _RUNTIME_FORMAT_VERSION,
            "policy_version": next_policy_version,
            "sampled_policy_version": sampled_policy_version,
            "parent_sft_checkpoint": str(self.experiment.parent_sft_checkpoint.expanduser().resolve(strict=False)),
            "train_config_name": self.experiment.train_config_name,
            "experiment_config": self.experiment.to_dict(),
            "trainer_config": asdict(trainer_config),
            "sampler_config": asdict(self.experiment.sampler),
            "sampling_contract": observed_sampling_contract,
            "actual_loss_weights": trainer_config.actual_loss_weights(),
            "global_step": update.global_step,
            "completed_rounds": update.completed_rounds,
            "optimizer": {
                "class": type(self.optimizer).__name__,
                "lineage_initialized_fresh_from_parent_sft": True,
                "state_restored_from": None if self.resume_checkpoint is None else str(self.resume_checkpoint),
                "learning_rate": self.experiment.optimization.learning_rate,
                "weight_decay": self.experiment.optimization.weight_decay,
                "gradient_clip_norm": self.experiment.optimization.gradient_clip_norm,
            },
            "parameter_audit": _parameter_audit_dict(self.parameter_audit),
            "round_log": log,
        }
        saved = save_deployable_checkpoint(
            target,
            self.model,
            self.optimizer,
            metadata,
            parent_sft_checkpoint=self.experiment.parent_sft_checkpoint,
        )
        self.expected_policy_version = next_policy_version
        self.global_step = update.global_step
        self.completed_rounds = update.completed_rounds
        self.sampling_contract = observed_sampling_contract
        return RuntimeRoundResult(update=update, checkpoint_dir=saved, log=log)


class CorrectionFlowMatchingSource:
    """Episode/segment/offset-balanced HUMAN correction source."""

    def __init__(
        self,
        corpus: object,
        loaded_step_observations: Mapping[tuple[str, int], Mapping[str, Any]],
        input_pipeline: ExactPi05InputPipeline,
        *,
        batch_size: int,
        action_horizon: int,
        network_action_dim: int,
        robot_action_dim: int,
        seed: int,
    ) -> None:
        for name, value in (
            ("batch_size", batch_size),
            ("action_horizon", action_horizon),
            ("network_action_dim", network_action_dim),
            ("robot_action_dim", robot_action_dim),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if robot_action_dim > network_action_dim:
            raise ValueError("robot_action_dim cannot exceed network_action_dim")
        self.corpus = corpus
        self.loaded_step_observations = loaded_step_observations
        self.input_pipeline = input_pipeline
        self.batch_size = batch_size
        self.action_horizon = action_horizon
        self.network_action_dim = network_action_dim
        self.robot_action_dim = robot_action_dim
        self.rng = random.Random(seed)

    def sample(self, *, device: torch.device | str) -> FlowMatchingBatch:
        from openpi.training.tailrl.corrections import CorrectionChunkConfig
        from openpi.training.tailrl.corrections import EncodedAction
        from openpi.training.tailrl.corrections import build_correction_chunk
        from openpi.training.tailrl.corrections import sample_correction_location

        requested_device = torch.device(device)
        observations: list[object] = []
        actions: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []
        sample_ids: list[str] = []
        raw_config = CorrectionChunkConfig(
            horizon=self.action_horizon,
            raw_action_dim=self.robot_action_dim,
            network_action_dim=self.robot_action_dim,
        )

        def identity_encoder(raw: torch.Tensor, _step: object) -> EncodedAction:
            return EncodedAction(raw, torch.ones_like(raw, dtype=torch.bool))

        for _ in range(self.batch_size):
            location = sample_correction_location(self.corpus, rng=self.rng)
            chunk = build_correction_chunk(location, raw_config, action_encoder=identity_encoder)
            first_step = location.segment.steps[location.offset]
            key = (chunk.episode_id, first_step.step_index)
            wire = self.loaded_step_observations.get(key)
            if wire is None:
                raise FileNotFoundError(
                    "enabled correction source is missing the lossless HUMAN observation "
                    f"for episode={key[0]!r}, step_index={key[1]}"
                )
            transformed = self.input_pipeline.transform_one(wire, actions=chunk.actions)
            if transformed.actions is None:
                raise ValueError("correction input transforms removed the action target")
            if transformed.actions.shape != (1, self.action_horizon, self.network_action_dim):
                raise ValueError("transformed correction actions do not match configured pi0.5 [1,H,A] shape")
            mask = torch.zeros_like(transformed.actions, dtype=torch.bool)
            mask[0, :, : self.robot_action_dim] = chunk.valid_action_mask.to(mask.device)
            observations.append(transformed.observation)
            actions.append(transformed.actions)
            masks.append(mask)
            sample_ids.append(f"{chunk.segment_id}:{chunk.offset}")
        observation = _concatenate_observations(observations, requested_device)
        return FlowMatchingBatch(
            observation=observation,
            actions=torch.cat(actions, dim=0).to(requested_device),
            valid_action_mask=torch.cat(masks, dim=0).to(requested_device),
            sample_ids=tuple(sample_ids),
        )


def trainer_config_from_experiment(experiment: TailRLExperimentConfig) -> TailRLTrainerConfig:
    return TailRLTrainerConfig(
        group_size=experiment.group_size,
        groups_per_round=experiment.groups_per_round,
        tail_loss_coef=experiment.sources.tail_loss_coef,
        lambda_corr=experiment.sources.lambda_corr,
        beta_demo=experiment.sources.beta_demo,
        correction_enabled=experiment.sources.correction_enabled,
        demo_enabled=experiment.sources.demo_enabled,
    )


def require_parent_sft_checkpoint(path: str | os.PathLike[str]) -> Path:
    """Resolve a completed PyTorch SFT checkpoint without any fallback."""

    checkpoint = Path(path).expanduser().resolve(strict=False)
    weights = checkpoint / "model.safetensors"
    if not weights.is_file():
        raise FileNotFoundError(
            f"completed 50-episode SFT checkpoint is required at {weights}; refusing to use base weights"
        )
    assets = checkpoint / "assets"
    if not assets.is_dir():
        raise FileNotFoundError(f"parent SFT checkpoint is missing deployable normalization assets: {assets}")
    return checkpoint


def build_exact_input_pipeline(
    train_config: object,
    parent_sft_checkpoint: str | os.PathLike[str],
    *,
    device: torch.device | str,
    default_prompt: str | None = None,
) -> ExactPi05InputPipeline:
    """Create the policy-server transform chain using parent-checkpoint stats."""

    from openpi import transforms
    from openpi.training import checkpoints

    parent = require_parent_sft_checkpoint(parent_sft_checkpoint)
    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    if data_config.asset_id is None:
        raise ValueError("pi0.5 data config requires an asset_id for exact normalization replay")
    norm_stats = checkpoints.load_norm_stats(parent / "assets", data_config.asset_id)
    transform = transforms.compose(
        [
            transforms.InjectDefaultPrompt(default_prompt),
            *data_config.data_transforms.inputs,
            transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ]
    )
    return ExactPi05InputPipeline(transform, device=device)


def create_pi05_runtime(
    experiment: TailRLExperimentConfig,
    *,
    device: torch.device | str,
    expected_initial_policy_version: str | None = None,
    resume_checkpoint: str | os.PathLike[str] | None = None,
    default_prompt: str | None = None,
    train_config: object | None = None,
    model_loader: Callable[[object, Path], nn.Module] | None = None,
) -> tuple[TailRLTrainingRuntime, ExactPi05InputPipeline, object]:
    """Strictly load the requested SFT actor and construct a fresh optimizer."""

    parent = require_parent_sft_checkpoint(experiment.parent_sft_checkpoint)
    if train_config is None:
        from openpi.training import config as training_config

        train_config = training_config.get_config(experiment.train_config_name)
    if not bool(getattr(train_config.model, "pi05", False)):
        raise ValueError("TailRL runtime requires a pi0.5 training config")
    validate_demo_dataset_binding(train_config, experiment)
    if resume_checkpoint is None:
        if not isinstance(expected_initial_policy_version, str) or not expected_initial_policy_version.strip():
            raise ValueError("a fresh parent-SFT runtime requires expected_initial_policy_version")
        model_checkpoint = parent
        resume_metadata = None
    else:
        model_checkpoint = Path(resume_checkpoint).expanduser().resolve(strict=False)
        resume_metadata = read_and_validate_runtime_metadata(model_checkpoint, experiment)
        if expected_initial_policy_version is not None and (
            expected_initial_policy_version != resume_metadata["policy_version"]
        ):
            raise ValueError("explicit policy version disagrees with the resume checkpoint metadata")
    if model_loader is None:

        def model_loader(cfg: object, path: Path) -> nn.Module:
            return cfg.model.load_pytorch(cfg, str(path / "model.safetensors"))

    model = model_loader(train_config, model_checkpoint)
    if not isinstance(model, nn.Module):
        raise TypeError("pi0.5 model loader must return torch.nn.Module")
    if not bool(getattr(model, "pi05", False)):
        raise ValueError("loaded checkpoint is not a pi0.5 actor")
    model_config = getattr(model, "config", None)
    expected = experiment.actions
    if (
        model_config is None
        or model_config.action_horizon != expected.network_action_horizon
        or model_config.action_dim != expected.network_action_dim
    ):
        raise ValueError("loaded pi0.5 action horizon/dimension does not match the experiment contract")
    try:
        model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    except AttributeError as exc:
        raise ValueError("loaded pi0.5 model cannot reproduce the serving mixed-precision policy") from exc
    model = model.to(device)
    model.eval()
    audit = configure_pi05_action_trainable(model)
    if resume_metadata is not None and (
        _canonical_json(resume_metadata["parameter_audit"]) != _canonical_json(_parameter_audit_dict(audit))
    ):
        raise ValueError("strict TailRL resume metadata mismatch: parameter_audit")
    trainable = tuple(parameter for parameter in model.parameters() if parameter.requires_grad)
    optimizer = GradientClippedAdamW(
        trainable,
        max_grad_norm=experiment.optimization.gradient_clip_norm,
        lr=experiment.optimization.learning_rate,
        weight_decay=experiment.optimization.weight_decay,
    )
    if resume_metadata is not None:
        optimizer_path = model_checkpoint / "optimizer.pt"
        if not optimizer_path.is_file():
            raise FileNotFoundError(f"resume checkpoint is missing optimizer.pt: {optimizer_path}")
        optimizer_state = torch.load(optimizer_path, map_location=device, weights_only=True)
        optimizer.load_state_dict(optimizer_state)
    pipeline = build_exact_input_pipeline(
        train_config,
        parent,
        device=device,
        default_prompt=default_prompt,
    )
    logprob = Pi05CurrentLogProb(model, pipeline, device=device)
    return (
        TailRLTrainingRuntime(
            experiment=experiment,
            model=model,
            optimizer=optimizer,
            parameter_audit=audit,
            current_logprob_fn=logprob,
            device=device,
            expected_policy_version=(
                expected_initial_policy_version if resume_metadata is None else str(resume_metadata["policy_version"])
            ),
            global_step=0 if resume_metadata is None else int(resume_metadata["global_step"]),
            completed_rounds=0 if resume_metadata is None else int(resume_metadata["completed_rounds"]),
            resume_checkpoint=None if resume_metadata is None else model_checkpoint,
            sampling_contract=None if resume_metadata is None else resume_metadata["sampling_contract"],
        ),
        pipeline,
        train_config,
    )


def validate_demo_dataset_binding(train_config: object, experiment: TailRLExperimentConfig) -> None:
    """Ensure the validated demo path is the path the LeRobot loader will use."""

    if not experiment.sources.demo_enabled:
        return
    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    local_root = getattr(data_config, "local_root", None)
    if not isinstance(local_root, str) or not local_root.strip():
        raise ValueError("enabled demo source requires an explicit LeRobot local_root in the train config")
    configured = Path(local_root).expanduser().resolve(strict=False)
    declared = experiment.demo_dataset_dir.expanduser().resolve(strict=False)
    if configured != declared:
        raise ValueError(
            "experiment demo_dataset_dir does not match the train config LeRobot local_root: "
            f"{declared} != {configured}"
        )


def read_and_validate_runtime_metadata(
    checkpoint_dir: str | os.PathLike[str],
    experiment: TailRLExperimentConfig,
) -> dict[str, Any]:
    """Validate lineage and all distribution-defining fields before resume."""

    checkpoint = Path(checkpoint_dir).expanduser().resolve(strict=False)
    required_files = (checkpoint / "model.safetensors", checkpoint / "optimizer.pt", checkpoint / "metadata.json")
    missing = [str(path) for path in required_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"resume checkpoint is incomplete; missing {missing}")
    if not (checkpoint / "assets").is_dir():
        raise FileNotFoundError(f"resume checkpoint is missing deployable assets: {checkpoint / 'assets'}")
    try:
        raw = json.loads((checkpoint / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("resume checkpoint metadata is not valid JSON") from exc
    if not isinstance(raw, dict):
        raise ValueError("resume checkpoint metadata must be an object")
    required = {
        "format_version",
        "policy_version",
        "parent_sft_checkpoint",
        "train_config_name",
        "experiment_config",
        "trainer_config",
        "sampler_config",
        "sampling_contract",
        "actual_loss_weights",
        "optimizer",
        "parameter_audit",
        "global_step",
        "completed_rounds",
    }
    missing_fields = required.difference(raw)
    if missing_fields:
        raise ValueError(f"resume checkpoint metadata is missing fields: {sorted(missing_fields)}")
    if raw["format_version"] != _RUNTIME_FORMAT_VERSION:
        raise ValueError(f"unsupported TailRL runtime checkpoint {raw['format_version']!r}")
    if not isinstance(raw["policy_version"], str) or not raw["policy_version"].strip():
        raise ValueError("resume policy_version must be a non-empty string")
    expected_parent = str(experiment.parent_sft_checkpoint.expanduser().resolve(strict=False))
    checks = {
        "parent_sft_checkpoint": (raw["parent_sft_checkpoint"], expected_parent),
        "train_config_name": (raw["train_config_name"], experiment.train_config_name),
        "experiment_config": (raw["experiment_config"], experiment.to_dict()),
        "trainer_config": (raw["trainer_config"], asdict(trainer_config_from_experiment(experiment))),
        "sampler_config": (raw["sampler_config"], asdict(experiment.sampler)),
        "actual_loss_weights": (
            raw["actual_loss_weights"],
            trainer_config_from_experiment(experiment).actual_loss_weights(),
        ),
    }
    mismatches = [
        name for name, (actual, expected) in checks.items() if _canonical_json(actual) != _canonical_json(expected)
    ]
    if mismatches:
        raise ValueError(f"strict TailRL resume metadata mismatch: {', '.join(mismatches)}")
    for name in ("global_step", "completed_rounds"):
        if isinstance(raw[name], bool) or not isinstance(raw[name], int) or raw[name] < 0:
            raise ValueError(f"resume {name} must be a non-negative integer")
    if raw["global_step"] != raw["completed_rounds"]:
        raise ValueError("resume metadata violates one optimizer step per completed round")
    optimizer_metadata = raw["optimizer"]
    if not isinstance(optimizer_metadata, Mapping):
        raise ValueError("resume optimizer metadata must be an object")
    optimizer_checks = {
        "class": "GradientClippedAdamW",
        "lineage_initialized_fresh_from_parent_sft": True,
        "learning_rate": experiment.optimization.learning_rate,
        "weight_decay": experiment.optimization.weight_decay,
        "gradient_clip_norm": experiment.optimization.gradient_clip_norm,
    }
    optimizer_mismatches = [
        name
        for name, expected in optimizer_checks.items()
        if _canonical_json(optimizer_metadata.get(name)) != _canonical_json(expected)
    ]
    if optimizer_mismatches:
        raise ValueError(f"strict TailRL resume optimizer mismatch: {', '.join(optimizer_mismatches)}")
    if not isinstance(raw["parameter_audit"], Mapping):
        raise ValueError("resume parameter_audit metadata must be an object")
    sampling_contract = raw["sampling_contract"]
    if sampling_contract is not None:
        if not isinstance(sampling_contract, Mapping):
            raise ValueError("resume sampling_contract must be an object or null")
        if _canonical_json(sampling_contract.get("flow_sde_config")) != _canonical_json(asdict(experiment.sampler)):
            raise ValueError("strict TailRL resume metadata mismatch: sampling_contract")
    return raw


def restore_deployable_checkpoint(
    checkpoint_dir: str | os.PathLike[str],
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    experiment: TailRLExperimentConfig,
    *,
    device: torch.device | str,
) -> RuntimeResumeState:
    """Strictly restore actor and optimizer after validating the full lineage."""

    import safetensors.torch

    checkpoint = Path(checkpoint_dir).expanduser().resolve(strict=False)
    metadata = read_and_validate_runtime_metadata(checkpoint, experiment)
    safetensors.torch.load_model(model, checkpoint / "model.safetensors", device=str(device))
    optimizer_state = torch.load(checkpoint / "optimizer.pt", map_location=device, weights_only=True)
    optimizer.load_state_dict(optimizer_state)
    return RuntimeResumeState(
        policy_version=str(metadata["policy_version"]),
        global_step=int(metadata["global_step"]),
        completed_rounds=int(metadata["completed_rounds"]),
        metadata=metadata,
    )


def diagnose_source_gradients(
    model: nn.Module,
    trajectories: Sequence[OnPolicyTrajectory],
    current_logprob_fn: Callable[[Sequence[OnPolicyTrajectory]], torch.Tensor],
    config: TailRLTrainerConfig,
    *,
    microbatch_size: int,
    correction_batch: FlowMatchingBatch | None,
    demo_batch: FlowMatchingBatch | None,
    device: torch.device | str,
) -> SourceGradientDiagnostics:
    """Measure each unweighted source gradient without taking an optimizer step.

    Tail gradients are accumulated with the exact full-round group reduction,
    so this diagnostic has the same value as a non-microbatched backward while
    retaining only one trajectory microbatch graph at a time.  Gradients are
    always cleared before returning; the real update recomputes all losses and
    still performs exactly one optimizer step.
    """

    records = tuple(trajectories)
    if microbatch_size <= 0:
        raise ValueError("gradient diagnostic microbatch_size must be positive")
    for name, enabled, batch in (
        ("correction", config.correction_enabled, correction_batch),
        ("demo", config.demo_enabled, demo_batch),
    ):
        if enabled and batch is None:
            raise ValueError(f"{name} source is enabled but no diagnostic batch was supplied")
        if not enabled and batch is not None:
            raise ValueError(f"{name} diagnostic batch was supplied while the source is disabled")
    parameters = tuple(parameter for parameter in model.parameters() if parameter.requires_grad)
    if not parameters:
        raise ValueError("gradient diagnostics require trainable actor parameters")
    rewards = torch.tensor([trajectory.reward for trajectory in records], dtype=torch.float64)
    group_keys = [trajectory.group_key for trajectory in records]
    advantages = compute_grouped_tail_advantages(
        rewards,
        group_keys,
        expected_group_size=config.group_size,
    ).advantages
    group_sizes = dict.fromkeys(set(group_keys), config.group_size)
    raw: dict[str, float | None] = {"tail": None, "correction": None, "demo": None}
    effective_samples = {"tail": len(records), "correction": 0, "demo": 0}
    reductions = {
        "tail": "valid policy decisions sum, then trajectory mean within group and group mean",
    }
    callbacks = {
        "correction": (
            None
            if correction_batch is None
            else MaskedFlowMatchingLoss(model, None, device=device, prepared_batch=correction_batch)
        ),
        "demo": (
            None
            if demo_batch is None
            else MaskedFlowMatchingLoss(model, None, device=device, prepared_batch=demo_batch)
        ),
    }
    _clear_gradients(parameters)
    try:
        for start in range(0, len(records), microbatch_size):
            stop = min(start + microbatch_size, len(records))
            microbatch = records[start:stop]
            current = current_logprob_fn(microbatch)
            mask = _decision_mask(microbatch, current)
            source = tail_policy_loss(
                current,
                mask,
                advantages[start:stop].to(device=current.device, dtype=current.dtype),
                group_keys[start:stop],
                full_group_sizes=group_sizes,
                total_group_count=config.groups_per_round,
            )
            source.value.backward()
        raw["tail"] = _total_gradient_norm(parameters)
        _clear_gradients(parameters)

        for name in ("correction", "demo"):
            callback = callbacks[name]
            if callback is None:
                continue
            loss = callback()
            loss.value.backward()
            raw[name] = _total_gradient_norm(parameters)
            effective_samples[name] = loss.effective_samples
            reductions[name] = loss.trajectory_reduction
            _clear_gradients(parameters)
    finally:
        _clear_gradients(parameters)
    weights = config.actual_loss_weights()
    coefficient = {
        "tail": weights["tail_loss_coef"],
        "correction": weights["lambda_corr"],
        "demo": weights["beta_demo"],
    }
    weighted = {name: None if norm is None else abs(coefficient[name]) * norm for name, norm in raw.items()}
    return SourceGradientDiagnostics(
        raw=raw,
        weighted=weighted,
        effective_samples=effective_samples,
        trajectory_reductions=reductions,
    )


def build_round_log(
    trajectories: Sequence[OnPolicyTrajectory],
    update: RoundUpdateResult,
    *,
    episodes: Sequence[object] | None,
    correction_loss: SourceLoss | None,
    demo_loss: SourceLoss | None,
    optimizer: torch.optim.Optimizer,
    source_gradient_diagnostics: SourceGradientDiagnostics,
) -> dict[str, Any]:
    rewards = torch.tensor([trajectory.reward for trajectory in trajectories], dtype=torch.float64)
    keys = [trajectory.group_key for trajectory in trajectories]
    advantages = compute_grouped_tail_advantages(
        rewards,
        keys,
        expected_group_size=max(keys.count(key) for key in set(keys)),
    )
    groups = [
        {
            "group_key": group.group_id.to_dict() if hasattr(group.group_id, "to_dict") else str(group.group_id),
            "rewards": group.rewards.tolist(),
            "omega": group.omega.tolist(),
            "advantages": group.advantages.tolist(),
            "effective_count": int(group.rewards.numel()),
            "zero_signal": group.zero_signal,
        }
        for group in advantages.groups
    ]
    outcome = summarize_evaluation(episodes or (), allow_empty=True)
    tail_effective = sum(int(trajectory.decision_mask.sum().item()) for trajectory in trajectories)
    source_details = {
        "tail": {
            "effective_samples": len(trajectories),
            "effective_elements": tail_effective,
            "trajectory_reduction": "decision sum, then trajectory mean within group and group mean",
        },
        "correction": _source_loss_log(correction_loss),
        "demo": _source_loss_log(demo_loss),
    }
    return {
        "round_id": update.round_id,
        "previous_policy_version": update.previous_policy_version,
        "policy_version": update.policy_version,
        "groups": groups,
        "zero_signal_group_fraction": update.zero_signal_group_fraction,
        "autonomous_success_rate": outcome["autonomous_success_rate"],
        "assisted_success_rate": outcome["assisted_success_rate"],
        "mean_staged_score": outcome["mean_staged_score"],
        "raw_losses": dict(update.raw_losses),
        "weighted_losses": dict(update.weighted_losses),
        "actual_loss_weights": dict(update.actual_loss_weights),
        "sources": source_details,
        "gradient_norm": {
            "source_raw": dict(source_gradient_diagnostics.raw),
            "source_weighted": dict(source_gradient_diagnostics.weighted),
            "source_effective_samples": dict(source_gradient_diagnostics.effective_samples),
            "source_trajectory_reductions": dict(source_gradient_diagnostics.trajectory_reductions),
            "pre_clip": getattr(optimizer, "last_pre_clip_grad_norm", None),
            "post_clip": getattr(optimizer, "last_post_clip_grad_norm", None),
            "clip_threshold": getattr(optimizer, "max_grad_norm", None),
        },
        "optimizer_steps": update.optimizer_steps,
    }


def summarize_evaluation(episodes: Sequence[object], *, allow_empty: bool = False) -> dict[str, Any]:
    """Summarize autonomous and assisted outcomes without touching hardware."""

    records = tuple(episodes)
    annotated = []
    pending = 0
    for episode in records:
        score = getattr(episode, "score", None)
        if score is None or getattr(score, "r_autonomous", None) is None:
            pending += 1
            continue
        annotated.append(score)
    if not annotated:
        if not allow_empty:
            raise ValueError("evaluation contains no annotated autonomous outcomes")
        return {
            "episodes": len(records),
            "annotated_episodes": 0,
            "pending_or_invalid_episodes": pending,
            "autonomous_success_rate": None,
            "assisted_success_rate": None,
            "mean_staged_score": None,
        }
    return {
        "episodes": len(records),
        "annotated_episodes": len(annotated),
        "pending_or_invalid_episodes": pending,
        "autonomous_success_rate": sum(bool(score.autonomous_success) for score in annotated) / len(annotated),
        "assisted_success_rate": sum(bool(score.assisted_success) for score in annotated) / len(annotated),
        "mean_staged_score": sum(float(score.r_autonomous) for score in annotated) / len(annotated),
    }


def save_deployable_checkpoint(
    checkpoint_dir: str | os.PathLike[str],
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    metadata: Mapping[str, Any],
    *,
    parent_sft_checkpoint: str | os.PathLike[str],
) -> Path:
    """Atomically save immutable serving weights, optimizer, assets and audit JSON."""

    import safetensors.torch

    target = Path(checkpoint_dir).expanduser().resolve(strict=False)
    parent = require_parent_sft_checkpoint(parent_sft_checkpoint)
    if target == parent or parent in target.parents:
        raise ValueError("TailRL checkpoint must not overwrite or live under the parent SFT checkpoint")
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"TailRL checkpoint already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    _strict_json(metadata, "checkpoint metadata")
    temporary = Path(tempfile.mkdtemp(prefix=f".{target.name}.tmp-", dir=target.parent))
    try:
        safetensors.torch.save_model(model, temporary / "model.safetensors")
        torch.save(optimizer.state_dict(), temporary / "optimizer.pt")
        shutil.copytree(parent / "assets", temporary / "assets", symlinks=False)
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, sort_keys=True, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, target)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return target


def _coerce_flow_matching_batch(sampled: object) -> FlowMatchingBatch:
    if isinstance(sampled, FlowMatchingBatch):
        return sampled
    try:
        return FlowMatchingBatch(
            observation=sampled.observation,
            actions=sampled.actions,
            valid_action_mask=sampled.valid_action_mask,
            sample_ids=tuple(getattr(sampled, "sample_ids", ())),
        )
    except AttributeError as exc:
        raise TypeError("flow-matching source must return observation/actions/valid_action_mask") from exc


def _sample_source(
    source: FlowMatchingBatchSource | None,
    device: torch.device,
) -> FlowMatchingBatch | None:
    if source is None:
        return None
    return _coerce_flow_matching_batch(source.sample(device=device))


def _decision_mask(
    trajectories: Sequence[OnPolicyTrajectory],
    current_log_probs: torch.Tensor,
) -> torch.Tensor:
    if current_log_probs.ndim != 2 or current_log_probs.shape[0] != len(trajectories):
        raise ValueError("current_logprob_fn must return [trajectories, decisions]")
    mask = torch.zeros_like(current_log_probs, dtype=torch.bool)
    for index, trajectory in enumerate(trajectories):
        length = trajectory.decision_mask.numel()
        if length > current_log_probs.shape[1]:
            raise ValueError("current log-probability output omitted saved policy decisions")
        mask[index, :length] = trajectory.decision_mask.to(device=current_log_probs.device)
    return mask


def _extract_sampling_contract(trajectories: Sequence[OnPolicyTrajectory]) -> dict[str, Any] | None:
    observed: dict[str, Any] | None = None
    saw_model_specific_payload = False
    for trajectory in trajectories:
        decisions = getattr(trajectory.transition_payload, "decisions", None)
        if decisions is None:
            continue
        saw_model_specific_payload = True
        if not isinstance(decisions, tuple) or not decisions:
            raise ValueError("model-specific trajectory payload has no policy decisions")
        for decision in decisions:
            trace = getattr(decision, "trace", None)
            record = getattr(decision, "transition_record", None)
            if trace is None or record is None:
                raise ValueError("policy decision is missing its trace or transition record")
            candidate = {
                "preprocessing_version": trace.preprocessing_version,
                "action_normalization_id": trace.action_normalization_id,
                "sampler_version": trace.sampler_version,
                "noise_config": dict(trace.noise_config),
                "flow_sde_config": asdict(record.config),
            }
            if observed is None:
                observed = candidate
            elif _canonical_json(candidate) != _canonical_json(observed):
                raise ValueError("round mixes sampling, preprocessing, or action-normalization contracts")
    if saw_model_specific_payload and observed is None:  # pragma: no cover - guarded above
        raise ValueError("model-specific rollout contains no sampling contract")
    return observed


def _recompute_pi05_logprob(model: nn.Module, observation: object, transition: object) -> torch.Tensor:
    from openpi.training.tailrl.pi0_flow import recompute_pi0_flow_sde_logprob

    return recompute_pi0_flow_sde_logprob(model, observation, transition)


def _decision_transition_to_device(decision: object, device: torch.device) -> object:
    from openpi.training.tailrl import flow_sde
    from openpi.training.tailrl import flow_sde_codec

    trace = getattr(decision, "trace", None)
    cpu_record = getattr(decision, "transition_record", None)
    if trace is None or cpu_record is None:
        raise TypeError("saved decision is missing its Flow-SDE trace or restricted transition record")
    record = flow_sde_codec.trace_to_transition_record(trace, device=device)
    executed_mask = cpu_record.valid_action_mask.to(device=device)
    return flow_sde.restrict_transition_to_executed_actions(record, executed_mask)


def _concatenate_observations(observations: Sequence[object], device: torch.device) -> object:
    if not observations:
        raise ValueError("cannot concatenate an empty observation batch")
    first = observations[0]
    if not hasattr(first, "to_dict"):
        raise TypeError("pi0.5 observation must expose to_dict()")
    dictionaries = [observation.to_dict() for observation in observations]

    def concatenate(*values: object) -> object:
        if all(value is None for value in values):
            return None
        if any(value is None for value in values):
            raise ValueError("batched pi0.5 observations disagree on optional fields")
        if not all(isinstance(value, torch.Tensor) for value in values):
            raise TypeError("transformed pi0.5 observation leaves must be tensors or None")
        return torch.cat(values, dim=0).to(device)

    combined = tree.map_structure(concatenate, *dictionaries)
    return type(first).from_dict(combined)


def _total_gradient_norm(parameters: Sequence[nn.Parameter]) -> float:
    total: torch.Tensor | None = None
    found = False
    for parameter in parameters:
        if parameter.grad is None:
            continue
        found = True
        contribution = parameter.grad.detach().to(dtype=torch.float64).square().sum()
        total = contribution if total is None else total + contribution.to(total.device)
    return float(torch.sqrt(total).item()) if found and total is not None else 0.0


def _clear_gradients(parameters: Sequence[nn.Parameter]) -> None:
    for parameter in parameters:
        parameter.grad = None


def _source_loss_log(loss: SourceLoss | None) -> dict[str, Any] | None:
    if loss is None:
        return None
    return {
        "effective_samples": loss.effective_samples,
        "effective_elements": loss.effective_elements,
        "trajectory_reduction": loss.trajectory_reduction,
    }


def _parameter_audit_dict(audit: ParameterAudit) -> dict[str, Any]:
    return {
        "trainable_names": list(audit.trainable_names),
        "frozen_names": list(audit.frozen_names),
        "trainable_parameters": audit.trainable_parameters,
        "frozen_parameters": audit.frozen_parameters,
    }


def _strict_json(value: object, field_name: str) -> None:
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be strict JSON without NaN or Inf") from exc


def _canonical_json(value: object) -> str:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("resume metadata values must be strict JSON") from exc


__all__ = [
    "CorrectionFlowMatchingSource",
    "ExactPi05InputPipeline",
    "FlowMatchingBatch",
    "GradientClippedAdamW",
    "MaskedFlowMatchingLoss",
    "Pi05CurrentLogProb",
    "RuntimeResumeState",
    "RuntimeRoundResult",
    "SourceGradientDiagnostics",
    "TailRLTrainingRuntime",
    "build_exact_input_pipeline",
    "build_round_log",
    "create_pi05_runtime",
    "diagnose_source_gradients",
    "read_and_validate_runtime_metadata",
    "require_parent_sft_checkpoint",
    "restore_deployable_checkpoint",
    "save_deployable_checkpoint",
    "summarize_evaluation",
    "trainer_config_from_experiment",
    "validate_demo_dataset_binding",
]
