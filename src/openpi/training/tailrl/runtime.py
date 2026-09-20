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

from collections import Counter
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
        gradient_recorder: _SameStepGradientRecorder | None = None,
        source_name: str | None = None,
    ) -> None:
        if (source is None) == (prepared_batch is None):
            raise ValueError("provide exactly one of source or prepared_batch")
        self.model = model
        self.source = source
        self.device = torch.device(device)
        self.prepared_batch = prepared_batch
        if (gradient_recorder is None) != (source_name is None):
            raise ValueError("gradient_recorder and source_name must be provided together")
        if source_name is not None and source_name not in {"correction", "demo"}:
            raise ValueError("flow-matching diagnostic source_name must be correction or demo")
        self.gradient_recorder = gradient_recorder
        self.source_name = source_name
        self.last_loss: SourceLoss | None = None

    def __call__(self) -> SourceLoss:
        if self.prepared_batch is None:
            if self.source is None:  # pragma: no cover - constructor invariant
                raise RuntimeError("flow-matching source is unavailable")
            batch = _coerce_flow_matching_batch(self.source.sample(device=self.device))
        else:
            batch = self.prepared_batch
        if self.gradient_recorder is not None:
            self.gradient_recorder.begin_source(self.source_name)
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
        if self.gradient_recorder is not None:
            self.gradient_recorder.record_source_loss(self.source_name, self.last_loss)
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
    joint_pre_clip: float | None = None
    reconstructed_joint_pre_clip: float | None = None
    joint_reconstruction_error: float | None = None


class _SameStepGradientRecorder:
    """Split the actual joint-step gradient without replaying stochastic losses.

    The trainer backpropagates TailRL, correction, and demo losses in that
    order. At each source boundary this recorder snapshots the already
    accumulated parameter gradients. Consecutive snapshot differences are
    therefore the exact weighted gradients from the same forward/backward
    realization that reaches ``optimizer.step``. It never calls a model
    forward and never takes an optimizer step itself.
    """

    _SOURCE_NAMES = ("tail", "correction", "demo")

    def __init__(
        self,
        parameters: Sequence[nn.Parameter],
        *,
        coefficients: Mapping[str, float],
        tail_effective_samples: int,
    ) -> None:
        self._parameters = tuple(parameters)
        if not self._parameters:
            raise ValueError("same-step gradient diagnostics require trainable parameters")
        if set(coefficients) != set(self._SOURCE_NAMES):
            raise ValueError("same-step gradient coefficients must cover tail/correction/demo")
        self._coefficients = {name: float(coefficients[name]) for name in self._SOURCE_NAMES}
        self._baseline: list[torch.Tensor] | None = None
        self._pending_source: str | None = None
        self._raw: dict[str, float | None] = dict.fromkeys(self._SOURCE_NAMES)
        self._weighted: dict[str, float | None] = dict.fromkeys(self._SOURCE_NAMES)
        self._effective_samples = {
            "tail": tail_effective_samples,
            "correction": 0,
            "demo": 0,
        }
        self._reductions = {
            "tail": "valid policy decisions sum, then trajectory mean within group and group mean",
        }
        self._joint_pre_clip: float | None = None
        self._reconstructed_joint_pre_clip: float | None = None
        self._reconstruction_error_squared = 0.0
        self._finished = False

    def begin_source(self, source_name: str | None) -> None:
        if source_name not in {"correction", "demo"}:
            raise ValueError("same-step auxiliary source must be correction or demo")
        if self._finished:
            raise RuntimeError("cannot begin a source after optimizer-step diagnostics were finalized")
        if self._baseline is None:
            self._finalize_initial_source("tail")
            self._baseline = self._clone_current_gradients()
        else:
            if self._pending_source is None:
                raise RuntimeError("same-step gradient source boundary is missing its previous source")
            self._finalize_delta_source(self._pending_source)
        self._pending_source = source_name

    def record_source_loss(self, source_name: str | None, loss: SourceLoss) -> None:
        if source_name not in {"correction", "demo"}:
            raise ValueError("same-step auxiliary source must be correction or demo")
        if source_name != self._pending_source:
            raise RuntimeError("flow-matching loss was recorded outside its gradient source boundary")
        self._effective_samples[source_name] = loss.effective_samples
        self._reductions[source_name] = loss.trajectory_reduction

    def finish_before_step(self) -> None:
        if self._finished:
            raise RuntimeError("optimizer attempted to finalize same-step diagnostics more than once")
        if self._baseline is None:
            self._finalize_initial_source("tail")
            self._baseline = self._clone_current_gradients()
        else:
            if self._pending_source is None:
                raise RuntimeError("same-step gradient recorder has no pending auxiliary source")
            self._finalize_delta_source(self._pending_source)
        self._joint_pre_clip = _total_gradient_norm(self._parameters)
        self._reconstructed_joint_pre_clip = _tensor_sequence_norm(self._baseline)
        self._finished = True

    def result(self) -> SourceGradientDiagnostics:
        if not self._finished:
            raise RuntimeError("same-step gradient diagnostics were not finalized by optimizer.step")
        return SourceGradientDiagnostics(
            raw=dict(self._raw),
            weighted=dict(self._weighted),
            effective_samples=dict(self._effective_samples),
            trajectory_reductions=dict(self._reductions),
            joint_pre_clip=self._joint_pre_clip,
            reconstructed_joint_pre_clip=self._reconstructed_joint_pre_clip,
            joint_reconstruction_error=math.sqrt(self._reconstruction_error_squared),
        )

    def _finalize_initial_source(self, source_name: str) -> None:
        self._record_norm(source_name, _total_gradient_norm(self._parameters))

    def _finalize_delta_source(self, source_name: str) -> None:
        if self._baseline is None:  # pragma: no cover - caller invariant
            raise RuntimeError("cannot calculate a source delta without a gradient baseline")
        norm_squared = 0.0
        error_squared = 0.0
        for parameter, previous in zip(self._parameters, self._baseline, strict=True):
            current = parameter.grad
            current_tensor = torch.zeros_like(previous) if current is None else current.detach()
            delta = current_tensor.to(dtype=torch.float64) - previous.to(dtype=torch.float64)
            norm_squared += float(delta.square().sum().item())
            reconstructed = previous.to(dtype=torch.float64) + delta
            error_squared += float((reconstructed - current_tensor.to(dtype=torch.float64)).square().sum().item())
            previous.copy_(current_tensor)
        self._reconstruction_error_squared += error_squared
        self._record_norm(source_name, math.sqrt(norm_squared))

    def _record_norm(self, source_name: str, weighted_norm: float) -> None:
        if self._weighted[source_name] is not None:
            raise RuntimeError(f"same-step gradient source {source_name!r} was finalized twice")
        coefficient = self._coefficients[source_name]
        self._weighted[source_name] = weighted_norm
        self._raw[source_name] = None if coefficient == 0 else weighted_norm / abs(coefficient)

    def _clone_current_gradients(self) -> list[torch.Tensor]:
        return [
            torch.zeros_like(parameter) if parameter.grad is None else parameter.grad.detach().clone()
            for parameter in self._parameters
        ]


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
        observed_sampling_contract = _validate_experiment_sampling_contract(records, self.experiment)
        if self.sampling_contract is not None and (
            _canonical_json(observed_sampling_contract) != _canonical_json(self.sampling_contract)
        ):
            raise ValueError("diagnostic sampling/preprocessing contract differs from the loaded actor lineage")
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
        source_sampling_metadata: Mapping[str, Any] | None = None,
    ) -> RuntimeRoundResult:
        records = tuple(trajectories)
        if not records:
            raise ValueError("a TailRL update requires a complete rollout round")
        target = _preflight_checkpoint_target(
            self.experiment.output_dir / next_policy_version if checkpoint_dir is None else checkpoint_dir,
            parent_sft_checkpoint=self.experiment.parent_sft_checkpoint,
        )
        sampled_versions = {trajectory.group_key.policy_version for trajectory in records}
        if len(sampled_versions) != 1:
            raise ValueError("runtime cannot initialize a trainer from mixed policy versions")
        sampled_policy_version = next(iter(sampled_versions))
        if sampled_policy_version != self.expected_policy_version:
            raise ValueError(
                "collection policy_version does not match the loaded actor weights: "
                f"{sampled_policy_version!r} != {self.expected_policy_version!r}"
            )
        observed_sampling_contract = _validate_experiment_sampling_contract(records, self.experiment)
        if self.sampling_contract is not None and (
            _canonical_json(observed_sampling_contract) != _canonical_json(self.sampling_contract)
        ):
            raise ValueError("collection sampling/preprocessing contract differs from the loaded actor lineage")
        trainer_config = trainer_config_from_experiment(self.experiment)
        prepared_correction = _sample_source(correction_source, self.device)
        prepared_demo = _sample_source(demo_source, self.device)
        trainable_parameters = tuple(parameter for parameter in self.model.parameters() if parameter.requires_grad)
        gradient_recorder = _SameStepGradientRecorder(
            trainable_parameters,
            coefficients={
                "tail": trainer_config.tail_loss_coef,
                "correction": trainer_config.lambda_corr,
                "demo": trainer_config.beta_demo,
            },
            tail_effective_samples=len(records),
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
            MaskedFlowMatchingLoss(
                self.model,
                None,
                device=self.device,
                prepared_batch=prepared_correction,
                gradient_recorder=gradient_recorder,
                source_name="correction",
            )
            if prepared_correction is not None
            else None
        )
        demo_loss = (
            MaskedFlowMatchingLoss(
                self.model,
                None,
                device=self.device,
                prepared_batch=prepared_demo,
                gradient_recorder=gradient_recorder,
                source_name="demo",
            )
            if prepared_demo is not None
            else None
        )
        pre_step_hook = self.optimizer.register_step_pre_hook(
            lambda _optimizer, _args, _kwargs: gradient_recorder.finish_before_step()
        )
        try:
            update = trainer.train_round(
                records,
                next_policy_version=next_policy_version,
                microbatch_size=self.experiment.optimization.trajectory_microbatch_size,
                correction_loss_fn=correction_loss,
                demo_loss_fn=demo_loss,
            )
        finally:
            pre_step_hook.remove()
        gradient_diagnostics = gradient_recorder.result()
        log = build_round_log(
            records,
            update,
            episodes=episodes,
            correction_loss=None if correction_loss is None else correction_loss.last_loss,
            demo_loss=None if demo_loss is None else demo_loss.last_loss,
            optimizer=self.optimizer,
            source_gradient_diagnostics=gradient_diagnostics,
        )
        if source_sampling_metadata is not None:
            source_sampling_metadata = dict(source_sampling_metadata)
            _strict_json(source_sampling_metadata, "source sampling metadata")
        log["source_sampling"] = source_sampling_metadata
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
            "source_sampling": source_sampling_metadata,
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
        "source_sampling",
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
        if _canonical_json(sampling_contract.get("action_layout")) != _canonical_json(asdict(experiment.actions)):
            raise ValueError("strict TailRL resume metadata mismatch: sampling_contract action_layout")
    source_sampling = raw["source_sampling"]
    if source_sampling is not None and not isinstance(source_sampling, Mapping):
        raise ValueError("resume source_sampling must be an object or null")
    if source_sampling is not None:
        _canonical_json(source_sampling)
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
    """Measure each source in an explicit offline diagnostic without a step.

    Tail gradients are accumulated with the exact full-round group reduction,
    so this diagnostic has the same value as a non-microbatched backward while
    retaining only one trajectory microbatch graph at a time. Gradients are
    always cleared before returning. Production ``train_round`` does not call
    this function: it records per-source gradients from its one actual joint
    step, avoiding a second stochastic flow-matching realization.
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
            mask = _validate_diagnostic_same_parameter_logprobs(
                microbatch,
                current,
                atol=config.old_logprob_atol,
                rtol=config.old_logprob_rtol,
            )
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
    optimizer_pre_clip = getattr(optimizer, "last_pre_clip_grad_norm", None)
    result = {
        "round_id": update.round_id,
        "previous_policy_version": update.previous_policy_version,
        "policy_version": update.policy_version,
        "groups": groups,
        "zero_signal_group_fraction": update.zero_signal_group_fraction,
        "autonomous_success_rate": outcome["autonomous_success_rate"],
        "assisted_success_rate": outcome["assisted_success_rate"],
        "mean_autonomous_score": outcome["mean_autonomous_score"],
        "scoring_version_counts": outcome["scoring_version_counts"],
        "metrics_by_scoring_version": outcome["metrics_by_scoring_version"],
        "raw_losses": dict(update.raw_losses),
        "weighted_losses": dict(update.weighted_losses),
        "actual_loss_weights": dict(update.actual_loss_weights),
        "sources": source_details,
        "gradient_norm": {
            "source_raw": dict(source_gradient_diagnostics.raw),
            "source_weighted": dict(source_gradient_diagnostics.weighted),
            "source_effective_samples": dict(source_gradient_diagnostics.effective_samples),
            "source_trajectory_reductions": dict(source_gradient_diagnostics.trajectory_reductions),
            "same_step_joint_pre_clip": source_gradient_diagnostics.joint_pre_clip,
            "same_step_reconstructed_joint_pre_clip": (source_gradient_diagnostics.reconstructed_joint_pre_clip),
            "same_step_joint_reconstruction_error": source_gradient_diagnostics.joint_reconstruction_error,
            "same_step_optimizer_pre_clip_error": (
                None
                if source_gradient_diagnostics.joint_pre_clip is None or optimizer_pre_clip is None
                else abs(source_gradient_diagnostics.joint_pre_clip - optimizer_pre_clip)
            ),
            "pre_clip": optimizer_pre_clip,
            "post_clip": getattr(optimizer, "last_post_clip_grad_norm", None),
            "clip_threshold": getattr(optimizer, "max_grad_norm", None),
        },
        "optimizer_steps": update.optimizer_steps,
    }
    if "mean_staged_score" in outcome:
        result["mean_staged_score"] = outcome["mean_staged_score"]
    return result


def summarize_evaluation(episodes: Sequence[object], *, allow_empty: bool = False) -> dict[str, Any]:
    """Summarize autonomous and assisted outcomes without touching hardware."""

    records = tuple(episodes)
    outcomes: list[tuple[float, bool, bool, str]] = []
    scoring_versions: Counter[str] = Counter()
    pending = 0
    for episode in records:
        score = getattr(episode, "score", None)
        scoring_version = _normalized_scoring_version(getattr(score, "scoring_version", None))
        if score is not None:
            scoring_versions[scoring_version] += 1
        if score is None or getattr(score, "r_autonomous", None) is None:
            pending += 1
            continue
        outcomes.append(
            (
                float(score.r_autonomous),
                bool(score.autonomous_success),
                bool(score.assisted_success),
                scoring_version,
            )
        )
    if not outcomes:
        if not allow_empty:
            raise ValueError("evaluation contains no annotated autonomous outcomes")
        metrics = _summarize_evaluation_outcomes(())
        return {
            "episodes": len(records),
            "annotated_episodes": 0,
            "pending_or_invalid_episodes": pending,
            "scoring_version_counts": dict(sorted(scoring_versions.items())),
            **metrics,
        }
    metrics = _summarize_evaluation_outcomes(outcomes)
    return {
        "episodes": len(records),
        "annotated_episodes": len(outcomes),
        "pending_or_invalid_episodes": pending,
        "scoring_version_counts": dict(sorted(scoring_versions.items())),
        **metrics,
    }


def summarize_collection_evaluation(jsonl_path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read collection JSONL for evaluation without applying trainability rules.

    In particular, ``attempt_aborted`` records caused by device interruption or
    data truncation are valid evaluation outcomes and are counted here. The
    strict training loader remains separate and continues to reject them.
    """

    path = Path(jsonl_path).expanduser().resolve(strict=False)
    by_episode: dict[str, list[tuple[int, Mapping[str, Any]]]] = {}
    identity_record_types = {
        "attempt_started",
        "autonomous_boundary_sealed",
        "attempt_ended",
        "attempt_aborted",
        "terminal_annotation",
    }
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise FileNotFoundError(f"cannot read evaluation collection JSONL: {path}") from exc
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON at evaluation JSONL line {line_number}") from exc
        if not isinstance(record, Mapping):
            raise ValueError(f"evaluation JSONL line {line_number} must be an object")
        record_type = record.get("record_type")
        if record_type not in identity_record_types:
            continue
        identity = record.get("rollout_identity", record)
        if not isinstance(identity, Mapping):
            raise ValueError(f"evaluation identity at JSONL line {line_number} must be an object")
        episode_id = identity.get("episode_id", record.get("episode_id"))
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError(f"evaluation record at JSONL line {line_number} has no episode_id")
        by_episode.setdefault(episode_id, []).append((line_number, record))
    if not by_episode:
        raise ValueError("evaluation collection JSONL contains no episode records")

    physical_reasons: Counter[str] = Counter()
    boundary_reasons: Counter[str] = Counter()
    aborted_reasons: Counter[str] = Counter()
    outcomes: list[tuple[float, bool, bool, str]] = []
    scoring_versions: Counter[str] = Counter()
    completed = 0
    aborted = 0
    incomplete = 0
    malformed_terminal = 0
    interrupted_reasons = {"data_truncation", "device_interruption", "device_truncation"}
    device_or_data_interrupted = 0
    for events in by_episode.values():
        scoring_version = _evaluation_episode_scoring_version(events)
        scoring_versions[scoring_version] += 1
        terminals = [
            record for _, record in events if record.get("record_type") in {"attempt_ended", "attempt_aborted"}
        ]
        if len(terminals) == 0:
            incomplete += 1
            continue
        if len(terminals) != 1:
            malformed_terminal += 1
            continue
        terminal = terminals[0]
        physical_reason = _evaluation_reason(terminal.get("end_event"))
        if physical_reason is not None:
            physical_reasons[physical_reason] += 1
        if terminal.get("record_type") == "attempt_aborted":
            aborted += 1
            aborted_reasons[physical_reason or "unknown"] += 1
            if physical_reason in interrupted_reasons:
                device_or_data_interrupted += 1
            continue

        completed += 1
        boundary_reason = _evaluation_reason(terminal.get("autonomous_boundary"))
        if boundary_reason is not None:
            boundary_reasons[boundary_reason] += 1
        if physical_reason in interrupted_reasons or boundary_reason in interrupted_reasons:
            device_or_data_interrupted += 1
        annotations = [record for _, record in events if record.get("record_type") == "terminal_annotation"]
        if not annotations:
            continue
        annotation = annotations[-1].get("annotation")
        if not isinstance(annotation, Mapping):
            continue
        reward = annotation.get("reward")
        if isinstance(reward, bool) or not isinstance(reward, int | float):
            continue
        reward = float(reward)
        if not math.isfinite(reward) or not 0.0 <= reward <= 1.0:
            continue
        outcomes.append(
            (
                reward,
                math.isclose(reward, 1.0, rel_tol=0.0, abs_tol=1e-9),
                bool(terminal.get("assisted_success", False)),
                scoring_version,
            )
        )

    annotated = len(outcomes)
    total = len(by_episode)
    return {
        "episodes": total,
        "completed_attempts": completed,
        "aborted_attempts": aborted,
        "incomplete_attempts": incomplete,
        "malformed_terminal_attempts": malformed_terminal,
        "annotated_episodes": annotated,
        "pending_or_invalid_episodes": total - annotated,
        "scoring_version_counts": dict(sorted(scoring_versions.items())),
        **_summarize_evaluation_outcomes(outcomes),
        "physical_terminal_reason_counts": dict(sorted(physical_reasons.items())),
        "autonomous_boundary_reason_counts": dict(sorted(boundary_reasons.items())),
        "aborted_reason_counts": dict(sorted(aborted_reasons.items())),
        "device_or_data_interrupted_attempts": device_or_data_interrupted,
    }


def _summarize_evaluation_outcomes(
    outcomes: Sequence[tuple[float, bool, bool, str]],
) -> dict[str, Any]:
    grouped: dict[str, list[tuple[float, bool, bool]]] = {}
    for reward, autonomous_success, assisted_success, scoring_version in outcomes:
        grouped.setdefault(scoring_version, []).append((reward, autonomous_success, assisted_success))

    metrics_by_version = {
        version: {
            "annotated_episodes": len(rows),
            "autonomous_success_rate": sum(row[1] for row in rows) / len(rows),
            "assisted_success_rate": sum(row[2] for row in rows) / len(rows),
            "mean_autonomous_score": sum(row[0] for row in rows) / len(rows),
        }
        for version, rows in sorted(grouped.items())
    }
    mixed = len(grouped) > 1
    if not outcomes or mixed:
        result: dict[str, Any] = {
            "mixed_scoring_versions": mixed,
            "autonomous_success_rate": None,
            "assisted_success_rate": None,
            "mean_autonomous_score": None,
            "metrics_by_scoring_version": metrics_by_version,
        }
        return result

    version = next(iter(grouped))
    only = metrics_by_version[version]
    result = {
        "mixed_scoring_versions": False,
        "autonomous_success_rate": only["autonomous_success_rate"],
        "assisted_success_rate": only["assisted_success_rate"],
        "mean_autonomous_score": only["mean_autonomous_score"],
        "metrics_by_scoring_version": metrics_by_version,
    }
    if version == "staged_terminal_v1":
        result["mean_staged_score"] = only["mean_autonomous_score"]
    return result


def _evaluation_episode_scoring_version(
    events: Sequence[tuple[int, Mapping[str, Any]]],
) -> str:
    versions: set[str] = set()
    for line_number, record in events:
        value = record.get("scoring_version")
        if value is not None:
            versions.add(_validated_scoring_version(value, line_number=line_number))
        if record.get("record_type") == "terminal_annotation":
            annotation = record.get("annotation")
            if isinstance(annotation, Mapping) and annotation.get("scoring_version") is not None:
                versions.add(_validated_scoring_version(annotation["scoring_version"], line_number=line_number))
    if len(versions) > 1:
        raise ValueError(f"evaluation episode mixes scoring versions: {sorted(versions)}")
    return next(iter(versions), "unknown")


def _validated_scoring_version(value: object, *, line_number: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"evaluation scoring_version at JSONL line {line_number} must be a non-empty string")
    return value.strip()


def _normalized_scoring_version(value: object) -> str:
    return value.strip() if isinstance(value, str) and value.strip() else "unknown"


def _evaluation_reason(value: object) -> str | None:
    if not isinstance(value, Mapping):
        return None
    reason = value.get("reason")
    return reason if isinstance(reason, str) and reason else None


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

    target = _preflight_checkpoint_target(
        checkpoint_dir,
        parent_sft_checkpoint=parent_sft_checkpoint,
    )
    parent = require_parent_sft_checkpoint(parent_sft_checkpoint)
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


def _preflight_checkpoint_target(
    checkpoint_dir: str | os.PathLike[str],
    *,
    parent_sft_checkpoint: str | os.PathLike[str],
) -> Path:
    """Validate and probe a checkpoint destination without creating the target.

    This check runs before a training step and is repeated immediately before
    the atomic save.  The short-lived sibling directory verifies that the
    resolved parent can create and remove entries; the final checkpoint path
    itself is never reserved or pre-created.
    """

    requested = Path(checkpoint_dir).expanduser()
    if requested.is_symlink():
        raise FileExistsError(f"TailRL checkpoint already exists as a symlink: {requested}")
    target = requested.resolve(strict=False)
    parent = require_parent_sft_checkpoint(parent_sft_checkpoint)
    if target == parent or parent in target.parents:
        raise ValueError("TailRL checkpoint must not overwrite or live under the parent SFT checkpoint")
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"TailRL checkpoint already exists: {target}")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise OSError(f"cannot create TailRL checkpoint parent directory: {target.parent}") from exc
    if not target.parent.is_dir():
        raise NotADirectoryError(f"TailRL checkpoint parent is not a directory: {target.parent}")

    probe: Path | None = None
    try:
        probe = Path(tempfile.mkdtemp(prefix=f".{target.name}.preflight-", dir=target.parent))
    except OSError as exc:
        raise OSError(f"TailRL checkpoint parent is not writable: {target.parent}") from exc
    finally:
        if probe is not None:
            probe.rmdir()

    # Detect a target created concurrently while probing.  The save path
    # repeats this check before writing its temporary sibling directory.
    if requested.is_symlink() or target.exists() or target.is_symlink():
        raise FileExistsError(f"TailRL checkpoint already exists: {target}")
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


def _validate_diagnostic_same_parameter_logprobs(
    trajectories: Sequence[OnPolicyTrajectory],
    current_log_probs: torch.Tensor,
    *,
    atol: float,
    rtol: float,
) -> torch.Tensor:
    """Apply the trainer's fail-closed old/current audit before diagnostics."""

    mask = _decision_mask(trajectories, current_log_probs)
    old = torch.zeros_like(current_log_probs)
    for index, trajectory in enumerate(trajectories):
        length = trajectory.saved_old_log_probs.numel()
        old[index, :length] = trajectory.saved_old_log_probs.to(
            device=current_log_probs.device,
            dtype=current_log_probs.dtype,
        )
    if not torch.isfinite(current_log_probs[mask]).all():
        raise ValueError("current saved-transition log-probabilities contain NaN or Inf")
    if torch.allclose(current_log_probs.detach()[mask], old[mask], atol=atol, rtol=rtol):
        return mask
    maximum_error = float((current_log_probs.detach()[mask] - old[mask]).abs().max().cpu())
    raise RuntimeError(
        "old/current saved-transition log-probabilities differ before diagnostic "
        f"(maximum absolute error {maximum_error:.6g}); refusing off-policy gradient advice"
    )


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
            network_action_shape = getattr(decision, "network_action_shape", None)
            maximum_executed_action_shape = getattr(decision, "maximum_executed_action_shape", None)
            if (
                not isinstance(network_action_shape, tuple)
                or len(network_action_shape) != 2
                or not isinstance(maximum_executed_action_shape, tuple)
                or len(maximum_executed_action_shape) != 2
            ):
                raise ValueError("policy decision is missing its validated network/executed action shapes")
            candidate = {
                "preprocessing_version": trace.preprocessing_version,
                "action_normalization_id": trace.action_normalization_id,
                "sampler_version": trace.sampler_version,
                "noise_config": dict(trace.noise_config),
                "flow_sde_config": asdict(record.config),
                "action_layout": {
                    "network_action_horizon": network_action_shape[0],
                    "execution_chunk_horizon": maximum_executed_action_shape[0],
                    "network_action_dim": network_action_shape[1],
                    "robot_action_dim": maximum_executed_action_shape[1],
                },
            }
            if observed is None:
                observed = candidate
            elif _canonical_json(candidate) != _canonical_json(observed):
                raise ValueError("round mixes sampling, preprocessing, or action-normalization contracts")
    if saw_model_specific_payload and observed is None:  # pragma: no cover - guarded above
        raise ValueError("model-specific rollout contains no sampling contract")
    return observed


def _validate_experiment_sampling_contract(
    trajectories: Sequence[OnPolicyTrajectory],
    experiment: TailRLExperimentConfig,
) -> dict[str, Any] | None:
    """Bind even a fresh round to the declared sampler and action layout."""

    observed = _extract_sampling_contract(trajectories)
    if observed is None:
        # Generic CPU/unit-test trajectories have intentionally opaque payloads.
        # Production collection payloads always expose validated decisions.
        return None
    if _canonical_json(observed["flow_sde_config"]) != _canonical_json(asdict(experiment.sampler)):
        raise ValueError("collection Flow-SDE config differs from the experiment sampler")
    if _canonical_json(observed["action_layout"]) != _canonical_json(asdict(experiment.actions)):
        raise ValueError("collection action layout differs from the experiment action contract")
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


def _tensor_sequence_norm(tensors: Sequence[torch.Tensor]) -> float:
    total = 0.0
    for tensor in tensors:
        total += float(tensor.detach().to(dtype=torch.float64).square().sum().item())
    return math.sqrt(total)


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
    "summarize_collection_evaluation",
    "summarize_evaluation",
    "trainer_config_from_experiment",
    "validate_demo_dataset_binding",
]
