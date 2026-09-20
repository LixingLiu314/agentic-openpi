"""Loss reductions, parameter freezing, and gradient diagnostics for TailRL."""

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
import math
import statistics

import torch
from torch import nn


@dataclass(frozen=True)
class JointLossConfig:
    """Initial engineering coefficients; these are not paper-tuned values."""

    tail_loss_coef: float = 1.0
    lambda_corr: float = 1.0
    beta_demo: float = 0.2

    def __post_init__(self) -> None:
        for name, value in (
            ("tail_loss_coef", self.tail_loss_coef),
            ("lambda_corr", self.lambda_corr),
            ("beta_demo", self.beta_demo),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative, got {value}")


@dataclass(frozen=True)
class SourceLoss:
    """A scalar loss together with the reduction facts used to compute it."""

    value: torch.Tensor
    effective_samples: int
    effective_elements: int
    trajectory_reduction: str


@dataclass(frozen=True)
class JointLoss:
    total: torch.Tensor
    raw: Mapping[str, torch.Tensor | None]
    weighted: Mapping[str, torch.Tensor | None]
    actual_weights: Mapping[str, float]


@dataclass(frozen=True)
class ParameterAudit:
    trainable_names: tuple[str, ...]
    frozen_names: tuple[str, ...]
    trainable_parameters: int
    frozen_parameters: int


@dataclass(frozen=True)
class GradientNormReport:
    raw: Mapping[str, float | None]
    weighted: Mapping[str, float | None]
    joint: float
    effective_samples: Mapping[str, int]
    trajectory_reduction: str


@dataclass(frozen=True)
class CalibrationSuggestion:
    lambda_corr: float | None
    beta_demo: float | None
    median_norms: Mapping[str, float]
    warnings: tuple[str, ...]


def masked_flow_matching_loss(
    elementwise_loss: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    total_sample_count: int | None = None,
) -> SourceLoss:
    """Average valid action dimensions/timesteps per sample, then samples.

    ``valid_mask`` is explicit: padded action dimensions must never be inferred
    from zero values. Supplying ``total_sample_count`` lets multiple calls form
    an exactly equivalent micro-batch gradient by summing their returned losses.
    """

    if elementwise_loss.ndim < 2:
        raise ValueError("elementwise_loss must have a batch axis and at least one action axis")
    if valid_mask.dtype != torch.bool:
        raise ValueError("valid_mask must have boolean dtype")
    try:
        mask = torch.broadcast_to(valid_mask.to(device=elementwise_loss.device), elementwise_loss.shape)
    except RuntimeError as exc:
        raise ValueError(
            f"valid_mask shape {tuple(valid_mask.shape)} cannot broadcast to {tuple(elementwise_loss.shape)}"
        ) from exc

    batch_size = elementwise_loss.shape[0]
    flat_mask = mask.reshape(batch_size, -1)
    valid_counts = flat_mask.sum(dim=1)
    if (valid_counts == 0).any():
        bad_indices = torch.nonzero(valid_counts == 0, as_tuple=False).flatten().tolist()
        raise ValueError(f"samples have no valid flow-matching targets: {bad_indices}")
    if not torch.isfinite(elementwise_loss[mask]).all():
        raise ValueError("valid flow-matching loss elements contain NaN or Inf")

    flat_loss = elementwise_loss.reshape(batch_size, -1)
    per_sample = torch.where(flat_mask, flat_loss, torch.zeros_like(flat_loss)).sum(dim=1)
    per_sample = per_sample / valid_counts.to(dtype=per_sample.dtype)

    denominator = batch_size if total_sample_count is None else total_sample_count
    if denominator < batch_size:
        raise ValueError(f"total_sample_count={denominator} is smaller than micro-batch size {batch_size}")
    value = per_sample.sum() / denominator
    return SourceLoss(
        value=value,
        effective_samples=batch_size,
        effective_elements=int(valid_counts.sum().item()),
        trajectory_reduction="valid action dimensions and timesteps mean, then sample mean",
    )


def tail_policy_loss(
    decision_log_probs: torch.Tensor,
    decision_mask: torch.Tensor,
    advantages: torch.Tensor,
    group_ids: Sequence[Hashable],
    *,
    full_group_sizes: Mapping[Hashable, int] | None = None,
    total_group_count: int | None = None,
) -> SourceLoss:
    """Reduce policy scores as decision-sum, trajectory/group mean.

    The default full-batch form is ``-(1/G) sum_g (1/N_g) sum_i A_i ell_i``.
    To split an already-validated round into micro-batches, pass the complete
    ``full_group_sizes`` and ``total_group_count`` to every call and sum the
    resulting losses before the single optimizer step.
    """

    if decision_log_probs.ndim != 2:
        raise ValueError("decision_log_probs must have shape [trajectories, decisions]")
    if decision_mask.shape != decision_log_probs.shape or decision_mask.dtype != torch.bool:
        raise ValueError("decision_mask must be boolean with the same shape as decision_log_probs")
    batch_size = decision_log_probs.shape[0]
    if advantages.shape != (batch_size,):
        raise ValueError(f"advantages must have shape ({batch_size},), got {tuple(advantages.shape)}")
    if len(group_ids) != batch_size:
        raise ValueError(f"group_ids has length {len(group_ids)}, expected {batch_size}")
    if not torch.isfinite(decision_log_probs[decision_mask]).all():
        raise ValueError("valid decision log-probabilities contain NaN or Inf")
    if not torch.isfinite(advantages).all():
        raise ValueError("advantages contain NaN or Inf")

    decision_counts = decision_mask.sum(dim=1)
    if (decision_counts == 0).any():
        bad_indices = torch.nonzero(decision_counts == 0, as_tuple=False).flatten().tolist()
        raise ValueError(f"trajectories have no valid policy decisions: {bad_indices}")
    trajectory_scores = torch.where(
        decision_mask,
        decision_log_probs,
        torch.zeros_like(decision_log_probs),
    ).sum(dim=1)

    observed_sizes: dict[Hashable, int] = {}
    for group_id in group_ids:
        try:
            hash(group_id)
        except TypeError as exc:
            raise TypeError(f"unhashable group_id: {group_id!r}") from exc
        observed_sizes[group_id] = observed_sizes.get(group_id, 0) + 1

    sizes = observed_sizes if full_group_sizes is None else dict(full_group_sizes)
    group_count = len(sizes) if total_group_count is None else total_group_count
    if group_count <= 0:
        raise ValueError("total_group_count must be positive")

    normalization = []
    for group_id in group_ids:
        group_size = sizes.get(group_id)
        if group_size is None or group_size <= 0:
            raise ValueError(f"missing positive full-group size for {group_id!r}")
        if full_group_sizes is None and group_size != observed_sizes[group_id]:
            raise AssertionError("internal group-size mismatch")
        normalization.append(1.0 / (group_count * group_size))
    weights = torch.tensor(normalization, dtype=trajectory_scores.dtype, device=trajectory_scores.device)
    value = -(advantages.detach() * trajectory_scores * weights).sum()
    return SourceLoss(
        value=value,
        effective_samples=batch_size,
        effective_elements=int(decision_counts.sum().item()),
        trajectory_reduction="valid policy decisions sum, then trajectory mean within group and group mean",
    )


def combine_joint_losses(
    tail: SourceLoss,
    correction: SourceLoss | None,
    demo: SourceLoss | None,
    config: JointLossConfig,
    *,
    correction_enabled: bool,
    demo_enabled: bool,
) -> JointLoss:
    """Combine three independently normalized sources with explicit disabling."""

    if correction_enabled and correction is None:
        raise ValueError("correction data is enabled but no correction loss was provided")
    if not correction_enabled and correction is not None:
        raise ValueError("correction loss was provided while correction data is explicitly disabled")
    if demo_enabled and demo is None:
        raise ValueError("demo data is enabled but no demo loss was provided")
    if not demo_enabled and demo is not None:
        raise ValueError("demo loss was provided while demo data is explicitly disabled")

    actual_weights = {
        "tail": config.tail_loss_coef,
        "correction": config.lambda_corr if correction_enabled else 0.0,
        "demo": config.beta_demo if demo_enabled else 0.0,
    }
    raw = {
        "tail": tail.value,
        "correction": correction.value if correction is not None else None,
        "demo": demo.value if demo is not None else None,
    }
    weighted = {name: None if value is None else value * actual_weights[name] for name, value in raw.items()}
    present = [value for value in weighted.values() if value is not None]
    total = torch.stack(present).sum()
    return JointLoss(total=total, raw=raw, weighted=weighted, actual_weights=actual_weights)


def configure_pi05_action_trainable(model: nn.Module) -> ParameterAudit:
    """Freeze the VLM and unused expert LM head; enable exact action modules.

    Module objects, rather than name substrings, define the allow-list. The
    action expert transformer, action input/output projections, and pi0.5 time
    adapters remain trainable. Setting ``requires_grad=False`` does not wrap the
    VLM forward in ``no_grad``; gradients can still flow into the action expert.
    """

    if not bool(getattr(model, "pi05", False)):
        raise ValueError("TailRL v1 trainable selection requires a pi0.5 model")
    try:
        expert_model = model.paligemma_with_expert.gemma_expert.model
        action_modules = (
            expert_model,
            model.action_in_proj,
            model.action_out_proj,
            model.time_mlp_in,
            model.time_mlp_out,
        )
    except AttributeError as exc:
        raise ValueError("model does not expose the expected pi0.5 action modules") from exc

    model.requires_grad_(requires_grad=False)
    for module in action_modules:
        module.requires_grad_(requires_grad=True)

    trainable_names: list[str] = []
    frozen_names: list[str] = []
    trainable_parameters = 0
    frozen_parameters = 0
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            trainable_names.append(name)
            trainable_parameters += parameter.numel()
        else:
            frozen_names.append(name)
            frozen_parameters += parameter.numel()
    if not trainable_names:
        raise ValueError("pi0.5 action trainable selection produced no parameters")
    return ParameterAudit(
        trainable_names=tuple(trainable_names),
        frozen_names=tuple(frozen_names),
        trainable_parameters=trainable_parameters,
        frozen_parameters=frozen_parameters,
    )


def _gradient_norm(loss: torch.Tensor, parameters: tuple[nn.Parameter, ...], *, retain_graph: bool) -> float:
    gradients = torch.autograd.grad(loss, parameters, allow_unused=True, retain_graph=retain_graph)
    squared_norm = torch.zeros((), dtype=torch.float64, device=loss.device)
    for gradient in gradients:
        if gradient is not None:
            squared_norm = squared_norm + gradient.detach().to(torch.float64).square().sum()
    return float(torch.sqrt(squared_norm).cpu().item())


def diagnose_gradient_norms(
    losses: Mapping[str, torch.Tensor | None],
    parameters: Sequence[nn.Parameter],
    weights: Mapping[str, float],
    *,
    effective_samples: Mapping[str, int],
    trajectory_reduction: str,
) -> GradientNormReport:
    """Measure raw, individually weighted, and actual joint gradient norms."""

    trainable = tuple(parameter for parameter in parameters if parameter.requires_grad)
    if not trainable:
        raise ValueError("no trainable parameters were provided for gradient diagnostics")
    present = [(name, loss) for name, loss in losses.items() if loss is not None]
    if not present:
        raise ValueError("no losses were provided for gradient diagnostics")
    missing_weights = [name for name, _ in present if name not in weights]
    if missing_weights:
        raise ValueError(f"missing gradient diagnostic weights for {missing_weights}")

    raw_norms: dict[str, float | None] = dict.fromkeys(losses)
    weighted_norms: dict[str, float | None] = dict.fromkeys(losses)
    for name, loss in present:
        norm = _gradient_norm(loss, trainable, retain_graph=True)
        raw_norms[name] = norm
        weighted_norms[name] = abs(weights[name]) * norm

    joint_loss = torch.stack([loss * weights[name] for name, loss in present]).sum()
    joint_norm = _gradient_norm(joint_loss, trainable, retain_graph=True)
    return GradientNormReport(
        raw=raw_norms,
        weighted=weighted_norms,
        joint=joint_norm,
        effective_samples=dict(effective_samples),
        trajectory_reduction=trajectory_reduction,
    )


def suggest_static_weights(
    reports: Sequence[GradientNormReport],
    *,
    minimum_norm: float = 1e-8,
    maximum_ratio: float = 100.0,
) -> CalibrationSuggestion:
    """Suggest one-time correction/demo coefficients from median raw norms."""

    if not reports:
        raise ValueError("at least one gradient report is required")
    medians: dict[str, float] = {}
    for name in ("tail", "correction", "demo"):
        values = [report.raw.get(name) for report in reports]
        finite = [value for value in values if value is not None and math.isfinite(value)]
        if finite:
            medians[name] = statistics.median(finite)

    warnings: list[str] = []
    tail_norm = medians.get("tail", 0.0)
    if tail_norm < minimum_norm:
        warnings.append("tail gradient norm is zero or too small; calibration was not produced")
        return CalibrationSuggestion(None, None, medians, tuple(warnings))

    def ratio_for(name: str, target_scale: float) -> float | None:
        norm = medians.get(name, 0.0)
        if norm < minimum_norm:
            warnings.append(f"{name} gradient norm is zero or too small; coefficient was not produced")
            return None
        ratio = target_scale * tail_norm / norm
        if not math.isfinite(ratio) or ratio > maximum_ratio or ratio < 1 / maximum_ratio:
            warnings.append(
                f"{name} calibration ratio {ratio:.6g} is outside safe range "
                f"[{1 / maximum_ratio:.6g}, {maximum_ratio:.6g}]"
            )
            return None
        return ratio

    return CalibrationSuggestion(
        lambda_corr=ratio_for("correction", 1.0),
        beta_demo=ratio_for("demo", 0.2),
        median_norms=medians,
        warnings=tuple(warnings),
    )
