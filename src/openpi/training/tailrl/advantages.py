"""Tail-likelihood weights and centered group advantages.

The default convention matches the TailRL rollout objective used by this
repository: trajectories are averaged inside each group, so the centered
weights are multiplied by the group size.  Consequently, ``advantages.mean``
has the same scale as summing the unscaled, centered estimator from the paper.
No standard-deviation normalization or batch whitening is applied.
"""

from collections.abc import Hashable, Sequence
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class GroupAdvantageStats:
    """Detached diagnostics for one complete rollout group."""

    group_id: Hashable
    rewards: torch.Tensor
    omega: torch.Tensor
    advantages: torch.Tensor
    zero_signal: bool


@dataclass(frozen=True)
class TailAdvantageResult:
    """Grouped advantages in the original, potentially padded batch layout."""

    advantages: torch.Tensor
    omega: torch.Tensor
    valid_mask: torch.Tensor
    groups: tuple[GroupAdvantageStats, ...]
    zero_signal_fraction: float


def _validate_rewards(rewards: torch.Tensor, *, minimum_group_size: int) -> None:
    if rewards.ndim != 1:
        raise ValueError(f"rewards must be rank 1, got shape {tuple(rewards.shape)}")
    if rewards.numel() < minimum_group_size:
        raise ValueError(
            f"TailRL requires at least {minimum_group_size} valid rewards per group, got {rewards.numel()}"
        )
    if not torch.isfinite(rewards).all():
        raise ValueError("rewards contain NaN or Inf")
    if ((rewards < 0) | (rewards > 1)).any():
        raise ValueError("rewards must be in the closed interval [0, 1]")


@torch.no_grad()
def compute_tail_advantage(
    rewards: torch.Tensor,
    *,
    scale_for_trajectory_mean: bool = True,
    minimum_group_size: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(omega, advantage)`` for one complete group.

    Equal rewards receive equal weights. Results are restored to input order
    and detached from any reward graph. If the caller averages trajectories,
    the default ``N`` multiplier preserves the paper's group-sum estimator
    scale; callers that sum trajectories should set it to ``False``.
    """

    if not isinstance(rewards, torch.Tensor):
        raise TypeError("rewards must be a torch.Tensor")

    detached = rewards.detach()
    _validate_rewards(detached, minimum_group_size=minimum_group_size)

    calculation_dtype = torch.float64
    values = detached.to(dtype=calculation_dtype)
    group_size = values.numel()
    order = torch.argsort(values, stable=True)
    sorted_rewards = values[order]
    previous = torch.cat([torch.zeros_like(sorted_rewards[:1]), sorted_rewards[:-1]])
    denominators = torch.arange(group_size, 0, -1, dtype=calculation_dtype, device=values.device)
    sorted_omega = torch.cumsum((sorted_rewards - previous) / denominators, dim=0)

    omega = torch.empty_like(sorted_omega)
    omega[order] = sorted_omega
    raw_advantage = omega - omega.mean()
    advantage = raw_advantage * group_size if scale_for_trajectory_mean else raw_advantage

    output_dtype = detached.dtype if detached.is_floating_point() else torch.float32
    return omega.to(dtype=output_dtype).detach(), advantage.to(dtype=output_dtype).detach()


def compute_grouped_tail_advantages(
    rewards: torch.Tensor,
    group_ids: Sequence[Hashable],
    *,
    valid_mask: torch.Tensor | None = None,
    expected_group_size: int | None = None,
    scale_for_trajectory_mean: bool = True,
    minimum_group_size: int = 2,
    zero_tolerance: float = 1e-12,
) -> TailAdvantageResult:
    """Compute TailRL advantages independently for every complete group.

    Padding positions are excluded by ``valid_mask`` and receive zero output.
    The function deliberately rejects incomplete groups when
    ``expected_group_size`` is supplied instead of silently training on them.
    Group IDs may appear in any order; the first-seen group order is retained
    in diagnostics.
    """

    if rewards.ndim != 1:
        raise ValueError(f"rewards must be rank 1, got shape {tuple(rewards.shape)}")
    if len(group_ids) != rewards.numel():
        raise ValueError(f"group_ids has length {len(group_ids)}, expected {rewards.numel()}")
    if expected_group_size is not None and expected_group_size < minimum_group_size:
        raise ValueError(f"expected_group_size must be at least {minimum_group_size}, got {expected_group_size}")

    if valid_mask is None:
        valid_mask = torch.ones_like(rewards, dtype=torch.bool)
    elif valid_mask.shape != rewards.shape or valid_mask.dtype != torch.bool:
        raise ValueError("valid_mask must be a boolean tensor with the same shape as rewards")
    else:
        valid_mask = valid_mask.to(device=rewards.device)

    grouped_indices: dict[Hashable, list[int]] = {}
    for index, (group_id, is_valid) in enumerate(zip(group_ids, valid_mask.tolist(), strict=True)):
        if not is_valid:
            continue
        try:
            hash(group_id)
        except TypeError as exc:
            raise TypeError(f"group_id at index {index} is not hashable") from exc
        grouped_indices.setdefault(group_id, []).append(index)

    if not grouped_indices:
        raise ValueError("no valid rollout groups were provided")

    output_dtype = rewards.dtype if rewards.is_floating_point() else torch.float32
    advantages = torch.zeros(rewards.shape, dtype=output_dtype, device=rewards.device)
    omega = torch.zeros_like(advantages)
    diagnostics: list[GroupAdvantageStats] = []

    for group_id, indices in grouped_indices.items():
        if expected_group_size is not None and len(indices) != expected_group_size:
            raise ValueError(
                f"group {group_id!r} is incomplete: expected {expected_group_size} valid members, got {len(indices)}"
            )
        index_tensor = torch.tensor(indices, dtype=torch.long, device=rewards.device)
        group_rewards = rewards.index_select(0, index_tensor)
        group_omega, group_advantage = compute_tail_advantage(
            group_rewards,
            scale_for_trajectory_mean=scale_for_trajectory_mean,
            minimum_group_size=minimum_group_size,
        )
        omega.index_copy_(0, index_tensor, group_omega)
        advantages.index_copy_(0, index_tensor, group_advantage)
        zero_signal = bool(torch.max(torch.abs(group_advantage)).item() <= zero_tolerance)
        diagnostics.append(
            GroupAdvantageStats(
                group_id=group_id,
                rewards=group_rewards.detach().clone(),
                omega=group_omega.detach().clone(),
                advantages=group_advantage.detach().clone(),
                zero_signal=zero_signal,
            )
        )

    zero_groups = sum(group.zero_signal for group in diagnostics)
    return TailAdvantageResult(
        advantages=advantages.detach(),
        omega=omega.detach(),
        valid_mask=valid_mask.detach().clone(),
        groups=tuple(diagnostics),
        zero_signal_fraction=zero_groups / len(diagnostics),
    )
