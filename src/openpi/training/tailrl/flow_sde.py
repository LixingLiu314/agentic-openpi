"""Flow-SDE rollout sampling and conditional transition log-probabilities.

This module implements the single-random-step variant used by RLinf at commit
``401ae56294ca2d388e1646794d64b1631d2a8367``.  One denoising transition is
Gaussian and every other transition is an Euler ODE step.  The resulting
score is the exact conditional Gaussian log-probability of the *recorded
transition in the extended denoising trajectory*.  It is not a tractable
marginal log-probability of the final action.

The parameter-independent initial Gaussian density and uniform step-selection
probability are omitted from the returned score; they cancel in policy ratios
and contribute no actor gradient.  The Gaussian transition density itself is
retained exactly.  This is the actual sampler (one stochastic step), not a
subsample from an all-SDE chain, so no ``num_steps`` importance multiplier is
applied.

Consequently, rollout data must retain :class:`FlowSDETransitionRecord`.
Keeping only the final action is insufficient for later recomputation: the
state before the sampled transition, its realized successor, denoising index,
time grid, noise configuration, and valid action mask are all required.

Action tensors have the explicit layout ``[batch, action_horizon, action_dim]``.
Log-probabilities are computed per element in that layout and then reduced over
the final two axes.  ``sum_valid`` (the default) gives a per-sample policy score
without silently normalizing trajectories of different effective lengths;
``mean_valid`` is available only as an explicitly selected engineering variant.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import replace
import math
from typing import Literal

import torch

LogProbReduction = Literal["sum_valid", "mean_valid", "none"]
StepSampling = Literal["shared_uniform", "per_sample_uniform"]
VelocityCallable = Callable[..., torch.Tensor]


@dataclass(frozen=True, kw_only=True)
class FlowSDEConfig:
    """Distribution-defining configuration for a Flow-SDE rollout.

    ``ignore_last_step`` excludes the transition from ``1 / num_steps`` to
    zero from random-step selection, matching RLinf's ``ignore_last`` option.
    ``step_sampling='shared_uniform'`` uses one randomly selected denoising
    index for the whole batch, as the referenced OpenPI implementation does.
    """

    num_steps: int
    noise_level: float
    ignore_last_step: bool = False
    step_sampling: StepSampling = "shared_uniform"
    logprob_reduction: LogProbReduction = "sum_valid"
    noise_method: Literal["flow_sde"] = "flow_sde"

    def __post_init__(self) -> None:
        if isinstance(self.num_steps, bool) or not isinstance(self.num_steps, int):
            raise TypeError("num_steps must be an integer")
        if self.num_steps < 1:
            raise ValueError(f"num_steps must be at least 1, got {self.num_steps}")
        if self.ignore_last_step and self.num_steps < 2:
            raise ValueError("ignore_last_step=True requires num_steps >= 2")
        if isinstance(self.noise_level, bool) or not isinstance(self.noise_level, int | float):
            raise TypeError("noise_level must be a real number")
        if not math.isfinite(float(self.noise_level)) or self.noise_level <= 0:
            raise ValueError(f"noise_level must be finite and positive, got {self.noise_level}")
        if self.step_sampling not in ("shared_uniform", "per_sample_uniform"):
            raise ValueError(f"unsupported step_sampling: {self.step_sampling!r}")
        if self.logprob_reduction not in ("sum_valid", "mean_valid", "none"):
            raise ValueError(f"unsupported logprob_reduction: {self.logprob_reduction!r}")
        if self.noise_method != "flow_sde":
            raise ValueError("this backend supports noise_method='flow_sde' only")

    @property
    def selectable_steps(self) -> int:
        """Number of denoising indices eligible for the stochastic step."""

        return self.num_steps - int(self.ignore_last_step)


@dataclass(frozen=True)
class FlowSDETransitionRecord:
    """Detached rollout evidence needed to recompute a sampled transition.

    ``chain_states`` has shape ``[B, num_steps + 1, H, A]``.  For each batch
    element, ``step_index`` identifies the sole Gaussian transition; all other
    adjacent states were produced by deterministic Euler ODE steps.
    ``old_logprob_per_action`` has shape ``[B, H, A]`` and
    ``old_logprob`` follows the configured reduction (normally ``[B]``).
    """

    config: FlowSDEConfig
    chain_states: torch.Tensor
    step_index: torch.Tensor
    time_grid: torch.Tensor
    time: torch.Tensor
    next_time: torch.Tensor
    dt: torch.Tensor
    noise_scale: torch.Tensor
    transition_std: torch.Tensor
    transition_mean: torch.Tensor
    noise_method: str
    valid_action_mask: torch.Tensor
    old_logprob_per_action: torch.Tensor
    old_logprob: torch.Tensor

    def __post_init__(self) -> None:
        self.validate()

    @property
    def batch_size(self) -> int:
        return self.chain_states.shape[0]

    @property
    def transition_from(self) -> torch.Tensor:
        """Saved latent state immediately before the Gaussian transition."""

        batch = torch.arange(self.batch_size, device=self.chain_states.device)
        return self.chain_states[batch, self.step_index]

    @property
    def transition_to(self) -> torch.Tensor:
        """Saved realized latent state immediately after the transition."""

        batch = torch.arange(self.batch_size, device=self.chain_states.device)
        return self.chain_states[batch, self.step_index + 1]

    def validate(self) -> None:
        """Reject incomplete or internally inconsistent rollout records."""

        chain = self.chain_states
        if not isinstance(chain, torch.Tensor) or chain.ndim != 4:
            shape = getattr(chain, "shape", None)
            raise ValueError(f"chain_states must have shape [B, N+1, H, A], got {shape}")
        batch_size, chain_length, horizon, action_dim = chain.shape
        if chain_length != self.config.num_steps + 1:
            raise ValueError(f"chain_states has {chain_length} states, expected {self.config.num_steps + 1}")
        if batch_size < 1 or horizon < 1 or action_dim < 1:
            raise ValueError("chain_states batch, action_horizon, and action_dim must all be non-empty")
        if not chain.is_floating_point() or not torch.isfinite(chain).all():
            raise ValueError("chain_states must be finite floating-point values")
        if chain.requires_grad:
            raise ValueError("rollout chain_states must be detached")

        if self.step_index.shape != (batch_size,) or self.step_index.dtype != torch.long:
            raise ValueError("step_index must be an int64 tensor with shape [B]")
        if self.step_index.device != chain.device:
            raise ValueError("step_index and chain_states must be on the same device")
        if ((self.step_index < 0) | (self.step_index >= self.config.selectable_steps)).any():
            raise ValueError("step_index contains an index excluded by the rollout configuration")

        if self.time_grid.shape != (self.config.num_steps + 1,):
            raise ValueError("time_grid must have shape [num_steps + 1]")
        if not self.time_grid.is_floating_point() or self.time_grid.dtype != chain.dtype:
            raise ValueError("time_grid must be floating point with the same dtype as chain_states")
        if self.time_grid.device != chain.device or not torch.isfinite(self.time_grid).all():
            raise ValueError("time_grid must be finite and on the chain device")
        if not torch.all(self.time_grid[:-1] > self.time_grid[1:]):
            raise ValueError("time_grid must be strictly decreasing")
        if not torch.isclose(self.time_grid[0], self.time_grid.new_tensor(1.0)):
            raise ValueError("time_grid must start at 1")
        if not torch.isclose(self.time_grid[-1], self.time_grid.new_tensor(0.0)):
            raise ValueError("time_grid must end at 0")

        expected_vector_shape = (batch_size,)
        named_vectors = {
            "time": self.time,
            "next_time": self.next_time,
            "dt": self.dt,
            "noise_scale": self.noise_scale,
            "transition_std": self.transition_std,
        }
        for name, value in named_vectors.items():
            if value.shape != expected_vector_shape:
                raise ValueError(f"{name} must have shape [B]")
            if not value.is_floating_point() or value.dtype != chain.dtype:
                raise ValueError(f"{name} must be floating point with the same dtype as chain_states")
            if value.device != chain.device or not torch.isfinite(value).all():
                raise ValueError(f"{name} must be finite and on the chain device")
            if value.requires_grad:
                raise ValueError(f"rollout {name} must be detached")
        if (self.dt <= 0).any() or (self.noise_scale <= 0).any() or (self.transition_std <= 0).any():
            raise ValueError("dt, noise_scale, and transition_std must be positive")

        selected_time = self.time_grid[self.step_index]
        selected_next_time = self.time_grid[self.step_index + 1]
        if not torch.allclose(self.time, selected_time) or not torch.allclose(self.next_time, selected_next_time):
            raise ValueError("saved transition times do not match time_grid and step_index")
        if not torch.allclose(self.dt, self.time - self.next_time):
            raise ValueError("saved dt does not equal time - next_time")
        if not torch.allclose(self.transition_std, torch.sqrt(self.dt) * self.noise_scale):
            raise ValueError("saved transition_std is inconsistent with dt and noise_scale")

        action_shape = (batch_size, horizon, action_dim)
        if self.transition_mean.shape != action_shape:
            raise ValueError("transition_mean must have shape [B, H, A]")
        if not self.transition_mean.is_floating_point() or self.transition_mean.dtype != chain.dtype:
            raise ValueError("transition_mean must be floating point with the same dtype as chain_states")
        if self.transition_mean.device != chain.device or not torch.isfinite(self.transition_mean).all():
            raise ValueError("transition_mean must be finite and on the chain device")
        if self.transition_mean.requires_grad:
            raise ValueError("rollout transition_mean must be detached")
        if self.noise_method != self.config.noise_method:
            raise ValueError("record noise_method does not match its FlowSDEConfig")

        if self.valid_action_mask.shape != action_shape or self.valid_action_mask.dtype != torch.bool:
            raise ValueError("valid_action_mask must be boolean with shape [B, H, A]")
        if self.valid_action_mask.device != chain.device:
            raise ValueError("valid_action_mask and chain_states must be on the same device")
        if not self.valid_action_mask.flatten(start_dim=1).any(dim=1).all():
            raise ValueError("every sample must contain at least one valid action element")

        if self.old_logprob_per_action.shape != action_shape:
            raise ValueError("old_logprob_per_action must have shape [B, H, A]")
        if not self.old_logprob_per_action.is_floating_point() or self.old_logprob_per_action.dtype != chain.dtype:
            raise ValueError("old_logprob_per_action must be floating point with the same dtype as chain_states")
        if self.old_logprob_per_action.device != chain.device or not torch.isfinite(self.old_logprob_per_action).all():
            raise ValueError("old_logprob_per_action must be finite and on the chain device")
        expected_old_shape = action_shape if self.config.logprob_reduction == "none" else (batch_size,)
        if self.old_logprob.shape != expected_old_shape:
            raise ValueError(f"old_logprob has shape {tuple(self.old_logprob.shape)}, expected {expected_old_shape}")
        if not self.old_logprob.is_floating_point() or self.old_logprob.dtype != chain.dtype:
            raise ValueError("old_logprob must be floating point with the same dtype as chain_states")
        if self.old_logprob.device != chain.device or not torch.isfinite(self.old_logprob).all():
            raise ValueError("old_logprob must be finite and on the chain device")
        if self.old_logprob_per_action.requires_grad or self.old_logprob.requires_grad:
            raise ValueError("rollout old log-probabilities must be detached")

        expected_per_action = gaussian_transition_logprob(
            self.transition_to,
            self.transition_mean,
            self.transition_std,
        )
        if not torch.allclose(self.old_logprob_per_action, expected_per_action):
            raise ValueError(
                "old_logprob_per_action is inconsistent with transition_to, transition_mean, and transition_std"
            )
        expected_reduced = reduce_action_logprob(
            expected_per_action,
            self.valid_action_mask,
            self.config.logprob_reduction,
        )
        if not torch.allclose(self.old_logprob, expected_reduced):
            raise ValueError(
                "old_logprob is inconsistent with old_logprob_per_action, valid_action_mask, and reduction"
            )


@dataclass(frozen=True)
class FlowSDESample:
    """Final denoised action and the trajectory record required for training."""

    actions: torch.Tensor
    transition: FlowSDETransitionRecord

    def __post_init__(self) -> None:
        if self.actions.shape != self.transition.chain_states[:, -1].shape:
            raise ValueError("actions must have shape [B, H, A]")
        if not torch.equal(self.actions, self.transition.chain_states[:, -1]):
            raise ValueError("actions must be the final state of the recorded denoising chain")


def make_time_grid(config: FlowSDEConfig, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return RLinf's uniform ``[1, ..., 1/N, 0]`` denoising grid."""

    if not dtype.is_floating_point:
        raise TypeError("time-grid dtype must be floating point")
    positive_times = torch.linspace(1.0, 1.0 / config.num_steps, config.num_steps, device=device, dtype=dtype)
    return torch.cat((positive_times, torch.zeros(1, device=device, dtype=dtype)))


def flow_sde_mean_std(
    state: torch.Tensor,
    velocity: torch.Tensor,
    step_index: torch.Tensor,
    config: FlowSDEConfig,
    *,
    time_grid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return Gaussian ``(mean, scalar_std, diffusion_scale)`` for each sample.

    This is the ODE-to-SDE conversion used by the referenced RLinf OpenPI
    implementation.  ``scalar_std`` and ``diffusion_scale`` have shape ``[B]``;
    the same standard deviation applies to every ``[H, A]`` element of a given
    sample.
    """

    _validate_action_tensor(state, name="state")
    if velocity.shape != state.shape:
        raise ValueError(f"velocity must have shape {tuple(state.shape)}, got {tuple(velocity.shape)}")
    if not torch.isfinite(velocity).all():
        raise ValueError("velocity contains NaN or Inf")
    if step_index.shape != (state.shape[0],) or step_index.dtype != torch.long:
        raise ValueError("step_index must be an int64 tensor with shape [B]")
    if step_index.device != state.device:
        raise ValueError("step_index and state must be on the same device")
    if ((step_index < 0) | (step_index >= config.num_steps)).any():
        raise ValueError("step_index is outside the denoising schedule")

    if time_grid is None:
        time_grid = make_time_grid(config, device=state.device, dtype=state.dtype)
    elif time_grid.shape != (config.num_steps + 1,) or time_grid.device != state.device:
        raise ValueError("time_grid must have shape [num_steps + 1] on the state device")
    time_grid = time_grid.to(dtype=state.dtype)

    time = time_grid[step_index]
    dt = time - time_grid[step_index + 1]
    expanded_time = _expand_batch_vector(time, state)
    expanded_dt = _expand_batch_vector(dt, state)
    x0_prediction = state - velocity * expanded_time
    x1_prediction = state + velocity * (1 - expanded_time)

    # RLinf avoids the singular t/(1-t) value at t=1 by using the next
    # schedule point in the denominator only for that first entry.
    denominator_time = torch.where(time_grid == 1, time_grid[1], time_grid)
    sigma_schedule = float(config.noise_level) * torch.sqrt(time_grid / (1 - denominator_time))
    diffusion_scale = sigma_schedule[:-1][step_index]
    expanded_scale_squared = _expand_batch_vector(diffusion_scale.square(), state)

    next_time = expanded_time - expanded_dt
    x0_weight = 1 - next_time
    x1_weight = next_time - expanded_scale_squared * expanded_dt / (2 * expanded_time)
    mean = x0_prediction * x0_weight + x1_prediction * x1_weight
    std = torch.sqrt(dt) * diffusion_scale
    return mean, std, diffusion_scale


def gaussian_transition_logprob(
    sample: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """Compute per-action-element Gaussian log-probability.

    ``sample`` and ``mean`` must be ``[B, H, A]``. ``std`` is deliberately
    scalar per sample (shape ``[B]``), making the expansion and subsequent
    action-dimension reduction explicit.
    """

    _validate_action_tensor(sample, name="sample")
    if mean.shape != sample.shape:
        raise ValueError(f"mean must have shape {tuple(sample.shape)}, got {tuple(mean.shape)}")
    if std.shape != (sample.shape[0],):
        raise ValueError(f"std must have shape [B], got {tuple(std.shape)}")
    if mean.device != sample.device or std.device != sample.device:
        raise ValueError("sample, mean, and std must be on the same device")
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
        raise ValueError("Gaussian mean must be finite and std must be finite and positive")
    expanded_std = _expand_batch_vector(std.to(dtype=sample.dtype), sample)
    residual = (sample - mean) / expanded_std
    return -torch.log(expanded_std) - 0.5 * math.log(2 * math.pi) - 0.5 * residual.square()


def reduce_action_logprob(
    per_action_logprob: torch.Tensor,
    valid_action_mask: torch.Tensor,
    reduction: LogProbReduction,
) -> torch.Tensor:
    """Mask and reduce ``[B, H, A]`` log-probability over ``H`` and ``A``."""

    _validate_action_tensor(per_action_logprob, name="per_action_logprob")
    if valid_action_mask.shape != per_action_logprob.shape or valid_action_mask.dtype != torch.bool:
        raise ValueError("valid_action_mask must be boolean and match per_action_logprob shape [B, H, A]")
    if valid_action_mask.device != per_action_logprob.device:
        raise ValueError("valid_action_mask and per_action_logprob must be on the same device")
    valid_counts = valid_action_mask.flatten(start_dim=1).sum(dim=1)
    if (valid_counts == 0).any():
        raise ValueError("every sample must contain at least one valid action element")
    masked = torch.where(valid_action_mask, per_action_logprob, torch.zeros_like(per_action_logprob))
    if reduction == "none":
        return masked
    summed = masked.sum(dim=(1, 2))
    if reduction == "sum_valid":
        return summed
    if reduction == "mean_valid":
        return summed / valid_counts.to(dtype=summed.dtype)
    raise ValueError(f"unsupported log-probability reduction: {reduction!r}")


@torch.no_grad()
def sample_flow_sde(
    velocity_fn: VelocityCallable,
    initial_noise: torch.Tensor,
    config: FlowSDEConfig,
    *,
    valid_action_mask: torch.Tensor | None = None,
    stochastic_step: int | torch.Tensor | None = None,
    generator: torch.Generator | None = None,
    velocity_microbatch_size: int | None = None,
    velocity_uses_batch_indices: bool = False,
) -> FlowSDESample:
    """Run a one-random-transition Flow-SDE rollout and retain its full chain.

    ``velocity_fn`` normally receives ``(state, time)``.  Set
    ``velocity_uses_batch_indices=True`` for a callable receiving
    ``(state, time, batch_indices)``; this lets a micro-batched adapter select
    matching conditioning observations.  ``time`` and ``batch_indices`` both
    have shape ``[micro_batch]``.
    """

    _validate_action_tensor(initial_noise, name="initial_noise")
    calculation_dtype = _calculation_dtype(initial_noise.dtype)
    state = initial_noise.detach().to(dtype=calculation_dtype)
    batch_size = state.shape[0]
    mask = _prepare_mask(valid_action_mask, state)
    selected_step = _select_stochastic_step(stochastic_step, batch_size, state.device, config, generator)
    time_grid = make_time_grid(config, device=state.device, dtype=state.dtype)

    chain = [state]
    selected_mean = torch.empty_like(state)
    selected_scale = torch.empty(batch_size, device=state.device, dtype=state.dtype)
    selected_std = torch.empty_like(selected_scale)

    for denoise_index in range(config.num_steps):
        time = time_grid[denoise_index].expand(batch_size)
        velocity = _evaluate_velocity(
            velocity_fn,
            state,
            time,
            microbatch_size=velocity_microbatch_size,
            uses_batch_indices=velocity_uses_batch_indices,
        )
        step_indices = torch.full((batch_size,), denoise_index, device=state.device, dtype=torch.long)
        sde_mean, sde_std, diffusion_scale = flow_sde_mean_std(
            state,
            velocity,
            step_indices,
            config,
            time_grid=time_grid,
        )
        dt = time_grid[denoise_index] - time_grid[denoise_index + 1]
        ode_mean = state - dt * velocity
        is_stochastic = selected_step == denoise_index
        expanded_selection = _expand_batch_vector(is_stochastic, state)
        transition_mean = torch.where(expanded_selection, sde_mean, ode_mean)
        transition_std = torch.where(is_stochastic, sde_std, torch.zeros_like(sde_std))

        # Drawing at every step mirrors RLinf; ODE draws are multiplied by zero.
        step_noise = torch.randn(state.shape, device=state.device, dtype=state.dtype, generator=generator)
        state = transition_mean + step_noise * _expand_batch_vector(transition_std, state)
        chain.append(state)

        selected_mean[is_stochastic] = sde_mean[is_stochastic]
        selected_scale[is_stochastic] = diffusion_scale[is_stochastic]
        selected_std[is_stochastic] = sde_std[is_stochastic]

    chain_states = torch.stack(chain, dim=1).detach()
    batch_indices = torch.arange(batch_size, device=state.device)
    transition_to = chain_states[batch_indices, selected_step + 1]
    old_per_action = gaussian_transition_logprob(transition_to, selected_mean, selected_std).detach()
    old_reduced = reduce_action_logprob(old_per_action, mask, config.logprob_reduction).detach()
    selected_time = time_grid[selected_step]
    selected_next_time = time_grid[selected_step + 1]
    selected_dt = selected_time - selected_next_time

    record = FlowSDETransitionRecord(
        config=config,
        chain_states=chain_states,
        step_index=selected_step.detach(),
        time_grid=time_grid.detach(),
        time=selected_time.detach(),
        next_time=selected_next_time.detach(),
        dt=selected_dt.detach(),
        noise_scale=selected_scale.detach(),
        transition_std=selected_std.detach(),
        transition_mean=selected_mean.detach(),
        noise_method=config.noise_method,
        valid_action_mask=mask.detach(),
        old_logprob_per_action=old_per_action,
        old_logprob=old_reduced,
    )
    return FlowSDESample(actions=chain_states[:, -1], transition=record)


def restrict_transition_to_executed_actions(
    transition: FlowSDETransitionRecord,
    executed_action_mask: torch.Tensor,
) -> FlowSDETransitionRecord:
    """Restrict a rollout score to action elements that were actually executed.

    This is intended for short chunks and takeover boundaries.  The incoming
    ``[B, H, A]`` boolean mask must be a subset of the sampling-time
    ``valid_action_mask`` and must retain at least one action element for every
    sample.  It cannot make a previously invalid or unexecuted element valid.
    The saved per-action Gaussian density is unchanged; only its configured
    reduction is recomputed under the narrower mask.
    """

    if not isinstance(transition, FlowSDETransitionRecord):
        raise TypeError("transition must be a FlowSDETransitionRecord")
    transition.validate()
    if not isinstance(executed_action_mask, torch.Tensor):
        raise TypeError("executed_action_mask must be a torch.Tensor")
    if executed_action_mask.shape != transition.valid_action_mask.shape or executed_action_mask.dtype != torch.bool:
        raise ValueError("executed_action_mask must be boolean with shape [B, H, A]")
    if executed_action_mask.device != transition.valid_action_mask.device:
        raise ValueError("executed_action_mask must be on the same device as the saved transition")
    if (executed_action_mask & ~transition.valid_action_mask).any():
        raise ValueError("executed_action_mask cannot expand the sampling-time valid_action_mask")
    if not executed_action_mask.flatten(start_dim=1).any(dim=1).all():
        raise ValueError("executed_action_mask must retain at least one executed action element per sample")

    restricted_mask = executed_action_mask.detach().clone()
    restricted_old_logprob = reduce_action_logprob(
        transition.old_logprob_per_action,
        restricted_mask,
        transition.config.logprob_reduction,
    ).detach()
    return replace(
        transition,
        valid_action_mask=restricted_mask,
        old_logprob=restricted_old_logprob,
    )


def recompute_flow_sde_logprob(
    velocity_fn: VelocityCallable,
    transition: FlowSDETransitionRecord,
    *,
    config: FlowSDEConfig | None = None,
    reduction: LogProbReduction | None = None,
    velocity_microbatch_size: int | None = None,
    velocity_uses_batch_indices: bool = False,
) -> torch.Tensor:
    """Recompute the recorded conditional transition score under current parameters.

    The saved chain states remain detached while gradients flow through the
    current velocity and Gaussian mean.  Passing a final-action tensor instead
    of a :class:`FlowSDETransitionRecord` fails loudly because it cannot identify
    the sampled conditional transition.
    """

    if not isinstance(transition, FlowSDETransitionRecord):
        if isinstance(transition, torch.Tensor):
            raise TypeError(
                "a final action tensor is insufficient for Flow-SDE log-probability recomputation; "
                "provide the saved FlowSDETransitionRecord containing the denoising transition"
            )
        raise TypeError("transition must be a FlowSDETransitionRecord")
    transition.validate()
    replay_config = transition.config if config is None else config
    if replay_config != transition.config:
        raise ValueError("Flow-SDE recomputation config does not match the saved rollout config")

    state_before = transition.transition_from.detach()
    state_after = transition.transition_to.detach()
    velocity = _evaluate_velocity(
        velocity_fn,
        state_before,
        transition.time,
        microbatch_size=velocity_microbatch_size,
        uses_batch_indices=velocity_uses_batch_indices,
    )
    mean, std, diffusion_scale = flow_sde_mean_std(
        state_before,
        velocity,
        transition.step_index,
        replay_config,
        time_grid=transition.time_grid,
    )
    if not torch.allclose(std.detach(), transition.transition_std) or not torch.allclose(
        diffusion_scale.detach(), transition.noise_scale
    ):
        raise ValueError("saved Flow-SDE noise metadata is inconsistent with the recomputation config")

    per_action = gaussian_transition_logprob(state_after, mean, std)
    chosen_reduction = replay_config.logprob_reduction if reduction is None else reduction
    return reduce_action_logprob(per_action, transition.valid_action_mask, chosen_reduction)


def _validate_action_tensor(value: torch.Tensor, *, name: str) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.ndim != 3:
        raise ValueError(f"{name} must have shape [B, H, A], got {tuple(value.shape)}")
    if min(value.shape) < 1:
        raise ValueError(f"{name} dimensions must all be non-empty")
    if not value.is_floating_point():
        raise TypeError(f"{name} must be floating point")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} contains NaN or Inf")


def _calculation_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype


def _expand_batch_vector(value: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return value.reshape(value.shape[0], *([1] * (target.ndim - 1)))


def _prepare_mask(mask: torch.Tensor | None, state: torch.Tensor) -> torch.Tensor:
    if mask is None:
        return torch.ones_like(state, dtype=torch.bool)
    if mask.shape != state.shape or mask.dtype != torch.bool:
        raise ValueError("valid_action_mask must be boolean with the same [B, H, A] shape as initial_noise")
    mask = mask.to(device=state.device)
    if not mask.flatten(start_dim=1).any(dim=1).all():
        raise ValueError("every sample must contain at least one valid action element")
    return mask


def _select_stochastic_step(
    requested: int | torch.Tensor | None,
    batch_size: int,
    device: torch.device,
    config: FlowSDEConfig,
    generator: torch.Generator | None,
) -> torch.Tensor:
    upper_bound = config.selectable_steps
    if requested is None:
        count = 1 if config.step_sampling == "shared_uniform" else batch_size
        selected = torch.randint(upper_bound, (count,), device=device, generator=generator)
        return selected.expand(batch_size).clone() if count == 1 else selected
    if isinstance(requested, bool):
        raise TypeError("stochastic_step must be an integer or int64 tensor")
    if isinstance(requested, int):
        selected = torch.full((batch_size,), requested, device=device, dtype=torch.long)
    elif isinstance(requested, torch.Tensor):
        if requested.dtype != torch.long or requested.shape not in ((batch_size,), (1,)):
            raise ValueError("stochastic_step tensor must be int64 with shape [B] or [1]")
        selected = requested.to(device=device).expand(batch_size).clone()
    else:
        raise TypeError("stochastic_step must be an integer or int64 tensor")
    if ((selected < 0) | (selected >= upper_bound)).any():
        raise ValueError(f"stochastic_step must be in [0, {upper_bound - 1}]")
    return selected


def _evaluate_velocity(
    velocity_fn: VelocityCallable,
    state: torch.Tensor,
    time: torch.Tensor,
    *,
    microbatch_size: int | None,
    uses_batch_indices: bool,
) -> torch.Tensor:
    batch_size = state.shape[0]
    if microbatch_size is None:
        microbatch_size = batch_size
    if isinstance(microbatch_size, bool) or not isinstance(microbatch_size, int):
        raise TypeError("velocity_microbatch_size must be an integer or None")
    if microbatch_size < 1:
        raise ValueError("velocity_microbatch_size must be positive")

    outputs: list[torch.Tensor] = []
    for start in range(0, batch_size, microbatch_size):
        stop = min(start + microbatch_size, batch_size)
        indices = torch.arange(start, stop, device=state.device)
        if uses_batch_indices:
            output = velocity_fn(state[start:stop], time[start:stop], indices)
        else:
            output = velocity_fn(state[start:stop], time[start:stop])
        if not isinstance(output, torch.Tensor):
            raise TypeError("velocity_fn must return a torch.Tensor")
        if output.shape != state[start:stop].shape:
            raise ValueError(
                f"velocity_fn returned shape {tuple(output.shape)}, expected {tuple(state[start:stop].shape)}"
            )
        if output.device != state.device:
            raise ValueError("velocity_fn output must be on the same device as its state input")
        output = output.to(dtype=state.dtype)
        if not torch.isfinite(output).all():
            raise ValueError("velocity_fn returned NaN or Inf")
        outputs.append(output)
    return torch.cat(outputs, dim=0)
