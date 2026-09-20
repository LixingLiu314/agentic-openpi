"""π0.5 adapter for the auditable Flow-SDE backend.

The existing :meth:`PI0Pytorch.sample_actions` remains the deterministic Euler
deployment path.  This module supplies an opt-in rollout path for TailRL: it
reuses exactly the same observation preprocessing, prefix KV cache, action
expert, and normalized ``[H, A]`` policy coordinates, while replacing one
randomly selected Euler transition with the Gaussian Flow-SDE transition from
``flow_sde``.

The mask passed to sampling is a *maximum executable* mask (for this robot,
normally the first action chunk and the 14 real action dimensions).  Collection
must call :func:`flow_sde.restrict_transition_to_executed_actions` once the
actually executed prefix is known.  Predicted-but-cancelled actions must never
contribute to the trajectory score.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from openpi.training.tailrl import flow_sde


def build_executable_action_mask(
    *,
    batch_size: int,
    network_action_horizon: int,
    network_action_dim: int,
    executed_steps: int | Sequence[int],
    executed_action_dim: int,
    device: torch.device | str,
) -> torch.Tensor:
    """Build an explicit ``[B,H,A]`` mask in normalized policy coordinates.

    ``executed_steps`` may differ per batch item after timeout/intervention.
    Padding is represented only by this mask; zero-valued actions remain valid.
    """

    for name, value in (
        ("batch_size", batch_size),
        ("network_action_horizon", network_action_horizon),
        ("network_action_dim", network_action_dim),
        ("executed_action_dim", executed_action_dim),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if executed_action_dim > network_action_dim:
        raise ValueError(f"executed_action_dim={executed_action_dim} exceeds network_action_dim={network_action_dim}")

    if isinstance(executed_steps, bool):
        raise TypeError("executed_steps must be an integer or sequence of integers")
    if isinstance(executed_steps, int):
        lengths = (executed_steps,) * batch_size
    else:
        lengths = tuple(executed_steps)
        if len(lengths) != batch_size:
            raise ValueError(f"executed_steps has length {len(lengths)}, expected batch_size={batch_size}")
    for index, length in enumerate(lengths):
        if isinstance(length, bool) or not isinstance(length, int):
            raise TypeError(f"executed_steps[{index}] must be an integer")
        if not 1 <= length <= network_action_horizon:
            raise ValueError(f"executed_steps[{index}]={length} is outside [1, {network_action_horizon}]")

    time_indices = torch.arange(network_action_horizon, device=device)[None, :, None]
    lengths_tensor = torch.tensor(lengths, device=device)[:, None, None]
    dim_indices = torch.arange(network_action_dim, device=device)[None, None, :]
    return (time_indices < lengths_tensor) & (dim_indices < executed_action_dim)


@torch.no_grad()
def sample_pi0_flow_sde(
    model: Any,
    device: torch.device | str,
    observation: Any,
    config: flow_sde.FlowSDEConfig,
    *,
    valid_action_mask: torch.Tensor,
    noise: torch.Tensor | None = None,
    stochastic_step: int | torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> flow_sde.FlowSDESample:
    """Sample π0.5 actions and retain the probability-bearing denoising path.

    The returned actions are still normalized, padded model coordinates.  The
    existing policy output transforms must unpad and unnormalize them before
    execution; the saved transition record must remain in these model
    coordinates for later log-probability recomputation.
    """

    _validate_pi05_model(model)
    batch_size = _observation_batch_size(observation)
    expected_shape = (batch_size, model.config.action_horizon, model.config.action_dim)
    if noise is None:
        noise = model.sample_noise(expected_shape, device)
    _validate_noise(noise, expected_shape, observation.state.device)
    _validate_rollout_mask(valid_action_mask, expected_shape, noise.device)

    conditioning = _prepare_conditioning(model, observation)

    def velocity(state: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        return model.denoise_step(
            conditioning.state,
            conditioning.prefix_pad_masks,
            conditioning.past_key_values,
            state,
            time,
        )

    return flow_sde.sample_flow_sde(
        velocity,
        noise,
        config,
        valid_action_mask=valid_action_mask,
        stochastic_step=stochastic_step,
        generator=generator,
    )


def recompute_pi0_flow_sde_logprob(
    model: Any,
    observation: Any,
    transition: flow_sde.FlowSDETransitionRecord,
    *,
    reduction: flow_sde.LogProbReduction | None = None,
) -> torch.Tensor:
    """Recompute a saved transition score with gradients into the action path.

    Observation preprocessing is deliberately ``train=False`` just as it was at
    rollout time.  Prefix/VLM work is detached; the action expert, action
    projections, and π0.5 time MLP remain on the gradient path.
    """

    _validate_pi05_model(model)
    if not isinstance(transition, flow_sde.FlowSDETransitionRecord):
        raise TypeError("transition must be the original FlowSDETransitionRecord")
    batch_size = _observation_batch_size(observation)
    expected_shape = (batch_size, model.config.action_horizon, model.config.action_dim)
    if transition.chain_states[:, 0].shape != expected_shape:
        raise ValueError(
            "saved Flow-SDE transition shape does not match the observation batch and π0.5 action configuration"
        )

    conditioning = _prepare_conditioning(model, observation)

    def velocity(state: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        return model.denoise_step(
            conditioning.state,
            conditioning.prefix_pad_masks,
            conditioning.past_key_values,
            state,
            time,
        )

    return flow_sde.recompute_flow_sde_logprob(
        velocity,
        transition,
        reduction=reduction,
    )


class _Conditioning:
    def __init__(self, state: torch.Tensor, prefix_pad_masks: torch.Tensor, past_key_values: Any) -> None:
        self.state = state
        self.prefix_pad_masks = prefix_pad_masks
        self.past_key_values = past_key_values


def _prepare_conditioning(model: Any, observation: Any) -> _Conditioning:
    # Rollout and replay intentionally share inference preprocessing.  In
    # particular, training-time image augmentation must not perturb a saved
    # policy score.
    images, image_masks, language_tokens, language_masks, state = model._preprocess_observation(  # noqa: SLF001
        observation,
        train=False,
    )
    with torch.no_grad():
        prefix_embs, prefix_pad_masks, prefix_attention_masks = model.embed_prefix(
            images,
            image_masks,
            language_tokens,
            language_masks,
        )
        prefix_attention_2d = model._prepare_attention_masks_4d(  # noqa: SLF001
            _make_attention_masks(model, prefix_pad_masks, prefix_attention_masks)
        )
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        language_model = model.paligemma_with_expert.paligemma.language_model
        language_model.config._attn_implementation = "eager"  # noqa: SLF001
        _, past_key_values = model.paligemma_with_expert.forward(
            attention_mask=prefix_attention_2d,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )
    return _Conditioning(state.detach(), prefix_pad_masks.detach(), past_key_values)


def _make_attention_masks(
    model: Any,
    prefix_pad_masks: torch.Tensor,
    prefix_attention_masks: torch.Tensor,
) -> torch.Tensor:
    # Tests and downstream adapters can expose the helper on the model.  The
    # repository PI0Pytorch uses the module-level implementation, imported only
    # here to avoid loading the full transformers model in pure unit tests.
    helper = getattr(model, "make_att_2d_masks", None)
    if helper is not None:
        return helper(prefix_pad_masks, prefix_attention_masks)
    from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks

    return make_att_2d_masks(prefix_pad_masks, prefix_attention_masks)


def _validate_pi05_model(model: Any) -> None:
    if not bool(getattr(model, "pi05", False)):
        raise ValueError("Flow-SDE TailRL adapter currently supports π0.5 only")
    config = getattr(model, "config", None)
    if config is None or not hasattr(config, "action_horizon") or not hasattr(config, "action_dim"):
        raise ValueError("model must expose config.action_horizon and config.action_dim")


def _observation_batch_size(observation: Any) -> int:
    state = getattr(observation, "state", None)
    if not isinstance(state, torch.Tensor) or state.ndim < 1 or state.shape[0] < 1:
        raise ValueError("observation.state must be a non-empty batched torch.Tensor")
    return state.shape[0]


def _validate_noise(noise: torch.Tensor, expected_shape: tuple[int, int, int], device: torch.device) -> None:
    if not isinstance(noise, torch.Tensor):
        raise TypeError("noise must be a torch.Tensor")
    if noise.shape != expected_shape:
        raise ValueError(f"noise has shape {tuple(noise.shape)}, expected {expected_shape}")
    if noise.device != device:
        raise ValueError(f"noise is on {noise.device}, expected {device}")
    if not noise.is_floating_point() or not torch.isfinite(noise).all():
        raise ValueError("noise must contain finite floating-point values")


def _validate_rollout_mask(
    mask: torch.Tensor,
    expected_shape: tuple[int, int, int],
    device: torch.device,
) -> None:
    if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or mask.shape != expected_shape:
        raise ValueError(f"valid_action_mask must be boolean with shape {expected_shape}")
    if mask.device != device:
        raise ValueError(f"valid_action_mask is on {mask.device}, expected {device}")
    if not mask.flatten(start_dim=1).any(dim=1).all():
        raise ValueError("every sample must have at least one potentially executable action element")


__all__ = [
    "build_executable_action_mask",
    "recompute_pi0_flow_sde_logprob",
    "sample_pi0_flow_sde",
]
