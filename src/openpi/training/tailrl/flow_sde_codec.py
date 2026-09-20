"""Lossless JSON-wire adapter between Flow-SDE tensors and rollout schema.

The rollout schema is intentionally free of PyTorch.  This module is the
single conversion boundary: it persists the complete backend record (including
the original denoising chain), and reconstructs that exact record for policy
gradient replay.  It never fabricates a chain from a final action.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from openpi.training.tailrl import flow_sde
from openpi.training.tailrl import schema

FLOW_SDE_SAMPLER_VERSION = "openpi-flow-sde-v1"


def flow_sample_to_trace(
    sample: flow_sde.FlowSDESample,
    *,
    decision_id: str,
    observation_timestamp: float,
    preprocessing_version: str,
    action_normalization_id: str,
    executed_action_mask: torch.Tensor | None = None,
    sampler_version: str = FLOW_SDE_SAMPLER_VERSION,
) -> schema.FlowSDETrace:
    """Serialize one robot policy decision and its full denoising evidence.

    Real-robot decisions are stored one episode/decision at a time, so the
    backend batch must be one. ``executed_action_mask`` may only shrink the mask
    selected at sampling time (for example after takeover cancels a suffix).
    """

    if not isinstance(sample, flow_sde.FlowSDESample):
        raise TypeError("sample must be a FlowSDESample")
    record = sample.transition
    if record.batch_size != 1:
        raise ValueError("one FlowSDETrace represents exactly one rollout decision; backend batch must be 1")
    if record.config.logprob_reduction == "none":
        raise ValueError("persisted rollout decisions require a scalar sum_valid or mean_valid old_logprob")

    if executed_action_mask is not None:
        mask = executed_action_mask
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        record = flow_sde.restrict_transition_to_executed_actions(record, mask)
    mask = record.valid_action_mask

    selected_noise = (record.transition_to - record.transition_mean) / record.transition_std[:, None, None]
    transition = schema.FlowSDETransition(
        denoising_step=int(record.step_index[0].item()),
        latent_before=_tensor_to_json(record.transition_from[0]),
        latent_after=_tensor_to_json(record.transition_to[0]),
        sampled_noise=_tensor_to_json(selected_noise[0]),
        old_logprob=float(record.old_logprob[0].item()),
        transition_metadata={
            "time": float(record.time[0].item()),
            "next_time": float(record.next_time[0].item()),
            "dt": float(record.dt[0].item()),
            "noise_scale": float(record.noise_scale[0].item()),
            "transition_std": float(record.transition_std[0].item()),
            "noise_method": record.noise_method,
            "logprob_reduction": record.config.logprob_reduction,
        },
    )
    config_json = _config_to_json(record.config)
    return schema.FlowSDETrace(
        decision_id=decision_id,
        observation_timestamp=observation_timestamp,
        sampler_version=sampler_version,
        preprocessing_version=preprocessing_version,
        action_normalization_id=action_normalization_id,
        noise_config={
            **config_json,
            "score_semantics": "selected_conditional_gaussian_transition",
            "step_objective": "uniform_selected_step_mean",
            "num_steps_multiplier": False,
        },
        predicted_action_chunk=_tensor_to_json(record.chain_states[0, -1]),
        executed_action_mask=_tensor_to_json(mask[0]),
        backend_record=transition_record_to_json(record),
        transitions=(transition,),
    )


def trace_to_transition_record(
    trace: schema.FlowSDETrace,
    *,
    device: torch.device | str = "cpu",
) -> flow_sde.FlowSDETransitionRecord:
    """Restore and cross-check the exact backend record saved in ``trace``."""

    if not isinstance(trace, schema.FlowSDETrace):
        raise TypeError("trace must be a FlowSDETrace")
    record = transition_record_from_json(trace.backend_record, device=device)
    if record.batch_size != 1:
        raise ValueError("a persisted FlowSDETrace backend record must have batch size 1")
    if len(trace.transitions) != 1:
        raise ValueError("the one-random-step backend requires exactly one saved stochastic transition")

    transition = trace.transitions[0]
    _require_equal_int(transition.denoising_step, int(record.step_index[0].item()), "denoising_step")
    _require_close_json(transition.latent_before, record.transition_from[0], "latent_before")
    _require_close_json(transition.latent_after, record.transition_to[0], "latent_after")
    selected_noise = (record.transition_to - record.transition_mean) / record.transition_std[:, None, None]
    _require_close_json(transition.sampled_noise, selected_noise[0], "sampled_noise")
    _require_close_scalar(transition.old_logprob, float(record.old_logprob[0].item()), "old_logprob")
    _require_close_json(trace.predicted_action_chunk, record.chain_states[0, -1], "predicted_action_chunk")

    trace_mask = torch.as_tensor(trace.executed_action_mask, dtype=torch.bool, device=record.chain_states.device)
    if trace_mask.shape != record.valid_action_mask[0].shape or not torch.equal(
        trace_mask,
        record.valid_action_mask[0],
    ):
        raise ValueError("executed_action_mask does not match backend_record.valid_action_mask")
    expected_noise_config = _config_to_json(record.config)
    for key, expected in expected_noise_config.items():
        if trace.noise_config.get(key) != expected:
            raise ValueError(f"noise_config.{key} does not match backend_record config")
    return record


def transition_record_to_json(record: flow_sde.FlowSDETransitionRecord) -> schema.JsonObject:
    """Convert every field required by replay to finite JSON values."""

    if not isinstance(record, flow_sde.FlowSDETransitionRecord):
        raise TypeError("record must be a FlowSDETransitionRecord")
    record.validate()
    return {
        "config": _config_to_json(record.config),
        "tensor_dtype": str(record.chain_states.dtype).removeprefix("torch."),
        "chain_states": _tensor_to_json(record.chain_states),
        "step_index": _tensor_to_json(record.step_index),
        "time_grid": _tensor_to_json(record.time_grid),
        "time": _tensor_to_json(record.time),
        "next_time": _tensor_to_json(record.next_time),
        "dt": _tensor_to_json(record.dt),
        "noise_scale": _tensor_to_json(record.noise_scale),
        "transition_std": _tensor_to_json(record.transition_std),
        "transition_mean": _tensor_to_json(record.transition_mean),
        "noise_method": record.noise_method,
        "valid_action_mask": _tensor_to_json(record.valid_action_mask),
        "old_logprob_per_action": _tensor_to_json(record.old_logprob_per_action),
        "old_logprob": _tensor_to_json(record.old_logprob),
    }


def transition_record_from_json(
    data: Mapping[str, Any],
    *,
    device: torch.device | str = "cpu",
) -> flow_sde.FlowSDETransitionRecord:
    """Rehydrate a full record; dataclass validation rejects corrupt evidence."""

    if not isinstance(data, Mapping):
        raise TypeError("backend_record must be a mapping")
    missing = schema.FLOW_SDE_BACKEND_RECORD_FIELDS.difference(data)
    if missing:
        raise ValueError(f"backend_record is missing fields: {sorted(missing)}")
    config_data = data["config"]
    if not isinstance(config_data, Mapping):
        raise TypeError("backend_record.config must be a mapping")
    config = flow_sde.FlowSDEConfig(
        num_steps=config_data.get("num_steps"),
        noise_level=config_data.get("noise_level"),
        ignore_last_step=config_data.get("ignore_last_step", False),
        step_sampling=config_data.get("step_sampling", "shared_uniform"),
        logprob_reduction=config_data.get("logprob_reduction", "sum_valid"),
        noise_method=config_data.get("noise_method", "flow_sde"),
    )
    dtype = _parse_dtype(data.get("tensor_dtype", "float32"))
    target_device = torch.device(device)

    def floating(name: str) -> torch.Tensor:
        return torch.as_tensor(data[name], dtype=dtype, device=target_device)

    return flow_sde.FlowSDETransitionRecord(
        config=config,
        chain_states=floating("chain_states"),
        step_index=torch.as_tensor(data["step_index"], dtype=torch.long, device=target_device),
        time_grid=floating("time_grid"),
        time=floating("time"),
        next_time=floating("next_time"),
        dt=floating("dt"),
        noise_scale=floating("noise_scale"),
        transition_std=floating("transition_std"),
        transition_mean=floating("transition_mean"),
        noise_method=data["noise_method"],
        valid_action_mask=torch.as_tensor(data["valid_action_mask"], dtype=torch.bool, device=target_device),
        old_logprob_per_action=floating("old_logprob_per_action"),
        old_logprob=floating("old_logprob"),
    )


def _config_to_json(config: flow_sde.FlowSDEConfig) -> schema.JsonObject:
    return {
        "num_steps": config.num_steps,
        "noise_level": float(config.noise_level),
        "ignore_last_step": config.ignore_last_step,
        "step_sampling": config.step_sampling,
        "logprob_reduction": config.logprob_reduction,
        "noise_method": config.noise_method,
    }


def _tensor_to_json(value: torch.Tensor) -> schema.JsonValue:
    if not isinstance(value, torch.Tensor):
        raise TypeError("only torch.Tensor values can be encoded by the Flow-SDE codec")
    if value.requires_grad:
        raise ValueError("rollout tensors must be detached before JSON encoding")
    if value.is_floating_point() and not torch.isfinite(value).all():
        raise ValueError("rollout tensor contains NaN or Inf")
    return value.detach().cpu().tolist()


def _parse_dtype(value: Any) -> torch.dtype:
    supported = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
        "float64": torch.float64,
    }
    if value not in supported:
        raise ValueError(f"unsupported backend_record tensor_dtype: {value!r}")
    return supported[value]


def _require_close_json(value: schema.JsonValue, expected: torch.Tensor, name: str) -> None:
    try:
        actual = torch.as_tensor(value, dtype=expected.dtype, device=expected.device)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} is not a numeric tensor encoding") from exc
    if actual.shape != expected.shape or not torch.allclose(actual, expected, rtol=1e-5, atol=1e-7):
        raise ValueError(f"{name} does not match backend_record")


def _require_close_scalar(value: float, expected: float, name: str) -> None:
    if not torch.isclose(torch.tensor(value), torch.tensor(expected), rtol=1e-5, atol=1e-7):
        raise ValueError(f"{name} does not match backend_record")


def _require_equal_int(value: int, expected: int, name: str) -> None:
    if value != expected:
        raise ValueError(f"{name} does not match backend_record")


__all__ = [
    "FLOW_SDE_SAMPLER_VERSION",
    "flow_sample_to_trace",
    "trace_to_transition_record",
    "transition_record_from_json",
    "transition_record_to_json",
]
