from dataclasses import replace
import json

import pytest
import torch

from openpi.training.tailrl import flow_sde
from openpi.training.tailrl import flow_sde_codec
from openpi.training.tailrl import schema


def _velocity(state: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
    return 0.2 * state - 0.1 * time[:, None, None]


def _sample(*, reduction: flow_sde.LogProbReduction = "sum_valid") -> flow_sde.FlowSDESample:
    initial = torch.linspace(-1.0, 1.0, 12, dtype=torch.float64).reshape(1, 3, 4)
    config = flow_sde.FlowSDEConfig(
        num_steps=3,
        noise_level=0.4,
        ignore_last_step=True,
        logprob_reduction=reduction,
    )
    return flow_sde.sample_flow_sde(
        _velocity,
        initial,
        config,
        valid_action_mask=torch.ones_like(initial, dtype=torch.bool),
        stochastic_step=1,
        generator=torch.Generator().manual_seed(4),
    )


def _trace() -> schema.FlowSDETrace:
    executed_mask = torch.tensor(
        [[[True, True, False, False], [True, True, False, False], [False, False, False, False]]]
    )
    return flow_sde_codec.flow_sample_to_trace(
        _sample(),
        decision_id="round-1/episode-2/decision-0",
        observation_timestamp=12.5,
        preprocessing_version="pi05-inference-v1",
        action_normalization_id="building-block-norm-v1",
        executed_action_mask=executed_mask,
    )


def test_json_roundtrip_restores_exact_full_chain_and_recomputes_old_logprob() -> None:
    trace = _trace()
    wire = json.loads(json.dumps(trace.to_dict(), allow_nan=False))
    restored_trace = schema.FlowSDETrace.from_dict(wire)
    record = flow_sde_codec.trace_to_transition_record(restored_trace)

    assert record.chain_states.shape == (1, 4, 3, 4)
    assert record.valid_action_mask.sum().item() == 4
    assert restored_trace.noise_config["score_semantics"] == "selected_conditional_gaussian_transition"
    assert restored_trace.noise_config["num_steps_multiplier"] is False
    recomputed = flow_sde.recompute_flow_sde_logprob(_velocity, record)
    torch.testing.assert_close(recomputed, record.old_logprob, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    ("field", "replacement", "match"),
    [
        ("predicted_action_chunk", [[99.0, 99.0, 99.0, 99.0]] * 3, "predicted_action_chunk"),
        ("executed_action_mask", [[True, False, False, False]] * 3, "executed_action_mask"),
    ],
)
def test_trace_cross_checks_human_readable_fields_against_backend_record(field, replacement, match) -> None:
    trace = _trace()
    corrupt = replace(trace, **{field: replacement})
    with pytest.raises(ValueError, match=match):
        flow_sde_codec.trace_to_transition_record(corrupt)


def test_trace_rejects_corrupt_transition_and_backend_evidence() -> None:
    trace = _trace()
    transition = replace(trace.transitions[0], old_logprob=trace.transitions[0].old_logprob + 1.0)
    with pytest.raises(ValueError, match="old_logprob"):
        flow_sde_codec.trace_to_transition_record(replace(trace, transitions=(transition,)))

    backend = dict(trace.backend_record)
    backend["transition_std"] = [999.0]
    corrupt_backend_trace = replace(trace, backend_record=backend)
    with pytest.raises(ValueError, match="transition_std"):
        flow_sde_codec.trace_to_transition_record(corrupt_backend_trace)


def test_codec_rejects_multi_batch_and_non_scalar_logprob_records() -> None:
    sample = _sample()
    doubled_record = replace(
        sample.transition,
        chain_states=sample.transition.chain_states.expand(2, -1, -1, -1).clone(),
        step_index=sample.transition.step_index.expand(2).clone(),
        time=sample.transition.time.expand(2).clone(),
        next_time=sample.transition.next_time.expand(2).clone(),
        dt=sample.transition.dt.expand(2).clone(),
        noise_scale=sample.transition.noise_scale.expand(2).clone(),
        transition_std=sample.transition.transition_std.expand(2).clone(),
        transition_mean=sample.transition.transition_mean.expand(2, -1, -1).clone(),
        valid_action_mask=sample.transition.valid_action_mask.expand(2, -1, -1).clone(),
        old_logprob_per_action=sample.transition.old_logprob_per_action.expand(2, -1, -1).clone(),
        old_logprob=sample.transition.old_logprob.expand(2).clone(),
    )
    with pytest.raises(ValueError, match="batch must be 1"):
        flow_sde_codec.flow_sample_to_trace(
            flow_sde.FlowSDESample(actions=doubled_record.chain_states[:, -1], transition=doubled_record),
            decision_id="decision",
            observation_timestamp=1.0,
            preprocessing_version="prep",
            action_normalization_id="norm",
        )

    with pytest.raises(ValueError, match="scalar"):
        flow_sde_codec.flow_sample_to_trace(
            _sample(reduction="none"),
            decision_id="decision",
            observation_timestamp=1.0,
            preprocessing_version="prep",
            action_normalization_id="norm",
        )


def test_codec_does_not_accept_a_final_action_in_place_of_full_backend_record() -> None:
    trace = _trace()
    with pytest.raises((TypeError, ValueError), match="backend_record|mapping|missing"):
        flow_sde_codec.transition_record_from_json({"chain_states": trace.predicted_action_chunk})
