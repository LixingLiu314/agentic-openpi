from dataclasses import replace

import pytest
import torch

from openpi.training.tailrl import flow_sde


class TinyVelocity(torch.nn.Module):
    def __init__(self, conditioning: torch.Tensor) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.17, dtype=conditioning.dtype))
        self.time_scale = torch.nn.Parameter(torch.tensor(-0.23, dtype=conditioning.dtype))
        self.register_buffer("conditioning", conditioning)

    def forward(
        self,
        state: torch.Tensor,
        time: torch.Tensor,
        batch_indices: torch.Tensor,
    ) -> torch.Tensor:
        condition = self.conditioning[batch_indices, None, None]
        return self.scale * state + self.time_scale * time[:, None, None] + condition


def _fixture_inputs() -> tuple[torch.Tensor, torch.Tensor, TinyVelocity]:
    initial_noise = torch.linspace(-1.2, 1.1, 24, dtype=torch.float64).reshape(4, 3, 2)
    valid_mask = torch.tensor(
        [
            [[True, True], [True, True], [False, False]],
            [[True, False], [True, False], [True, False]],
            [[True, True], [False, False], [False, False]],
            [[True, True], [True, True], [True, True]],
        ]
    )
    velocity = TinyVelocity(torch.tensor([-0.3, 0.2, 0.5, -0.1], dtype=torch.float64))
    return initial_noise, valid_mask, velocity


def _sample(
    velocity: TinyVelocity,
    initial_noise: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    microbatch_size: int | None = None,
) -> flow_sde.FlowSDESample:
    config = flow_sde.FlowSDEConfig(
        num_steps=4,
        noise_level=0.4,
        ignore_last_step=True,
        step_sampling="per_sample_uniform",
        logprob_reduction="sum_valid",
    )
    return flow_sde.sample_flow_sde(
        velocity,
        initial_noise,
        config,
        valid_action_mask=valid_mask,
        stochastic_step=torch.tensor([0, 1, 2, 1]),
        generator=torch.Generator().manual_seed(91),
        velocity_microbatch_size=microbatch_size,
        velocity_uses_batch_indices=True,
    )


def test_rlinf_flow_sde_mean_and_std_formula() -> None:
    config = flow_sde.FlowSDEConfig(num_steps=4, noise_level=0.4)
    state = torch.tensor([[[0.2]], [[-0.7]]], dtype=torch.float64)
    velocity = torch.tensor([[[0.6]], [[-0.4]]], dtype=torch.float64)
    step_index = torch.tensor([0, 2])

    mean, std, noise_scale = flow_sde.flow_sde_mean_std(state, velocity, step_index, config)

    time_grid = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0], dtype=torch.float64)
    time = time_grid[step_index]
    dt = time - time_grid[step_index + 1]
    denominator_time = torch.tensor([0.75, 0.75, 0.5, 0.25], dtype=torch.float64)
    sigma_schedule = 0.4 * torch.sqrt(time_grid[:-1] / (1 - denominator_time))
    expected_scale = sigma_schedule[step_index]
    x0_prediction = state[:, 0, 0] - velocity[:, 0, 0] * time
    x1_prediction = state[:, 0, 0] + velocity[:, 0, 0] * (1 - time)
    next_time = time - dt
    expected_mean = x0_prediction * (1 - next_time) + x1_prediction * (
        next_time - expected_scale.square() * dt / (2 * time)
    )

    torch.testing.assert_close(noise_scale, expected_scale)
    torch.testing.assert_close(std, torch.sqrt(dt) * expected_scale)
    torch.testing.assert_close(mean[:, 0, 0], expected_mean)


def test_sampler_records_full_chain_and_only_one_stochastic_transition() -> None:
    initial_noise, valid_mask, velocity = _fixture_inputs()
    sample = _sample(velocity, initial_noise, valid_mask, microbatch_size=2)
    record = sample.transition

    assert record.chain_states.shape == (4, 5, 3, 2)
    assert record.old_logprob_per_action.shape == (4, 3, 2)
    assert record.old_logprob.shape == (4,)
    assert record.noise_method == "flow_sde"
    assert torch.equal(record.step_index, torch.tensor([0, 1, 2, 1]))
    assert torch.equal(record.valid_action_mask, valid_mask)
    assert torch.equal(sample.actions, record.chain_states[:, -1])
    assert not record.chain_states.requires_grad
    torch.testing.assert_close(record.transition_from, record.chain_states[torch.arange(4), record.step_index])
    torch.testing.assert_close(record.transition_to, record.chain_states[torch.arange(4), record.step_index + 1])
    torch.testing.assert_close(record.dt, record.time - record.next_time)
    torch.testing.assert_close(record.transition_std, torch.sqrt(record.dt) * record.noise_scale)

    batch_indices = torch.arange(4)
    for denoise_index in range(record.config.num_steps):
        state = record.chain_states[:, denoise_index]
        time = record.time_grid[denoise_index].expand(4)
        predicted_velocity = velocity(state, time, batch_indices)
        dt = record.time_grid[denoise_index] - record.time_grid[denoise_index + 1]
        ode_successor = state - dt * predicted_velocity
        ode_samples = record.step_index != denoise_index
        torch.testing.assert_close(record.chain_states[ode_samples, denoise_index + 1], ode_successor[ode_samples])


def test_same_parameters_reproduce_old_logprob_with_full_or_micro_batches() -> None:
    initial_noise, valid_mask, velocity = _fixture_inputs()
    sample = _sample(velocity, initial_noise, valid_mask)

    full_batch = flow_sde.recompute_flow_sde_logprob(
        velocity,
        sample.transition,
        velocity_uses_batch_indices=True,
    )
    micro_batches = flow_sde.recompute_flow_sde_logprob(
        velocity,
        sample.transition,
        velocity_microbatch_size=1,
        velocity_uses_batch_indices=True,
    )
    per_action = flow_sde.recompute_flow_sde_logprob(
        velocity,
        sample.transition,
        reduction="none",
        velocity_microbatch_size=3,
        velocity_uses_batch_indices=True,
    )

    torch.testing.assert_close(full_batch, sample.transition.old_logprob, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(micro_batches, full_batch, rtol=1e-12, atol=1e-12)
    expected_per_action = torch.where(
        valid_mask,
        sample.transition.old_logprob_per_action,
        torch.zeros_like(sample.transition.old_logprob_per_action),
    )
    torch.testing.assert_close(per_action, expected_per_action, rtol=1e-12, atol=1e-12)


def test_current_logprob_has_finite_nonzero_parameter_gradient_and_changes_after_update() -> None:
    initial_noise, valid_mask, velocity = _fixture_inputs()
    sample = _sample(velocity, initial_noise, valid_mask)
    advantages = torch.tensor([1.2, -0.7, 0.4, -1.1], dtype=torch.float64)
    optimizer = torch.optim.SGD(velocity.parameters(), lr=0.03)

    current_logprob = flow_sde.recompute_flow_sde_logprob(
        velocity,
        sample.transition,
        velocity_microbatch_size=2,
        velocity_uses_batch_indices=True,
    )
    loss = -(advantages * current_logprob).mean()
    optimizer.zero_grad()
    loss.backward()

    gradients = [parameter.grad for parameter in velocity.parameters()]
    assert all(gradient is not None for gradient in gradients)
    assert all(torch.isfinite(gradient).all() for gradient in gradients if gradient is not None)
    total_gradient = sum(gradient.square().sum() for gradient in gradients if gradient is not None)
    assert total_gradient > 0
    optimizer.step()

    updated_logprob = flow_sde.recompute_flow_sde_logprob(
        velocity,
        sample.transition,
        velocity_uses_batch_indices=True,
    )
    assert torch.isfinite(updated_logprob).all()
    assert not torch.allclose(updated_logprob, sample.transition.old_logprob)


def test_batched_and_microbatched_sampling_are_identical() -> None:
    initial_noise, valid_mask, velocity = _fixture_inputs()

    batched = _sample(velocity, initial_noise, valid_mask)
    microbatched = _sample(velocity, initial_noise, valid_mask, microbatch_size=2)

    torch.testing.assert_close(batched.actions, microbatched.actions, rtol=0, atol=0)
    torch.testing.assert_close(
        batched.transition.old_logprob,
        microbatched.transition.old_logprob,
        rtol=0,
        atol=0,
    )


def test_batched_and_microbatched_recompute_have_identical_gradients() -> None:
    initial_noise, valid_mask, velocity = _fixture_inputs()
    transition = _sample(velocity, initial_noise, valid_mask).transition
    coefficients = torch.tensor([0.7, -1.3, 0.2, 1.1], dtype=torch.float64)

    full_loss = (
        coefficients
        * flow_sde.recompute_flow_sde_logprob(
            velocity,
            transition,
            velocity_uses_batch_indices=True,
        )
    ).sum()
    full_loss.backward()
    full_gradients = [parameter.grad.detach().clone() for parameter in velocity.parameters()]
    velocity.zero_grad(set_to_none=True)

    micro_loss = (
        coefficients
        * flow_sde.recompute_flow_sde_logprob(
            velocity,
            transition,
            velocity_microbatch_size=1,
            velocity_uses_batch_indices=True,
        )
    ).sum()
    micro_loss.backward()
    micro_gradients = [parameter.grad for parameter in velocity.parameters()]

    for full_gradient, micro_gradient in zip(full_gradients, micro_gradients, strict=True):
        assert micro_gradient is not None
        torch.testing.assert_close(micro_gradient, full_gradient, rtol=1e-12, atol=1e-12)


def test_action_mask_reductions_are_explicit() -> None:
    per_action = torch.tensor(
        [
            [[1.0, 2.0], [3.0, 4.0]],
            [[-1.0, -2.0], [-3.0, -4.0]],
        ]
    )
    mask = torch.tensor(
        [
            [[True, False], [True, False]],
            [[False, True], [True, True]],
        ]
    )

    summed = flow_sde.reduce_action_logprob(per_action, mask, "sum_valid")
    averaged = flow_sde.reduce_action_logprob(per_action, mask, "mean_valid")
    unreduced = flow_sde.reduce_action_logprob(per_action, mask, "none")

    torch.testing.assert_close(summed, torch.tensor([4.0, -9.0]))
    torch.testing.assert_close(averaged, torch.tensor([2.0, -3.0]))
    torch.testing.assert_close(unreduced, torch.where(mask, per_action, torch.zeros_like(per_action)))

    empty_sample = mask.clone()
    empty_sample[0] = False
    with pytest.raises(ValueError, match="at least one valid"):
        flow_sde.reduce_action_logprob(per_action, empty_sample, "sum_valid")


def test_restrict_transition_to_actions_executed_before_short_chunk_boundary() -> None:
    initial_noise, valid_mask, velocity = _fixture_inputs()
    transition = _sample(velocity, initial_noise, valid_mask).transition
    executed_mask = valid_mask.clone()
    executed_mask[:, 1:] = False

    restricted = flow_sde.restrict_transition_to_executed_actions(transition, executed_mask)

    assert torch.equal(restricted.valid_action_mask, executed_mask)
    assert torch.equal(transition.valid_action_mask, valid_mask)
    assert torch.equal(restricted.old_logprob_per_action, transition.old_logprob_per_action)
    expected_old_logprob = flow_sde.reduce_action_logprob(
        transition.old_logprob_per_action,
        executed_mask,
        transition.config.logprob_reduction,
    )
    torch.testing.assert_close(restricted.old_logprob, expected_old_logprob)
    recomputed = flow_sde.recompute_flow_sde_logprob(
        velocity,
        restricted,
        velocity_uses_batch_indices=True,
    )
    torch.testing.assert_close(recomputed, restricted.old_logprob, rtol=1e-12, atol=1e-12)


def test_restrict_transition_rejects_expansion_empty_samples_and_non_bool_masks() -> None:
    initial_noise, valid_mask, velocity = _fixture_inputs()
    transition = _sample(velocity, initial_noise, valid_mask).transition

    expanded = valid_mask.clone()
    expanded[0, 2, 0] = True
    with pytest.raises(ValueError, match="cannot expand"):
        flow_sde.restrict_transition_to_executed_actions(transition, expanded)

    empty_sample = valid_mask.clone()
    empty_sample[0] = False
    with pytest.raises(ValueError, match="at least one executed"):
        flow_sde.restrict_transition_to_executed_actions(transition, empty_sample)

    with pytest.raises(ValueError, match="must be boolean"):
        flow_sde.restrict_transition_to_executed_actions(transition, valid_mask.to(torch.float32))


def test_final_action_alone_is_explicitly_rejected() -> None:
    initial_noise, valid_mask, velocity = _fixture_inputs()
    sample = _sample(velocity, initial_noise, valid_mask)

    with pytest.raises(TypeError, match="final action tensor is insufficient"):
        flow_sde.recompute_flow_sde_logprob(velocity, sample.actions)  # type: ignore[arg-type]


def test_recompute_rejects_distribution_config_mismatch() -> None:
    initial_noise, valid_mask, velocity = _fixture_inputs()
    sample = _sample(velocity, initial_noise, valid_mask)
    mismatched = replace(sample.transition.config, noise_level=0.5)

    with pytest.raises(ValueError, match="does not match"):
        flow_sde.recompute_flow_sde_logprob(velocity, sample.transition, config=mismatched)


def test_record_validation_catches_corrupt_transition_metadata() -> None:
    initial_noise, valid_mask, velocity = _fixture_inputs()
    record = _sample(velocity, initial_noise, valid_mask).transition

    with pytest.raises(ValueError, match="times do not match"):
        replace(record, time=record.time + 0.01)
    with pytest.raises(ValueError, match="transition_std is inconsistent"):
        replace(record, transition_std=record.transition_std * 2)


def test_record_validation_catches_corrupt_old_logprobs_and_metadata_dtype() -> None:
    initial_noise, valid_mask, velocity = _fixture_inputs()
    record = _sample(velocity, initial_noise, valid_mask).transition

    corrupt_per_action = record.old_logprob_per_action.clone()
    corrupt_per_action[0, 0, 0] += 0.25
    with pytest.raises(ValueError, match="old_logprob_per_action is inconsistent"):
        replace(record, old_logprob_per_action=corrupt_per_action)

    with pytest.raises(ValueError, match="old_logprob is inconsistent"):
        replace(record, old_logprob=record.old_logprob + 0.25)

    with pytest.raises(ValueError, match="same dtype as chain_states"):
        replace(record, dt=record.dt.to(torch.float32))


def test_random_step_selection_honors_shared_and_per_sample_modes() -> None:
    initial_noise, valid_mask, velocity = _fixture_inputs()
    shared_config = flow_sde.FlowSDEConfig(
        num_steps=4,
        noise_level=0.4,
        ignore_last_step=True,
        step_sampling="shared_uniform",
    )
    per_sample_config = replace(shared_config, step_sampling="per_sample_uniform")

    shared = flow_sde.sample_flow_sde(
        velocity,
        initial_noise,
        shared_config,
        valid_action_mask=valid_mask,
        generator=torch.Generator().manual_seed(7),
        velocity_uses_batch_indices=True,
    )
    per_sample = flow_sde.sample_flow_sde(
        velocity,
        initial_noise,
        per_sample_config,
        valid_action_mask=valid_mask,
        generator=torch.Generator().manual_seed(7),
        velocity_uses_batch_indices=True,
    )

    expected_shared = torch.randint(3, (1,), generator=torch.Generator().manual_seed(7)).expand(4)
    expected_per_sample = torch.randint(3, (4,), generator=torch.Generator().manual_seed(7))
    assert torch.equal(shared.transition.step_index.cpu(), expected_shared)
    assert torch.equal(per_sample.transition.step_index.cpu(), expected_per_sample)


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"num_steps": 0, "noise_level": 0.4}, ValueError, "at least 1"),
        ({"num_steps": 1, "noise_level": 0.4, "ignore_last_step": True}, ValueError, "requires num_steps"),
        ({"num_steps": 4, "noise_level": 0.0}, ValueError, "positive"),
        ({"num_steps": 4, "noise_level": float("nan")}, ValueError, "finite"),
        ({"num_steps": 4, "noise_level": 0.4, "noise_method": "flow_ode"}, ValueError, "flow_sde"),
        ({"num_steps": 4, "noise_level": 0.4, "logprob_reduction": "sum"}, ValueError, "reduction"),
    ],
)
def test_invalid_config_fails_explicitly(kwargs: dict[str, object], error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        flow_sde.FlowSDEConfig(**kwargs)  # type: ignore[arg-type]


def test_invalid_shapes_masks_steps_and_velocity_fail_explicitly() -> None:
    config = flow_sde.FlowSDEConfig(num_steps=3, noise_level=0.4, ignore_last_step=True)
    initial_noise = torch.zeros(2, 2, 2)
    valid_mask = torch.ones_like(initial_noise, dtype=torch.bool)

    with pytest.raises(ValueError, match=r"\[B, H, A\]"):
        flow_sde.sample_flow_sde(lambda state, time: state, initial_noise[0], config)
    with pytest.raises(ValueError, match="valid_action_mask"):
        flow_sde.sample_flow_sde(
            lambda state, time: state,
            initial_noise,
            config,
            valid_action_mask=valid_mask[:, :, :1],
        )
    with pytest.raises(ValueError, match="stochastic_step"):
        flow_sde.sample_flow_sde(lambda state, time: state, initial_noise, config, stochastic_step=2)
    with pytest.raises(ValueError, match="returned shape"):
        flow_sde.sample_flow_sde(
            lambda state, time: state[..., :1],
            initial_noise,
            config,
            stochastic_step=0,
        )
    with pytest.raises(ValueError, match="NaN or Inf"):
        flow_sde.sample_flow_sde(
            lambda state, time: torch.full_like(state, float("nan")),
            initial_noise,
            config,
            stochastic_step=0,
        )
