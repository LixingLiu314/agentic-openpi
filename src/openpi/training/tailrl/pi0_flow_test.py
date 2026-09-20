import math
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from openpi.training.tailrl import flow_sde
from openpi.training.tailrl import pi0_flow


class _FakeJointModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.pi05 = True
        self.config = SimpleNamespace(action_horizon=3, action_dim=4)
        self.velocity_scale = nn.Parameter(torch.tensor(0.2, dtype=torch.float64))
        language_model = SimpleNamespace(config=SimpleNamespace(_attn_implementation="sdpa"))
        paligemma = SimpleNamespace(language_model=language_model)
        self.paligemma_with_expert = SimpleNamespace(
            paligemma=paligemma,
            forward=self._prefix_forward,
        )
        self.preprocessing_modes: list[bool] = []

    def sample_noise(self, shape: tuple[int, ...], device: torch.device | str) -> torch.Tensor:
        element_count = math.prod(shape)
        return torch.linspace(-1.0, 1.0, element_count, dtype=torch.float64, device=device).reshape(shape)

    def _preprocess_observation(self, observation: Any, *, train: bool):
        self.preprocessing_modes.append(train)
        batch_size = observation.state.shape[0]
        language_tokens = torch.zeros(batch_size, 1, dtype=torch.long)
        language_masks = torch.ones(batch_size, 1, dtype=torch.bool)
        return [], [], language_tokens, language_masks, observation.state

    def embed_prefix(self, images, image_masks, language_tokens, language_masks):
        del images, image_masks, language_masks
        batch_size = language_tokens.shape[0]
        embeddings = torch.zeros(batch_size, 2, 3, dtype=torch.float64)
        padding = torch.ones(batch_size, 2, dtype=torch.bool)
        attention = torch.zeros(batch_size, 2, dtype=torch.bool)
        return embeddings, padding, attention

    @staticmethod
    def make_att_2d_masks(padding: torch.Tensor, attention: torch.Tensor) -> torch.Tensor:
        del attention
        return padding[:, None, :] & padding[:, :, None]

    @staticmethod
    def _prepare_attention_masks_4d(attention: torch.Tensor) -> torch.Tensor:
        return attention[:, None, :, :]

    @staticmethod
    def _prefix_forward(**kwargs):
        assert kwargs["use_cache"] is True
        return [None, None], {"detached_prefix": kwargs["inputs_embeds"][0].detach()}

    def denoise_step(
        self,
        state: torch.Tensor,
        prefix_pad_masks: torch.Tensor,
        past_key_values: Any,
        latent: torch.Tensor,
        time: torch.Tensor,
    ) -> torch.Tensor:
        assert past_key_values["detached_prefix"].requires_grad is False
        assert prefix_pad_masks.shape[0] == latent.shape[0]
        condition = state.mean(dim=1)[:, None, None]
        return self.velocity_scale * latent + 0.1 * time[:, None, None] + condition


def _observation() -> SimpleNamespace:
    return SimpleNamespace(
        state=torch.tensor(
            [
                [0.1, -0.2, 0.3, -0.4],
                [-0.3, 0.2, -0.1, 0.4],
            ],
            dtype=torch.float64,
        )
    )


def test_executable_mask_distinguishes_network_chunk_and_real_action_dimensions() -> None:
    mask = pi0_flow.build_executable_action_mask(
        batch_size=2,
        network_action_horizon=5,
        network_action_dim=6,
        executed_steps=[3, 1],
        executed_action_dim=4,
        device="cpu",
    )

    assert mask.shape == (2, 5, 6)
    assert mask[0].sum().item() == 12
    assert mask[1].sum().item() == 4
    assert mask[0, :3, :4].all()
    assert not mask[0, 3:].any()
    assert not mask[:, :, 4:].any()


def test_pi05_sampling_and_recompute_use_identical_inference_preprocessing_and_have_gradient() -> None:
    model = _FakeJointModel()
    observation = _observation()
    mask = pi0_flow.build_executable_action_mask(
        batch_size=2,
        network_action_horizon=3,
        network_action_dim=4,
        executed_steps=2,
        executed_action_dim=3,
        device="cpu",
    )
    config = flow_sde.FlowSDEConfig(
        num_steps=3,
        noise_level=0.35,
        step_sampling="per_sample_uniform",
    )

    sampled = pi0_flow.sample_pi0_flow_sde(
        model,
        "cpu",
        observation,
        config,
        valid_action_mask=mask,
        stochastic_step=torch.tensor([0, 1]),
        generator=torch.Generator().manual_seed(17),
    )
    recomputed = pi0_flow.recompute_pi0_flow_sde_logprob(model, observation, sampled.transition)

    torch.testing.assert_close(recomputed, sampled.transition.old_logprob, rtol=1e-12, atol=1e-12)
    assert model.preprocessing_modes == [False, False]
    loss = -(torch.tensor([1.0, -0.5], dtype=torch.float64) * recomputed).mean()
    loss.backward()
    assert model.velocity_scale.grad is not None
    assert torch.isfinite(model.velocity_scale.grad)
    assert model.velocity_scale.grad.abs() > 0


def test_actual_takeover_prefix_can_only_restrict_sampled_policy_score() -> None:
    model = _FakeJointModel()
    observation = _observation()
    maximum_mask = pi0_flow.build_executable_action_mask(
        batch_size=2,
        network_action_horizon=3,
        network_action_dim=4,
        executed_steps=3,
        executed_action_dim=4,
        device="cpu",
    )
    sample = pi0_flow.sample_pi0_flow_sde(
        model,
        "cpu",
        observation,
        flow_sde.FlowSDEConfig(num_steps=2, noise_level=0.2),
        valid_action_mask=maximum_mask,
        stochastic_step=0,
        generator=torch.Generator().manual_seed(3),
    )
    actual_mask = pi0_flow.build_executable_action_mask(
        batch_size=2,
        network_action_horizon=3,
        network_action_dim=4,
        executed_steps=[1, 2],
        executed_action_dim=2,
        device="cpu",
    )

    restricted = flow_sde.restrict_transition_to_executed_actions(sample.transition, actual_mask)
    score = pi0_flow.recompute_pi0_flow_sde_logprob(model, observation, restricted)

    torch.testing.assert_close(score, restricted.old_logprob, rtol=1e-12, atol=1e-12)
    assert restricted.valid_action_mask.sum(dim=(1, 2)).tolist() == [2, 4]


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"executed_steps": 0, "executed_action_dim": 2}, ValueError, "outside"),
        ({"executed_steps": 4, "executed_action_dim": 2}, ValueError, "outside"),
        ({"executed_steps": [1], "executed_action_dim": 2}, ValueError, "length"),
        ({"executed_steps": 1, "executed_action_dim": 5}, ValueError, "exceeds"),
    ],
)
def test_invalid_execution_mask_configuration_fails(kwargs, error, match) -> None:
    with pytest.raises(error, match=match):
        pi0_flow.build_executable_action_mask(
            batch_size=2,
            network_action_horizon=3,
            network_action_dim=4,
            device="cpu",
            **kwargs,
        )


def test_adapter_rejects_wrong_policy_variant_mask_and_transition_shape() -> None:
    model = _FakeJointModel()
    observation = _observation()
    config = flow_sde.FlowSDEConfig(num_steps=2, noise_level=0.2)
    valid_mask = torch.ones(2, 3, 4, dtype=torch.bool)

    model.pi05 = False
    with pytest.raises(ValueError, match="π0.5"):
        pi0_flow.sample_pi0_flow_sde(model, "cpu", observation, config, valid_action_mask=valid_mask)
    model.pi05 = True
    with pytest.raises(ValueError, match="shape"):
        pi0_flow.sample_pi0_flow_sde(
            model,
            "cpu",
            observation,
            config,
            valid_action_mask=valid_mask[:, :, :2],
        )

    one_observation = SimpleNamespace(state=observation.state[:1])
    one_mask = valid_mask[:1]
    one_sample = pi0_flow.sample_pi0_flow_sde(
        model,
        "cpu",
        one_observation,
        config,
        valid_action_mask=one_mask,
        stochastic_step=0,
        generator=torch.Generator().manual_seed(8),
    )
    with pytest.raises(ValueError, match="does not match"):
        pi0_flow.recompute_pi0_flow_sde_logprob(model, observation, one_sample.transition)
