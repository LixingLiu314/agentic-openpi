import json
import pathlib
from types import SimpleNamespace
from typing import Any

import numpy as np
from openpi_client import msgpack_numpy
import pytest
import torch
from torch import nn

from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.training.tailrl import flow_sde
from openpi.training.tailrl import flow_sde_codec
from openpi.training.tailrl import schema


class _TinyPi05(nn.Module):
    """Tiny interface-compatible model; no transformers or checkpoint needed."""

    def __init__(self) -> None:
        super().__init__()
        self.pi05 = True
        self.config = SimpleNamespace(
            action_horizon=_policy.TAILRL_NETWORK_ACTION_HORIZON,
            action_dim=_policy.TAILRL_NETWORK_ACTION_DIM,
        )
        self.velocity_scale = nn.Parameter(torch.tensor(0.05))
        language_model = SimpleNamespace(config=SimpleNamespace(_attn_implementation="sdpa"))
        paligemma = SimpleNamespace(language_model=language_model)
        self.paligemma_with_expert = SimpleNamespace(
            paligemma=paligemma,
            forward=self._prefix_forward,
        )
        self.sample_actions_calls: list[dict[str, Any]] = []

    def sample_actions(self, device, observation, **kwargs) -> torch.Tensor:
        self.sample_actions_calls.append({"device": device, "kwargs": kwargs})
        return torch.full(
            (
                observation.state.shape[0],
                self.config.action_horizon,
                self.config.action_dim,
            ),
            2.0,
            device=device,
        )

    @staticmethod
    def sample_noise(shape: tuple[int, ...], device: torch.device | str) -> torch.Tensor:
        return torch.linspace(-1.0, 1.0, int(np.prod(shape)), device=device).reshape(shape)

    @staticmethod
    def _preprocess_observation(observation, *, train: bool):
        assert train is False
        batch_size = observation.state.shape[0]
        tokens = torch.zeros(batch_size, 1, dtype=torch.long, device=observation.state.device)
        masks = torch.ones(batch_size, 1, dtype=torch.bool, device=observation.state.device)
        return [], [], tokens, masks, observation.state

    @staticmethod
    def embed_prefix(images, image_masks, language_tokens, language_masks):
        del images, image_masks, language_masks
        batch_size = language_tokens.shape[0]
        device = language_tokens.device
        embeddings = torch.zeros(batch_size, 2, 3, device=device)
        padding = torch.ones(batch_size, 2, dtype=torch.bool, device=device)
        attention = torch.zeros(batch_size, 2, dtype=torch.bool, device=device)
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
        return [None, None], {"prefix": kwargs["inputs_embeds"][0].detach()}

    def denoise_step(
        self,
        state: torch.Tensor,
        prefix_pad_masks: torch.Tensor,
        past_key_values: Any,
        latent: torch.Tensor,
        time: torch.Tensor,
    ) -> torch.Tensor:
        assert prefix_pad_masks.shape[0] == latent.shape[0]
        assert past_key_values["prefix"].requires_grad is False
        condition = state.mean(dim=1)[:, None, None]
        return self.velocity_scale * latent + condition + 0.01 * time[:, None, None]


class _VisibleOutputTransform:
    """Mutates state/adds a field so TailRL isolation is directly observable."""

    def __call__(self, data: dict) -> dict:
        data["state"] = np.full_like(data["state"], 999.0)
        data["actions"] = data["actions"][..., : _policy.TAILRL_REAL_ACTION_DIM] + 10.0
        data["transform_extra"] = "default-path-visible"
        return data


def _observation() -> dict:
    return {
        "image": {},
        "image_mask": {},
        "state": np.arange(_policy.TAILRL_NETWORK_ACTION_DIM, dtype=np.float32),
        "observation_timestamp": np.asarray(42.25),
    }


def _tailrl_config() -> _policy.TailRLInferenceConfig:
    return _policy.TailRLInferenceConfig(
        flow_sde_config=flow_sde.FlowSDEConfig(num_steps=2, noise_level=0.2),
        policy_version="sft50-step2500",
        preprocessing_version="pi05-pytorch-inference-v1",
        action_normalization_id="building-block-norm-v1",
        observation_timestamp_key="observation_timestamp",
    )


def test_default_policy_keeps_existing_ode_and_output_transform_behavior() -> None:
    model = _TinyPi05()
    policy = _policy.Policy(
        model,
        output_transforms=[_VisibleOutputTransform()],
        sample_kwargs={"num_steps": 7},
        is_pytorch=True,
        pytorch_device="cpu",
    )

    result = policy.infer(_observation())

    assert len(model.sample_actions_calls) == 1
    assert model.sample_actions_calls[0]["kwargs"] == {"num_steps": 7}
    assert result["actions"].shape == (50, 14)
    np.testing.assert_array_equal(result["actions"], np.full((50, 14), 12.0))
    np.testing.assert_array_equal(result["state"], np.full(32, 999.0))
    assert result["transform_extra"] == "default-path-visible"
    assert _policy.TAILRL_RESPONSE_KEY not in result
    assert set(result["policy_timing"]) == {"infer_ms"}


def test_tailrl_policy_emits_roundtrippable_full_trace_and_transforms_only_actions() -> None:
    model = _TinyPi05()
    policy = _policy.Policy(
        model,
        output_transforms=[_VisibleOutputTransform()],
        is_pytorch=True,
        pytorch_device="cpu",
        tailrl_inference_config=_tailrl_config(),
    )

    assert policy.metadata == {
        "tailrl_enabled": True,
        "tailrl_backend": "flow_sde",
        "policy_version": "sft50-step2500",
        "preprocessing_version": "pi05-pytorch-inference-v1",
        "action_normalization_id": "building-block-norm-v1",
        "sampler_version": flow_sde_codec.FLOW_SDE_SAMPLER_VERSION,
        "tailrl_network_action_horizon": 50,
        "tailrl_network_action_dim": 32,
        "tailrl_max_executed_action_horizon": 25,
        "tailrl_robot_action_dim": 14,
    }
    result = policy.infer(_observation())

    assert model.sample_actions_calls == []
    assert result["actions"].shape == (50, 14)
    np.testing.assert_array_equal(result["state"], np.arange(32, dtype=np.float32))
    assert "transform_extra" not in result
    metadata = result[_policy.TAILRL_RESPONSE_KEY]
    assert metadata["backend"] == "flow_sde"
    assert metadata["policy_version"] == "sft50-step2500"
    assert metadata["observation_timestamp"] == 42.25
    assert metadata["network_action_shape"] == [50, 32]
    assert metadata["maximum_executed_action_shape"] == [25, 14]
    assert metadata["decision_id"].endswith("decision-00000000")

    # The wire trace remains in normalized 50 x 32 model coordinates and is
    # not cropped/offset by the robot action output transform.
    wire = json.loads(json.dumps(metadata["flow_sde_trace"], allow_nan=False))
    trace = schema.FlowSDETrace.from_dict(wire)
    assert len(trace.predicted_action_chunk) == 50
    assert len(trace.predicted_action_chunk[0]) == 32
    record = flow_sde_codec.trace_to_transition_record(trace)
    assert record.chain_states.shape == (1, 3, 50, 32)
    assert record.valid_action_mask.sum().item() == 25 * 14
    assert record.valid_action_mask[0, :25, :14].all()
    assert not record.valid_action_mask[0, 25:].any()
    assert not record.valid_action_mask[0, :, 14:].any()

    packed = msgpack_numpy.Packer().pack(result)
    unpacked = msgpack_numpy.unpackb(packed)
    assert unpacked[_policy.TAILRL_RESPONSE_KEY]["flow_sde_trace"] == wire


def test_tailrl_requires_expected_pi05_shape_and_disallows_ode_sample_kwargs() -> None:
    wrong_model = _TinyPi05()
    wrong_model.config.action_horizon = 49
    with pytest.raises(ValueError, match="network action shape"):
        _policy.Policy(
            wrong_model,
            is_pytorch=True,
            pytorch_device="cpu",
            tailrl_inference_config=_tailrl_config(),
        )

    with pytest.raises(ValueError, match="sample_kwargs"):
        _policy.Policy(
            _TinyPi05(),
            sample_kwargs={"num_steps": 2},
            is_pytorch=True,
            pytorch_device="cpu",
            tailrl_inference_config=_tailrl_config(),
        )


def test_tailrl_missing_sft_checkpoint_fails_before_any_base_fallback(tmp_path: pathlib.Path) -> None:
    train_config = SimpleNamespace(model=SimpleNamespace(pi05=True))
    missing = tmp_path / "missing-sft-checkpoint"

    with pytest.raises(FileNotFoundError, match="refusing to fall back to base weights"):
        _policy_config.create_trained_policy(
            train_config,
            missing,
            tailrl_inference_config=_tailrl_config(),
        )
