from collections.abc import Callable, Sequence
import dataclasses
import logging
import math
import pathlib
import threading
import time
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
import torch
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils
from openpi.training.tailrl import flow_sde as _flow_sde
from openpi.training.tailrl import flow_sde_codec as _flow_sde_codec
from openpi.training.tailrl import pi0_flow as _pi0_flow

BasePolicy: TypeAlias = _base_policy.BasePolicy

TAILRL_RESPONSE_KEY = "tailrl"
TAILRL_NETWORK_ACTION_HORIZON = 50
TAILRL_NETWORK_ACTION_DIM = 32
TAILRL_MAX_EXECUTED_ACTION_HORIZON = 25
TAILRL_REAL_ACTION_DIM = 14


@dataclasses.dataclass(frozen=True, kw_only=True)
class TailRLInferenceConfig:
    """Explicit opt-in configuration for π0.5 PyTorch Flow-SDE rollout inference.

    The first version intentionally fixes the probability-bearing network
    coordinates to ``50 x 32`` and the real ALOHA action width to 14.  A policy
    decision may expose at most the first 25 actions for execution; takeover
    code can later shrink the persisted mask to the actually executed prefix.
    """

    flow_sde_config: _flow_sde.FlowSDEConfig
    policy_version: str
    preprocessing_version: str
    action_normalization_id: str
    executed_action_horizon: int = TAILRL_MAX_EXECUTED_ACTION_HORIZON
    sampler_version: str = _flow_sde_codec.FLOW_SDE_SAMPLER_VERSION
    decision_id_prefix: str = "tailrl"
    observation_timestamp_key: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.flow_sde_config, _flow_sde.FlowSDEConfig):
            raise TypeError("flow_sde_config must be a FlowSDEConfig")
        if self.flow_sde_config.logprob_reduction == "none":
            raise ValueError("TailRL serving requires a scalar Flow-SDE log-probability reduction")
        for name in (
            "policy_version",
            "preprocessing_version",
            "action_normalization_id",
            "sampler_version",
            "decision_id_prefix",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if (
            isinstance(self.executed_action_horizon, bool)
            or not isinstance(self.executed_action_horizon, int)
            or not 1 <= self.executed_action_horizon <= TAILRL_MAX_EXECUTED_ACTION_HORIZON
        ):
            raise ValueError(f"executed_action_horizon must be an integer in [1, {TAILRL_MAX_EXECUTED_ACTION_HORIZON}]")
        if self.observation_timestamp_key is not None and (
            not isinstance(self.observation_timestamp_key, str) or not self.observation_timestamp_key.strip()
        ):
            raise ValueError("observation_timestamp_key must be a non-empty string or None")


class Policy(BasePolicy):
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
        is_pytorch: bool = False,
        tailrl_inference_config: TailRLInferenceConfig | None = None,
        clock: Callable[[], float] = time.time,
    ):
        """Initialize the Policy.

        Args:
            model: The model to use for action sampling.
            rng: Random number generator key for JAX models. Ignored for PyTorch models.
            transforms: Input data transformations to apply before inference.
            output_transforms: Output data transformations to apply after inference.
            sample_kwargs: Additional keyword arguments to pass to model.sample_actions.
            metadata: Additional metadata to store with the policy.
            pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda:0").
                          Only relevant when is_pytorch=True.
            is_pytorch: Whether the model is a PyTorch model. If False, assumes JAX model.
            tailrl_inference_config: Enables the π0.5 Flow-SDE rollout path when
                explicitly provided. ``None`` retains the existing ODE sampler.
            clock: Wall-clock source for TailRL observation receipt timestamps.
        """
        self._model = model
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        self._is_pytorch_model = is_pytorch
        self._pytorch_device = pytorch_device
        self._tailrl_inference_config = tailrl_inference_config
        self._clock = clock
        self._decision_counter = 0
        self._decision_lock = threading.Lock()

        if not callable(clock):
            raise TypeError("clock must be callable")
        if tailrl_inference_config is not None:
            self._validate_tailrl_model(model, is_pytorch=is_pytorch)
            if self._sample_kwargs:
                raise ValueError(
                    "sample_kwargs are not used by TailRL Flow-SDE inference; configure FlowSDEConfig explicitly"
                )
            self._metadata = {
                **self._metadata,
                "tailrl_enabled": True,
                "tailrl_backend": "flow_sde",
                "policy_version": tailrl_inference_config.policy_version,
                "preprocessing_version": tailrl_inference_config.preprocessing_version,
                "action_normalization_id": tailrl_inference_config.action_normalization_id,
                "sampler_version": tailrl_inference_config.sampler_version,
                "tailrl_network_action_horizon": TAILRL_NETWORK_ACTION_HORIZON,
                "tailrl_network_action_dim": TAILRL_NETWORK_ACTION_DIM,
                "tailrl_max_executed_action_horizon": tailrl_inference_config.executed_action_horizon,
                "tailrl_robot_action_dim": TAILRL_REAL_ACTION_DIM,
            }

        if self._is_pytorch_model:
            self._model = self._model.to(pytorch_device)
            self._model.eval()
            self._sample_actions = model.sample_actions
        else:
            # JAX model setup
            self._sample_actions = nnx_utils.module_jit(model.sample_actions)
            self._rng = rng or jax.random.key(0)

    @override
    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:  # type: ignore[misc]
        observation_timestamp = self._tailrl_observation_timestamp(obs)
        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)
        inputs = self._input_transform(inputs)
        if not self._is_pytorch_model:
            # Make a batch and convert to jax.Array.
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
            self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
        else:
            # Convert inputs to PyTorch tensors and move to correct device
            inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
            sample_rng_or_pytorch_device = self._pytorch_device

        # Prepare kwargs for sample_actions
        sample_kwargs = dict(self._sample_kwargs)
        pytorch_noise: torch.Tensor | None = None
        if noise is not None:
            noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)

            if noise.ndim == 2:  # If noise is (action_horizon, action_dim), add batch dimension
                noise = noise[None, ...]  # Make it (1, action_horizon, action_dim)
            if self._tailrl_inference_config is None:
                sample_kwargs["noise"] = noise
            else:
                if not isinstance(noise, torch.Tensor):  # pragma: no cover - guarded by TailRL model validation
                    raise TypeError("TailRL Flow-SDE noise must be a PyTorch tensor")
                pytorch_noise = noise

        observation = _model.Observation.from_dict(inputs)
        start_time = time.monotonic()
        tailrl_sample: _flow_sde.FlowSDESample | None = None
        if self._tailrl_inference_config is None:
            actions = self._sample_actions(sample_rng_or_pytorch_device, observation, **sample_kwargs)
        else:
            valid_action_mask = _pi0_flow.build_executable_action_mask(
                batch_size=observation.state.shape[0],
                network_action_horizon=TAILRL_NETWORK_ACTION_HORIZON,
                network_action_dim=TAILRL_NETWORK_ACTION_DIM,
                executed_steps=self._tailrl_inference_config.executed_action_horizon,
                executed_action_dim=TAILRL_REAL_ACTION_DIM,
                device=observation.state.device,
            )
            tailrl_sample = _pi0_flow.sample_pi0_flow_sde(
                self._model,
                self._pytorch_device,
                observation,
                self._tailrl_inference_config.flow_sde_config,
                valid_action_mask=valid_action_mask,
                noise=pytorch_noise,
            )
            actions = tailrl_sample.actions
        outputs = {
            "state": inputs["state"],
            "actions": actions,
        }
        model_time = time.monotonic() - start_time
        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)

        if tailrl_sample is None:
            # Preserve the historical ODE/SFT policy path byte-for-byte.
            outputs = self._output_transform(outputs)
        else:
            # Existing action transforms may require state as context (for
            # example delta-to-absolute conversion).  They receive private
            # copies, and only their transformed action result is published;
            # state and probability-bearing trace metadata remain untouched.
            transform_inputs = jax.tree.map(lambda value: np.array(value, copy=True), outputs)
            transformed = self._output_transform(transform_inputs)
            if "actions" not in transformed:
                raise ValueError("output transforms removed the required actions field")
            outputs = {
                "state": outputs["state"],
                "actions": transformed["actions"],
            }
            outputs[TAILRL_RESPONSE_KEY] = self._tailrl_response_metadata(
                tailrl_sample,
                observation_timestamp=observation_timestamp,
            )
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        return outputs

    def _tailrl_observation_timestamp(self, obs: dict) -> float | None:
        config = self._tailrl_inference_config
        if config is None:
            return None
        if config.observation_timestamp_key is None:
            value = self._clock()
        else:
            if config.observation_timestamp_key not in obs:
                raise KeyError(f"TailRL observation is missing timestamp key {config.observation_timestamp_key!r}")
            timestamp_array = np.asarray(obs[config.observation_timestamp_key])
            if timestamp_array.size != 1:
                raise ValueError("TailRL observation timestamp must be scalar")
            value = timestamp_array.item()
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise TypeError("TailRL observation timestamp must be a finite non-negative real number")
        timestamp = float(value)
        if not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError("TailRL observation timestamp must be a finite non-negative real number")
        return timestamp

    def _tailrl_response_metadata(
        self,
        sample: _flow_sde.FlowSDESample,
        *,
        observation_timestamp: float | None,
    ) -> dict[str, Any]:
        config = self._tailrl_inference_config
        if config is None or observation_timestamp is None:  # pragma: no cover - internal invariant
            raise RuntimeError("TailRL metadata requested while TailRL inference is disabled")
        with self._decision_lock:
            decision_index = self._decision_counter
            self._decision_counter += 1
        decision_id = f"{config.decision_id_prefix}/{config.policy_version}/decision-{decision_index:08d}"
        trace = _flow_sde_codec.flow_sample_to_trace(
            sample,
            decision_id=decision_id,
            observation_timestamp=observation_timestamp,
            preprocessing_version=config.preprocessing_version,
            action_normalization_id=config.action_normalization_id,
            sampler_version=config.sampler_version,
        )
        return {
            "backend": "flow_sde",
            "decision_id": decision_id,
            "policy_version": config.policy_version,
            "preprocessing_version": config.preprocessing_version,
            "action_normalization_id": config.action_normalization_id,
            "sampler_version": config.sampler_version,
            "observation_timestamp": observation_timestamp,
            "network_action_shape": [TAILRL_NETWORK_ACTION_HORIZON, TAILRL_NETWORK_ACTION_DIM],
            "maximum_executed_action_shape": [config.executed_action_horizon, TAILRL_REAL_ACTION_DIM],
            "flow_sde_trace": trace.to_dict(),
        }

    @staticmethod
    def _validate_tailrl_model(model: Any, *, is_pytorch: bool) -> None:
        if not is_pytorch:
            raise ValueError("TailRL Flow-SDE inference requires an explicit PyTorch checkpoint")
        if not bool(getattr(model, "pi05", False)):
            raise ValueError("TailRL Flow-SDE inference currently supports π0.5 only")
        model_config = getattr(model, "config", None)
        shape = (
            getattr(model_config, "action_horizon", None),
            getattr(model_config, "action_dim", None),
        )
        expected = (TAILRL_NETWORK_ACTION_HORIZON, TAILRL_NETWORK_ACTION_DIM)
        if shape != expected:
            raise ValueError(f"TailRL π0.5 network action shape must be {expected}, got {shape}")

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results


__all__ = [
    "TAILRL_MAX_EXECUTED_ACTION_HORIZON",
    "TAILRL_NETWORK_ACTION_DIM",
    "TAILRL_NETWORK_ACTION_HORIZON",
    "TAILRL_REAL_ACTION_DIM",
    "TAILRL_RESPONSE_KEY",
    "BasePolicy",
    "Policy",
    "PolicyRecorder",
    "TailRLInferenceConfig",
]
