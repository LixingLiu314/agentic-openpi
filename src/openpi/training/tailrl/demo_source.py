"""Episode-balanced, padding-aware sampling from the original SFT demos.

LeRobot exposes ``action_is_pad`` before OpenPI's repack transform, but the
standard transformed batch intentionally drops that bookkeeping field.  The
TailRL demo source captures it first and constructs an explicit ``[B,H,A]``
mask, so neither episode-end time padding nor the ALOHA 14-to-32 dimension
padding contributes to the flow-matching loss.

Sampling chooses an episode uniformly and then a frame uniformly within that
episode.  Long demonstrations therefore do not receive more total probability
mass merely because they contain more frames.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import copy
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
import random
from typing import Any, Protocol

import numpy as np
import torch
import tree

from openpi.models import model as _model


class RandRange(Protocol):
    def randrange(self, stop: int, /) -> int: ...


class IndexedDataset(Protocol):
    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> Mapping[str, Any]: ...


Transform = Callable[[dict[str, Any]], dict[str, Any]]


@dataclass(frozen=True)
class EpisodeRange:
    episode_index: int
    start: int
    stop: int

    def __post_init__(self) -> None:
        for name in ("episode_index", "start", "stop"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
        if self.episode_index < 0:
            raise ValueError("episode_index must be non-negative")
        if self.start < 0 or self.stop <= self.start:
            raise ValueError("episode ranges must be non-empty and non-negative")


@dataclass(frozen=True)
class DemoSampleLocation:
    episode_index: int
    dataset_index: int


@dataclass(frozen=True)
class DemoBatch:
    """One independently normalized demo source batch."""

    observation: _model.Observation[torch.Tensor]
    actions: torch.Tensor
    valid_action_mask: torch.Tensor
    locations: tuple[DemoSampleLocation, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.actions, torch.Tensor) or self.actions.ndim != 3:
            raise ValueError("actions must have shape [batch, horizon, action_dim]")
        if (
            not isinstance(self.valid_action_mask, torch.Tensor)
            or self.valid_action_mask.dtype != torch.bool
            or self.valid_action_mask.shape != self.actions.shape
        ):
            raise ValueError("valid_action_mask must be boolean and match actions")
        if len(self.locations) != self.actions.shape[0]:
            raise ValueError("locations must match the batch size")
        if not self.valid_action_mask.flatten(start_dim=1).any(dim=1).all():
            raise ValueError("every demo sample must contain a valid action target")


def episode_ranges_from_indices(
    starts: Sequence[int] | torch.Tensor | np.ndarray,
    stops: Sequence[int] | torch.Tensor | np.ndarray,
) -> tuple[EpisodeRange, ...]:
    """Validate LeRobot's half-open ``episode_data_index`` arrays."""

    start_values = _integer_list(starts, "episode starts")
    stop_values = _integer_list(stops, "episode stops")
    if len(start_values) != len(stop_values) or not start_values:
        raise ValueError("episode starts/stops must be non-empty and have equal length")
    ranges = tuple(
        EpisodeRange(episode_index=index, start=start, stop=stop)
        for index, (start, stop) in enumerate(zip(start_values, stop_values, strict=True))
    )
    for previous, current in pairwise(ranges):
        if previous.stop != current.start:
            raise ValueError("episode ranges must be contiguous and non-overlapping")
    return ranges


def sample_demo_location(ranges: Sequence[EpisodeRange], *, rng: RandRange) -> DemoSampleLocation:
    """Choose episode, then frame, with independent uniform draws."""

    episode_ranges = tuple(ranges)
    if not episode_ranges:
        raise ValueError("demo episode pool is empty")
    episode_offset = _draw_index(rng, len(episode_ranges), "episode")
    selected = episode_ranges[episode_offset]
    frame_offset = _draw_index(rng, selected.stop - selected.start, "frame")
    return DemoSampleLocation(
        episode_index=selected.episode_index,
        dataset_index=selected.start + frame_offset,
    )


def build_demo_action_mask(
    action_is_pad: torch.Tensor | np.ndarray | Sequence[bool],
    *,
    network_action_dim: int,
    robot_action_dim: int,
) -> torch.Tensor:
    """Combine the explicit LeRobot time mask and real action dimensions."""

    if isinstance(network_action_dim, bool) or not isinstance(network_action_dim, int) or network_action_dim <= 0:
        raise ValueError("network_action_dim must be a positive integer")
    if isinstance(robot_action_dim, bool) or not isinstance(robot_action_dim, int) or robot_action_dim <= 0:
        raise ValueError("robot_action_dim must be a positive integer")
    if robot_action_dim > network_action_dim:
        raise ValueError("robot_action_dim cannot exceed network_action_dim")
    pad = torch.as_tensor(action_is_pad)
    if pad.dtype != torch.bool or pad.ndim not in (1, 2):
        raise ValueError("action_is_pad must be boolean with shape [H] or [B,H]")
    if pad.shape[-1] < 1:
        raise ValueError("action_is_pad horizon cannot be empty")
    valid_time = ~pad
    valid_dimensions = torch.arange(network_action_dim, device=pad.device) < robot_action_dim
    mask = valid_time[..., None] & valid_dimensions
    flattened = mask.reshape((-1, mask.shape[-2] * mask.shape[-1])) if mask.ndim == 3 else mask.reshape(1, -1)
    if not flattened.any(dim=1).all():
        raise ValueError("a demo sample cannot be entirely padded")
    return mask


class BalancedDemoBatchSource:
    """Callable independent demo sampler for one TailRL optimizer round."""

    def __init__(
        self,
        dataset: IndexedDataset,
        episode_ranges: Sequence[EpisodeRange],
        transform: Transform,
        *,
        batch_size: int,
        network_action_dim: int,
        robot_action_dim: int,
        rng: RandRange | None = None,
    ) -> None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if not callable(transform):
            raise TypeError("transform must be callable")
        self._dataset = dataset
        self._ranges = tuple(episode_ranges)
        if not self._ranges:
            raise ValueError("demo episode ranges cannot be empty")
        if self._ranges[-1].stop > len(dataset):
            raise ValueError("episode ranges exceed the demo dataset length")
        self._transform = transform
        self._batch_size = batch_size
        self._network_action_dim = network_action_dim
        self._robot_action_dim = robot_action_dim
        self._rng = random.Random() if rng is None else rng

    @property
    def episode_count(self) -> int:
        return len(self._ranges)

    @property
    def batch_size(self) -> int:
        return self._batch_size

    def sample(self, *, device: torch.device | str = "cpu") -> DemoBatch:
        transformed_items: list[dict[str, Any]] = []
        padding: list[np.ndarray] = []
        locations: list[DemoSampleLocation] = []
        for _ in range(self._batch_size):
            location = sample_demo_location(self._ranges, rng=self._rng)
            raw = dict(self._dataset[location.dataset_index])
            if "action_is_pad" not in raw:
                raise KeyError("raw LeRobot demo sample is missing action_is_pad before repack")
            action_is_pad = np.asarray(raw["action_is_pad"])
            if action_is_pad.dtype != np.bool_ or action_is_pad.ndim != 1:
                raise ValueError("raw action_is_pad must be a rank-1 boolean array")
            transformed = self._transform(copy.deepcopy(raw))
            if "actions" not in transformed:
                raise ValueError("demo transform removed the actions target")
            transformed_items.append(transformed)
            padding.append(action_is_pad.copy())
            locations.append(location)

        batch = tree.map_structure(
            lambda *values: torch.as_tensor(np.stack([np.asarray(value) for value in values], axis=0), device=device),
            *transformed_items,
        )
        actions = batch.pop("actions")
        if not isinstance(actions, torch.Tensor) or actions.ndim != 3:
            raise ValueError("transformed demo actions must have shape [B,H,A]")
        if actions.shape[-1] != self._network_action_dim:
            raise ValueError(f"transformed action dim is {actions.shape[-1]}, expected {self._network_action_dim}")
        pad_batch = torch.as_tensor(np.stack(padding), dtype=torch.bool, device=device)
        if pad_batch.shape != actions.shape[:2]:
            raise ValueError("action_is_pad does not match the transformed action horizon")
        mask = build_demo_action_mask(
            pad_batch,
            network_action_dim=self._network_action_dim,
            robot_action_dim=self._robot_action_dim,
        )
        return DemoBatch(
            observation=_model.Observation.from_dict(batch),
            actions=actions,
            valid_action_mask=mask,
            locations=tuple(locations),
        )


def create_lerobot_demo_source(
    train_config: Any,
    *,
    parent_sft_checkpoint: str | Path,
    batch_size: int,
    network_action_dim: int,
    robot_action_dim: int,
    expected_episodes: int,
    seed: int,
) -> BalancedDemoBatchSource:
    """Build the production source while reusing the existing OpenPI pipeline.

    Normalization statistics are loaded from the exact parent SFT checkpoint,
    not from a base-model fallback or a newly computed dataset statistic.
    Imports are local so the pure sampler tests do not require LeRobot/JAX.
    """

    from openpi import transforms as _transforms
    from openpi.training import checkpoints as _checkpoints
    from openpi.training import data_loader as _data_loader

    checkpoint = Path(parent_sft_checkpoint).expanduser().resolve(strict=True)
    weights = checkpoint / "model.safetensors"
    if not weights.is_file():
        raise FileNotFoundError(f"parent SFT model is missing: {weights}")
    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    if data_config.asset_id is None:
        raise ValueError("the demo data config requires an asset_id")
    norm_stats = _checkpoints.load_norm_stats(checkpoint / "assets", data_config.asset_id)
    dataset = _data_loader.create_torch_dataset(
        data_config,
        train_config.model.action_horizon,
        train_config.model,
    )
    episode_index = _find_episode_data_index(dataset)
    ranges = episode_ranges_from_indices(episode_index["from"], episode_index["to"])
    if len(ranges) != expected_episodes:
        raise ValueError(f"expected {expected_episodes} demo episodes, found {len(ranges)}")
    transform = _transforms.compose(
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ]
    )
    return BalancedDemoBatchSource(
        dataset,
        ranges,
        transform,
        batch_size=batch_size,
        network_action_dim=network_action_dim,
        robot_action_dim=robot_action_dim,
        rng=random.Random(seed),
    )


def _find_episode_data_index(dataset: Any) -> Mapping[str, Any]:
    seen: set[int] = set()
    current = dataset
    while id(current) not in seen:
        seen.add(id(current))
        value = getattr(current, "episode_data_index", None)
        if isinstance(value, Mapping) and "from" in value and "to" in value:
            return value
        current = getattr(current, "_dataset", None)
        if current is None:
            break
    raise ValueError("could not locate LeRobot episode_data_index through dataset wrappers")


def _integer_list(values: Sequence[int] | torch.Tensor | np.ndarray, name: str) -> list[int]:
    array = np.asarray(values)
    if array.ndim != 1 or not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} must be a rank-1 integer array")
    return [int(value) for value in array.tolist()]


def _draw_index(rng: RandRange, stop: int, label: str) -> int:
    value = rng.randrange(stop)
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < stop:
        raise ValueError(f"rng returned invalid {label} index {value!r} for stop={stop}")
    return value


__all__ = [
    "BalancedDemoBatchSource",
    "DemoBatch",
    "DemoSampleLocation",
    "EpisodeRange",
    "build_demo_action_mask",
    "create_lerobot_demo_source",
    "episode_ranges_from_indices",
    "sample_demo_location",
]
