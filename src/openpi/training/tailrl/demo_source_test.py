from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
import torch

from openpi.training.tailrl.demo_source import BalancedDemoBatchSource
from openpi.training.tailrl.demo_source import EpisodeRange
from openpi.training.tailrl.demo_source import build_demo_action_mask
from openpi.training.tailrl.demo_source import episode_ranges_from_indices
from openpi.training.tailrl.demo_source import sample_demo_location


class _SequenceRng:
    def __init__(self, values: list[int]) -> None:
        self.values = iter(values)

    def randrange(self, stop: int, /) -> int:
        value = next(self.values)
        assert value < stop
        return value


class _Dataset:
    def __init__(self) -> None:
        self.items = []
        for index in range(6):
            self.items.append(
                {
                    "state": np.array([index, index + 0.5], dtype=np.float32),
                    "image": {"camera": np.full((2, 2, 3), index, dtype=np.uint8)},
                    "image_mask": {"camera": np.ones((), dtype=np.bool_)},
                    "tokenized_prompt": np.array([1, 2], dtype=np.int32),
                    "tokenized_prompt_mask": np.array([True, True]),
                    "actions": np.full((3, 2), index, dtype=np.float32),
                    "action_is_pad": np.array([False, index % 2 == 0, True]),
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        return self.items[index]


def _pad_actions(item):
    result = dict(item)
    actions = np.asarray(result["actions"])
    result["actions"] = np.pad(actions, ((0, 0), (0, 2)))
    result.pop("action_is_pad", None)  # Matches the real repack behavior.
    return result


def test_episode_then_frame_sampling_is_not_frame_weighted() -> None:
    ranges = (EpisodeRange(0, 0, 1), EpisodeRange(1, 1, 10))
    # Every pair is (episode draw, frame draw).  Both episodes are selected
    # exactly twice despite their 1:9 frame-count imbalance.
    rng = _SequenceRng([0, 0, 1, 8, 0, 0, 1, 0])
    locations = [sample_demo_location(ranges, rng=rng) for _ in range(4)]

    assert Counter(item.episode_index for item in locations) == {0: 2, 1: 2}
    assert [item.dataset_index for item in locations] == [0, 9, 0, 1]


def test_episode_ranges_require_contiguous_half_open_indices() -> None:
    assert episode_ranges_from_indices([0, 2], [2, 5]) == (
        EpisodeRange(0, 0, 2),
        EpisodeRange(1, 2, 5),
    )
    with pytest.raises(ValueError, match="contiguous"):
        episode_ranges_from_indices([0, 3], [2, 5])
    with pytest.raises(ValueError, match="equal length"):
        episode_ranges_from_indices([0], [1, 2])


def test_action_mask_combines_time_padding_and_real_dimensions() -> None:
    mask = build_demo_action_mask(
        torch.tensor([[False, True, False], [False, False, True]]),
        network_action_dim=4,
        robot_action_dim=2,
    )

    assert mask.shape == (2, 3, 4)
    assert mask[0].tolist() == [
        [True, True, False, False],
        [False, False, False, False],
        [True, True, False, False],
    ]
    with pytest.raises(ValueError, match="entirely padded"):
        build_demo_action_mask(
            torch.ones(3, dtype=torch.bool),
            network_action_dim=4,
            robot_action_dim=2,
        )


def test_batch_source_keeps_pad_mask_before_transform_discards_it() -> None:
    source = BalancedDemoBatchSource(
        _Dataset(),
        (EpisodeRange(0, 0, 2), EpisodeRange(1, 2, 6)),
        _pad_actions,
        batch_size=2,
        network_action_dim=4,
        robot_action_dim=2,
        rng=_SequenceRng([0, 0, 1, 3]),
    )

    batch = source.sample()

    assert batch.actions.shape == (2, 3, 4)
    assert batch.observation.state.shape == (2, 2)
    assert batch.observation.images["camera"].shape == (2, 3, 2, 2)
    assert batch.locations[0].dataset_index == 0
    assert batch.locations[1].dataset_index == 5
    # Item zero pads the middle and final timesteps; item five only the final.
    assert batch.valid_action_mask.sum(dim=(1, 2)).tolist() == [2, 4]
    assert not batch.valid_action_mask[..., 2:].any()


def test_batch_source_samples_episode_then_frame_for_each_item() -> None:
    source = BalancedDemoBatchSource(
        _Dataset(),
        (EpisodeRange(0, 0, 1), EpisodeRange(1, 1, 6)),
        _pad_actions,
        batch_size=20,
        network_action_dim=4,
        robot_action_dim=2,
        rng=_SequenceRng([value for _ in range(10) for value in (0, 0, 1, 0)]),
    )

    batch = source.sample()
    counts = Counter(location.episode_index for location in batch.locations)
    assert counts == {0: 10, 1: 10}


def test_batch_source_rejects_missing_pad_evidence() -> None:
    dataset = _Dataset()
    del dataset.items[0]["action_is_pad"]
    source = BalancedDemoBatchSource(
        dataset,
        (EpisodeRange(0, 0, 1),),
        _pad_actions,
        batch_size=1,
        network_action_dim=4,
        robot_action_dim=2,
        rng=_SequenceRng([0, 0]),
    )

    with pytest.raises(KeyError, match="before repack"):
        source.sample()
