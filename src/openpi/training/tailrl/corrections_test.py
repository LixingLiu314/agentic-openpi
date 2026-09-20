from __future__ import annotations

from collections import Counter
import random

import pytest
import torch

from openpi.training.tailrl import corrections
from openpi.training.tailrl import schema


def _step(
    index: int,
    source: schema.ControlSource,
    *,
    action: list[float] | None = None,
    intervention_id: str | None = None,
    correction_valid: bool | None = False,
    exclusion_reason: str | None = None,
    ever_intervened: bool = False,
) -> schema.RolloutStep:
    is_policy = source is schema.ControlSource.POLICY
    is_human = source is schema.ControlSource.HUMAN
    return schema.RolloutStep(
        step_index=index,
        command_id=f"command-{index}",
        observation_timestamp=float(index),
        command_timestamp=float(index) + 0.1,
        control_source=source,
        observation={"state": [float(index)], "context": f"observation-{index}"},
        executed_action=[float(index), -float(index)] if action is None else action,
        policy_decision_id=f"decision-{index}" if is_policy else None,
        action_chunk_index=0 if is_policy else None,
        intervention_id=intervention_id,
        ever_intervened=ever_intervened or is_human,
        correction_valid=correction_valid,
        correction_exclusion_reason=exclusion_reason,
        action_transform={"raw_space": "robot-radians"},
    )


def _episode(episode_id: str, steps: list[schema.RolloutStep]) -> schema.RolloutEpisode:
    return schema.RolloutEpisode(
        round_id="round-0",
        policy_version="policy-0",
        group_id="group-0",
        episode_id=episode_id,
        initial_config_id=f"reset-{episode_id}",
        initial_config={"block_pose": [1.0, 2.0]},
        metadata={"operator": "test"},
        steps=tuple(steps),
        events=(),
        flow_sde_traces=(),
    )


def _simple_encoder(raw: torch.Tensor, _: schema.RolloutStep) -> corrections.EncodedAction:
    values = torch.tensor([raw[0], 0.0, raw[1], 999.0])
    return corrections.EncodedAction(
        values=values,
        valid_mask=torch.tensor([True, True, True, False]),
    )


def test_extracts_only_contiguous_reviewed_human_segments_and_audits_exclusions() -> None:
    steps = [
        _step(0, schema.ControlSource.POLICY),
        _step(1, schema.ControlSource.HUMAN, intervention_id="takeover-1", correction_valid=True),
        _step(2, schema.ControlSource.HUMAN, intervention_id="takeover-1", correction_valid=True),
        _step(3, schema.ControlSource.TRANSITION, ever_intervened=True),
        _step(4, schema.ControlSource.HUMAN, intervention_id="takeover-1", correction_valid=True),
        _step(5, schema.ControlSource.HUMAN, intervention_id="takeover-1", correction_valid=None),
        _step(6, schema.ControlSource.HUMAN, intervention_id="takeover-1", correction_valid=True),
        _step(
            7,
            schema.ControlSource.HUMAN,
            intervention_id="takeover-1",
            correction_valid=False,
            exclusion_reason="operator_mistake",
        ),
        _step(8, schema.ControlSource.RESET, ever_intervened=True),
        _step(9, schema.ControlSource.HUMAN, intervention_id="takeover-2", correction_valid=True),
        _step(10, schema.ControlSource.HUMAN, intervention_id="takeover-3", correction_valid=True),
    ]

    corpus = corrections.extract_correction_segments([_episode("episode-a", steps)])

    assert [[step.step_index for step in segment.steps] for segment in corpus.segments] == [
        [1, 2],
        [4],
        [6],
        [9],
        [10],
    ]
    assert all(
        step.control_source is schema.ControlSource.HUMAN and step.correction_valid is True
        for segment in corpus.segments
        for step in segment.steps
    )
    assert corpus.audit.eligible_steps == 6
    assert corpus.audit.segments_built == 5
    assert corpus.audit.excluded_steps == {
        "human_invalid": 1,
        "human_pending": 1,
        "source_policy": 1,
        "source_reset": 1,
        "source_transition": 1,
    }
    assert corpus.audit.invalid_human_reasons == {"operator_mistake": 1}
    assert corpus.audit.segment_boundaries["intervention_changed"] == 1

    first_context = corpus.segments[0].takeover_context
    assert first_context.step_index == 1
    assert first_context.observation == steps[1].observation
    assert first_context.action_transform == {"raw_space": "robot-radians"}
    assert first_context.initial_config == {"block_pose": [1.0, 2.0]}
    assert first_context.episode_metadata == {"operator": "test"}


def test_step_index_gap_splits_a_segment_even_with_same_intervention() -> None:
    episode = _episode(
        "episode-gap",
        [
            _step(0, schema.ControlSource.HUMAN, intervention_id="takeover", correction_valid=True),
            _step(2, schema.ControlSource.HUMAN, intervention_id="takeover", correction_valid=True),
        ],
    )

    corpus = corrections.extract_correction_segments([episode])

    assert [len(segment.steps) for segment in corpus.segments] == [1, 1]
    assert corpus.audit.segment_boundaries["step_index_gap"] == 1


def test_chunk_crops_at_segment_end_zero_pads_and_never_inferrs_mask_from_values() -> None:
    episode = _episode(
        "episode-chunk",
        [
            _step(0, schema.ControlSource.HUMAN, intervention_id="takeover-a", correction_valid=True),
            _step(1, schema.ControlSource.HUMAN, intervention_id="takeover-a", correction_valid=True),
            _step(2, schema.ControlSource.HUMAN, intervention_id="takeover-a", correction_valid=True),
            _step(3, schema.ControlSource.TRANSITION, ever_intervened=True),
            _step(4, schema.ControlSource.HUMAN, intervention_id="takeover-b", correction_valid=True),
        ],
    )
    corpus = corrections.extract_correction_segments([episode])
    location = corrections.CorrectionLocation(segment=corpus.segments[0], offset=1)

    chunk = corrections.build_correction_chunk(
        location,
        corrections.CorrectionChunkConfig(horizon=4, raw_action_dim=2, network_action_dim=4),
        action_encoder=_simple_encoder,
    )

    assert chunk.observation == episode.steps[1].observation
    assert chunk.takeover_context.observation == episode.steps[0].observation
    assert chunk.source_step_indices == (1, 2, None, None)
    assert chunk.valid_step_mask.tolist() == [True, True, False, False]
    assert chunk.valid_action_mask.tolist() == [
        [True, True, True, False],
        [True, True, True, False],
        [False, False, False, False],
        [False, False, False, False],
    ]
    # A normalized value of exactly zero is still a supervised target.
    assert chunk.actions[0, 1].item() == 0.0
    assert chunk.valid_action_mask[0, 1].item()
    # The encoder's nonzero value in an explicitly invalid dimension is cleared.
    assert chunk.actions[:, 3].tolist() == [0.0, 0.0, 0.0, 0.0]
    # The valid chunk stops at the first segment; step 4 is never spliced in.
    assert 4 not in chunk.source_step_indices


def test_explicit_encoder_maps_raw_14d_to_normalized_32d() -> None:
    raw_action = [float(index) for index in range(14)]
    episode = _episode(
        "episode-14d",
        [
            _step(
                0,
                schema.ControlSource.HUMAN,
                intervention_id="takeover",
                correction_valid=True,
                action=raw_action,
            )
        ],
    )
    corpus = corrections.extract_correction_segments([episode])
    calls: list[tuple[torch.Tensor, int]] = []

    def normalize_and_pad(raw: torch.Tensor, step: schema.RolloutStep) -> corrections.EncodedAction:
        calls.append((raw.clone(), step.step_index))
        values = torch.zeros(32)
        values[:14] = raw / 10.0
        mask = torch.zeros(32, dtype=torch.bool)
        mask[:14] = True
        return corrections.EncodedAction(values=values, valid_mask=mask)

    chunk = corrections.sample_correction_chunk(
        corpus,
        corrections.CorrectionChunkConfig(horizon=2, raw_action_dim=14, network_action_dim=32),
        action_encoder=normalize_and_pad,
        rng=random.Random(7),
    )

    assert len(calls) == 1
    assert calls[0][0].tolist() == raw_action
    assert chunk.actions.shape == (2, 32)
    assert chunk.actions[0, :14].tolist() == pytest.approx([value / 10.0 for value in raw_action])
    assert chunk.valid_action_mask[0].sum().item() == 14
    assert not chunk.valid_action_mask[1].any()


class _ScriptedRng:
    def __init__(self, values: list[int]) -> None:
        self._values = iter(values)
        self.stops: list[int] = []

    def randrange(self, stop: int, /) -> int:
        self.stops.append(stop)
        return next(self._values)


def _fairness_corpus() -> corrections.CorrectionCorpus:
    episode_a_steps = [
        _step(0, schema.ControlSource.HUMAN, intervention_id="a-short", correction_valid=True),
        _step(1, schema.ControlSource.TRANSITION, ever_intervened=True),
    ]
    episode_a_steps.extend(
        _step(
            index,
            schema.ControlSource.HUMAN,
            intervention_id="a-long",
            correction_valid=True,
        )
        for index in range(2, 11)
    )
    episode_b_steps = [
        _step(index, schema.ControlSource.HUMAN, intervention_id="b", correction_valid=True) for index in range(3)
    ]
    return corrections.extract_correction_segments(
        [_episode("episode-a", episode_a_steps), _episode("episode-b", episode_b_steps)]
    )


def test_sampling_is_hierarchical_episode_then_segment_then_offset() -> None:
    corpus = _fairness_corpus()
    scripted = _ScriptedRng([0, 1, 8])

    location = corrections.sample_correction_location(corpus, rng=scripted)

    assert scripted.stops == [2, 2, 9]
    assert location.segment.episode_id == "episode-a"
    assert location.segment.intervention_id == "a-long"
    assert location.offset == 8


def test_seeded_sampling_does_not_weight_episodes_or_segments_by_frame_count() -> None:
    corpus = _fairness_corpus()
    rng = random.Random(12345)
    episode_counts: Counter[str] = Counter()
    episode_a_segment_counts: Counter[str] = Counter()

    for _ in range(20_000):
        location = corrections.sample_correction_location(corpus, rng=rng)
        episode_counts[location.segment.episode_id] += 1
        if location.segment.episode_id == "episode-a":
            episode_a_segment_counts[location.segment.intervention_id] += 1

    assert episode_counts["episode-a"] / 20_000 == pytest.approx(0.5, abs=0.02)
    episode_a_total = episode_counts["episode-a"]
    assert episode_a_segment_counts["a-short"] / episode_a_total == pytest.approx(0.5, abs=0.025)
    assert episode_a_segment_counts["a-long"] / episode_a_total == pytest.approx(0.5, abs=0.025)


def test_autonomous_policy_failures_never_become_bc_targets() -> None:
    failed_policy_action = [123.0, 456.0]
    episode = _episode(
        "episode-failure",
        [
            _step(0, schema.ControlSource.POLICY, action=failed_policy_action),
            _step(1, schema.ControlSource.HUMAN, intervention_id="rescue", correction_valid=True),
        ],
    )
    corpus = corrections.extract_correction_segments([episode])
    chunk = corrections.build_correction_chunk(
        corrections.CorrectionLocation(corpus.segments[0], 0),
        corrections.CorrectionChunkConfig(horizon=2, raw_action_dim=2, network_action_dim=4),
        action_encoder=_simple_encoder,
    )

    assert corpus.audit.excluded_steps["source_policy"] == 1
    assert chunk.source_step_indices == (1, None)
    assert 123.0 not in chunk.actions
    assert 456.0 not in chunk.actions


@pytest.mark.parametrize(
    ("action", "encoder", "expected"),
    [
        ([1.0], _simple_encoder, "raw executed_action must have shape"),
        (
            [1.0, 2.0],
            lambda raw, step: corrections.EncodedAction(torch.zeros(3), torch.ones(3, dtype=torch.bool)),
            "returned shape",
        ),
        ([1.0, 2.0], lambda raw, step: torch.zeros(4), "must return EncodedAction"),
    ],
)
def test_dimension_and_encoder_contract_errors(action, encoder, expected: str) -> None:
    episode = _episode(
        "episode-bad-action",
        [
            _step(
                0,
                schema.ControlSource.HUMAN,
                intervention_id="takeover",
                correction_valid=True,
                action=action,
            )
        ],
    )
    corpus = corrections.extract_correction_segments([episode])

    with pytest.raises((TypeError, ValueError), match=expected):
        corrections.build_correction_chunk(
            corrections.CorrectionLocation(corpus.segments[0], 0),
            corrections.CorrectionChunkConfig(horizon=2, raw_action_dim=2, network_action_dim=4),
            action_encoder=encoder,
        )


def test_empty_pool_duplicate_episodes_and_bad_rng_are_rejected() -> None:
    empty_episode = _episode(
        "empty",
        [_step(0, schema.ControlSource.POLICY)],
    )
    empty = corrections.extract_correction_segments([empty_episode])
    assert empty.audit.segments_built == 0
    assert empty.audit.excluded_steps == {"source_policy": 1}
    with pytest.raises(ValueError, match="pool is empty"):
        corrections.sample_correction_location(empty, rng=random.Random(0))

    with pytest.raises(ValueError, match="duplicate episode_id"):
        corrections.extract_correction_segments([empty_episode, empty_episode])

    corpus = _fairness_corpus()
    with pytest.raises(ValueError, match="invalid episode index"):
        corrections.sample_correction_location(corpus, rng=_ScriptedRng([2]))


def test_config_and_encoded_action_validate_masks_and_dimensions() -> None:
    with pytest.raises(ValueError, match="horizon must be positive"):
        corrections.CorrectionChunkConfig(horizon=0, raw_action_dim=14, network_action_dim=32)
    with pytest.raises(ValueError, match="must select at least one"):
        corrections.EncodedAction(torch.zeros(3), torch.zeros(3, dtype=torch.bool))
    with pytest.raises(ValueError, match="must be boolean"):
        corrections.EncodedAction(torch.zeros(3), torch.ones(3))
