"""Build quality-gated correction-SFT chunks from rollout commands.

Correction supervision is deliberately derived only from commands that were
actually executed under effective human control and were explicitly reviewed
as valid.  Autonomous policy failures, transition/reset commands, and pending
or rejected human commands remain in the audit counts but never become BC
targets.

This module does not know how robot-space actions are normalized.  Callers
must provide an ``action_encoder`` which converts one raw executed action into
the network action space and explicitly identifies its valid dimensions.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
import copy
from dataclasses import dataclass
from typing import Protocol

import torch

from openpi.training.tailrl.schema import ControlSource
from openpi.training.tailrl.schema import JsonObject
from openpi.training.tailrl.schema import RolloutEpisode
from openpi.training.tailrl.schema import RolloutStep


class RandRange(Protocol):
    """Small RNG surface accepted by the hierarchical sampler."""

    def randrange(self, stop: int, /) -> int: ...


@dataclass(frozen=True)
class CorrectionChunkConfig:
    """Shape contract between raw robot commands and pi0 action targets."""

    horizon: int
    raw_action_dim: int
    network_action_dim: int

    def __post_init__(self) -> None:
        for name in ("horizon", "raw_action_dim", "network_action_dim"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")


@dataclass(frozen=True)
class EncodedAction:
    """One normalized network-space action and its explicit dimension mask.

    Invalid dimensions are zeroed on construction.  A real action value of
    zero remains supervised whenever the corresponding mask entry is true.
    """

    values: torch.Tensor
    valid_mask: torch.Tensor

    def __post_init__(self) -> None:
        if not isinstance(self.values, torch.Tensor):
            raise TypeError("EncodedAction.values must be a torch.Tensor")
        if not isinstance(self.valid_mask, torch.Tensor):
            raise TypeError("EncodedAction.valid_mask must be a torch.Tensor")
        if self.values.ndim != 1:
            raise ValueError("EncodedAction.values must have shape [network_action_dim]")
        if self.valid_mask.shape != self.values.shape or self.valid_mask.dtype != torch.bool:
            raise ValueError("EncodedAction.valid_mask must be boolean and match values")
        if not self.values.is_floating_point():
            raise ValueError("EncodedAction.values must have a floating dtype")
        if not torch.isfinite(self.values).all():
            raise ValueError("EncodedAction.values contains NaN or Inf")
        if not self.valid_mask.any():
            raise ValueError("EncodedAction.valid_mask must select at least one dimension")

        values = self.values.detach().to(device="cpu", dtype=torch.float32).clone()
        valid_mask = self.valid_mask.detach().to(device="cpu").clone()
        values.masked_fill_(~valid_mask, 0.0)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "valid_mask", valid_mask)


ActionEncoder = Callable[[torch.Tensor, RolloutStep], EncodedAction]


@dataclass(frozen=True)
class TakeoverContext:
    """Context frozen at the first effective HUMAN command of a segment."""

    episode_id: str
    round_id: str
    policy_version: str
    group_id: str
    initial_config_id: str
    intervention_id: str
    step_index: int
    command_id: str
    observation_timestamp: float
    observation: JsonObject
    action_transform: JsonObject
    initial_config: JsonObject
    episode_metadata: JsonObject


@dataclass(frozen=True)
class CorrectionSegment:
    """One contiguous, reviewed HUMAN interval from a single intervention."""

    segment_id: str
    episode_id: str
    intervention_id: str
    steps: tuple[RolloutStep, ...]
    takeover_context: TakeoverContext

    def __post_init__(self) -> None:
        if not self.steps:
            raise ValueError("a correction segment cannot be empty")
        previous_index: int | None = None
        for step in self.steps:
            if step.control_source is not ControlSource.HUMAN or step.correction_valid is not True:
                raise ValueError("correction segments may contain only explicitly valid HUMAN steps")
            if step.intervention_id != self.intervention_id:
                raise ValueError("all correction segment steps must share intervention_id")
            if previous_index is not None and step.step_index != previous_index + 1:
                raise ValueError("correction segment steps must be contiguous")
            previous_index = step.step_index
        first = self.steps[0]
        if self.takeover_context.step_index != first.step_index:
            raise ValueError("takeover_context must describe the first HUMAN step")
        if self.takeover_context.observation != first.observation:
            raise ValueError("takeover_context must preserve the first HUMAN observation")

    @property
    def start_step_index(self) -> int:
        return self.steps[0].step_index

    @property
    def end_step_index(self) -> int:
        return self.steps[-1].step_index


@dataclass(frozen=True)
class CorrectionAudit:
    """Counts explaining exactly what entered or was excluded from SFT."""

    episodes_seen: int
    episodes_with_valid_corrections: int
    steps_seen: int
    eligible_steps: int
    segments_built: int
    excluded_steps: Mapping[str, int]
    invalid_human_reasons: Mapping[str, int]
    segment_boundaries: Mapping[str, int]

    def to_dict(self) -> dict[str, object]:
        return {
            "episodes_seen": self.episodes_seen,
            "episodes_with_valid_corrections": self.episodes_with_valid_corrections,
            "steps_seen": self.steps_seen,
            "eligible_steps": self.eligible_steps,
            "segments_built": self.segments_built,
            "excluded_steps": dict(self.excluded_steps),
            "invalid_human_reasons": dict(self.invalid_human_reasons),
            "segment_boundaries": dict(self.segment_boundaries),
        }


@dataclass(frozen=True)
class CorrectionCorpus:
    """Correction segments grouped by episode for unbiased sampling."""

    segments_by_episode: tuple[tuple[CorrectionSegment, ...], ...]
    audit: CorrectionAudit

    @property
    def segments(self) -> tuple[CorrectionSegment, ...]:
        return tuple(segment for episode_segments in self.segments_by_episode for segment in episode_segments)

    @property
    def episode_ids(self) -> tuple[str, ...]:
        return tuple(segments[0].episode_id for segments in self.segments_by_episode)


@dataclass(frozen=True)
class CorrectionLocation:
    """A hierarchically sampled episode/segment/offset location."""

    segment: CorrectionSegment
    offset: int

    def __post_init__(self) -> None:
        if isinstance(self.offset, bool) or not isinstance(self.offset, int):
            raise TypeError("offset must be an integer")
        if not 0 <= self.offset < len(self.segment.steps):
            raise ValueError("offset is outside the correction segment")


@dataclass(frozen=True)
class CorrectionChunk:
    """One fixed-shape correction-SFT sample."""

    episode_id: str
    segment_id: str
    intervention_id: str
    offset: int
    observation: JsonObject
    takeover_context: TakeoverContext
    actions: torch.Tensor
    valid_action_mask: torch.Tensor
    source_step_indices: tuple[int | None, ...]

    def __post_init__(self) -> None:
        if self.actions.ndim != 2:
            raise ValueError("actions must have shape [horizon, network_action_dim]")
        if self.valid_action_mask.shape != self.actions.shape or self.valid_action_mask.dtype != torch.bool:
            raise ValueError("valid_action_mask must be boolean and match actions")
        if len(self.source_step_indices) != self.actions.shape[0]:
            raise ValueError("source_step_indices must match the chunk horizon")
        if not self.valid_action_mask.any():
            raise ValueError("a correction chunk must contain at least one valid target")
        padded_rows = torch.tensor([index is None for index in self.source_step_indices], dtype=torch.bool)
        if self.valid_action_mask[padded_rows].any():
            raise ValueError("padded correction rows cannot have valid action targets")
        if not torch.equal(
            self.actions[~self.valid_action_mask], torch.zeros_like(self.actions[~self.valid_action_mask])
        ):
            raise ValueError("invalid and padded action entries must be zero")

    @property
    def valid_step_mask(self) -> torch.Tensor:
        return self.valid_action_mask.any(dim=-1)


def _takeover_context(episode: RolloutEpisode, step: RolloutStep) -> TakeoverContext:
    if step.intervention_id is None:  # RolloutStep already enforces this for HUMAN commands.
        raise ValueError("a HUMAN correction step is missing intervention_id")
    return TakeoverContext(
        episode_id=episode.episode_id,
        round_id=episode.round_id,
        policy_version=episode.policy_version,
        group_id=episode.group_id,
        initial_config_id=episode.initial_config_id,
        intervention_id=step.intervention_id,
        step_index=step.step_index,
        command_id=step.command_id,
        observation_timestamp=step.observation_timestamp,
        observation=copy.deepcopy(step.observation),
        action_transform=copy.deepcopy(step.action_transform),
        initial_config=copy.deepcopy(episode.initial_config),
        episode_metadata=copy.deepcopy(episode.metadata),
    )


def extract_correction_segments(episodes: Sequence[RolloutEpisode]) -> CorrectionCorpus:
    """Extract only contiguous, explicitly approved human correction runs.

    Any non-HUMAN command, pending/rejected HUMAN command, changed
    ``intervention_id``, or step-index gap closes the current segment.  Input
    episode order and within-episode segment order are retained for replay.
    """

    records = tuple(episodes)
    if not all(isinstance(episode, RolloutEpisode) for episode in records):
        raise TypeError("episodes must contain RolloutEpisode records")
    episode_ids = [episode.episode_id for episode in records]
    if len(episode_ids) != len(set(episode_ids)):
        raise ValueError("episodes contain duplicate episode_id values")

    excluded_steps: Counter[str] = Counter()
    invalid_human_reasons: Counter[str] = Counter()
    segment_boundaries: Counter[str] = Counter()
    grouped_segments: list[tuple[CorrectionSegment, ...]] = []
    eligible_steps = 0
    steps_seen = 0

    for episode in records:
        episode_segments: list[CorrectionSegment] = []
        current: list[RolloutStep] = []
        segment_ordinal = 0

        def flush(
            boundary_reason: str | None = None,
            active_episode: RolloutEpisode = episode,
            output: list[CorrectionSegment] = episode_segments,
        ) -> None:
            nonlocal current, segment_ordinal
            if not current:
                return
            first = current[0]
            intervention_id = first.intervention_id
            if intervention_id is None:  # defensive; schema rejects this earlier
                raise ValueError("a HUMAN correction segment is missing intervention_id")
            output.append(
                CorrectionSegment(
                    segment_id=(
                        f"{active_episode.episode_id}:correction:{segment_ordinal}:{intervention_id}:{first.step_index}"
                    ),
                    episode_id=active_episode.episode_id,
                    intervention_id=intervention_id,
                    steps=tuple(current),
                    takeover_context=_takeover_context(active_episode, first),
                )
            )
            segment_ordinal += 1
            current = []
            if boundary_reason is not None:
                segment_boundaries[boundary_reason] += 1

        for step in episode.steps:
            steps_seen += 1
            if step.control_source is not ControlSource.HUMAN:
                flush(f"source_{step.control_source.value}")
                excluded_steps[f"source_{step.control_source.value}"] += 1
                continue
            if step.correction_valid is not True:
                quality = "human_pending" if step.correction_valid is None else "human_invalid"
                flush(quality)
                excluded_steps[quality] += 1
                if quality == "human_invalid":
                    reason = step.correction_exclusion_reason or "unspecified"
                    invalid_human_reasons[reason] += 1
                continue

            if current:
                previous = current[-1]
                if step.intervention_id != previous.intervention_id:
                    flush("intervention_changed")
                elif step.step_index != previous.step_index + 1:
                    flush("step_index_gap")
            current.append(step)
            eligible_steps += 1

        flush("episode_end")
        if episode_segments:
            grouped_segments.append(tuple(episode_segments))

    segment_count = sum(len(segments) for segments in grouped_segments)
    audit = CorrectionAudit(
        episodes_seen=len(records),
        episodes_with_valid_corrections=len(grouped_segments),
        steps_seen=steps_seen,
        eligible_steps=eligible_steps,
        segments_built=segment_count,
        excluded_steps=dict(sorted(excluded_steps.items())),
        invalid_human_reasons=dict(sorted(invalid_human_reasons.items())),
        segment_boundaries=dict(sorted(segment_boundaries.items())),
    )
    return CorrectionCorpus(segments_by_episode=tuple(grouped_segments), audit=audit)


def _draw_index(rng: RandRange, stop: int, label: str) -> int:
    value = rng.randrange(stop)
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < stop:
        raise ValueError(f"rng returned invalid {label} index {value!r} for stop={stop}")
    return value


def sample_correction_location(corpus: CorrectionCorpus, *, rng: RandRange) -> CorrectionLocation:
    """Sample episode, then segment, then offset with uniform choices.

    This hierarchy prevents episodes with many interventions and segments with
    many frames from receiving more total probability mass merely because they
    contain more commands.
    """

    if not corpus.segments_by_episode:
        raise ValueError("correction pool is empty: no explicitly valid HUMAN segments")
    episode_index = _draw_index(rng, len(corpus.segments_by_episode), "episode")
    episode_segments = corpus.segments_by_episode[episode_index]
    segment_index = _draw_index(rng, len(episode_segments), "segment")
    segment = episode_segments[segment_index]
    offset = _draw_index(rng, len(segment.steps), "offset")
    return CorrectionLocation(segment=segment, offset=offset)


def _raw_action_tensor(step: RolloutStep, expected_dim: int) -> torch.Tensor:
    try:
        raw = torch.as_tensor(step.executed_action)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"step {step.step_index} executed_action is not a numeric vector") from exc
    if raw.ndim != 1 or raw.shape[0] != expected_dim:
        raise ValueError(
            f"step {step.step_index} raw executed_action must have shape ({expected_dim},), got {tuple(raw.shape)}"
        )
    if raw.dtype == torch.bool:
        raise ValueError(f"step {step.step_index} raw executed_action cannot be boolean")
    raw = raw.detach().to(device="cpu", dtype=torch.float32).clone()
    if not torch.isfinite(raw).all():
        raise ValueError(f"step {step.step_index} raw executed_action contains NaN or Inf")
    return raw


def build_correction_chunk(
    location: CorrectionLocation,
    config: CorrectionChunkConfig,
    *,
    action_encoder: ActionEncoder,
) -> CorrectionChunk:
    """Encode and crop/pad one sampled location without crossing a segment."""

    if not callable(action_encoder):
        raise TypeError("action_encoder must be callable; normalization cannot be implicit")

    segment = location.segment
    selected_steps = segment.steps[location.offset : location.offset + config.horizon]
    actions = torch.zeros((config.horizon, config.network_action_dim), dtype=torch.float32)
    valid_action_mask = torch.zeros_like(actions, dtype=torch.bool)
    source_step_indices: list[int | None] = [None] * config.horizon

    for chunk_index, step in enumerate(selected_steps):
        raw_action = _raw_action_tensor(step, config.raw_action_dim)
        encoded = action_encoder(raw_action, step)
        if not isinstance(encoded, EncodedAction):
            raise TypeError("action_encoder must return EncodedAction with an explicit valid_mask")
        if encoded.values.shape != (config.network_action_dim,):
            raise ValueError(
                f"action_encoder returned shape {tuple(encoded.values.shape)}, expected ({config.network_action_dim},)"
            )
        actions[chunk_index] = encoded.values
        valid_action_mask[chunk_index] = encoded.valid_mask
        source_step_indices[chunk_index] = step.step_index

    observation = copy.deepcopy(segment.steps[location.offset].observation)
    return CorrectionChunk(
        episode_id=segment.episode_id,
        segment_id=segment.segment_id,
        intervention_id=segment.intervention_id,
        offset=location.offset,
        observation=observation,
        takeover_context=segment.takeover_context,
        actions=actions,
        valid_action_mask=valid_action_mask,
        source_step_indices=tuple(source_step_indices),
    )


def sample_correction_chunk(
    corpus: CorrectionCorpus,
    config: CorrectionChunkConfig,
    *,
    action_encoder: ActionEncoder,
    rng: RandRange,
) -> CorrectionChunk:
    """Hierarchically sample and construct one correction-SFT chunk."""

    location = sample_correction_location(corpus, rng=rng)
    return build_correction_chunk(location, config, action_encoder=action_encoder)
