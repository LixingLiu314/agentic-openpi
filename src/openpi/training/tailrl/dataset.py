"""Strict persistence and assembly boundary for on-policy TailRL rollouts.

Collection audit records and completed rollout episodes may share one JSONL
file.  A completed episode is represented by a small JSONL envelope while its
full Flow-SDE traces live in a required sidecar.  Loading reconstructs schema
objects first; assembly then selects only the immutable autonomous prefix and
rehydrates the exact stochastic transition records needed by the trainer.

Post-boundary assistance remains in the original :class:`RolloutEpisode` for
audit, but it cannot change the reward or enter the policy-gradient payload.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, TypeAlias

import torch

from openpi.training.tailrl import flow_sde
from openpi.training.tailrl import flow_sde_codec
from openpi.training.tailrl import observation_codec
from openpi.training.tailrl import schema
from openpi.training.tailrl.trainer import OnPolicyTrajectory
from openpi.training.tailrl.trainer import TailRLTrainerConfig

ROLLOUT_EPISODE_RECORD_TYPE = "tailrl_rollout_episode"
ROLLOUT_EPISODE_ENVELOPE_VERSION = "tailrl_rollout_episode_envelope_v1"
FLOW_SDE_SIDECAR_VERSION = "tailrl_flow_sde_sidecar_v1"

ObservationLoader: TypeAlias = Callable[[schema.RolloutEpisode, schema.RolloutStep, schema.FlowSDETrace], object]
# Reference loaders must accept ``expected_identity`` as a keyword argument.
# The production loader uses it to bind a valid artifact to the exact JSONL
# attempt which referenced it, rather than merely validating its hashes.
ObservationReferenceLoader: TypeAlias = Callable[..., object]


@dataclass(frozen=True)
class PersistedPolicyDecision:
    """Validated wire response emitted once for a broker policy chunk."""

    decision_id: str
    policy_version: str
    network_action_shape: tuple[int, int]
    maximum_executed_action_shape: tuple[int, int]
    trace: schema.FlowSDETrace


@dataclass(frozen=True)
class _CollectionIdentity:
    round_id: str
    policy_version: str
    group_id: str
    episode_id: str
    initial_config_id: str
    group_member_index: int


@dataclass(frozen=True)
class _CollectionContract:
    round_id: str
    policy_version: str
    group_size: int
    groups_per_round: int
    scoring_version: str
    preprocessing_version: str
    action_normalization_id: str
    sampler_version: str
    network_action_shape: tuple[int, int]
    maximum_executed_action_shape: tuple[int, int]


@dataclass(frozen=True)
class PolicyDecisionReplay:
    """One executed policy decision and its probability-bearing replay data.

    ``trace`` is the untouched persisted trace. ``transition_record`` is a new
    record whose valid-action mask has been narrowed to the chunk prefix that
    was actually executed before cancellation or the autonomous boundary.
    ``observation`` is either the schema observation from chunk index zero or
    the result of an injected :data:`ObservationLoader`.
    """

    decision_id: str
    observation: object
    observation_reference: Mapping[str, schema.JsonValue]
    trace: schema.FlowSDETrace
    transition_record: flow_sde.FlowSDETransitionRecord
    policy_steps: tuple[schema.RolloutStep, ...]
    executed_chunk_indices: tuple[int, ...]
    network_action_shape: tuple[int, int] | None
    maximum_executed_action_shape: tuple[int, int] | None

    @property
    def effective_action_mask(self) -> torch.Tensor:
        return self.transition_record.valid_action_mask

    @property
    def old_logprob(self) -> torch.Tensor:
        return self.transition_record.old_logprob[0]


@dataclass(frozen=True)
class TrajectoryReplayPayload:
    """Opaque trainer payload with typed per-decision replay inputs."""

    episode: schema.RolloutEpisode
    decisions: tuple[PolicyDecisionReplay, ...]


@dataclass(frozen=True)
class ValidatedRolloutRound:
    round_id: str
    policy_version: str
    scoring_version: str
    episodes: tuple[schema.RolloutEpisode, ...]
    groups: tuple[schema.ValidatedRolloutGroup, ...]


@dataclass(frozen=True)
class AssembledOnPolicyRound:
    round_id: str
    policy_version: str
    scoring_version: str
    episodes: tuple[schema.RolloutEpisode, ...]
    trajectories: tuple[OnPolicyTrajectory, ...]
    loaded_step_observations: Mapping[tuple[str, int], object] | None = None
    loaded_boundary_observations: Mapping[str, object] | None = None


def save_rollout_jsonl(
    jsonl_path: str | os.PathLike[str],
    episodes: Sequence[schema.RolloutEpisode],
    *,
    sidecar_dir: str | os.PathLike[str] | None = None,
    append: bool = False,
) -> tuple[Path, ...]:
    """Persist completed episodes and lossless Flow-SDE sidecars.

    With ``append=True`` the episode envelopes are appended to an existing
    collection JSONL without modifying its audit records. Existing episode IDs
    and sidecars are never overwritten.
    """

    path = Path(jsonl_path).expanduser().resolve(strict=False)
    sidecars = _sidecar_directory(path, sidecar_dir)
    records = tuple(episodes)
    if not records:
        raise ValueError("at least one rollout episode is required")
    if not all(isinstance(episode, schema.RolloutEpisode) for episode in records):
        raise TypeError("episodes must contain RolloutEpisode records")
    episode_ids = [episode.episode_id for episode in records]
    if len(episode_ids) != len(set(episode_ids)):
        raise ValueError("cannot save duplicate episode_id values")

    existing_ids: set[str] = set()
    if path.exists():
        if not append:
            raise FileExistsError(f"JSONL already exists: {path}")
        existing_ids = _scan_episode_ids(path)
    elif append:
        path.parent.mkdir(parents=True, exist_ok=True)
    duplicate_ids = existing_ids.intersection(episode_ids)
    if duplicate_ids:
        raise ValueError(f"JSONL already contains episode_id values: {sorted(duplicate_ids)}")

    serialized: list[tuple[Path, str, str]] = []
    for episode in records:
        sidecar_name = _sidecar_name(episode.episode_id)
        sidecar_path = sidecars / sidecar_name
        if sidecar_path.exists() or sidecar_path.is_symlink():
            raise FileExistsError(f"Flow-SDE sidecar already exists: {sidecar_path}")
        sidecar_payload = {
            "format_version": FLOW_SDE_SIDECAR_VERSION,
            "episode_id": episode.episode_id,
            "flow_sde_traces": [trace.to_dict() for trace in episode.flow_sde_traces],
        }
        episode_payload = episode.to_dict()
        episode_payload["flow_sde_traces"] = []
        envelope = {
            "record_type": ROLLOUT_EPISODE_RECORD_TYPE,
            "format_version": ROLLOUT_EPISODE_ENVELOPE_VERSION,
            "episode_id": episode.episode_id,
            "episode": episode_payload,
            "flow_sde_sidecar": sidecar_name,
        }
        serialized.append(
            (
                sidecar_path,
                _json_line(sidecar_payload),
                _json_line(envelope),
            )
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    sidecars.mkdir(parents=True, exist_ok=True)
    created_sidecars: list[Path] = []
    try:
        for sidecar_path, sidecar_text, _ in serialized:
            _atomic_create_text(sidecar_path, sidecar_text + "\n")
            created_sidecars.append(sidecar_path)
        lines = "".join(envelope_text + "\n" for _, _, envelope_text in serialized)
        if append:
            with path.open("a", encoding="utf-8") as stream:
                stream.write(lines)
                stream.flush()
        else:
            _atomic_create_text(path, lines)
    except Exception:
        for created in created_sidecars:
            created.unlink(missing_ok=True)
        raise
    return tuple(item[0] for item in serialized)


def load_rollout_jsonl(
    jsonl_path: str | os.PathLike[str],
    *,
    sidecar_dir: str | os.PathLike[str] | None = None,
) -> tuple[schema.RolloutEpisode, ...]:
    """Load all completed episode envelopes from a collection JSONL."""

    path = Path(jsonl_path).expanduser().resolve(strict=False)
    sidecars = _sidecar_directory(path, sidecar_dir)
    if not path.is_file():
        raise FileNotFoundError(f"collection JSONL does not exist: {path}")

    episodes: list[schema.RolloutEpisode] = []
    seen_ids: set[str] = set()
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw_line.strip():
            raise ValueError(f"malformed collection JSONL at line {line_number}: blank lines are not allowed")
        try:
            record = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"malformed collection JSONL at line {line_number}: {exc.msg}") from exc
        if not isinstance(record, Mapping):
            raise ValueError(f"malformed collection JSONL at line {line_number}: record must be an object")
        if record.get("record_type") != ROLLOUT_EPISODE_RECORD_TYPE:
            # Existing collection events remain audit-only and are not rollout
            # training examples.
            continue
        episode = _episode_from_envelope(record, line_number=line_number, sidecar_dir=sidecars)
        if episode.episode_id in seen_ids:
            raise ValueError(f"duplicate episode_id {episode.episode_id!r} in collection JSONL")
        seen_ids.add(episode.episode_id)
        episodes.append(episode)
    if not episodes:
        raise ValueError("collection JSONL contains no completed TailRL rollout episodes")
    return tuple(episodes)


def parse_persisted_policy_decision(value: Mapping[str, Any]) -> PersistedPolicyDecision:
    """Validate the lossless ``tailrl`` inference-response wire contract."""

    if not isinstance(value, Mapping):
        raise TypeError("tailrl policy decision must be a mapping")
    required = {
        "decision_id",
        "policy_version",
        "backend",
        "preprocessing_version",
        "action_normalization_id",
        "sampler_version",
        "observation_timestamp",
        "network_action_shape",
        "maximum_executed_action_shape",
        "flow_sde_trace",
    }
    missing = required.difference(value)
    if missing:
        raise ValueError(f"tailrl policy decision is missing fields: {sorted(missing)}")
    for name in (
        "decision_id",
        "policy_version",
        "preprocessing_version",
        "action_normalization_id",
        "sampler_version",
    ):
        if not isinstance(value[name], str) or not value[name].strip():
            raise ValueError(f"tailrl policy decision {name} must be a non-empty string")
    if value["backend"] != "flow_sde":
        raise ValueError("tailrl policy decision requires backend='flow_sde'")
    network_shape = _action_shape(value["network_action_shape"], "network_action_shape")
    maximum_shape = _action_shape(value["maximum_executed_action_shape"], "maximum_executed_action_shape")
    if any(maximum > network for maximum, network in zip(maximum_shape, network_shape, strict=True)):
        raise ValueError("maximum_executed_action_shape cannot exceed network_action_shape")

    trace_data = value["flow_sde_trace"]
    if not isinstance(trace_data, Mapping):
        raise ValueError("tailrl policy decision flow_sde_trace must be a mapping")
    try:
        trace = schema.FlowSDETrace.from_dict(trace_data)
    except (TypeError, ValueError, KeyError) as exc:
        raise ValueError(f"invalid full Flow-SDE trace: {exc}") from exc
    cross_checks = {
        "decision_id": (trace.decision_id, value["decision_id"]),
        "preprocessing_version": (trace.preprocessing_version, value["preprocessing_version"]),
        "action_normalization_id": (trace.action_normalization_id, value["action_normalization_id"]),
        "sampler_version": (trace.sampler_version, value["sampler_version"]),
    }
    mismatches = [name for name, (trace_value, top_value) in cross_checks.items() if trace_value != top_value]
    if mismatches:
        raise ValueError(f"tailrl policy decision disagrees with its Flow-SDE trace: {', '.join(mismatches)}")
    try:
        observation_timestamp = float(value["observation_timestamp"])
    except (TypeError, ValueError) as exc:
        raise ValueError("tailrl policy decision observation_timestamp must be finite") from exc
    if not math.isfinite(observation_timestamp) or not math.isclose(
        trace.observation_timestamp,
        observation_timestamp,
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise ValueError("tailrl policy decision observation_timestamp disagrees with its Flow-SDE trace")

    predicted_shape = _matrix_shape(trace.predicted_action_chunk, "predicted_action_chunk")
    mask_shape = _matrix_shape(trace.executed_action_mask, "executed_action_mask")
    if predicted_shape != network_shape or mask_shape != network_shape:
        raise ValueError(
            "network_action_shape must match predicted_action_chunk and executed_action_mask in the full trace"
        )
    mask = torch.as_tensor(trace.executed_action_mask, dtype=torch.bool)
    maximum_horizon, maximum_action_dim = maximum_shape
    if mask[maximum_horizon:].any() or mask[:maximum_horizon, maximum_action_dim:].any():
        raise ValueError("Flow-SDE valid mask selects actions outside maximum_executed_action_shape")
    # This both proves the backend is complete (not a final action) and checks
    # its human-readable trace fields against the probability-bearing record.
    flow_sde_codec.trace_to_transition_record(trace, device="cpu")
    return PersistedPolicyDecision(
        decision_id=trace.decision_id,
        policy_version=value["policy_version"],
        network_action_shape=network_shape,
        maximum_executed_action_shape=maximum_shape,
        trace=trace,
    )


def load_collection_episodes(jsonl_path: str | os.PathLike[str]) -> tuple[schema.RolloutEpisode, ...]:
    """Build schema episodes directly from collection audit JSONL records.

    The collection writer emits one full ``policy_decision`` record per broker
    chunk and lightweight ``control_step`` references thereafter. Observations
    remain sidecar references in each schema step and are resolved only while
    assembling model replay payloads.
    """

    path = Path(jsonl_path).expanduser().resolve(strict=False)
    records = _read_collection_records(path)
    contract = _collection_contract(records)
    relevant_types = {
        "attempt_started",
        "policy_decision",
        "control_step",
        "correction_reviewed",
        "autonomous_boundary_sealed",
        "attempt_ended",
        "attempt_aborted",
        "terminal_annotation",
    }
    by_episode: dict[str, list[tuple[int, Mapping[str, Any], _CollectionIdentity]]] = {}
    for line_number, record in records:
        if record.get("record_type") not in relevant_types:
            continue
        identity = _collection_identity(record, line_number=line_number)
        by_episode.setdefault(identity.episode_id, []).append((line_number, record, identity))
    if not by_episode:
        raise ValueError("collection JSONL contains no identity-bearing TailRL episode records")

    episodes = tuple(_episode_from_collection_records(items, contract=contract) for items in by_episode.values())
    ids = [episode.episode_id for episode in episodes]
    if len(ids) != len(set(ids)):  # pragma: no cover - mapping construction invariant
        raise ValueError("collection JSONL produced duplicate episode_id values")
    _validate_collection_contract(episodes, contract)
    return episodes


def load_and_assemble_collection_round(
    jsonl_path: str | os.PathLike[str],
    *,
    observation_ref_loader: ObservationReferenceLoader | None = None,
    config: TailRLTrainerConfig | None = None,
    expected_scoring_version: str | None = None,
) -> AssembledOnPolicyRound:
    """Load collection JSONL plus observation sidecars into trainer inputs.

    The injected loader must accept ``expected_identity=...`` and perform
    manifest/hash validation for the VLA observation sidecar. The default is
    the strict lossless observation codec loader.
    """

    if observation_ref_loader is None:
        observation_ref_loader = observation_codec.LosslessObservationStore.load_verified
    if not callable(observation_ref_loader):
        raise TypeError("observation_ref_loader must be callable")
    trainer_config = TailRLTrainerConfig() if config is None else config
    contract = _collection_contract(_read_collection_records(Path(jsonl_path).expanduser().resolve(strict=False)))
    if contract.group_size != trainer_config.group_size:
        raise ValueError(
            f"collection_opened group_size {contract.group_size} does not match trainer group_size "
            f"{trainer_config.group_size}"
        )
    if contract.groups_per_round != trainer_config.groups_per_round:
        raise ValueError(
            f"collection_opened groups_per_round {contract.groups_per_round} does not match trainer "
            f"groups_per_round {trainer_config.groups_per_round}"
        )
    if expected_scoring_version is not None and contract.scoring_version != expected_scoring_version:
        raise ValueError(
            f"collection_opened scoring_version {contract.scoring_version!r} does not match expected "
            f"{expected_scoring_version!r}"
        )
    episodes = load_collection_episodes(jsonl_path)
    loaded_observations = load_collection_observations(
        episodes,
        observation_ref_loader=observation_ref_loader,
    )
    loaded_boundary_observations = load_collection_boundary_observations(
        episodes,
        observation_ref_loader=observation_ref_loader,
    )

    def resolve_observation(
        episode: schema.RolloutEpisode,
        step: schema.RolloutStep,
        trace: schema.FlowSDETrace,
    ) -> object:
        del trace
        if set(step.observation) != {"observation_ref"}:
            raise ValueError("collection-derived POLICY observation must contain exactly one observation_ref")
        return loaded_observations[(episode.episode_id, step.step_index)]

    assembled = assemble_on_policy_round(
        episodes,
        config=trainer_config,
        expected_scoring_version=expected_scoring_version,
        observation_loader=resolve_observation,
    )
    return replace(
        assembled,
        loaded_step_observations=loaded_observations,
        loaded_boundary_observations=loaded_boundary_observations,
    )


def load_collection_observations(
    episodes: Sequence[schema.RolloutEpisode],
    *,
    observation_ref_loader: ObservationReferenceLoader | None = None,
) -> dict[tuple[str, int], object]:
    """Verify and load every POLICY/HUMAN/transition observation sidecar.

    Keeping this mapping separate preserves the strict JSON schema while
    making lossless HUMAN observations available to correction FM adapters.
    """

    if observation_ref_loader is None:
        observation_ref_loader = observation_codec.LosslessObservationStore.load_verified
    if not callable(observation_ref_loader):
        raise TypeError("observation_ref_loader must be callable")
    loaded: dict[tuple[str, int], object] = {}
    for episode in episodes:
        if not isinstance(episode, schema.RolloutEpisode):
            raise TypeError("episodes must contain RolloutEpisode records")
        expected_identity = _episode_observation_identity(episode)
        policy_references: dict[str, observation_codec.ObservationArtifactRef] = {}
        for step in episode.steps:
            if set(step.observation) != {"observation_ref"}:
                raise FileNotFoundError(
                    f"episode {episode.episode_id!r} step {step.step_index} is missing its "
                    "observation sidecar reference"
                )
            reference = step.observation["observation_ref"]
            try:
                parsed_reference = _observation_artifact_reference(
                    reference,
                    context=f"episode {episode.episode_id!r} step {step.step_index}",
                )
                _validate_step_observation_reference(
                    episode,
                    step,
                    parsed_reference,
                    policy_references=policy_references,
                )
                observation = observation_ref_loader(
                    reference,
                    expected_identity=expected_identity,
                )
            except (FileNotFoundError, observation_codec.ObservationArtifactMissingError) as exc:
                raise FileNotFoundError(
                    f"episode {episode.episode_id!r} step {step.step_index} is missing its observation sidecar"
                ) from exc
            except observation_codec.ObservationArtifactError as exc:
                raise ValueError(
                    f"episode {episode.episode_id!r} step {step.step_index} has an invalid observation sidecar: {exc}"
                ) from exc
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"episode {episode.episode_id!r} step {step.step_index} has an invalid observation sidecar: {exc}"
                ) from exc
            if observation is None:
                raise ValueError(
                    f"episode {episode.episode_id!r} step {step.step_index} observation loader returned None"
                )
            loaded[(episode.episode_id, step.step_index)] = observation
    return loaded


def load_collection_boundary_observations(
    episodes: Sequence[schema.RolloutEpisode],
    *,
    observation_ref_loader: ObservationReferenceLoader | None = None,
) -> dict[str, object]:
    """Verify/load each immutable autonomous-boundary observation artifact."""

    if observation_ref_loader is None:
        observation_ref_loader = observation_codec.LosslessObservationStore.load_verified
    if not callable(observation_ref_loader):
        raise TypeError("observation_ref_loader must be callable")
    loaded: dict[str, object] = {}
    for episode in episodes:
        reference = episode.metadata.get("autonomous_boundary_observation_ref")
        if not isinstance(reference, Mapping):
            raise FileNotFoundError(
                f"episode {episode.episode_id!r} is missing its autonomous boundary observation reference"
            )
        parsed = _observation_artifact_reference(
            reference,
            context=f"episode {episode.episode_id!r} autonomous boundary",
        )
        expected_kind = f"autonomous_boundary_{episode.episode_id}"
        if parsed.kind != expected_kind:
            raise ValueError(
                f"episode {episode.episode_id!r} autonomous boundary artifact kind must be {expected_kind!r}"
            )
        try:
            observation = observation_ref_loader(
                reference,
                expected_identity=_episode_observation_identity(episode),
            )
        except (FileNotFoundError, observation_codec.ObservationArtifactMissingError) as exc:
            raise FileNotFoundError(
                f"episode {episode.episode_id!r} is missing its autonomous boundary observation sidecar"
            ) from exc
        except observation_codec.ObservationArtifactError as exc:
            raise ValueError(
                f"episode {episode.episode_id!r} has an invalid autonomous boundary observation sidecar: {exc}"
            ) from exc
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"episode {episode.episode_id!r} has an invalid autonomous boundary observation sidecar: {exc}"
            ) from exc
        if observation is None:
            raise ValueError(f"episode {episode.episode_id!r} autonomous boundary observation loader returned None")
        loaded[episode.episode_id] = observation
    return loaded


def validate_rollout_round(
    episodes: Sequence[schema.RolloutEpisode],
    *,
    config: TailRLTrainerConfig | None = None,
    expected_scoring_version: str | None = None,
) -> ValidatedRolloutRound:
    """Validate one complete 4x8 round using schema group validation."""

    trainer_config = TailRLTrainerConfig() if config is None else config
    records = tuple(episodes)
    if len(records) != trainer_config.trajectories_per_round:
        raise ValueError(
            "a persisted TailRL round must contain exactly "
            f"{trainer_config.trajectories_per_round} episodes, got {len(records)}"
        )
    if not all(isinstance(episode, schema.RolloutEpisode) for episode in records):
        raise TypeError("episodes must contain RolloutEpisode records")
    episode_ids = [episode.episode_id for episode in records]
    if len(episode_ids) != len(set(episode_ids)):
        raise ValueError("rollout round contains duplicate episode_id values")
    decision_owners: dict[str, str] = {}
    for episode in records:
        for trace in episode.flow_sde_traces:
            previous_owner = decision_owners.setdefault(trace.decision_id, episode.episode_id)
            if previous_owner != episode.episode_id:
                raise ValueError(
                    f"Flow-SDE decision_id {trace.decision_id!r} is duplicated across episodes "
                    f"{previous_owner!r} and {episode.episode_id!r}"
                )

    grouped: dict[schema.RolloutGroupKey, list[schema.RolloutEpisode]] = {}
    for episode in records:
        grouped.setdefault(episode.group_key, []).append(episode)
    if len(grouped) != trainer_config.groups_per_round:
        raise ValueError(
            f"rollout round must contain exactly {trainer_config.groups_per_round} complete composite-key groups, "
            f"got {len(grouped)}"
        )

    validated_groups = tuple(
        schema.validate_rollout_group(
            group,
            expected_group_size=trainer_config.group_size,
            expected_scoring_version=expected_scoring_version,
            require_flow_sde=True,
        )
        for group in grouped.values()
    )
    round_ids = {group.key.round_id for group in validated_groups}
    policy_versions = {group.key.policy_version for group in validated_groups}
    scoring_versions = {group.scoring_version for group in validated_groups}
    if len(round_ids) != 1:
        raise ValueError(f"rollout round mixes round_id values: {sorted(round_ids)}")
    if len(policy_versions) != 1:
        raise ValueError(f"rollout round mixes policy_version values: {sorted(policy_versions)}")
    if len(scoring_versions) != 1:
        raise ValueError(f"rollout round mixes scoring_version values: {sorted(scoring_versions)}")

    reset_configs: dict[str, schema.JsonObject] = {}
    reset_config_groups: dict[str, str] = {}
    for episode in records:
        previous = reset_configs.setdefault(episode.initial_config_id, episode.initial_config)
        if previous != episode.initial_config:
            raise ValueError(f"initial_config_id {episode.initial_config_id!r} is reused with different reset metadata")
        previous_group = reset_config_groups.setdefault(
            episode.initial_config_id,
            episode.group_id,
        )
        if previous_group != episode.group_id:
            raise ValueError(
                f"initial_config_id {episode.initial_config_id!r} is reused across groups "
                f"{previous_group!r} and {episode.group_id!r}; every group requires a distinct "
                "initial configuration"
            )
    for group in validated_groups:
        member_values = [episode.metadata.get("collection_group_member_index") for episode in group.episodes]
        if any(value is not None for value in member_values):
            expected_members = set(range(trainer_config.group_size))
            if set(member_values) != expected_members:
                raise ValueError(
                    f"rollout group {group.key.to_dict()} must contain collection member indices "
                    f"{sorted(expected_members)}, got {sorted(member_values, key=str)}"
                )
    return ValidatedRolloutRound(
        round_id=next(iter(round_ids)),
        policy_version=next(iter(policy_versions)),
        scoring_version=next(iter(scoring_versions)),
        episodes=records,
        groups=validated_groups,
    )


def assemble_on_policy_round(
    episodes: Sequence[schema.RolloutEpisode],
    *,
    config: TailRLTrainerConfig | None = None,
    expected_scoring_version: str | None = None,
    observation_loader: ObservationLoader | None = None,
) -> AssembledOnPolicyRound:
    """Validate and convert a persisted round into trainer trajectories."""

    validated = validate_rollout_round(
        episodes,
        config=config,
        expected_scoring_version=expected_scoring_version,
    )
    trajectories = tuple(
        assemble_on_policy_trajectory(episode, observation_loader=observation_loader) for episode in validated.episodes
    )
    _validate_replay_distribution(trajectories)
    return AssembledOnPolicyRound(
        round_id=validated.round_id,
        policy_version=validated.policy_version,
        scoring_version=validated.scoring_version,
        episodes=validated.episodes,
        trajectories=trajectories,
    )


def assemble_on_policy_trajectory(
    episode: schema.RolloutEpisode,
    *,
    observation_loader: ObservationLoader | None = None,
) -> OnPolicyTrajectory:
    """Assemble one episode's immutable autonomous policy prefix."""

    if not isinstance(episode, schema.RolloutEpisode):
        raise TypeError("episode must be a RolloutEpisode")
    boundary = episode.autonomous_boundary
    score = episode.score
    if boundary is None:
        raise ValueError(f"episode {episode.episode_id!r} has no autonomous boundary")
    if boundary.reason in {schema.TerminationReason.DEVICE_TRUNCATION, schema.TerminationReason.DATA_TRUNCATION}:
        raise ValueError(f"episode {episode.episode_id!r} is an unscorable truncation")
    if score is None or score.annotation_status is not schema.AnnotationStatus.ANNOTATED:
        raise ValueError(f"episode {episode.episode_id!r} has a pending or invalid autonomous score")

    autonomous_steps = _autonomous_policy_steps(episode)
    if not autonomous_steps:
        raise ValueError(f"episode {episode.episode_id!r} contains no autonomous policy decisions")
    traces_by_id = {trace.decision_id: trace for trace in episode.flow_sde_traces}
    decisions: list[PolicyDecisionReplay] = []
    for decision_id, decision_steps in _ordered_decision_steps(autonomous_steps):
        trace = traces_by_id.get(decision_id)
        if trace is None:
            raise ValueError(
                f"episode {episode.episode_id!r} decision {decision_id!r} has no full Flow-SDE trace sidecar"
            )
        decisions.append(
            _assemble_decision(
                episode,
                trace,
                decision_steps,
                observation_loader=observation_loader,
            )
        )

    old_log_probs = torch.stack([decision.old_logprob for decision in decisions]).detach().cpu()
    decision_mask = torch.ones(old_log_probs.shape, dtype=torch.bool)
    payload = TrajectoryReplayPayload(episode=episode, decisions=tuple(decisions))
    # Assisted outcome fields are intentionally never consulted here.
    return OnPolicyTrajectory(
        trajectory_id=episode.episode_id,
        group_key=episode.group_key,
        reward=score.r_autonomous,
        transition_payload=payload,
        saved_old_log_probs=old_log_probs,
        decision_mask=decision_mask,
    )


def _autonomous_policy_steps(episode: schema.RolloutEpisode) -> tuple[schema.RolloutStep, ...]:
    boundary = episode.autonomous_boundary
    if boundary is None:  # pragma: no cover - checked by public assembler
        return ()
    result = []
    for step in episode.steps:
        if step.control_source is not schema.ControlSource.POLICY:
            continue
        if step.ever_intervened:
            # A POLICY segment after HUMAN return remains assisted forever.
            continue
        if step.command_timestamp > boundary.timestamp + 1e-9:
            continue
        if boundary.command_step_index is not None and step.step_index > boundary.command_step_index:
            continue
        result.append(step)
    return tuple(result)


def _ordered_decision_steps(
    steps: Sequence[schema.RolloutStep],
) -> tuple[tuple[str, tuple[schema.RolloutStep, ...]], ...]:
    grouped: dict[str, list[schema.RolloutStep]] = {}
    order: list[str] = []
    closed: set[str] = set()
    previous_id: str | None = None
    for step in steps:
        decision_id = step.policy_decision_id
        if decision_id is None:  # pragma: no cover - RolloutStep invariant
            raise ValueError("an autonomous POLICY step is missing policy_decision_id")
        if decision_id != previous_id:
            if decision_id in closed:
                raise ValueError(f"policy decision {decision_id!r} appears in non-contiguous command segments")
            if previous_id is not None:
                closed.add(previous_id)
            order.append(decision_id)
            grouped[decision_id] = []
            previous_id = decision_id
        grouped[decision_id].append(step)
    return tuple((decision_id, tuple(grouped[decision_id])) for decision_id in order)


def _assemble_decision(
    episode: schema.RolloutEpisode,
    trace: schema.FlowSDETrace,
    steps: tuple[schema.RolloutStep, ...],
    *,
    observation_loader: ObservationLoader | None,
) -> PolicyDecisionReplay:
    indices = tuple(step.action_chunk_index for step in steps)
    if any(index is None for index in indices):  # pragma: no cover - RolloutStep invariant
        raise ValueError(f"decision {trace.decision_id!r} has a missing action_chunk_index")
    concrete_indices = tuple(int(index) for index in indices)
    if concrete_indices != tuple(range(len(concrete_indices))):
        raise ValueError(
            f"decision {trace.decision_id!r} must execute a unique contiguous chunk prefix starting at zero; "
            f"got {concrete_indices}"
        )

    record = flow_sde_codec.trace_to_transition_record(trace, device="cpu")
    if record.config.logprob_reduction == "none" or record.old_logprob.shape != (1,):
        raise ValueError(f"decision {trace.decision_id!r} must persist one scalar reduced old_logprob")
    horizon = record.valid_action_mask.shape[1]
    if concrete_indices[-1] >= horizon:
        raise ValueError(
            f"decision {trace.decision_id!r} action_chunk_index {concrete_indices[-1]} exceeds horizon {horizon}"
        )
    effective_mask = torch.zeros_like(record.valid_action_mask)
    for index in concrete_indices:
        effective_mask[:, index] = record.valid_action_mask[:, index]
        if not effective_mask[:, index].any():
            raise ValueError(
                f"decision {trace.decision_id!r} executed chunk index {index} is masked out by its Flow-SDE trace"
            )
    restricted = flow_sde.restrict_transition_to_executed_actions(record, effective_mask)

    first_step = steps[0]
    observation_reference = dict(first_step.observation)
    try:
        observation = (
            observation_reference if observation_loader is None else observation_loader(episode, first_step, trace)
        )
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"episode {episode.episode_id!r} decision {trace.decision_id!r} is missing its observation sidecar"
        ) from exc
    except observation_codec.ObservationArtifactMissingError as exc:
        raise FileNotFoundError(
            f"episode {episode.episode_id!r} decision {trace.decision_id!r} is missing its observation sidecar"
        ) from exc
    except observation_codec.ObservationArtifactError as exc:
        raise ValueError(
            f"episode {episode.episode_id!r} decision {trace.decision_id!r} has an invalid observation sidecar: {exc}"
        ) from exc
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"episode {episode.episode_id!r} decision {trace.decision_id!r} has an invalid observation sidecar: {exc}"
        ) from exc
    if observation is None:
        raise ValueError(f"observation_loader returned None for decision {trace.decision_id!r}")
    network_action_shape = _optional_episode_action_shape(
        episode,
        "collection_network_action_shape",
    )
    maximum_executed_action_shape = _optional_episode_action_shape(
        episode,
        "collection_maximum_executed_action_shape",
    )
    return PolicyDecisionReplay(
        decision_id=trace.decision_id,
        observation=observation,
        observation_reference=observation_reference,
        trace=trace,
        transition_record=restricted,
        policy_steps=steps,
        executed_chunk_indices=concrete_indices,
        network_action_shape=network_action_shape,
        maximum_executed_action_shape=maximum_executed_action_shape,
    )


def _optional_episode_action_shape(
    episode: schema.RolloutEpisode,
    name: str,
) -> tuple[int, int] | None:
    value = episode.metadata.get(name)
    if value is None:
        return None
    try:
        return _action_shape(value, name)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"episode {episode.episode_id!r} metadata {name} is invalid: {exc}") from exc


def _validate_replay_distribution(trajectories: Sequence[OnPolicyTrajectory]) -> None:
    expected: tuple[object, ...] | None = None
    for trajectory in trajectories:
        payload = trajectory.transition_payload
        if not isinstance(payload, TrajectoryReplayPayload):  # pragma: no cover - internal construction
            raise TypeError("assembled trajectory has an unexpected transition_payload type")
        for decision in payload.decisions:
            record = decision.transition_record
            signature = (
                decision.trace.sampler_version,
                decision.trace.preprocessing_version,
                decision.trace.action_normalization_id,
                _json_line(decision.trace.noise_config),
                record.config,
                record.chain_states.dtype,
                tuple(record.chain_states.shape[1:]),
            )
            if expected is None:
                expected = signature
            elif signature != expected:
                raise ValueError(
                    "rollout round mixes Flow-SDE sampler, preprocessing, normalization, noise, dtype, or shape"
                )


def _episode_from_collection_records(
    items: Sequence[tuple[int, Mapping[str, Any], _CollectionIdentity]],
    *,
    contract: _CollectionContract,
) -> schema.RolloutEpisode:
    first_identity = items[0][2]
    for line_number, _, identity in items[1:]:
        if identity != first_identity:
            raise ValueError(
                f"episode {first_identity.episode_id!r} changes rollout identity at JSONL line {line_number}"
            )

    attempt_records = [(line, record) for line, record, _ in items if record.get("record_type") == "attempt_started"]
    if len(attempt_records) != 1:
        raise ValueError(
            f"episode {first_identity.episode_id!r} requires exactly one attempt_started record, "
            f"got {len(attempt_records)}"
        )
    attempt_line, attempt = attempt_records[0]
    reset_id = attempt.get("reset_config_id", first_identity.initial_config_id)
    if reset_id != first_identity.initial_config_id:
        raise ValueError(f"episode {first_identity.episode_id!r} attempt reset_config_id disagrees with identity")
    initial_config = attempt.get(
        "initial_config_metadata",
        attempt.get("initial_config", {"reset_config_id": reset_id}),
    )
    if not isinstance(initial_config, Mapping):
        raise ValueError(f"episode {first_identity.episode_id!r} initial_config must be an object")

    terminal_records = [
        (line, record) for line, record, _ in items if record.get("record_type") in {"attempt_ended", "attempt_aborted"}
    ]
    if len(terminal_records) != 1:
        raise ValueError(
            f"episode {first_identity.episode_id!r} requires exactly one physical terminal record "
            f"(attempt_ended or attempt_aborted), got {len(terminal_records)}"
        )
    terminal_line, terminal_record = terminal_records[0]
    if terminal_record.get("record_type") == "attempt_aborted":
        raise ValueError(
            f"episode {first_identity.episode_id!r} was aborted at JSONL line {terminal_line} and is not trainable"
        )

    decisions: dict[str, PersistedPolicyDecision] = {}
    decision_observation_refs: dict[str, schema.JsonValue] = {}
    decision_chunk_keys: dict[str, tuple[int, int]] = {}
    for line_number, record, _ in items:
        if record.get("record_type") != "policy_decision":
            continue
        wire = record.get("tailrl_decision", record.get("tailrl"))
        if wire is None and "flow_sde_trace" in record:
            wire = record
        if not isinstance(wire, Mapping):
            raise ValueError(f"policy_decision at JSONL line {line_number} has no full tailrl decision")
        try:
            decision = parse_persisted_policy_decision(wire)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid policy_decision at JSONL line {line_number}: {exc}") from exc
        if decision.policy_version != first_identity.policy_version:
            raise ValueError(
                f"policy_decision {decision.decision_id!r} uses policy_version {decision.policy_version!r}, "
                f"expected {first_identity.policy_version!r}"
            )
        expected_action_layout = {
            "tailrl_network_action_horizon": contract.network_action_shape[0],
            "tailrl_network_action_dim": contract.network_action_shape[1],
            "tailrl_max_executed_action_horizon": contract.maximum_executed_action_shape[0],
            "tailrl_robot_action_dim": contract.maximum_executed_action_shape[1],
        }
        action_layout = record.get("action_layout")
        if not isinstance(action_layout, Mapping) or dict(action_layout) != expected_action_layout:
            raise ValueError(
                f"policy_decision {decision.decision_id!r} action_layout disagrees with collection_opened protocol lock"
            )
        if decision.network_action_shape != contract.network_action_shape:
            raise ValueError(
                f"policy_decision {decision.decision_id!r} network_action_shape "
                f"{decision.network_action_shape} disagrees with collection_opened layout "
                f"{contract.network_action_shape}"
            )
        if decision.maximum_executed_action_shape != contract.maximum_executed_action_shape:
            raise ValueError(
                f"policy_decision {decision.decision_id!r} maximum_executed_action_shape "
                f"{decision.maximum_executed_action_shape} disagrees with collection_opened layout "
                f"{contract.maximum_executed_action_shape}"
            )
        if decision.decision_id in decisions:
            raise ValueError(
                f"episode {first_identity.episode_id!r} contains duplicate policy_decision {decision.decision_id!r}"
            )
        decisions[decision.decision_id] = decision
        observation_ref = record.get("observation_ref")
        if not isinstance(observation_ref, Mapping):
            raise FileNotFoundError(
                f"policy_decision {decision.decision_id!r} is missing its lossless observation sidecar reference"
            )
        parsed_observation_ref = _observation_artifact_reference(
            observation_ref,
            context=f"policy_decision {decision.decision_id!r} at JSONL line {line_number}",
        )
        if parsed_observation_ref.kind != "policy_inference":
            raise ValueError(
                f"policy_decision {decision.decision_id!r} observation artifact kind must be 'policy_inference'"
            )
        decision_observation_refs[decision.decision_id] = dict(observation_ref)
        chunk_id = _required_nonnegative_int(record.get("policy_chunk_id"), "policy_chunk_id", line_number)
        generation = _required_nonnegative_int(
            record.get("policy_chunk_generation"),
            "policy_chunk_generation",
            line_number,
        )
        maximum_steps = _required_nonnegative_int(
            record.get("maximum_executed_steps"),
            "maximum_executed_steps",
            line_number,
        )
        if maximum_steps != decision.maximum_executed_action_shape[0]:
            raise ValueError(
                f"policy_decision {decision.decision_id!r} maximum_executed_steps disagrees with tailrl metadata"
            )
        decision_chunk_keys[decision.decision_id] = (generation, chunk_id)

    boundary_data, boundary_scoring_version, boundary_observation_ref = _collection_boundary(
        items,
        first_identity.episode_id,
    )
    boundary_reason, boundary_timestamp, intervention_id = boundary_data
    control_records = [(line, record) for line, record, _ in items if record.get("record_type") == "control_step"]
    if not control_records:
        raise ValueError(f"episode {first_identity.episode_id!r} has no control_step records")
    correction_reviews = _collection_correction_reviews(items, first_identity.episode_id)

    steps: list[schema.RolloutStep] = []
    intervention_latched = False
    chunks: dict[tuple[int, int], str] = {}
    human_intervention_ids: set[str] = set()
    for step_index, (line_number, record) in enumerate(control_records):
        try:
            source = schema.ControlSource(record.get("source"))
        except ValueError as exc:
            raise ValueError(f"control_step at JSONL line {line_number} has invalid source") from exc
        chunk_metadata = record.get("chunk_metadata")
        if chunk_metadata is None:
            chunk_metadata = {}
        if not isinstance(chunk_metadata, Mapping):
            raise ValueError(f"control_step at JSONL line {line_number} chunk_metadata must be an object")

        policy_decision_id: str | None = None
        action_chunk_index: int | None = None
        if source is schema.ControlSource.POLICY:
            policy_decision_id = _first_present(
                record,
                chunk_metadata,
                names=("policy_decision_id", "tailrl_decision_id", "decision_id"),
            )
            if not isinstance(policy_decision_id, str) or not policy_decision_id:
                raise ValueError(f"POLICY control_step at JSONL line {line_number} has no policy_decision_id")
            if policy_decision_id not in decisions:
                raise ValueError(
                    f"POLICY control_step at JSONL line {line_number} references missing full "
                    f"policy_decision {policy_decision_id!r}"
                )
            broker = chunk_metadata.get("action_chunk_broker", chunk_metadata)
            if not isinstance(broker, Mapping):
                raise ValueError(f"POLICY control_step at JSONL line {line_number} has invalid broker metadata")
            chunk_id = _required_nonnegative_int(broker.get("chunk_id"), "chunk_id", line_number)
            action_chunk_index = _required_nonnegative_int(
                _first_present(record, broker, names=("action_chunk_index", "chunk_index")),
                "chunk_index",
                line_number,
            )
            generation = _required_nonnegative_int(broker.get("generation"), "generation", line_number)
            chunk_key = (generation, chunk_id)
            if decision_chunk_keys[policy_decision_id] != chunk_key:
                raise ValueError(
                    f"POLICY control_step at JSONL line {line_number} broker chunk does not match "
                    f"policy_decision {policy_decision_id!r}"
                )
            previous_decision = chunks.setdefault(chunk_key, policy_decision_id)
            if previous_decision != policy_decision_id:
                raise ValueError(f"broker chunk {chunk_key} changes policy_decision_id at JSONL line {line_number}")
        observation_ref = _first_present(record, chunk_metadata, names=("observation_ref",))
        if observation_ref is None:
            raise FileNotFoundError(
                f"{source.value.upper()} control_step at JSONL line {line_number} is missing its "
                "lossless observation sidecar reference"
            )
        parsed_observation_ref = _observation_artifact_reference(
            observation_ref,
            context=f"{source.value.upper()} control_step at JSONL line {line_number}",
        )
        replay_observation_ref = observation_ref
        if policy_decision_id is not None:
            if parsed_observation_ref.kind != "policy_inference":
                raise ValueError(
                    f"POLICY control_step at JSONL line {line_number} observation artifact kind must be "
                    "'policy_inference'"
                )
            if observation_ref != decision_observation_refs[policy_decision_id]:
                raise ValueError(
                    f"POLICY control_step at JSONL line {line_number} observation_ref does not "
                    f"match policy_decision {policy_decision_id!r}"
                )
            replay_observation_ref = decision_observation_refs[policy_decision_id]
        elif source is schema.ControlSource.HUMAN:
            expected_kind = f"human_control_{first_identity.episode_id}"
            if parsed_observation_ref.kind != expected_kind:
                raise ValueError(
                    f"HUMAN control_step at JSONL line {line_number} observation artifact kind must be "
                    f"{expected_kind!r}"
                )
            if parsed_observation_ref.inference_index != step_index:
                raise ValueError(
                    f"HUMAN control_step at JSONL line {line_number} observation inference_index "
                    f"{parsed_observation_ref.inference_index} does not match control step index {step_index}"
                )
        observation: schema.JsonObject = {"observation_ref": replay_observation_ref}

        step_intervention_id = record.get("intervention_id")
        carries_intervention = source in {schema.ControlSource.HUMAN, schema.ControlSource.TRANSITION}
        if carries_intervention:
            if not isinstance(step_intervention_id, str) or not step_intervention_id:
                raise ValueError(
                    f"{source.value.upper()} control_step at JSONL line {line_number} has no intervention_id"
                )
            intervention_latched = True
        elif step_intervention_id is not None:
            raise ValueError(
                f"{source.value.upper()} control_step at JSONL line {line_number} must not carry intervention_id"
            )
        explicit_latch = record.get("ever_intervened", intervention_latched)
        if not isinstance(explicit_latch, bool):
            raise ValueError(f"control_step at JSONL line {line_number} ever_intervened must be boolean")
        if explicit_latch != intervention_latched:
            raise ValueError(
                f"control_step at JSONL line {line_number} ever_intervened disagrees with the observed takeover history"
            )
        correction_valid = record.get(
            "correction_valid",
            None if source is schema.ControlSource.HUMAN else False,
        )
        correction_exclusion_reason = record.get("correction_exclusion_reason")
        if source is schema.ControlSource.HUMAN:
            human_intervention_ids.add(step_intervention_id)
            review = correction_reviews.get(step_intervention_id)
            if review is not None:
                reviewed_valid, reviewed_reason = review
                if correction_valid is not None and correction_valid != reviewed_valid:
                    raise ValueError(
                        f"HUMAN control_step at JSONL line {line_number} conflicts with correction review "
                        f"for intervention {step_intervention_id!r}"
                    )
                if correction_exclusion_reason is not None and correction_exclusion_reason != reviewed_reason:
                    raise ValueError(
                        f"HUMAN control_step at JSONL line {line_number} exclusion reason conflicts with "
                        f"correction review for intervention {step_intervention_id!r}"
                    )
                correction_valid = reviewed_valid
                correction_exclusion_reason = reviewed_reason
        command_id = record.get("command_id")
        if isinstance(command_id, bool) or not isinstance(command_id, int | str):
            raise ValueError(f"control_step at JSONL line {line_number} has invalid command_id")
        try:
            step = schema.RolloutStep(
                step_index=step_index,
                command_id=str(command_id),
                observation_timestamp=record.get("observation_timestamp"),
                command_timestamp=record.get("command_timestamp"),
                control_source=source,
                observation=observation,
                executed_action=record.get("executed_command"),
                policy_decision_id=policy_decision_id,
                raw_policy_action=record.get("raw_prediction"),
                action_transform=record.get("action_conversion"),
                intervention_id=step_intervention_id,
                ever_intervened=intervention_latched,
                action_chunk_index=action_chunk_index,
                correction_valid=correction_valid,
                correction_exclusion_reason=correction_exclusion_reason,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid control_step at JSONL line {line_number}: {exc}") from exc
        steps.append(step)

    unknown_reviews = set(correction_reviews).difference(human_intervention_ids)
    if unknown_reviews:
        raise ValueError(
            f"episode {first_identity.episode_id!r} contains correction reviews for unknown HUMAN "
            f"intervention_id values: {sorted(unknown_reviews)}"
        )
    if boundary_reason is schema.TerminationReason.FIRST_INTERVENTION and intervention_id not in human_intervention_ids:
        raise ValueError(
            f"episode {first_identity.episode_id!r} first-intervention boundary does not match a HUMAN segment"
        )

    preceding_indices = [step.step_index for step in steps if step.command_timestamp <= boundary_timestamp + 1e-9]
    command_step_index = max(preceding_indices) if preceding_indices else None
    boundary = schema.AutonomousBoundary(
        reason=boundary_reason,
        timestamp=boundary_timestamp,
        command_step_index=command_step_index,
        intervention_id=intervention_id,
    )
    score = _collection_score(
        items,
        episode_id=first_identity.episode_id,
        boundary=boundary,
        default_scoring_version=boundary_scoring_version,
        boundary_observation_ref=boundary_observation_ref,
    )
    events: list[schema.RolloutEvent] = [
        schema.RolloutEvent(
            event_id=f"{first_identity.episode_id}/started",
            event_type=schema.RolloutEventType.EPISODE_STARTED,
            timestamp=_finite_record_timestamp(
                attempt.get("monotonic_timestamp"),
                "attempt_started.monotonic_timestamp",
                attempt_line,
            ),
        )
    ]
    if boundary.reason is schema.TerminationReason.FIRST_INTERVENTION:
        events.append(
            schema.RolloutEvent(
                event_id=f"{first_identity.episode_id}/takeover-effective",
                event_type=schema.RolloutEventType.TAKEOVER_EFFECTIVE,
                timestamp=boundary.timestamp,
                command_step_index=boundary.command_step_index,
                intervention_id=boundary.intervention_id,
            )
        )
    events.append(
        schema.RolloutEvent(
            event_id=f"{first_identity.episode_id}/autonomous-terminal",
            event_type=schema.RolloutEventType.AUTONOMOUS_TERMINATED,
            timestamp=boundary.timestamp,
            command_step_index=boundary.command_step_index,
            termination_reason=boundary.reason,
        )
    )
    events.sort(key=lambda event: event.timestamp)
    try:
        return schema.RolloutEpisode(
            round_id=first_identity.round_id,
            policy_version=first_identity.policy_version,
            group_id=first_identity.group_id,
            episode_id=first_identity.episode_id,
            initial_config_id=first_identity.initial_config_id,
            initial_config=dict(initial_config),
            steps=tuple(steps),
            events=tuple(events),
            flow_sde_traces=tuple(decision.trace for decision in decisions.values()),
            autonomous_boundary=boundary,
            score=score,
            metadata={
                "collection_group_member_index": first_identity.group_member_index,
                "collection_source": "jsonl_with_vla_observation_sidecar",
                "autonomous_boundary_observation_ref": boundary_observation_ref,
                "collection_network_action_shape": list(contract.network_action_shape),
                "collection_maximum_executed_action_shape": list(contract.maximum_executed_action_shape),
            },
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid assembled episode {first_identity.episode_id!r}: {exc}") from exc


def _collection_correction_reviews(
    items: Sequence[tuple[int, Mapping[str, Any], _CollectionIdentity]],
    episode_id: str,
) -> dict[str, tuple[bool, str | None]]:
    """Return append-only, last-review-wins correction quality."""

    reviews: dict[str, tuple[bool, str | None]] = {}
    revisions: dict[str, int] = {}
    for line_number, record, _ in items:
        if record.get("record_type") != "correction_reviewed":
            continue
        intervention = record.get("intervention")
        if not isinstance(intervention, Mapping):
            raise ValueError(f"correction_reviewed at JSONL line {line_number} has no intervention object")
        intervention_id = intervention.get("intervention_id")
        if not isinstance(intervention_id, str) or not intervention_id:
            raise ValueError(f"correction_reviewed at JSONL line {line_number} has no intervention_id")
        if "correction_valid" not in intervention:
            raise ValueError(f"correction_reviewed at JSONL line {line_number} is missing correction_valid")
        valid = intervention["correction_valid"]
        if not isinstance(valid, bool):
            raise ValueError(f"correction_reviewed at JSONL line {line_number} correction_valid must be boolean")
        exclusion_reason = intervention.get("exclusion_reason")
        if valid:
            if exclusion_reason is not None:
                raise ValueError(
                    f"correction_reviewed at JSONL line {line_number} marks a valid correction with an exclusion_reason"
                )
        elif not isinstance(exclusion_reason, str) or not exclusion_reason.strip():
            raise ValueError(
                f"correction_reviewed at JSONL line {line_number} marks an invalid correction without a "
                "non-empty exclusion_reason"
            )
        quality = (valid, exclusion_reason)
        revision_fields_present = any(
            name in record for name in ("review_revision", "replaces_review_revision", "replacement")
        )
        if revision_fields_present:
            revision = record.get("review_revision")
            if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
                raise ValueError(f"correction_reviewed at JSONL line {line_number} has invalid review_revision")
            expected_revision = revisions.get(intervention_id, 0) + 1
            if revision != expected_revision:
                raise ValueError(
                    f"episode {episode_id!r} correction review revision for {intervention_id!r} "
                    f"must be {expected_revision}, got {revision}"
                )
            expected_previous = None if revision == 1 else revision - 1
            if record.get("replaces_review_revision") != expected_previous:
                raise ValueError(f"correction_reviewed at JSONL line {line_number} has an invalid replacement link")
            if record.get("replacement") is not (revision > 1):
                raise ValueError(f"correction_reviewed at JSONL line {line_number} has an invalid replacement flag")
            revisions[intervention_id] = revision
        elif intervention_id in revisions:
            raise ValueError(
                f"episode {episode_id!r} mixes revisioned and legacy correction reviews for {intervention_id!r}"
            )
        reviews[intervention_id] = quality
    return reviews


def _observation_artifact_reference(
    value: Any,
    *,
    context: str,
) -> observation_codec.ObservationArtifactRef:
    if not isinstance(value, Mapping):
        raise ValueError(f"{context} observation reference must be an object")
    try:
        reference = observation_codec.ObservationArtifactRef.from_dict(value)
    except observation_codec.ObservationArtifactError as exc:
        raise ValueError(f"{context} has an invalid observation reference: {exc}") from exc
    if reference.codec_version != observation_codec.OBSERVATION_CODEC_VERSION:
        raise ValueError(f"{context} uses unsupported observation codec {reference.codec_version!r}")
    return reference


def _episode_observation_identity(episode: schema.RolloutEpisode) -> dict[str, schema.JsonValue]:
    member_index = episode.metadata.get("collection_group_member_index")
    if isinstance(member_index, bool) or not isinstance(member_index, int) or member_index < 0:
        raise ValueError(
            f"episode {episode.episode_id!r} has no valid collection_group_member_index for observation identity"
        )
    return {
        "round_id": episode.round_id,
        "policy_version": episode.policy_version,
        "group_id": episode.group_id,
        "episode_id": episode.episode_id,
        "initial_config_id": episode.initial_config_id,
        "member_index": member_index,
    }


def _validate_step_observation_reference(
    episode: schema.RolloutEpisode,
    step: schema.RolloutStep,
    reference: observation_codec.ObservationArtifactRef,
    *,
    policy_references: dict[str, observation_codec.ObservationArtifactRef],
) -> None:
    if step.control_source is schema.ControlSource.POLICY:
        if reference.kind != "policy_inference":
            raise ValueError("POLICY observation artifact kind must be 'policy_inference'")
        decision_id = step.policy_decision_id
        if decision_id is None:  # pragma: no cover - RolloutStep invariant
            raise ValueError("POLICY step has no policy_decision_id")
        previous = policy_references.setdefault(decision_id, reference)
        if previous != reference:
            raise ValueError(f"POLICY decision {decision_id!r} changes observation artifact within its executed chunk")
    elif step.control_source is schema.ControlSource.HUMAN:
        expected_kind = f"human_control_{episode.episode_id}"
        if reference.kind != expected_kind:
            raise ValueError(f"HUMAN observation artifact kind must be {expected_kind!r}")
        if reference.inference_index != step.step_index:
            raise ValueError(
                f"HUMAN observation inference_index {reference.inference_index} does not match "
                f"control step index {step.step_index}"
            )


def _collection_contract(
    records: Sequence[tuple[int, Mapping[str, Any]]],
) -> _CollectionContract:
    opened = [(line, record) for line, record in records if record.get("record_type") == "collection_opened"]
    if len(opened) != 1:
        raise ValueError(f"collection JSONL requires exactly one collection_opened record, got {len(opened)}")
    line_number, record = opened[0]

    def identifier(container: Mapping[str, Any], name: str) -> str:
        value = container.get(name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"collection_opened at JSONL line {line_number} has no {name}")
        return value.strip()

    group_size = _required_nonnegative_int(record.get("group_size"), "group_size", line_number)
    groups_per_round = _required_nonnegative_int(
        record.get("groups_per_round"),
        "groups_per_round",
        line_number,
    )
    if group_size < 2:
        raise ValueError("collection_opened group_size must be at least 2")
    if groups_per_round < 1:
        raise ValueError("collection_opened groups_per_round must be positive")
    protocol = record.get("tailrl_protocol")
    if not isinstance(protocol, Mapping):
        raise ValueError(f"collection_opened at JSONL line {line_number} has no tailrl_protocol object")
    if protocol.get("tailrl_backend") != "flow_sde":
        raise ValueError("collection_opened tailrl_protocol requires tailrl_backend='flow_sde'")
    round_id = identifier(record, "round_id")
    policy_version = identifier(record, "policy_version")
    protocol_policy_version = identifier(protocol, "policy_version")
    if protocol_policy_version != policy_version:
        raise ValueError("collection_opened tailrl_protocol policy_version disagrees with the round policy_version")
    layout_fields = {
        "tailrl_network_action_horizon": 50,
        "tailrl_network_action_dim": 32,
        "tailrl_max_executed_action_horizon": None,
        "tailrl_robot_action_dim": 14,
    }
    parsed_layout: dict[str, int] = {}
    for name, fixed_value in layout_fields.items():
        value = _required_nonnegative_int(protocol.get(name), name, line_number)
        if fixed_value is not None and value != fixed_value:
            raise ValueError(f"collection_opened tailrl_protocol {name} must be {fixed_value}, got {value}")
        parsed_layout[name] = value
    execution_horizon = parsed_layout["tailrl_max_executed_action_horizon"]
    if not 1 <= execution_horizon <= 25:
        raise ValueError("collection_opened tailrl_max_executed_action_horizon must be in [1, 25]")
    action_layout = record.get("action_layout")
    if not isinstance(action_layout, Mapping):
        raise ValueError("collection_opened requires an action_layout object")
    if dict(action_layout) != parsed_layout:
        raise ValueError("collection_opened action_layout disagrees with its flat tailrl_protocol layout")
    return _CollectionContract(
        round_id=round_id,
        policy_version=policy_version,
        group_size=group_size,
        groups_per_round=groups_per_round,
        scoring_version=identifier(record, "scoring_version"),
        preprocessing_version=identifier(protocol, "preprocessing_version"),
        action_normalization_id=identifier(protocol, "action_normalization_id"),
        sampler_version=identifier(protocol, "sampler_version"),
        network_action_shape=(
            parsed_layout["tailrl_network_action_horizon"],
            parsed_layout["tailrl_network_action_dim"],
        ),
        maximum_executed_action_shape=(
            execution_horizon,
            parsed_layout["tailrl_robot_action_dim"],
        ),
    )


def _validate_collection_contract(
    episodes: Sequence[schema.RolloutEpisode],
    contract: _CollectionContract,
) -> None:
    for episode in episodes:
        if episode.round_id != contract.round_id:
            raise ValueError(f"episode {episode.episode_id!r} round_id disagrees with collection_opened protocol lock")
        if episode.policy_version != contract.policy_version:
            raise ValueError(
                f"episode {episode.episode_id!r} policy_version disagrees with collection_opened protocol lock"
            )
        if episode.score is not None and episode.score.scoring_version != contract.scoring_version:
            raise ValueError(
                f"episode {episode.episode_id!r} scoring_version disagrees with collection_opened protocol lock"
            )
        for trace in episode.flow_sde_traces:
            actual = (
                trace.preprocessing_version,
                trace.action_normalization_id,
                trace.sampler_version,
            )
            expected = (
                contract.preprocessing_version,
                contract.action_normalization_id,
                contract.sampler_version,
            )
            if actual != expected:
                raise ValueError(
                    f"episode {episode.episode_id!r} decision {trace.decision_id!r} disagrees with "
                    "collection_opened preprocessing/normalization/sampler protocol lock"
                )


def _collection_identity(record: Mapping[str, Any], *, line_number: int) -> _CollectionIdentity:
    identity_data = record.get("rollout_identity", record)
    if not isinstance(identity_data, Mapping):
        raise ValueError(f"rollout_identity at JSONL line {line_number} must be an object")

    def identifier(name: str, *aliases: str) -> str:
        value = _first_present(identity_data, record, names=(name, *aliases))
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"identity-bearing record at JSONL line {line_number} has no {name}")
        return value

    member = _first_present(
        identity_data,
        record,
        names=("group_member_index", "member_index", "group_member"),
    )
    member_index = _required_nonnegative_int(member, "group_member_index", line_number)
    return _CollectionIdentity(
        round_id=identifier("round_id"),
        policy_version=identifier("policy_version"),
        group_id=identifier("group_id"),
        episode_id=identifier("episode_id"),
        initial_config_id=identifier("initial_config_id", "reset_config_id"),
        group_member_index=member_index,
    )


def _collection_boundary(
    items: Sequence[tuple[int, Mapping[str, Any], _CollectionIdentity]],
    episode_id: str,
) -> tuple[
    tuple[schema.TerminationReason, float, str | None],
    str,
    dict[str, schema.JsonValue],
]:
    candidates: list[
        tuple[
            schema.TerminationReason,
            float,
            str | None,
            str,
            dict[str, schema.JsonValue],
        ]
    ] = []
    for line_number, record, _ in items:
        record_type = record.get("record_type")
        if record_type == "autonomous_boundary_sealed":
            value = record.get("boundary")
        elif record_type == "attempt_ended":
            value = record.get("autonomous_boundary")
        else:
            continue
        if not isinstance(value, Mapping):
            raise ValueError(f"boundary record at JSONL line {line_number} has no boundary object")
        reason = _termination_reason(value.get("reason"), line_number=line_number)
        timestamp = _finite_record_timestamp(value.get("timestamp"), "boundary.timestamp", line_number)
        intervention_id = value.get("intervention_id")
        if intervention_id is not None and not isinstance(intervention_id, str):
            raise ValueError(f"boundary intervention_id at JSONL line {line_number} must be a string")
        scoring_version = record.get("scoring_version")
        if not isinstance(scoring_version, str) or not scoring_version:
            raise ValueError(f"boundary record at JSONL line {line_number} has no scoring_version")
        command_seq = _required_nonnegative_int(
            value.get("command_seq"),
            "boundary.command_seq",
            line_number,
        )
        observation_ref = record.get("autonomous_boundary_observation_ref")
        parsed_ref = _observation_artifact_reference(
            observation_ref,
            context=f"autonomous boundary at JSONL line {line_number}",
        )
        expected_kind = f"autonomous_boundary_{episode_id}"
        if parsed_ref.kind != expected_kind:
            raise ValueError(f"autonomous boundary at JSONL line {line_number} artifact kind must be {expected_kind!r}")
        if parsed_ref.inference_index != command_seq:
            raise ValueError(
                f"autonomous boundary at JSONL line {line_number} observation index "
                f"{parsed_ref.inference_index} does not match command_seq {command_seq}"
            )
        candidates.append((reason, timestamp, intervention_id, scoring_version, dict(observation_ref)))
    if not candidates:
        raise ValueError(f"episode {episode_id!r} has no sealed autonomous boundary")
    first = candidates[0]
    for candidate in candidates[1:]:
        if candidate != first:
            raise ValueError(f"episode {episode_id!r} contains conflicting autonomous boundary records")
    return first[:3], first[3], first[4]


def _collection_score(
    items: Sequence[tuple[int, Mapping[str, Any], _CollectionIdentity]],
    *,
    episode_id: str,
    boundary: schema.AutonomousBoundary,
    default_scoring_version: str,
    boundary_observation_ref: Mapping[str, schema.JsonValue],
) -> schema.EpisodeScore:
    annotations = [(line, record) for line, record, _ in items if record.get("record_type") == "terminal_annotation"]
    ended = [record for _, record, _ in items if record.get("record_type") == "attempt_ended"]
    assisted_success = bool(ended[-1].get("assisted_success", False)) if ended else False
    if not annotations:
        aborted = any(record.get("record_type") == "attempt_aborted" for _, record, _ in items)
        status = schema.AnnotationStatus.INVALID if aborted else schema.AnnotationStatus.PENDING
        return schema.EpisodeScore(
            annotation_status=status,
            scoring_version=default_scoring_version,
            assisted_success=assisted_success,
        )

    line_number, record = annotations[-1]
    annotation = record.get("annotation")
    if not isinstance(annotation, Mapping):
        raise ValueError(f"terminal_annotation at JSONL line {line_number} has no annotation object")
    scoring_version = annotation.get("scoring_version")
    if scoring_version != default_scoring_version:
        raise ValueError(f"episode {episode_id!r} annotation scoring_version does not match its autonomous boundary")
    annotation_ref = annotation.get("autonomous_boundary_observation_ref")
    event_ref = record.get("autonomous_boundary_observation_ref")
    if annotation_ref != boundary_observation_ref or event_ref != boundary_observation_ref:
        raise ValueError(
            f"episode {episode_id!r} annotation does not reference the frozen autonomous boundary observation"
        )
    reward = annotation.get("reward")
    if isinstance(reward, bool) or not isinstance(reward, int | float) or not math.isfinite(reward):
        raise ValueError(f"terminal_annotation at JSONL line {line_number} has an invalid autonomous reward")
    reward = float(reward)
    boundary_timestamp = _finite_record_timestamp(
        annotation.get("autonomous_boundary_timestamp"),
        "annotation.autonomous_boundary_timestamp",
        line_number,
    )
    if not math.isclose(boundary_timestamp, boundary.timestamp, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"episode {episode_id!r} annotation does not score the frozen autonomous boundary")
    annotated_at = _finite_record_timestamp(annotation.get("annotated_at"), "annotation.annotated_at", line_number)
    return schema.EpisodeScore(
        annotation_status=schema.AnnotationStatus.ANNOTATED,
        scoring_version=scoring_version,
        r_autonomous=reward,
        autonomous_success=math.isclose(reward, 1.0, rel_tol=0.0, abs_tol=1e-9),
        assisted_success=assisted_success,
        score_timestamp=boundary.timestamp,
        annotation_timestamp=annotated_at,
    )


def _termination_reason(value: Any, *, line_number: int) -> schema.TerminationReason:
    aliases = {
        "first_human": schema.TerminationReason.FIRST_INTERVENTION,
        "failure": schema.TerminationReason.TASK_FAILURE,
        "device_interruption": schema.TerminationReason.DEVICE_TRUNCATION,
        "operator_stop": schema.TerminationReason.DATA_TRUNCATION,
    }
    if value in aliases:
        return aliases[value]
    try:
        return schema.TerminationReason(value)
    except ValueError as exc:
        raise ValueError(f"boundary at JSONL line {line_number} has unsupported reason {value!r}") from exc


def _read_collection_records(path: Path) -> tuple[tuple[int, Mapping[str, Any]], ...]:
    if not path.is_file():
        raise FileNotFoundError(f"collection JSONL does not exist: {path}")
    records: list[tuple[int, Mapping[str, Any]]] = []
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw_line.strip():
            raise ValueError(f"malformed collection JSONL at line {line_number}: blank line")
        try:
            value = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"malformed collection JSONL at line {line_number}: {exc.msg}") from exc
        if not isinstance(value, Mapping):
            raise ValueError(f"malformed collection JSONL at line {line_number}: record must be an object")
        records.append((line_number, value))
    return tuple(records)


def _action_shape(value: Any, name: str) -> tuple[int, int]:
    if not isinstance(value, Sequence) or isinstance(value, str | bytes) or len(value) != 2:
        raise ValueError(f"{name} must be [horizon, action_dim]")
    result = []
    for dimension in value:
        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0:
            raise ValueError(f"{name} dimensions must be positive integers")
        result.append(dimension)
    return result[0], result[1]


def _matrix_shape(value: schema.JsonValue, name: str) -> tuple[int, int]:
    if not isinstance(value, list) or not value or not all(isinstance(row, list) for row in value):
        raise ValueError(f"{name} must be a non-empty rank-2 array")
    widths = {len(row) for row in value}
    if len(widths) != 1 or next(iter(widths)) <= 0:
        raise ValueError(f"{name} must be a rectangular non-empty rank-2 array")
    return len(value), next(iter(widths))


def _first_present(first: Mapping[str, Any], second: Mapping[str, Any], *, names: Sequence[str]) -> Any:
    for name in names:
        if name in first:
            return first[name]
        if name in second:
            return second[name]
    return None


def _required_nonnegative_int(value: Any, name: str, line_number: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} at JSONL line {line_number} must be a non-negative integer")
    return value


def _finite_record_timestamp(value: Any, name: str, line_number: int) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} at JSONL line {line_number} must be a finite non-negative number")
    return float(value)


def _episode_from_envelope(
    envelope: Mapping[str, Any],
    *,
    line_number: int,
    sidecar_dir: Path,
) -> schema.RolloutEpisode:
    if envelope.get("format_version") != ROLLOUT_EPISODE_ENVELOPE_VERSION:
        raise ValueError(f"unsupported rollout envelope format at JSONL line {line_number}")
    episode_id = envelope.get("episode_id")
    if not isinstance(episode_id, str) or not episode_id.strip():
        raise ValueError(f"rollout envelope at JSONL line {line_number} has no episode_id")
    episode_data = envelope.get("episode")
    if not isinstance(episode_data, Mapping):
        raise ValueError(f"rollout envelope for {episode_id!r} has no episode object")
    inline_traces = episode_data.get("flow_sde_traces")
    if inline_traces not in (None, []):
        raise ValueError(f"episode {episode_id!r} must keep Flow-SDE traces only in its sidecar")

    sidecar_name = envelope.get("flow_sde_sidecar")
    if (
        not isinstance(sidecar_name, str)
        or not sidecar_name
        or Path(sidecar_name).name != sidecar_name
        or Path(sidecar_name).is_absolute()
    ):
        raise ValueError(f"episode {episode_id!r} has an unsafe or missing Flow-SDE sidecar name")
    sidecar_path = sidecar_dir / sidecar_name
    if not sidecar_path.is_file():
        raise FileNotFoundError(f"episode {episode_id!r} is missing Flow-SDE sidecar: {sidecar_path}")
    try:
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"episode {episode_id!r} has a malformed Flow-SDE sidecar: {sidecar_path}") from exc
    if not isinstance(sidecar, Mapping):
        raise ValueError(f"episode {episode_id!r} Flow-SDE sidecar must be an object")
    if sidecar.get("format_version") != FLOW_SDE_SIDECAR_VERSION:
        raise ValueError(f"episode {episode_id!r} has an unsupported Flow-SDE sidecar format")
    if sidecar.get("episode_id") != episode_id:
        raise ValueError(f"episode {episode_id!r} does not match its Flow-SDE sidecar episode_id")
    trace_data = sidecar.get("flow_sde_traces")
    if not isinstance(trace_data, list):
        raise ValueError(f"episode {episode_id!r} Flow-SDE sidecar has no trace list")

    merged = dict(episode_data)
    merged["flow_sde_traces"] = trace_data
    if merged.get("episode_id") != episode_id:
        raise ValueError(f"rollout envelope episode_id does not match episode body for {episode_id!r}")
    try:
        return schema.RolloutEpisode.from_dict(merged)
    except (TypeError, ValueError, KeyError) as exc:
        raise ValueError(f"invalid rollout episode {episode_id!r} at JSONL line {line_number}: {exc}") from exc


def _scan_episode_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw_line.strip():
            raise ValueError(f"malformed collection JSONL at line {line_number}: blank line")
        try:
            record = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"malformed collection JSONL at line {line_number}: {exc.msg}") from exc
        if not isinstance(record, Mapping):
            raise ValueError(f"malformed collection JSONL at line {line_number}: record must be an object")
        if record.get("record_type") != ROLLOUT_EPISODE_RECORD_TYPE:
            continue
        episode_id = record.get("episode_id")
        if not isinstance(episode_id, str) or not episode_id:
            raise ValueError(f"rollout envelope at line {line_number} has no episode_id")
        if episode_id in ids:
            raise ValueError(f"duplicate episode_id {episode_id!r} in collection JSONL")
        ids.add(episode_id)
    return ids


def _sidecar_directory(jsonl_path: Path, sidecar_dir: str | os.PathLike[str] | None) -> Path:
    if sidecar_dir is None:
        return jsonl_path.parent / f"{jsonl_path.name}.sidecars"
    return Path(sidecar_dir).expanduser().resolve(strict=False)


def _sidecar_name(episode_id: str) -> str:
    digest = hashlib.sha256(episode_id.encode("utf-8")).hexdigest()
    return f"episode-{digest}.flow_sde.json"


def _json_line(value: object) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise ValueError("rollout persistence payload is not strict JSON") from exc


def _atomic_create_text(path: Path, value: str) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"refusing to overwrite existing rollout data: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.tmp-", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as stream:
            stream.write(value)
            stream.flush()
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"refusing to overwrite existing rollout data: {path}")
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


__all__ = [
    "FLOW_SDE_SIDECAR_VERSION",
    "ROLLOUT_EPISODE_ENVELOPE_VERSION",
    "ROLLOUT_EPISODE_RECORD_TYPE",
    "AssembledOnPolicyRound",
    "ObservationLoader",
    "ObservationReferenceLoader",
    "PersistedPolicyDecision",
    "PolicyDecisionReplay",
    "TrajectoryReplayPayload",
    "ValidatedRolloutRound",
    "assemble_on_policy_round",
    "assemble_on_policy_trajectory",
    "load_and_assemble_collection_round",
    "load_collection_boundary_observations",
    "load_collection_episodes",
    "load_collection_observations",
    "load_rollout_jsonl",
    "parse_persisted_policy_decision",
    "save_rollout_jsonl",
    "validate_rollout_round",
]
