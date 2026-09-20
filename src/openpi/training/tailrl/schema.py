"""JSON-safe rollout records and strict TailRL group validation.

The rollout identity is deliberately a compound key.  ``group_id`` alone is
not sufficient because a named reset configuration may be reused in another
round or by another policy version.  Raw physical recording may continue
after intervention, while ``autonomous_boundary`` permanently identifies the
state that is eligible for TailRL scoring.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from dataclasses import replace
from enum import StrEnum
import math
from typing import Any, TypeAlias

JsonValue: TypeAlias = bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"] | None
JsonObject: TypeAlias = dict[str, JsonValue]

ROLLOUT_SCHEMA_VERSION = "tailrl_rollout_v1"
STAGED_TERMINAL_V1_SCORING_VERSION = "staged_terminal_v1"
BINARY_V1_SCORING_VERSION = "binary_v1"
STAGED_TERMINAL_V1_REWARDS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
FLOW_SDE_BACKEND_RECORD_FIELDS = frozenset(
    {
        "config",
        "chain_states",
        "step_index",
        "time_grid",
        "time",
        "next_time",
        "dt",
        "noise_scale",
        "transition_std",
        "transition_mean",
        "noise_method",
        "valid_action_mask",
        "old_logprob_per_action",
        "old_logprob",
    }
)


class ControlSource(StrEnum):
    """Source of the command that was actually sent to the robot."""

    POLICY = "policy"
    HUMAN = "human"
    TRANSITION = "transition"
    RESET = "reset"
    STOPPED = "stopped"


class RolloutEventType(StrEnum):
    """Auditable episode events; requests and effective switches are distinct."""

    EPISODE_STARTED = "episode_started"
    TAKEOVER_REQUESTED = "takeover_requested"
    TAKEOVER_EFFECTIVE = "takeover_effective"
    POLICY_RETURN_REQUESTED = "policy_return_requested"
    POLICY_RETURN_EFFECTIVE = "policy_return_effective"
    AUTONOMOUS_TERMINATED = "autonomous_terminated"
    ANNOTATION_SUBMITTED = "annotation_submitted"
    EPISODE_STOPPED = "episode_stopped"
    DEVICE_INTERRUPTED = "device_interrupted"


class TerminationReason(StrEnum):
    """Why the autonomous TailRL attempt ended."""

    SUCCESS = "success"
    TASK_FAILURE = "task_failure"
    TIMEOUT = "timeout"
    FIRST_INTERVENTION = "first_intervention"
    DEVICE_TRUNCATION = "device_truncation"
    DATA_TRUNCATION = "data_truncation"


class AnnotationStatus(StrEnum):
    """Whether the autonomous boundary has a usable task score."""

    PENDING = "pending"
    ANNOTATED = "annotated"
    INVALID = "invalid"


def _identifier(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _finite_timestamp(value: float, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{field_name} must be a finite number")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{field_name} must be finite and non-negative")
    return result


def _finite_number(value: float, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{field_name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field_name} must be finite")
    return result


def _copy_json(value: Any, field_name: str = "value") -> JsonValue:
    """Validate and detach a JSON value, rejecting JSON's non-finite extension."""

    if value is None or isinstance(value, bool | str):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{field_name} contains NaN or Inf")
        return value
    if isinstance(value, list | tuple):
        return [_copy_json(item, f"{field_name}[{index}]") for index, item in enumerate(value)]
    if isinstance(value, Mapping):
        result: JsonObject = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{field_name} contains a non-string object key")
            result[key] = _copy_json(item, f"{field_name}.{key}")
        return result
    raise TypeError(f"{field_name} is not JSON serializable: {type(value).__name__}")


def _copy_json_object(value: Mapping[str, Any], field_name: str) -> JsonObject:
    result = _copy_json(value, field_name)
    if not isinstance(result, dict):  # pragma: no cover - narrowed by the public type
        raise TypeError(f"{field_name} must be a JSON object")
    return result


def _is_boolean_tree(value: JsonValue) -> bool:
    if isinstance(value, bool):
        return True
    return isinstance(value, list) and bool(value) and all(_is_boolean_tree(item) for item in value)


def _boolean_tree_any(value: JsonValue) -> bool:
    if isinstance(value, bool):
        return value
    return isinstance(value, list) and any(_boolean_tree_any(item) for item in value)


def _require_keys(data: Mapping[str, Any], required: set[str], type_name: str) -> None:
    missing = required.difference(data)
    if missing:
        raise ValueError(f"{type_name} is missing required fields: {sorted(missing)}")


@dataclass(frozen=True)
class RolloutGroupKey:
    """Collision-safe identity used for grouping and advantage assignment."""

    round_id: str
    policy_version: str
    group_id: str
    initial_config_id: str

    def __post_init__(self) -> None:
        for name in ("round_id", "policy_version", "group_id", "initial_config_id"):
            _identifier(getattr(self, name), name)

    def to_dict(self) -> dict[str, str]:
        return {
            "round_id": self.round_id,
            "policy_version": self.policy_version,
            "group_id": self.group_id,
            "initial_config_id": self.initial_config_id,
        }


@dataclass(frozen=True)
class FlowSDETransition:
    """One saved stochastic denoising transition used to recompute log-prob."""

    denoising_step: int
    latent_before: JsonValue
    latent_after: JsonValue
    sampled_noise: JsonValue
    old_logprob: float
    transition_metadata: JsonObject | None = None

    def __post_init__(self) -> None:
        if isinstance(self.denoising_step, bool) or not isinstance(self.denoising_step, int):
            raise TypeError("denoising_step must be an integer")
        if self.denoising_step < 0:
            raise ValueError("denoising_step must be non-negative")
        object.__setattr__(self, "latent_before", _copy_json(self.latent_before, "latent_before"))
        object.__setattr__(self, "latent_after", _copy_json(self.latent_after, "latent_after"))
        object.__setattr__(self, "sampled_noise", _copy_json(self.sampled_noise, "sampled_noise"))
        object.__setattr__(self, "old_logprob", _finite_number(self.old_logprob, "old_logprob"))
        metadata = {} if self.transition_metadata is None else self.transition_metadata
        object.__setattr__(self, "transition_metadata", _copy_json_object(metadata, "transition_metadata"))

    def to_dict(self) -> JsonObject:
        return {
            "denoising_step": self.denoising_step,
            "latent_before": _copy_json(self.latent_before),
            "latent_after": _copy_json(self.latent_after),
            "sampled_noise": _copy_json(self.sampled_noise),
            "old_logprob": self.old_logprob,
            "transition_metadata": _copy_json(self.transition_metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FlowSDETransition:
        _require_keys(
            data,
            {"denoising_step", "latent_before", "latent_after", "sampled_noise", "old_logprob"},
            cls.__name__,
        )
        return cls(
            denoising_step=data["denoising_step"],
            latent_before=data["latent_before"],
            latent_after=data["latent_after"],
            sampled_noise=data["sampled_noise"],
            old_logprob=data["old_logprob"],
            transition_metadata=data.get("transition_metadata"),
        )


@dataclass(frozen=True)
class FlowSDETrace:
    """Sampling record for one policy decision/action chunk.

    The trace keeps the original stochastic transitions instead of attempting
    to reconstruct a new denoising chain from the final action.  Backend-owned
    options live in ``noise_config`` but the probability-bearing fields remain
    explicit and validated. ``backend_record`` is the JSON wire form of the
    full sampler record, including the entire denoising chain. Tensor/NPZ
    encoding belongs to the model adapter, not this CPU-only protocol module.
    """

    decision_id: str
    observation_timestamp: float
    sampler_version: str
    preprocessing_version: str
    action_normalization_id: str
    noise_config: JsonObject
    predicted_action_chunk: JsonValue
    executed_action_mask: JsonValue
    backend_record: JsonObject
    transitions: tuple[FlowSDETransition, ...]

    def __post_init__(self) -> None:
        _identifier(self.decision_id, "decision_id")
        object.__setattr__(
            self, "observation_timestamp", _finite_timestamp(self.observation_timestamp, "observation_timestamp")
        )
        for name in ("sampler_version", "preprocessing_version", "action_normalization_id"):
            _identifier(getattr(self, name), name)
        object.__setattr__(self, "noise_config", _copy_json_object(self.noise_config, "noise_config"))
        object.__setattr__(
            self, "predicted_action_chunk", _copy_json(self.predicted_action_chunk, "predicted_action_chunk")
        )
        object.__setattr__(self, "executed_action_mask", _copy_json(self.executed_action_mask, "executed_action_mask"))
        if not isinstance(self.predicted_action_chunk, list) or not self.predicted_action_chunk:
            raise ValueError("predicted_action_chunk must be a non-empty JSON array")
        if not isinstance(self.executed_action_mask, list) or not self.executed_action_mask:
            raise ValueError("executed_action_mask must be a non-empty JSON boolean array")
        if len(self.predicted_action_chunk) != len(self.executed_action_mask):
            raise ValueError("executed_action_mask must match the action chunk horizon")
        if not _is_boolean_tree(self.executed_action_mask) or not _boolean_tree_any(self.executed_action_mask):
            raise ValueError("executed_action_mask must contain only booleans and select at least one action")
        object.__setattr__(self, "backend_record", _copy_json_object(self.backend_record, "backend_record"))
        missing_backend_fields = FLOW_SDE_BACKEND_RECORD_FIELDS.difference(self.backend_record)
        if missing_backend_fields:
            raise ValueError(
                f"Flow-SDE backend_record is missing probability-bearing fields: {sorted(missing_backend_fields)}"
            )
        object.__setattr__(self, "transitions", tuple(self.transitions))
        if not self.transitions:
            raise ValueError("Flow-SDE trace must contain at least one transition")
        if not all(isinstance(item, FlowSDETransition) for item in self.transitions):
            raise TypeError("transitions must contain FlowSDETransition records")
        step_ids = [item.denoising_step for item in self.transitions]
        if len(step_ids) != len(set(step_ids)):
            raise ValueError("Flow-SDE trace contains duplicate denoising_step values")

    def to_dict(self) -> JsonObject:
        return {
            "decision_id": self.decision_id,
            "observation_timestamp": self.observation_timestamp,
            "sampler_version": self.sampler_version,
            "preprocessing_version": self.preprocessing_version,
            "action_normalization_id": self.action_normalization_id,
            "noise_config": _copy_json(self.noise_config),
            "predicted_action_chunk": _copy_json(self.predicted_action_chunk),
            "executed_action_mask": _copy_json(self.executed_action_mask),
            "backend_record": _copy_json(self.backend_record),
            "transitions": [item.to_dict() for item in self.transitions],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FlowSDETrace:
        required = {
            "decision_id",
            "observation_timestamp",
            "sampler_version",
            "preprocessing_version",
            "action_normalization_id",
            "noise_config",
            "predicted_action_chunk",
            "executed_action_mask",
            "backend_record",
            "transitions",
        }
        _require_keys(data, required, cls.__name__)
        return cls(
            decision_id=data["decision_id"],
            observation_timestamp=data["observation_timestamp"],
            sampler_version=data["sampler_version"],
            preprocessing_version=data["preprocessing_version"],
            action_normalization_id=data["action_normalization_id"],
            noise_config=data["noise_config"],
            predicted_action_chunk=data["predicted_action_chunk"],
            executed_action_mask=data["executed_action_mask"],
            backend_record=data["backend_record"],
            transitions=tuple(FlowSDETransition.from_dict(item) for item in data["transitions"]),
        )


@dataclass(frozen=True)
class RolloutStep:
    """One command actually executed by the control loop."""

    step_index: int
    command_id: str
    observation_timestamp: float
    command_timestamp: float
    control_source: ControlSource
    observation: JsonObject
    executed_action: JsonValue
    policy_decision_id: str | None = None
    raw_policy_action: JsonValue = None
    action_transform: JsonObject | None = None
    intervention_id: str | None = None
    ever_intervened: bool = False
    action_chunk_index: int | None = None
    # ``None`` means that a HUMAN segment has not been quality-reviewed yet.
    # Only an explicit ``True`` is eligible for correction SFT.
    correction_valid: bool | None = False
    correction_exclusion_reason: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.step_index, bool) or not isinstance(self.step_index, int):
            raise TypeError("step_index must be an integer")
        if self.step_index < 0:
            raise ValueError("step_index must be non-negative")
        _identifier(self.command_id, "command_id")
        object.__setattr__(
            self, "observation_timestamp", _finite_timestamp(self.observation_timestamp, "observation_timestamp")
        )
        object.__setattr__(self, "command_timestamp", _finite_timestamp(self.command_timestamp, "command_timestamp"))
        if self.command_timestamp < self.observation_timestamp:
            raise ValueError("command_timestamp cannot precede observation_timestamp")
        object.__setattr__(self, "control_source", ControlSource(self.control_source))
        object.__setattr__(self, "observation", _copy_json_object(self.observation, "observation"))
        object.__setattr__(self, "executed_action", _copy_json(self.executed_action, "executed_action"))
        object.__setattr__(self, "raw_policy_action", _copy_json(self.raw_policy_action, "raw_policy_action"))
        transform = {} if self.action_transform is None else self.action_transform
        object.__setattr__(self, "action_transform", _copy_json_object(transform, "action_transform"))
        if not isinstance(self.ever_intervened, bool):
            raise TypeError("ever_intervened must be boolean")
        if self.policy_decision_id is not None:
            _identifier(self.policy_decision_id, "policy_decision_id")
        if self.intervention_id is not None:
            _identifier(self.intervention_id, "intervention_id")
        if self.action_chunk_index is not None:
            if isinstance(self.action_chunk_index, bool) or not isinstance(self.action_chunk_index, int):
                raise TypeError("action_chunk_index must be an integer or None")
            if self.action_chunk_index < 0:
                raise ValueError("action_chunk_index must be non-negative")
        if self.correction_valid is not None and not isinstance(self.correction_valid, bool):
            raise TypeError("correction_valid must be boolean or None")
        if self.correction_exclusion_reason is not None:
            _identifier(self.correction_exclusion_reason, "correction_exclusion_reason")
        if self.control_source is ControlSource.POLICY and self.policy_decision_id is None:
            raise ValueError("POLICY steps must reference policy_decision_id")
        if self.control_source is ControlSource.POLICY and self.action_chunk_index is None:
            raise ValueError("POLICY steps must reference action_chunk_index")
        if self.control_source is not ControlSource.POLICY and self.policy_decision_id is not None:
            raise ValueError("only POLICY steps may reference policy_decision_id")
        if self.control_source is not ControlSource.POLICY and self.action_chunk_index is not None:
            raise ValueError("only POLICY steps may reference action_chunk_index")
        if self.control_source is ControlSource.HUMAN and self.intervention_id is None:
            raise ValueError("HUMAN steps must reference intervention_id")
        if self.control_source is ControlSource.HUMAN and not self.ever_intervened:
            raise ValueError("HUMAN steps must set ever_intervened")
        if self.intervention_id is not None and not self.ever_intervened:
            raise ValueError("a step with intervention_id must set ever_intervened")
        if self.correction_valid and self.control_source is not ControlSource.HUMAN:
            raise ValueError("only HUMAN steps may be valid correction supervision")
        if self.correction_valid and self.correction_exclusion_reason is not None:
            raise ValueError("a valid correction cannot have correction_exclusion_reason")
        if self.correction_valid is None and self.control_source is not ControlSource.HUMAN:
            raise ValueError("only HUMAN steps may have pending correction review")
        if self.correction_valid is None and self.correction_exclusion_reason is not None:
            raise ValueError("pending correction review cannot have correction_exclusion_reason")

    def to_dict(self) -> JsonObject:
        return {
            "step_index": self.step_index,
            "command_id": self.command_id,
            "observation_timestamp": self.observation_timestamp,
            "command_timestamp": self.command_timestamp,
            "control_source": self.control_source.value,
            "observation": _copy_json(self.observation),
            "executed_action": _copy_json(self.executed_action),
            "policy_decision_id": self.policy_decision_id,
            "raw_policy_action": _copy_json(self.raw_policy_action),
            "action_transform": _copy_json(self.action_transform),
            "intervention_id": self.intervention_id,
            "ever_intervened": self.ever_intervened,
            "action_chunk_index": self.action_chunk_index,
            "correction_valid": self.correction_valid,
            "correction_exclusion_reason": self.correction_exclusion_reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RolloutStep:
        required = {
            "step_index",
            "command_id",
            "observation_timestamp",
            "command_timestamp",
            "control_source",
            "observation",
            "executed_action",
        }
        _require_keys(data, required, cls.__name__)
        return cls(
            step_index=data["step_index"],
            command_id=data["command_id"],
            observation_timestamp=data["observation_timestamp"],
            command_timestamp=data["command_timestamp"],
            control_source=data["control_source"],
            observation=data["observation"],
            executed_action=data["executed_action"],
            policy_decision_id=data.get("policy_decision_id"),
            raw_policy_action=data.get("raw_policy_action"),
            action_transform=data.get("action_transform"),
            intervention_id=data.get("intervention_id"),
            ever_intervened=data.get("ever_intervened", False),
            action_chunk_index=data.get("action_chunk_index"),
            correction_valid=data.get("correction_valid", False),
            correction_exclusion_reason=data.get("correction_exclusion_reason"),
        )


@dataclass(frozen=True)
class RolloutEvent:
    """A timestamped control, termination, or annotation event."""

    event_id: str
    event_type: RolloutEventType
    timestamp: float
    command_step_index: int | None = None
    intervention_id: str | None = None
    termination_reason: TerminationReason | None = None
    details: JsonObject | None = None

    def __post_init__(self) -> None:
        _identifier(self.event_id, "event_id")
        object.__setattr__(self, "event_type", RolloutEventType(self.event_type))
        object.__setattr__(self, "timestamp", _finite_timestamp(self.timestamp, "timestamp"))
        if self.command_step_index is not None:
            if isinstance(self.command_step_index, bool) or not isinstance(self.command_step_index, int):
                raise TypeError("command_step_index must be an integer or None")
            if self.command_step_index < 0:
                raise ValueError("command_step_index must be non-negative")
        if self.intervention_id is not None:
            _identifier(self.intervention_id, "intervention_id")
        if self.termination_reason is not None:
            object.__setattr__(self, "termination_reason", TerminationReason(self.termination_reason))
        details = {} if self.details is None else self.details
        object.__setattr__(self, "details", _copy_json_object(details, "details"))

        takeover_events = {RolloutEventType.TAKEOVER_REQUESTED, RolloutEventType.TAKEOVER_EFFECTIVE}
        if self.event_type in takeover_events and self.intervention_id is None:
            raise ValueError(f"{self.event_type.value} events must reference intervention_id")
        if self.event_type is RolloutEventType.AUTONOMOUS_TERMINATED:
            if self.termination_reason is None:
                raise ValueError("autonomous_terminated events must include termination_reason")
        elif self.termination_reason is not None:
            raise ValueError("termination_reason is only valid for autonomous_terminated events")

    def to_dict(self) -> JsonObject:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type.value,
            "timestamp": self.timestamp,
            "command_step_index": self.command_step_index,
            "intervention_id": self.intervention_id,
            "termination_reason": None if self.termination_reason is None else self.termination_reason.value,
            "details": _copy_json(self.details),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RolloutEvent:
        _require_keys(data, {"event_id", "event_type", "timestamp"}, cls.__name__)
        return cls(
            event_id=data["event_id"],
            event_type=data["event_type"],
            timestamp=data["timestamp"],
            command_step_index=data.get("command_step_index"),
            intervention_id=data.get("intervention_id"),
            termination_reason=data.get("termination_reason"),
            details=data.get("details"),
        )


@dataclass(frozen=True)
class AutonomousBoundary:
    """Immutable end of the autonomous attempt, even if recording continues."""

    reason: TerminationReason
    timestamp: float
    command_step_index: int | None
    intervention_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "reason", TerminationReason(self.reason))
        object.__setattr__(self, "timestamp", _finite_timestamp(self.timestamp, "timestamp"))
        if self.command_step_index is not None:
            if isinstance(self.command_step_index, bool) or not isinstance(self.command_step_index, int):
                raise TypeError("command_step_index must be an integer or None")
            if self.command_step_index < 0:
                raise ValueError("command_step_index must be non-negative")
        if self.intervention_id is not None:
            _identifier(self.intervention_id, "intervention_id")
        if self.reason is TerminationReason.FIRST_INTERVENTION and self.intervention_id is None:
            raise ValueError("first-intervention boundaries must reference intervention_id")
        if self.reason is not TerminationReason.FIRST_INTERVENTION and self.intervention_id is not None:
            raise ValueError("intervention_id is only valid for a first-intervention boundary")

    def to_dict(self) -> JsonObject:
        return {
            "reason": self.reason.value,
            "timestamp": self.timestamp,
            "command_step_index": self.command_step_index,
            "intervention_id": self.intervention_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AutonomousBoundary:
        _require_keys(data, {"reason", "timestamp", "command_step_index"}, cls.__name__)
        return cls(
            reason=data["reason"],
            timestamp=data["timestamp"],
            command_step_index=data["command_step_index"],
            intervention_id=data.get("intervention_id"),
        )


@dataclass(frozen=True)
class EpisodeScore:
    """Autonomous score plus a separately named assisted outcome."""

    annotation_status: AnnotationStatus
    scoring_version: str
    r_autonomous: float | None = None
    autonomous_success: bool | None = None
    assisted_success: bool = False
    score_timestamp: float | None = None
    annotation_timestamp: float | None = None
    assisted_score: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "annotation_status", AnnotationStatus(self.annotation_status))
        _identifier(self.scoring_version, "scoring_version")
        if not isinstance(self.assisted_success, bool):
            raise TypeError("assisted_success must be boolean")

        if self.annotation_status is AnnotationStatus.ANNOTATED:
            if self.r_autonomous is None or self.autonomous_success is None or self.score_timestamp is None:
                raise ValueError("annotated scores require R_autonomous, autonomous_success, and score_timestamp")
            reward = _finite_number(self.r_autonomous, "R_autonomous")
            if not 0.0 <= reward <= 1.0:
                raise ValueError("R_autonomous must be in the closed interval [0, 1]")
            if not isinstance(self.autonomous_success, bool):
                raise TypeError("autonomous_success must be boolean")
            if self.scoring_version == STAGED_TERMINAL_V1_SCORING_VERSION and not any(
                math.isclose(reward, allowed, rel_tol=0.0, abs_tol=1e-9) for allowed in STAGED_TERMINAL_V1_REWARDS
            ):
                raise ValueError("staged_terminal_v1 requires one of the fixed six reward levels")
            if self.scoring_version == BINARY_V1_SCORING_VERSION and reward not in (0.0, 1.0):
                raise ValueError("binary_v1 requires R_autonomous to be 0 or 1")
            if self.scoring_version in {
                STAGED_TERMINAL_V1_SCORING_VERSION,
                BINARY_V1_SCORING_VERSION,
            } and self.autonomous_success != math.isclose(reward, 1.0, rel_tol=0.0, abs_tol=1e-9):
                raise ValueError("autonomous_success must match whether R_autonomous is 1 for this scoring version")
            object.__setattr__(self, "r_autonomous", reward)
            object.__setattr__(self, "score_timestamp", _finite_timestamp(self.score_timestamp, "score_timestamp"))
            annotation_timestamp = (
                self.score_timestamp if self.annotation_timestamp is None else self.annotation_timestamp
            )
            annotation_timestamp = _finite_timestamp(annotation_timestamp, "annotation_timestamp")
            if annotation_timestamp < self.score_timestamp:
                raise ValueError("annotation_timestamp cannot precede the scored boundary")
            object.__setattr__(self, "annotation_timestamp", annotation_timestamp)
        elif any(
            value is not None
            for value in (self.r_autonomous, self.autonomous_success, self.score_timestamp, self.annotation_timestamp)
        ):
            raise ValueError("pending or invalid scores cannot contain an autonomous score")

        if self.assisted_score is not None:
            assisted_score = _finite_number(self.assisted_score, "assisted_score")
            if not 0.0 <= assisted_score <= 1.0:
                raise ValueError("assisted_score must be in the closed interval [0, 1]")
            object.__setattr__(self, "assisted_score", assisted_score)

    @classmethod
    def pending(cls, scoring_version: str, *, assisted_success: bool = False) -> EpisodeScore:
        return cls(
            annotation_status=AnnotationStatus.PENDING,
            scoring_version=scoring_version,
            assisted_success=assisted_success,
        )

    def with_assisted_outcome(self, *, success: bool, score: float | None = None) -> EpisodeScore:
        """Update only assisted fields; autonomous reward is intentionally immutable."""

        return replace(self, assisted_success=success, assisted_score=score)

    def to_dict(self) -> JsonObject:
        return {
            "annotation_status": self.annotation_status.value,
            "scoring_version": self.scoring_version,
            "R_autonomous": self.r_autonomous,
            "autonomous_success": self.autonomous_success,
            "assisted_success": self.assisted_success,
            "score_timestamp": self.score_timestamp,
            "annotation_timestamp": self.annotation_timestamp,
            "assisted_score": self.assisted_score,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EpisodeScore:
        _require_keys(data, {"annotation_status", "scoring_version"}, cls.__name__)
        return cls(
            annotation_status=data["annotation_status"],
            scoring_version=data["scoring_version"],
            r_autonomous=data.get("R_autonomous"),
            autonomous_success=data.get("autonomous_success"),
            assisted_success=data.get("assisted_success", False),
            score_timestamp=data.get("score_timestamp"),
            annotation_timestamp=data.get("annotation_timestamp"),
            assisted_score=data.get("assisted_score"),
        )


@dataclass(frozen=True)
class RolloutEpisode:
    """Complete raw episode with a separately bounded autonomous attempt."""

    round_id: str
    policy_version: str
    group_id: str
    episode_id: str
    initial_config_id: str
    steps: tuple[RolloutStep, ...]
    events: tuple[RolloutEvent, ...]
    flow_sde_traces: tuple[FlowSDETrace, ...]
    autonomous_boundary: AutonomousBoundary | None = None
    score: EpisodeScore | None = None
    initial_config: JsonObject | None = None
    metadata: JsonObject | None = None

    def __post_init__(self) -> None:
        for name in ("round_id", "policy_version", "group_id", "episode_id", "initial_config_id"):
            _identifier(getattr(self, name), name)
        object.__setattr__(self, "steps", tuple(self.steps))
        object.__setattr__(self, "events", tuple(self.events))
        object.__setattr__(self, "flow_sde_traces", tuple(self.flow_sde_traces))
        if not all(isinstance(item, RolloutStep) for item in self.steps):
            raise TypeError("steps must contain RolloutStep records")
        if not all(isinstance(item, RolloutEvent) for item in self.events):
            raise TypeError("events must contain RolloutEvent records")
        if not all(isinstance(item, FlowSDETrace) for item in self.flow_sde_traces):
            raise TypeError("flow_sde_traces must contain FlowSDETrace records")
        initial_config = {} if self.initial_config is None else self.initial_config
        metadata = {} if self.metadata is None else self.metadata
        object.__setattr__(self, "initial_config", _copy_json_object(initial_config, "initial_config"))
        object.__setattr__(self, "metadata", _copy_json_object(metadata, "metadata"))

        self._validate_order_and_uniqueness()
        self._validate_intervention_latch()
        self._validate_boundary_and_score()

    @property
    def group_key(self) -> RolloutGroupKey:
        return RolloutGroupKey(
            round_id=self.round_id,
            policy_version=self.policy_version,
            group_id=self.group_id,
            initial_config_id=self.initial_config_id,
        )

    def _validate_order_and_uniqueness(self) -> None:
        step_indices = [item.step_index for item in self.steps]
        command_ids = [item.command_id for item in self.steps]
        event_ids = [item.event_id for item in self.events]
        trace_ids = [item.decision_id for item in self.flow_sde_traces]
        for values, label in (
            (step_indices, "step_index"),
            (command_ids, "command_id"),
            (event_ids, "event_id"),
            (trace_ids, "Flow-SDE decision_id"),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"episode contains duplicate {label} values")
        if step_indices != sorted(step_indices):
            raise ValueError("steps must be ordered by step_index")
        command_timestamps = [item.command_timestamp for item in self.steps]
        if command_timestamps != sorted(command_timestamps):
            raise ValueError("steps must be ordered by command_timestamp")
        event_timestamps = [item.timestamp for item in self.events]
        if event_timestamps != sorted(event_timestamps):
            raise ValueError("events must be ordered by timestamp")

    def _validate_intervention_latch(self) -> None:
        latched = False
        for step in self.steps:
            if latched and not step.ever_intervened:
                raise ValueError("ever_intervened cannot be cleared before a new episode")
            latched = latched or step.ever_intervened

    def _validate_boundary_and_score(self) -> None:
        terminal_events = [event for event in self.events if event.event_type is RolloutEventType.AUTONOMOUS_TERMINATED]
        if len(terminal_events) > 1:
            raise ValueError("the autonomous attempt may terminate only once")
        if self.autonomous_boundary is None:
            if terminal_events:
                raise ValueError("autonomous_terminated event requires autonomous_boundary")
            if self.score is not None and self.score.annotation_status is AnnotationStatus.ANNOTATED:
                raise ValueError("an autonomous score requires autonomous_boundary")
            return

        boundary = self.autonomous_boundary
        if terminal_events:
            event = terminal_events[0]
            if (
                event.termination_reason is not boundary.reason
                or event.command_step_index != boundary.command_step_index
                or not math.isclose(event.timestamp, boundary.timestamp, rel_tol=0.0, abs_tol=1e-9)
            ):
                raise ValueError("autonomous_terminated event does not match autonomous_boundary")
        if boundary.command_step_index is not None and boundary.command_step_index not in {
            item.step_index for item in self.steps
        }:
            raise ValueError("autonomous boundary references an unknown command_step_index")

        effective_takeovers = [
            event for event in self.events if event.event_type is RolloutEventType.TAKEOVER_EFFECTIVE
        ]
        takeovers_before_or_at_boundary = [
            event for event in effective_takeovers if event.timestamp <= boundary.timestamp + 1e-9
        ]
        if takeovers_before_or_at_boundary:
            first_takeover = takeovers_before_or_at_boundary[0]
            if boundary.reason is not TerminationReason.FIRST_INTERVENTION:
                raise ValueError("the first effective takeover must terminate the autonomous attempt")
            if first_takeover.intervention_id != boundary.intervention_id or not math.isclose(
                first_takeover.timestamp, boundary.timestamp, rel_tol=0.0, abs_tol=1e-9
            ):
                raise ValueError("first takeover does not match the autonomous scoring boundary")
        elif boundary.reason is TerminationReason.FIRST_INTERVENTION:
            raise ValueError("first-intervention boundary requires a takeover_effective event")

        if self.score is not None:
            if self.score.scoring_version == "":  # pragma: no cover - caught by EpisodeScore
                raise ValueError("score must include scoring_version")
            if self.score.annotation_status is AnnotationStatus.ANNOTATED and not math.isclose(
                self.score.score_timestamp,
                boundary.timestamp,
                rel_tol=0.0,
                abs_tol=1e-9,
            ):
                raise ValueError("score_timestamp must be the frozen autonomous boundary timestamp")
        if (
            boundary.reason in {TerminationReason.DEVICE_TRUNCATION, TerminationReason.DATA_TRUNCATION}
            and self.score is not None
            and self.score.annotation_status is AnnotationStatus.ANNOTATED
        ):
            raise ValueError("unscorable truncation cannot be automatically annotated as task failure")

    def with_assisted_outcome(self, *, success: bool, score: float | None = None) -> RolloutEpisode:
        """Record post-boundary assistance without changing autonomous fields."""

        if self.score is None:
            raise ValueError("assisted outcome requires an EpisodeScore record")
        return replace(self, score=self.score.with_assisted_outcome(success=success, score=score))

    def to_dict(self) -> JsonObject:
        return {
            "schema_version": ROLLOUT_SCHEMA_VERSION,
            "round_id": self.round_id,
            "policy_version": self.policy_version,
            "group_id": self.group_id,
            "episode_id": self.episode_id,
            "initial_config_id": self.initial_config_id,
            "initial_config": _copy_json(self.initial_config),
            "steps": [item.to_dict() for item in self.steps],
            "events": [item.to_dict() for item in self.events],
            "flow_sde_traces": [item.to_dict() for item in self.flow_sde_traces],
            "autonomous_boundary": None if self.autonomous_boundary is None else self.autonomous_boundary.to_dict(),
            "score": None if self.score is None else self.score.to_dict(),
            "metadata": _copy_json(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RolloutEpisode:
        required = {
            "round_id",
            "policy_version",
            "group_id",
            "episode_id",
            "initial_config_id",
            "steps",
            "events",
            "flow_sde_traces",
        }
        _require_keys(data, required, cls.__name__)
        schema_version = data.get("schema_version", ROLLOUT_SCHEMA_VERSION)
        if schema_version != ROLLOUT_SCHEMA_VERSION:
            raise ValueError(f"unsupported rollout schema_version: {schema_version!r}")
        boundary = data.get("autonomous_boundary")
        score = data.get("score")
        return cls(
            round_id=data["round_id"],
            policy_version=data["policy_version"],
            group_id=data["group_id"],
            episode_id=data["episode_id"],
            initial_config_id=data["initial_config_id"],
            initial_config=data.get("initial_config"),
            steps=tuple(RolloutStep.from_dict(item) for item in data["steps"]),
            events=tuple(RolloutEvent.from_dict(item) for item in data["events"]),
            flow_sde_traces=tuple(FlowSDETrace.from_dict(item) for item in data["flow_sde_traces"]),
            autonomous_boundary=None if boundary is None else AutonomousBoundary.from_dict(boundary),
            score=None if score is None else EpisodeScore.from_dict(score),
            metadata=data.get("metadata"),
        )


@dataclass(frozen=True)
class ValidatedRolloutGroup:
    """A complete, homogeneous group safe to pass to advantage computation."""

    key: RolloutGroupKey
    scoring_version: str
    episodes: tuple[RolloutEpisode, ...]

    @property
    def rewards(self) -> tuple[float, ...]:
        # Construction is only exposed through validate_rollout_group.
        return tuple(episode.score.r_autonomous for episode in self.episodes)  # type: ignore[union-attr, return-value]


def validate_rollout_group(
    episodes: Sequence[RolloutEpisode],
    *,
    expected_group_size: int,
    expected_scoring_version: str | None = None,
    require_flow_sde: bool = True,
) -> ValidatedRolloutGroup:
    """Reject an incomplete or heterogeneous group before TailRL training."""

    if isinstance(expected_group_size, bool) or not isinstance(expected_group_size, int):
        raise TypeError("expected_group_size must be an integer")
    if expected_group_size < 2:
        raise ValueError("expected_group_size must be at least 2")
    records = tuple(episodes)
    if len(records) != expected_group_size:
        raise ValueError(f"incomplete rollout group: expected {expected_group_size} episodes, got {len(records)}")
    if not all(isinstance(item, RolloutEpisode) for item in records):
        raise TypeError("episodes must contain RolloutEpisode records")

    episode_ids = [item.episode_id for item in records]
    if len(episode_ids) != len(set(episode_ids)):
        raise ValueError("rollout group contains duplicate episode_id values")
    key = records[0].group_key
    for record in records[1:]:
        if record.group_key != key:
            raise ValueError(
                "rollout group mixes round_id, policy_version, group_id, or initial_config_id; "
                "group_id alone is not a safe key"
            )
        if record.initial_config != records[0].initial_config:
            raise ValueError("rollout group reuses initial_config_id with different reset configuration metadata")

    scoring_versions: set[str] = set()
    flow_distribution: tuple[str, str, str, JsonObject] | None = None
    for record in records:
        if record.autonomous_boundary is None:
            raise ValueError(f"episode {record.episode_id!r} has not terminated")
        if record.autonomous_boundary.reason in {
            TerminationReason.DEVICE_TRUNCATION,
            TerminationReason.DATA_TRUNCATION,
        }:
            raise ValueError(f"episode {record.episode_id!r} is an unscorable truncation and requires repair")
        terminal_events = [
            event for event in record.events if event.event_type is RolloutEventType.AUTONOMOUS_TERMINATED
        ]
        if len(terminal_events) != 1:
            raise ValueError(f"episode {record.episode_id!r} must contain exactly one autonomous termination event")
        if record.score is None or record.score.annotation_status is not AnnotationStatus.ANNOTATED:
            raise ValueError(f"episode {record.episode_id!r} is pending score annotation")
        scoring_versions.add(record.score.scoring_version)

        autonomous_policy_steps = [
            step
            for step in record.steps
            if step.control_source is ControlSource.POLICY
            and step.command_timestamp <= record.autonomous_boundary.timestamp + 1e-9
        ]
        if not autonomous_policy_steps:
            raise ValueError(f"episode {record.episode_id!r} contains no autonomous policy commands")
        if require_flow_sde:
            traces_by_id = {trace.decision_id: trace for trace in record.flow_sde_traces}
            missing_trace_ids = {
                step.policy_decision_id
                for step in autonomous_policy_steps
                if step.policy_decision_id not in traces_by_id
            }
            if missing_trace_ids:
                raise ValueError(
                    f"episode {record.episode_id!r} is missing Flow-SDE traces for decisions "
                    f"{sorted(missing_trace_ids)}"
                )
            for step in autonomous_policy_steps:
                trace = traces_by_id[step.policy_decision_id]
                trace_distribution = (
                    trace.sampler_version,
                    trace.preprocessing_version,
                    trace.action_normalization_id,
                    trace.noise_config,
                )
                if flow_distribution is None:
                    flow_distribution = trace_distribution
                elif trace_distribution != flow_distribution:
                    raise ValueError(
                        "rollout group mixes Flow-SDE sampler, preprocessing, normalization, or noise configuration"
                    )
                chunk_index = step.action_chunk_index
                if chunk_index >= len(trace.executed_action_mask):
                    raise ValueError(
                        f"episode {record.episode_id!r} action_chunk_index {chunk_index} is outside "
                        f"decision {step.policy_decision_id!r}"
                    )
                if not _boolean_tree_any(trace.executed_action_mask[chunk_index]):
                    raise ValueError(
                        f"episode {record.episode_id!r} marks executed command {step.command_id!r} as masked out"
                    )

    if len(scoring_versions) != 1:
        raise ValueError(f"rollout group mixes scoring_version values: {sorted(scoring_versions)}")
    scoring_version = next(iter(scoring_versions))
    if expected_scoring_version is not None and scoring_version != expected_scoring_version:
        raise ValueError(
            f"rollout group uses scoring_version {scoring_version!r}, expected {expected_scoring_version!r}"
        )
    return ValidatedRolloutGroup(key=key, scoring_version=scoring_version, episodes=records)
