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

import numpy as np
import torch

from openpi.training.tailrl import collection as collection_protocol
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
    reset_protocol_version: str | None


@dataclass(frozen=True)
class _CollectionBoundary:
    reason: schema.TerminationReason
    timestamp: float
    command_seq: int
    attempt_number: int | None
    intervention_id: str | None
    request_id: int | None
    requested_at: float | None
    requested_command_seq: int | None
    hardware_command_id: str | None


@dataclass(frozen=True)
class _TransitionHardwareAudit:
    line_number: int
    request_id: int
    attempt_number: int
    intervention_id: str
    requested_command_seq: int
    sequence: int
    command_id: str
    observation_timestamp: float
    command_timestamp: float
    executed_command: schema.JsonValue
    action_conversion: Mapping[str, Any]
    bridge_epoch: str | None


@dataclass(frozen=True)
class _ResetCollectionAudit:
    attempt_number: int
    reset_transaction_id: str
    reset_config: Mapping[str, Any]
    reset_config_hash: str
    bridge_epoch: str
    reset_source_session: str
    step_count: int
    first_command_id: int
    final_command_id: int
    final_source_sequence: int
    final_bridge_command_sequence: int
    final_action: schema.JsonValue
    driver_boot_ids: Mapping[str, str]
    active_master_sides: tuple[str, ...]
    policy_resume_proof: Mapping[str, Any]


@dataclass(frozen=True)
class _HumanCommitAudit:
    line_number: int
    intervention_id: str
    command_timestamp: float
    bridge_command_sequence: int


def _action14(value: Any, *, context: str) -> list[float]:
    try:
        action = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{context} must be a finite 14-vector") from exc
    if action.shape != (14,) or not np.isfinite(action).all():
        raise ValueError(f"{context} must be a finite 14-vector")
    return action.tolist()


def _reset_resume_hardware_identity(reset_audit: _ResetCollectionAudit) -> tuple[int, str, int]:
    proof = reset_audit.policy_resume_proof
    token = proof.get("policy_token") if isinstance(proof, Mapping) else None
    bridge = proof.get("policy_apply_ack", {}).get("bridge") if isinstance(proof, Mapping) else None
    if not isinstance(token, Mapping) or not isinstance(
        bridge, Mapping
    ):  # pragma: no cover - reset validator invariant
        raise RuntimeError("validated RESET audit has no POLICY resume hardware identity")
    return (
        int(proof["policy_bridge_command_sequence"]),
        str(token["source_session"]),
        int(token["source_sequence"]),
    )


def _validate_v5_human_hardware_apply(
    value: Any,
    *,
    reset_audit: _ResetCollectionAudit,
    minimum_bridge_sequence: int,
    context: str,
) -> tuple[dict[str, Any], int]:
    required = {
        "source",
        "bridge_session_id",
        "puppet_command_session_id",
        "bridge_command_sequence",
        "driver_boot_ids",
        "driver_ack_receipt_monotonic",
        "active_master_sides",
        "master_jointctrl_returned",
        "ack_semantics",
    }
    if not isinstance(value, Mapping) or set(value) != required or value.get("source") != "human":
        raise ValueError(f"{context} hardware_apply has an invalid exact v5 schema/source")
    if (
        value.get("bridge_session_id") != reset_audit.bridge_epoch
        or value.get("puppet_command_session_id") != f"tailrl_bridge_command:{reset_audit.bridge_epoch}"
    ):
        raise ValueError(f"{context} hardware_apply changes the RESET bridge epoch")
    sequence = value.get("bridge_command_sequence")
    if (
        isinstance(sequence, bool)
        or not isinstance(sequence, int)
        or sequence <= minimum_bridge_sequence
        or sequence > 2**32 - 1
    ):
        raise ValueError(f"{context} hardware_apply bridge command sequence is invalid")
    receipts = value.get("driver_ack_receipt_monotonic")
    if not isinstance(receipts, Mapping) or set(receipts) != {"left", "right"}:
        raise ValueError(f"{context} hardware_apply driver receipts have an invalid schema")
    if any(
        isinstance(receipt, bool) or not isinstance(receipt, int | float) or not math.isfinite(receipt)
        for receipt in receipts.values()
    ):
        raise ValueError(f"{context} hardware_apply driver receipts are invalid")
    if (
        value.get("driver_boot_ids") != reset_audit.driver_boot_ids
        or value.get("active_master_sides") != []
        or value.get("master_jointctrl_returned") is not False
        or value.get("ack_semantics") != collection_protocol.PIPER_NON_POLICY_ACK_SEMANTICS
    ):
        raise ValueError(f"{context} hardware_apply changes boot/no-master-write evidence")
    return dict(value), sequence


def _validate_piper_saturation(
    value: Any,
    *,
    raw_action: list[float],
    applied_action: list[float],
    context: str,
) -> None:
    required = {
        "schema_version",
        "indices",
        "units",
        "minimum_m",
        "maximum_m",
        "input_gripper_m",
        "output_gripper_m",
        "clipped",
    }
    if not isinstance(value, Mapping) or set(value) != required:
        raise ValueError(f"{context} gripper_saturation has an invalid exact schema")
    expected = list(raw_action)
    expected[6] = min(max(expected[6], 0.0), 0.1)
    expected[13] = min(max(expected[13], 0.0), 0.1)
    inputs = [raw_action[6], raw_action[13]]
    outputs = [expected[6], expected[13]]
    if (
        value.get("schema_version") != collection_protocol.PIPER_GRIPPER_SATURATION_SCHEMA_VERSION
        or value.get("indices") != [6, 13]
        or value.get("units") != "m"
        or value.get("minimum_m") != 0.0
        or value.get("maximum_m") != 0.1
        or value.get("input_gripper_m") != inputs
        or value.get("output_gripper_m") != outputs
        or value.get("clipped") != [before != after for before, after in zip(inputs, outputs, strict=True)]
        or applied_action != expected
    ):
        raise ValueError(f"{context} gripper saturation/action evidence is inconsistent")


def _validate_v5_policy_control_step(
    record: Mapping[str, Any],
    *,
    line_number: int,
    reset_audit: _ResetCollectionAudit,
    previous_source_sequence: int,
    previous_bridge_sequence: int,
) -> tuple[int, int]:
    context = f"post-RESET POLICY control_step at JSONL line {line_number}"
    conversion = record.get("action_conversion")
    ack = conversion.get("policy_apply_ack") if isinstance(conversion, Mapping) else None
    required_ack = {
        "schema_version",
        "source_session",
        "source_sequence",
        "publish_monotonic_seconds",
        "ack_receipt_monotonic_seconds",
        "ack_semantics",
        "bridge",
    }
    if not isinstance(ack, Mapping) or set(ack) != required_ack:
        raise ValueError(f"{context} has no exact env apply ACK")
    _, source_session, _ = _reset_resume_hardware_identity(reset_audit)
    source_sequence = ack.get("source_sequence")
    published = _finite_record_timestamp(
        ack.get("publish_monotonic_seconds"),
        "policy_apply_ack.publish_monotonic_seconds",
        line_number,
    )
    received = _finite_record_timestamp(
        ack.get("ack_receipt_monotonic_seconds"),
        "policy_apply_ack.ack_receipt_monotonic_seconds",
        line_number,
    )
    observation_timestamp = _finite_record_timestamp(
        record.get("observation_timestamp"),
        "control_step.observation_timestamp",
        line_number,
    )
    command_timestamp = _finite_record_timestamp(
        record.get("command_timestamp"),
        "control_step.command_timestamp",
        line_number,
    )
    if (
        ack.get("schema_version") != collection_protocol.POLICY_ENV_ACK_SCHEMA_VERSION
        or ack.get("source_session") != source_session
        or isinstance(source_sequence, bool)
        or not isinstance(source_sequence, int)
        or source_sequence <= previous_source_sequence
        or observation_timestamp > published
        or published > received
        or not math.isclose(received, command_timestamp, rel_tol=0.0, abs_tol=1e-12)
        or ack.get("ack_semantics") != collection_protocol.POLICY_ACK_SEMANTICS
    ):
        raise ValueError(f"{context} changes its source/timestamp/semantics boundary")
    bridge = ack.get("bridge")
    bridge_keys = {
        "schema_version",
        "policy_source_session",
        "policy_source_sequence",
        "bridge_session_id",
        "puppet_command_session_id",
        "puppet_command_sequence",
        "driver_boot_ids",
        "driver_ack_receipt_monotonic",
        "active_master_sides",
        "master_jointctrl_returned",
        "applied_action",
        "ack_semantics",
    }
    if not isinstance(bridge, Mapping) or set(bridge) != bridge_keys:
        raise ValueError(f"{context} has an invalid exact bridge ACK")
    bridge_sequence = bridge.get("puppet_command_sequence")
    receipts = bridge.get("driver_ack_receipt_monotonic")
    executed = _action14(record.get("executed_command"), context=f"{context} executed command")
    raw = _action14(record.get("raw_prediction"), context=f"{context} raw policy action")
    # EvalRunner intentionally casts the behavior-policy proposal to float32
    # before the final actuator saturation boundary.  Reproduce that cast
    # exactly; comparing the persisted pre-cast proposal directly would reject
    # valid float64 model outputs at the canonical 0.1 m boundary.
    execution_input = np.asarray(raw, dtype=np.float32).astype(np.float64).tolist()
    saturation = conversion.get("gripper_saturation") if isinstance(conversion, Mapping) else None
    _validate_piper_saturation(
        saturation,
        raw_action=execution_input,
        applied_action=executed,
        context=context,
    )
    if (
        bridge.get("schema_version") != collection_protocol.POLICY_BRIDGE_ACK_SCHEMA_VERSION
        or bridge.get("policy_source_session") != source_session
        or bridge.get("policy_source_sequence") != source_sequence
        or bridge.get("bridge_session_id") != reset_audit.bridge_epoch
        or bridge.get("puppet_command_session_id") != f"tailrl_bridge_command:{reset_audit.bridge_epoch}"
        or isinstance(bridge_sequence, bool)
        or not isinstance(bridge_sequence, int)
        or bridge_sequence <= previous_bridge_sequence
        or bridge.get("driver_boot_ids") != reset_audit.driver_boot_ids
        or bridge.get("active_master_sides") != list(reset_audit.active_master_sides)
        or bridge.get("master_jointctrl_returned") is not True
        or bridge.get("applied_action") != executed
        or bridge.get("ack_semantics") != collection_protocol.POLICY_ACK_SEMANTICS
        or not isinstance(receipts, Mapping)
        or set(receipts) != {"left", "right"}
        or any(
            isinstance(receipt, bool)
            or not isinstance(receipt, int | float)
            or not math.isfinite(receipt)
            or float(receipt) < published
            or float(receipt) > received
            for receipt in receipts.values()
        )
    ):
        raise ValueError(f"{context} changes action/token/epoch/hardware identity")
    return source_sequence, bridge_sequence


def _validate_v5_human_control_step(
    record: Mapping[str, Any],
    *,
    line_number: int,
    reset_audit: _ResetCollectionAudit,
    commit_audit: _HumanCommitAudit,
    previous_bridge_sequence: int,
) -> int:
    context = f"post-RESET HUMAN control_step at JSONL line {line_number}"
    conversion = record.get("action_conversion")
    required = {
        "name",
        "layout",
        "joint_units",
        "gripper_units",
        "bridge_sequence",
        "servo_rate_hz",
        "master_feedback_timestamps",
        "active_sides",
        "raw_master_action",
        "gripper_saturation",
        "hardware_apply",
        "controller_command_timestamp",
        "capture_timing",
    }
    if not isinstance(conversion, Mapping) or set(conversion) != required:
        raise ValueError(f"{context} has an invalid exact action_conversion schema")
    if (
        conversion.get("name") != "piper_absolute_joint_and_gripper"
        or conversion.get("layout") != collection_protocol.RESET_ACTION_LAYOUT
        or conversion.get("joint_units") != "rad"
        or conversion.get("gripper_units") != "m"
        or conversion.get("active_sides") != list(reset_audit.active_master_sides)
    ):
        raise ValueError(f"{context} changes the Piper physical action contract")
    sequence = conversion.get("bridge_sequence")
    rate = conversion.get("servo_rate_hz")
    if (
        isinstance(sequence, bool)
        or not isinstance(sequence, int)
        or sequence <= 1
        or isinstance(rate, bool)
        or not isinstance(rate, int | float)
        or not math.isfinite(rate)
        or float(rate) <= 0.0
    ):
        raise ValueError(f"{context} has an invalid HUMAN sequence/servo rate")
    executed = _action14(record.get("executed_command"), context=f"{context} executed command")
    raw = _action14(conversion.get("raw_master_action"), context=f"{context} raw master action")
    if any(not 0.0 <= raw[index] <= 0.12 for index in (6, 13)):
        raise ValueError(f"{context} raw gripper feedback is invalid")
    _validate_piper_saturation(
        conversion.get("gripper_saturation"),
        raw_action=raw,
        applied_action=executed,
        context=context,
    )
    hardware, bridge_sequence = _validate_v5_human_hardware_apply(
        conversion.get("hardware_apply"),
        reset_audit=reset_audit,
        minimum_bridge_sequence=max(previous_bridge_sequence, commit_audit.bridge_command_sequence),
        context=context,
    )
    observation_timestamp = _finite_record_timestamp(
        record.get("observation_timestamp"),
        "control_step.observation_timestamp",
        line_number,
    )
    command_timestamp = _finite_record_timestamp(
        record.get("command_timestamp"),
        "control_step.command_timestamp",
        line_number,
    )
    capture = conversion.get("capture_timing")
    snapshot = capture.get("snapshot_monotonic_seconds") if isinstance(capture, Mapping) else None
    feedback = conversion.get("master_feedback_timestamps")
    receipts = hardware["driver_ack_receipt_monotonic"]
    if (
        not isinstance(capture, Mapping)
        or isinstance(snapshot, bool)
        or not isinstance(snapshot, int | float)
        or not math.isclose(float(snapshot), observation_timestamp, rel_tol=0.0, abs_tol=1e-9)
        or conversion.get("controller_command_timestamp") != command_timestamp
        or observation_timestamp > command_timestamp
        or not math.isclose(command_timestamp, max(receipts.values()), rel_tol=0.0, abs_tol=1e-12)
        or not isinstance(feedback, Mapping)
        or set(feedback) != set(reset_audit.active_master_sides)
        or any(
            isinstance(timestamp, bool)
            or not isinstance(timestamp, int | float)
            or not math.isfinite(timestamp)
            or float(timestamp) > command_timestamp
            for timestamp in feedback.values()
        )
    ):
        raise ValueError(f"{context} has an invalid observation/hardware ACK boundary")
    return bridge_sequence


def _validate_v5_human_commit_proof(
    value: Any,
    *,
    line_number: int,
    request: Mapping[str, Any],
    change: Mapping[str, Any],
    transition_watermark: int,
    reset_audit: _ResetCollectionAudit,
) -> _HumanCommitAudit:
    context = f"control_effective at JSONL line {line_number} HUMAN commit proof"
    if not isinstance(value, Mapping) or set(value) != {
        "schema_version",
        "commit_ack",
        "first_human_command",
    }:
        raise ValueError(f"{context} has an invalid exact schema")
    if value.get("schema_version") != collection_protocol.PIPER_HUMAN_COMMIT_PROOF_SCHEMA_VERSION:
        raise ValueError(f"{context} schema version is invalid")
    ack = value.get("commit_ack")
    human = value.get("first_human_command")
    ack_keys = {
        "protocol_version",
        "message_type",
        "request_id",
        "attempt_number",
        "target_state",
        "requested_command_seq",
        "intervention_id",
        "hardware_command_timestamp",
        "hardware_apply",
        "human_sequence",
        "last_transition_sequence",
        "active_sides",
    }
    human_keys = {
        "protocol_version",
        "message_type",
        "action",
        "raw_master_action",
        "gripper_saturation",
        "hardware_command_timestamp",
        "hardware_apply",
        "sequence",
        "servo_rate_hz",
        "master_feedback_timestamps",
        "active_sides",
        "commit_request_id",
        "commit_requested_command_seq",
        "commit_intervention_id",
    }
    if not isinstance(ack, Mapping) or set(ack) != ack_keys:
        raise ValueError(f"{context} commit_ack has an invalid exact schema")
    if not isinstance(human, Mapping) or set(human) != human_keys:
        raise ValueError(f"{context} first_human_command has an invalid exact schema")
    expected_active_sides = list(reset_audit.active_master_sides)
    expected_ack = {
        "protocol_version": collection_protocol.PIPER_BRIDGE_PROTOCOL_VERSION,
        "message_type": "commit_ack",
        "request_id": request.get("request_id"),
        "attempt_number": request.get("attempt_number"),
        "target_state": "human",
        "requested_command_seq": request.get("requested_command_seq"),
        "intervention_id": request.get("intervention_id"),
        "human_sequence": 1,
        "last_transition_sequence": transition_watermark,
        "active_sides": expected_active_sides,
    }
    if any(ack.get(key) != expected for key, expected in expected_ack.items()):
        raise ValueError(f"{context} commit_ack changes request/watermark identity")
    expected_human = {
        "protocol_version": collection_protocol.PIPER_BRIDGE_PROTOCOL_VERSION,
        "message_type": "human_command",
        "sequence": 1,
        "active_sides": expected_active_sides,
        "commit_request_id": request.get("request_id"),
        "commit_requested_command_seq": request.get("requested_command_seq"),
        "commit_intervention_id": request.get("intervention_id"),
    }
    if any(human.get(key) != expected for key, expected in expected_human.items()):
        raise ValueError(f"{context} first_human_command changes commit identity")
    resume_bridge_sequence, _, _ = _reset_resume_hardware_identity(reset_audit)
    ack_hardware, bridge_sequence = _validate_v5_human_hardware_apply(
        ack.get("hardware_apply"),
        reset_audit=reset_audit,
        minimum_bridge_sequence=resume_bridge_sequence,
        context=context,
    )
    human_hardware, human_bridge_sequence = _validate_v5_human_hardware_apply(
        human.get("hardware_apply"),
        reset_audit=reset_audit,
        minimum_bridge_sequence=resume_bridge_sequence,
        context=context,
    )
    if human_hardware != ack_hardware or human_bridge_sequence != bridge_sequence:
        raise ValueError(f"{context} ACK and command identify different hardware writes")
    action = _action14(human.get("action"), context=f"{context} action")
    raw = _action14(human.get("raw_master_action"), context=f"{context} raw master action")
    if any(not 0.0 <= raw[index] <= 0.12 for index in (6, 13)):
        raise ValueError(f"{context} raw gripper feedback is invalid")
    _validate_piper_saturation(
        human.get("gripper_saturation"),
        raw_action=raw,
        applied_action=action,
        context=context,
    )
    timestamp = _finite_record_timestamp(
        ack.get("hardware_command_timestamp"),
        "hardware_commit_proof.hardware_command_timestamp",
        line_number,
    )
    effective_at = _finite_record_timestamp(change.get("effective_at"), "change.effective_at", line_number)
    receipts = ack_hardware["driver_ack_receipt_monotonic"]
    feedback = human.get("master_feedback_timestamps")
    rate = human.get("servo_rate_hz")
    if (
        human.get("hardware_command_timestamp") != timestamp
        or not math.isclose(timestamp, effective_at, rel_tol=0.0, abs_tol=1e-12)
        or not math.isclose(timestamp, max(receipts.values()), rel_tol=0.0, abs_tol=1e-12)
        or isinstance(rate, bool)
        or not isinstance(rate, int | float)
        or not math.isfinite(rate)
        or float(rate) <= 0.0
        or not isinstance(feedback, Mapping)
        or set(feedback) != set(expected_active_sides)
        or any(
            isinstance(feedback_timestamp, bool)
            or not isinstance(feedback_timestamp, int | float)
            or not math.isfinite(feedback_timestamp)
            or float(feedback_timestamp) > timestamp
            for feedback_timestamp in feedback.values()
        )
    ):
        raise ValueError(f"{context} hardware/feedback timestamp boundary is invalid")
    intervention_id = request.get("intervention_id")
    if not isinstance(intervention_id, str) or not intervention_id:
        raise ValueError(f"{context} has no intervention identity")
    return _HumanCommitAudit(
        line_number=line_number,
        intervention_id=intervention_id,
        command_timestamp=timestamp,
        bridge_command_sequence=bridge_sequence,
    )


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
    _validate_global_transition_audit_sequence(records)
    if contract.reset_protocol_version is not None:
        _validate_global_control_command_sequence(records)
    relevant_types = {
        "attempt_reserved",
        "attempt_start_failed",
        "reset_started",
        "reset_completed",
        "reset_failed",
        "policy_resumed_after_reset",
        "policy_resume_failed_after_reset",
        "attempt_started",
        "policy_decision",
        "control_requested",
        "transition_hardware_command",
        "transition_audit_sealed",
        "control_effective",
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
    """Verify and load every POLICY/HUMAN/TRANSITION/RESET observation sidecar.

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


def _validate_policy_resume_proof(
    record: Mapping[str, Any],
    *,
    line_number: int,
    expected_common: Mapping[str, Any],
    completion_timestamp: float,
    final_bridge_command_sequence: int,
    reset_boot_ids: Mapping[str, str],
    reset_active_sides: Sequence[str],
    episode_id: str,
    final_command_id: int,
) -> tuple[dict[str, Any], float]:
    """Validate the durable exact-token POLICY barrier after RESET."""

    if (
        any(record.get(key) != value for key, value in expected_common.items())
        or record.get("training_eligible") is not False
        or record.get("reset_config_hash_algorithm") != "sha256"
    ):
        raise ValueError(
            f"policy_resumed_after_reset at JSONL line {line_number} changes RESET identity/training metadata"
        )
    proof = record.get("policy_resume_proof")
    base_proof_keys = {
        "schema_version",
        "reset_transaction_id",
        "attempt_number",
        "reset_config_id",
        "reset_config_hash",
        "bridge_epoch",
        "policy_token",
        "policy_bridge_command_sequence",
        "policy_apply_ack",
    }
    if not isinstance(proof, Mapping):
        raise ValueError(f"policy_resumed_after_reset at JSONL line {line_number} has invalid proof schema")
    proof_version = proof.get("schema_version")
    legacy_proof = proof_version == "tailrl_policy_resume_proof_v1"
    proof_keys = (
        base_proof_keys
        if legacy_proof
        else base_proof_keys
        | {
            "seed_action",
            "pre_seed_qpos",
            "pre_seed_observation_ref",
        }
    )
    if (
        proof_version not in {"tailrl_policy_resume_proof_v1", collection_protocol.POLICY_RESUME_PROOF_SCHEMA_VERSION}
        or set(proof) != proof_keys
    ):
        raise ValueError(f"policy_resumed_after_reset at JSONL line {line_number} has invalid proof schema")
    proof_identity = {
        "schema_version": proof_version,
        "reset_transaction_id": expected_common["reset_transaction_id"],
        "attempt_number": expected_common["attempt_number"],
        "reset_config_id": expected_common["reset_config_id"],
        "reset_config_hash": expected_common["reset_config_hash"],
        "bridge_epoch": expected_common["bridge_epoch"],
    }
    if any(proof.get(key) != value for key, value in proof_identity.items()):
        raise ValueError(f"policy_resumed_after_reset at JSONL line {line_number} proof identity is invalid")

    token = proof.get("policy_token")
    if not isinstance(token, Mapping) or set(token) != {
        "source_session",
        "source_sequence",
        "publish_monotonic_seconds",
    }:
        raise ValueError(f"policy_resumed_after_reset at JSONL line {line_number} has invalid token schema")
    source_session = token.get("source_session")
    if (
        not isinstance(source_session, str)
        or not source_session.startswith(collection_protocol.POLICY_SOURCE_PREFIX)
        or len(source_session) > 160
    ):
        raise ValueError(f"policy_resumed_after_reset at JSONL line {line_number} has invalid source session")
    source_sequence = _required_positive_int(
        token.get("source_sequence"),
        "policy_resume.policy_token.source_sequence",
        line_number,
    )
    published = _finite_record_timestamp(
        token.get("publish_monotonic_seconds"),
        "policy_resume.policy_token.publish_monotonic_seconds",
        line_number,
    )
    if published < completion_timestamp:
        raise ValueError(f"policy_resumed_after_reset at JSONL line {line_number} predates RESET completion")
    bridge_sequence = _required_positive_int(
        proof.get("policy_bridge_command_sequence"),
        "policy_resume.policy_bridge_command_sequence",
        line_number,
    )
    if bridge_sequence <= final_bridge_command_sequence:
        raise ValueError(f"policy_resumed_after_reset at JSONL line {line_number} bridge command does not follow RESET")

    seed_action: list[float] | None = None
    if not legacy_proof:
        vectors: list[np.ndarray] = []
        for raw, name in (
            (proof.get("seed_action"), "seed_action"),
            (proof.get("pre_seed_qpos"), "pre_seed_qpos"),
        ):
            try:
                vector = np.asarray(raw, dtype=np.float64)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"policy_resumed_after_reset {name} must be a finite 14-vector") from exc
            if vector.shape != (14,) or not np.isfinite(vector).all():
                raise ValueError(f"policy_resumed_after_reset {name} must be a finite 14-vector")
            vectors.append(vector)
        expected_seed = vectors[1].copy()
        expected_seed[[6, 13]] = np.clip(expected_seed[[6, 13]], 0.0, 0.1)
        if not np.array_equal(vectors[0], expected_seed):
            raise ValueError("policy_resumed_after_reset seed does not equal clipped pre-seed qpos")
        seed_action = vectors[0].tolist()
        reference = _observation_artifact_reference(
            proof.get("pre_seed_observation_ref"),
            context=f"policy_resumed_after_reset at JSONL line {line_number}",
        )
        if reference.kind != f"policy_resume_seed_{episode_id}" or reference.inference_index != final_command_id + 1:
            raise ValueError("policy_resumed_after_reset pre-seed observation reference identity is invalid")

    ack = proof.get("policy_apply_ack")
    ack_keys = {
        "schema_version",
        "source_session",
        "source_sequence",
        "publish_monotonic_seconds",
        "ack_receipt_monotonic_seconds",
        "ack_semantics",
        "bridge",
    }
    if not isinstance(ack, Mapping) or set(ack) != ack_keys:
        raise ValueError(f"policy_resumed_after_reset at JSONL line {line_number} has invalid env ACK schema")
    if (
        ack.get("schema_version") != collection_protocol.POLICY_ENV_ACK_SCHEMA_VERSION
        or ack.get("source_session") != source_session
        or ack.get("source_sequence") != source_sequence
        or ack.get("publish_monotonic_seconds") != published
        or ack.get("ack_semantics") != collection_protocol.POLICY_ACK_SEMANTICS
    ):
        raise ValueError(f"policy_resumed_after_reset at JSONL line {line_number} env ACK changes its token")
    acknowledged = _finite_record_timestamp(
        ack.get("ack_receipt_monotonic_seconds"),
        "policy_resume.ack_receipt_monotonic_seconds",
        line_number,
    )
    if acknowledged < published:
        raise ValueError(f"policy_resumed_after_reset at JSONL line {line_number} ACK predates publication")

    bridge = ack.get("bridge")
    bridge_keys = {
        "schema_version",
        "policy_source_session",
        "policy_source_sequence",
        "bridge_session_id",
        "puppet_command_session_id",
        "puppet_command_sequence",
        "driver_boot_ids",
        "driver_ack_receipt_monotonic",
        "active_master_sides",
        "master_jointctrl_returned",
        "ack_semantics",
    }
    expected_bridge_version = (
        "tailrl_policy_applied_v1" if legacy_proof else collection_protocol.POLICY_BRIDGE_ACK_SCHEMA_VERSION
    )
    if not legacy_proof:
        bridge_keys.add("applied_action")
    epoch = expected_common["bridge_epoch"]
    if not isinstance(bridge, Mapping) or set(bridge) != bridge_keys:
        raise ValueError(f"policy_resumed_after_reset at JSONL line {line_number} has invalid bridge ACK schema")
    if (
        bridge.get("schema_version") != expected_bridge_version
        or bridge.get("policy_source_session") != source_session
        or bridge.get("policy_source_sequence") != source_sequence
        or bridge.get("bridge_session_id") != epoch
        or bridge.get("puppet_command_session_id") != f"tailrl_bridge_command:{epoch}"
        or bridge.get("puppet_command_sequence") != bridge_sequence
        or bridge.get("driver_boot_ids") != reset_boot_ids
        or bridge.get("active_master_sides") != list(reset_active_sides)
        or bridge.get("master_jointctrl_returned") is not True
        or bridge.get("ack_semantics") != collection_protocol.POLICY_ACK_SEMANTICS
    ):
        raise ValueError(
            f"policy_resumed_after_reset at JSONL line {line_number} bridge ACK changes token/epoch/hardware"
        )
    if not legacy_proof and bridge.get("applied_action") != seed_action:
        raise ValueError(f"policy_resumed_after_reset at JSONL line {line_number} ACK action differs from its seed")
    receipts = bridge.get("driver_ack_receipt_monotonic")
    if not isinstance(receipts, Mapping) or set(receipts) != {"left", "right"}:
        raise ValueError(f"policy_resumed_after_reset at JSONL line {line_number} has invalid driver receipts")
    receipt_values = [
        _finite_record_timestamp(value, "policy_resume.driver_ack_receipt_monotonic", line_number)
        for value in receipts.values()
    ]
    if min(receipt_values) < published or acknowledged < max(receipt_values):
        raise ValueError(f"policy_resumed_after_reset at JSONL line {line_number} has invalid ACK ordering")
    recorded_at = _finite_record_timestamp(
        record.get("monotonic_timestamp"),
        "policy_resumed_after_reset.monotonic_timestamp",
        line_number,
    )
    if recorded_at < acknowledged:
        raise ValueError(f"policy_resumed_after_reset at JSONL line {line_number} was recorded before its ACK")
    return dict(proof), recorded_at


def _collection_reset_contract(
    items: Sequence[tuple[int, Mapping[str, Any], _CollectionIdentity]],
    *,
    identity: _CollectionIdentity,
    attempt_line: int,
    attempt: Mapping[str, Any],
    contract: _CollectionContract,
) -> _ResetCollectionAudit | None:
    """Validate the durable pre-attempt RESET transaction for protocol v1."""

    reset_steps = [
        (line, record)
        for line, record, _ in items
        if record.get("record_type") == "control_step" and record.get("source") == schema.ControlSource.RESET.value
    ]
    reset_records_present = any(
        record.get("record_type")
        in {
            "attempt_reserved",
            "attempt_start_failed",
            "reset_started",
            "reset_completed",
            "reset_failed",
            "policy_resumed_after_reset",
            "policy_resume_failed_after_reset",
        }
        for _, record, _ in items
    ) or bool(reset_steps)
    if contract.reset_protocol_version is None:
        if reset_records_present:
            raise ValueError(
                f"episode {identity.episode_id!r} contains RESET v1 records without a collection protocol lock"
            )
        return None
    if contract.reset_protocol_version != collection_protocol.RESET_PROTOCOL_VERSION:
        raise ValueError(f"episode {identity.episode_id!r} uses an unsupported RESET protocol")

    failures = [
        (line, record)
        for line, record, _ in items
        if record.get("record_type") in {"attempt_start_failed", "reset_failed", "policy_resume_failed_after_reset"}
    ]
    if failures:
        line, record = failures[0]
        raise ValueError(
            f"episode {identity.episode_id!r} has non-trainable {record.get('record_type')} at JSONL line {line}"
        )

    def unique(record_type: str) -> tuple[int, Mapping[str, Any]]:
        matches = [(line, record) for line, record, _ in items if record.get("record_type") == record_type]
        if len(matches) != 1:
            raise ValueError(
                f"episode {identity.episode_id!r} requires exactly one {record_type} record, got {len(matches)}"
            )
        return matches[0]

    reserved_line, reserved = unique("attempt_reserved")
    started_line, started = unique("reset_started")
    completed_line, completed = unique("reset_completed")
    resumed_line, resumed = unique("policy_resumed_after_reset")
    if not reset_steps:
        raise ValueError(f"episode {identity.episode_id!r} RESET requires at least one control_step")
    if not (
        reserved_line
        < started_line
        < reset_steps[0][0]
        <= reset_steps[-1][0]
        < completed_line
        < resumed_line
        < attempt_line
    ):
        raise ValueError(
            f"episode {identity.episode_id!r} RESET ordering must be attempt_reserved -> reset_started -> "
            "RESET steps -> reset_completed -> policy_resumed_after_reset -> attempt_started"
        )
    for line_number, record, _ in items:
        if started_line < line_number < completed_line and not (
            record.get("record_type") == "control_step" and record.get("source") == schema.ControlSource.RESET.value
        ):
            raise ValueError(
                f"episode {identity.episode_id!r} RESET control records are not contiguous at JSONL line {line_number}"
            )

    attempt_number = _required_positive_int(started.get("attempt_number"), "reset_started.attempt_number", started_line)
    for line_number, record, label in (
        (reserved_line, reserved, "attempt_reserved"),
        (completed_line, completed, "reset_completed"),
        (resumed_line, resumed, "policy_resumed_after_reset"),
        (attempt_line, attempt, "attempt_started"),
    ):
        if (
            _required_positive_int(record.get("attempt_number"), f"{label}.attempt_number", line_number)
            != attempt_number
        ):
            raise ValueError(
                f"episode {identity.episode_id!r} RESET attempt_number changes at JSONL line {line_number}"
            )

    reset_transaction_id = started.get("reset_transaction_id")
    if (
        not isinstance(reset_transaction_id, str)
        or not reset_transaction_id.startswith("reset:")
        or len(reset_transaction_id) != 70
        or any(character not in "0123456789abcdef" for character in reset_transaction_id[6:])
    ):
        raise ValueError(f"reset_started at JSONL line {started_line} has an invalid reset_transaction_id")
    reset_config_id = started.get("reset_config_id")
    if reset_config_id != identity.initial_config_id:
        raise ValueError(f"reset_started at JSONL line {started_line} reset_config_id disagrees with identity")
    reset_config = started.get("reset_config")
    if not isinstance(reset_config, Mapping):
        raise ValueError(f"reset_started at JSONL line {started_line} has no reset_config object")
    reserved_metadata = reserved.get("initial_config_metadata")
    if not isinstance(reserved_metadata, Mapping):
        raise ValueError(f"attempt_reserved at JSONL line {reserved_line} has invalid initial_config_metadata")
    try:
        normalized_config = collection_protocol.validate_reset_config(
            reset_config,
            initial_config_metadata=reserved_metadata,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid reset_config at JSONL line {started_line}: {exc}") from exc
    attempt_metadata = attempt.get("initial_config_metadata")
    if attempt_metadata != reserved_metadata:
        raise ValueError("attempt_started initial_config_metadata differs from the RESET reservation")
    reset_config_hash = started.get("reset_config_hash")
    if not isinstance(reset_config_hash, str) or reset_config_hash != collection_protocol.canonical_reset_config_hash(
        normalized_config
    ):
        raise ValueError(f"reset_started at JSONL line {started_line} has an invalid canonical reset_config_hash")
    bridge_epoch = started.get("bridge_epoch")
    if (
        not isinstance(bridge_epoch, str)
        or len(bridge_epoch) != 32
        or any(character not in "0123456789abcdef" for character in bridge_epoch)
    ):
        raise ValueError(f"reset_started at JSONL line {started_line} has an invalid bridge_epoch")
    reset_source_session = started.get("reset_source_session")
    if not isinstance(reset_source_session, str) or not reset_source_session.strip() or len(reset_source_session) > 160:
        raise ValueError(f"reset_started at JSONL line {started_line} has an invalid reset_source_session")
    first_command_id = _required_nonnegative_int(
        started.get("first_command_id"),
        "reset_started.first_command_id",
        started_line,
    )
    if started.get("reset_config_hash_algorithm") != "sha256" or started.get("training_eligible") is not False:
        raise ValueError(f"reset_started at JSONL line {started_line} has invalid hash/training metadata")

    expected_common = {
        "reset_transaction_id": reset_transaction_id,
        "attempt_number": attempt_number,
        "reset_config_id": reset_config_id,
        "reset_config_hash": reset_config_hash,
        "bridge_epoch": bridge_epoch,
        "reset_source_session": reset_source_session,
    }
    expected_steps = max(
        1,
        int(float(normalized_config["move_time_seconds"]) * int(normalized_config["control_rate_hz"])),
    )
    if len(reset_steps) != expected_steps:
        raise ValueError(
            f"episode {identity.episode_id!r} RESET step count does not match its hashed trajectory program"
        )
    target_action = np.asarray(collection_protocol.reset_config_final_action(normalized_config), dtype=np.float64)
    target_action[:6] = np.asarray(target_action[:6], dtype=np.float32)
    target_action[7:13] = np.asarray(target_action[7:13], dtype=np.float32)
    previous_bridge_sequence: int | None = None
    previous_publish: float | None = None
    final_ack: Mapping[str, Any] | None = None
    final_action: schema.JsonValue = None
    final_command_timestamp = 0.0
    final_command_id = -1
    reset_boot_ids: Mapping[str, str] | None = None
    reset_active_sides: list[str] | None = None
    reset_start_action: np.ndarray | None = None
    reset_step_timings: list[dict[str, Any]] = []
    for index, (line_number, record) in enumerate(reset_steps, start=1):
        command_id = _control_command_number(record.get("command_id"), line_number=line_number)
        if command_id != first_command_id + index - 1:
            raise ValueError(f"RESET control_step at JSONL line {line_number} has non-contiguous global command_id")
        command_timestamp = _finite_record_timestamp(
            record.get("command_timestamp"),
            "RESET command_timestamp",
            line_number,
        )
        observation_timestamp = _finite_record_timestamp(
            record.get("observation_timestamp"),
            "RESET observation_timestamp",
            line_number,
        )
        observation_ref = record.get("observation_ref")
        try:
            observation_codec.validate_reset_control_reference(
                observation_ref,
                episode_id=identity.episode_id,
                command_id=command_id,
            )
        except observation_codec.ObservationArtifactError as exc:
            raise ValueError(
                f"RESET control_step at JSONL line {line_number} has invalid observation_ref: {exc}"
            ) from exc
        if (
            record.get("raw_prediction") is not None
            or record.get("chunk_metadata") is not None
            or record.get("intervention_id") is not None
            or record.get("ever_intervened") is not False
            or record.get("correction_valid") is not False
            or record.get("correction_exclusion_reason") != "reset_control"
        ):
            raise ValueError(f"RESET control_step at JSONL line {line_number} is not excluded from training")
        conversion = record.get("action_conversion")
        conversion_keys = {
            "schema_version",
            "training_eligible",
            "correction_exclusion_reason",
            "reset_transaction_id",
            "attempt_number",
            "reset_config_id",
            "reset_config_hash",
            "bridge_epoch",
            "reset_source_session",
            "reset_source_sequence",
            "bridge_command_sequence",
            "final",
            "reset_ack",
            "reset_input_conversion",
            "reset_start_qpos",
            "reset_step_timing",
        }
        if not isinstance(conversion, Mapping) or set(conversion) != conversion_keys:
            raise ValueError(f"RESET control_step at JSONL line {line_number} has invalid conversion schema")
        if (
            conversion.get("schema_version") != collection_protocol.RESET_CONTROL_SCHEMA_VERSION
            or conversion.get("training_eligible") is not False
            or conversion.get("correction_exclusion_reason") != "reset_control"
            or any(conversion.get(key) != value for key, value in expected_common.items())
        ):
            raise ValueError(f"RESET control_step at JSONL line {line_number} conversion identity is invalid")
        input_conversion = conversion.get("reset_input_conversion")
        if input_conversion is None:
            if index == 1:
                raise ValueError(f"first RESET control_step at JSONL line {line_number} omits reset_input_conversion")
        else:
            try:
                normalized_input = collection_protocol.validate_reset_input_conversion(input_conversion)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"RESET control_step at JSONL line {line_number} has invalid reset_input_conversion: {exc}"
                ) from exc
            if index == 1:
                executed = record.get("executed_command")
                if (
                    not isinstance(executed, Sequence)
                    or isinstance(executed, str | bytes)
                    or len(executed) != 14
                    or not math.isclose(
                        float(executed[6]),
                        normalized_input["left"]["clipped_m"],
                        rel_tol=0.0,
                        abs_tol=1e-12,
                    )
                    or not math.isclose(
                        float(executed[13]),
                        normalized_input["right"]["clipped_m"],
                        rel_tol=0.0,
                        abs_tol=1e-12,
                    )
                ):
                    raise ValueError(
                        f"first RESET control_step at JSONL line {line_number} disagrees with clipped input grippers"
                    )
        start_qpos = conversion.get("reset_start_qpos")
        if index == 1:
            try:
                raw_start = np.asarray(start_qpos, dtype=np.float64)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("first RESET step has invalid reset_start_qpos") from exc
            if raw_start.shape != (14,) or not np.isfinite(raw_start).all() or input_conversion is None:
                raise ValueError("first RESET step requires a finite reset_start_qpos and conversion")
            if (
                float(raw_start[6]) != normalized_input["left"]["raw_m"]
                or float(raw_start[13]) != normalized_input["right"]["raw_m"]
            ):
                raise ValueError("first RESET start qpos disagrees with raw gripper conversion evidence")
            reset_start_action = raw_start.copy()
            reset_start_action[6] = normalized_input["left"]["clipped_m"]
            reset_start_action[13] = normalized_input["right"]["clipped_m"]
        elif start_qpos is not None:
            raise ValueError("only the first RESET step may carry reset_start_qpos")
        if reset_start_action is None:  # pragma: no cover - first step initializes it
            raise RuntimeError("RESET audit lost its start action")
        expected_action = np.linspace(reset_start_action, target_action, expected_steps)[index - 1]
        try:
            executed_array = np.asarray(record.get("executed_command"), dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"RESET control_step at JSONL line {line_number} has invalid executed action") from exc
        if executed_array.shape != (14,) or not np.allclose(
            executed_array,
            expected_action,
            rtol=0.0,
            atol=1e-12,
        ):
            raise ValueError(
                f"RESET control_step at JSONL line {line_number} differs from its hashed np.linspace program"
            )

        timing = conversion.get("reset_step_timing")
        timing_keys = {
            "schema_version",
            "target_control_rate_hz",
            "scheduled_publish_monotonic_seconds",
            "publish_monotonic_seconds",
            "ack_receipt_monotonic_seconds",
            "schedule_overrun_seconds",
        }
        if not isinstance(timing, Mapping) or set(timing) != timing_keys:
            raise ValueError(f"RESET control_step at JSONL line {line_number} has invalid timing schema")
        scheduled = _finite_record_timestamp(
            timing.get("scheduled_publish_monotonic_seconds"),
            "reset_step_timing.scheduled_publish_monotonic_seconds",
            line_number,
        )
        published = _finite_record_timestamp(
            timing.get("publish_monotonic_seconds"),
            "reset_step_timing.publish_monotonic_seconds",
            line_number,
        )
        env_received = _finite_record_timestamp(
            timing.get("ack_receipt_monotonic_seconds"),
            "reset_step_timing.ack_receipt_monotonic_seconds",
            line_number,
        )
        overrun = _finite_record_timestamp(
            timing.get("schedule_overrun_seconds"),
            "reset_step_timing.schedule_overrun_seconds",
            line_number,
        )
        if (
            timing.get("schema_version") != "tailrl_reset_step_timing_v1"
            or timing.get("target_control_rate_hz") != int(normalized_config["control_rate_hz"])
            or not math.isclose(overrun, max(0.0, published - scheduled), rel_tol=0.0, abs_tol=1e-12)
            or env_received < published
            or (
                previous_publish is not None
                and published < previous_publish + 1.0 / int(normalized_config["control_rate_hz"]) - 1e-9
            )
        ):
            raise ValueError(f"RESET control_step at JSONL line {line_number} has invalid timing/cadence")
        previous_publish = published
        reset_step_timings.append(dict(timing))
        source_sequence = _required_positive_int(
            conversion.get("reset_source_sequence"),
            "reset_source_sequence",
            line_number,
        )
        if source_sequence != index:
            raise ValueError(f"RESET source sequence at JSONL line {line_number} must be contiguous from one")
        bridge_sequence = _required_positive_int(
            conversion.get("bridge_command_sequence"),
            "bridge_command_sequence",
            line_number,
        )
        if previous_bridge_sequence is not None and bridge_sequence != previous_bridge_sequence + 1:
            raise ValueError("RESET bridge command sequence must advance exactly once per source token")
        previous_bridge_sequence = bridge_sequence
        expected_final = index == len(reset_steps)
        if conversion.get("final") is not expected_final:
            raise ValueError("only the last RESET control_step may carry final=true")
        env_ack = conversion.get("reset_ack")
        env_ack_keys = {
            "schema_version",
            "reset_source_session",
            "reset_transaction_id",
            "reset_source_sequence",
            "publish_monotonic_seconds",
            "ack_receipt_monotonic_seconds",
            "bridge",
        }
        if not isinstance(env_ack, Mapping) or set(env_ack) != env_ack_keys:
            raise ValueError(f"RESET control_step at JSONL line {line_number} has invalid env ACK schema")
        if (
            env_ack.get("schema_version") != "piper_env_reset_ack_v1"
            or env_ack.get("reset_source_session") != reset_source_session
            or env_ack.get("reset_transaction_id") != reset_transaction_id
            or env_ack.get("reset_source_sequence") != source_sequence
            or env_ack.get("publish_monotonic_seconds") != published
            or env_ack.get("ack_receipt_monotonic_seconds") != env_received
            or command_timestamp != env_received
            or published < observation_timestamp
        ):
            raise ValueError(f"RESET env ACK at JSONL line {line_number} changes identity/timing")
        ack = env_ack.get("bridge")
        ack_keys = {
            "schema_version",
            "reset_source_session",
            "reset_transaction_id",
            "reset_source_sequence",
            "attempt_number",
            "reset_config_id",
            "reset_config_hash",
            "bridge_epoch",
            "bridge_command_sequence",
            "final",
            "applied_action",
            "hardware_apply",
        }
        if not isinstance(ack, Mapping) or set(ack) != ack_keys:
            raise ValueError(f"RESET control_step at JSONL line {line_number} has invalid exact ACK schema")
        expected_ack = {
            "schema_version": collection_protocol.RESET_ACK_SCHEMA_VERSION,
            **expected_common,
            "reset_source_sequence": source_sequence,
            "bridge_command_sequence": bridge_sequence,
            "final": expected_final,
        }
        if any(ack.get(key) != value for key, value in expected_ack.items()):
            raise ValueError(f"RESET ACK at JSONL line {line_number} changes token/config/epoch/final")
        if ack.get("applied_action") != record.get("executed_command"):
            raise ValueError(f"RESET ACK at JSONL line {line_number} applied_action differs from executed_command")
        hardware = ack.get("hardware_apply")
        hardware_keys = {
            "source",
            "bridge_session_id",
            "puppet_command_session_id",
            "bridge_command_sequence",
            "driver_boot_ids",
            "driver_ack_receipt_monotonic",
            "active_master_sides",
            "master_jointctrl_returned",
            "ack_semantics",
        }
        if not isinstance(hardware, Mapping) or set(hardware) != hardware_keys:
            raise ValueError(f"RESET ACK at JSONL line {line_number} has invalid hardware_apply schema")
        if (
            hardware.get("source") != "reset"
            or hardware.get("bridge_session_id") != bridge_epoch
            or hardware.get("puppet_command_session_id") != f"tailrl_bridge_command:{bridge_epoch}"
            or hardware.get("bridge_command_sequence") != bridge_sequence
        ):
            raise ValueError(f"RESET hardware_apply at JSONL line {line_number} has invalid source/session/sequence")
        boot_ids = hardware.get("driver_boot_ids")
        receipts = hardware.get("driver_ack_receipt_monotonic")
        if not isinstance(boot_ids, Mapping) or set(boot_ids) != {"left", "right"}:
            raise ValueError(f"RESET hardware_apply at JSONL line {line_number} has invalid driver boot IDs")
        if not isinstance(receipts, Mapping) or set(receipts) != {"left", "right"}:
            raise ValueError(f"RESET hardware_apply at JSONL line {line_number} has invalid driver receipts")
        for boot_id in boot_ids.values():
            if (
                not isinstance(boot_id, str)
                or len(boot_id) != 32
                or any(character not in "0123456789abcdef" for character in boot_id)
            ):
                raise ValueError(f"RESET hardware_apply at JSONL line {line_number} has invalid driver boot ID")
        receipt_values = [
            _finite_record_timestamp(value, "RESET driver_ack_receipt_monotonic", line_number)
            for value in receipts.values()
        ]
        if min(receipt_values) < published or env_received < max(receipt_values):
            raise ValueError(f"RESET ACK at JSONL line {line_number} has invalid publish/driver/env ordering")
        if reset_boot_ids is None:
            reset_boot_ids = dict(boot_ids)
        elif boot_ids != reset_boot_ids:
            raise ValueError(f"RESET hardware_apply at JSONL line {line_number} changes driver boot identity")
        if command_timestamp < observation_timestamp:
            raise ValueError(f"RESET control_step at JSONL line {line_number} has invalid ACK timing")
        active_sides = hardware.get("active_master_sides")
        if (
            not isinstance(active_sides, list)
            or not active_sides
            or len(active_sides) != len(set(active_sides))
            or any(side not in {"left", "right"} for side in active_sides)
            or hardware.get("master_jointctrl_returned") is not True
            or hardware.get("ack_semantics") != collection_protocol.POLICY_ACK_SEMANTICS
        ):
            raise ValueError(f"RESET hardware_apply at JSONL line {line_number} has invalid applied evidence")
        if reset_active_sides is None:
            reset_active_sides = list(active_sides)
        elif active_sides != reset_active_sides:
            raise ValueError(f"RESET hardware_apply at JSONL line {line_number} changes active-master sides")
        final_ack = env_ack
        final_action = record.get("executed_command")
        final_command_timestamp = command_timestamp
        final_command_id = command_id

    expected_target = collection_protocol.reset_config_final_action(normalized_config)
    if final_action != expected_target:
        raise ValueError(f"episode {identity.episode_id!r} RESET final action differs from reset_config target")
    if (
        final_ack is None or previous_bridge_sequence is None or reset_boot_ids is None or reset_active_sides is None
    ):  # pragma: no cover - reset_steps is non-empty
        raise RuntimeError("RESET audit lost its final ACK")
    completion_timestamp = _finite_record_timestamp(
        completed.get("monotonic_timestamp"),
        "reset_completed.monotonic_timestamp",
        completed_line,
    )
    completion_expected = {
        **expected_common,
        "reset_config_hash_algorithm": "sha256",
        "reset_step_count": len(reset_steps),
        "first_command_id": first_command_id,
        "final_command_id": final_command_id,
        "final_source_sequence": len(reset_steps),
        "final_bridge_command_sequence": previous_bridge_sequence,
        "final_action": final_action,
        "final_ack": final_ack,
        "reset_timing_summary": {
            "schema_version": "tailrl_reset_timing_summary_v1",
            "target_control_rate_hz": int(normalized_config["control_rate_hz"]),
            "actual_duration_seconds": (
                float(reset_step_timings[-1]["ack_receipt_monotonic_seconds"])
                - float(reset_step_timings[0]["publish_monotonic_seconds"])
            ),
            "effective_publish_hz": (
                None
                if len(reset_step_timings) <= 1
                else (len(reset_step_timings) - 1)
                / (
                    float(reset_step_timings[-1]["publish_monotonic_seconds"])
                    - float(reset_step_timings[0]["publish_monotonic_seconds"])
                )
            ),
            "schedule_overrun_count": sum(
                float(item["schedule_overrun_seconds"]) > 1e-9 for item in reset_step_timings
            ),
        },
        "training_eligible": False,
    }
    if any(completed.get(key) != value for key, value in completion_expected.items()):
        raise ValueError(f"reset_completed at JSONL line {completed_line} does not match the final durable RESET step")
    if completion_timestamp < final_command_timestamp:
        raise ValueError(f"reset_completed at JSONL line {completed_line} predates its final ACK")
    policy_resume_proof, resume_timestamp = _validate_policy_resume_proof(
        resumed,
        line_number=resumed_line,
        expected_common=expected_common,
        completion_timestamp=completion_timestamp,
        final_bridge_command_sequence=previous_bridge_sequence,
        reset_boot_ids=reset_boot_ids,
        reset_active_sides=reset_active_sides,
        episode_id=identity.episode_id,
        final_command_id=final_command_id,
    )
    attempt_timestamp = _finite_record_timestamp(
        attempt.get("monotonic_timestamp"),
        "attempt_started.monotonic_timestamp",
        attempt_line,
    )
    attempt_expected = {
        **expected_common,
        "reset_config_hash_algorithm": "sha256",
        "reset_step_count": len(reset_steps),
        "reset_final_command_id": final_command_id,
        "reset_final_source_sequence": len(reset_steps),
        "reset_final_bridge_command_sequence": previous_bridge_sequence,
        "policy_resume_proof": policy_resume_proof,
        "reset_confirmed": True,
    }
    if any(attempt.get(key) != value for key, value in attempt_expected.items()):
        raise ValueError(f"attempt_started at JSONL line {attempt_line} does not match reset_completed")
    if attempt_timestamp < resume_timestamp:
        raise ValueError(f"attempt_started at JSONL line {attempt_line} predates policy_resumed_after_reset")
    return _ResetCollectionAudit(
        attempt_number=attempt_number,
        reset_transaction_id=reset_transaction_id,
        reset_config=normalized_config,
        reset_config_hash=reset_config_hash,
        bridge_epoch=bridge_epoch,
        reset_source_session=reset_source_session,
        step_count=len(reset_steps),
        first_command_id=first_command_id,
        final_command_id=final_command_id,
        final_source_sequence=len(reset_steps),
        final_bridge_command_sequence=previous_bridge_sequence,
        final_action=final_action,
        driver_boot_ids=dict(reset_boot_ids),
        active_master_sides=tuple(reset_active_sides),
        policy_resume_proof=policy_resume_proof,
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

    reset_failures = [
        (line, record)
        for line, record, _ in items
        if record.get("record_type") in {"attempt_start_failed", "reset_failed", "policy_resume_failed_after_reset"}
    ]
    if contract.reset_protocol_version is not None and reset_failures:
        failure_line, failure_record = reset_failures[0]
        raise ValueError(
            f"episode {first_identity.episode_id!r} has non-trainable "
            f"{failure_record.get('record_type')} at JSONL line {failure_line}"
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
    reset_audit = _collection_reset_contract(
        items,
        identity=first_identity,
        attempt_line=attempt_line,
        attempt=attempt,
        contract=contract,
    )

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
    boundary_reason = boundary_data.reason
    boundary_timestamp = boundary_data.timestamp
    intervention_id = boundary_data.intervention_id
    transition_audits, human_commit_audits = _collection_transition_contract(
        items,
        episode_id=first_identity.episode_id,
        boundary=boundary_data,
        boundary_observation_ref=boundary_observation_ref,
        reset_audit=reset_audit,
    )
    transition_audits_by_command_id = {audit.command_id: audit for audit in transition_audits}
    control_records = [(line, record) for line, record, _ in items if record.get("record_type") == "control_step"]
    if not control_records:
        raise ValueError(f"episode {first_identity.episode_id!r} has no control_step records")
    correction_reviews = _collection_correction_reviews(items, first_identity.episode_id)

    steps: list[schema.RolloutStep] = []
    intervention_latched = False
    chunks: dict[tuple[int, int], str] = {}
    human_intervention_ids: set[str] = set()
    transition_intervention_ids: set[str] = set()
    if reset_audit is None:
        previous_policy_source_sequence = 0
        previous_policy_bridge_sequence = 0
    else:
        (
            previous_policy_bridge_sequence,
            _,
            previous_policy_source_sequence,
        ) = _reset_resume_hardware_identity(reset_audit)
    previous_human_bridge_sequence: dict[str, int] = {
        intervention_id: audit.bridge_command_sequence for intervention_id, audit in human_commit_audits.items()
    }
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
            if reset_audit is not None:
                previous_policy_source_sequence, previous_policy_bridge_sequence = _validate_v5_policy_control_step(
                    record,
                    line_number=line_number,
                    reset_audit=reset_audit,
                    previous_source_sequence=previous_policy_source_sequence,
                    previous_bridge_sequence=previous_policy_bridge_sequence,
                )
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
        elif source in {schema.ControlSource.HUMAN, schema.ControlSource.TRANSITION, schema.ControlSource.RESET}:
            expected_kind = f"{source.value}_control_{first_identity.episode_id}"
            if parsed_observation_ref.kind != expected_kind:
                raise ValueError(
                    f"{source.value.upper()} control_step at JSONL line {line_number} "
                    "observation artifact kind must be "
                    f"{expected_kind!r}"
                )
            command_number = _control_command_number(record.get("command_id"), line_number=line_number)
            if parsed_observation_ref.inference_index != command_number:
                raise ValueError(
                    f"{source.value.upper()} control_step at JSONL line {line_number} observation inference_index "
                    f"{parsed_observation_ref.inference_index} does not match command_id {command_number}"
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
            if reset_audit is not None:
                commit_audit = human_commit_audits.get(step_intervention_id)
                if commit_audit is None:
                    raise ValueError(f"HUMAN control_step at JSONL line {line_number} has no durable v5 commit proof")
                previous_human_bridge_sequence[step_intervention_id] = _validate_v5_human_control_step(
                    record,
                    line_number=line_number,
                    reset_audit=reset_audit,
                    commit_audit=commit_audit,
                    previous_bridge_sequence=previous_human_bridge_sequence[step_intervention_id],
                )
        elif source is schema.ControlSource.TRANSITION:
            transition_intervention_ids.add(step_intervention_id)
            if correction_valid is not False or correction_exclusion_reason != "transition_control":
                raise ValueError(
                    f"TRANSITION control_step at JSONL line {line_number} must be excluded from correction training"
                )
            if record.get("raw_prediction") is not None:
                raise ValueError(
                    f"TRANSITION control_step at JSONL line {line_number} must not carry a policy prediction"
                )
            if record.get("chunk_metadata") is not None:
                raise ValueError(
                    f"TRANSITION control_step at JSONL line {line_number} must not carry policy chunk metadata"
                )
            conversion = record.get("action_conversion")
            if not isinstance(conversion, Mapping):
                raise ValueError(f"TRANSITION control_step at JSONL line {line_number} has no action_conversion object")
            transition_command_id = conversion.get("transition_command_id")
            audit = transition_audits_by_command_id.get(transition_command_id)
            if audit is None:
                raise ValueError(
                    f"TRANSITION control_step at JSONL line {line_number} does not reference a durable "
                    "transition_hardware_command"
                )
            capture_timing = conversion.get("capture_timing")
            step_observation_timestamp = _finite_record_timestamp(
                record.get("observation_timestamp"),
                "control_step.observation_timestamp",
                line_number,
            )
            if (
                any(conversion.get(key) != value for key, value in audit.action_conversion.items())
                or set(conversion).difference(audit.action_conversion) != {"capture_timing"}
                or not isinstance(capture_timing, Mapping)
                or record.get("executed_command") != audit.executed_command
                or not math.isclose(
                    _finite_record_timestamp(
                        capture_timing.get("snapshot_monotonic_seconds"),
                        "capture_timing.snapshot_monotonic_seconds",
                        line_number,
                    ),
                    step_observation_timestamp,
                    rel_tol=0.0,
                    abs_tol=1e-9,
                )
                or not math.isclose(
                    _finite_record_timestamp(
                        record.get("command_timestamp"),
                        "control_step.command_timestamp",
                        line_number,
                    ),
                    audit.command_timestamp,
                    rel_tol=0.0,
                    abs_tol=1e-9,
                )
                or step_intervention_id != audit.intervention_id
            ):
                raise ValueError(
                    f"TRANSITION control_step at JSONL line {line_number} disagrees with its durable hardware audit"
                )
        elif source is schema.ControlSource.RESET:
            if reset_audit is None:
                raise ValueError(f"RESET control_step at JSONL line {line_number} has no RESET v1 contract")
            if correction_valid is not False or correction_exclusion_reason != "reset_control":
                raise ValueError(
                    f"RESET control_step at JSONL line {line_number} must be excluded from correction training"
                )
            if record.get("raw_prediction") is not None or record.get("chunk_metadata") is not None:
                raise ValueError(
                    f"RESET control_step at JSONL line {line_number} cannot carry policy prediction/chunk metadata"
                )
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
        if source is schema.ControlSource.HUMAN:
            review = correction_reviews.get(step_intervention_id)
            if review is not None:
                # A control step stores the quality state at command time for
                # audit.  Reviews are append-only and may be replaced later,
                # so the highest revision is authoritative for supervision
                # across the entire intervention.  Constructing ``step``
                # above first still validates the historical snapshot rather
                # than allowing a final review to hide malformed log data.
                reviewed_valid, reviewed_reason = review
                step = replace(
                    step,
                    correction_valid=reviewed_valid,
                    correction_exclusion_reason=reviewed_reason,
                )
        steps.append(step)

    unknown_reviews = set(correction_reviews).difference(human_intervention_ids)
    if unknown_reviews:
        raise ValueError(
            f"episode {first_identity.episode_id!r} contains correction reviews for unknown HUMAN "
            f"intervention_id values: {sorted(unknown_reviews)}"
        )
    transition_intervention_ids.update(audit.intervention_id for audit in transition_audits)
    intervention_ids = human_intervention_ids | transition_intervention_ids
    if boundary_reason is schema.TerminationReason.FIRST_INTERVENTION and intervention_id not in intervention_ids:
        raise ValueError(
            f"episode {first_identity.episode_id!r} first-intervention boundary does not match a "
            "TRANSITION/HUMAN segment"
        )

    boundary_command_matches = [step.step_index for step in steps if step.command_id == str(boundary_data.command_seq)]
    if len(boundary_command_matches) > 1:
        raise ValueError(
            f"episode {first_identity.episode_id!r} contains duplicate command_id {boundary_data.command_seq}"
        )
    command_step_index = boundary_command_matches[0] if boundary_command_matches else None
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
                "autonomous_boundary_command_seq": boundary_data.command_seq,
                "autonomous_boundary_request_id": boundary_data.request_id,
                "autonomous_boundary_hardware_command_id": boundary_data.hardware_command_id,
                "collection_network_action_shape": list(contract.network_action_shape),
                "collection_maximum_executed_action_shape": list(contract.maximum_executed_action_shape),
                **(
                    {}
                    if reset_audit is None
                    else {
                        "reset_protocol_version": contract.reset_protocol_version,
                        "reset_transaction_id": reset_audit.reset_transaction_id,
                        "reset_config_hash": reset_audit.reset_config_hash,
                        "reset_bridge_epoch": reset_audit.bridge_epoch,
                        "reset_source_session": reset_audit.reset_source_session,
                        "reset_step_count": reset_audit.step_count,
                        "reset_final_command_id": reset_audit.final_command_id,
                    }
                ),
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
        command_number = _control_command_number(step.command_id, line_number=None)
        if reference.inference_index != command_number:
            raise ValueError(
                f"HUMAN observation inference_index {reference.inference_index} does not match "
                f"command_id {command_number}"
            )
    elif step.control_source is schema.ControlSource.TRANSITION:
        expected_kind = f"transition_control_{episode.episode_id}"
        if reference.kind != expected_kind:
            raise ValueError(f"TRANSITION observation artifact kind must be {expected_kind!r}")
        command_number = _control_command_number(step.command_id, line_number=None)
        if reference.inference_index != command_number:
            raise ValueError(
                f"TRANSITION observation inference_index {reference.inference_index} does not match "
                f"command_id {command_number}"
            )
    elif step.control_source is schema.ControlSource.RESET:
        command_number = _control_command_number(step.command_id, line_number=None)
        try:
            observation_codec.validate_reset_control_reference(
                reference,
                episode_id=episode.episode_id,
                command_id=command_number,
            )
        except observation_codec.ObservationArtifactError as exc:
            raise ValueError(str(exc)) from exc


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
    reset_protocol_version = record.get("reset_protocol_version")
    if reset_protocol_version is not None:
        reset_protocol_version = identifier(record, "reset_protocol_version")
        if reset_protocol_version != "tailrl_reset_v1":
            raise ValueError(f"collection_opened uses unsupported reset_protocol_version {reset_protocol_version!r}")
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
        reset_protocol_version=reset_protocol_version,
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


def _validate_global_transition_audit_sequence(
    records: Sequence[tuple[int, Mapping[str, Any]]],
) -> None:
    """Reject a dropped, duplicated, reordered, or reset 100 Hz audit stream."""

    previous_sequence: int | None = None
    for line_number, record in records:
        if record.get("record_type") != "transition_hardware_command":
            continue
        sequence = _required_positive_int(
            record.get("transition_sequence"),
            "transition_hardware_command.transition_sequence",
            line_number,
        )
        if previous_sequence is not None and sequence != previous_sequence + 1:
            raise ValueError(
                "transition_hardware_command sequence is not globally contiguous: "
                f"expected {previous_sequence + 1}, got {sequence} at JSONL line {line_number}"
            )
        previous_sequence = sequence


def _validate_global_control_command_sequence(
    records: Sequence[tuple[int, Mapping[str, Any]]],
) -> None:
    """Prove every v5 control artifact uses one collection-global command ID."""

    expected = 0
    for line_number, record in records:
        if record.get("record_type") != "control_step":
            continue
        command_id = _control_command_number(record.get("command_id"), line_number=line_number)
        if command_id != expected:
            raise ValueError(
                f"control_step global command_id must be contiguous; expected {expected}, "
                f"got {command_id} at JSONL line {line_number}"
            )
        expected += 1


def _transition_hardware_audit(
    record: Mapping[str, Any],
    *,
    line_number: int,
    reset_audit: _ResetCollectionAudit | None,
) -> _TransitionHardwareAudit:
    request_id = _required_positive_int(record.get("request_id"), "request_id", line_number)
    attempt_number = _required_positive_int(record.get("attempt_number"), "attempt_number", line_number)
    requested_command_seq = _required_nonnegative_int(
        record.get("requested_command_seq"),
        "requested_command_seq",
        line_number,
    )
    sequence = _required_positive_int(record.get("transition_sequence"), "transition_sequence", line_number)
    intervention_id = record.get("intervention_id")
    if not isinstance(intervention_id, str) or not intervention_id.strip():
        raise ValueError(f"transition_hardware_command at JSONL line {line_number} has no intervention_id")
    command_id = record.get("command_id")
    expected_command_id = f"transition:{attempt_number}:{request_id}:{sequence}"
    if command_id != expected_command_id:
        raise ValueError(
            f"transition_hardware_command at JSONL line {line_number} command_id must be {expected_command_id!r}"
        )
    observation_timestamp = _finite_record_timestamp(
        record.get("observation_timestamp"),
        "transition_hardware_command.observation_timestamp",
        line_number,
    )
    command_timestamp = _finite_record_timestamp(
        record.get("command_timestamp"),
        "transition_hardware_command.command_timestamp",
        line_number,
    )
    if command_timestamp < observation_timestamp:
        raise ValueError(f"transition_hardware_command at JSONL line {line_number} command predates its observation")
    if (
        record.get("control_source") != schema.ControlSource.TRANSITION.value
        or record.get("ever_intervened") is not True
    ):
        raise ValueError(
            f"transition_hardware_command at JSONL line {line_number} must be marked as intervened TRANSITION"
        )
    action = record.get("executed_command")
    if (
        not isinstance(action, Sequence)
        or isinstance(action, str | bytes)
        or len(action) != 14
        or any(
            isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value)
            for value in action
        )
    ):
        raise ValueError(f"transition_hardware_command at JSONL line {line_number} action must be a finite 14-vector")
    conversion = record.get("action_conversion")
    if not isinstance(conversion, Mapping):
        raise ValueError(f"transition_hardware_command at JSONL line {line_number} has no action_conversion")
    expected_conversion = {
        "name": "piper_transition_hold_alignment",
        "layout": "left_joints_6_gripper_m_right_joints_6_gripper_m",
        "joint_units": "rad",
        "gripper_units": "m",
        "transition_sequence": sequence,
        "transition_command_id": command_id,
        "request_id": request_id,
        "attempt_number": attempt_number,
        "requested_command_seq": requested_command_seq,
        "intervention_id": intervention_id,
        "training_eligible": False,
        "correction_exclusion_reason": "transition_control",
    }
    if any(conversion.get(key) != value for key, value in expected_conversion.items()):
        raise ValueError(
            f"transition_hardware_command at JSONL line {line_number} "
            "action_conversion identity/training fields disagree"
        )
    conversion_observation_timestamp = _finite_record_timestamp(
        conversion.get("observation_timestamp"),
        "transition action_conversion.observation_timestamp",
        line_number,
    )
    if not math.isclose(
        conversion_observation_timestamp,
        observation_timestamp,
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise ValueError(
            f"transition_hardware_command at JSONL line {line_number} conversion observation timestamp disagrees"
        )
    phase = conversion.get("phase")
    intent_source = conversion.get("intent_source")
    allowed_intent_source = {
        "standby": "hold",
        "waiting_teach": "hold",
        "waiting_operator_confirmation": "hold",
        "aligning": "alignment",
        "ready_for_commit": "alignment",
    }
    if allowed_intent_source.get(phase) != intent_source:
        raise ValueError(f"transition_hardware_command at JSONL line {line_number} phase/intent source is invalid")
    servo_rate_hz = conversion.get("servo_rate_hz")
    if (
        isinstance(servo_rate_hz, bool)
        or not isinstance(servo_rate_hz, int | float)
        or not math.isfinite(servo_rate_hz)
        or servo_rate_hz <= 0
    ):
        raise ValueError(f"transition_hardware_command at JSONL line {line_number} has invalid servo_rate_hz")
    active_sides = conversion.get("active_sides")
    if (
        not isinstance(active_sides, list)
        or not active_sides
        or len(active_sides) != len(set(active_sides))
        or any(side not in {"left", "right"} for side in active_sides)
    ):
        raise ValueError(f"transition_hardware_command at JSONL line {line_number} has invalid active_sides")
    if reset_audit is not None and active_sides != list(reset_audit.active_master_sides):
        raise ValueError(f"transition_hardware_command at JSONL line {line_number} changes RESET active sides")
    hardware_apply = conversion.get("hardware_apply")
    bridge_epoch = _validate_transition_hardware_apply(
        hardware_apply,
        intent_source=intent_source,
        command_timestamp=command_timestamp,
        line_number=line_number,
    )
    if reset_audit is not None:
        if bridge_epoch != reset_audit.bridge_epoch:
            raise ValueError(
                f"transition_hardware_command at JSONL line {line_number} belongs to a different bridge epoch"
            )
        if hardware_apply.get("driver_boot_ids") != reset_audit.driver_boot_ids:
            raise ValueError(
                f"transition_hardware_command at JSONL line {line_number} changes puppet driver boot identity"
            )
    return _TransitionHardwareAudit(
        line_number=line_number,
        request_id=request_id,
        attempt_number=attempt_number,
        intervention_id=intervention_id,
        requested_command_seq=requested_command_seq,
        sequence=sequence,
        command_id=command_id,
        observation_timestamp=observation_timestamp,
        command_timestamp=command_timestamp,
        executed_command=action,
        action_conversion=conversion,
        bridge_epoch=bridge_epoch,
    )


def _validate_transition_hardware_apply(
    value: Any,
    *,
    intent_source: Any,
    command_timestamp: float,
    line_number: int,
) -> str | None:
    legacy_required = {
        "source",
        "bridge_command_sequence",
        "driver_boot_ids",
        "driver_ack_receipt_monotonic",
        "active_master_sides",
        "master_jointctrl_returned",
        "ack_semantics",
    }
    v5_required = legacy_required | {"bridge_session_id", "puppet_command_session_id"}
    if (
        not isinstance(value, Mapping)
        or set(value) not in (legacy_required, v5_required)
        or value.get("source") != intent_source
    ):
        raise ValueError(
            f"transition_hardware_command at JSONL line {line_number} has invalid hardware_apply schema/source"
        )
    bridge_epoch = None
    if set(value) == v5_required:
        bridge_epoch = value.get("bridge_session_id")
        if (
            not isinstance(bridge_epoch, str)
            or len(bridge_epoch) != 32
            or any(character not in "0123456789abcdef" for character in bridge_epoch)
            or value.get("puppet_command_session_id") != f"tailrl_bridge_command:{bridge_epoch}"
        ):
            raise ValueError(
                f"transition_hardware_command at JSONL line {line_number} has invalid bridge epoch/session"
            )
    _required_positive_int(value.get("bridge_command_sequence"), "bridge_command_sequence", line_number)
    boot_ids = value.get("driver_boot_ids")
    if not isinstance(boot_ids, Mapping) or set(boot_ids) != {"left", "right"}:
        raise ValueError(f"transition_hardware_command at JSONL line {line_number} has invalid driver boot IDs")
    for boot_id in boot_ids.values():
        if (
            not isinstance(boot_id, str)
            or len(boot_id) != 32
            or any(character not in "0123456789abcdef" for character in boot_id)
        ):
            raise ValueError(f"transition_hardware_command at JSONL line {line_number} has invalid driver boot ID")
    receipts = value.get("driver_ack_receipt_monotonic")
    if not isinstance(receipts, Mapping) or set(receipts) != {"left", "right"}:
        raise ValueError(f"transition_hardware_command at JSONL line {line_number} has invalid driver ACK receipts")
    normalized_receipts = [
        _finite_record_timestamp(receipt, "driver_ack_receipt_monotonic", line_number) for receipt in receipts.values()
    ]
    if not math.isclose(command_timestamp, max(normalized_receipts), rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(
            f"transition_hardware_command at JSONL line {line_number} command timestamp is not its latest driver ACK"
        )
    if (
        value.get("active_master_sides") != []
        or value.get("master_jointctrl_returned") is not False
        or value.get("ack_semantics")
        != "both_puppet_sdk_writes_returned_without_exception_no_master_position_write_not_physical_settle"
    ):
        raise ValueError(
            f"transition_hardware_command at JSONL line {line_number} hardware_apply permits an invalid master write"
        )
    return bridge_epoch


def _validate_transition_audit_seal(
    record: Mapping[str, Any],
    *,
    line_number: int,
    request: Mapping[str, Any],
    audits: Sequence[_TransitionHardwareAudit],
    reset_audit: _ResetCollectionAudit | None,
) -> None:
    """Validate terminal hold proof for a takeover that never committed HUMAN."""

    request_id = _required_positive_int(request.get("request_id"), "request.request_id", line_number)
    attempt_number = _required_positive_int(request.get("attempt_number"), "request.attempt_number", line_number)
    intervention_id = request.get("intervention_id")
    if not isinstance(intervention_id, str) or not intervention_id.strip():
        raise ValueError(f"transition_audit_sealed at JSONL line {line_number} request has no intervention_id")
    requested_command_seq = _required_nonnegative_int(
        request.get("requested_command_seq"),
        "request.requested_command_seq",
        line_number,
    )
    if audits:
        last_audit = audits[-1]
        final_sequence = last_audit.sequence
        last_command_timestamp = last_audit.command_timestamp
        active_sides = last_audit.action_conversion.get("active_sides")
    else:
        last_audit = None
        final_sequence = 0
        last_command_timestamp = _finite_record_timestamp(
            request.get("requested_at"),
            "request.requested_at",
            line_number,
        )
        active_sides = None
    expected_identity = {
        "attempt_number": attempt_number,
        "request_id": request_id,
        "intervention_id": intervention_id,
        "requested_command_seq": requested_command_seq,
        "final_transition_sequence": final_sequence,
        "terminal_phase": "fault",
    }
    if any(record.get(key) != value for key, value in expected_identity.items()):
        raise ValueError(f"transition_audit_sealed at JSONL line {line_number} identity/final watermark is invalid")
    if last_audit is not None and line_number <= last_audit.line_number:
        raise ValueError(f"transition_audit_sealed at JSONL line {line_number} precedes its final hardware audit")
    hold_ack = record.get("hold_ack")
    legacy_hold_keys = {
        "protocol_version",
        "message_type",
        "phase",
        "fault",
        "reason",
        "ack_timestamp",
        "last_transition_sequence",
        "last_bridge_command_sequence",
        "hardware_fail_closed",
        "ack_semantics",
        "active_sides",
        "request_id",
        "attempt_number",
        "target_state",
        "requested_command_seq",
        "intervention_id",
    }
    v5_hold_keys = legacy_hold_keys | {
        "bridge_session_id",
        "puppet_command_session_id",
        "last_reset_source_sequence",
        "last_reset_bridge_command_sequence",
    }
    version = hold_ack.get("protocol_version") if isinstance(hold_ack, Mapping) else None
    expected_hold_keys = v5_hold_keys if version == "tailrl_piper_bridge_v5" else legacy_hold_keys
    if not isinstance(hold_ack, Mapping) or set(hold_ack) != expected_hold_keys:
        raise ValueError(f"transition_audit_sealed at JSONL line {line_number} has invalid hold_ack schema")
    if version not in {"tailrl_piper_bridge_v4", "tailrl_piper_bridge_v5"}:
        raise ValueError(f"transition_audit_sealed at JSONL line {line_number} has unsupported hold_ack version")
    if reset_audit is not None and version != "tailrl_piper_bridge_v5":
        raise ValueError(f"transition_audit_sealed at JSONL line {line_number} requires a v5 epoch-bound hold_ack")
    expected_hold_identity = {
        "protocol_version": version,
        "message_type": "hold_ack",
        "phase": "fault",
        "last_transition_sequence": final_sequence,
        "hardware_fail_closed": True,
        "ack_semantics": "hardware_fail_closed_returned_without_exception",
        "request_id": request_id,
        "attempt_number": attempt_number,
        "target_state": "human",
        "requested_command_seq": requested_command_seq,
        "intervention_id": intervention_id,
    }
    if any(hold_ack.get(key) != value for key, value in expected_hold_identity.items()):
        raise ValueError(
            f"transition_audit_sealed at JSONL line {line_number} hold_ack identity/hardware proof is invalid"
        )
    if version == "tailrl_piper_bridge_v5":
        if reset_audit is None:
            raise ValueError("v5 transition hold ACK requires a RESET epoch audit")
        if (
            hold_ack.get("bridge_session_id") != reset_audit.bridge_epoch
            or hold_ack.get("puppet_command_session_id") != f"tailrl_bridge_command:{reset_audit.bridge_epoch}"
            or hold_ack.get("last_reset_source_sequence") != reset_audit.final_source_sequence
            or hold_ack.get("last_reset_bridge_command_sequence") != reset_audit.final_bridge_command_sequence
        ):
            raise ValueError(
                f"transition_audit_sealed at JSONL line {line_number} hold ACK changes RESET epoch/watermarks"
            )
    reason = hold_ack.get("reason")
    fault = hold_ack.get("fault")
    if not isinstance(reason, str) or not reason.strip() or not isinstance(fault, str) or not fault.strip():
        raise ValueError(f"transition_audit_sealed at JSONL line {line_number} hold reason/fault is invalid")
    hold_active_sides = hold_ack.get("active_sides")
    if (
        not isinstance(hold_active_sides, list)
        or not hold_active_sides
        or len(hold_active_sides) != len(set(hold_active_sides))
        or any(side not in {"left", "right"} for side in hold_active_sides)
        or (active_sides is not None and hold_active_sides != active_sides)
    ):
        raise ValueError(f"transition_audit_sealed at JSONL line {line_number} active_sides are invalid")
    ack_timestamp = _finite_record_timestamp(
        hold_ack.get("ack_timestamp"),
        "hold_ack.ack_timestamp",
        line_number,
    )
    event_timestamp = _finite_record_timestamp(
        record.get("monotonic_timestamp"),
        "transition_audit_sealed.monotonic_timestamp",
        line_number,
    )
    if ack_timestamp < last_command_timestamp or not math.isclose(
        ack_timestamp,
        event_timestamp,
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise ValueError(
            f"transition_audit_sealed at JSONL line {line_number} ACK timestamp is not its terminal boundary"
        )
    _required_nonnegative_int(
        hold_ack.get("last_bridge_command_sequence"),
        "hold_ack.last_bridge_command_sequence",
        line_number,
    )
    for key in ("attempt_number", "request_id", "intervention_id", "requested_command_seq"):
        if record.get(key) != request.get(key):
            raise ValueError(
                f"transition_audit_sealed at JSONL line {line_number} changes control request field {key!r}"
            )


def _collection_transition_contract(
    items: Sequence[tuple[int, Mapping[str, Any], _CollectionIdentity]],
    *,
    episode_id: str,
    boundary: _CollectionBoundary,
    boundary_observation_ref: Mapping[str, schema.JsonValue],
    reset_audit: _ResetCollectionAudit | None,
) -> tuple[tuple[_TransitionHardwareAudit, ...], dict[str, _HumanCommitAudit]]:
    requests: dict[int, tuple[int, Mapping[str, Any], Mapping[str, Any] | None]] = {}
    effective: dict[int, tuple[int, Mapping[str, Any], int | None, Any]] = {}
    audit_seals: dict[int, tuple[int, Mapping[str, Any]]] = {}
    audits: list[_TransitionHardwareAudit] = []
    commit_audits: dict[str, _HumanCommitAudit] = {}
    sealed_records: list[tuple[int, Mapping[str, Any]]] = []
    for line_number, record, _ in items:
        record_type = record.get("record_type")
        if record_type == "control_requested":
            request = record.get("request")
            if not isinstance(request, Mapping):
                raise ValueError(f"control_requested at JSONL line {line_number} has no request object")
            request_id = _required_positive_int(request.get("request_id"), "request.request_id", line_number)
            if request_id in requests:
                raise ValueError(f"episode {episode_id!r} contains duplicate control request {request_id}")
            requested_at = _finite_record_timestamp(
                request.get("requested_at"),
                "request.requested_at",
                line_number,
            )
            request_event_at = _finite_record_timestamp(
                record.get("monotonic_timestamp"),
                "control_requested.monotonic_timestamp",
                line_number,
            )
            if not math.isclose(requested_at, request_event_at, rel_tol=0.0, abs_tol=1e-9):
                raise ValueError(f"control_requested at JSONL line {line_number} timestamp disagrees with request")
            reference = record.get("autonomous_boundary_observation_ref")
            if reference is not None and not isinstance(reference, Mapping):
                raise ValueError(
                    f"control_requested at JSONL line {line_number} boundary observation reference is invalid"
                )
            requests[request_id] = (line_number, request, reference)
        elif record_type == "transition_hardware_command":
            audits.append(
                _transition_hardware_audit(
                    record,
                    line_number=line_number,
                    reset_audit=reset_audit,
                )
            )
        elif record_type == "control_effective":
            change = record.get("change")
            if not isinstance(change, Mapping):
                raise ValueError(f"control_effective at JSONL line {line_number} has no change object")
            request_id = _required_positive_int(change.get("request_id"), "change.request_id", line_number)
            if request_id in effective:
                raise ValueError(f"episode {episode_id!r} contains duplicate effective control request {request_id}")
            watermark = record.get("transition_watermark")
            if watermark is not None:
                watermark = _required_positive_int(watermark, "transition_watermark", line_number)
            effective_at = _finite_record_timestamp(change.get("effective_at"), "change.effective_at", line_number)
            effective_event_at = _finite_record_timestamp(
                record.get("monotonic_timestamp"),
                "control_effective.monotonic_timestamp",
                line_number,
            )
            if not math.isclose(effective_at, effective_event_at, rel_tol=0.0, abs_tol=1e-9):
                raise ValueError(f"control_effective at JSONL line {line_number} timestamp disagrees with change")
            effective[request_id] = (line_number, change, watermark, record.get("hardware_commit_proof"))
        elif record_type == "transition_audit_sealed":
            request_id = _required_positive_int(record.get("request_id"), "request_id", line_number)
            if request_id in audit_seals:
                raise ValueError(f"episode {episode_id!r} contains duplicate TRANSITION audit seal {request_id}")
            audit_seals[request_id] = (line_number, record)
        elif record_type == "autonomous_boundary_sealed":
            sealed_records.append((line_number, record))

    audit_ids: set[str] = set()
    audits_by_request: dict[int, list[_TransitionHardwareAudit]] = {}
    for audit in audits:
        if audit.command_id in audit_ids:
            raise ValueError(f"episode {episode_id!r} duplicates transition command {audit.command_id!r}")
        audit_ids.add(audit.command_id)
        request_entry = requests.get(audit.request_id)
        if request_entry is None:
            raise ValueError(
                f"transition_hardware_command at JSONL line {audit.line_number} has no matching control_requested"
            )
        request_line, request, request_ref = request_entry
        expected_request = {
            "attempt_number": audit.attempt_number,
            "target_state": "human",
            "intervention_id": audit.intervention_id,
            "requested_command_seq": audit.requested_command_seq,
        }
        if any(request.get(key) != value for key, value in expected_request.items()):
            raise ValueError(
                f"transition_hardware_command at JSONL line {audit.line_number} disagrees with control request "
                f"at line {request_line}"
            )
        if request.get("from_state") != "policy":
            raise ValueError(f"TRANSITION request at JSONL line {request_line} must originate from POLICY")
        requested_at = _finite_record_timestamp(request.get("requested_at"), "request.requested_at", request_line)
        if audit.observation_timestamp < requested_at:
            raise ValueError(
                f"transition_hardware_command at JSONL line {audit.line_number} predates its control request"
            )
        if audit.line_number <= request_line:
            raise ValueError(
                f"transition_hardware_command at JSONL line {audit.line_number} precedes its control_requested record"
            )
        if request_ref is None:
            raise ValueError(f"TRANSITION request at JSONL line {request_line} has no frozen boundary artifact")
        parsed_request_ref = _observation_artifact_reference(
            request_ref,
            context=f"control_requested at JSONL line {request_line}",
        )
        if (
            parsed_request_ref.kind != f"autonomous_boundary_{episode_id}"
            or parsed_request_ref.inference_index != audit.requested_command_seq
        ):
            raise ValueError(f"TRANSITION request at JSONL line {request_line} has the wrong frozen boundary artifact")
        audits_by_request.setdefault(audit.request_id, []).append(audit)

    for request_id, (line_number, change, watermark, hardware_commit_proof) in effective.items():
        request_entry = requests.get(request_id)
        if request_entry is None:
            raise ValueError(f"control_effective at JSONL line {line_number} has no matching control_requested")
        _, request, _ = request_entry
        if change.get("target_state") == "human":
            request_audits = audits_by_request.get(request_id, [])
            if watermark is not None:
                if not request_audits or request_audits[-1].sequence != watermark:
                    raise ValueError(
                        f"control_effective at JSONL line {line_number} transition watermark does not match "
                        "the last durable hardware audit"
                    )
                if request_audits[-1].line_number >= line_number:
                    raise ValueError(
                        f"control_effective at JSONL line {line_number} precedes its durable transition watermark"
                    )
            elif request_audits:
                raise ValueError(f"control_effective at JSONL line {line_number} omits its TRANSITION audit watermark")
            for key in (
                "attempt_number",
                "from_state",
                "target_state",
                "intervention_id",
                "requested_at",
                "requested_command_seq",
            ):
                if change.get(key) != request.get(key):
                    raise ValueError(f"control_effective at JSONL line {line_number} changes request field {key!r}")
            effective_at = _finite_record_timestamp(change.get("effective_at"), "change.effective_at", line_number)
            requested_at = _finite_record_timestamp(
                change.get("requested_at"),
                "change.requested_at",
                line_number,
            )
            if effective_at < requested_at:
                raise ValueError(f"control_effective at JSONL line {line_number} predates its request")
            if reset_audit is not None:
                if watermark is None:
                    raise ValueError(f"control_effective at JSONL line {line_number} omits its v5 commit watermark")
                commit_audit = _validate_v5_human_commit_proof(
                    hardware_commit_proof,
                    line_number=line_number,
                    request=request,
                    change=change,
                    transition_watermark=watermark,
                    reset_audit=reset_audit,
                )
                if commit_audit.intervention_id in commit_audits:
                    raise ValueError(
                        f"episode {episode_id!r} duplicates HUMAN commit proof {commit_audit.intervention_id!r}"
                    )
                commit_audits[commit_audit.intervention_id] = commit_audit

    for request_id, request_audits in audits_by_request.items():
        human_effective = effective.get(request_id)
        seal = audit_seals.get(request_id)
        if human_effective is None and seal is None:
            raise ValueError(
                f"episode {episode_id!r} TRANSITION request {request_id} has neither a HUMAN commit "
                "watermark nor a terminal transition_audit_sealed watermark"
            )
        if human_effective is not None and seal is not None:
            raise ValueError(
                f"episode {episode_id!r} TRANSITION request {request_id} has conflicting commit and terminal seals"
            )
        if seal is not None:
            if seal[0] <= requests[request_id][0]:
                raise ValueError(f"episode {episode_id!r} TRANSITION audit seal precedes control request {request_id}")
            _validate_transition_audit_seal(
                seal[1],
                line_number=seal[0],
                request=requests[request_id][1],
                audits=request_audits,
                reset_audit=reset_audit,
            )
    for request_id in set(audit_seals).difference(audits_by_request):
        request_entry = requests.get(request_id)
        if request_entry is None:
            raise ValueError(
                f"episode {episode_id!r} contains TRANSITION audit seal {request_id} without a control request"
            )
        seal_line, seal_record = audit_seals[request_id]
        request_line, request, request_ref = request_entry
        if request.get("target_state") != "human" or seal_line <= request_line:
            raise ValueError(
                f"episode {episode_id!r} zero-write TRANSITION audit seal {request_id} is not after a HUMAN request"
            )
        if request_id in effective:
            raise ValueError(
                f"episode {episode_id!r} zero-write TRANSITION request {request_id} has conflicting commit and seal"
            )
        parsed_request_ref = _observation_artifact_reference(
            request_ref,
            context=f"control_requested at JSONL line {request_line}",
        )
        if (
            parsed_request_ref.kind != f"autonomous_boundary_{episode_id}"
            or parsed_request_ref.inference_index != request.get("requested_command_seq")
        ):
            raise ValueError(
                f"episode {episode_id!r} zero-write TRANSITION request {request_id} has the wrong frozen artifact"
            )
        _validate_transition_audit_seal(
            seal_record,
            line_number=seal_line,
            request=request,
            audits=(),
            reset_audit=reset_audit,
        )
    for request_id, (_, request, _) in requests.items():
        if request.get("target_state") == "human" and request_id not in effective and request_id not in audit_seals:
            raise ValueError(
                f"episode {episode_id!r} HUMAN control request {request_id} has neither commit nor terminal seal"
            )

    if not audits:
        return (), commit_audits
    if boundary.reason is not schema.TerminationReason.FIRST_INTERVENTION:
        raise ValueError(f"episode {episode_id!r} has TRANSITION hardware commands without a first-human boundary")
    if boundary.request_id is None or boundary.requested_command_seq is None or boundary.requested_at is None:
        raise ValueError(f"episode {episode_id!r} v4 first-human boundary omits its request identity")
    request_audits = audits_by_request.get(boundary.request_id)
    if not request_audits:
        raise ValueError(f"episode {episode_id!r} first-human boundary has no matching TRANSITION audit")
    first_audit = request_audits[0]
    expected_boundary = (
        first_audit.attempt_number,
        first_audit.intervention_id,
        first_audit.requested_command_seq,
        first_audit.command_id,
    )
    actual_boundary = (
        boundary.attempt_number,
        boundary.intervention_id,
        boundary.command_seq,
        boundary.hardware_command_id,
    )
    if actual_boundary != expected_boundary or boundary.requested_command_seq != first_audit.requested_command_seq:
        raise ValueError(f"episode {episode_id!r} first-human boundary disagrees with the first TRANSITION audit")
    request_line, request, request_ref = requests[boundary.request_id]
    if (
        boundary.requested_at != float(request["requested_at"])
        or request_ref != boundary_observation_ref
        or not math.isclose(boundary.timestamp, first_audit.command_timestamp, rel_tol=0.0, abs_tol=1e-9)
    ):
        raise ValueError(f"episode {episode_id!r} first-human boundary is not the first TRANSITION ACK boundary")
    if len(sealed_records) != 1:
        raise ValueError(f"episode {episode_id!r} requires exactly one autonomous_boundary_sealed event")
    sealed_line, sealed = sealed_records[0]
    first_transition = sealed.get("first_transition_command")
    if not isinstance(first_transition, Mapping):
        raise ValueError(f"autonomous_boundary_sealed at JSONL line {sealed_line} has no first_transition_command")
    expected_first = {
        "command_id": first_audit.command_id,
        "observation_timestamp": first_audit.observation_timestamp,
        "command_timestamp": first_audit.command_timestamp,
        "intervention_id": first_audit.intervention_id,
        "transition_sequence": first_audit.sequence,
        "action_conversion": first_audit.action_conversion,
    }
    if dict(first_transition) != expected_first:
        raise ValueError(
            f"autonomous_boundary_sealed at JSONL line {sealed_line} first_transition_command "
            "does not match the first durable hardware audit"
        )
    return tuple(audits), commit_audits


def _collection_boundary(
    items: Sequence[tuple[int, Mapping[str, Any], _CollectionIdentity]],
    episode_id: str,
) -> tuple[
    _CollectionBoundary,
    str,
    dict[str, schema.JsonValue],
]:
    candidates: list[
        tuple[
            _CollectionBoundary,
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
        attempt_number = _optional_nonnegative_int(
            value.get("attempt_number"),
            "boundary.attempt_number",
            line_number,
        )
        request_id = _optional_nonnegative_int(
            value.get("request_id"),
            "boundary.request_id",
            line_number,
        )
        requested_command_seq = _optional_nonnegative_int(
            value.get("requested_command_seq"),
            "boundary.requested_command_seq",
            line_number,
        )
        requested_at_value = value.get("requested_at")
        requested_at = (
            None
            if requested_at_value is None
            else _finite_record_timestamp(requested_at_value, "boundary.requested_at", line_number)
        )
        hardware_command_id = value.get("hardware_command_id")
        if hardware_command_id is not None and (
            not isinstance(hardware_command_id, str) or not hardware_command_id.strip()
        ):
            raise ValueError(f"boundary hardware_command_id at JSONL line {line_number} must be non-empty")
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
        candidates.append(
            (
                _CollectionBoundary(
                    reason=reason,
                    timestamp=timestamp,
                    command_seq=command_seq,
                    attempt_number=attempt_number,
                    intervention_id=intervention_id,
                    request_id=request_id,
                    requested_at=requested_at,
                    requested_command_seq=requested_command_seq,
                    hardware_command_id=hardware_command_id,
                ),
                scoring_version,
                dict(observation_ref),
            )
        )
    if not candidates:
        raise ValueError(f"episode {episode_id!r} has no sealed autonomous boundary")
    first = candidates[0]
    for candidate in candidates[1:]:
        if candidate != first:
            raise ValueError(f"episode {episode_id!r} contains conflicting autonomous boundary records")
    return first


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


def _required_positive_int(value: Any, name: str, line_number: int) -> int:
    parsed = _required_nonnegative_int(value, name, line_number)
    if parsed == 0:
        raise ValueError(f"{name} at JSONL line {line_number} must be a positive integer")
    return parsed


def _optional_nonnegative_int(value: Any, name: str, line_number: int) -> int | None:
    if value is None:
        return None
    return _required_nonnegative_int(value, name, line_number)


def _control_command_number(value: Any, *, line_number: int | None) -> int:
    if isinstance(value, bool):
        parsed = -1
    elif isinstance(value, int):
        parsed = value
    elif isinstance(value, str) and value.isascii() and value.isdecimal():
        parsed = int(value)
    else:
        parsed = -1
    if parsed < 0:
        context = "" if line_number is None else f" at JSONL line {line_number}"
        raise ValueError(f"HUMAN/TRANSITION command_id{context} must be a non-negative integer")
    return parsed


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
