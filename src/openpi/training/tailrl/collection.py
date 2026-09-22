"""Controller boundary and audit logging for interactive TailRL collection.

This module deliberately contains no robot or GUI code.  A UI may request a
handover, but only a :class:`ControllerAdapter` acknowledgement makes the
requested state effective.  The default adapter is explicitly unavailable so
deployments without a leader/master command source cannot accidentally label
policy commands as human corrections.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field
from dataclasses import is_dataclass
from enum import Enum
import hashlib
import json
import math
import pathlib
import threading
import time
from typing import Any, Protocol, runtime_checkable

import numpy as np

from openpi.training.tailrl.collection_ledger import TAILRL_GROUP_SIZE
from openpi.training.tailrl.collection_ledger import TAILRL_GROUPS_PER_ROUND
from openpi.training.tailrl.collection_ledger import AttemptIdentity
from openpi.training.tailrl.collection_ledger import RoundCollectionLedger
from openpi.training.tailrl.intervention import AutonomousBoundary
from openpi.training.tailrl.intervention import AutonomousBoundaryReason
from openpi.training.tailrl.intervention import CommandRecord
from openpi.training.tailrl.intervention import ControlState
from openpi.training.tailrl.intervention import EndReason
from openpi.training.tailrl.intervention import InterventionStateMachine
from openpi.training.tailrl.intervention import PolicyResumeFailure
from openpi.training.tailrl.intervention import PolicyResumeProof
from openpi.training.tailrl.intervention import ResetCompletion
from openpi.training.tailrl.intervention import ResetFailure
from openpi.training.tailrl.intervention import ResetTransaction
from openpi.training.tailrl.intervention import StateChangeRequest
from openpi.training.tailrl.reward import BINARY_V1
from openpi.training.tailrl.reward import STAGED_TERMINAL_V1
from openpi.training.tailrl.reward import STAGED_TERMINAL_V1_SCORES
from openpi.training.tailrl.reward import StagedProgress
from openpi.training.tailrl.schema import ControlSource

TAILRL_ACTION_LAYOUT: dict[str, int] = {
    "tailrl_network_action_horizon": 50,
    "tailrl_network_action_dim": 32,
    "tailrl_max_executed_action_horizon": 25,
    "tailrl_robot_action_dim": 14,
}
TAILRL_MAX_EXECUTION_HORIZON = 25
SUPPORTED_SCORING_VERSIONS = frozenset({STAGED_TERMINAL_V1, BINARY_V1})
RESET_PROTOCOL_VERSION = "tailrl_reset_v1"
RESET_ACK_SCHEMA_VERSION = "tailrl_reset_applied_v1"
RESET_CONTROL_SCHEMA_VERSION = "tailrl_reset_control_v1"
RESET_INPUT_CONVERSION_SCHEMA_VERSION = "piper_reset_feedback_gripper_clip_v1"
RESET_ACTION_LAYOUT = "left_joints_6_gripper_m_right_joints_6_gripper_m"
POLICY_RESUME_PROOF_SCHEMA_VERSION = "tailrl_policy_resume_proof_v2"
POLICY_ENV_ACK_SCHEMA_VERSION = "piper_env_command_ack_v1"
POLICY_BRIDGE_ACK_SCHEMA_VERSION = "tailrl_policy_applied_v2"
POLICY_ACK_SEMANTICS = "active_master_and_both_puppet_sdk_writes_returned_without_exception_not_physical_settle"
POLICY_SOURCE_PREFIX = "tailrl_policy_source:"
PIPER_BRIDGE_PROTOCOL_VERSION = "tailrl_piper_bridge_v5"
PIPER_HUMAN_COMMIT_PROOF_SCHEMA_VERSION = "tailrl_human_commit_proof_v1"
PIPER_GRIPPER_SATURATION_SCHEMA_VERSION = "piper_gripper_saturation_v1"
PIPER_NON_POLICY_ACK_SEMANTICS = (
    "both_puppet_sdk_writes_returned_without_exception_no_master_position_write_not_physical_settle"
)


def _strict_reset_json(value: Any, path: str = "reset_config") -> Any:
    """Detach a canonical strict-JSON value for reset identity hashing."""

    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} cannot contain NaN or Inf")
        return value
    if isinstance(value, list):
        return [_strict_reset_json(item, f"{path}[{index}]") for index, item in enumerate(value)]
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path} keys must be strings")
            result[key] = _strict_reset_json(item, f"{path}.{key}")
        return result
    raise TypeError(f"{path} is not strict JSON: {type(value).__name__}")


def canonical_reset_config_hash(reset_config: Mapping[str, Any]) -> str:
    """Return the lowercase SHA-256 of canonical UTF-8 reset JSON."""

    if not isinstance(reset_config, Mapping):
        raise TypeError("reset_config must be a JSON object")
    normalized = _strict_reset_json(dict(reset_config))
    encoded = json.dumps(
        normalized,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_reset_config(
    reset_config: Mapping[str, Any],
    *,
    initial_config_metadata: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate and detach the physical RESET program bound by its hash."""

    if not isinstance(reset_config, Mapping):
        raise TypeError("reset_config must be a strict JSON object")
    normalized = _strict_reset_json(dict(reset_config))
    required = {
        "initial_config_metadata",
        "reset_pose_rad",
        "gripper_open_m",
        "move_time_seconds",
        "control_rate_hz",
        "action_layout",
    }
    missing = required.difference(normalized)
    if missing:
        raise ValueError(f"reset_config is missing required fields: {sorted(missing)}")
    if normalized["initial_config_metadata"] != _strict_reset_json(dict(initial_config_metadata)):
        raise ValueError("reset_config.initial_config_metadata must exactly match the reservation")
    pose = normalized["reset_pose_rad"]
    if (
        not isinstance(pose, list)
        or len(pose) != 6
        or any(
            isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) for value in pose
        )
    ):
        raise ValueError("reset_config.reset_pose_rad must be a finite 6-vector")
    gripper = normalized["gripper_open_m"]
    if isinstance(gripper, bool) or not isinstance(gripper, int | float) or not math.isfinite(gripper):
        raise ValueError("reset_config.gripper_open_m must be finite")
    move_time = normalized["move_time_seconds"]
    if (
        isinstance(move_time, bool)
        or not isinstance(move_time, int | float)
        or not math.isfinite(move_time)
        or move_time <= 0
    ):
        raise ValueError("reset_config.move_time_seconds must be finite and positive")
    rate = normalized["control_rate_hz"]
    if isinstance(rate, bool) or not isinstance(rate, int) or rate != 50:
        raise ValueError("reset_config.control_rate_hz must be the JSON integer 50")
    if normalized["action_layout"] != RESET_ACTION_LAYOUT:
        raise ValueError(f"reset_config.action_layout must be {RESET_ACTION_LAYOUT!r}")
    return normalized


def reset_config_final_action(reset_config: Mapping[str, Any]) -> list[float]:
    """Build the exact 14-D bilateral target implied by a valid RESET config."""

    pose = [float(value) for value in reset_config["reset_pose_rad"]]
    gripper = float(reset_config["gripper_open_m"])
    return [*pose, gripper, *pose, gripper]


def validate_reset_input_conversion(value: Mapping[str, Any]) -> dict[str, Any]:
    """Validate exact raw-to-safe gripper clipping evidence for RESET input."""

    if not isinstance(value, Mapping) or set(value) != {"schema_version", "left", "right"}:
        raise ValueError("RESET input conversion has an invalid exact schema")
    normalized = _strict_reset_json(dict(value), "reset_input_conversion")
    if normalized.get("schema_version") != RESET_INPUT_CONVERSION_SCHEMA_VERSION:
        raise ValueError("RESET input conversion schema_version mismatch")
    for side in ("left", "right"):
        evidence = normalized.get(side)
        if not isinstance(evidence, Mapping) or set(evidence) != {"raw_m", "clipped_m", "clipped"}:
            raise ValueError(f"RESET input conversion {side} evidence has an invalid exact schema")
        raw = evidence.get("raw_m")
        clipped = evidence.get("clipped_m")
        was_clipped = evidence.get("clipped")
        if (
            isinstance(raw, bool)
            or not isinstance(raw, int | float)
            or not math.isfinite(raw)
            or isinstance(clipped, bool)
            or not isinstance(clipped, int | float)
            or not math.isfinite(clipped)
            or not isinstance(was_clipped, bool)
        ):
            raise ValueError(f"RESET input conversion {side} values are invalid")
        expected = min(max(float(raw), 0.0), 0.1)
        if not math.isclose(float(clipped), expected, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"RESET input conversion {side}.clipped_m is not clamp(raw_m, 0, 0.1)")
        if was_clipped is not (float(raw) < 0.0 or float(raw) > 0.1):
            raise ValueError(f"RESET input conversion {side}.clipped flag is inconsistent")
        normalized[side] = {
            "raw_m": float(raw),
            "clipped_m": float(clipped),
            "clipped": was_clipped,
        }
    return normalized


class ControllerUnavailableError(RuntimeError):
    """Raised when a requested control source is not connected."""


@dataclass(frozen=True)
class ControllerConfirmation:
    """Controller acknowledgement at the command boundary where it took effect."""

    request_id: int
    target_state: ControlState
    effective_at: float
    effective_command_seq: int
    transition_watermark: int | None = None
    hardware_commit_proof: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class ControllerCommand:
    """One command read from an effective human controller."""

    action: Any
    command_timestamp: float
    conversion: Mapping[str, Any] | None = None


@runtime_checkable
class ControllerAdapter(Protocol):
    """Boundary to a real leader/master controller implementation.

    ``request_state_change`` must not claim that a request is already
    effective.  The control loop separately polls ``poll_confirmation`` and
    applies the acknowledgement at an actual command boundary.
    """

    @property
    def available(self) -> bool: ...

    @property
    def status(self) -> str: ...

    @property
    def executes_human_commands(self) -> bool:
        """Whether HUMAN commands are executed out-of-process by the adapter."""

        ...

    @property
    def executes_transition_commands(self) -> bool:
        """Whether POLICY-to-HUMAN transition writes occur out-of-process."""

        ...

    @property
    def supports_policy_return(self) -> bool:
        """Whether this deployment supports a validated HUMAN -> POLICY handback."""

        ...

    def connect(self) -> None:
        """Acquire controller resources before a collection session is opened."""

        ...

    def close(self) -> None:
        """Release controller resources after the collection session is closed."""

        ...

    def request_state_change(self, request: StateChangeRequest) -> None: ...

    def poll_confirmation(self) -> ControllerConfirmation | None:
        """Return a ready confirmation without consuming it.

        Implementations must keep returning the same confirmation until
        :meth:`confirmation_applied` is called.  Boundary artifact creation is
        intentionally allowed to fail and retry without losing the hardware
        acknowledgement.
        """

        ...

    def confirmation_applied(self, confirmation: ControllerConfirmation) -> ControllerConfirmation:
        """Commit hardware and return its actual command-boundary confirmation."""

        ...

    def read_human_command(self, observation: Mapping[str, Any]) -> ControllerCommand: ...

    def read_transition_command(self, observation: Mapping[str, Any]) -> ControllerCommand: ...

    def drain_transition_hardware_commands(self) -> tuple[ControllerCommand, ...]: ...


class UnavailableControllerAdapter:
    """Safe default for Piper deployments with no master-command input API."""

    def __init__(self, reason: str = "Piper master/leader command input is not configured") -> None:
        self._reason = str(reason)

    @property
    def available(self) -> bool:
        return False

    @property
    def status(self) -> str:
        return self._reason

    @property
    def executes_human_commands(self) -> bool:
        return False

    @property
    def executes_transition_commands(self) -> bool:
        return False

    @property
    def supports_policy_return(self) -> bool:
        return False

    def connect(self) -> None:
        pass

    def close(self) -> None:
        pass

    def request_state_change(self, request: StateChangeRequest) -> None:
        del request
        raise ControllerUnavailableError(self._reason)

    def poll_confirmation(self) -> ControllerConfirmation | None:
        return None

    def confirmation_applied(self, confirmation: ControllerConfirmation) -> ControllerConfirmation:
        del confirmation
        raise ControllerUnavailableError(self._reason)

    def read_human_command(self, observation: Mapping[str, Any]) -> ControllerCommand:
        del observation
        raise ControllerUnavailableError(self._reason)

    def read_transition_command(self, observation: Mapping[str, Any]) -> ControllerCommand:
        del observation
        raise ControllerUnavailableError(self._reason)

    def drain_transition_hardware_commands(self) -> tuple[ControllerCommand, ...]:
        return ()


class MockControllerAdapter:
    """Deterministic test/dry-run adapter; never selected by real deployment code."""

    def __init__(self, *, auto_confirm: bool = False, clock: Callable[[], float] = time.monotonic) -> None:
        self._auto_confirm = bool(auto_confirm)
        self._clock = clock
        self._requests: deque[StateChangeRequest] = deque()
        self._confirmations: deque[ControllerConfirmation] = deque()
        self._commands: deque[ControllerCommand] = deque()

    @property
    def available(self) -> bool:
        return True

    @property
    def status(self) -> str:
        return "mock controller (no hardware)"

    @property
    def executes_human_commands(self) -> bool:
        return False

    @property
    def executes_transition_commands(self) -> bool:
        return False

    @property
    def supports_policy_return(self) -> bool:
        return True

    def connect(self) -> None:
        pass

    def close(self) -> None:
        pass

    @property
    def pending_requests(self) -> tuple[StateChangeRequest, ...]:
        return tuple(self._requests)

    def request_state_change(self, request: StateChangeRequest) -> None:
        self._requests.append(request)
        if self._auto_confirm:
            self.acknowledge_next()

    def acknowledge_next(
        self,
        *,
        effective_at: float | None = None,
        effective_command_seq: int | None = None,
    ) -> ControllerConfirmation:
        if not self._requests:
            raise RuntimeError("no controller request is waiting for acknowledgement")
        request = self._requests.popleft()
        confirmation = ControllerConfirmation(
            request_id=request.request_id,
            target_state=request.target_state,
            effective_at=max(request.requested_at, self._clock() if effective_at is None else effective_at),
            effective_command_seq=(
                request.requested_command_seq if effective_command_seq is None else effective_command_seq
            ),
        )
        self._confirmations.append(confirmation)
        return confirmation

    def poll_confirmation(self) -> ControllerConfirmation | None:
        return self._confirmations[0] if self._confirmations else None

    def confirmation_applied(self, confirmation: ControllerConfirmation) -> ControllerConfirmation:
        if not self._confirmations:
            raise RuntimeError("no controller confirmation is waiting to be committed")
        expected = self._confirmations[0]
        if confirmation != expected:
            raise ValueError(f"attempted to commit confirmation {confirmation!r}, but {expected!r} is pending")
        self._confirmations.popleft()
        return confirmation

    def queue_confirmation(self, confirmation: ControllerConfirmation) -> None:
        """Queue an explicit dry-run acknowledgement, including negative tests."""

        if not isinstance(confirmation, ControllerConfirmation):
            raise TypeError("confirmation must be a ControllerConfirmation")
        self._confirmations.append(confirmation)

    def queue_human_command(
        self,
        action: Any,
        *,
        command_timestamp: float | None = None,
        conversion: Mapping[str, Any] | None = None,
    ) -> None:
        self._commands.append(
            ControllerCommand(
                action=action,
                command_timestamp=self._clock() if command_timestamp is None else command_timestamp,
                conversion=conversion,
            )
        )

    def read_human_command(self, observation: Mapping[str, Any]) -> ControllerCommand:
        del observation
        if not self._commands:
            raise RuntimeError("mock controller has no queued human command")
        return self._commands.popleft()

    def read_transition_command(self, observation: Mapping[str, Any]) -> ControllerCommand:
        del observation
        raise ControllerUnavailableError("mock controller does not execute transition commands")

    def drain_transition_hardware_commands(self) -> tuple[ControllerCommand, ...]:
        return ()


class ChunkCanceller(Protocol):
    def cancel_pending(self) -> int: ...


def _json_value(value: Any) -> Any:
    """Copy common scientific Python values into strict JSON values."""

    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("collection log values cannot contain NaN or Inf")
        return value
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, Enum):
        return _json_value(value.value)
    if is_dataclass(value) and not isinstance(value, type):
        return _json_value(asdict(value))
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("collection log mappings require string keys")
            result[key] = _json_value(item)
        return result
    if isinstance(value, tuple | list):
        return [_json_value(item) for item in value]
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return _json_value(tolist())
    raise TypeError(f"unsupported collection log value: {type(value).__name__}")


def _validated_action14(value: Any, *, name: str) -> list[float]:
    """Return one exact finite Piper action in the durable left-first layout."""

    try:
        action = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite 14-vector") from exc
    if action.shape != (14,) or not np.isfinite(action).all():
        raise ValueError(f"{name} must be a finite 14-vector")
    return action.tolist()


def _resume_hardware_identity(proof: PolicyResumeProof) -> tuple[dict[str, str], list[str]]:
    ack = proof.policy_apply_ack
    bridge = ack.get("bridge") if isinstance(ack, Mapping) else None
    if not isinstance(bridge, Mapping):  # pragma: no cover - state-machine construction invariant
        raise RuntimeError("post-RESET POLICY proof has no bridge hardware identity")
    boot_ids = bridge.get("driver_boot_ids")
    active_sides = bridge.get("active_master_sides")
    if not isinstance(boot_ids, Mapping) or set(boot_ids) != {"left", "right"}:
        raise RuntimeError("post-RESET POLICY proof has invalid driver boot identity")
    if not isinstance(active_sides, list) or not active_sides:
        raise RuntimeError("post-RESET POLICY proof has invalid active-master sides")
    return dict(boot_ids), list(active_sides)


def _validated_v5_hardware_apply(
    value: Any,
    *,
    source: str,
    transaction: ResetTransaction,
    resume_proof: PolicyResumeProof,
) -> dict[str, Any]:
    """Revalidate one v5 hardware write at the collection durability boundary."""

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
    if not isinstance(value, Mapping) or set(value) != required or value.get("source") != source:
        raise ValueError(f"{source.upper()} hardware_apply has an invalid exact v5 schema/source")
    if (
        value.get("bridge_session_id") != transaction.bridge_epoch
        or value.get("puppet_command_session_id") != f"tailrl_bridge_command:{transaction.bridge_epoch}"
    ):
        raise ValueError(f"{source.upper()} hardware_apply changes the pinned bridge epoch")
    sequence = value.get("bridge_command_sequence")
    if (
        isinstance(sequence, bool)
        or not isinstance(sequence, int)
        or not 1 <= sequence <= 2**32 - 1
        or sequence <= resume_proof.bridge_command_sequence
    ):
        raise ValueError(f"{source.upper()} hardware_apply bridge command sequence is invalid")
    expected_boots, expected_active_sides = _resume_hardware_identity(resume_proof)
    if value.get("driver_boot_ids") != expected_boots:
        raise ValueError(f"{source.upper()} hardware_apply changes the RESET driver boot identity")
    receipts = value.get("driver_ack_receipt_monotonic")
    if not isinstance(receipts, Mapping) or set(receipts) != {"left", "right"}:
        raise ValueError(f"{source.upper()} hardware_apply driver receipts have an invalid schema")
    normalized_receipts: dict[str, float] = {}
    for side in ("left", "right"):
        receipt = receipts[side]
        if isinstance(receipt, bool) or not isinstance(receipt, int | float) or not math.isfinite(receipt):
            raise ValueError(f"{source.upper()} hardware_apply {side} receipt is invalid")
        normalized_receipts[side] = float(receipt)
    active = source == "policy"
    if (
        value.get("active_master_sides") != (expected_active_sides if active else [])
        or value.get("master_jointctrl_returned") is not active
        or value.get("ack_semantics") != (POLICY_ACK_SEMANTICS if active else PIPER_NON_POLICY_ACK_SEMANTICS)
    ):
        raise ValueError(f"{source.upper()} hardware_apply has invalid active-master evidence")
    normalized = _json_value(dict(value))
    normalized["driver_ack_receipt_monotonic"] = normalized_receipts
    return normalized


def _validated_piper_gripper_saturation(
    value: Any,
    *,
    raw_action: list[float],
    applied_action: list[float],
) -> dict[str, Any]:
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
        raise ValueError("HUMAN gripper_saturation has an invalid exact schema")
    if (
        value.get("schema_version") != PIPER_GRIPPER_SATURATION_SCHEMA_VERSION
        or value.get("indices") != [6, 13]
        or value.get("units") != "m"
        or value.get("minimum_m") != 0.0
        or value.get("maximum_m") != 0.1
    ):
        raise ValueError("HUMAN gripper_saturation contract is invalid")
    expected = list(raw_action)
    expected[6] = min(max(expected[6], 0.0), 0.1)
    expected[13] = min(max(expected[13], 0.0), 0.1)
    if applied_action != expected:
        raise ValueError("HUMAN executed action is not the exact saturated master action")
    inputs = [raw_action[6], raw_action[13]]
    outputs = [expected[6], expected[13]]
    clipped = [inputs[index] != outputs[index] for index in range(2)]
    if (
        value.get("input_gripper_m") != inputs
        or value.get("output_gripper_m") != outputs
        or value.get("clipped") != clipped
    ):
        raise ValueError("HUMAN gripper_saturation evidence disagrees with its actions")
    return _json_value(dict(value))


def _validated_v5_human_conversion(
    value: Any,
    *,
    executed_action: Any,
    observation_timestamp: float,
    command_timestamp: float,
    transaction: ResetTransaction,
    resume_proof: PolicyResumeProof,
) -> dict[str, Any]:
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
    if not isinstance(value, Mapping) or set(value) != required:
        raise ValueError("HUMAN action_conversion has an invalid exact v5 schema")
    if (
        value.get("name") != "piper_absolute_joint_and_gripper"
        or value.get("layout") != RESET_ACTION_LAYOUT
        or value.get("joint_units") != "rad"
        or value.get("gripper_units") != "m"
    ):
        raise ValueError("HUMAN action_conversion changes the physical action contract")
    sequence = value.get("bridge_sequence")
    rate = value.get("servo_rate_hz")
    if (
        isinstance(sequence, bool)
        or not isinstance(sequence, int)
        or sequence <= 0
        or isinstance(rate, bool)
        or not isinstance(rate, int | float)
        or not math.isfinite(rate)
        or float(rate) <= 0.0
    ):
        raise ValueError("HUMAN bridge sequence/servo rate is invalid")
    executed = _validated_action14(executed_action, name="HUMAN executed action")
    raw = _validated_action14(value.get("raw_master_action"), name="HUMAN raw master action")
    if any(not 0.0 <= raw[index] <= 0.12 for index in (6, 13)):
        raise ValueError("HUMAN raw feedback grippers are outside [0, 0.12] metres")
    _validated_piper_gripper_saturation(
        value.get("gripper_saturation"),
        raw_action=raw,
        applied_action=executed,
    )
    hardware = _validated_v5_hardware_apply(
        value.get("hardware_apply"),
        source="human",
        transaction=transaction,
        resume_proof=resume_proof,
    )
    _, expected_active_sides = _resume_hardware_identity(resume_proof)
    if value.get("active_sides") != expected_active_sides:
        raise ValueError("HUMAN action_conversion changes active_sides")
    feedback = value.get("master_feedback_timestamps")
    if not isinstance(feedback, Mapping) or set(feedback) != set(expected_active_sides):
        raise ValueError("HUMAN master feedback timestamps have an invalid schema")
    if any(
        isinstance(timestamp, bool)
        or not isinstance(timestamp, int | float)
        or not math.isfinite(timestamp)
        or float(timestamp) > command_timestamp
        for timestamp in feedback.values()
    ):
        raise ValueError("HUMAN master feedback timestamps are invalid")
    capture = value.get("capture_timing")
    snapshot = capture.get("snapshot_monotonic_seconds") if isinstance(capture, Mapping) else None
    if (
        not isinstance(capture, Mapping)
        or isinstance(snapshot, bool)
        or not isinstance(snapshot, int | float)
        or not math.isclose(float(snapshot), observation_timestamp, rel_tol=0.0, abs_tol=1e-9)
        or value.get("controller_command_timestamp") != command_timestamp
        or observation_timestamp > command_timestamp
        or not math.isclose(
            command_timestamp,
            max(hardware["driver_ack_receipt_monotonic"].values()),
            rel_tol=0.0,
            abs_tol=1e-12,
        )
    ):
        raise ValueError("HUMAN observation/command/ACK timestamp boundary is invalid")
    return _json_value(dict(value))


def _validated_v5_policy_ack(
    value: Any,
    *,
    executed_action: Any,
    observation_timestamp: float,
    command_timestamp: float,
    transaction: ResetTransaction,
    resume_proof: PolicyResumeProof,
) -> dict[str, Any]:
    required = {
        "schema_version",
        "source_session",
        "source_sequence",
        "publish_monotonic_seconds",
        "ack_receipt_monotonic_seconds",
        "ack_semantics",
        "bridge",
    }
    if not isinstance(value, Mapping) or set(value) != required:
        raise ValueError("POLICY apply ACK has an invalid exact v5 schema")
    source_sequence = value.get("source_sequence")
    published = value.get("publish_monotonic_seconds")
    received = value.get("ack_receipt_monotonic_seconds")
    if (
        value.get("schema_version") != POLICY_ENV_ACK_SCHEMA_VERSION
        or value.get("source_session") != resume_proof.policy_source_session
        or isinstance(source_sequence, bool)
        or not isinstance(source_sequence, int)
        or source_sequence <= resume_proof.policy_source_sequence
        or isinstance(published, bool)
        or not isinstance(published, int | float)
        or not math.isfinite(published)
        or isinstance(received, bool)
        or not isinstance(received, int | float)
        or not math.isfinite(received)
        or observation_timestamp > float(published)
        or float(published) > float(received)
        or not math.isclose(float(received), command_timestamp, rel_tol=0.0, abs_tol=1e-12)
        or value.get("ack_semantics") != POLICY_ACK_SEMANTICS
    ):
        raise ValueError("POLICY apply ACK changes its source/timestamp/semantics boundary")
    bridge = value.get("bridge")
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
        raise ValueError("POLICY bridge ACK has an invalid exact v2 schema")
    expected_boots, expected_active_sides = _resume_hardware_identity(resume_proof)
    bridge_sequence = bridge.get("puppet_command_sequence")
    receipts = bridge.get("driver_ack_receipt_monotonic")
    executed = _validated_action14(executed_action, name="POLICY executed action")
    if (
        bridge.get("schema_version") != POLICY_BRIDGE_ACK_SCHEMA_VERSION
        or bridge.get("policy_source_session") != resume_proof.policy_source_session
        or bridge.get("policy_source_sequence") != source_sequence
        or bridge.get("bridge_session_id") != transaction.bridge_epoch
        or bridge.get("puppet_command_session_id") != f"tailrl_bridge_command:{transaction.bridge_epoch}"
        or isinstance(bridge_sequence, bool)
        or not isinstance(bridge_sequence, int)
        or bridge_sequence <= resume_proof.bridge_command_sequence
        or bridge.get("driver_boot_ids") != expected_boots
        or not isinstance(receipts, Mapping)
        or set(receipts) != {"left", "right"}
        or bridge.get("active_master_sides") != expected_active_sides
        or bridge.get("master_jointctrl_returned") is not True
        or bridge.get("applied_action") != executed
        or bridge.get("ack_semantics") != POLICY_ACK_SEMANTICS
    ):
        raise ValueError("POLICY bridge ACK changes action/token/epoch/hardware identity")
    if any(
        isinstance(receipt, bool)
        or not isinstance(receipt, int | float)
        or not math.isfinite(receipt)
        or float(receipt) < float(published)
        or float(receipt) > float(received)
        for receipt in receipts.values()
    ):
        raise ValueError("POLICY bridge ACK receipt ordering is invalid")
    return _json_value(dict(value))


def _validated_v5_human_commit_proof(
    value: Any,
    *,
    request: StateChangeRequest,
    confirmation: ControllerConfirmation,
    transaction: ResetTransaction,
    resume_proof: PolicyResumeProof,
) -> dict[str, Any]:
    """Validate the first applied HUMAN write before emitting control_effective."""

    if not isinstance(value, Mapping) or set(value) != {
        "schema_version",
        "commit_ack",
        "first_human_command",
    }:
        raise ValueError("HUMAN commit proof has an invalid exact schema")
    if value.get("schema_version") != PIPER_HUMAN_COMMIT_PROOF_SCHEMA_VERSION:
        raise ValueError("HUMAN commit proof schema version mismatch")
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
        raise ValueError("HUMAN commit ACK has an invalid exact v5 schema")
    if not isinstance(human, Mapping) or set(human) != human_keys:
        raise ValueError("first HUMAN command has an invalid exact v5 schema")
    _, expected_active_sides = _resume_hardware_identity(resume_proof)
    expected_ack = {
        "protocol_version": PIPER_BRIDGE_PROTOCOL_VERSION,
        "message_type": "commit_ack",
        "request_id": request.request_id,
        "attempt_number": request.attempt_number,
        "target_state": ControlState.HUMAN.value,
        "requested_command_seq": request.requested_command_seq,
        "intervention_id": request.intervention_id,
        "human_sequence": 1,
        "last_transition_sequence": confirmation.transition_watermark,
        "active_sides": expected_active_sides,
    }
    if any(ack.get(key) != expected for key, expected in expected_ack.items()):
        raise ValueError("HUMAN commit ACK changes its request/watermark identity")
    expected_human = {
        "protocol_version": PIPER_BRIDGE_PROTOCOL_VERSION,
        "message_type": "human_command",
        "sequence": 1,
        "active_sides": expected_active_sides,
        "commit_request_id": request.request_id,
        "commit_requested_command_seq": request.requested_command_seq,
        "commit_intervention_id": request.intervention_id,
    }
    if any(human.get(key) != expected for key, expected in expected_human.items()):
        raise ValueError("first HUMAN command changes its commit identity")
    ack_hardware = _validated_v5_hardware_apply(
        ack.get("hardware_apply"),
        source="human",
        transaction=transaction,
        resume_proof=resume_proof,
    )
    human_hardware = _validated_v5_hardware_apply(
        human.get("hardware_apply"),
        source="human",
        transaction=transaction,
        resume_proof=resume_proof,
    )
    if ack_hardware != human_hardware:
        raise ValueError("HUMAN commit ACK and first command identify different hardware writes")
    action = _validated_action14(human.get("action"), name="first HUMAN action")
    raw = _validated_action14(human.get("raw_master_action"), name="first HUMAN raw master action")
    if any(not 0.0 <= raw[index] <= 0.12 for index in (6, 13)):
        raise ValueError("first HUMAN raw feedback grippers are outside [0, 0.12] metres")
    _validated_piper_gripper_saturation(
        human.get("gripper_saturation"),
        raw_action=raw,
        applied_action=action,
    )
    timestamp = ack.get("hardware_command_timestamp")
    if (
        isinstance(timestamp, bool)
        or not isinstance(timestamp, int | float)
        or not math.isfinite(timestamp)
        or human.get("hardware_command_timestamp") != timestamp
        or not math.isclose(float(timestamp), confirmation.effective_at, rel_tol=0.0, abs_tol=1e-12)
        or not math.isclose(
            float(timestamp),
            max(ack_hardware["driver_ack_receipt_monotonic"].values()),
            rel_tol=0.0,
            abs_tol=1e-12,
        )
    ):
        raise ValueError("HUMAN commit hardware timestamp boundary is invalid")
    rate = human.get("servo_rate_hz")
    feedback = human.get("master_feedback_timestamps")
    if (
        isinstance(rate, bool)
        or not isinstance(rate, int | float)
        or not math.isfinite(rate)
        or float(rate) <= 0.0
        or not isinstance(feedback, Mapping)
        or set(feedback) != set(expected_active_sides)
        or any(
            isinstance(feedback_timestamp, bool)
            or not isinstance(feedback_timestamp, int | float)
            or not math.isfinite(feedback_timestamp)
            or float(feedback_timestamp) > float(timestamp)
            for feedback_timestamp in feedback.values()
        )
    ):
        raise ValueError("first HUMAN feedback/servo timing evidence is invalid")
    return _json_value(dict(value))


class JsonlCollectionLogger:
    """Thread-safe append-only event logger with a flush after every record."""

    def __init__(self, path: str | pathlib.Path) -> None:
        self.path = pathlib.Path(path)
        self._file = None
        self._lock = threading.Lock()

    def start(self) -> None:
        with self._lock:
            if self._file is not None:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = self.path.open("a", encoding="utf-8")

    def emit(self, record_type: str, **payload: Any) -> None:
        if not isinstance(record_type, str) or not record_type:
            raise ValueError("record_type must be a non-empty string")
        record = {"record_type": record_type, **payload}
        line = json.dumps(_json_value(record), ensure_ascii=False, sort_keys=True, allow_nan=False)
        with self._lock:
            if self._file is None:
                raise RuntimeError("collection logger has not been started")
            self._file.write(line + "\n")
            self._file.flush()

    def close(self) -> None:
        with self._lock:
            if self._file is None:
                return
            self._file.close()
            self._file = None


@dataclass(frozen=True)
class TerminalAnnotation:
    attempt_number: int
    autonomous_boundary_reason: AutonomousBoundaryReason
    autonomous_boundary_timestamp: float
    physical_end_reason: EndReason | None
    progress: StagedProgress
    reward: float
    scoring_version: str
    autonomous_boundary_observation_ref: dict[str, Any]
    annotated_at: float
    annotator: str | None


@dataclass(frozen=True)
class CollectionSnapshot:
    enabled: bool
    state: ControlState
    stable_state: ControlState
    attempt_number: int
    attempt_active: bool
    pending_request_id: int | None
    controller_available: bool
    controller_status: str
    terminal_annotation_pending: bool
    round_id: str
    policy_version: str
    groups_used: int
    groups_per_round: int
    group_id: str | None
    group_reserved_members: int
    group_size: int
    episode_id: str | None
    initial_config_id: str | None
    member_index: int | None
    scoring_version: str
    autonomous_boundary_observation_ref: dict[str, Any] | None


@dataclass
class _PolicyDecisionState:
    decision_id: str
    policy_version: str
    chunk_id: int
    generation: int
    maximum_executed_steps: int
    observation_ref: dict[str, Any]
    executed_prefix_length: int = 0
    closed: bool = False


@dataclass
class _ResetRuntime:
    identity: AttemptIdentity
    transaction: ResetTransaction
    reset_config: dict[str, Any]
    reset_start_action: list[float] | None = None
    step_timings: list[dict[str, Any]] = field(default_factory=list)
    step_count: int = 0
    last_ack: dict[str, Any] | None = None
    last_env_ack: dict[str, Any] | None = None
    last_command_id: int | None = None
    final_seen: bool = False
    completion: ResetCompletion | None = None
    policy_resume_proof: PolicyResumeProof | None = None
    policy_resume_failure: PolicyResumeFailure | None = None


class TailRLCollectionSession:
    """Thread-safe bridge between UI requests, controller acknowledgements and logs."""

    def __init__(
        self,
        *,
        broker: ChunkCanceller,
        controller: ControllerAdapter,
        logger: JsonlCollectionLogger,
        round_id: str,
        policy_version: str,
        protocol_metadata: Mapping[str, Any],
        scoring_version: str = STAGED_TERMINAL_V1,
        group_size: int = TAILRL_GROUP_SIZE,
        groups_per_round: int = TAILRL_GROUPS_PER_ROUND,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
        debounce_seconds: float = 0.25,
    ) -> None:
        self._broker = broker
        self._controller = controller
        self._logger = logger
        self._ledger = RoundCollectionLedger(
            round_id=round_id,
            policy_version=policy_version,
            group_size=group_size,
            groups_per_round=groups_per_round,
        )
        if not isinstance(scoring_version, str) or scoring_version not in SUPPORTED_SCORING_VERSIONS:
            raise ValueError(
                f"scoring_version must be one of {sorted(SUPPORTED_SCORING_VERSIONS)}, got {scoring_version!r}"
            )
        self._scoring_version = scoring_version
        self._protocol_metadata: dict[str, str | int] = {
            "tailrl_backend": "flow_sde",
            "policy_version": self._ledger.policy_version,
        }
        for key in (
            "tailrl_backend",
            "policy_version",
            "preprocessing_version",
            "action_normalization_id",
            "sampler_version",
        ):
            value = protocol_metadata.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"protocol_metadata {key} must be a non-empty string")
            self._protocol_metadata[key] = value.strip()
        for key, expected in TAILRL_ACTION_LAYOUT.items():
            value = protocol_metadata.get(key)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"protocol_metadata {key} must be an integer")
            if key == "tailrl_max_executed_action_horizon":
                if not 1 <= value <= TAILRL_MAX_EXECUTION_HORIZON:
                    raise ValueError(
                        f"protocol_metadata {key} must be in [1, {TAILRL_MAX_EXECUTION_HORIZON}], got {value}"
                    )
            elif value != expected:
                raise ValueError(f"protocol_metadata {key} must be {expected}, got {value}")
            self._protocol_metadata[key] = value
        self._action_layout = {key: int(self._protocol_metadata[key]) for key in TAILRL_ACTION_LAYOUT}
        if self._protocol_metadata["tailrl_backend"] != "flow_sde":
            raise ValueError("TailRL collection protocol backend must be flow_sde")
        if self._protocol_metadata["policy_version"] != self._ledger.policy_version:
            raise ValueError("protocol metadata policy_version differs from the round ledger")
        self._clock = clock
        self._wall_clock = wall_clock
        self._machine = InterventionStateMachine(clock=clock, debounce_seconds=debounce_seconds)
        self._lock = threading.RLock()
        self._reset_config_by_attempt: dict[int, str] = {}
        self._identity_by_attempt: dict[int, AttemptIdentity] = {}
        self._current_identity: AttemptIdentity | None = None
        self._last_reserved_identity: AttemptIdentity | None = None
        self._pending_reservation: AttemptIdentity | None = None
        self._attempt_number_by_episode: dict[str, int] = {}
        self._pending_reset: _ResetRuntime | None = None
        self._last_reset_failure: ResetFailure | None = None
        self._end_reason_by_attempt: dict[int, EndReason] = {}
        self._autonomous_boundary_by_attempt: dict[int, AutonomousBoundary] = {}
        self._autonomous_boundary_observation_by_attempt: dict[int, dict[str, Any]] = {}
        self._annotations: dict[int, TerminalAnnotation] = {}
        self._correction_review_revision: dict[str, int] = {}
        self._unscorable_attempts: set[int] = set()
        self._policy_observation_not_before: float | None = None
        self._policy_decisions: dict[str, _PolicyDecisionState] = {}
        self._active_decision_id: str | None = None
        self._control_generation_by_request: dict[int, int] = {}
        self._boundary_observation_by_request: dict[int, dict[str, Any]] = {}
        self._last_transition_hardware_sequence = 0
        self._last_transition_bridge_command_sequence = 0
        self._transition_audit_requests: set[int] = set()
        self._pending_transition_hardware_commands: deque[ControllerCommand] = deque()
        self._pending_transition_boundary_seal: tuple[dict[str, Any], dict[str, Any]] | None = None
        self._transition_hold_seals: set[tuple[int, int]] = set()
        try:
            controller_epoch = getattr(controller, "bridge_epoch")
        except Exception:  # noqa: BLE001 - non-Piper adapters have no epoch contract
            controller_epoch = None
        self._active_bridge_epoch = controller_epoch if isinstance(controller_epoch, str) else None
        self._sealed_bridge_epoch: dict[str, Any] | None = None
        self._closed = False
        self._logger.start()
        self._emit(
            "collection_opened",
            monotonic_timestamp=self._clock(),
            wall_timestamp=self._wall_clock(),
            controller_available=self._controller.available,
            controller_status=self._controller.status,
            tailrl_protocol=self._protocol_metadata,
            action_layout=dict(self._action_layout),
            group_size=self._ledger.group_size,
            groups_per_round=self._ledger.groups_per_round,
            reset_protocol_version=RESET_PROTOCOL_VERSION,
        )

    def _emit(
        self,
        record_type: str,
        *,
        identity: AttemptIdentity | None = None,
        **payload: Any,
    ) -> None:
        selected = self._current_identity if identity is None else identity
        context: dict[str, Any] = {
            "round_id": self._ledger.round_id,
            "policy_version": self._ledger.policy_version,
            "group_id": None,
            "episode_id": None,
            "initial_config_id": None,
            "member_index": None,
            "scoring_version": self._scoring_version,
        }
        if selected is not None:
            context.update(selected.log_context())
        supplied_scoring_version = payload.get("scoring_version", self._scoring_version)
        if supplied_scoring_version != self._scoring_version:
            raise ValueError(
                f"event {record_type!r} scoring_version {supplied_scoring_version!r} "
                f"differs from collection lock {self._scoring_version!r}"
            )
        context.update(payload)
        self._logger.emit(record_type, **context)

    @property
    def controller(self) -> ControllerAdapter:
        return self._controller

    @property
    def active_bridge_epoch(self) -> str | None:
        return self._active_bridge_epoch

    @property
    def last_transition_hardware_sequence(self) -> int:
        return self._last_transition_hardware_sequence

    @property
    def ledger(self) -> RoundCollectionLedger:
        return self._ledger

    @property
    def current_identity(self) -> AttemptIdentity | None:
        return self._current_identity

    @property
    def state_machine(self) -> InterventionStateMachine:
        return self._machine

    def snapshot(self) -> CollectionSnapshot:
        with self._lock:
            pending = self._machine.pending_request
            attempt = self._machine.attempt_number
            identity = (
                self._current_identity
                if self._machine.attempt_active
                else self._pending_reservation or self._last_reserved_identity or self._current_identity
            )
            progress = None if identity is None else self._ledger.group_progress(identity.group_id)
            return CollectionSnapshot(
                enabled=True,
                state=self._machine.state,
                stable_state=self._machine.stable_state,
                attempt_number=attempt,
                attempt_active=self._machine.attempt_active,
                pending_request_id=None if pending is None else pending.request_id,
                controller_available=self._controller.available,
                controller_status=self._controller.status,
                terminal_annotation_pending=(
                    attempt in self._autonomous_boundary_by_attempt
                    and attempt not in self._annotations
                    and attempt not in self._unscorable_attempts
                ),
                round_id=self._ledger.round_id,
                policy_version=self._ledger.policy_version,
                groups_used=self._ledger.groups_used,
                groups_per_round=self._ledger.groups_per_round,
                group_id=None if identity is None else identity.group_id,
                group_reserved_members=0 if progress is None else progress.reserved_members,
                group_size=self._ledger.group_size,
                episode_id=None if identity is None else identity.episode_id,
                initial_config_id=None if identity is None else identity.initial_config_id,
                member_index=None if identity is None else identity.member_index,
                scoring_version=self._scoring_version,
                autonomous_boundary_observation_ref=(
                    None
                    if attempt not in self._autonomous_boundary_observation_by_attempt
                    else dict(self._autonomous_boundary_observation_by_attempt[attempt])
                ),
            )

    def start_attempt(
        self,
        group_id: str,
        initial_config_id: str,
        *,
        reset_confirmed: bool,
        initial_config_metadata: Mapping[str, Any] | None = None,
        confirmed_by: str | None = None,
        timestamp: float | None = None,
    ) -> int:
        """Reject the legacy boolean-only RESET shortcut.

        A boolean cannot prove which commands reached hardware.  Callers must
        reserve, begin/record/complete RESET, and only then activate the slot.
        """

        del group_id, initial_config_id, reset_confirmed, initial_config_metadata, confirmed_by, timestamp
        raise RuntimeError(
            "start_attempt cannot bypass RESET audit; use reserve_attempt, begin_reset, "
            "record_reset_step, complete_reset, and begin_reserved_attempt"
        )

    def reserve_attempt(
        self,
        *,
        group_id: str,
        initial_config_id: str,
        initial_config_metadata: Mapping[str, Any] | None = None,
    ) -> AttemptIdentity:
        """Occupy a group slot before reset/I/O so failures cannot be retried for free."""

        with self._lock:
            if self._machine.attempt_active:
                raise RuntimeError("cannot reserve a new member while an attempt is active")
            if self._pending_reservation is not None:
                raise RuntimeError("an attempt reservation is already pending")
            previous_attempt = self._machine.attempt_number
            if (
                previous_attempt in self._autonomous_boundary_by_attempt
                and previous_attempt not in self._annotations
                and previous_attempt not in self._unscorable_attempts
            ):
                raise RuntimeError("score the sealed autonomous boundary before reserving a new attempt")
            identity = self._ledger.reserve(
                group_id=group_id,
                initial_config_id=initial_config_id,
                initial_config_metadata=initial_config_metadata,
            )
            attempt_number = self._machine.reserve_attempt_number()
            self._attempt_number_by_episode[identity.episode_id] = attempt_number
            self._last_reserved_identity = identity
            self._pending_reservation = identity
            self._emit(
                "attempt_reserved",
                identity=identity,
                attempt_number=attempt_number,
                initial_config_metadata=identity.initial_config_metadata,
                groups_used=self._ledger.groups_used,
                group_reserved_members=self._ledger.group_progress(identity.group_id).reserved_members,
                wall_timestamp=self._wall_clock(),
            )
            return identity

    def fail_reserved_attempt(self, identity: AttemptIdentity, *, error: str) -> None:
        """Release only the pending handle; its ledger slot remains permanently occupied."""

        with self._lock:
            if self._pending_reservation != identity:
                raise ValueError("attempt identity is not the pending reservation")
            if self._pending_reset is not None:
                raise RuntimeError("an opened RESET transaction must use fail_reset")
            attempt_number = self._attempt_number_by_episode[identity.episode_id]
            self._machine.fail_reserved_attempt(attempt_number)
            self._pending_reservation = None
            self._emit(
                "attempt_start_failed",
                identity=identity,
                attempt_number=attempt_number,
                error=str(error),
                monotonic_timestamp=self._clock(),
                wall_timestamp=self._wall_clock(),
            )

    def begin_reset(
        self,
        identity: AttemptIdentity,
        *,
        reset_config: Mapping[str, Any],
        reset_config_hash: str,
        bridge_epoch: str,
        reset_source_session: str,
        timestamp: float | None = None,
    ) -> ResetTransaction:
        """Bind a reserved slot to one immutable, hardware-audited RESET."""

        when = self._clock() if timestamp is None else timestamp
        with self._lock:
            if self._pending_reservation != identity:
                raise ValueError("attempt identity is not the pending reservation")
            if self._pending_reset is not None:
                raise RuntimeError("the pending reservation already has a RESET transaction")
            normalized_config = validate_reset_config(
                reset_config,
                initial_config_metadata=identity.initial_config_metadata,
            )
            computed_hash = canonical_reset_config_hash(normalized_config)
            if reset_config_hash != computed_hash:
                raise ValueError("reset_config_hash does not match canonical reset_config JSON")
            if (
                not isinstance(bridge_epoch, str)
                or len(bridge_epoch) != 32
                or any(character not in "0123456789abcdef" for character in bridge_epoch)
            ):
                raise ValueError("bridge_epoch must be the lowercase 32-hex bridge session ID")
            if self._active_bridge_epoch is not None and bridge_epoch != self._active_bridge_epoch:
                raise ValueError("RESET bridge epoch differs from the active collection controller epoch")
            if self._active_bridge_epoch is None:
                self._active_bridge_epoch = bridge_epoch
            if (
                not isinstance(reset_source_session, str)
                or not reset_source_session.strip()
                or len(reset_source_session) > 160
            ):
                raise ValueError("reset_source_session must be a non-empty bounded string")
            attempt_number = self._attempt_number_by_episode[identity.episode_id]
            token_material = {
                **identity.log_context(),
                "attempt_number": attempt_number,
                "reset_config_hash": computed_hash,
                "bridge_epoch": bridge_epoch,
                "reset_source_session": reset_source_session.strip(),
            }
            token_digest = hashlib.sha256(
                json.dumps(
                    token_material,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode("utf-8")
            ).hexdigest()
            transaction = self._machine.begin_reset(
                attempt_number=attempt_number,
                reset_transaction_id=f"reset:{token_digest}",
                reset_config_id=identity.initial_config_id,
                reset_config_hash=computed_hash,
                bridge_epoch=bridge_epoch,
                reset_source_session=reset_source_session.strip(),
                timestamp=when,
            )
            self._pending_reset = _ResetRuntime(
                identity=identity,
                transaction=transaction,
                reset_config=normalized_config,
            )
            self._emit(
                "reset_started",
                identity=identity,
                attempt_number=attempt_number,
                reset_transaction_id=transaction.reset_transaction_id,
                reset_config_id=transaction.reset_config_id,
                reset_config=normalized_config,
                reset_config_hash=transaction.reset_config_hash,
                reset_config_hash_algorithm="sha256",
                bridge_epoch=transaction.bridge_epoch,
                reset_source_session=transaction.reset_source_session,
                first_command_id=transaction.first_command_id,
                training_eligible=False,
                monotonic_timestamp=transaction.started_at,
                wall_timestamp=self._wall_clock(),
            )
            return transaction

    def record_reset_step(
        self,
        transaction: ResetTransaction,
        *,
        observation_timestamp: float,
        command_timestamp: float,
        action: Any,
        observation_ref: Mapping[str, Any],
        reset_ack_metadata: Mapping[str, Any],
        reset_input_conversion: Mapping[str, Any] | None = None,
        reset_start_qpos: Any | None = None,
        reset_step_timing: Mapping[str, Any] | None = None,
    ) -> CommandRecord:
        """Persist one applied RESET command and its exact bridge/driver ACK."""

        with self._lock:
            runtime = self._pending_reset
            if runtime is None or runtime.transaction != transaction:
                raise ValueError("RESET transaction is not pending")
            if runtime.completion is not None:
                raise RuntimeError("completed RESET cannot accept another command")
            if runtime.final_seen:
                raise RuntimeError("RESET cannot accept a command after its final ACK")
            if not isinstance(observation_ref, Mapping):
                raise TypeError("RESET control_step requires a lossless observation reference")
            required_ref = {
                "codec_version",
                "kind",
                "inference_index",
                "npz_path",
                "npz_sha256",
                "manifest_path",
                "manifest_sha256",
            }
            if not required_ref.issubset(observation_ref):
                raise ValueError("RESET observation reference is incomplete")
            expected_command_id = self._machine.next_command_id
            expected_kind = f"reset_control_{runtime.identity.episode_id}"
            if observation_ref.get("kind") != expected_kind:
                raise ValueError(f"RESET observation artifact kind must be {expected_kind!r}")
            if observation_ref.get("inference_index") != expected_command_id:
                raise ValueError("RESET observation artifact index must equal the next global command id")
            if runtime.step_count == 0 and reset_input_conversion is None:
                raise ValueError("the first RESET step requires raw-to-clipped gripper input evidence")
            normalized_input_conversion = (
                None if reset_input_conversion is None else validate_reset_input_conversion(reset_input_conversion)
            )
            normalized_action = _json_value(action)
            expected_steps = max(
                1,
                int(float(runtime.reset_config["move_time_seconds"]) * int(runtime.reset_config["control_rate_hz"])),
            )
            if runtime.step_count >= expected_steps:
                raise ValueError("RESET emitted more commands than its hashed trajectory program")
            normalized_start_qpos = None
            if runtime.step_count == 0:
                try:
                    start = np.asarray(reset_start_qpos, dtype=np.float64)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError("first RESET step requires a finite start qpos") from exc
                if start.shape != (14,) or not np.isfinite(start).all():
                    raise ValueError("first RESET step requires a finite 14-vector start qpos")
                assert normalized_input_conversion is not None
                start = start.copy()
                if (
                    float(start[6]) != normalized_input_conversion["left"]["raw_m"]
                    or float(start[13]) != normalized_input_conversion["right"]["raw_m"]
                ):
                    raise ValueError("RESET start qpos disagrees with raw gripper conversion evidence")
                start[6] = normalized_input_conversion["left"]["clipped_m"]
                start[13] = normalized_input_conversion["right"]["clipped_m"]
                runtime.reset_start_action = start.tolist()
                normalized_start_qpos = np.asarray(reset_start_qpos, dtype=np.float64).tolist()
            elif reset_start_qpos is not None:
                raise ValueError("only the first RESET step may carry reset_start_qpos")
            if runtime.reset_start_action is None:  # pragma: no cover - guarded by first step
                raise RuntimeError("RESET trajectory has no start action")
            target = np.asarray(reset_config_final_action(runtime.reset_config), dtype=np.float64)
            target[:6] = np.asarray(target[:6], dtype=np.float32)
            target[7:13] = np.asarray(target[7:13], dtype=np.float32)
            expected_action = np.linspace(
                np.asarray(runtime.reset_start_action, dtype=np.float64),
                target,
                expected_steps,
            )[runtime.step_count]
            actual_action = np.asarray(normalized_action, dtype=np.float64)
            if actual_action.shape != (14,) or not np.allclose(
                actual_action,
                expected_action,
                rtol=0.0,
                atol=1e-12,
            ):
                raise ValueError("RESET action differs from its hashed np.linspace trajectory program")
            ack, env_ack = self._validate_reset_ack(
                runtime,
                reset_ack_metadata,
                action=normalized_action,
                observation_timestamp=observation_timestamp,
                command_timestamp=command_timestamp,
            )
            timing_keys = {
                "schema_version",
                "target_control_rate_hz",
                "scheduled_publish_monotonic_seconds",
                "publish_monotonic_seconds",
                "ack_receipt_monotonic_seconds",
                "schedule_overrun_seconds",
            }
            if not isinstance(reset_step_timing, Mapping) or set(reset_step_timing) != timing_keys:
                raise ValueError("RESET step timing has an invalid exact schema")
            timing = _json_value(dict(reset_step_timing))
            scheduled = timing.get("scheduled_publish_monotonic_seconds")
            published = timing.get("publish_monotonic_seconds")
            received = timing.get("ack_receipt_monotonic_seconds")
            overrun = timing.get("schedule_overrun_seconds")
            if (
                timing.get("schema_version") != "tailrl_reset_step_timing_v1"
                or timing.get("target_control_rate_hz") != int(runtime.reset_config["control_rate_hz"])
                or any(
                    isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value)
                    for value in (scheduled, published, received, overrun)
                )
                or float(published) != env_ack["publish_monotonic_seconds"]
                or float(received) != env_ack["ack_receipt_monotonic_seconds"]
                or not math.isclose(
                    float(overrun),
                    max(0.0, float(published) - float(scheduled)),
                    rel_tol=0.0,
                    abs_tol=1e-12,
                )
            ):
                raise ValueError("RESET step timing disagrees with its env ACK/config")
            if runtime.step_timings:
                period = 1.0 / int(runtime.reset_config["control_rate_hz"])
                if float(published) < runtime.step_timings[-1]["publish_monotonic_seconds"] + period - 1e-9:
                    raise ValueError("RESET publication cadence contains a catch-up burst")
            conversion = {
                "schema_version": RESET_CONTROL_SCHEMA_VERSION,
                "training_eligible": False,
                "correction_exclusion_reason": "reset_control",
                "reset_transaction_id": transaction.reset_transaction_id,
                "attempt_number": transaction.attempt_number,
                "reset_config_id": transaction.reset_config_id,
                "reset_config_hash": transaction.reset_config_hash,
                "bridge_epoch": transaction.bridge_epoch,
                "reset_source_session": transaction.reset_source_session,
                "reset_source_sequence": ack["reset_source_sequence"],
                "bridge_command_sequence": ack["bridge_command_sequence"],
                "final": ack["final"],
                "reset_ack": env_ack,
                "reset_input_conversion": normalized_input_conversion,
                "reset_start_qpos": normalized_start_qpos,
                "reset_step_timing": timing,
            }
            command = self._machine.record_command(
                observation_timestamp=observation_timestamp,
                command_timestamp=command_timestamp,
                control_source=ControlSource.RESET,
                executed_action=normalized_action,
                action_conversion=conversion,
            )
            self._emit(
                "control_step",
                identity=runtime.identity,
                attempt_number=command.attempt_number,
                command_id=command.command_id,
                source=ControlSource.RESET,
                observation_timestamp=command.observation_timestamp,
                command_timestamp=command.command_timestamp,
                wall_timestamp=self._wall_clock(),
                raw_prediction=None,
                executed_command=normalized_action,
                action_conversion=conversion,
                chunk_metadata=None,
                observation_ref=dict(observation_ref),
                intervention_id=None,
                correction_valid=False,
                correction_exclusion_reason="reset_control",
                ever_intervened=False,
            )
            runtime.step_count += 1
            runtime.step_timings.append(timing)
            runtime.last_ack = ack
            runtime.last_env_ack = env_ack
            runtime.last_command_id = command.command_id
            runtime.final_seen = bool(ack["final"])
            return command

    def _validate_reset_ack(
        self,
        runtime: _ResetRuntime,
        value: Mapping[str, Any],
        *,
        action: Any,
        observation_timestamp: float,
        command_timestamp: float,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        transaction = runtime.transaction
        env_value = value
        env_keys = {
            "schema_version",
            "reset_source_session",
            "reset_transaction_id",
            "reset_source_sequence",
            "publish_monotonic_seconds",
            "ack_receipt_monotonic_seconds",
            "bridge",
        }
        if not isinstance(value, Mapping) or set(value) != env_keys:
            raise ValueError("RESET env ACK has an invalid exact schema")
        expected_source_sequence = runtime.step_count + 1
        if (
            value.get("schema_version") != "piper_env_reset_ack_v1"
            or value.get("reset_source_session") != transaction.reset_source_session
            or value.get("reset_transaction_id") != transaction.reset_transaction_id
            or value.get("reset_source_sequence") != expected_source_sequence
        ):
            raise ValueError("RESET env ACK identity/sequence does not match its transaction")
        published = value.get("publish_monotonic_seconds")
        received = value.get("ack_receipt_monotonic_seconds")
        if (
            isinstance(published, bool)
            or not isinstance(published, int | float)
            or not math.isfinite(published)
            or isinstance(received, bool)
            or not isinstance(received, int | float)
            or not math.isfinite(received)
            or isinstance(observation_timestamp, bool)
            or not isinstance(observation_timestamp, int | float)
            or not math.isfinite(observation_timestamp)
            or isinstance(command_timestamp, bool)
            or not isinstance(command_timestamp, int | float)
            or not math.isfinite(command_timestamp)
            or float(published) < float(observation_timestamp)
            or float(received) < float(published)
            or not math.isclose(float(command_timestamp), float(received), rel_tol=0.0, abs_tol=1e-12)
        ):
            raise ValueError("RESET observation/publication/env-ACK ordering is invalid")
        bridge_value = value.get("bridge")
        expected_keys = {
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
        if not isinstance(bridge_value, Mapping) or set(bridge_value) != expected_keys:
            raise ValueError("RESET ACK has an invalid exact schema")
        value = bridge_value
        expected_identity = {
            "schema_version": RESET_ACK_SCHEMA_VERSION,
            "reset_source_session": transaction.reset_source_session,
            "reset_transaction_id": transaction.reset_transaction_id,
            "attempt_number": transaction.attempt_number,
            "reset_config_id": transaction.reset_config_id,
            "reset_config_hash": transaction.reset_config_hash,
            "bridge_epoch": transaction.bridge_epoch,
        }
        if any(value.get(key) != expected for key, expected in expected_identity.items()):
            raise ValueError("RESET ACK identity/config/epoch does not match its transaction")
        source_sequence = value.get("reset_source_sequence")
        if (
            isinstance(source_sequence, bool)
            or not isinstance(source_sequence, int)
            or source_sequence != expected_source_sequence
        ):
            raise ValueError(f"RESET source sequence must be contiguous from one; expected {expected_source_sequence}")
        bridge_sequence = value.get("bridge_command_sequence")
        if isinstance(bridge_sequence, bool) or not isinstance(bridge_sequence, int) or bridge_sequence <= 0:
            raise ValueError("RESET bridge command sequence must be a positive integer")
        if runtime.last_ack is not None and bridge_sequence != runtime.last_ack["bridge_command_sequence"] + 1:
            raise ValueError("RESET bridge command sequence must advance exactly once per source token")
        if not isinstance(value.get("final"), bool):
            raise ValueError("RESET ACK final must be boolean")
        expected_steps = max(
            1,
            int(float(runtime.reset_config["move_time_seconds"]) * int(runtime.reset_config["control_rate_hz"])),
        )
        expected_final = expected_source_sequence == expected_steps
        if value.get("final") is not expected_final:
            raise ValueError("RESET ACK final flag does not match the hashed trajectory length")
        normalized_applied_action = _json_value(value.get("applied_action"))
        if normalized_applied_action != action:
            raise ValueError("RESET ACK applied_action differs from the recorded action")

        hardware = value.get("hardware_apply")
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
            raise ValueError("RESET hardware_apply has an invalid exact schema")
        if (
            hardware.get("source") != "reset"
            or hardware.get("bridge_session_id") != transaction.bridge_epoch
            or hardware.get("puppet_command_session_id") != f"tailrl_bridge_command:{transaction.bridge_epoch}"
            or hardware.get("bridge_command_sequence") != bridge_sequence
        ):
            raise ValueError("RESET hardware_apply source/session/sequence is inconsistent")
        boot_ids = hardware.get("driver_boot_ids")
        receipts = hardware.get("driver_ack_receipt_monotonic")
        if not isinstance(boot_ids, Mapping) or set(boot_ids) != {"left", "right"}:
            raise ValueError("RESET hardware_apply driver boot IDs are invalid")
        if not isinstance(receipts, Mapping) or set(receipts) != {"left", "right"}:
            raise ValueError("RESET hardware_apply driver ACK receipts are invalid")
        for boot_id in boot_ids.values():
            if (
                not isinstance(boot_id, str)
                or len(boot_id) != 32
                or any(character not in "0123456789abcdef" for character in boot_id)
            ):
                raise ValueError("RESET hardware_apply driver boot ID is invalid")
        normalized_receipts: dict[str, float] = {}
        for side, receipt in receipts.items():
            if isinstance(receipt, bool) or not isinstance(receipt, int | float) or not math.isfinite(receipt):
                raise ValueError("RESET hardware_apply driver receipt is invalid")
            normalized_receipts[side] = float(receipt)
        if min(normalized_receipts.values()) < float(published) or float(received) < max(normalized_receipts.values()):
            raise ValueError("RESET publication/driver/env ACK ordering is invalid")
        active_sides = hardware.get("active_master_sides")
        if (
            not isinstance(active_sides, list)
            or not active_sides
            or len(active_sides) != len(set(active_sides))
            or any(side not in {"left", "right"} for side in active_sides)
        ):
            raise ValueError("RESET hardware_apply active_master_sides are invalid")
        if runtime.last_ack is not None:
            previous_hardware = runtime.last_ack["hardware_apply"]
            if boot_ids != previous_hardware["driver_boot_ids"]:
                raise ValueError("Puppet driver boot identity changed during RESET")
            if active_sides != previous_hardware["active_master_sides"]:
                raise ValueError("RESET active-master sides changed during the transaction")
        if hardware.get("master_jointctrl_returned") is not True:
            raise ValueError("RESET hardware_apply must prove the active master JointCtrl returned")
        if hardware.get("ack_semantics") != POLICY_ACK_SEMANTICS:
            raise ValueError("RESET hardware_apply ack_semantics mismatch")
        normalized = _json_value(dict(value))
        normalized["applied_action"] = normalized_applied_action
        normalized["hardware_apply"]["driver_ack_receipt_monotonic"] = normalized_receipts
        normalized_env = _json_value(dict(env_value))
        normalized_env["publish_monotonic_seconds"] = float(published)
        normalized_env["ack_receipt_monotonic_seconds"] = float(received)
        normalized_env["bridge"] = normalized
        return normalized, normalized_env

    def complete_reset(
        self,
        transaction: ResetTransaction,
        *,
        final_source_sequence: int,
        final_bridge_command_sequence: int,
        final_action: Any,
        reset_config_hash: str,
        bridge_epoch: str,
        timestamp: float | None = None,
    ) -> ResetCompletion:
        """Seal RESET only against the exact final applied ACK."""

        when = self._clock() if timestamp is None else timestamp
        with self._lock:
            runtime = self._pending_reset
            if runtime is None or runtime.transaction != transaction:
                raise ValueError("RESET transaction is not pending")
            if runtime.completion is not None:
                raise RuntimeError("RESET transaction is already complete")
            ack = runtime.last_ack
            normalized_final_action = _json_value(final_action)
            if runtime.step_count < 1 or ack is None or not runtime.final_seen:
                raise RuntimeError("RESET completion requires at least one step and an exact final ACK")
            expected_steps = max(
                1,
                int(float(runtime.reset_config["move_time_seconds"]) * int(runtime.reset_config["control_rate_hz"])),
            )
            if runtime.step_count != expected_steps or final_source_sequence != expected_steps:
                raise ValueError("RESET completion step count does not match its hashed trajectory program")
            if not runtime.step_timings:  # pragma: no cover - guarded above
                raise RuntimeError("RESET completion has no timing evidence")
            first_timing = runtime.step_timings[0]
            last_timing = runtime.step_timings[-1]
            publish_span = float(last_timing["publish_monotonic_seconds"]) - float(
                first_timing["publish_monotonic_seconds"]
            )
            timing_summary = {
                "schema_version": "tailrl_reset_timing_summary_v1",
                "target_control_rate_hz": int(runtime.reset_config["control_rate_hz"]),
                "actual_duration_seconds": (
                    float(last_timing["ack_receipt_monotonic_seconds"])
                    - float(first_timing["publish_monotonic_seconds"])
                ),
                "effective_publish_hz": (
                    None if runtime.step_count <= 1 or publish_span <= 0 else (runtime.step_count - 1) / publish_span
                ),
                "schedule_overrun_count": sum(
                    float(item["schedule_overrun_seconds"]) > 1e-9 for item in runtime.step_timings
                ),
            }
            if (
                final_source_sequence != ack["reset_source_sequence"]
                or final_bridge_command_sequence != ack["bridge_command_sequence"]
                or normalized_final_action != ack["applied_action"]
                or normalized_final_action != reset_config_final_action(runtime.reset_config)
                or reset_config_hash != transaction.reset_config_hash
                or bridge_epoch != transaction.bridge_epoch
            ):
                raise ValueError("RESET completion does not match its final durable ACK/config/epoch")
            completion = self._machine.complete_reset(
                transaction,
                final_source_sequence=final_source_sequence,
                final_bridge_command_sequence=final_bridge_command_sequence,
                final_action=normalized_final_action,
                completed_at=when,
            )
            self._emit(
                "reset_completed",
                identity=runtime.identity,
                attempt_number=transaction.attempt_number,
                reset_transaction_id=transaction.reset_transaction_id,
                reset_config_id=transaction.reset_config_id,
                reset_config_hash=transaction.reset_config_hash,
                reset_config_hash_algorithm="sha256",
                bridge_epoch=transaction.bridge_epoch,
                reset_source_session=transaction.reset_source_session,
                reset_step_count=completion.step_count,
                first_command_id=transaction.first_command_id,
                final_command_id=completion.final_command_id,
                final_source_sequence=completion.final_source_sequence,
                final_bridge_command_sequence=completion.final_bridge_command_sequence,
                final_action=normalized_final_action,
                final_ack=runtime.last_env_ack,
                reset_timing_summary=timing_summary,
                training_eligible=False,
                monotonic_timestamp=completion.completed_at,
                wall_timestamp=self._wall_clock(),
            )
            runtime.completion = completion
            return completion

    def record_policy_resumed_after_reset(
        self,
        transaction: ResetTransaction,
        *,
        policy_token: Mapping[str, Any],
        policy_ack_metadata: Mapping[str, Any],
        seed_action: Any,
        pre_seed_qpos: Any,
        pre_seed_observation_ref: Mapping[str, Any],
        timestamp: float | None = None,
    ) -> PolicyResumeProof:
        """Persist the exact no-motion POLICY seed applied after RESET."""

        when = self._clock() if timestamp is None else timestamp
        with self._lock:
            runtime = self._pending_reset
            if runtime is None or runtime.transaction != transaction:
                raise ValueError("RESET transaction is not pending")
            if runtime.completion is None:
                raise RuntimeError("POLICY resume proof requires a completed RESET")
            if runtime.policy_resume_proof is not None or runtime.policy_resume_failure is not None:
                raise RuntimeError("the post-RESET POLICY resume is already terminal")
            normalized_seed, normalized_qpos, normalized_ref = self._validate_policy_resume_seed(
                runtime,
                seed_action=seed_action,
                pre_seed_qpos=pre_seed_qpos,
                pre_seed_observation_ref=pre_seed_observation_ref,
            )
            normalized_token, normalized_ack, bridge_sequence = self._validate_policy_resume_ack(
                runtime,
                policy_token=policy_token,
                policy_ack_metadata=policy_ack_metadata,
                expected_seed_action=normalized_seed,
            )
            proof = self._machine.record_policy_resumed_after_reset(
                transaction,
                policy_source_session=normalized_token["source_session"],
                policy_source_sequence=normalized_token["source_sequence"],
                publish_monotonic_seconds=normalized_token["publish_monotonic_seconds"],
                ack_receipt_monotonic_seconds=normalized_ack["ack_receipt_monotonic_seconds"],
                bridge_command_sequence=bridge_sequence,
                policy_apply_ack=normalized_ack,
                seed_action=normalized_seed,
                pre_seed_qpos=normalized_qpos,
                pre_seed_observation_ref=normalized_ref,
                recorded_at=when,
            )
            proof_payload = self._policy_resume_proof_payload(runtime, proof)
            self._emit(
                "policy_resumed_after_reset",
                identity=runtime.identity,
                attempt_number=transaction.attempt_number,
                reset_transaction_id=transaction.reset_transaction_id,
                reset_config_id=transaction.reset_config_id,
                reset_config_hash=transaction.reset_config_hash,
                reset_config_hash_algorithm="sha256",
                bridge_epoch=transaction.bridge_epoch,
                reset_source_session=transaction.reset_source_session,
                policy_resume_proof=proof_payload,
                training_eligible=False,
                monotonic_timestamp=proof.recorded_at,
                wall_timestamp=self._wall_clock(),
            )
            runtime.policy_resume_proof = proof
            return proof

    @staticmethod
    def _policy_resume_proof_payload(
        runtime: _ResetRuntime,
        proof: PolicyResumeProof,
    ) -> dict[str, Any]:
        transaction = runtime.transaction
        return {
            "schema_version": POLICY_RESUME_PROOF_SCHEMA_VERSION,
            "reset_transaction_id": transaction.reset_transaction_id,
            "attempt_number": transaction.attempt_number,
            "reset_config_id": transaction.reset_config_id,
            "reset_config_hash": transaction.reset_config_hash,
            "bridge_epoch": transaction.bridge_epoch,
            "policy_token": {
                "source_session": proof.policy_source_session,
                "source_sequence": proof.policy_source_sequence,
                "publish_monotonic_seconds": proof.publish_monotonic_seconds,
            },
            "policy_bridge_command_sequence": proof.bridge_command_sequence,
            "seed_action": list(proof.seed_action),
            "pre_seed_qpos": list(proof.pre_seed_qpos),
            "pre_seed_observation_ref": _json_value(proof.pre_seed_observation_ref),
            "policy_apply_ack": _json_value(proof.policy_apply_ack),
        }

    @staticmethod
    def _validate_policy_resume_seed(
        runtime: _ResetRuntime,
        *,
        seed_action: Any,
        pre_seed_qpos: Any,
        pre_seed_observation_ref: Mapping[str, Any],
    ) -> tuple[list[float], list[float], dict[str, Any]]:
        vectors: list[np.ndarray] = []
        for value, name in ((seed_action, "seed_action"), (pre_seed_qpos, "pre_seed_qpos")):
            try:
                vector = np.asarray(value, dtype=np.float64)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"POLICY resume {name} must be a finite 14-vector") from exc
            if vector.shape != (14,) or not np.isfinite(vector).all():
                raise ValueError(f"POLICY resume {name} must be a finite 14-vector")
            vectors.append(vector)
        expected_seed = vectors[1].copy()
        expected_seed[[6, 13]] = np.clip(expected_seed[[6, 13]], 0.0, 0.1)
        if not np.array_equal(vectors[0], expected_seed):
            raise ValueError("POLICY resume seed is not the deterministic gripper-clipped pre-seed qpos")
        required_ref = {
            "codec_version",
            "kind",
            "inference_index",
            "npz_path",
            "npz_sha256",
            "manifest_path",
            "manifest_sha256",
        }
        if not isinstance(pre_seed_observation_ref, Mapping) or set(pre_seed_observation_ref) != required_ref:
            raise ValueError("POLICY resume pre-seed observation reference has an invalid exact schema")
        reference = _json_value(dict(pre_seed_observation_ref))
        expected_kind = f"policy_resume_seed_{runtime.identity.episode_id}"
        if (
            reference.get("codec_version") != "tailrl_observation_npz_v1"
            or reference.get("kind") != expected_kind
            or reference.get("inference_index") != runtime.completion.final_command_id + 1  # type: ignore[union-attr]
        ):
            raise ValueError("POLICY resume pre-seed observation reference identity is invalid")
        return vectors[0].tolist(), vectors[1].tolist(), reference

    @staticmethod
    def _validate_policy_resume_ack(
        runtime: _ResetRuntime,
        *,
        policy_token: Mapping[str, Any],
        policy_ack_metadata: Mapping[str, Any],
        expected_seed_action: list[float],
    ) -> tuple[dict[str, Any], dict[str, Any], int]:
        if not isinstance(policy_token, Mapping) or set(policy_token) != {
            "source_session",
            "source_sequence",
            "publish_monotonic_seconds",
        }:
            raise ValueError("POLICY resume token has an invalid exact schema")
        token = _json_value(dict(policy_token))
        source_session = token.get("source_session")
        source_sequence = token.get("source_sequence")
        published = token.get("publish_monotonic_seconds")
        if (
            not isinstance(source_session, str)
            or not source_session.startswith(POLICY_SOURCE_PREFIX)
            or len(source_session) > 160
        ):
            raise ValueError("POLICY resume source session is invalid")
        if (
            isinstance(source_sequence, bool)
            or not isinstance(source_sequence, int)
            or not 1 <= source_sequence <= 2**32 - 1
        ):
            raise ValueError("POLICY resume source sequence is invalid")
        if isinstance(published, bool) or not isinstance(published, int | float) or not math.isfinite(published):
            raise ValueError("POLICY resume publish timestamp must be finite")
        published = float(published)
        if published < runtime.completion.completed_at:  # type: ignore[union-attr]
            raise ValueError("POLICY resume seed publication predates RESET completion")
        token["publish_monotonic_seconds"] = published

        ack_keys = {
            "schema_version",
            "source_session",
            "source_sequence",
            "publish_monotonic_seconds",
            "ack_receipt_monotonic_seconds",
            "ack_semantics",
            "bridge",
        }
        if not isinstance(policy_ack_metadata, Mapping) or set(policy_ack_metadata) != ack_keys:
            raise ValueError("POLICY resume apply ACK has an invalid exact schema")
        ack = _json_value(dict(policy_ack_metadata))
        if (
            ack.get("schema_version") != POLICY_ENV_ACK_SCHEMA_VERSION
            or ack.get("source_session") != source_session
            or ack.get("source_sequence") != source_sequence
            or ack.get("publish_monotonic_seconds") != published
            or ack.get("ack_semantics") != POLICY_ACK_SEMANTICS
        ):
            raise ValueError("POLICY resume apply ACK does not match its exact seed token")
        received = ack.get("ack_receipt_monotonic_seconds")
        if (
            isinstance(received, bool)
            or not isinstance(received, int | float)
            or not math.isfinite(received)
            or float(received) < published
        ):
            raise ValueError("POLICY resume ACK receipt timestamp is invalid")
        ack["ack_receipt_monotonic_seconds"] = float(received)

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
        transaction = runtime.transaction
        if not isinstance(bridge, Mapping) or set(bridge) != bridge_keys:
            raise ValueError("POLICY resume bridge ACK has an invalid exact schema")
        if (
            bridge.get("schema_version") != POLICY_BRIDGE_ACK_SCHEMA_VERSION
            or bridge.get("policy_source_session") != source_session
            or bridge.get("policy_source_sequence") != source_sequence
            or bridge.get("bridge_session_id") != transaction.bridge_epoch
            or bridge.get("puppet_command_session_id") != f"tailrl_bridge_command:{transaction.bridge_epoch}"
            or bridge.get("ack_semantics") != POLICY_ACK_SEMANTICS
        ):
            raise ValueError("POLICY resume bridge ACK token/session/semantics mismatch")
        applied_action = bridge.get("applied_action")
        if applied_action != expected_seed_action:
            raise ValueError("POLICY resume bridge ACK action does not match the exact no-motion seed")
        bridge_sequence = bridge.get("puppet_command_sequence")
        if (
            isinstance(bridge_sequence, bool)
            or not isinstance(bridge_sequence, int)
            or not 1 <= bridge_sequence <= 2**32 - 1
            or bridge_sequence <= runtime.completion.final_bridge_command_sequence  # type: ignore[union-attr]
        ):
            raise ValueError("POLICY resume bridge command sequence is invalid")
        boot_ids = bridge.get("driver_boot_ids")
        receipts = bridge.get("driver_ack_receipt_monotonic")
        if not isinstance(boot_ids, Mapping) or set(boot_ids) != {"left", "right"}:
            raise ValueError("POLICY resume driver boot IDs are invalid")
        if not isinstance(receipts, Mapping) or set(receipts) != {"left", "right"}:
            raise ValueError("POLICY resume driver ACK receipts are invalid")
        for boot_id in boot_ids.values():
            if (
                not isinstance(boot_id, str)
                or len(boot_id) != 32
                or any(character not in "0123456789abcdef" for character in boot_id)
            ):
                raise ValueError("POLICY resume driver boot ID is invalid")
        if runtime.last_ack is None or boot_ids != runtime.last_ack["hardware_apply"]["driver_boot_ids"]:
            raise ValueError("Puppet driver boot identity changed between RESET and POLICY resume")
        if bridge.get("active_master_sides") != runtime.last_ack["hardware_apply"]["active_master_sides"]:
            raise ValueError("active-master sides changed between RESET and POLICY resume")
        normalized_receipts: dict[str, float] = {}
        for side, receipt in receipts.items():
            if (
                isinstance(receipt, bool)
                or not isinstance(receipt, int | float)
                or not math.isfinite(receipt)
                or float(receipt) < published
            ):
                raise ValueError("POLICY resume driver ACK receipt is invalid")
            normalized_receipts[side] = float(receipt)
        if float(received) < max(normalized_receipts.values()):
            raise ValueError("POLICY resume env ACK receipt predates its driver ACK")
        active_sides = bridge.get("active_master_sides")
        if (
            not isinstance(active_sides, list)
            or not active_sides
            or len(active_sides) != len(set(active_sides))
            or any(side not in {"left", "right"} for side in active_sides)
            or bridge.get("master_jointctrl_returned") is not True
        ):
            raise ValueError("POLICY resume active-master write evidence is invalid")
        ack["bridge"]["driver_ack_receipt_monotonic"] = normalized_receipts
        return token, ack, bridge_sequence

    def fail_policy_resume_after_reset(
        self,
        transaction: ResetTransaction,
        *,
        error: str,
        stage: str = "policy_resume",
        timestamp: float | None = None,
    ) -> PolicyResumeFailure:
        """Consume a slot whose post-RESET activation failed at any stage."""

        when = self._clock() if timestamp is None else timestamp
        with self._lock:
            runtime = self._pending_reset
            if runtime is None or runtime.transaction != transaction:
                raise ValueError("RESET transaction is not pending")
            if runtime.completion is None:
                raise RuntimeError("POLICY resume failure requires a completed RESET")
            failure = self._machine.fail_policy_resume_after_reset(
                transaction,
                error=error,
                stage=stage,
                failed_at=when,
            )
            proof = runtime.policy_resume_proof
            if proof is None and self._machine.policy_resume_proof is not None:
                machine_proof = self._machine.policy_resume_proof
                if machine_proof.transaction == transaction:
                    proof = machine_proof
            self._emit(
                "policy_resume_failed_after_reset",
                identity=runtime.identity,
                attempt_number=transaction.attempt_number,
                reset_transaction_id=transaction.reset_transaction_id,
                reset_config_id=transaction.reset_config_id,
                reset_config_hash=transaction.reset_config_hash,
                reset_config_hash_algorithm="sha256",
                bridge_epoch=transaction.bridge_epoch,
                reset_source_session=transaction.reset_source_session,
                error=failure.error,
                failure_stage=failure.stage,
                policy_resume_proof_recorded=proof is not None,
                policy_resume_proof=(None if proof is None else self._policy_resume_proof_payload(runtime, proof)),
                training_eligible=False,
                monotonic_timestamp=failure.failed_at,
                wall_timestamp=self._wall_clock(),
            )
            runtime.policy_resume_failure = failure
            self._pending_reset = None
            self._pending_reservation = None
            return failure

    def fail_reset(
        self,
        transaction: ResetTransaction,
        *,
        error: str,
        timestamp: float | None = None,
    ) -> ResetFailure:
        """Terminate RESET and consume its slot without making it trainable."""

        when = self._clock() if timestamp is None else timestamp
        with self._lock:
            runtime = self._pending_reset
            if runtime is None or runtime.transaction != transaction:
                raise ValueError("RESET transaction is not pending")
            if runtime.completion is not None:
                raise RuntimeError("a completed RESET cannot be failed")
            ack = runtime.last_ack
            failure = self._machine.fail_reset(
                transaction,
                error=error,
                last_source_sequence=None if ack is None else ack["reset_source_sequence"],
                last_bridge_command_sequence=None if ack is None else ack["bridge_command_sequence"],
                failed_at=when,
            )
            self._emit(
                "reset_failed",
                identity=runtime.identity,
                attempt_number=transaction.attempt_number,
                reset_transaction_id=transaction.reset_transaction_id,
                reset_config_id=transaction.reset_config_id,
                reset_config_hash=transaction.reset_config_hash,
                reset_config_hash_algorithm="sha256",
                bridge_epoch=transaction.bridge_epoch,
                reset_source_session=transaction.reset_source_session,
                reset_step_count=failure.step_count,
                last_command_id=failure.last_command_id,
                last_source_sequence=failure.last_source_sequence,
                last_bridge_command_sequence=failure.last_bridge_command_sequence,
                last_ack=ack,
                error=failure.error,
                training_eligible=False,
                monotonic_timestamp=failure.failed_at,
                wall_timestamp=self._wall_clock(),
            )
            self._last_reset_failure = failure
            self._pending_reset = None
            self._pending_reservation = None
            return failure

    def begin_reserved_attempt(
        self,
        identity: AttemptIdentity,
        *,
        reset_confirmed: bool,
        confirmed_by: str | None = None,
        timestamp: float | None = None,
    ) -> int:
        """Activate a slot whose exact final RESET ACK is already durable."""

        when = self._clock() if timestamp is None else timestamp
        with self._lock:
            if self._pending_reservation != identity:
                raise ValueError("attempt identity is not the pending reservation")
            runtime = self._pending_reset
            if runtime is None or runtime.identity != identity or runtime.completion is None:
                raise RuntimeError("the reserved attempt has no completed RESET transaction")
            if runtime.policy_resume_proof is None:
                raise RuntimeError("the reserved attempt has no durable post-RESET POLICY resume proof")
            try:
                if reset_confirmed is not True:
                    raise ValueError("the reset configuration must be explicitly confirmed")
                generation = self._machine.start_reserved_attempt(
                    runtime.transaction.attempt_number,
                    timestamp=when,
                )
            except Exception as exc:
                self._emit(
                    "attempt_start_failed",
                    identity=identity,
                    attempt_number=runtime.transaction.attempt_number,
                    reset_transaction_id=runtime.transaction.reset_transaction_id,
                    error=str(exc),
                    monotonic_timestamp=when,
                    wall_timestamp=self._wall_clock(),
                )
                raise
            self._pending_reservation = None
            self._pending_reset = None
            self._current_identity = identity
            self._policy_observation_not_before = when
            attempt = self._machine.attempt_number
            self._identity_by_attempt[attempt] = identity
            self._reset_config_by_attempt[attempt] = identity.initial_config_id
            policy_resume_proof = self._policy_resume_proof_payload(runtime, runtime.policy_resume_proof)
            self._emit(
                "attempt_started",
                attempt_number=attempt,
                reset_config_id=identity.initial_config_id,
                initial_config_metadata=identity.initial_config_metadata,
                reset_transaction_id=runtime.transaction.reset_transaction_id,
                reset_config_hash=runtime.transaction.reset_config_hash,
                reset_config_hash_algorithm="sha256",
                bridge_epoch=runtime.transaction.bridge_epoch,
                reset_source_session=runtime.transaction.reset_source_session,
                reset_step_count=runtime.completion.step_count,
                reset_final_command_id=runtime.completion.final_command_id,
                reset_final_source_sequence=runtime.completion.final_source_sequence,
                reset_final_bridge_command_sequence=runtime.completion.final_bridge_command_sequence,
                policy_resume_proof=policy_resume_proof,
                reset_confirmed=True,
                reset_confirmed_by=confirmed_by,
                monotonic_timestamp=when,
                wall_timestamp=self._wall_clock(),
                policy_generation_token=generation,
            )
            return attempt

    def request_takeover(
        self,
        *,
        timestamp: float | None = None,
        boundary_observation_provider: Callable[[], Mapping[str, Any]] | None = None,
    ) -> StateChangeRequest:
        """Request HUMAN control after freezing the autonomous scene.

        When supplied, ``boundary_observation_provider`` is called after the
        local state transition has been validated but before the hardware
        adapter receives the request. This prevents teach entry or puppet
        alignment from contaminating the autonomous boundary image.
        """

        return self._request_control(
            ControlState.HUMAN,
            timestamp=timestamp,
            reason="operator_takeover",
            boundary_observation_provider=boundary_observation_provider,
        )

    def request_policy_return(self, *, timestamp: float | None = None) -> StateChangeRequest:
        return self._request_control(ControlState.POLICY, timestamp=timestamp, reason="operator_policy_return")

    def _request_control(
        self,
        target: ControlState,
        *,
        timestamp: float | None,
        reason: str,
        boundary_observation_provider: Callable[[], Mapping[str, Any]] | None = None,
    ) -> StateChangeRequest:
        when = self._clock() if timestamp is None else timestamp
        with self._lock:
            request = self._machine.request_toggle(timestamp=when, reason=reason)
            if request is None:
                raise RuntimeError("control request was ignored by key/button debounce")
            if request.target_state is not target:  # pragma: no cover - state-machine invariant
                self._machine.cancel_state_change()
                raise RuntimeError(
                    f"current control state toggles to {request.target_state.value}, not requested {target.value}"
                )
            boundary_observation_ref = None
            executes_transition = bool(getattr(self._controller, "executes_transition_commands", False))
            if target is ControlState.HUMAN and executes_transition and boundary_observation_provider is None:
                self._machine.cancel_state_change()
                raise ValueError("an externally executed HUMAN transition requires a request-time boundary artifact")
            if target is ControlState.HUMAN and boundary_observation_provider is not None:
                try:
                    boundary_observation_ref = self._validate_boundary_observation_ref(
                        boundary_observation_provider(),
                        expected_inference_index=request.requested_command_seq,
                    )
                except Exception:
                    self._machine.cancel_state_change()
                    raise
            try:
                self._controller.request_state_change(request)
            except Exception as exc:
                self._machine.cancel_state_change()
                self._emit(
                    "control_request_rejected",
                    request=request,
                    error=str(exc),
                    monotonic_timestamp=self._clock(),
                    wall_timestamp=self._wall_clock(),
                )
                raise
            # A controller-accepted transition is a physical command
            # boundary.  Invalidate the old policy chunk immediately instead
            # of allowing it to execute while the hardware waits for standby,
            # teach mode, or a return-to-policy lock.
            self._close_active_policy_decision(reason=f"control_requested:{request.target_state.value}")
            generation = self._broker.cancel_pending()
            self._control_generation_by_request[request.request_id] = generation
            if boundary_observation_ref is not None:
                self._boundary_observation_by_request[request.request_id] = boundary_observation_ref
            self._emit(
                "control_requested",
                request=request,
                broker_generation=generation,
                autonomous_boundary_observation_ref=boundary_observation_ref,
                monotonic_timestamp=when,
                wall_timestamp=self._wall_clock(),
            )
            return request

    def poll_controller(
        self,
        *,
        boundary_observation_provider: Callable[[], Mapping[str, Any]] | None = None,
    ) -> ControllerConfirmation | None:
        """Apply at most one adapter acknowledgement at a control boundary.

        The first effective HUMAN transition must synchronously freeze the
        observation *before* the state change becomes effective.  A provider
        is used instead of a previously cached GUI frame so the evidence is
        sampled at the same command boundary as the controller ACK.
        """

        # TRANSITION writes and the READY/commit handshake share a transport
        # but have different durability obligations.  Persist all commands
        # already received before asking the adapter whether it is ready to
        # commit, so a fast transition can never make HUMAN effective before
        # its first real hardware ACK has sealed the autonomous boundary.
        with self._lock:
            pending = self._machine.pending_request
            drains_external_transition = (
                pending is not None
                and pending.target_state is ControlState.HUMAN
                and bool(getattr(self._controller, "executes_transition_commands", False))
            )
        if drains_external_transition:
            self.drain_transition_hardware_audit()

        confirmation = self._controller.poll_confirmation()
        if confirmation is None:
            return None
        with self._lock:
            pending = self._machine.pending_request
            if pending is None:
                raise RuntimeError("controller acknowledged a request when none is pending")
            if confirmation.target_state is not pending.target_state:
                raise ValueError(
                    f"controller confirmed {confirmation.target_state.value}, "
                    f"but request {pending.request_id} targets {pending.target_state.value}"
                )
            if confirmation.request_id != pending.request_id:
                raise ValueError(
                    f"controller confirmed request {confirmation.request_id}, "
                    f"but pending request is {pending.request_id}"
                )
            boundary_observation_ref = self._boundary_observation_by_request.get(confirmation.request_id)
            if (
                confirmation.target_state is ControlState.HUMAN
                and pending.attempt_number not in self._autonomous_boundary_by_attempt
            ):
                if bool(getattr(self._controller, "executes_transition_commands", False)):
                    raise RuntimeError(
                        "HUMAN commit cannot become effective before a durable TRANSITION command seals the boundary"
                    )
                if boundary_observation_ref is None and boundary_observation_provider is None:
                    raise ValueError(
                        "the first effective HUMAN transition requires an exact autonomous "
                        "boundary observation provider"
                    )
                if boundary_observation_ref is None:
                    boundary_observation_ref = self._validate_boundary_observation_ref(
                        boundary_observation_provider(),
                        expected_inference_index=confirmation.effective_command_seq,
                    )
                else:
                    boundary_observation_ref = self._validate_boundary_observation_ref(
                        boundary_observation_ref,
                        expected_inference_index=confirmation.effective_command_seq,
                    )
            # The request boundary already invalidated the old chunk.  On
            # return to POLICY, InterventionStateMachine additionally enforces
            # a post-boundary observation before a new inference is installed.
            generation = self._control_generation_by_request.get(confirmation.request_id)
            if generation is None:  # pragma: no cover - internal request invariant
                raise RuntimeError(f"controller request {confirmation.request_id} has no broker generation")
            # The boundary artifact above is already durable, but HUMAN is not
            # locally effective until the bridge proves that its first command
            # reached hardware.  A failed/timeout commit therefore cannot emit
            # a misleading control_effective event.
            applied_confirmation = self._controller.confirmation_applied(confirmation)
            if not isinstance(applied_confirmation, ControllerConfirmation):
                raise TypeError("controller confirmation_applied must return the actual hardware confirmation")
            if (
                applied_confirmation.request_id != confirmation.request_id
                or applied_confirmation.target_state is not confirmation.target_state
                or applied_confirmation.effective_command_seq != confirmation.effective_command_seq
                or applied_confirmation.effective_at < confirmation.effective_at
            ):
                raise ValueError("applied controller confirmation changed identity/boundary or moved backwards")
            confirmation = applied_confirmation
            if confirmation.target_state is ControlState.HUMAN and bool(
                getattr(self._controller, "executes_transition_commands", False)
            ):
                watermark = confirmation.transition_watermark
                if isinstance(watermark, bool) or not isinstance(watermark, int) or watermark <= 0:
                    raise ValueError("HUMAN commit omitted its positive TRANSITION audit watermark")
                self.drain_transition_hardware_audit(required_through=watermark)
                confirmation = ControllerConfirmation(
                    request_id=confirmation.request_id,
                    target_state=confirmation.target_state,
                    effective_at=confirmation.effective_at,
                    effective_command_seq=self._machine.next_command_id,
                    transition_watermark=watermark,
                    hardware_commit_proof=confirmation.hardware_commit_proof,
                )
                transaction = self._machine.reset_transaction
                resume_proof = self._machine.policy_resume_proof
                if transaction is not None and resume_proof is not None:
                    normalized_commit_proof = _validated_v5_human_commit_proof(
                        confirmation.hardware_commit_proof,
                        request=pending,
                        confirmation=confirmation,
                        transaction=transaction,
                        resume_proof=resume_proof,
                    )
                    confirmation = ControllerConfirmation(
                        request_id=confirmation.request_id,
                        target_state=confirmation.target_state,
                        effective_at=confirmation.effective_at,
                        effective_command_seq=confirmation.effective_command_seq,
                        transition_watermark=confirmation.transition_watermark,
                        hardware_commit_proof=normalized_commit_proof,
                    )
            change = self._machine.confirm_state_change(
                confirmation.request_id,
                effective_at=confirmation.effective_at,
                effective_command_seq=confirmation.effective_command_seq,
            )
            if confirmation.target_state is ControlState.POLICY:
                self._policy_observation_not_before = confirmation.effective_at
            elif confirmation.target_state is ControlState.HUMAN:
                self._policy_observation_not_before = None
                self._seal_autonomous_boundary_if_needed(boundary_observation_ref)
            self._emit(
                "control_effective",
                change=change,
                broker_generation=generation,
                autonomous_boundary_observation_ref=boundary_observation_ref,
                transition_watermark=confirmation.transition_watermark,
                hardware_commit_proof=confirmation.hardware_commit_proof,
                monotonic_timestamp=confirmation.effective_at,
                wall_timestamp=self._wall_clock(),
            )
            self._control_generation_by_request.pop(confirmation.request_id, None)
            self._boundary_observation_by_request.pop(confirmation.request_id, None)
            return confirmation

    def _validate_boundary_observation_ref(
        self,
        observation_ref: Mapping[str, Any],
        *,
        expected_inference_index: int | None = None,
    ) -> dict[str, Any]:
        if not isinstance(observation_ref, Mapping):
            raise TypeError("autonomous boundary observation reference must be a mapping")
        required = (
            "codec_version",
            "kind",
            "inference_index",
            "npz_path",
            "npz_sha256",
            "manifest_path",
            "manifest_sha256",
        )
        for key in required:
            if key not in observation_ref:
                raise ValueError(f"autonomous boundary observation reference is missing {key!r}")
        identity = self._current_identity
        if identity is None:
            raise RuntimeError("autonomous boundary observation requires an active attempt identity")
        expected_kind = f"autonomous_boundary_{identity.episode_id}"
        if observation_ref.get("kind") != expected_kind:
            raise ValueError(f"autonomous boundary observation artifact kind must be {expected_kind!r}")
        inference_index = observation_ref.get("inference_index")
        if isinstance(inference_index, bool) or not isinstance(inference_index, int) or inference_index < 0:
            raise ValueError("autonomous boundary observation inference_index must be a non-negative integer")
        if expected_inference_index is not None and inference_index != expected_inference_index:
            raise ValueError(
                "autonomous boundary observation inference_index must equal the effective "
                f"command boundary {expected_inference_index}, got {inference_index}"
            )
        return dict(observation_ref)

    def _seal_autonomous_boundary_if_needed(
        self,
        observation_ref: Mapping[str, Any] | None,
        *,
        first_transition_command: Mapping[str, Any] | None = None,
    ) -> None:
        boundary = self._machine.autonomous_boundary
        if boundary is None:
            raise RuntimeError("effective HUMAN control did not seal an autonomous boundary")
        attempt = boundary.attempt_number
        if attempt in self._autonomous_boundary_by_attempt:
            return
        if observation_ref is None:
            raise ValueError("a scorable autonomous boundary requires an exact observation artifact")
        verified_ref = self._validate_boundary_observation_ref(
            observation_ref,
            expected_inference_index=boundary.command_seq,
        )
        self._emit(
            "autonomous_boundary_sealed",
            attempt_number=attempt,
            boundary=boundary,
            reset_config_id=self._reset_config_by_attempt[attempt],
            autonomous_boundary_observation_ref=verified_ref,
            first_transition_command=(None if first_transition_command is None else dict(first_transition_command)),
            annotation_status="pending",
            wall_timestamp=self._wall_clock(),
        )
        self._autonomous_boundary_by_attempt[attempt] = boundary
        self._autonomous_boundary_observation_by_attempt[attempt] = verified_ref

    def accept_policy_observation(self, observation_timestamp: float) -> None:
        """Validate the first observation after a POLICY boundary as fresh."""

        if isinstance(observation_timestamp, bool) or not isinstance(observation_timestamp, int | float):
            raise TypeError("observation_timestamp must be a finite number")
        timestamp = float(observation_timestamp)
        if not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError("observation_timestamp must be finite and non-negative")
        with self._lock:
            boundary = self._policy_observation_not_before
            if boundary is not None and timestamp < boundary:
                raise ValueError("policy observation predates the latest POLICY boundary; acquire a fresh observation")
            if boundary is not None:
                self._policy_observation_not_before = None
                self._emit(
                    "fresh_policy_observation",
                    attempt_number=self._machine.attempt_number,
                    observation_timestamp=timestamp,
                    policy_boundary_timestamp=boundary,
                    wall_timestamp=self._wall_clock(),
                )

    def actual_control_source(self) -> ControlSource:
        """Return the confirmed source still issuing commands during a transition."""

        with self._lock:
            if self._machine.state is ControlState.TRANSITION and bool(
                getattr(self._controller, "executes_transition_commands", False)
            ):
                return ControlSource.TRANSITION
            state = (
                self._machine.stable_state if self._machine.state is ControlState.TRANSITION else self._machine.state
            )
            if state not in (ControlState.POLICY, ControlState.HUMAN, ControlState.RESET):
                raise RuntimeError(f"state {state.value} cannot emit a control command")
            return ControlSource(state.value)

    def read_human_command(self, observation: Mapping[str, Any]) -> ControllerCommand:
        with self._lock:
            if self.actual_control_source() is not ControlSource.HUMAN:
                raise RuntimeError("human commands are only valid while HUMAN control is effective")
        return self._controller.read_human_command(observation)

    def read_transition_command(self, observation: Mapping[str, Any]) -> ControllerCommand:
        with self._lock:
            if self._machine.state is not ControlState.TRANSITION:
                raise RuntimeError("transition commands require a pending control transition")
            pending = self._machine.pending_request
            if pending is None or pending.target_state is not ControlState.HUMAN:
                raise RuntimeError("only POLICY-to-HUMAN transition commands are supported")
            if not bool(getattr(self._controller, "executes_transition_commands", False)):
                raise ControllerUnavailableError("controller does not execute transition commands")
        return self._controller.read_transition_command(observation)

    def drain_transition_hardware_audit(self, *, required_through: int | None = None) -> int:
        """Persist every 100 Hz transition ACK while training samples remain 30 Hz."""

        with self._lock:
            pending = self._machine.pending_request
            if pending is None or pending.target_state is not ControlState.HUMAN:
                if required_through is None:
                    return self._last_transition_hardware_sequence
                raise RuntimeError("TRANSITION audit watermark has no pending HUMAN request")
            pending_boundary_seal = self._pending_transition_boundary_seal
            if pending_boundary_seal is not None:
                frozen_ref, first_transition_command = pending_boundary_seal
                self._seal_autonomous_boundary_if_needed(
                    frozen_ref,
                    first_transition_command=first_transition_command,
                )
                self._pending_transition_boundary_seal = None
            self._pending_transition_hardware_commands.extend(self._controller.drain_transition_hardware_commands())
            while self._pending_transition_hardware_commands:
                command = self._pending_transition_hardware_commands[0]
                conversion = command.conversion
                if not isinstance(conversion, Mapping):
                    raise ValueError("TRANSITION hardware audit omitted conversion metadata")
                sequence = conversion.get("transition_sequence")
                if (
                    isinstance(sequence, bool)
                    or not isinstance(sequence, int)
                    or sequence != self._last_transition_hardware_sequence + 1
                ):
                    raise ValueError("TRANSITION hardware audit sequence is not contiguous")
                if (
                    conversion.get("request_id") != pending.request_id
                    or conversion.get("attempt_number") != pending.attempt_number
                    or conversion.get("requested_command_seq") != pending.requested_command_seq
                    or conversion.get("training_eligible") is not False
                    or conversion.get("correction_exclusion_reason") != "transition_control"
                    or not isinstance(conversion.get("hardware_apply"), Mapping)
                ):
                    raise ValueError("TRANSITION hardware audit does not match its pending HUMAN request")
                observation_timestamp = conversion.get("observation_timestamp")
                command_id = conversion.get("transition_command_id")
                hardware_apply = conversion["hardware_apply"]
                bridge_command_sequence = hardware_apply.get("bridge_command_sequence")
                if (
                    isinstance(observation_timestamp, bool)
                    or not isinstance(observation_timestamp, int | float)
                    or not math.isfinite(observation_timestamp)
                    or float(observation_timestamp) > command.command_timestamp
                    or not isinstance(command_id, str)
                    or not command_id
                    or isinstance(bridge_command_sequence, bool)
                    or not isinstance(bridge_command_sequence, int)
                    or bridge_command_sequence <= self._last_transition_bridge_command_sequence
                ):
                    raise ValueError("TRANSITION hardware audit has invalid command identity/timestamps")
                first_transition = self._machine.autonomous_boundary is None
                if first_transition:
                    frozen_ref = self._boundary_observation_by_request.get(pending.request_id)
                    if frozen_ref is None:
                        raise ValueError("first TRANSITION hardware command has no request-time boundary artifact")
                    self._validate_boundary_observation_ref(
                        frozen_ref,
                        expected_inference_index=pending.requested_command_seq,
                    )
                    self._machine.record_transition_hardware_boundary(
                        request_id=pending.request_id,
                        observation_timestamp=float(observation_timestamp),
                        command_timestamp=command.command_timestamp,
                        hardware_command_id=command_id,
                    )
                boundary_needs_seal = pending.attempt_number not in self._autonomous_boundary_by_attempt
                self._emit(
                    "transition_hardware_command",
                    attempt_number=pending.attempt_number,
                    request_id=pending.request_id,
                    intervention_id=pending.intervention_id,
                    requested_command_seq=pending.requested_command_seq,
                    transition_sequence=sequence,
                    command_id=command_id,
                    observation_timestamp=float(observation_timestamp),
                    command_timestamp=command.command_timestamp,
                    control_source=ControlSource.TRANSITION,
                    ever_intervened=self._machine.ever_intervened,
                    executed_command=command.action,
                    action_conversion=dict(conversion),
                    wall_timestamp=self._wall_clock(),
                )
                self._last_transition_hardware_sequence = sequence
                self._last_transition_bridge_command_sequence = bridge_command_sequence
                self._transition_audit_requests.add(pending.request_id)
                self._pending_transition_hardware_commands.popleft()
                if boundary_needs_seal:
                    boundary = self._machine.autonomous_boundary
                    if boundary is None:  # pragma: no cover - state-machine invariant
                        raise RuntimeError("first TRANSITION hardware command did not seal a boundary")
                    if boundary.hardware_command_id != command_id:
                        raise RuntimeError("durable TRANSITION boundary does not match its first hardware command")
                    frozen_ref = self._boundary_observation_by_request.get(boundary.request_id)
                    first_transition_command = {
                        "command_id": command_id,
                        "observation_timestamp": float(observation_timestamp),
                        "command_timestamp": command.command_timestamp,
                        "intervention_id": pending.intervention_id,
                        "transition_sequence": sequence,
                        "action_conversion": dict(conversion),
                    }
                    if frozen_ref is None:  # pragma: no cover - checked above
                        raise RuntimeError("first TRANSITION command lost its frozen boundary artifact")
                    self._pending_transition_boundary_seal = (dict(frozen_ref), first_transition_command)
                    self._seal_autonomous_boundary_if_needed(
                        frozen_ref,
                        first_transition_command=first_transition_command,
                    )
                    self._pending_transition_boundary_seal = None
            if required_through is not None and self._last_transition_hardware_sequence != required_through:
                raise RuntimeError(
                    "TRANSITION hardware audit has not durably reached the HUMAN commit watermark "
                    f"{required_through} (persisted {self._last_transition_hardware_sequence})"
                )
            return self._last_transition_hardware_sequence

    def seal_transition_audit_hold(
        self,
        *,
        final_transition_sequence: int,
        hold_ack: Mapping[str, Any],
    ) -> None:
        """Persist the terminal barrier for a transition stopped before HUMAN."""

        with self._lock:
            pending = self._machine.pending_request
            if pending is None or pending.target_state is not ControlState.HUMAN:
                raise RuntimeError("TRANSITION hold seal requires a pending HUMAN request")
            if (
                isinstance(final_transition_sequence, bool)
                or not isinstance(final_transition_sequence, int)
                or final_transition_sequence < 0
                or final_transition_sequence != self._last_transition_hardware_sequence
            ):
                raise ValueError("TRANSITION hold seal does not match the durable audit tail")
            if not isinstance(hold_ack, Mapping):
                raise TypeError("TRANSITION hold seal requires the bridge hold_ack payload")
            transaction = self._machine.reset_transaction
            completion = self._machine.reset_completion
            resume_proof = self._machine.policy_resume_proof
            if transaction is None or completion is None or resume_proof is None:
                raise RuntimeError("TRANSITION hold seal requires the active attempt's RESET/ resume proof")
            exact_keys = {
                "protocol_version",
                "message_type",
                "phase",
                "fault",
                "reason",
                "ack_timestamp",
                "bridge_session_id",
                "puppet_command_session_id",
                "last_transition_sequence",
                "last_bridge_command_sequence",
                "last_reset_source_sequence",
                "last_reset_bridge_command_sequence",
                "hardware_fail_closed",
                "ack_semantics",
                "active_sides",
                "request_id",
                "attempt_number",
                "target_state",
                "requested_command_seq",
                "intervention_id",
            }
            if set(hold_ack) != exact_keys:
                raise ValueError("TRANSITION hold ACK has an invalid exact v5 schema")
            resume_ack = resume_proof.policy_apply_ack
            expected_active_sides = resume_ack["bridge"]["active_master_sides"]
            expected = {
                "protocol_version": "tailrl_piper_bridge_v5",
                "message_type": "hold_ack",
                "phase": "fault",
                "request_id": pending.request_id,
                "attempt_number": pending.attempt_number,
                "target_state": ControlState.HUMAN.value,
                "requested_command_seq": pending.requested_command_seq,
                "intervention_id": pending.intervention_id,
                "bridge_session_id": transaction.bridge_epoch,
                "puppet_command_session_id": (f"tailrl_bridge_command:{transaction.bridge_epoch}"),
                "last_transition_sequence": final_transition_sequence,
                "last_reset_source_sequence": completion.final_source_sequence,
                "last_reset_bridge_command_sequence": completion.final_bridge_command_sequence,
                "hardware_fail_closed": True,
                "ack_semantics": "hardware_fail_closed_returned_without_exception",
                "active_sides": expected_active_sides,
            }
            if any(hold_ack.get(key) != value for key, value in expected.items()):
                raise ValueError("TRANSITION hold ACK does not match the pending request/audit watermark")
            acknowledged_at = hold_ack.get("ack_timestamp")
            bridge_command_sequence = hold_ack.get("last_bridge_command_sequence")
            if (
                isinstance(acknowledged_at, bool)
                or not isinstance(acknowledged_at, int | float)
                or not math.isfinite(acknowledged_at)
                or isinstance(bridge_command_sequence, bool)
                or not isinstance(bridge_command_sequence, int)
                or bridge_command_sequence < self._last_transition_bridge_command_sequence
                or (
                    pending.request_id in self._transition_audit_requests
                    and bridge_command_sequence != self._last_transition_bridge_command_sequence
                )
            ):
                raise ValueError("TRANSITION hold ACK timestamp/bridge watermark is invalid")
            seal_key = (pending.request_id, final_transition_sequence)
            if seal_key in self._transition_hold_seals:
                return
            self._emit(
                "transition_audit_sealed",
                attempt_number=pending.attempt_number,
                request_id=pending.request_id,
                intervention_id=pending.intervention_id,
                requested_command_seq=pending.requested_command_seq,
                final_transition_sequence=final_transition_sequence,
                terminal_phase="fault",
                hold_ack=dict(hold_ack),
                monotonic_timestamp=float(acknowledged_at),
                wall_timestamp=self._wall_clock(),
            )
            self._transition_hold_seals.add(seal_key)

    def _validate_tailrl_response(self, tailrl: Mapping[str, Any]) -> tuple[str, int]:
        if not isinstance(tailrl, Mapping):
            raise TypeError("policy response tailrl metadata must be a mapping")
        for key in ("decision_id", "policy_version", "backend", "flow_sde_trace"):
            if key not in tailrl:
                raise ValueError(f"policy response tailrl metadata is missing {key!r}")
        decision_id = tailrl["decision_id"]
        if not isinstance(decision_id, str) or not decision_id.strip():
            raise ValueError("tailrl decision_id must be a non-empty string")
        if tailrl["policy_version"] != self._ledger.policy_version:
            raise ValueError(
                f"policy response version {tailrl['policy_version']!r} does not match "
                f"locked round policy {self._ledger.policy_version!r}"
            )
        if tailrl["backend"] != "flow_sde":
            raise ValueError("TailRL collection requires backend='flow_sde'")
        response_to_protocol = {
            "backend": "tailrl_backend",
            "policy_version": "policy_version",
            "preprocessing_version": "preprocessing_version",
            "action_normalization_id": "action_normalization_id",
            "sampler_version": "sampler_version",
        }
        for response_key, protocol_key in response_to_protocol.items():
            expected = self._protocol_metadata.get(protocol_key)
            if expected is None:
                continue
            if tailrl.get(response_key) != expected:
                raise ValueError(
                    f"tailrl response {response_key} {tailrl.get(response_key)!r} does not match "
                    f"locked server metadata {expected!r}"
                )
        if not isinstance(tailrl["flow_sde_trace"], Mapping):
            raise TypeError("tailrl flow_sde_trace must be a mapping")
        expected_maximum_shape = [
            self._protocol_metadata["tailrl_max_executed_action_horizon"],
            self._protocol_metadata["tailrl_robot_action_dim"],
        ]
        maximum_shape = tailrl.get("maximum_executed_action_shape")
        if maximum_shape != expected_maximum_shape:
            raise ValueError(
                "tailrl maximum_executed_action_shape must match the locked server layout "
                f"{expected_maximum_shape}, got {maximum_shape!r}"
            )
        expected_network_shape = [
            self._protocol_metadata["tailrl_network_action_horizon"],
            self._protocol_metadata["tailrl_network_action_dim"],
        ]
        if tailrl.get("network_action_shape") != expected_network_shape:
            raise ValueError(
                "tailrl network_action_shape must match the locked server layout "
                f"{expected_network_shape}, got {tailrl.get('network_action_shape')!r}"
            )
        return decision_id.strip(), maximum_shape[0]

    @staticmethod
    def _broker_coordinates(chunk_metadata: Mapping[str, Any]) -> tuple[int, int, int]:
        if not isinstance(chunk_metadata, Mapping):
            raise TypeError("action_chunk_broker metadata must be a mapping")
        values = []
        for key in ("chunk_id", "chunk_index", "generation"):
            value = chunk_metadata.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"action_chunk_broker {key} must be a non-negative integer")
            values.append(value)
        return values[0], values[1], values[2]

    def record_policy_decision(
        self,
        tailrl: Mapping[str, Any],
        *,
        observation_ref: Mapping[str, Any],
        chunk_metadata: Mapping[str, Any],
    ) -> str:
        """Persist one full Flow-SDE trace for chunk index zero only."""

        with self._lock:
            if self.actual_control_source() is not ControlSource.POLICY:
                raise RuntimeError("policy decisions require effective POLICY control")
            decision_id, maximum_steps = self._validate_tailrl_response(tailrl)
            chunk_id, chunk_index, generation = self._broker_coordinates(chunk_metadata)
            if chunk_index != 0:
                raise ValueError("a policy_decision event can only be recorded for chunk_index=0")
            if not isinstance(observation_ref, Mapping):
                raise TypeError("policy_decision requires a lossless observation reference")
            for key in (
                "codec_version",
                "kind",
                "inference_index",
                "npz_path",
                "npz_sha256",
                "manifest_path",
                "manifest_sha256",
            ):
                if key not in observation_ref:
                    raise ValueError(f"lossless observation reference is missing {key!r}")
            if observation_ref.get("kind") != "policy_inference":
                raise ValueError("policy_decision requires a policy_inference observation artifact")
            if decision_id in self._policy_decisions:
                raise ValueError(f"duplicate policy decision_id {decision_id!r}")
            if self._active_decision_id is not None:
                self._close_active_policy_decision(reason="superseded_by_new_decision")
            state = _PolicyDecisionState(
                decision_id=decision_id,
                policy_version=self._ledger.policy_version,
                chunk_id=chunk_id,
                generation=generation,
                maximum_executed_steps=maximum_steps,
                observation_ref=dict(observation_ref),
            )
            self._policy_decisions[decision_id] = state
            self._active_decision_id = decision_id
            self._emit(
                "policy_decision",
                decision_id=decision_id,
                tailrl=dict(tailrl),
                observation_ref=dict(observation_ref),
                policy_chunk_id=chunk_id,
                policy_chunk_generation=generation,
                maximum_executed_steps=maximum_steps,
                action_layout=dict(self._action_layout),
                wall_timestamp=self._wall_clock(),
            )
            return decision_id

    def validate_policy_step(
        self,
        tailrl: Mapping[str, Any],
        *,
        chunk_metadata: Mapping[str, Any],
        observation_ref: Mapping[str, Any],
    ) -> str:
        """Validate repeated lightweight chunk metadata without re-emitting the trace."""

        with self._lock:
            decision_id, _ = self._validate_tailrl_response(tailrl)
            chunk_id, chunk_index, generation = self._broker_coordinates(chunk_metadata)
            state = self._policy_decisions.get(decision_id)
            if state is None:
                raise RuntimeError(f"policy decision {decision_id!r} has no policy_decision event")
            if state.closed:
                raise RuntimeError(f"policy decision {decision_id!r} is already closed")
            if (chunk_id, generation) != (state.chunk_id, state.generation):
                raise ValueError("policy decision broker chunk identity changed within one decision")
            if dict(observation_ref) != state.observation_ref:
                raise ValueError("policy decision observation reference changed within one action chunk")
            if chunk_index != state.executed_prefix_length:
                raise ValueError(
                    f"policy chunk index {chunk_index} is not the next executable prefix index "
                    f"{state.executed_prefix_length}"
                )
            return decision_id

    def cancel_active_policy_decision(self, *, reason: str) -> None:
        with self._lock:
            self._close_active_policy_decision(reason=reason)

    def _close_active_policy_decision(self, *, reason: str) -> None:
        decision_id = self._active_decision_id
        if decision_id is None:
            return
        state = self._policy_decisions[decision_id]
        if state.closed:
            self._active_decision_id = None
            return
        state.closed = True
        self._active_decision_id = None
        self._emit(
            "policy_decision_cancelled",
            decision_id=decision_id,
            reason=reason,
            executed_prefix_length=state.executed_prefix_length,
            maximum_executed_steps=state.maximum_executed_steps,
            fully_cancelled=state.executed_prefix_length == 0,
            wall_timestamp=self._wall_clock(),
        )

    def record_policy_protocol_failure(
        self,
        error: str,
        *,
        chunk_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        with self._lock:
            active = None if self._active_decision_id is None else self._policy_decisions[self._active_decision_id]
            executed_prefix_length = 0 if active is None else active.executed_prefix_length
            self._emit(
                "policy_protocol_failure",
                error=str(error),
                chunk_metadata=None if chunk_metadata is None else dict(chunk_metadata),
                decision_id=None if active is None else active.decision_id,
                executed_prefix_length=executed_prefix_length,
                fully_cancelled=executed_prefix_length == 0,
                wall_timestamp=self._wall_clock(),
            )

    def record_collection_failure(self, error: str, *, stage: str) -> None:
        """Record a fail-closed runtime/storage error without mislabelling it as policy output."""

        with self._lock:
            self._emit(
                "collection_failure",
                error=str(error),
                stage=str(stage),
                wall_timestamp=self._wall_clock(),
            )

    def record_step(
        self,
        *,
        observation_timestamp: float,
        command_timestamp: float,
        source: ControlSource | str,
        raw_prediction: Any | None,
        executed_command: Any,
        action_conversion: Mapping[str, Any] | None,
        chunk_metadata: Mapping[str, Any] | None,
        observation_ref: Mapping[str, Any],
    ) -> CommandRecord:
        """Persist the raw proposal and the command actually sent to the robot."""

        source = ControlSource(source)
        with self._lock:
            if not isinstance(observation_ref, Mapping):
                raise TypeError("control_step requires a lossless observation reference")
            for key in (
                "codec_version",
                "kind",
                "inference_index",
                "npz_path",
                "npz_sha256",
                "manifest_path",
                "manifest_sha256",
            ):
                if key not in observation_ref:
                    raise ValueError(f"control_step observation reference is missing {key!r}")
            logged_chunk: dict[str, Any] | None = None
            decision_state: _PolicyDecisionState | None = None
            if source is ControlSource.POLICY:
                if observation_ref.get("kind") != "policy_inference":
                    raise ValueError("POLICY control_step requires a policy_inference observation artifact")
                if not isinstance(chunk_metadata, Mapping):
                    raise ValueError("POLICY control_step requires decision/chunk metadata")
                decision_id = chunk_metadata.get("decision_id")
                if not isinstance(decision_id, str) or not decision_id:
                    raise ValueError("POLICY control_step requires decision_id")
                chunk_id, chunk_index, generation = self._broker_coordinates(chunk_metadata)
                decision_state = self._policy_decisions.get(decision_id)
                if decision_state is None or decision_state.closed:
                    raise RuntimeError(f"POLICY control_step references unavailable decision {decision_id!r}")
                if (chunk_id, generation) != (decision_state.chunk_id, decision_state.generation):
                    raise ValueError("POLICY control_step broker identity does not match policy_decision")
                if dict(observation_ref) != decision_state.observation_ref:
                    raise ValueError("POLICY control_step observation reference does not match policy_decision")
                if chunk_index != decision_state.executed_prefix_length:
                    raise ValueError("POLICY control_step is not the next action in the executed prefix")
                logged_chunk = {
                    "decision_id": decision_id,
                    "chunk_id": chunk_id,
                    "chunk_index": chunk_index,
                    "generation": generation,
                }
                transaction = self._machine.reset_transaction
                resume_proof = self._machine.policy_resume_proof
                if transaction is not None and resume_proof is not None:
                    if not isinstance(action_conversion, Mapping):
                        raise ValueError("post-RESET POLICY control_step requires v5 apply ACK metadata")
                    normalized_conversion = _json_value(dict(action_conversion))
                    normalized_conversion["policy_apply_ack"] = _validated_v5_policy_ack(
                        action_conversion.get("policy_apply_ack"),
                        executed_action=executed_command,
                        observation_timestamp=observation_timestamp,
                        command_timestamp=command_timestamp,
                        transaction=transaction,
                        resume_proof=resume_proof,
                    )
                    action_conversion = normalized_conversion
            elif source is ControlSource.HUMAN:
                identity = self._current_identity
                if identity is None:
                    raise RuntimeError("HUMAN control_step requires an active attempt identity")
                expected_kind = f"human_control_{identity.episode_id}"
                if observation_ref.get("kind") != expected_kind:
                    raise ValueError(f"HUMAN control_step observation artifact kind must be {expected_kind!r}")
                if observation_ref.get("inference_index") != self._machine.next_command_id:
                    raise ValueError("HUMAN observation artifact index must equal the next control command id")
                if chunk_metadata is not None:
                    raise ValueError("non-POLICY control_step cannot reference policy chunk metadata")
                transaction = self._machine.reset_transaction
                resume_proof = self._machine.policy_resume_proof
                if transaction is not None and resume_proof is not None:
                    action_conversion = _validated_v5_human_conversion(
                        action_conversion,
                        executed_action=executed_command,
                        observation_timestamp=observation_timestamp,
                        command_timestamp=command_timestamp,
                        transaction=transaction,
                        resume_proof=resume_proof,
                    )
            elif source is ControlSource.TRANSITION:
                identity = self._current_identity
                pending = self._machine.pending_request
                if identity is None or pending is None or pending.target_state is not ControlState.HUMAN:
                    raise RuntimeError("TRANSITION control_step requires a pending HUMAN request")
                expected_kind = f"transition_control_{identity.episode_id}"
                if observation_ref.get("kind") != expected_kind:
                    raise ValueError(f"TRANSITION observation artifact kind must be {expected_kind!r}")
                next_command_id = self._machine.next_command_id
                if observation_ref.get("inference_index") != next_command_id:
                    raise ValueError("TRANSITION observation artifact index must equal the next control command id")
                if chunk_metadata is not None or raw_prediction is not None:
                    raise ValueError("TRANSITION control_step cannot carry policy proposal/chunk metadata")
                if not isinstance(action_conversion, Mapping):
                    raise ValueError("TRANSITION control_step requires complete conversion/ACK metadata")
                if (
                    action_conversion.get("training_eligible") is not False
                    or action_conversion.get("correction_exclusion_reason") != "transition_control"
                    or action_conversion.get("request_id") != pending.request_id
                    or action_conversion.get("attempt_number") != pending.attempt_number
                    or action_conversion.get("requested_command_seq") != pending.requested_command_seq
                    or action_conversion.get("intervention_id") != pending.intervention_id
                    or not isinstance(action_conversion.get("hardware_apply"), Mapping)
                ):
                    raise ValueError("TRANSITION conversion does not match its pending request and hardware ACK")
                transition_sequence = action_conversion.get("transition_sequence")
                transition_command_id = action_conversion.get("transition_command_id")
                transition_observation_timestamp = action_conversion.get("observation_timestamp")
                hardware_apply = action_conversion["hardware_apply"]
                receipts = hardware_apply.get("driver_ack_receipt_monotonic")
                if (
                    isinstance(transition_sequence, bool)
                    or not isinstance(transition_sequence, int)
                    or transition_sequence <= 0
                    or not isinstance(transition_command_id, str)
                    or not transition_command_id.strip()
                    or isinstance(transition_observation_timestamp, bool)
                    or not isinstance(transition_observation_timestamp, int | float)
                    or not math.isfinite(transition_observation_timestamp)
                    or float(transition_observation_timestamp) > command_timestamp
                    or not isinstance(receipts, Mapping)
                    or not receipts
                ):
                    raise ValueError("TRANSITION conversion has invalid command identity/timestamps")
                receipt_values = tuple(receipts.values())
                if any(
                    isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value)
                    for value in receipt_values
                ) or not math.isclose(
                    command_timestamp,
                    max(float(value) for value in receipt_values),
                    rel_tol=0.0,
                    abs_tol=1e-12,
                ):
                    raise ValueError("TRANSITION command timestamp is not its driver ACK boundary")
                boundary = self._machine.autonomous_boundary
                if pending.attempt_number not in self._autonomous_boundary_by_attempt or boundary is None:
                    raise ValueError(
                        "TRANSITION control_step requires the first hardware ACK to seal the boundary first"
                    )
            else:
                raise ValueError(f"unsupported recorded control source {source.value!r}")
            command = self._machine.record_command(
                observation_timestamp=observation_timestamp,
                command_timestamp=command_timestamp,
                control_source=source,
                executed_action=executed_command,
                policy_raw_action=raw_prediction,
                action_conversion=action_conversion,
            )
            self._emit(
                "control_step",
                attempt_number=command.attempt_number,
                command_id=command.command_id,
                source=source,
                observation_timestamp=observation_timestamp,
                command_timestamp=command_timestamp,
                wall_timestamp=self._wall_clock(),
                raw_prediction=raw_prediction,
                executed_command=executed_command,
                action_conversion=action_conversion,
                chunk_metadata=logged_chunk,
                observation_ref=dict(observation_ref),
                intervention_id=command.intervention_id,
                correction_valid=command.correction_valid,
                correction_exclusion_reason=command.correction_exclusion_reason,
                ever_intervened=self._machine.ever_intervened,
            )
            if decision_state is not None:
                decision_state.executed_prefix_length += 1
                if decision_state.executed_prefix_length >= decision_state.maximum_executed_steps:
                    decision_state.closed = True
                    self._active_decision_id = None
                    self._emit(
                        "policy_decision_completed",
                        decision_id=decision_state.decision_id,
                        executed_prefix_length=decision_state.executed_prefix_length,
                        maximum_executed_steps=decision_state.maximum_executed_steps,
                        wall_timestamp=self._wall_clock(),
                    )
            return command

    def end_attempt(
        self,
        reason: EndReason | str,
        *,
        boundary_observation_ref: Mapping[str, Any] | None = None,
        timestamp: float | None = None,
    ) -> int:
        """End an attempt with a pending score that may be supplied later."""

        reason = EndReason(reason)
        if reason not in (EndReason.SUCCESS, EndReason.FAILURE, EndReason.TIMEOUT):
            raise ValueError("the collection UI only accepts SUCCESS, FAILURE, or TIMEOUT")
        when = self._clock() if timestamp is None else timestamp
        with self._lock:
            attempt_before_end = self._machine.attempt_number
            if attempt_before_end in self._autonomous_boundary_by_attempt:
                if boundary_observation_ref is not None:
                    existing = self._autonomous_boundary_observation_by_attempt.get(attempt_before_end)
                    supplied = self._validate_boundary_observation_ref(
                        boundary_observation_ref,
                    )
                    if existing != supplied:
                        raise ValueError("cannot replace an already frozen autonomous boundary observation")
            else:
                if boundary_observation_ref is None:
                    raise ValueError("task termination requires an exact autonomous boundary observation artifact")
                boundary_observation_ref = self._validate_boundary_observation_ref(
                    boundary_observation_ref,
                    expected_inference_index=self._machine.next_command_id,
                )
            event = self._machine.end_attempt(reason, timestamp=when)
            self._close_active_policy_decision(reason=f"attempt_ended:{reason.value}")
            self._broker.cancel_pending()
            self._end_reason_by_attempt[event.attempt_number] = reason
            boundary = self._machine.autonomous_boundary
            if boundary is None:  # pragma: no cover - state-machine invariant
                raise RuntimeError("ending an attempt did not seal an autonomous boundary")
            self._autonomous_boundary_by_attempt.setdefault(event.attempt_number, boundary)
            if event.attempt_number not in self._autonomous_boundary_observation_by_attempt:
                if boundary_observation_ref is None:  # pragma: no cover - checked above
                    raise RuntimeError("autonomous boundary observation was not frozen")
                self._autonomous_boundary_observation_by_attempt[event.attempt_number] = dict(boundary_observation_ref)
            frozen_observation_ref = self._autonomous_boundary_observation_by_attempt[event.attempt_number]
            annotation = self._annotations.get(event.attempt_number)
            autonomous_success = boundary.reason is AutonomousBoundaryReason.SUCCESS or (
                annotation is not None and math.isclose(annotation.reward, 1.0, rel_tol=0.0, abs_tol=1e-9)
            )
            self._emit(
                "attempt_ended",
                end_event=event,
                autonomous_boundary=boundary,
                autonomous_boundary_observation_ref=frozen_observation_ref,
                autonomous_success=autonomous_success,
                assisted_success=(event.ever_intervened and reason is EndReason.SUCCESS),
                reset_config_id=self._reset_config_by_attempt[event.attempt_number],
                annotation_status="pending",
                monotonic_timestamp=when,
                wall_timestamp=self._wall_clock(),
            )
            return event.attempt_number

    def abort_attempt(
        self,
        reason: EndReason | str = EndReason.OPERATOR_STOP,
        *,
        timestamp: float | None = None,
    ) -> int:
        """Close a non-task terminal attempt without inventing a task score."""

        reason = EndReason(reason)
        if reason in (EndReason.SUCCESS, EndReason.FAILURE, EndReason.TIMEOUT):
            raise ValueError("task terminal reasons must use end_attempt")
        when = self._clock() if timestamp is None else timestamp
        with self._lock:
            event = self._machine.end_attempt(reason, timestamp=when)
            self._close_active_policy_decision(reason=f"attempt_aborted:{reason.value}")
            self._broker.cancel_pending()
            self._end_reason_by_attempt[event.attempt_number] = reason
            boundary = self._machine.autonomous_boundary
            if boundary is None:  # pragma: no cover - state-machine invariant
                raise RuntimeError("aborting an attempt did not seal an autonomous boundary")
            self._autonomous_boundary_by_attempt.setdefault(event.attempt_number, boundary)
            self._unscorable_attempts.add(event.attempt_number)
            self._emit(
                "attempt_aborted",
                end_event=event,
                reset_config_id=self._reset_config_by_attempt[event.attempt_number],
                annotation_status="invalid",
                monotonic_timestamp=when,
                wall_timestamp=self._wall_clock(),
            )
            return event.attempt_number

    def annotate_terminal(
        self,
        progress: StagedProgress | str,
        *,
        attempt_number: int | None = None,
        annotator: str | None = None,
        timestamp: float | None = None,
    ) -> TerminalAnnotation:
        """Attach or replace a score tied to the frozen boundary artifact."""

        progress = StagedProgress(progress)
        when = self._clock() if timestamp is None else timestamp
        with self._lock:
            attempt = self._machine.attempt_number if attempt_number is None else attempt_number
            if attempt not in self._autonomous_boundary_by_attempt:
                raise RuntimeError(f"attempt {attempt} has no sealed autonomous boundary")
            boundary = self._autonomous_boundary_by_attempt[attempt]
            physical_end_reason = self._end_reason_by_attempt.get(attempt)
            if boundary.reason in {
                AutonomousBoundaryReason.DATA_TRUNCATION,
                AutonomousBoundaryReason.DEVICE_INTERRUPTION,
                AutonomousBoundaryReason.OPERATOR_STOP,
            }:
                raise ValueError("an unscorable interruption boundary cannot receive a task score")
            is_success = progress is StagedProgress.RELEASED_AND_STABLE
            boundary_is_success = boundary.reason is AutonomousBoundaryReason.SUCCESS
            if boundary.reason is not AutonomousBoundaryReason.FIRST_HUMAN and boundary_is_success != is_success:
                raise ValueError("SUCCESS requires released_and_stable; non-success endings must use an earlier stage")
            reward = (
                STAGED_TERMINAL_V1_SCORES[progress]
                if self._scoring_version == STAGED_TERMINAL_V1
                else float(is_success)
            )
            frozen_observation_ref = self._autonomous_boundary_observation_by_attempt.get(attempt)
            if frozen_observation_ref is None:
                raise RuntimeError(f"attempt {attempt} has no exact autonomous boundary observation artifact")
            annotation = TerminalAnnotation(
                attempt_number=attempt,
                autonomous_boundary_reason=boundary.reason,
                autonomous_boundary_timestamp=boundary.timestamp,
                physical_end_reason=physical_end_reason,
                progress=progress,
                reward=reward,
                scoring_version=self._scoring_version,
                autonomous_boundary_observation_ref=dict(frozen_observation_ref),
                annotated_at=when,
                annotator=annotator,
            )
            replaced = attempt in self._annotations
            self._annotations[attempt] = annotation
            self._emit(
                "terminal_annotation",
                identity=self._identity_by_attempt[attempt],
                annotation=annotation,
                replaced=replaced,
                autonomous_success=is_success,
                autonomous_boundary_observation_ref=frozen_observation_ref,
                wall_timestamp=self._wall_clock(),
            )
            return annotation

    def mark_correction(
        self,
        intervention_id: str,
        *,
        valid: bool,
        exclusion_reason: str | None = None,
    ) -> None:
        """Apply an explicit quality review; only ``valid=True`` enters SFT."""

        with self._lock:
            reviewed = self._machine.mark_correction(
                intervention_id,
                valid=valid,
                exclusion_reason=exclusion_reason,
            )
            previous_revision = self._correction_review_revision.get(intervention_id)
            revision = 1 if previous_revision is None else previous_revision + 1
            self._correction_review_revision[intervention_id] = revision
            self._emit(
                "correction_reviewed",
                identity=self._identity_by_attempt[reviewed.attempt_number],
                intervention=reviewed,
                review_revision=revision,
                replaces_review_revision=previous_revision,
                replacement=previous_revision is not None,
                wall_timestamp=self._wall_clock(),
            )

    def seal_bridge_epoch(self, hold_ack: Mapping[str, Any]) -> dict[str, Any]:
        """Close a held bridge process without closing the round ledger/log."""

        with self._lock:
            if self._machine.attempt_active or self._machine.state is not ControlState.STOPPED:
                raise RuntimeError("bridge epoch can be sealed only after the attempt ended")
            if self._pending_reservation is not None or self._pending_reset is not None:
                raise RuntimeError("bridge epoch cannot be sealed with a pending attempt/RESET")
            if self._machine.pending_request is not None or self._active_decision_id is not None:
                raise RuntimeError("bridge epoch cannot be sealed with pending control work")
            required = {
                "protocol_version",
                "message_type",
                "phase",
                "bridge_session_id",
                "puppet_command_session_id",
                "last_transition_sequence",
                "last_bridge_command_sequence",
                "hardware_fail_closed",
                "ack_semantics",
            }
            if not isinstance(hold_ack, Mapping) or not required.issubset(hold_ack):
                raise ValueError("bridge epoch seal requires a complete hardware hold acknowledgement")
            epoch = hold_ack.get("bridge_session_id")
            transition_sequence = hold_ack.get("last_transition_sequence")
            bridge_sequence = hold_ack.get("last_bridge_command_sequence")
            if (
                hold_ack.get("protocol_version") != PIPER_BRIDGE_PROTOCOL_VERSION
                or hold_ack.get("message_type") != "hold_ack"
                or hold_ack.get("phase") != "fault"
                or hold_ack.get("hardware_fail_closed") is not True
                or hold_ack.get("ack_semantics") != "hardware_fail_closed_returned_without_exception"
                or epoch != self._active_bridge_epoch
                or hold_ack.get("puppet_command_session_id") != f"tailrl_bridge_command:{epoch}"
                or isinstance(transition_sequence, bool)
                or not isinstance(transition_sequence, int)
                or transition_sequence != self._last_transition_hardware_sequence
                or isinstance(bridge_sequence, bool)
                or not isinstance(bridge_sequence, int)
                or bridge_sequence < self._last_transition_bridge_command_sequence
            ):
                raise ValueError("bridge epoch seal disagrees with the collection audit watermark")
            if self._sealed_bridge_epoch is not None:
                if self._sealed_bridge_epoch["bridge_session_id"] != epoch:
                    raise RuntimeError("a different bridge epoch is already sealed")
                return dict(self._sealed_bridge_epoch)
            seal = {
                "schema_version": "tailrl_bridge_epoch_seal_v1",
                "bridge_session_id": epoch,
                "puppet_command_session_id": hold_ack["puppet_command_session_id"],
                "last_transition_sequence": transition_sequence,
                "last_bridge_command_sequence": bridge_sequence,
                "next_command_id": self._machine.next_command_id,
                "hold_ack": _json_value(dict(hold_ack)),
            }
            self._emit(
                "bridge_epoch_sealed",
                bridge_epoch_seal=seal,
                monotonic_timestamp=self._clock(),
                wall_timestamp=self._wall_clock(),
                training_eligible=False,
            )
            self._sealed_bridge_epoch = seal
            self._active_bridge_epoch = None
            return dict(seal)

    def bind_replacement_controller(
        self,
        controller: ControllerAdapter,
        *,
        previous_bridge_session_id: str,
        previous_transition_sequence: int,
    ) -> str:
        """Swap only the controller process while preserving round/ledger IDs."""

        with self._lock:
            seal = self._sealed_bridge_epoch
            if seal is None or seal["bridge_session_id"] != previous_bridge_session_id:
                raise RuntimeError("replacement controller requires the matching durable epoch seal")
            if previous_transition_sequence != self._last_transition_hardware_sequence:
                raise ValueError("replacement controller transition watermark changed")
            if self._machine.attempt_active or self._pending_reservation is not None or self._pending_reset is not None:
                raise RuntimeError("replacement controller requires an idle collection boundary")
            if not controller.available:
                raise ControllerUnavailableError("replacement controller is unavailable")
            epoch = getattr(controller, "bridge_epoch", None)
            if (
                not isinstance(epoch, str)
                or len(epoch) != 32
                or any(character not in "0123456789abcdef" for character in epoch)
                or epoch == previous_bridge_session_id
            ):
                raise ValueError("replacement controller epoch is invalid or reused")
            self._controller = controller
            self._active_bridge_epoch = epoch
            self._sealed_bridge_epoch = None
            self._last_transition_bridge_command_sequence = 0
            self._pending_transition_hardware_commands.clear()
            self._pending_transition_boundary_seal = None
            self._emit(
                "bridge_epoch_bound",
                previous_bridge_session_id=previous_bridge_session_id,
                bridge_session_id=epoch,
                previous_transition_sequence=previous_transition_sequence,
                next_command_id=self._machine.next_command_id,
                monotonic_timestamp=self._clock(),
                wall_timestamp=self._wall_clock(),
                training_eligible=False,
            )
            return epoch

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._close_active_policy_decision(reason="collection_closed")
            self._emit(
                "collection_closed",
                monotonic_timestamp=self._clock(),
                wall_timestamp=self._wall_clock(),
            )
            self._logger.close()


__all__ = [
    "POLICY_ACK_SEMANTICS",
    "POLICY_BRIDGE_ACK_SCHEMA_VERSION",
    "POLICY_ENV_ACK_SCHEMA_VERSION",
    "POLICY_RESUME_PROOF_SCHEMA_VERSION",
    "POLICY_SOURCE_PREFIX",
    "RESET_ACK_SCHEMA_VERSION",
    "RESET_ACTION_LAYOUT",
    "RESET_CONTROL_SCHEMA_VERSION",
    "RESET_INPUT_CONVERSION_SCHEMA_VERSION",
    "RESET_PROTOCOL_VERSION",
    "SUPPORTED_SCORING_VERSIONS",
    "TAILRL_ACTION_LAYOUT",
    "CollectionSnapshot",
    "ControllerAdapter",
    "ControllerCommand",
    "ControllerConfirmation",
    "ControllerUnavailableError",
    "JsonlCollectionLogger",
    "MockControllerAdapter",
    "TailRLCollectionSession",
    "TerminalAnnotation",
    "UnavailableControllerAdapter",
    "canonical_reset_config_hash",
    "reset_config_final_action",
    "validate_reset_config",
    "validate_reset_input_conversion",
]
