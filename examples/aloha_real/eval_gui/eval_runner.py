"""Background thread that runs the policy<->robot loop for the GUI.

The runner does NOT use ``openpi_client.runtime.Runtime``: the GUI needs
fine-grained interactive control (start / pause / e-stop / mode-switch on
the fly) which the canonical Runtime does not expose. Instead we drive
``PiperRealEnv`` directly and reuse ``ActionChunkBroker`` only for the
chunk-streaming logic (kept identical to ``examples/aloha_real/piper_main.py``
so timing matches the reference implementation).

The runner also implements the Return-to-Zero (回零) action exactly the same
way ``scripts/eval_banana.sh --reset-only`` does (``environment.reset()``),
working both while the loop is running (drained on the next iteration) and
while it is idle (synchronous call from the GUI thread, guarded by an env
lock so we never race with ``env.step()``).
"""

from __future__ import annotations

from collections.abc import Mapping
import contextlib
from dataclasses import dataclass
import json
import logging
import math
import pathlib
import queue
import shutil
import subprocess
import threading
import time
from typing import Any, Callable, Dict, Optional
import uuid

import numpy as np
from openpi_client import action_chunk_broker as _broker
from openpi_client import websocket_client_policy as _ws

from openpi.training.tailrl import collection as _collection
from openpi.training.tailrl import observation_codec as _observation_codec
from openpi.training.tailrl import schema as _tailrl_schema
from openpi.training.tailrl.intervention import ControlState as _ControlState
from openpi.training.tailrl.intervention import EndReason as _EndReason
from openpi.training.tailrl.reward import StagedProgress as _StagedProgress
from openpi.training.tailrl.schema import ControlSource as _ControlSource

from . import modes as _modes

logger = logging.getLogger(__name__)


_DEFAULT_HZ = 30.0
_CONTINUOUS_VIDEO_CAMERAS: Dict[str, str] = {
    "base": "cam_high",
    "left_wrist": "cam_left_wrist",
    "right_wrist": "cam_right_wrist",
}
_CAPTURE_TIMING_SCHEMA_VERSION = "piper_capture_timing_v1"
_CAPTURE_BUNDLE_SEMANTICS = "latest_sample_bundle_not_hardware_synchronized"
_CAPTURE_SOURCE_NAMES = frozenset(
    {
        "cam_high",
        "cam_left_wrist",
        "cam_right_wrist",
        "puppet_left_js",
        "puppet_right_js",
    }
)
_PIPER_GRIPPER_INDICES = (6, 13)
_PIPER_GRIPPER_COMMAND_MIN_M = 0.0
_PIPER_GRIPPER_COMMAND_MAX_M = 0.1
_PIPER_GRIPPER_SATURATION_SCHEMA = "piper_gripper_saturation_v1"
_PIPER_POLICY_ACK_SEMANTICS = "active_master_and_both_puppet_sdk_writes_returned_without_exception_not_physical_settle"
_PIPER_POLICY_SOURCE_PREFIX = "tailrl_policy_source:"
_PIPER_RESET_SOURCE_PREFIX = "tailrl_reset_source:"


class TailRLCollectionProtocolError(RuntimeError):
    """Fail-closed error for a non-TailRL server or malformed policy decision."""


class _TailRLControllerSafetyError(RuntimeError):
    """A Piper bridge is not in the fresh phase required for a command."""


class _TailRLCaptureTimingError(TailRLCollectionProtocolError):
    """A latest-sample sensor bundle is missing or unsafe for collection."""


def _validated_policy_apply_ack(
    value: Any,
    *,
    expected_active_sides: tuple[str, ...],
    expected_action: Any,
    previous: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and detach one exact env/bridge/driver POLICY receipt."""

    def finite_number(raw: Any, name: str) -> float:
        if isinstance(raw, bool) or not isinstance(raw, int | float) or not math.isfinite(float(raw)):
            raise TailRLCollectionProtocolError(f"Piper env POLICY {name} must be finite")
        return float(raw)

    if not isinstance(value, Mapping):
        raise TailRLCollectionProtocolError("Piper env did not expose exact POLICY apply acknowledgement metadata")
    required = {
        "schema_version",
        "source_session",
        "source_sequence",
        "publish_monotonic_seconds",
        "ack_receipt_monotonic_seconds",
        "ack_semantics",
        "bridge",
    }
    if set(value) != required or value.get("schema_version") != "piper_env_command_ack_v1":
        raise TailRLCollectionProtocolError("Piper env POLICY apply acknowledgement schema mismatch")
    session = value.get("source_session")
    sequence = value.get("source_sequence")
    if not isinstance(session, str) or not session.startswith(_PIPER_POLICY_SOURCE_PREFIX):
        raise TailRLCollectionProtocolError("Piper env POLICY source session is invalid")
    if isinstance(sequence, bool) or not isinstance(sequence, int) or not 1 <= sequence <= 2**32 - 1:
        raise TailRLCollectionProtocolError("Piper env POLICY source sequence is invalid")
    published = finite_number(value.get("publish_monotonic_seconds"), "publish time")
    received = finite_number(value.get("ack_receipt_monotonic_seconds"), "ACK receipt time")
    if received < published:
        raise TailRLCollectionProtocolError("Piper env POLICY acknowledgement predates its publication")
    if value.get("ack_semantics") != _PIPER_POLICY_ACK_SEMANTICS:
        raise TailRLCollectionProtocolError("Piper env POLICY acknowledgement semantics mismatch")
    if previous is not None and (previous.get("source_session"), previous.get("source_sequence")) == (
        session,
        sequence,
    ):
        raise TailRLCollectionProtocolError("Piper env returned a stale POLICY apply acknowledgement")

    bridge = value.get("bridge")
    bridge_required = {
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
    if (
        not isinstance(bridge, Mapping)
        or set(bridge) != bridge_required
        or bridge.get("schema_version") != "tailrl_policy_applied_v2"
        or bridge.get("policy_source_session") != session
        or bridge.get("policy_source_sequence") != sequence
        or bridge.get("ack_semantics") != _PIPER_POLICY_ACK_SEMANTICS
    ):
        raise TailRLCollectionProtocolError("Piper bridge POLICY apply evidence does not match the env token")
    try:
        expected = np.asarray(expected_action, dtype=np.float64)
        applied = np.asarray(bridge.get("applied_action"), dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TailRLCollectionProtocolError("Piper bridge POLICY applied_action must be numeric") from exc
    if (
        expected.shape != (14,)
        or applied.shape != (14,)
        or not np.isfinite(expected).all()
        or not np.isfinite(applied).all()
        or not np.array_equal(applied, expected)
    ):
        raise TailRLCollectionProtocolError("Piper bridge POLICY applied_action differs from the published command")
    normalized_sides = tuple(side for side in ("left", "right") if side in expected_active_sides)
    if (
        bridge.get("active_master_sides") != list(normalized_sides)
        or bridge.get("master_jointctrl_returned") is not True
    ):
        raise TailRLCollectionProtocolError("Piper bridge active-master write evidence is invalid")
    bridge_session = bridge.get("bridge_session_id")
    if (
        not isinstance(bridge_session, str)
        or len(bridge_session) != 32
        or any(character not in "0123456789abcdef" for character in bridge_session)
        or bridge.get("puppet_command_session_id") != f"tailrl_bridge_command:{bridge_session}"
    ):
        raise TailRLCollectionProtocolError("Piper bridge command session evidence is invalid")
    command_sequence = bridge.get("puppet_command_sequence")
    if (
        isinstance(command_sequence, bool)
        or not isinstance(command_sequence, int)
        or not 1 <= command_sequence <= 2**32 - 1
    ):
        raise TailRLCollectionProtocolError("Piper bridge command sequence evidence is invalid")
    boot_ids = bridge.get("driver_boot_ids")
    receipts = bridge.get("driver_ack_receipt_monotonic")
    if not isinstance(boot_ids, Mapping) or set(boot_ids) != {"left", "right"}:
        raise TailRLCollectionProtocolError("Piper bridge driver boot evidence is invalid")
    if not all(
        isinstance(boot_id, str)
        and len(boot_id) == 32
        and all(character in "0123456789abcdef" for character in boot_id)
        for boot_id in boot_ids.values()
    ):
        raise TailRLCollectionProtocolError("Piper bridge driver boot evidence is invalid")
    if not isinstance(receipts, Mapping) or set(receipts) != {"left", "right"}:
        raise TailRLCollectionProtocolError("Piper bridge driver ACK evidence is invalid")
    if not all(
        not isinstance(receipt, bool) and isinstance(receipt, int | float) and math.isfinite(float(receipt))
        for receipt in receipts.values()
    ):
        raise TailRLCollectionProtocolError("Piper bridge driver ACK evidence is invalid")

    # The schema above is JSON-only.  Round-tripping both detaches mutable
    # producer dictionaries and rejects any hidden non-finite value.
    try:
        return json.loads(json.dumps(dict(value), allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise TailRLCollectionProtocolError("Piper POLICY apply evidence is not canonical JSON") from exc


def _validated_reset_apply_ack(
    value: Any,
    *,
    transaction: Any,
    expected_active_sides: tuple[str, ...],
) -> tuple[dict[str, Any], float]:
    """Validate and retain one exact env/bridge RESET receipt."""

    if not isinstance(value, Mapping):
        raise TailRLCollectionProtocolError("Piper env did not expose exact RESET apply acknowledgement metadata")
    required = {
        "schema_version",
        "reset_source_session",
        "reset_transaction_id",
        "reset_source_sequence",
        "publish_monotonic_seconds",
        "ack_receipt_monotonic_seconds",
        "bridge",
    }
    if set(value) != required or value.get("schema_version") != "piper_env_reset_ack_v1":
        raise TailRLCollectionProtocolError("Piper env RESET apply acknowledgement schema mismatch")
    if (
        value.get("reset_source_session") != transaction.reset_source_session
        or value.get("reset_transaction_id") != transaction.reset_transaction_id
    ):
        raise TailRLCollectionProtocolError("Piper env RESET receipt belongs to another transaction")
    sequence = value.get("reset_source_sequence")
    if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence <= 0:
        raise TailRLCollectionProtocolError("Piper env RESET source sequence is invalid")
    published = value.get("publish_monotonic_seconds")
    received = value.get("ack_receipt_monotonic_seconds")
    if (
        isinstance(published, bool)
        or not isinstance(published, int | float)
        or not math.isfinite(published)
        or isinstance(received, bool)
        or not isinstance(received, int | float)
        or not math.isfinite(received)
        or received < published
    ):
        raise TailRLCollectionProtocolError("Piper env RESET publication/receipt timing is invalid")
    bridge = value.get("bridge")
    if not isinstance(bridge, Mapping):
        raise TailRLCollectionProtocolError("Piper env RESET receipt omitted bridge evidence")
    hardware = bridge.get("hardware_apply")
    if not isinstance(hardware, Mapping):
        raise TailRLCollectionProtocolError("Piper bridge RESET receipt omitted hardware_apply evidence")
    normalized_sides = tuple(side for side in ("left", "right") if side in expected_active_sides)
    if (
        hardware.get("active_master_sides") != list(normalized_sides)
        or hardware.get("master_jointctrl_returned") is not True
        or hardware.get("ack_semantics") != _PIPER_POLICY_ACK_SEMANTICS
    ):
        raise TailRLCollectionProtocolError("Piper bridge RESET active-master write evidence is invalid")
    receipts = hardware.get("driver_ack_receipt_monotonic")
    if not isinstance(receipts, Mapping) or set(receipts) != {"left", "right"}:
        raise TailRLCollectionProtocolError("Piper bridge RESET driver receipts are invalid")
    receipt_values = tuple(receipts.values())
    if any(
        isinstance(item, bool) or not isinstance(item, int | float) or not math.isfinite(item)
        for item in receipt_values
    ):
        raise TailRLCollectionProtocolError("Piper bridge RESET driver receipt timestamp is invalid")
    command_timestamp = max(float(item) for item in receipt_values)
    if received < command_timestamp:
        raise TailRLCollectionProtocolError("Piper env received RESET ACK before its driver receipts")
    try:
        normalized = json.loads(json.dumps(dict(value), allow_nan=False))
        return normalized, float(received)
    except (TypeError, ValueError) as exc:
        raise TailRLCollectionProtocolError("Piper RESET apply evidence is not canonical JSON") from exc


def _finite_capture_number(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise _TailRLCaptureTimingError(f"capture_timing {name} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise _TailRLCaptureTimingError(f"capture_timing {name} must be a finite number")
    return number


def _validate_capture_timing(
    raw_obs: Mapping[str, Any],
    *,
    max_age_seconds: float,
    max_skew_seconds: float,
) -> dict[str, Any]:
    """Validate and detach monotonic latest-sample timing for TailRL evidence."""

    max_age = _finite_capture_number(max_age_seconds, name="max_age_seconds threshold")
    max_skew = _finite_capture_number(max_skew_seconds, name="max_skew_seconds threshold")
    if max_age <= 0 or max_skew <= 0:
        raise _TailRLCaptureTimingError("capture_timing thresholds must be greater than zero")
    timing = raw_obs.get("capture_timing")
    if not isinstance(timing, Mapping):
        raise _TailRLCaptureTimingError("TailRL observation is missing capture_timing")
    if timing.get("schema_version") != _CAPTURE_TIMING_SCHEMA_VERSION:
        raise _TailRLCaptureTimingError(f"capture_timing schema_version must be {_CAPTURE_TIMING_SCHEMA_VERSION!r}")
    if timing.get("bundle_semantics") != _CAPTURE_BUNDLE_SEMANTICS:
        raise _TailRLCaptureTimingError(
            "capture_timing must explicitly describe a latest-sample bundle, not hardware synchronisation"
        )
    snapshot = _finite_capture_number(
        timing.get("snapshot_monotonic_seconds"),
        name="snapshot_monotonic_seconds",
    )
    sources = timing.get("sources")
    if not isinstance(sources, Mapping) or set(sources) != _CAPTURE_SOURCE_NAMES:
        present = sorted(sources) if isinstance(sources, Mapping) else []
        raise _TailRLCaptureTimingError(
            f"capture_timing sources must be {sorted(_CAPTURE_SOURCE_NAMES)}, got {present}"
        )

    receipts: list[float] = []
    for source_name in sorted(_CAPTURE_SOURCE_NAMES):
        source = sources[source_name]
        if not isinstance(source, Mapping):
            raise _TailRLCaptureTimingError(f"capture_timing source {source_name!r} must be a mapping")
        receipt = _finite_capture_number(
            source.get("receipt_monotonic_seconds"),
            name=f"sources.{source_name}.receipt_monotonic_seconds",
        )
        age = _finite_capture_number(source.get("age_seconds"), name=f"sources.{source_name}.age_seconds")
        expected_age = snapshot - receipt
        if expected_age < -1e-6:
            raise _TailRLCaptureTimingError(f"capture_timing source {source_name!r} receipt is after the snapshot")
        if age < 0 or not math.isclose(age, expected_age, rel_tol=0.0, abs_tol=1e-6):
            raise _TailRLCaptureTimingError(
                f"capture_timing source {source_name!r} age does not match snapshot minus receipt"
            )
        header = source.get("ros_header_stamp_seconds")
        if header is not None:
            _finite_capture_number(header, name=f"sources.{source_name}.ros_header_stamp_seconds")
        if age > max_age:
            raise _TailRLCaptureTimingError(
                f"capture_timing source {source_name!r} is stale: {age:.6f}s > {max_age:.6f}s"
            )
        receipts.append(receipt)

    reported_skew = _finite_capture_number(
        timing.get("max_receipt_skew_seconds"),
        name="max_receipt_skew_seconds",
    )
    computed_skew = max(receipts) - min(receipts)
    if reported_skew < 0 or not math.isclose(reported_skew, computed_skew, rel_tol=0.0, abs_tol=1e-6):
        raise _TailRLCaptureTimingError("capture_timing max_receipt_skew_seconds is inconsistent")
    if computed_skew > max_skew:
        raise _TailRLCaptureTimingError(
            f"capture_timing receipt skew is too large: {computed_skew:.6f}s > {max_skew:.6f}s"
        )
    try:
        # Round-tripping guarantees an immutable-by-convention, strict-JSON
        # copy for both manifests and JSONL action conversion records.
        return json.loads(json.dumps(timing, sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise _TailRLCaptureTimingError("capture_timing must be strict JSON") from exc


def _action_conversion_with_capture_timing(
    action_conversion: Mapping[str, Any],
    capture_timing: Mapping[str, Any],
) -> dict[str, Any]:
    result = dict(action_conversion)
    result["capture_timing"] = dict(capture_timing)
    return result


def _saturate_policy_grippers_for_execution(action: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """Build the exact Piper command without changing the sampled proposal.

    Flow-SDE probability metadata describes the policy's pre-actuator sample,
    so saturation belongs only at this final executable boundary.  The caller
    keeps ``raw_prediction`` unchanged and records the returned array as the
    command emitted to the robot.
    """

    try:
        # Promote the existing float32 proposal to float64 before clipping.
        # np.float32(0.1) is slightly greater than mathematical 0.1; the
        # float64 result below can carry the canonical physical boundary
        # exactly through ROS and into the append-only executed-command log.
        command = np.asarray(action, dtype=np.float64).copy()
    except (TypeError, ValueError, OverflowError) as exc:
        raise TailRLCollectionProtocolError("POLICY action must be a numeric 14-vector") from exc
    if command.shape != (14,):
        raise TailRLCollectionProtocolError(f"POLICY executable action must have shape (14,), got {command.shape}")
    if not np.isfinite(command).all():
        raise TailRLCollectionProtocolError("POLICY executable action must contain only finite values")

    input_grippers = [float(command[index]) for index in _PIPER_GRIPPER_INDICES]
    for index in _PIPER_GRIPPER_INDICES:
        command[index] = np.clip(
            command[index],
            _PIPER_GRIPPER_COMMAND_MIN_M,
            _PIPER_GRIPPER_COMMAND_MAX_M,
        )
    output_grippers = [float(command[index]) for index in _PIPER_GRIPPER_INDICES]
    saturation = {
        "schema_version": _PIPER_GRIPPER_SATURATION_SCHEMA,
        "indices": list(_PIPER_GRIPPER_INDICES),
        "units": "m",
        "minimum_m": _PIPER_GRIPPER_COMMAND_MIN_M,
        "maximum_m": _PIPER_GRIPPER_COMMAND_MAX_M,
        "input_gripper_m": input_grippers,
        "output_gripper_m": output_grippers,
        "clipped": [before != after for before, after in zip(input_grippers, output_grippers, strict=True)],
    }
    # Prove at construction time that the audit payload is strict JSON.  This
    # also prevents numpy scalars from leaking into the append-only log.
    try:
        saturation = json.loads(json.dumps(saturation, sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as exc:  # pragma: no cover - guarded above
        raise TailRLCollectionProtocolError("Piper gripper saturation metadata must be strict JSON") from exc
    return command, saturation


def _validate_tailrl_server_metadata(metadata: Mapping[str, Any]) -> dict[str, str | int]:
    if not isinstance(metadata, Mapping):
        raise TailRLCollectionProtocolError("policy server metadata must be a mapping")
    if metadata.get("tailrl_enabled") is not True:
        raise TailRLCollectionProtocolError(
            "TailRL collection requires server metadata tailrl_enabled=True; ordinary ODE servers are rejected"
        )
    if metadata.get("tailrl_backend") != "flow_sde":
        raise TailRLCollectionProtocolError("TailRL collection requires server metadata tailrl_backend='flow_sde'")
    protocol: dict[str, str | int] = {"tailrl_backend": "flow_sde"}
    for key in (
        "policy_version",
        "preprocessing_version",
        "action_normalization_id",
        "sampler_version",
    ):
        value = metadata.get(key)
        if not isinstance(value, str) or not value.strip():
            raise TailRLCollectionProtocolError(f"TailRL collection requires non-empty server metadata {key}")
        protocol[key] = value.strip()
    for key, expected in _collection.TAILRL_ACTION_LAYOUT.items():
        value = metadata.get(key)
        valid = not isinstance(value, bool) and isinstance(value, int)
        if key == "tailrl_max_executed_action_horizon":
            valid = valid and 1 <= value <= 25
        else:
            valid = valid and value == expected
        if not valid:
            requirement = "an integer in [1, 25]" if key == "tailrl_max_executed_action_horizon" else str(expected)
            raise TailRLCollectionProtocolError(
                f"TailRL collection requires server metadata {key}={requirement}, got {value!r}"
            )
        protocol[key] = value
    return protocol


@dataclass
class RunnerConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    action_horizon: int = 25
    max_steps: int = 1000
    max_hz: float = _DEFAULT_HZ
    dry_run: bool = False
    img_front_topic: str = "/camera_f/color/image_raw"
    img_left_topic: str = "/camera_l/color/image_raw"
    img_right_topic: str = "/camera_r/color/image_raw"
    joint_left_topic: str = "/puppet/joint_left"
    joint_right_topic: str = "/puppet/joint_right"
    cmd_left_topic: str = "/master/joint_left"
    cmd_right_topic: str = "/master/joint_right"
    topic_wait_timeout: float = 120.0
    gripper_open: float = 0.1
    gripper_close: float = 0.0
    reset_move_time: float = 2.0
    dump_dir: str = "debug_inputs"  # under cwd; created on first dump
    record_video: bool = False
    video_dir: str = ""
    video_name: str = "eval"
    video_fps: float = _DEFAULT_HZ
    log_model_inputs: bool = True
    tailrl_collection: bool = False
    tailrl_log_dir: str = "tailrl_rollouts"
    tailrl_round_id: str = ""
    tailrl_group_id: str = ""
    tailrl_group_size: int = 8
    tailrl_groups_per_round: int = 4
    tailrl_reset_config_id: str = ""
    tailrl_reset_confirmed: bool = False
    tailrl_reset_confirmed_by: str = "operator"
    tailrl_scoring_version: str = "staged_terminal_v1"
    # TailRL rejects a latest-sample sensor bundle when any source is too old
    # or the independently received sources are too far apart.  Ordinary eval
    # does not apply these checks.  These are monotonic-clock thresholds and do
    # not require RTC/NTP synchronisation.
    tailrl_capture_max_age_seconds: float = 0.25
    tailrl_capture_max_skew_seconds: float = 0.10
    # The real Piper bridge is opt-in.  Keeping this default unavailable
    # preserves ordinary eval and prevents a GUI checkbox from opening a
    # hardware socket by itself.
    tailrl_controller_backend: str = "unavailable"
    tailrl_piper_bridge_host: str = "127.0.0.1"
    tailrl_piper_bridge_port: int = 8765
    tailrl_piper_active_sides: tuple[str, ...] = ("right",)
    tailrl_piper_allow_policy_return: bool = False
    tailrl_piper_connect_timeout: float = 15.0
    tailrl_piper_status_timeout: float = 0.5
    tailrl_piper_human_command_timeout: float = 0.1
    # With the bridge enabled, the policy publishes here and only the bridge
    # publishes the physical puppet command topics above.  This avoids two ROS
    # publishers competing for the same arm.
    tailrl_policy_target_left_topic: str = "/tailrl/policy_target_left"
    tailrl_policy_target_right_topic: str = "/tailrl/policy_target_right"
    tailrl_reset_target_left_topic: str = "/tailrl/reset_target_left"
    tailrl_reset_target_right_topic: str = "/tailrl/reset_target_right"
    tailrl_reset_applied_topic: str = "/tailrl/reset_applied"


def _normalized_controller_backend(cfg: RunnerConfig) -> str:
    backend = str(cfg.tailrl_controller_backend).strip().lower().replace("-", "_")
    if backend == "piper":
        backend = "piper_bridge"
    if backend not in {"unavailable", "piper_bridge"}:
        raise ValueError(
            f"tailrl_controller_backend must be 'unavailable' or 'piper_bridge', got {cfg.tailrl_controller_backend!r}"
        )
    return backend


def _environment_command_topics(cfg: RunnerConfig) -> tuple[str, str]:
    """Return the only topics on which this process may publish commands."""

    if cfg.tailrl_collection and _normalized_controller_backend(cfg) == "piper_bridge":
        return cfg.tailrl_policy_target_left_topic, cfg.tailrl_policy_target_right_topic
    return cfg.cmd_left_topic, cfg.cmd_right_topic


def _build_controller_adapter(cfg: RunnerConfig) -> _collection.ControllerAdapter:
    """Pure, non-connecting adapter factory with a lazy Piper import."""

    if not cfg.tailrl_collection:
        return _collection.UnavailableControllerAdapter("TailRL collection is disabled")
    backend = _normalized_controller_backend(cfg)
    if backend == "unavailable":
        return _collection.UnavailableControllerAdapter()
    if cfg.dry_run:
        raise ValueError(
            "tailrl_controller_backend='piper_bridge' is forbidden with dry_run; "
            "use the unavailable or an explicitly injected mock adapter"
        )

    # Deliberately lazy: ordinary eval and CPU-only dry runs must not import or
    # initialize any Piper bridge implementation.
    from openpi.training.tailrl.piper_controller import PiperBridgeControllerAdapter
    from openpi.training.tailrl.piper_controller import PiperControllerConfig

    controller_cfg = PiperControllerConfig(
        host=cfg.tailrl_piper_bridge_host,
        port=cfg.tailrl_piper_bridge_port,
        active_sides=tuple(cfg.tailrl_piper_active_sides),
        connect_timeout_seconds=cfg.tailrl_piper_connect_timeout,
        status_timeout_seconds=cfg.tailrl_piper_status_timeout,
        human_command_timeout_seconds=cfg.tailrl_piper_human_command_timeout,
        allow_policy_return=cfg.tailrl_piper_allow_policy_return,
        policy_target_left_topic=cfg.tailrl_policy_target_left_topic,
        policy_target_right_topic=cfg.tailrl_policy_target_right_topic,
        reset_target_left_topic=cfg.tailrl_reset_target_left_topic,
        reset_target_right_topic=cfg.tailrl_reset_target_right_topic,
        reset_applied_topic=cfg.tailrl_reset_applied_topic,
        puppet_command_left_topic=cfg.cmd_left_topic,
        puppet_command_right_topic=cfg.cmd_right_topic,
    )
    return PiperBridgeControllerAdapter(controller_cfg)


def _safe_filename_part(text: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in str(text).strip())
    return (cleaned.strip("._-") or "eval")[:160]


def _compact_state_vector(value: Any, *, max_values: int = 512) -> dict[str, Any]:
    """Return JSON-safe state values without accidentally expanding image tensors."""

    array = np.asarray(value)
    summary: dict[str, Any] = {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
    }
    if array.dtype != object and array.size <= max_values:
        summary["values"] = array.reshape(-1).tolist()
    return summary


def _build_observation_audit_reference(
    raw_obs: dict[str, Any],
    *,
    step: int,
    model_input_log_path: pathlib.Path | None,
    inference_index: int,
    model_state: Any | None,
    video_frame_index: int | None,
) -> dict[str, Any]:
    """Build a compact observation record that references, but never embeds, camera pixels."""

    images = raw_obs.get("images") or {}
    state: dict[str, Any] = {}
    for key in ("qpos", "qvel"):
        if key in raw_obs:
            state[key] = _compact_state_vector(raw_obs[key])
    if model_state is not None:
        state["model_state"] = _compact_state_vector(model_state)

    sidecar = None
    if model_input_log_path is not None:
        sidecar = {
            "path": str(model_input_log_path),
            "artifact": model_input_log_path.name,
            "record_type": "vla_input",
            "step": int(step),
            "inference_index": int(inference_index),
        }
    return {
        "schema_version": "tailrl_observation_ref_v1",
        "step": int(step),
        "sidecar": sidecar,
        "video_frame_index": None if video_frame_index is None else int(video_frame_index),
        "state": state,
        "images": {
            str(key): {
                "shape": list(np.asarray(value).shape),
                "dtype": str(np.asarray(value).dtype),
            }
            for key, value in images.items()
        },
    }


def _tailrl_session_status(session: _collection.TailRLCollectionSession) -> dict[str, Any]:
    """Return UI-facing state without conflating autonomous and physical endings."""

    snapshot = session.snapshot()
    machine = session.state_machine
    attempt_interventions = tuple(
        item for item in machine.interventions if item.attempt_number == snapshot.attempt_number
    )
    intervention = attempt_interventions[-1] if attempt_interventions else None
    boundary = machine.autonomous_boundary
    end_event = machine.end_event
    return {
        "state": snapshot.state.value,
        "stable_state": snapshot.stable_state.value,
        "attempt_number": snapshot.attempt_number,
        "attempt_active": snapshot.attempt_active,
        "pending_request_id": snapshot.pending_request_id,
        "controller_available": snapshot.controller_available,
        "controller_status": snapshot.controller_status,
        "terminal_annotation_pending": snapshot.terminal_annotation_pending,
        "autonomous_boundary_sealed": boundary is not None,
        "autonomous_boundary_reason": None if boundary is None else boundary.reason.value,
        "autonomous_boundary_timestamp": None if boundary is None else boundary.timestamp,
        "physical_episode_active": snapshot.attempt_active,
        "physical_end_reason": None if end_event is None else end_event.reason.value,
        "ever_intervened": machine.ever_intervened,
        "intervention_id": None if intervention is None else intervention.intervention_id,
        "intervention_active": (
            intervention is not None and machine.active_intervention_id == intervention.intervention_id
        ),
        "correction_valid": None if intervention is None else intervention.correction_valid,
        "correction_exclusion_reason": None if intervention is None else intervention.exclusion_reason,
        "round_id": snapshot.round_id,
        "policy_version": snapshot.policy_version,
        "groups_used": snapshot.groups_used,
        "groups_per_round": snapshot.groups_per_round,
        "group_id": snapshot.group_id,
        "group_reserved_members": snapshot.group_reserved_members,
        "group_size": snapshot.group_size,
        "episode_id": snapshot.episode_id,
        "initial_config_id": snapshot.initial_config_id,
        "member_index": snapshot.member_index,
        "scoring_version": snapshot.scoring_version,
        "autonomous_boundary_observation_ref": snapshot.autonomous_boundary_observation_ref,
    }


def _accept_tailrl_policy_action(
    session: _collection.TailRLCollectionSession,
    result: Mapping[str, Any],
) -> tuple[dict[str, int | str], dict[str, Any]]:
    """Validate/record one brokered action before it is allowed to reach hardware."""

    try:
        broker_metadata = result["action_chunk_broker"]
        tailrl = result["tailrl"]
        observation_ref = result["_tailrl_observation_ref"]
    except KeyError as exc:
        raise TailRLCollectionProtocolError(
            f"TailRL POLICY result is missing required top-level field {exc.args[0]!r}"
        ) from exc
    if not isinstance(broker_metadata, Mapping):
        raise TailRLCollectionProtocolError("action_chunk_broker metadata must be a mapping")
    if not isinstance(tailrl, Mapping):
        raise TailRLCollectionProtocolError("top-level tailrl response must be a mapping")
    if not isinstance(observation_ref, Mapping):
        raise TailRLCollectionProtocolError("TailRL decision is missing a lossless observation reference")
    try:
        chunk_index = broker_metadata.get("chunk_index")
        if chunk_index == 0:
            trace = tailrl.get("flow_sde_trace")
            if not isinstance(trace, Mapping):
                raise ValueError("tailrl response is missing flow_sde_trace")
            parsed_trace = _tailrl_schema.FlowSDETrace.from_dict(trace)
            if parsed_trace.decision_id != tailrl.get("decision_id"):
                raise ValueError("flow_sde_trace decision_id differs from top-level tailrl decision_id")
            for field in (
                "preprocessing_version",
                "action_normalization_id",
                "sampler_version",
                "observation_timestamp",
            ):
                if getattr(parsed_trace, field) != tailrl.get(field):
                    raise ValueError(f"flow_sde_trace {field} differs from top-level tailrl metadata")
            identity = session.current_identity
            if identity is None:
                raise RuntimeError("TailRL policy result arrived without an active attempt identity")
            _observation_codec.LosslessObservationStore.load_verified(
                observation_ref,
                expected_identity=identity.log_context(),
            )
            decision_id = session.record_policy_decision(
                tailrl,
                observation_ref=observation_ref,
                chunk_metadata=broker_metadata,
            )
        else:
            decision_id = session.validate_policy_step(
                tailrl,
                chunk_metadata=broker_metadata,
                observation_ref=observation_ref,
            )
    except Exception as exc:
        raise TailRLCollectionProtocolError(f"invalid TailRL policy decision: {exc}") from exc
    return (
        {
            "decision_id": decision_id,
            "chunk_id": broker_metadata["chunk_id"],
            "chunk_index": broker_metadata["chunk_index"],
            "generation": broker_metadata["generation"],
        },
        dict(observation_ref),
    )


class _VideoRecorder:
    """Asynchronous RGB frame writer for VS Code-compatible H.264 MP4."""

    def __init__(
        self,
        path: pathlib.Path,
        fps: float,
        frame_size: Optional[tuple[int, int]] = None,
    ) -> None:
        self.path = path
        self._fps = float(fps)
        self._frame_size = tuple(frame_size) if frame_size is not None else None
        self._queue: queue.Queue[Optional[np.ndarray]] = queue.Queue(maxsize=256)
        self._thread = threading.Thread(target=self._run, daemon=True, name="eval-video-writer")
        self._proc: Optional[subprocess.Popen] = None
        self._dropped = 0
        self._error = ""

    def start(self) -> None:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg not found; cannot write VS Code-compatible MP4")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._thread.start()

    def write(self, frame_rgb: Optional[np.ndarray]) -> None:
        if frame_rgb is None:
            return
        arr = np.asarray(frame_rgb)
        if arr.ndim != 3 or arr.shape[2] != 3:
            return
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        try:
            self._queue.put_nowait(arr.copy())
        except queue.Full:
            self._dropped += 1

    def stop(self) -> int:
        while True:
            try:
                self._queue.put_nowait(None)
                break
            except queue.Full:
                try:
                    self._queue.get_nowait()
                    self._dropped += 1
                except queue.Empty:
                    pass
        self._thread.join(timeout=10.0)
        if self._thread.is_alive():
            self._error = "video writer did not finish within 10 seconds"
            self._terminate_process()
        return self._dropped

    @property
    def error(self) -> str:
        return self._error

    def _start_ffmpeg(self, frame_shape: tuple[int, int, int]) -> None:
        if self._frame_size is not None:
            h, w = self._frame_size
        else:
            h, w = frame_shape[:2]
            self._frame_size = (h, w)
        fps = max(1.0, self._fps)
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            f"{fps:.3f}",
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv444p",
            "-movflags",
            "+faststart",
            str(self.path),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    @staticmethod
    def _fit_frame_to_size(frame: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
        target_h, target_w = target_shape
        src_h, src_w = frame.shape[:2]
        if (src_h, src_w) == (target_h, target_w):
            return frame
        out = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        copy_h = min(src_h, target_h)
        copy_w = min(src_w, target_w)
        src_y0 = max(0, (src_h - target_h) // 2)
        src_x0 = max(0, (src_w - target_w) // 2)
        dst_y0 = max(0, (target_h - src_h) // 2)
        dst_x0 = max(0, (target_w - src_w) // 2)
        out[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = frame[
            src_y0 : src_y0 + copy_h,
            src_x0 : src_x0 + copy_w,
        ]
        return out

    def _finish_process(self) -> None:
        proc = self._proc
        if proc is None:
            return
        stderr = b""
        try:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            returncode = proc.wait(timeout=10.0)
            stderr = proc.stderr.read() if proc.stderr is not None else b""
        except subprocess.TimeoutExpired:
            self._error = "ffmpeg did not exit within 10 seconds"
            self._terminate_process()
            return
        finally:
            self._proc = None
        if returncode != 0:
            detail = stderr.decode("utf-8", errors="replace").strip()
            self._error = f"ffmpeg exited with code {returncode}"
            if detail:
                self._error += f": {detail[-500:]}"

    def _terminate_process(self) -> None:
        proc = self._proc
        if proc is None or proc.poll() is not None:
            self._proc = None
            return
        proc.terminate()
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2.0)
        self._proc = None

    def _run(self) -> None:
        try:
            while True:
                frame = self._queue.get()
                if frame is None:
                    break
                if self._frame_size is not None:
                    frame = self._fit_frame_to_size(frame, self._frame_size)
                if self._proc is None:
                    self._start_ffmpeg(frame.shape)
                if self._proc.stdin is None:
                    self._error = "ffmpeg stdin is not available"
                    break
                try:
                    self._proc.stdin.write(np.ascontiguousarray(frame).tobytes())
                except BrokenPipeError:
                    self._error = "ffmpeg pipe closed while writing video frames"
                    break
                if self._proc.poll() is not None:
                    self._error = f"ffmpeg exited early with code {self._proc.returncode}"
                    break
        except Exception as e:  # noqa: BLE001
            self._error = f"video writer failed: {e}"
        finally:
            self._finish_process()


class _MultiCameraVideoRecorder:
    """Samples one observation stream and writes selected cameras to MP4s."""

    def __init__(
        self,
        paths: Dict[str, pathlib.Path],
        fps: float,
        obs_provider: Callable[[], Optional[dict]],
        obs_callback: Callable[[dict], None],
        *,
        camera_keys: Dict[str, str],
    ) -> None:
        self.paths = dict(paths)
        self._fps = max(1.0, float(fps))
        self._obs_provider = obs_provider
        self._obs_callback = obs_callback
        self._camera_keys = dict(camera_keys)
        self._writers = {name: _VideoRecorder(path=self.paths[name], fps=self._fps) for name in self._camera_keys}
        self._stop_evt = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="eval-video-sampler")
        self._lock = threading.Lock()
        self._started = False
        self._stopped = False
        self._dropped: Dict[str, int] = {name: 0 for name in self._camera_keys}
        self._sampler_error = ""
        self._frame_count = 0

    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            started: list[_VideoRecorder] = []
            try:
                for writer in self._writers.values():
                    writer.start()
                    started.append(writer)
            except Exception:
                for writer in started:
                    try:
                        writer.stop()
                    except Exception:  # noqa: BLE001
                        pass
                raise
            self._started = True
            self._thread.start()

    def stop(self) -> Dict[str, int]:
        with self._lock:
            if self._stopped:
                return dict(self._dropped)
            self._stopped = True
            started = self._started
        if not started:
            return dict(self._dropped)
        self._stop_evt.set()
        self._thread.join(timeout=5.0)
        if self._thread.is_alive():
            self._sampler_error = "video sampler did not finish within 5 seconds"
        self._dropped = {name: writer.stop() for name, writer in self._writers.items()}
        return dict(self._dropped)

    @property
    def error(self) -> str:
        parts = [self._sampler_error]
        parts.extend(f"{name}: {writer.error}" for name, writer in self._writers.items() if writer.error)
        return "; ".join(part for part in parts if part)

    @property
    def writer_errors(self) -> Dict[str, str]:
        return {name: writer.error for name, writer in self._writers.items() if writer.error}

    @property
    def sampler_error(self) -> str:
        return self._sampler_error

    @property
    def video_frame_count(self) -> int:
        return self._frame_count

    def _run(self) -> None:
        period = 1.0 / self._fps
        next_tick = time.monotonic()
        last_frames: Dict[str, np.ndarray] = {}

        while not self._stop_evt.is_set():
            try:
                obs = self._obs_provider()
                if obs is not None:
                    self._obs_callback(obs)
                    images = obs.get("images") or {}
                    for name, camera_key in self._camera_keys.items():
                        frame = images.get(camera_key)
                        if frame is not None:
                            last_frames[name] = frame
            except Exception as e:  # noqa: BLE001
                if not self._sampler_error:
                    self._sampler_error = f"video sampler failed to read observation: {e}"

            for name, frame in last_frames.items():
                self._writers[name].write(frame)
            if last_frames:
                self._frame_count += 1

            next_tick += period
            delay = next_tick - time.monotonic()
            if delay <= 0:
                next_tick = time.monotonic()
                continue
            self._stop_evt.wait(delay)


class _StepInputLogger:
    """Append-only JSONL logger for each control step.

    The logger keeps a single per-run MP4 for subgoal images instead of
    writing one JPG per inference. The JSONL trace is written once per
    control step so it matches the runtime step count rather than the
    chunked policy-inference cadence.
    """

    def __init__(self, path: pathlib.Path, artifact_prefix: str, video_fps: float) -> None:
        self.path = path
        self._artifact_prefix = artifact_prefix
        self._video_fps = max(1.0, float(video_fps))
        self._fh = None
        self._lock = threading.Lock()
        self._closed = False
        self._error = ""
        self._subgoal_video_path = self.path.parent / f"{artifact_prefix}_subgoal.mp4"
        self._subgoal_recorder: Optional[_VideoRecorder] = None
        self._subgoal_frames = 0
        self._subgoal_error = ""
        self._subgoal_camera_order: list[str] = []
        self._subgoal_tile_sizes: Dict[str, tuple[int, int]] = {}
        self._subgoal_tile_offsets: Dict[str, tuple[int, int]] = {}
        self._subgoal_canvas_shape: Optional[tuple[int, int]] = None
        self._subgoal_frame_index: Optional[int] = None

    def start(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("w", encoding="utf-8")

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._fh is not None:
                self._fh.close()
                self._fh = None
            recorder = self._subgoal_recorder
            self._subgoal_recorder = None
        if recorder is not None:
            try:
                dropped = recorder.stop()
            except Exception as e:  # noqa: BLE001
                self._subgoal_error = f"failed to stop subgoal video recorder: {e}"
            else:
                if recorder.error:
                    self._subgoal_error = recorder.error
                if dropped and not self._subgoal_error:
                    self._subgoal_error = f"{dropped} subgoal frames dropped"

    @property
    def error(self) -> str:
        return self._error

    @property
    def subgoal_video_path(self) -> pathlib.Path:
        return self._subgoal_video_path

    @property
    def subgoal_frame_count(self) -> int:
        return self._subgoal_frames

    @property
    def subgoal_error(self) -> str:
        return self._subgoal_error

    @property
    def subgoal_frame_index(self) -> Optional[int]:
        return self._subgoal_frame_index

    def record_subgoal_images(self, payload: Dict[str, Any]) -> Optional[int]:
        subgoal_images = payload.get("subgoal_images") or {}
        if not subgoal_images:
            return None

        frame = self._compose_subgoal_frame(subgoal_images)
        if frame is None:
            return None

        with self._lock:
            frame_index = self._subgoal_frames
            recorder = self._subgoal_recorder
            if recorder is None:
                try:
                    recorder = _VideoRecorder(
                        path=self._subgoal_video_path,
                        fps=self._video_fps,
                        frame_size=frame.shape[:2],
                    )
                    recorder.start()
                except Exception as e:  # noqa: BLE001
                    self._subgoal_error = f"failed to start subgoal video recorder: {e}"
                    return None
                self._subgoal_recorder = recorder
            self._subgoal_frames += 1
            self._subgoal_frame_index = frame_index

        try:
            recorder.write(frame)
        except Exception as e:  # noqa: BLE001
            self._subgoal_error = f"failed to write subgoal video frame: {e}"
        return frame_index

    def log_step(
        self,
        payload: Dict[str, Any],
        raw_obs: Dict[str, Any],
        *,
        step: int,
        inference_index: int,
        mode: str,
        runtime_snapshot: Dict[str, Any],
        cfg: RunnerConfig,
        frame_index: Optional[int],
        video_frame_index: Optional[int] = None,
    ) -> None:
        state = np.asarray(payload.get("state", []), dtype=np.float32).reshape(-1)
        images = payload.get("images") or {}
        raw_images = (raw_obs.get("images") or {}) if isinstance(raw_obs, dict) else {}
        subgoal_images = payload.get("subgoal_images") or {}
        entry = {
            "type": "vla_input",
            "inference_index": int(inference_index),
            "step": int(step),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "timestamp_unix": time.time(),
            "mode": mode,
            "text_prompt": str(payload.get("prompt", "") or ""),
            "state": state.tolist(),
            "state_shape": list(state.shape),
            "image_keys": list(images.keys()),
            "image_shapes": {str(k): list(np.asarray(v).shape) for k, v in images.items()},
            "subgoal_image_keys": list(subgoal_images.keys()),
            "subgoal_image_shapes": {str(k): list(np.asarray(v).shape) for k, v in subgoal_images.items()},
            "frame_index": None if frame_index is None else int(frame_index),
            "subgoal_frame_index": None if frame_index is None else int(frame_index),
            "video_frame_index": None if video_frame_index is None else int(video_frame_index),
            "subgoal_image_paths": {},
            "subgoal_video_path": str(self._subgoal_video_path) if subgoal_images else "",
            "subgoal_video_frames": int(self._subgoal_frames),
            "raw_image_shapes": {str(k): list(np.asarray(v).shape) for k, v in raw_images.items()},
            "runtime": {
                "task": runtime_snapshot.get("task", ""),
                "subtask_key": runtime_snapshot.get("subtask_key"),
                "subtask_label": runtime_snapshot.get("subtask_label", ""),
                "traj_text": runtime_snapshot.get("traj_text", ""),
                "manual_traj_override": bool(runtime_snapshot.get("manual_traj_override", False)),
                "waiting_for_subtask_input": bool(runtime_snapshot.get("waiting_for_subtask_input", False)),
            },
            "config": {
                "action_horizon": int(cfg.action_horizon),
                "max_hz": float(cfg.max_hz),
                "video_fps": float(cfg.video_fps),
                "json_step_frequency": 1,
            },
        }
        line = json.dumps(entry, ensure_ascii=False, sort_keys=True)
        with self._lock:
            if self._closed or self._fh is None:
                return
            self._fh.write(line + "\n")
            self._fh.flush()

    def _compose_subgoal_frame(self, subgoal_images: Dict[str, Any]) -> Optional[np.ndarray]:
        frames: Dict[str, np.ndarray] = {}
        for cam, image in subgoal_images.items():
            arr = self._to_hwc_rgb(image)
            if arr.ndim != 3 or arr.shape[2] != 3:
                continue
            frames[str(cam)] = arr
        if not frames:
            return None

        if not self._subgoal_camera_order:
            self._initialize_subgoal_layout(frames)

        assert self._subgoal_canvas_shape is not None
        ordered_frames: list[np.ndarray] = []
        for cam in self._subgoal_camera_order:
            tile_h, tile_w = self._subgoal_tile_sizes[cam]
            frame = frames.get(cam)
            if frame is None:
                tile = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
            else:
                tile = self._fit_frame_to_tile(frame, (tile_h, tile_w))
            ordered_frames.append(tile)

        canvas_h, canvas_w = self._subgoal_canvas_shape
        canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
        for cam, tile in zip(self._subgoal_camera_order, ordered_frames):
            x0, y0 = self._subgoal_tile_offsets[cam]
            tile_h, tile_w = self._subgoal_tile_sizes[cam]
            canvas[y0 : y0 + tile_h, x0 : x0 + tile_w] = tile
        return canvas

    def _initialize_subgoal_layout(self, frames: Dict[str, np.ndarray]) -> None:
        self._subgoal_camera_order = sorted(frames.keys())
        self._subgoal_tile_sizes = {cam: frames[cam].shape[:2] for cam in self._subgoal_camera_order}
        canvas_h = max(h for h, _ in self._subgoal_tile_sizes.values())
        canvas_w = sum(w for _, w in self._subgoal_tile_sizes.values())
        self._subgoal_canvas_shape = (canvas_h, canvas_w)
        self._subgoal_tile_offsets = {}
        x0 = 0
        for cam in self._subgoal_camera_order:
            tile_h, tile_w = self._subgoal_tile_sizes[cam]
            y0 = (canvas_h - tile_h) // 2
            self._subgoal_tile_offsets[cam] = (x0, y0)
            x0 += tile_w

    @staticmethod
    def _to_hwc_rgb(image: Any) -> np.ndarray:
        arr = np.asarray(image)
        if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
            arr = np.transpose(arr, (1, 2, 0))
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 3 and arr.shape[2] == 1:
            arr = arr[:, :, 0]
        return arr

    @staticmethod
    def _fit_frame_to_tile(frame: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
        target_h, target_w = target_shape
        src_h, src_w = frame.shape[:2]
        if (src_h, src_w) == (target_h, target_w):
            return frame
        out = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        copy_h = min(src_h, target_h)
        copy_w = min(src_w, target_w)
        src_y0 = max(0, (src_h - target_h) // 2)
        src_x0 = max(0, (src_w - target_w) // 2)
        dst_y0 = max(0, (target_h - src_h) // 2)
        dst_x0 = max(0, (target_w - src_w) // 2)
        out[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = frame[
            src_y0 : src_y0 + copy_h,
            src_x0 : src_x0 + copy_w,
        ]
        return out


class _BrokerAdapter:
    """Adapts ``ModeHandler.build_obs`` -> ``BasePolicy.infer`` for the broker.

    Also intercepts the obs payload to support the "Dump model inputs"
    feature: when the runner sets ``_pending_dump`` we save a copy of the
    *exact* dict that goes onto the wire (state, processed images,
    prompt, and any subgoal_images) into a per-step subdirectory.
    """

    def __init__(self, ws_policy, handler, handler_lock, runtime, runner) -> None:
        self._ws_policy = ws_policy
        self._handler = handler
        self._handler_lock = handler_lock
        self._runtime = runtime
        self._runner = runner

    def set_handler(self, handler) -> None:
        self._handler = handler

    def infer(self, raw_obs):
        with self._handler_lock:
            payload = self._handler.build_obs(raw_obs, self._runtime)
        if self._runner._tailrl_session is not None and "capture_timing" in payload:
            raise TailRLCollectionProtocolError(
                "capture_timing is audit-only and must not enter the policy/model payload"
            )
        # Dump-on-demand: cheap snapshot of the post-repack payload + raw frames.
        if self._runner._pending_dump:
            try:
                self._runner._dump_payload(payload, raw_obs)
            except Exception as e:  # noqa: BLE001
                logger.warning("Input dump failed: %s", e)
            self._runner._pending_dump = False
        inference_index = None
        try:
            inference_index = self._runner._cache_latest_model_input(payload, raw_obs)
        except Exception as e:  # noqa: BLE001
            logger.warning("Input log failed: %s", e)
        observation_ref = None
        if self._runner._tailrl_session is not None:
            if inference_index is None:
                raise TailRLCollectionProtocolError(
                    "TailRL collection could not assign an inference index to the wire payload"
                )
            observation_ref = self._runner._write_policy_observation_artifact(
                payload,
                raw_obs=raw_obs,
                inference_index=inference_index,
            )
        result = self._ws_policy.infer(payload)
        if observation_ref is not None:
            result = dict(result)
            result["_tailrl_observation_ref"] = observation_ref
        return result

    def reset(self):
        self._ws_policy.reset()


# ---------------------------------------------------------------------------
class EvalRunner:
    """Drives the eval loop. All robot/network I/O happens on the worker thread.

    Public API is **thread-safe** and intended to be called from a Qt GUI:

      * ``connect()``         - bring up the ROS env + WS policy (blocking).
      * ``set_handler(h)``    - swap the mode handler hot.
      * ``start()/pause()/resume()/stop()`` - control the inference loop.
      * ``request_reset()``   - "回零" / Return-To-Zero button. Works whether
                                the loop is running, paused, or idle.
      * ``request_dump()``    - save the next model input to disk.
      * ``latest_obs()``      - thread-safe snapshot of the most recent raw
                                observation (for the GUI camera view).
    """

    def __init__(
        self,
        cfg: RunnerConfig,
        runtime: _modes.RuntimeState,
        handler: _modes.ModeHandler,
        on_event: Optional[Callable[[str, dict], None]] = None,
        controller_adapter: Optional[_collection.ControllerAdapter] = None,
    ) -> None:
        self._cfg = cfg
        self._runtime = runtime
        self._handler = handler
        self._handler_lock = threading.Lock()
        self._on_event = on_event or (lambda kind, payload: None)
        # Construction is side-effect free.  The configured bridge adapter is
        # created lazily in connect(), after GUI fields have been copied into
        # RunnerConfig, and is connected only for an enabled TailRL session.
        self._controller_adapter = controller_adapter
        self._controller_connected = False
        self._controller_connect_attempted = False
        self._controller_held = False
        self._controller_hold_audit_sealed = False
        self._piper_policy_paused = False
        self._retired_bridge_epoch_seal: Optional[dict[str, Any]] = None
        self._connected = False
        self._connect_metadata: Optional[dict] = None
        self._lifecycle_lock = threading.RLock()
        self._last_controller_status_signature: Optional[tuple[Any, ...]] = None

        self._env = None
        self._policy = None
        self._broker: Optional[_broker.ActionChunkBroker] = None
        self._tailrl_session: Optional[_collection.TailRLCollectionSession] = None
        self._tailrl_observation_store: Optional[_observation_codec.LosslessObservationStore] = None
        self._tailrl_log_path: Optional[pathlib.Path] = None
        self._tailrl_observation_dir: Optional[pathlib.Path] = None

        self._thread: Optional[threading.Thread] = None
        self._running = threading.Event()
        self._stop_evt = threading.Event()
        self._reset_evt = threading.Event()
        self._manual_control_evt = threading.Event()
        self._replan_evt = threading.Event()
        self._tailrl_transition_hold_evt = threading.Event()
        self._tailrl_requests: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()

        # Guarantees we never call env.reset() and env.step() concurrently.
        self._env_lock = threading.Lock()
        # Serialises only the physical command boundary, not inference.  A
        # takeover request holds this lock while it freezes its boundary and
        # submits the controller request; the run loop holds it from the final
        # state re-check through hardware publication and durable step
        # logging.  Therefore either a whole POLICY command precedes the
        # frozen boundary, or the takeover wins and that command is discarded.
        #
        # Lock order is command_boundary -> session/env.  No path may acquire
        # this lock while already holding the session or environment lock.
        self._command_boundary_lock = threading.RLock()

        self._latest_obs: Optional[dict] = None
        self._obs_lock = threading.Lock()
        self._step_count = 0

        self._pending_dump = False
        self._dump_counter = 0
        self._input_log_counter = 0
        self._artifact_lock = threading.Lock()
        self._video_recorder: Optional[_MultiCameraVideoRecorder] = None
        self._input_logger: Optional[_StepInputLogger] = None
        self._latest_model_payload: Optional[Dict[str, Any]] = None
        self._latest_model_raw_obs: Optional[Dict[str, Any]] = None
        self._latest_model_inference_index = -1
        self._latest_model_frame_index: Optional[int] = None
        self._tailrl_boundary_preview_ref: Optional[dict[str, Any]] = None
        self._tailrl_boundary_preview_image: Optional[np.ndarray] = None
        self._tailrl_pending_takeover_boundary_ref: Optional[dict[str, Any]] = None

    # ------------------------------------------------------------------ #
    def connect(self) -> dict:
        """Bring up websocket policy + ROS env. Returns the server metadata."""
        with self._lifecycle_lock:
            if self._connected and self._connect_metadata is not None:
                return dict(self._connect_metadata)
            if (
                self._cfg.tailrl_collection
                and _normalized_controller_backend(self._cfg) == "piper_bridge"
                and self._cfg.dry_run
            ):
                raise ValueError("the real Piper bridge controller is forbidden with dry_run")
            if self._controller_adapter is None:
                self._controller_adapter = _build_controller_adapter(self._cfg)

        self._on_event("info", {"msg": f"Connecting to policy server {self._cfg.host}:{self._cfg.port} ..."})
        try:
            self._policy = _ws.WebsocketClientPolicy(host=self._cfg.host, port=self._cfg.port)
            metadata = self._policy.get_server_metadata()
            self._on_event("info", {"msg": f"Server metadata: {metadata}"})

            policy_version = None
            tailrl_protocol = None
            if self._cfg.tailrl_collection:
                tailrl_protocol = _validate_tailrl_server_metadata(metadata)
                policy_version = tailrl_protocol["policy_version"]
                expected_execution_horizon = int(tailrl_protocol["tailrl_max_executed_action_horizon"])
                if (
                    isinstance(self._cfg.action_horizon, bool)
                    or not isinstance(self._cfg.action_horizon, int)
                    or self._cfg.action_horizon != expected_execution_horizon
                ):
                    raise TailRLCollectionProtocolError(
                        "TailRL collection action_horizon must exactly match the locked server "
                        f"execution horizon {expected_execution_horizon}"
                    )
                round_id = self._cfg.tailrl_round_id.strip()
                if not round_id:
                    round_id = f"round-{time.strftime('%Y%m%d_%H%M%S')}-{uuid.uuid4().hex[:8]}"
                    self._cfg.tailrl_round_id = round_id

            from examples.aloha_real import piper_real_env as _real

            command_left_topic, command_right_topic = _environment_command_topics(self._cfg)
            self._on_event("info", {"msg": "Initialising Piper ROS env ..."})
            self._env = _real.make_real_env(
                init_node=True,
                reset_position=metadata.get("reset_pose"),
                img_front_topic=self._cfg.img_front_topic,
                img_left_topic=self._cfg.img_left_topic,
                img_right_topic=self._cfg.img_right_topic,
                joint_left_topic=self._cfg.joint_left_topic,
                joint_right_topic=self._cfg.joint_right_topic,
                cmd_left_topic=command_left_topic,
                cmd_right_topic=command_right_topic,
                topic_wait_timeout=self._cfg.topic_wait_timeout,
                ros_disable_signals=True,
                gripper_open=self._cfg.gripper_open,
                gripper_close=self._cfg.gripper_close,
                reset_move_time=self._cfg.reset_move_time,
                dry_run=self._cfg.dry_run,
                require_policy_applied_ack=(
                    self._cfg.tailrl_collection and _normalized_controller_backend(self._cfg) == "piper_bridge"
                ),
                reset_target_left_topic=self._cfg.tailrl_reset_target_left_topic,
                reset_target_right_topic=self._cfg.tailrl_reset_target_right_topic,
                reset_applied_topic=self._cfg.tailrl_reset_applied_topic,
                require_reset_applied_ack=(
                    self._cfg.tailrl_collection and _normalized_controller_backend(self._cfg) == "piper_bridge"
                ),
                expected_active_master_sides=tuple(self._cfg.tailrl_piper_active_sides),
            )

            if self._cfg.tailrl_collection:
                connect_controller = getattr(self._controller_adapter, "connect", None)
                if callable(connect_controller):
                    self._on_event("info", {"msg": "Connecting TailRL controller adapter ..."})
                    self._controller_connect_attempted = True
                    connect_controller()
                    self._controller_connected = True
                    self._piper_policy_paused = False

            adapter = _BrokerAdapter(self._policy, self._handler, self._handler_lock, self._runtime, self)
            self._broker = _broker.ActionChunkBroker(policy=adapter, action_horizon=self._cfg.action_horizon)

            if self._cfg.tailrl_collection:
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                log_path = pathlib.Path(self._cfg.tailrl_log_dir) / (
                    f"tailrl_collection_{_safe_filename_part(self._cfg.tailrl_round_id)}_"
                    f"{timestamp}_{uuid.uuid4().hex[:8]}.jsonl"
                )
                observation_root = (
                    pathlib.Path(self._cfg.tailrl_log_dir).resolve()
                    / "observations"
                    / _safe_filename_part(self._cfg.tailrl_round_id)
                )
                self._tailrl_observation_store = _observation_codec.LosslessObservationStore(observation_root)
                self._tailrl_log_path = log_path.resolve()
                self._tailrl_observation_dir = observation_root
                self._tailrl_session = _collection.TailRLCollectionSession(
                    broker=self._broker,
                    controller=self._controller_adapter,
                    logger=_collection.JsonlCollectionLogger(log_path),
                    round_id=self._cfg.tailrl_round_id,
                    policy_version=policy_version,
                    group_size=self._cfg.tailrl_group_size,
                    groups_per_round=self._cfg.tailrl_groups_per_round,
                    protocol_metadata=tailrl_protocol,
                    scoring_version=self._cfg.tailrl_scoring_version,
                )
                self._emit_tailrl_status("TailRL controller and collection session connected.")

            initial_observation = self._env.get_observation()
            if self._cfg.tailrl_collection:
                self._tailrl_capture_timing(initial_observation)
            with self._obs_lock:
                self._latest_obs = initial_observation
            with self._lifecycle_lock:
                self._connected = True
                self._connect_metadata = dict(metadata)
            return metadata
        except Exception:
            # connect() is transactional: a failed bridge handshake must not
            # leave either a controller socket or ROS publishers alive.
            if self._tailrl_session is not None:
                try:
                    self._tailrl_session.close()
                except Exception as close_exc:  # noqa: BLE001
                    logger.warning("TailRL session cleanup after connect failure failed: %s", close_exc)
                self._tailrl_session = None
            self._close_controller_adapter()
            self._close_env()
            raise

    # ------------------------------------------------------------------ #
    def set_handler(self, handler: _modes.ModeHandler) -> None:
        with self._handler_lock:
            self._handler = handler
            self._handler.reset()
            if self._broker is not None:
                if self._tailrl_session is not None:
                    self._tailrl_session.cancel_active_policy_decision(reason="mode_changed")
                self._broker.reset()
                adapter = self._broker._policy
                if isinstance(adapter, _BrokerAdapter):
                    adapter.set_handler(handler)
        self._on_event("mode_changed", {"mode": handler.name})

    # ------------------------------------------------------------------ #
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        with self._command_boundary_lock:
            try:
                if self._tailrl_session is not None and not self._tailrl_session.snapshot().attempt_active:
                    self._assert_piper_reset_ready()
                else:
                    self._assert_piper_policy_ready()
            except _TailRLControllerSafetyError:
                return
            self._stop_evt.clear()
            self._running.set()
            self._thread = threading.Thread(target=self._run_loop, daemon=True, name="eval-runner")
            self._thread.start()

    def pause(self) -> bool:
        with self._command_boundary_lock:
            session = self._tailrl_session
            state = None if session is None else session.snapshot().state
            if self._uses_piper_bridge_controller() and state is _ControlState.POLICY:
                if not self._pause_piper_policy("operator paused during POLICY control"):
                    return False
            elif not self._hold_independent_controller("operator paused during HUMAN control"):
                return False
            self._running.clear()
            if session is not None:
                self._cancel_tailrl_policy_work("operator_paused")
        self._runtime.wake_subtask_waiters()
        return True

    def resume(self) -> bool:
        with self._command_boundary_lock:
            if self._controller_held:
                self._on_event(
                    "error",
                    {"msg": "Cannot resume: the independent controller is held; restart/reconnect the bridge."},
                )
                return False
            if self._tailrl_session is not None and not self._tailrl_session.snapshot().attempt_active:
                self._on_event(
                    "error",
                    {"msg": "Cannot resume an ended TailRL attempt; confirm reset and start a new attempt."},
                )
                return False
            if not self._resume_piper_policy_with_current_pose("operator resume"):
                return False
            self._running.set()
            return True

    def stop(self) -> None:
        # If the bridge owns the HUMAN servo loop, stop it before waiting for
        # the Python worker.  Adapter close remains the final fail-safe below.
        with self._command_boundary_lock:
            self._stop_evt.set()
            self._running.clear()
            self._cancel_tailrl_policy_work("runner_stopped")
            session = self._tailrl_session
            state = None if session is None else session.snapshot().state
            if self._uses_piper_bridge_controller() and state is _ControlState.POLICY:
                self._pause_piper_policy("runner stopped")
            else:
                held_and_sealed = self._hold_independent_controller("runner stopped")
                if (
                    not held_and_sealed
                    and state is _ControlState.TRANSITION
                    and getattr(self, "_controller_held", False)
                ):
                    # A transient logger/flush failure must not discard the
                    # adapter's cached terminal tail.  The second call reuses
                    # the already-proven physical hold and retries only the
                    # durable audit barrier.
                    self._hold_independent_controller("runner stopped")
        self._running.set()
        self._runtime.wake_subtask_waiters()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self._stop_active_artifacts()
        thread_stopped = self._thread is None or not self._thread.is_alive()
        if not thread_stopped:
            self._on_event("error", {"msg": "Run loop did not stop within 5s; ROS env left open."})
        # ---- full state clear so the next Start is a clean run ---- #
        self._step_count = 0
        with self._handler_lock:
            self._handler.reset()
        if self._broker is not None:
            if self._tailrl_session is not None:
                self._tailrl_session.cancel_active_policy_decision(reason="runner_stopped")
            self._broker.reset()
        if self._tailrl_session is not None and thread_stopped:
            self._tailrl_session.close()
            self._tailrl_session = None
            self._tailrl_observation_store = None
        if thread_stopped:
            # Close the out-of-process command owner before destroying its ROS
            # observation environment.  Both helpers are idempotent.
            self._close_controller_adapter()
            self._close_env()
            self._thread = None
            # A reset/end request may have lost the race with stop_evt and
            # remained queued.  Clear these gates only after the worker is
            # proven dead and the old collection session is closed, so a
            # later reconnect cannot apply an old request to a new attempt.
            self._reset_evt.clear()
            while True:
                try:
                    self._tailrl_requests.get_nowait()
                except queue.Empty:
                    break
            with self._lifecycle_lock:
                self._connected = False
                self._connect_metadata = None
        self._manual_control_evt.clear()
        self._replan_evt.clear()
        self._tailrl_transition_hold_evt.clear()
        self._tailrl_pending_takeover_boundary_ref = None
        self._runtime.clear()
        with self._artifact_lock:
            self._latest_model_payload = None
            self._latest_model_raw_obs = None
            self._latest_model_inference_index = -1
            self._latest_model_frame_index = None

    @property
    def tailrl_snapshot(self) -> Optional[_collection.CollectionSnapshot]:
        session = self._tailrl_session
        return None if session is None else session.snapshot()

    def _controller_capabilities(self) -> dict[str, Any]:
        adapter = getattr(self, "_controller_adapter", None)
        held = bool(getattr(self, "_controller_held", False))
        if adapter is None:
            return {
                "controller_available": False,
                "controller_status": "controller adapter is not configured",
                "controller_executes_human_commands": False,
                "controller_supports_policy_return": False,
                "controller_waiting_for_operator_confirmation": False,
                "controller_held": held,
            }
        try:
            available = bool(adapter.available)
        except Exception as exc:  # noqa: BLE001
            available = False
            status = f"controller availability check failed: {exc}"
        else:
            try:
                status = str(adapter.status)
            except Exception as exc:  # noqa: BLE001
                available = False
                status = f"controller status check failed: {exc}"
        try:
            executes_human = bool(adapter.executes_human_commands)
        except Exception:  # noqa: BLE001
            executes_human = False
        try:
            supports_policy_return = bool(adapter.supports_policy_return)
        except Exception:  # noqa: BLE001
            supports_policy_return = False
        try:
            waiting = bool(getattr(adapter, "waiting_for_operator_confirmation", False))
        except Exception:  # noqa: BLE001
            waiting = False
        return {
            "controller_available": available,
            "controller_status": status,
            "controller_executes_human_commands": executes_human,
            "controller_supports_policy_return": supports_policy_return,
            "controller_waiting_for_operator_confirmation": waiting,
            "controller_held": held,
        }

    @staticmethod
    def _controller_status_signature(status: Mapping[str, Any]) -> tuple[Any, ...]:
        return tuple(
            status.get(key)
            for key in (
                "controller_available",
                "controller_status",
                "controller_executes_human_commands",
                "controller_supports_policy_return",
                "controller_waiting_for_operator_confirmation",
                "controller_held",
            )
        )

    def _executes_human_commands_externally(self) -> bool:
        adapter = getattr(self, "_controller_adapter", None)
        try:
            return bool(adapter is not None and adapter.executes_human_commands)
        except Exception:  # noqa: BLE001
            return False

    def _executes_transition_commands_externally(self) -> bool:
        adapter = getattr(self, "_controller_adapter", None)
        try:
            return bool(adapter is not None and adapter.executes_transition_commands)
        except Exception:  # noqa: BLE001
            return False

    def _uses_piper_bridge_controller(self) -> bool:
        cfg = getattr(self, "_cfg", None)
        if cfg is None or not getattr(cfg, "tailrl_collection", False):
            return False
        try:
            return _normalized_controller_backend(cfg) == "piper_bridge"
        except (TypeError, ValueError):
            return False

    def _cancel_tailrl_policy_work(self, reason: str) -> None:
        session = getattr(self, "_tailrl_session", None)
        if session is not None:
            cancel_decision = getattr(session, "cancel_active_policy_decision", None)
            if callable(cancel_decision):
                cancel_decision(reason=reason)
        broker = getattr(self, "_broker", None)
        if broker is not None:
            broker.cancel_pending()

    def _latch_piper_controller_unusable(self, reason: str) -> None:
        """Permanently stop this GUI connection after an ambiguous bridge failure."""

        adapter = getattr(self, "_controller_adapter", None)
        hold = getattr(adapter, "hold", None)
        if callable(hold):
            with contextlib.suppress(Exception):
                hold(f"Piper POLICY readiness failed: {reason}")
        self._controller_held = True
        self._piper_policy_paused = False
        self._tailrl_transition_hold_evt.set()
        self._running.clear()
        self._cancel_tailrl_policy_work("piper_controller_unusable")
        self._on_event(
            "error",
            {"msg": f"Piper controller failed closed; restart/reconnect the bridge: {reason}"},
        )

    def _assert_piper_policy_ready(self) -> None:
        if not self._uses_piper_bridge_controller():
            return
        assert_ready = getattr(self._controller_adapter, "assert_policy_ready", None)
        if not callable(assert_ready):
            reason = "configured Piper adapter has no strict POLICY phase check"
            self._latch_piper_controller_unusable(reason)
            raise _TailRLControllerSafetyError(reason)
        try:
            assert_ready()
        except Exception as exc:
            self._latch_piper_controller_unusable(str(exc))
            raise _TailRLControllerSafetyError(str(exc)) from exc

    def _assert_piper_reset_ready(self) -> None:
        """Require a fresh bridge phase that can accept a reserved RESET."""

        if not self._uses_piper_bridge_controller():
            return
        assert_ready = getattr(self._controller_adapter, "assert_reset_ready", None)
        if not callable(assert_ready):
            reason = "configured Piper adapter has no strict RESET readiness check"
            self._latch_piper_controller_unusable(reason)
            raise _TailRLControllerSafetyError(reason)
        try:
            assert_ready()
        except Exception as exc:
            self._latch_piper_controller_unusable(str(exc))
            raise _TailRLControllerSafetyError(str(exc)) from exc

    def _pause_piper_policy(self, reason: str) -> bool:
        """Enter the bridge's recoverable 100 Hz POLICY hold."""

        if not self._uses_piper_bridge_controller():
            return True
        if self._piper_policy_paused:
            try:
                self._controller_adapter.assert_policy_paused()
            except Exception as exc:
                self._latch_piper_controller_unusable(str(exc))
                return False
            return True
        pause_policy = getattr(self._controller_adapter, "pause_policy", None)
        if not callable(pause_policy):
            self._latch_piper_controller_unusable("configured Piper adapter has no recoverable POLICY pause")
            return False
        try:
            pause_policy(reason)
        except Exception as exc:
            self._latch_piper_controller_unusable(str(exc))
            return False
        self._piper_policy_paused = True
        self._running.clear()
        self._cancel_tailrl_policy_work("piper_policy_paused")
        self._emit_tailrl_status(
            f"Piper POLICY paused in a 100 Hz hold ({reason}); a fresh no-motion seed is required to resume."
        )
        return True

    def _resume_piper_policy_with_current_pose(
        self,
        reason: str,
        *,
        reset_transaction: Any | None = None,
        reset_identity: Any | None = None,
    ) -> bool:
        """Seed the paused bridge without motion, then wait for its resume ACK."""

        if not self._uses_piper_bridge_controller():
            return True
        if not self._piper_policy_paused:
            try:
                self._assert_piper_policy_ready()
            except _TailRLControllerSafetyError:
                return False
            return True
        try:
            assert_paused = getattr(self._controller_adapter, "assert_policy_paused", None)
            resume_policy = getattr(self._controller_adapter, "resume_policy", None)
            if not callable(assert_paused) or not callable(resume_policy):
                raise RuntimeError("configured Piper adapter has no acknowledged POLICY resume")
            assert_paused()
            with self._env_lock:
                observation = self._env.get_observation()
                pre_seed_qpos = np.asarray(observation.get("qpos"), dtype=np.float64)
                seed, _ = _saturate_policy_grippers_for_execution(pre_seed_qpos)
                pre_seed_observation_ref = None
                if reset_transaction is not None:
                    if reset_identity is None:
                        raise RuntimeError("post-RESET POLICY resume requires the reserved attempt identity")
                    pre_seed_observation_ref = self._write_policy_resume_observation_artifact(
                        observation,
                        reset_identity,
                    )
                # In policy_paused the bridge consumes this ROS pair as a
                # resume seed but continues applying its old 100 Hz hold.  It
                # is intentionally not a rollout command and is never logged.
                publish_seed = getattr(self._env, "publish_policy_seed", None)
                if not callable(publish_seed):
                    raise RuntimeError("Piper env has no exact-token publish_policy_seed API")
                token = publish_seed(seed)
            if token is None:
                raise RuntimeError("Piper env returned no token for the no-motion POLICY seed")
            source_session = getattr(token, "source_session", None)
            source_sequence = getattr(token, "sequence", None)
            published = getattr(token, "publish_monotonic_seconds", None)
            if not isinstance(source_session, str) or not source_session.startswith(_PIPER_POLICY_SOURCE_PREFIX):
                raise RuntimeError("Piper env returned an invalid POLICY seed source session")
            if (
                isinstance(source_sequence, bool)
                or not isinstance(source_sequence, int)
                or not 1 <= source_sequence <= 2**32 - 1
            ):
                raise RuntimeError("Piper env returned an invalid POLICY seed sequence")
            if isinstance(published, bool) or not isinstance(published, int | float) or not math.isfinite(published):
                raise RuntimeError("Piper env returned an invalid POLICY seed publication timestamp")
            resume_policy(
                expected_source_session=source_session,
                expected_source_sequence=source_sequence,
            )
            self._assert_piper_policy_ready()
            if reset_transaction is not None:
                wait_applied = getattr(self._env, "wait_policy_applied", None)
                if not callable(wait_applied):
                    raise RuntimeError("Piper env has no exact-token POLICY seed ACK wait API")
                with self._env_lock:
                    raw_ack = wait_applied(token)
                policy_ack = _validated_policy_apply_ack(
                    raw_ack,
                    expected_active_sides=tuple(self._cfg.tailrl_piper_active_sides),
                    expected_action=seed,
                )
                if (
                    policy_ack["source_session"] != source_session
                    or policy_ack["source_sequence"] != source_sequence
                    or policy_ack["publish_monotonic_seconds"] != float(published)
                ):
                    raise TailRLCollectionProtocolError(
                        "post-RESET POLICY receipt does not match the exact resume seed token"
                    )
                record_resumed = getattr(
                    self._require_tailrl_session(),
                    "record_policy_resumed_after_reset",
                    None,
                )
                if not callable(record_resumed):
                    raise TailRLCollectionProtocolError(
                        "TailRL collection session has no durable post-RESET POLICY resume barrier"
                    )
                record_resumed(
                    reset_transaction,
                    policy_token={
                        "source_session": source_session,
                        "source_sequence": source_sequence,
                        "publish_monotonic_seconds": float(published),
                    },
                    policy_ack_metadata=policy_ack,
                    seed_action=seed.tolist(),
                    pre_seed_qpos=pre_seed_qpos.tolist(),
                    pre_seed_observation_ref=pre_seed_observation_ref,
                    # The env callback receipt is necessarily at or after the
                    # two driver receipts.  Persisting at the earlier hardware
                    # boundary would make the durable barrier predate its own
                    # exact ACK.
                    timestamp=policy_ack["ack_receipt_monotonic_seconds"],
                )
        except Exception as exc:
            hold = getattr(self._controller_adapter, "hold", None)
            if callable(hold):
                with contextlib.suppress(Exception):
                    hold(f"POLICY resume failed: {exc}")
            self._latch_piper_controller_unusable(str(exc))
            return False
        self._piper_policy_paused = False
        self._cancel_tailrl_policy_work("piper_policy_resumed")
        if self._broker is not None:
            self._broker.reset()
        self._emit_tailrl_status(f"Piper POLICY resumed from a fresh current-pose seed ({reason}).")
        return True

    def _execute_reserved_tailrl_reset(
        self,
        session: _collection.TailRLCollectionSession,
        identity: Any,
        *,
        reset_confirmed: bool,
        confirmed_by: str,
    ) -> tuple[int, Mapping[str, Any]]:
        """Run one identity-bound RESET transaction and activate its attempt.

        The caller holds ``_command_boundary_lock``.  Every physical RESET
        write is preceded by a durable observation artifact and followed by
        an exact hardware ACK plus durable control record before the next
        target can be published.
        """

        if reset_confirmed is not True:
            session.fail_reserved_attempt(identity, error="the reset configuration was not explicitly confirmed")
            raise ValueError("the reset configuration must be explicitly confirmed")
        if not self._uses_piper_bridge_controller():
            session.fail_reserved_attempt(identity, error="transactional RESET requires the Piper bridge")
            raise TailRLCollectionProtocolError("formal TailRL RESET requires the Piper bridge controller")

        reset_config_api = getattr(self._env, "reset_program_config", None)
        reset_source_session = getattr(self._env, "reset_source_session", None)
        policy_source_session = getattr(self._env, "policy_source_session", None)
        bridge_epoch = getattr(self._controller_adapter, "bridge_epoch", None)
        prepare_reset = getattr(self._controller_adapter, "prepare_reset", None)
        complete_bridge_reset = getattr(self._controller_adapter, "complete_reset", None)
        if (
            not callable(reset_config_api)
            or not callable(prepare_reset)
            or not callable(complete_bridge_reset)
            or not isinstance(reset_source_session, str)
            or not reset_source_session.startswith(_PIPER_RESET_SOURCE_PREFIX)
            or not isinstance(policy_source_session, str)
            or not policy_source_session.startswith(_PIPER_POLICY_SOURCE_PREFIX)
            or not isinstance(bridge_epoch, str)
        ):
            session.fail_reserved_attempt(identity, error="RESET producer/controller API contract is unavailable")
            raise TailRLCollectionProtocolError("Piper RESET producer/controller API contract is unavailable")

        transaction = None
        reset_completed = False
        activation_stage = "policy_resume"
        try:
            reset_config = reset_config_api(identity.initial_config_metadata)
            reset_config_hash = _collection.canonical_reset_config_hash(reset_config)
            transaction = session.begin_reset(
                identity,
                reset_config=reset_config,
                reset_config_hash=reset_config_hash,
                bridge_epoch=bridge_epoch,
                reset_source_session=reset_source_session,
            )
            prepare_reset(
                round_id=identity.round_id,
                group_id=identity.group_id,
                episode_id=identity.episode_id,
                initial_config_id=identity.initial_config_id,
                member_index=identity.member_index,
                attempt_number=transaction.attempt_number,
                reset_transaction_id=transaction.reset_transaction_id,
                reset_config_hash=transaction.reset_config_hash,
                reset_source_session=transaction.reset_source_session,
                policy_source_session=policy_source_session,
                bridge_epoch=transaction.bridge_epoch,
            )
            # RESET itself establishes/owns the recoverable POLICY baseline;
            # no seed may be published between reservation and reset_prepare.
            self._piper_policy_paused = False
            observation_refs: dict[int, dict[str, Any]] = {}
            last_ack: dict[str, Any] | None = None

            def _before_reset_step(intent: Any) -> None:
                if (
                    intent.reset_source_session != transaction.reset_source_session
                    or intent.reset_transaction_id != transaction.reset_transaction_id
                ):
                    raise TailRLCollectionProtocolError("env RESET intent identity differs from its reservation")
                if intent.sequence in observation_refs:
                    raise TailRLCollectionProtocolError("env emitted a duplicate RESET source sequence")
                observation_refs[intent.sequence] = self._write_reset_observation_artifact(
                    intent.observation,
                    identity,
                )

            def _after_reset_step(intent: Any, raw_ack: Mapping[str, Any]) -> None:
                nonlocal last_ack
                env_ack, command_timestamp = _validated_reset_apply_ack(
                    raw_ack,
                    transaction=transaction,
                    expected_active_sides=tuple(self._cfg.tailrl_piper_active_sides),
                )
                bridge_ack = env_ack["bridge"]
                if bridge_ack.get("reset_source_sequence") != intent.sequence:
                    raise TailRLCollectionProtocolError("env RESET ACK sequence differs from its intent")
                observation_ref = observation_refs.pop(intent.sequence, None)
                if observation_ref is None:
                    raise TailRLCollectionProtocolError("RESET ACK has no durable pre-command observation")
                session.record_reset_step(
                    transaction,
                    observation_timestamp=float(intent.observation_timestamp),
                    command_timestamp=command_timestamp,
                    action=intent.action,
                    observation_ref=observation_ref,
                    reset_ack_metadata=env_ack,
                    reset_input_conversion=intent.input_conversion,
                    reset_start_qpos=(intent.observation.get("qpos") if intent.sequence == 1 else None),
                    reset_step_timing={
                        "schema_version": "tailrl_reset_step_timing_v1",
                        "target_control_rate_hz": 50,
                        "scheduled_publish_monotonic_seconds": intent.scheduled_publish_monotonic_seconds,
                        "publish_monotonic_seconds": env_ack["publish_monotonic_seconds"],
                        "ack_receipt_monotonic_seconds": env_ack["ack_receipt_monotonic_seconds"],
                        "schedule_overrun_seconds": max(
                            0.0,
                            env_ack["publish_monotonic_seconds"] - intent.scheduled_publish_monotonic_seconds,
                        ),
                    },
                )
                last_ack = bridge_ack

            with self._env_lock:
                self._env.reset(
                    reset_transaction={
                        "reset_transaction_id": transaction.reset_transaction_id,
                        "attempt_number": transaction.attempt_number,
                        "reset_config_id": transaction.reset_config_id,
                        "reset_config_hash": transaction.reset_config_hash,
                        "bridge_epoch": transaction.bridge_epoch,
                        "reset_source_session": transaction.reset_source_session,
                    },
                    before_reset_step=_before_reset_step,
                    after_reset_step=_after_reset_step,
                )
            if observation_refs:
                raise TailRLCollectionProtocolError("RESET returned with unpublished/unacknowledged observations")
            if last_ack is None or last_ack.get("final") is not True:
                raise TailRLCollectionProtocolError("RESET returned without an exact final ACK")
            final_source_sequence = int(last_ack["reset_source_sequence"])
            final_bridge_sequence = int(last_ack["bridge_command_sequence"])
            final_action = last_ack["applied_action"]
            bridge_completion = complete_bridge_reset(
                final_reset_source_sequence=final_source_sequence,
                final_bridge_command_sequence=final_bridge_sequence,
                final_action=final_action,
            )
            self._piper_policy_paused = True
            completion_timestamp = bridge_completion.get("completed_at")
            session.complete_reset(
                transaction,
                final_source_sequence=final_source_sequence,
                final_bridge_command_sequence=final_bridge_sequence,
                final_action=final_action,
                reset_config_hash=transaction.reset_config_hash,
                bridge_epoch=transaction.bridge_epoch,
                timestamp=completion_timestamp,
            )
            reset_completed = True

            if not self._resume_piper_policy_with_current_pose(
                "reserved RESET completed",
                reset_transaction=transaction,
                reset_identity=identity,
            ):
                raise RuntimeError("Piper bridge could not durably resume after RESET")
            # This observation is captured only after the exact seed write and
            # its durable resume proof.  It is the first valid rollout state.
            activation_stage = "fresh_observation"
            with self._env_lock:
                post_ready_observation = self._env.get_observation()
            activation_stage = "handler_reset"
            with self._handler_lock:
                self._handler.reset()
            activation_stage = "attempt_activation"
            attempt = session.begin_reserved_attempt(
                identity,
                reset_confirmed=True,
                confirmed_by=confirmed_by,
            )
            self._store_latest_obs(post_ready_observation)
            return attempt, post_ready_observation
        except Exception as exc:
            if transaction is None:
                with contextlib.suppress(Exception):
                    session.fail_reserved_attempt(identity, error=str(exc))
            elif reset_completed:
                fail_activation = getattr(session, "fail_policy_resume_after_reset", None)
                if callable(fail_activation):
                    with contextlib.suppress(Exception):
                        fail_activation(transaction, error=str(exc), stage=activation_stage)
                hold = getattr(self._controller_adapter, "hold", None)
                if callable(hold):
                    with contextlib.suppress(Exception):
                        hold(f"post-RESET activation failed: {exc}")
            else:
                fail_bridge_reset = getattr(self._controller_adapter, "fail_reset", None)
                bridge_failed_closed = False
                if callable(fail_bridge_reset):
                    try:
                        fail_bridge_reset(str(exc))
                        bridge_failed_closed = True
                    except Exception:  # noqa: BLE001 - fall through to connection-level hold
                        pass
                if not bridge_failed_closed:
                    hold = getattr(self._controller_adapter, "hold", None)
                    if callable(hold):
                        with contextlib.suppress(Exception):
                            hold(f"RESET failed: {exc}")
                with contextlib.suppress(Exception):
                    session.fail_reset(transaction, error=str(exc))
            if self._uses_piper_bridge_controller() and not self._controller_held:
                self._latch_piper_controller_unusable(f"RESET transaction failed: {exc}")
            self._running.clear()
            raise

    def _independent_controller_may_own_motion(self) -> bool:
        session = self._tailrl_session
        if session is None or not self._executes_human_commands_externally():
            return False
        state = session.snapshot().state
        return state in (_ControlState.HUMAN, _ControlState.TRANSITION)

    def _hold_independent_controller(self, reason: str) -> bool:
        """Ask an out-of-process HUMAN servo loop to enter fail-closed hold."""

        session = self._tailrl_session
        if not self._independent_controller_may_own_motion():
            return True
        transition_requires_seal = (
            session is not None
            and session.snapshot().state is _ControlState.TRANSITION
            and self._executes_transition_commands_externally()
        )
        if getattr(self, "_controller_held", False) and (
            not transition_requires_seal or getattr(self, "_controller_hold_audit_sealed", False)
        ):
            return True
        hold = getattr(self._controller_adapter, "hold", None)
        if not callable(hold):
            self._on_event(
                "error",
                {
                    "msg": "Safety request rejected: the independent HUMAN controller has no hold protocol; "
                    "leave the current control loop running and stop it at the hardware layer."
                },
            )
            return False
        try:
            transition_watermark = hold(reason)
        except Exception as exc:  # noqa: BLE001
            self._on_event("error", {"msg": f"TailRL controller hold failed: {exc}"})
            return False
        self._controller_held = True
        self._tailrl_transition_hold_evt.set()
        self._running.clear()
        if self._broker is not None:
            self._broker.cancel_pending()
        if transition_requires_seal:
            if (
                isinstance(transition_watermark, bool)
                or not isinstance(transition_watermark, int)
                or transition_watermark < 0
            ):
                self._on_event(
                    "error",
                    {"msg": "TailRL controller hold omitted its TRANSITION audit watermark."},
                )
                return False
            try:
                session.drain_transition_hardware_audit(required_through=transition_watermark)
                hold_ack = getattr(self._controller_adapter, "last_hold_ack_metadata", None)
                if not isinstance(hold_ack, Mapping):
                    raise TailRLCollectionProtocolError(
                        "independent controller omitted its proven hardware hold acknowledgement"
                    )
                session.seal_transition_audit_hold(
                    final_transition_sequence=transition_watermark,
                    hold_ack=hold_ack,
                )
                self._controller_hold_audit_sealed = True
            except Exception as exc:  # noqa: BLE001
                self._on_event(
                    "error",
                    {"msg": f"TailRL controller hold audit tail could not be persisted: {exc}"},
                )
                return False
        self._emit_tailrl_status(
            f"Controller entered fail-closed hold ({reason}); restart/reconnect before another attempt."
        )
        return True

    def _stop_tailrl_motion_after_failure(self, reason: str) -> bool:
        """Synchronously revoke whichever out-of-process source owns motion."""

        with self._command_boundary_lock:
            self._running.clear()
            self._cancel_tailrl_policy_work("tailrl_control_failure")
            session = self._tailrl_session
            state = None if session is None else session.snapshot().state
            if self._uses_piper_bridge_controller() and state is _ControlState.POLICY:
                return self._pause_piper_policy(reason)
            return self._hold_independent_controller(reason)

    def confirm_tailrl_master_is_light(self) -> None:
        """Forward the operator's explicit 'master is light' confirmation."""

        self._require_tailrl_session()
        capabilities = self._controller_capabilities()
        if not capabilities["controller_waiting_for_operator_confirmation"]:
            self._on_event(
                "error",
                {"msg": "Cannot confirm: the controller is not waiting for 'master is light'."},
            )
            return
        confirm = getattr(self._controller_adapter, "confirm_master_is_light", None)
        if not callable(confirm):
            self._on_event("error", {"msg": "Controller adapter has no master-light confirmation API."})
            return
        try:
            confirm()
        except Exception as exc:  # noqa: BLE001
            self._on_event("error", {"msg": f"Master-light confirmation failed: {exc}"})
            return
        self._emit_tailrl_status("Operator confirmed the master arm is light; waiting for bridge commit readiness.")

    def request_tailrl_takeover(self) -> None:
        session = self._require_tailrl_session()
        with self._command_boundary_lock:
            if not self._running.is_set():
                self._on_event(
                    "error",
                    {"msg": "Resume the rollout before requesting HUMAN takeover."},
                )
                return
            if self._piper_policy_paused:
                self._on_event(
                    "error",
                    {"msg": "Resume the acknowledged Piper POLICY pause before requesting HUMAN takeover."},
                )
                return
            # Freeze physical commands before asking the asynchronous hardware
            # adapter to release the master arms.  Sharing this lock with the
            # final publish+record boundary prevents a proposal from slipping
            # between the event check and env.step().
            self._tailrl_transition_hold_evt.set()

            def _freeze_before_hardware_request() -> dict[str, Any]:
                reference = self._tailrl_pending_takeover_boundary_ref
                if reference is None:
                    reference = self._capture_autonomous_boundary_observation()
                    self._tailrl_pending_takeover_boundary_ref = dict(reference)
                return dict(reference)

            try:
                request = session.request_takeover(
                    boundary_observation_provider=_freeze_before_hardware_request,
                )
                self._controller_hold_audit_sealed = False
            except Exception as e:  # noqa: BLE001
                # Once a physical handover request has been attempted, a
                # transport exception cannot prove that the bridge did not
                # receive a partial request. Keep the runner latched and
                # require an explicit stop/reconnect instead of resuming.
                self._tailrl_transition_hold_evt.set()
                self._running.clear()
                self._on_event(
                    "error",
                    {"msg": f"TailRL takeover request failed closed; stop/reconnect before resuming: {e}"},
                )
                return
        self._emit_tailrl_status(
            f"Takeover requested (request {request.request_id}); waiting for controller acknowledgement."
        )

    def request_tailrl_policy_return(self) -> None:
        session = self._require_tailrl_session()
        if not self._controller_capabilities()["controller_supports_policy_return"]:
            self._on_event(
                "error",
                {"msg": "HUMAN -> POLICY is disabled until the physical return sequence is validated."},
            )
            return
        with self._command_boundary_lock:
            self._tailrl_transition_hold_evt.set()
            try:
                request = session.request_policy_return()
            except Exception as e:  # noqa: BLE001
                self._tailrl_transition_hold_evt.set()
                self._running.clear()
                self._hold_independent_controller("policy return request failed")
                self._on_event(
                    "error",
                    {"msg": f"TailRL policy-return request failed closed; stop/reconnect before resuming: {e}"},
                )
                return
        self._emit_tailrl_status(
            f"Policy return requested (request {request.request_id}); waiting for controller acknowledgement."
        )

    def request_tailrl_end(self, reason: _EndReason | str) -> None:
        reason = _EndReason(reason)
        if reason not in (_EndReason.SUCCESS, _EndReason.FAILURE, _EndReason.TIMEOUT):
            raise ValueError("TailRL UI only accepts success, failure, or timeout")
        session = self._require_tailrl_session()
        with self._command_boundary_lock:
            # Whichever side wins this lock owns the exact terminal boundary:
            # an in-progress command finishes both publish and durable record,
            # otherwise its proposal is cancelled and can never execute.
            self._running.clear()
            self._cancel_tailrl_policy_work(f"attempt_end_requested:{reason.value}")
            state = session.snapshot().state
            if self._uses_piper_bridge_controller() and state is _ControlState.POLICY:
                if not self._pause_piper_policy(f"episode ended: {reason.value}"):
                    return
            elif not self._hold_independent_controller(f"episode ended: {reason.value}"):
                return
            self._tailrl_requests.put(("end", {"reason": reason}))

    def request_tailrl_annotation(
        self,
        progress: _StagedProgress | str,
        *,
        annotator: str = "operator",
    ) -> None:
        session = self._require_tailrl_session()
        try:
            annotation = session.annotate_terminal(progress, annotator=annotator)
        except Exception as e:  # noqa: BLE001
            self._on_event("error", {"msg": f"TailRL annotation rejected: {e}"})
            return
        self._emit_tailrl_status(
            f"Annotated attempt {annotation.attempt_number}: {annotation.progress.value} "
            f"(autonomous reward={annotation.reward:.1f}, boundary="
            f"{annotation.autonomous_boundary_reason.value})."
        )

    def request_tailrl_correction_review(
        self,
        intervention_id: str,
        *,
        valid: bool,
        exclusion_reason: str | None = None,
    ) -> None:
        session = self._require_tailrl_session()
        try:
            session.mark_correction(
                intervention_id,
                valid=valid,
                exclusion_reason=exclusion_reason,
            )
        except Exception as e:  # noqa: BLE001
            self._on_event("error", {"msg": f"TailRL correction review rejected: {e}"})
            return
        result = "eligible for correction SFT" if valid else f"excluded: {exclusion_reason}"
        self._emit_tailrl_status(f"Correction {intervention_id} reviewed — {result}.")

    def request_tailrl_new_attempt(
        self,
        group_id: str,
        reset_config_id: str,
        *,
        reset_confirmed: bool,
        confirmed_by: str = "operator",
    ) -> None:
        self._require_tailrl_session()
        if self._uses_piper_bridge_controller() and not getattr(self, "_controller_held", False):
            try:
                if self._piper_policy_paused:
                    self._controller_adapter.assert_policy_paused()
                else:
                    self._assert_piper_policy_ready()
            except Exception as exc:  # noqa: BLE001
                if not isinstance(exc, _TailRLControllerSafetyError):
                    self._latch_piper_controller_unusable(str(exc))
                return
        if getattr(self, "_controller_held", False) and (self._thread is None or not self._thread.is_alive()):
            self._on_event(
                "error",
                {"msg": "Cannot rebind a held bridge after the collection worker stopped; reconnect the session."},
            )
            return
        if self._thread is None or not self._thread.is_alive():
            with self._command_boundary_lock:
                self._cfg.tailrl_group_id = group_id
                self._cfg.tailrl_reset_config_id = reset_config_id
                self._cfg.tailrl_reset_confirmed = reset_confirmed
                self._cfg.tailrl_reset_confirmed_by = confirmed_by
                self.start()
            return
        self._tailrl_requests.put(
            (
                "new_attempt",
                {
                    "group_id": group_id,
                    "initial_config_id": reset_config_id,
                    "reset_confirmed": reset_confirmed,
                    "confirmed_by": confirmed_by,
                },
            )
        )

    def _require_tailrl_session(self) -> _collection.TailRLCollectionSession:
        if self._tailrl_session is None:
            raise RuntimeError("TailRL collection is not enabled for this connection")
        return self._tailrl_session

    def _emit_tailrl_status(self, message: str) -> None:
        session = self._tailrl_session
        if session is None:
            return
        status = _tailrl_session_status(session)
        controller_status = self._controller_capabilities()
        status.update(controller_status)
        self._last_controller_status_signature = self._controller_status_signature(controller_status)
        log_path = getattr(self, "_tailrl_log_path", None)
        observation_dir = getattr(self, "_tailrl_observation_dir", None)
        if log_path is not None:
            status["log_path"] = str(log_path)
        if observation_dir is not None:
            status["observation_dir"] = str(observation_dir)
        frozen_ref = status.get("autonomous_boundary_observation_ref")
        cached_ref = getattr(self, "_tailrl_boundary_preview_ref", None)
        cached_preview = getattr(self, "_tailrl_boundary_preview_image", None)
        if frozen_ref is not None and frozen_ref == cached_ref and cached_preview is not None:
            status["autonomous_boundary_preview"] = cached_preview.copy()
        self._on_event(
            "tailrl_status",
            {
                "msg": message,
                **status,
            },
        )

    def _poll_tailrl_controller(self) -> bool:
        session = self._tailrl_session
        if session is None:
            return False

        def _boundary_observation_provider() -> dict[str, Any]:
            reference = self._tailrl_pending_takeover_boundary_ref
            if reference is not None:
                return dict(reference)
            return self._capture_autonomous_boundary_observation()

        try:
            confirmation = session.poll_controller(
                boundary_observation_provider=_boundary_observation_provider,
            )
        except Exception as e:  # noqa: BLE001
            logger.exception("TailRL controller acknowledgement failed")
            self._hold_independent_controller("controller acknowledgement failed")
            with contextlib.suppress(Exception):
                session.record_collection_failure(str(e), stage="autonomous_boundary_capture")
            if self._broker is not None:
                self._broker.cancel_pending()
            # The bridge can already be in standby/ready, or a commit write
            # may have failed after the durable boundary was sealed. Never
            # resume the old source after an acknowledgement-path failure.
            self._tailrl_transition_hold_evt.set()
            self._running.clear()
            self._on_event("error", {"msg": f"TailRL controller acknowledgement failed: {e}"})
            return True
        if confirmation is not None:
            if confirmation.target_state is _ControlState.HUMAN:
                self._tailrl_pending_takeover_boundary_ref = None
            self._tailrl_transition_hold_evt.clear()
            self._emit_tailrl_status(
                f"Controller confirmed {confirmation.target_state.value} at command boundary "
                f"{confirmation.effective_command_seq}."
            )
            return True
        controller_status = self._controller_capabilities()
        signature = self._controller_status_signature(controller_status)
        if signature != self._last_controller_status_signature:
            self._emit_tailrl_status("Controller status changed.")
        return False

    def _drain_tailrl_requests(self) -> None:
        session = self._tailrl_session
        if session is None:
            return
        while True:
            try:
                operation, payload = self._tailrl_requests.get_nowait()
            except queue.Empty:
                return
            try:
                if operation == "end":
                    if not self._hold_independent_controller(f"episode ended: {payload['reason'].value}"):
                        raise RuntimeError("independent HUMAN controller could not enter hold")
                    attempt = self._end_tailrl_attempt(session, payload["reason"])
                    if self._controller_held:
                        self._retire_held_piper_controller_epoch(session)
                    self._running.clear()
                    assisted = session.state_machine.ever_intervened
                    outcome = (
                        "assisted physical success; autonomous boundary score is unchanged"
                        if assisted and payload["reason"] is _EndReason.SUCCESS
                        else f"physical episode ended as {payload['reason'].value}"
                    )
                    self._emit_tailrl_status(f"Attempt {attempt}: {outcome}.")
                elif operation == "new_attempt":
                    with self._command_boundary_lock:
                        if session.snapshot().attempt_active:
                            raise RuntimeError("end the active attempt before starting a new one")
                        if self._controller_held:
                            self._rebind_held_piper_controller(session)
                        self._assert_piper_reset_ready()
                        identity = session.reserve_attempt(
                            group_id=payload["group_id"],
                            initial_config_id=payload["initial_config_id"],
                            initial_config_metadata=payload.get("initial_config_metadata"),
                        )
                        attempt, _ = self._execute_reserved_tailrl_reset(
                            session,
                            identity,
                            reset_confirmed=payload["reset_confirmed"],
                            confirmed_by=payload["confirmed_by"],
                        )
                        self._tailrl_pending_takeover_boundary_ref = None
                        self._step_count = 0
                        self._running.set()
                        self._emit_tailrl_status(f"Attempt {attempt} started from confirmed reset config.")
                else:  # pragma: no cover - private queue invariant
                    raise RuntimeError(f"unknown TailRL operation {operation!r}")
            except Exception as e:  # noqa: BLE001
                logger.exception("TailRL operation failed")
                self._on_event("error", {"msg": f"TailRL {operation} failed: {e}"})
                self._emit_tailrl_status(f"TailRL {operation} failed: {e}. Any reserved member slot remains occupied.")

    def _end_tailrl_attempt(
        self,
        session: _collection.TailRLCollectionSession,
        reason: _EndReason | str,
    ) -> int:
        """Freeze the exact boundary sample before a normal task ending."""

        reference = None
        if session.snapshot().autonomous_boundary_observation_ref is None:
            reference = self._tailrl_pending_takeover_boundary_ref
            if reference is None:
                reference = self._capture_autonomous_boundary_observation()
            else:
                reference = dict(reference)
        attempt = session.end_attempt(reason, boundary_observation_ref=reference)
        self._tailrl_pending_takeover_boundary_ref = None
        return attempt

    def _retire_held_piper_controller_epoch(self, session: _collection.TailRLCollectionSession) -> None:
        """Seal and disconnect a HUMAN-held bridge while preserving the round."""

        if not self._uses_piper_bridge_controller() or not self._controller_held:
            return
        if self._retired_bridge_epoch_seal is not None:
            return
        hold_ack = getattr(self._controller_adapter, "last_hold_ack_metadata", None)
        if not isinstance(hold_ack, Mapping):
            raise TailRLCollectionProtocolError("held Piper controller omitted its terminal hardware ACK")
        seal = session.seal_bridge_epoch(hold_ack)
        close = getattr(self._controller_adapter, "close", None)
        if callable(close):
            close()
        self._controller_connected = False
        self._controller_connect_attempted = False
        self._retired_bridge_epoch_seal = dict(seal)
        self._tailrl_transition_hold_evt.clear()
        self._emit_tailrl_status(
            "Bridge epoch sealed. Restart the standalone bridge, then choose New Attempt to rebind this round."
        )

    def _rebind_held_piper_controller(self, session: _collection.TailRLCollectionSession) -> None:
        """Attach a restarted bridge without recreating the ledger or JSONL."""

        seal = self._retired_bridge_epoch_seal
        if not self._uses_piper_bridge_controller() or not self._controller_held or seal is None:
            raise RuntimeError("no durably sealed Piper bridge epoch is ready for replacement")
        previous_epoch = str(seal["bridge_session_id"])
        previous_transition_sequence = int(seal["last_transition_sequence"])
        replacement = _build_controller_adapter(self._cfg)
        connect_replacement = getattr(replacement, "connect_replacement", None)
        if not callable(connect_replacement):
            raise RuntimeError("configured Piper adapter has no safe replacement-bridge protocol")
        try:
            replacement_epoch = connect_replacement(
                previous_bridge_session_id=previous_epoch,
                previous_transition_sequence=previous_transition_sequence,
            )
            if self._env is None:
                raise RuntimeError("robot environment is unavailable during bridge rebind")
            rotate_epoch = getattr(self._env, "rebind_bridge_epoch", None)
            if not callable(rotate_epoch):
                raise RuntimeError("robot environment has no bridge epoch rebind protocol")
            rotate_epoch(
                expected_previous_epoch=previous_epoch,
                replacement_epoch=replacement_epoch,
            )
            session.bind_replacement_controller(
                replacement,
                previous_bridge_session_id=previous_epoch,
                previous_transition_sequence=previous_transition_sequence,
            )
        except Exception:
            close = getattr(replacement, "close", None)
            if callable(close):
                with contextlib.suppress(Exception):
                    close()
            raise
        self._controller_adapter = replacement
        self._controller_connected = True
        self._controller_connect_attempted = True
        self._controller_held = False
        self._controller_hold_audit_sealed = False
        self._piper_policy_paused = False
        self._retired_bridge_epoch_seal = None
        self._tailrl_transition_hold_evt.clear()
        self._emit_tailrl_status(f"Replacement bridge {replacement_epoch} bound to the existing round.")

    def _close_controller_adapter(self) -> None:
        with self._lifecycle_lock:
            if not self._controller_connect_attempted and not self._controller_connected:
                return
            adapter = self._controller_adapter
            self._controller_connect_attempted = False
            self._controller_connected = False
        close = getattr(adapter, "close", None)
        if callable(close):
            try:
                close()
            except Exception as exc:  # noqa: BLE001
                logger.warning("TailRL controller adapter close failed: %s", exc)
                self._on_event("error", {"msg": f"TailRL controller close failed: {exc}"})
        self._controller_held = False
        self._controller_hold_audit_sealed = False
        self._piper_policy_paused = False
        self._retired_bridge_epoch_seal = None

    def _close_env(self) -> None:
        env = self._env
        self._env = None
        if env is None:
            return
        close = getattr(env, "close", None)
        if not callable(close):
            return
        try:
            with self._env_lock:
                close()
        except Exception as e:  # noqa: BLE001
            logger.warning("ROS env close failed: %s", e)

    # ------------------------------------------------------------------ #
    # Return-to-Zero — mirrors `scripts/eval_banana.sh --reset-only` which in
    # turn calls `environment.reset()` (see piper_main.py:111-113).
    def request_reset(self) -> None:
        if self._env is None:
            self._on_event("error", {"msg": "Cannot reset: not connected. Click Connect first."})
            return
        tailrl_collection_active = bool(
            getattr(getattr(self, "_cfg", None), "tailrl_collection", False) and self._tailrl_session is not None
        )
        if tailrl_collection_active:
            self._on_event(
                "error",
                {
                    "msg": "Standalone return-to-zero is disabled during TailRL collection. End the attempt, "
                    "then reserve a new attempt so every RESET command has an identity and durable audit."
                },
            )
            return
        running = self._thread is not None and self._thread.is_alive()
        if running:
            with self._command_boundary_lock:
                if self._controller_held or self._independent_controller_may_own_motion():
                    self._hold_independent_controller("physical reset requested during HUMAN control")
                    self._on_event(
                        "error",
                        {
                            "msg": "Return-to-zero rejected while the independent HUMAN controller may own "
                            "motion. The controller was held when supported; restart/reconnect before resetting."
                        },
                    )
                    return
                # Block and invalidate an in-flight inference before queueing
                # reset. The final command gate also checks _reset_evt.
                self._running.clear()
                self._reset_evt.set()
                self._cancel_tailrl_policy_work("physical_reset_requested")
                if (
                    self._uses_piper_bridge_controller()
                    and not self._piper_policy_paused
                    and not self._pause_piper_policy("physical reset requested")
                ):
                    self._reset_evt.clear()
                    return
            self._on_event("info", {"msg": "Return-to-zero queued."})
            return

        if self._controller_held or self._independent_controller_may_own_motion():
            self._hold_independent_controller("physical reset requested during HUMAN control")
            self._on_event(
                "error",
                {
                    "msg": "Return-to-zero rejected while the independent HUMAN controller may own motion. "
                    "The controller was held when supported; restart/reconnect before resetting."
                },
            )
            return

        # Idle path: do it synchronously on the GUI thread, guarded by the
        # env lock. This is the same code path as the reference CLI's
        # `--reset-only` flag.
        def _do_idle_reset() -> None:
            try:
                self._on_event("info", {"msg": "Return-to-zero (idle, synchronous) ..."})
                with self._command_boundary_lock:
                    if not self._resume_piper_policy_with_current_pose("idle physical reset"):
                        return
                    with self._env_lock:
                        self._env.reset()
                    self._assert_piper_policy_ready()
                    if self._uses_piper_bridge_controller() and not self._pause_piper_policy(
                        "idle physical reset completed"
                    ):
                        return
                if self._broker is not None:
                    self._broker.reset()
                with self._obs_lock:
                    self._latest_obs = self._env.get_observation()
                self._on_event("info", {"msg": "Return-to-zero done."})
            except Exception as e:  # noqa: BLE001
                logger.exception("idle RTZ failed")
                self._on_event("error", {"msg": f"RTZ failed: {e}"})

        # Run on a small worker so the GUI doesn't block during the
        # ``reset_move_time`` interpolation.
        threading.Thread(target=_do_idle_reset, daemon=True, name="rtz-idle").start()

    def request_debug_gripper(self, value: float = 0.06) -> None:
        """Reset to home, then send a direct continuous gripper command."""
        if self._env is None:
            self._on_event("error", {"msg": "Cannot debug gripper: not connected. Click Connect first."})
            return
        if self._tailrl_session is not None:
            self._on_event(
                "error",
                {
                    "msg": "Debug gripper is disabled for every TailRL collection session because its reset "
                    "and command would not be rollout evidence. Disconnect TailRL before using it."
                },
            )
            return
        if self._controller_held or self._independent_controller_may_own_motion():
            self._hold_independent_controller("debug gripper reset requested during HUMAN control")
            self._on_event(
                "error",
                {"msg": "Debug gripper command rejected while the independent HUMAN controller may own motion."},
            )
            return

        value = float(value)
        self._manual_control_evt.set()
        self._running.clear()
        self._runtime.wake_subtask_waiters()
        self._on_event(
            "info",
            {"msg": f"Debug gripper armed: paused inference, resetting, then sending {value:.4f}."},
        )

        def _do_debug_gripper() -> None:
            try:
                with self._env_lock:
                    reset_ts = self._env.reset()
                    obs = getattr(reset_ts, "observation", None) or self._env.get_observation()
                    action = np.asarray(obs.get("qpos", []), dtype=np.float32).copy()
                    if action.ndim != 1 or action.size < 14:
                        raise RuntimeError("Cannot build debug gripper command: reset observation qpos is not 14-dim")
                    action = action[:14].copy()
                    action[6] = value
                    action[13] = value
                    step_ts = self._env.step(action)
                    obs_after = getattr(step_ts, "observation", None) or self._env.get_observation()
                if self._broker is not None:
                    self._broker.reset()
                with self._obs_lock:
                    self._latest_obs = obs_after
                self._emit_gripper_status(action)
                self._on_event(
                    "info",
                    {"msg": f"Debug gripper sent continuous value {value:.4f} to both grippers after reset."},
                )
            except Exception as e:  # noqa: BLE001
                logger.exception("debug gripper failed")
                self._on_event("error", {"msg": f"Debug gripper failed: {e}"})
            finally:
                self._manual_control_evt.clear()

        threading.Thread(target=_do_debug_gripper, daemon=True, name="debug-gripper").start()

    # ------------------------------------------------------------------ #
    def request_dump(self) -> None:
        """Save the next inference's model inputs to ``cfg.dump_dir``."""
        self._pending_dump = True
        self._on_event("info", {"msg": "Dump-inputs armed; will save on next inference."})

    def request_replan(self) -> None:
        """Discard cached action chunks before the next policy inference."""
        self._replan_evt.set()

    def _dump_payload(self, payload: Dict[str, Any], raw_obs: Dict[str, Any]) -> None:
        """Write the post-repack obs (everything that goes on the wire) to disk."""
        import cv2

        out_root = pathlib.Path(self._cfg.dump_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        idx = self._dump_counter
        self._dump_counter += 1
        ts = time.strftime("%Y%m%d_%H%M%S")
        sub = out_root / f"step_{idx:04d}_{ts}"
        sub.mkdir(parents=True, exist_ok=True)

        # 1) The exact instruction string passed to the VLA.
        prompt = payload.get("prompt", "")
        (sub / "instruction.txt").write_text(prompt or "")

        # 2) Processed images (CHW uint8 -> HWC for visual inspection).
        for cam, chw in payload.get("images", {}).items():
            arr = np.asarray(chw)
            if arr.ndim == 3 and arr.shape[0] in (1, 3):
                hwc = np.transpose(arr, (1, 2, 0))
            else:
                hwc = arr
            bgr = cv2.cvtColor(hwc, cv2.COLOR_RGB2BGR) if hwc.ndim == 3 and hwc.shape[2] == 3 else hwc
            cv2.imwrite(str(sub / f"{cam}.jpg"), bgr)

        # 3) Subgoal images (Mode 4).
        for cam, chw in (payload.get("subgoal_images", {}) or {}).items():
            arr = np.asarray(chw)
            hwc = np.transpose(arr, (1, 2, 0)) if arr.ndim == 3 and arr.shape[0] == 3 else arr
            bgr = cv2.cvtColor(hwc, cv2.COLOR_RGB2BGR) if hwc.ndim == 3 and hwc.shape[2] == 3 else hwc
            cv2.imwrite(str(sub / f"subgoal_{cam}.jpg"), bgr)

        # 4) Raw camera frames (pre-resize) for cross-checking.
        for cam, hwc in (raw_obs.get("images", {}) or {}).items():
            arr = np.asarray(hwc)
            if arr.ndim == 3 and arr.shape[2] == 3:
                cv2.imwrite(str(sub / f"raw_{cam}.jpg"), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))

        # 5) Compact JSON with state vector + meta.
        meta = {
            "step": idx,
            "timestamp": ts,
            "prompt": prompt,
            "state": np.asarray(payload.get("state", []), dtype=np.float32).tolist(),
            "image_keys": list(payload.get("images", {}).keys()),
            "subgoal_image_keys": list((payload.get("subgoal_images") or {}).keys()),
            "mode": self._handler.name,
            "step_count": self._step_count,
        }
        (sub / "meta.json").write_text(json.dumps(meta, indent=2))
        self._on_event("info", {"msg": f"Dumped model inputs -> {sub}"})

    def _cache_latest_model_input(self, payload: Dict[str, Any], raw_obs: Dict[str, Any]) -> int:
        with self._artifact_lock:
            inference_index = self._input_log_counter
            self._input_log_counter += 1
            self._latest_model_payload = payload
            self._latest_model_raw_obs = raw_obs
            self._latest_model_inference_index = inference_index
            self._latest_model_frame_index = None
            input_logger = self._input_logger
        frame_index = None
        if input_logger is not None:
            frame_index = input_logger.record_subgoal_images(payload)
        with self._artifact_lock:
            self._latest_model_frame_index = frame_index
        return inference_index

    def _write_policy_observation_artifact(
        self,
        payload: Mapping[str, Any],
        *,
        raw_obs: Mapping[str, Any],
        inference_index: int,
    ) -> dict[str, Any]:
        """Persist the exact post-handler payload sent for a real POLICY inference."""

        session = self._require_tailrl_session()
        store = self._tailrl_observation_store
        identity = session.current_identity
        if store is None or identity is None:
            raise TailRLCollectionProtocolError("TailRL lossless observation store/attempt identity is unavailable")
        capture_timing = self._tailrl_capture_timing(raw_obs)
        reference = store.write(
            payload,
            kind="policy_inference",
            inference_index=inference_index,
            identity=identity.log_context(),
            audit_metadata={"capture_timing": capture_timing},
        )
        return reference.to_dict()

    def _tailrl_capture_timing(self, raw_obs: Mapping[str, Any]) -> dict[str, Any]:
        return _validate_capture_timing(
            raw_obs,
            max_age_seconds=self._cfg.tailrl_capture_max_age_seconds,
            max_skew_seconds=self._cfg.tailrl_capture_max_skew_seconds,
        )

    def _write_human_observation_artifact(
        self,
        raw_obs: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Persist each HUMAN step's model-ready context without lossy video indirection."""

        session = self._require_tailrl_session()
        store = self._tailrl_observation_store
        identity = session.current_identity
        if store is None or identity is None:
            raise TailRLCollectionProtocolError("TailRL lossless observation store/attempt identity is unavailable")
        capture_timing = self._tailrl_capture_timing(raw_obs)
        with self._handler_lock:
            payload = self._handler.build_obs(dict(raw_obs), self._runtime)
        if "capture_timing" in payload:
            raise TailRLCollectionProtocolError(
                "capture_timing is audit-only and must not enter the policy/model payload"
            )
        reference = store.write(
            payload,
            kind=f"human_control_{identity.episode_id}",
            inference_index=session.state_machine.next_command_id,
            identity=identity.log_context(),
            audit_metadata={"capture_timing": capture_timing},
        )
        return reference.to_dict()

    def _write_transition_observation_artifact(
        self,
        raw_obs: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Persist one 30 Hz transition sample; 100 Hz writes use lightweight audit events."""

        session = self._require_tailrl_session()
        store = self._tailrl_observation_store
        identity = session.current_identity
        if store is None or identity is None:
            raise TailRLCollectionProtocolError("TailRL lossless observation store/attempt identity is unavailable")
        capture_timing = self._tailrl_capture_timing(raw_obs)
        with self._handler_lock:
            payload = self._handler.build_obs(dict(raw_obs), self._runtime)
        if "capture_timing" in payload:
            raise TailRLCollectionProtocolError(
                "capture_timing is audit-only and must not enter the policy/model payload"
            )
        reference = store.write(
            payload,
            kind=f"transition_control_{identity.episode_id}",
            inference_index=session.state_machine.next_command_id,
            identity=identity.log_context(),
            audit_metadata={"capture_timing": capture_timing},
        )
        return reference.to_dict()

    def _write_reset_observation_artifact(
        self,
        raw_obs: Mapping[str, Any],
        identity: Any,
    ) -> dict[str, Any]:
        """Persist the exact pre-command observation for one RESET write."""

        session = self._require_tailrl_session()
        store = self._tailrl_observation_store
        if store is None:
            raise TailRLCollectionProtocolError("TailRL lossless observation store is unavailable during RESET")
        capture_timing = self._tailrl_capture_timing(raw_obs)
        with self._handler_lock:
            payload = self._handler.build_obs(dict(raw_obs), self._runtime)
        if "capture_timing" in payload:
            raise TailRLCollectionProtocolError(
                "capture_timing is audit-only and must not enter the RESET model payload"
            )
        reference = store.write(
            payload,
            kind=f"reset_control_{identity.episode_id}",
            inference_index=session.state_machine.next_command_id,
            identity=identity.log_context(),
            audit_metadata={"capture_timing": capture_timing},
        )
        return reference.to_dict()

    def _write_policy_resume_observation_artifact(
        self,
        raw_obs: Mapping[str, Any],
        identity: Any,
    ) -> dict[str, Any]:
        """Persist the current-pose observation used to derive a resume seed."""

        session = self._require_tailrl_session()
        store = self._tailrl_observation_store
        if store is None:
            raise TailRLCollectionProtocolError("TailRL lossless observation store is unavailable during resume")
        capture_timing = self._tailrl_capture_timing(raw_obs)
        with self._handler_lock:
            payload = self._handler.build_obs(dict(raw_obs), self._runtime)
        if "capture_timing" in payload:
            raise TailRLCollectionProtocolError(
                "capture_timing is audit-only and must not enter the resume-seed model payload"
            )
        reference = store.write(
            payload,
            kind=f"policy_resume_seed_{identity.episode_id}",
            inference_index=session.state_machine.next_command_id,
            identity=identity.log_context(),
            audit_metadata={"capture_timing": capture_timing},
        )
        return reference.to_dict()

    @staticmethod
    def _boundary_cam_high(payload: Mapping[str, Any]) -> np.ndarray:
        images = payload.get("images")
        if not isinstance(images, Mapping) or "cam_high" not in images:
            raise TailRLCollectionProtocolError(
                "autonomous boundary observation has no cam_high image for frozen review"
            )
        image = np.asarray(images["cam_high"])
        if image.ndim != 3:
            raise TailRLCollectionProtocolError(f"autonomous boundary cam_high must be rank 3, got {image.shape}")
        if image.shape[0] in (1, 3, 4) and image.shape[-1] not in (1, 3, 4):
            image = np.transpose(image, (1, 2, 0))
        if image.shape[-1] not in (1, 3, 4):
            raise TailRLCollectionProtocolError(
                f"autonomous boundary cam_high has unsupported channel layout {image.shape}"
            )
        if image.shape[-1] == 1:
            image = np.repeat(image, 3, axis=-1)
        elif image.shape[-1] == 4:
            image = image[..., :3]
        return np.ascontiguousarray(image).copy()

    def _write_autonomous_boundary_observation_artifact(
        self,
        raw_obs: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Freeze and verify model-ready evidence sampled at the control boundary."""

        session = self._require_tailrl_session()
        store = self._tailrl_observation_store
        identity = session.current_identity
        if store is None or identity is None:
            raise TailRLCollectionProtocolError("TailRL lossless observation store/attempt identity is unavailable")
        capture_timing = self._tailrl_capture_timing(raw_obs)
        with self._handler_lock:
            payload = self._handler.build_obs(dict(raw_obs), self._runtime)
        if "capture_timing" in payload:
            raise TailRLCollectionProtocolError(
                "capture_timing is audit-only and must not enter the policy/model payload"
            )
        reference = store.write(
            payload,
            kind=f"autonomous_boundary_{identity.episode_id}",
            inference_index=session.state_machine.next_command_id,
            identity=identity.log_context(),
            audit_metadata={"capture_timing": capture_timing},
        ).to_dict()
        decoded = _observation_codec.LosslessObservationStore.load_verified(
            reference,
            expected_identity=identity.log_context(),
        )
        self._tailrl_boundary_preview_ref = dict(reference)
        self._tailrl_boundary_preview_image = self._boundary_cam_high(decoded)
        return reference

    def _capture_autonomous_boundary_observation(self) -> dict[str, Any]:
        """Sample hardware now; never substitute the GUI's latest/live cache."""

        if self._env is None:
            raise TailRLCollectionProtocolError(
                "cannot freeze an autonomous boundary observation without a robot environment"
            )
        with self._env_lock:
            raw_obs = self._env.get_observation()
        return self._write_autonomous_boundary_observation_artifact(raw_obs)

    def _log_step_model_input(self, step: int) -> None:
        with self._artifact_lock:
            input_logger = self._input_logger
            payload = self._latest_model_payload
            raw_obs = self._latest_model_raw_obs
            inference_index = self._latest_model_inference_index
            frame_index = self._latest_model_frame_index
        if input_logger is None or payload is None or raw_obs is None:
            return
        with self._handler_lock:
            mode = self._handler.name
        video_frame_index = None
        recorder = self._video_recorder
        if recorder is not None:
            video_frame_index = recorder.video_frame_count
        input_logger.log_step(
            payload,
            raw_obs,
            step=step,
            inference_index=inference_index,
            mode=mode,
            runtime_snapshot=self._runtime.snapshot(),
            cfg=self._cfg,
            frame_index=frame_index,
            video_frame_index=video_frame_index,
        )

    # ------------------------------------------------------------------ #
    def latest_obs(self) -> Optional[dict]:
        with self._obs_lock:
            return self._latest_obs

    def _store_latest_obs(self, obs: dict) -> None:
        with self._obs_lock:
            self._latest_obs = obs

    def _recording_observation(self) -> Optional[dict]:
        if self._env is None:
            return None
        # get_observation() only snapshots the latest ROS sensor data. Keep it
        # outside _env_lock so video sampling continues during reset/step waits
        # and during blocking Doubao/ForeAct/manual annotation calls.
        return self._env.get_observation()

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def running(self) -> bool:
        return self._running.is_set() and self._thread is not None and self._thread.is_alive()

    def _emit_gripper_status(self, action_arr: np.ndarray) -> None:
        if action_arr.ndim != 1 or action_arr.size <= 13:
            return
        self._on_event(
            "gripper",
            {
                "left": float(action_arr[6]),
                "right": float(action_arr[13]),
            },
        )

    def _episode_artifact_prefix(self) -> str:
        ts = time.strftime("%Y%m%d_%H%M%S")
        stem = _safe_filename_part(self._cfg.video_name or "eval")
        return f"{stem}_{ts}"

    def _start_video_recorder(self, artifact_prefix: str) -> Optional[_MultiCameraVideoRecorder]:
        if not self._cfg.record_video:
            return None
        output_dir = pathlib.Path(self._cfg.video_dir)
        paths = {name: output_dir / f"{artifact_prefix}_video_{name}.mp4" for name in _CONTINUOUS_VIDEO_CAMERAS}
        try:
            recorder = _MultiCameraVideoRecorder(
                paths=paths,
                fps=max(1.0, float(self._cfg.video_fps)),
                obs_provider=self._recording_observation,
                obs_callback=self._store_latest_obs,
                camera_keys=_CONTINUOUS_VIDEO_CAMERAS,
            )
            recorder.start()
        except Exception as e:  # noqa: BLE001
            logger.warning("Video recording disabled: %s", e)
            self._on_event("error", {"msg": f"Video recording disabled: {e}"})
            return None
        details = ", ".join(f"{name}: {path}" for name, path in paths.items())
        self._on_event("info", {"msg": f"Recording continuous camera videos -> {details}"})
        return recorder

    def _start_input_logger(self, artifact_prefix: str) -> Optional[_StepInputLogger]:
        if not self._cfg.log_model_inputs:
            return None
        path = pathlib.Path(self._cfg.video_dir) / f"{artifact_prefix}_log.jsonl"
        try:
            input_logger = _StepInputLogger(
                path=path,
                artifact_prefix=artifact_prefix,
                video_fps=max(1.0, float(self._cfg.video_fps)),
            )
            input_logger.start()
        except Exception as e:  # noqa: BLE001
            logger.warning("Model-input logging disabled: %s", e)
            self._on_event("error", {"msg": f"Model-input logging disabled: {e}"})
            return None
        self._on_event("info", {"msg": f"Logging VLA inputs -> {path}"})
        return input_logger

    def _stop_active_artifacts(self) -> None:
        with self._artifact_lock:
            recorder = self._video_recorder
            input_logger = self._input_logger
            self._video_recorder = None
            self._input_logger = None

        if input_logger is not None:
            input_logger.close()
            msg = f"Saved VLA input log -> {input_logger.path}"
            if input_logger.error:
                msg += f" ({input_logger.error})"
            self._on_event("info", {"msg": msg})
            if input_logger.subgoal_frame_count > 0:
                subgoal_msg = f"Saved subgoal video -> {input_logger.subgoal_video_path}"
                if input_logger.subgoal_error:
                    subgoal_msg += f" ({input_logger.subgoal_error})"
                self._on_event("info", {"msg": subgoal_msg})

        if recorder is not None:
            dropped_by_camera = recorder.stop()
            writer_errors = recorder.writer_errors
            for name, path in recorder.paths.items():
                label = name.replace("_", " ")
                if path.exists() and path.stat().st_size > 0:
                    msg = f"Saved {label} camera video -> {path}"
                else:
                    msg = f"{label.capitalize()} camera video ended without a saved file -> {path}"
                if name in writer_errors:
                    msg += f" ({writer_errors[name]})"
                dropped = dropped_by_camera.get(name, 0)
                if dropped:
                    msg += f" ({dropped} frames dropped)"
                self._on_event("info", {"msg": msg})
            if recorder.sampler_error:
                self._on_event("info", {"msg": f"Video recording issue: {recorder.sampler_error}"})

    def _dispatch_control_command(self, source: _ControlSource, action: np.ndarray) -> bool | dict[str, Any]:
        """Execute a command unless the bridge already owns HUMAN transport.

        Ordinary eval retains the historical boolean result.  A Piper POLICY
        dispatch returns the exact env/bridge/driver acknowledgement that the
        caller must persist with the recorded command.
        """

        if source is _ControlSource.HUMAN and self._executes_human_commands_externally():
            return False
        with self._env_lock:
            needs_exact_ack = source is _ControlSource.POLICY and self._uses_piper_bridge_controller()
            previous_ack = getattr(self._env, "last_command_ack_metadata", None) if needs_exact_ack else None
            self._env.step(action)
            if needs_exact_ack:
                ack = getattr(self._env, "last_command_ack_metadata", None)
                return _validated_policy_apply_ack(
                    ack,
                    expected_active_sides=tuple(self._cfg.tailrl_piper_active_sides),
                    expected_action=action,
                    previous=previous_ack,
                )
        return True

    def _read_human_command_for_observation(
        self,
        raw_observation: Mapping[str, Any],
        observation_timestamp: float,
    ) -> _collection.ControllerCommand:
        """Read the first proven HUMAN write causally after this observation."""

        if self._tailrl_session is None:
            raise RuntimeError("HUMAN command requested without a TailRL session")
        try:
            command = self._tailrl_session.read_human_command(raw_observation)
            timestamp = command.command_timestamp
            if (
                isinstance(timestamp, bool)
                or not isinstance(timestamp, int | float)
                or not math.isfinite(timestamp)
                or float(timestamp) < observation_timestamp
            ):
                raise TailRLCollectionProtocolError(
                    "HUMAN controller did not return a hardware ACK at or after the observation"
                )
            return command
        except Exception:
            self._stop_tailrl_motion_after_failure("HUMAN command/observation alignment failed")
            raise

    def _read_transition_command_for_observation(
        self,
        raw_observation: Mapping[str, Any],
        observation_timestamp: float,
    ) -> _collection.ControllerCommand:
        """Read the first proven bridge transition write after this observation."""

        if self._tailrl_session is None:
            raise RuntimeError("TRANSITION command requested without a TailRL session")
        try:
            command = self._tailrl_session.read_transition_command(raw_observation)
            timestamp = command.command_timestamp
            if (
                isinstance(timestamp, bool)
                or not isinstance(timestamp, int | float)
                or not math.isfinite(timestamp)
                or float(timestamp) < observation_timestamp
            ):
                raise TailRLCollectionProtocolError(
                    "TRANSITION controller did not return a hardware ACK at or after the observation"
                )
            return command
        except Exception:
            self._stop_tailrl_motion_after_failure("TRANSITION command/observation alignment failed")
            raise

    def _record_external_transition_sample(self) -> bool:
        """Persist one causal 30 Hz sample without issuing another robot command."""

        session = self._tailrl_session
        if session is None or not self._executes_transition_commands_externally():
            return False
        if session.snapshot().state is not _ControlState.TRANSITION:
            return False
        # Persist every already-received 100 Hz write before capturing the
        # lower-rate causal sample.  This also seals FIRST_HUMAN at the true
        # first hardware ACK rather than at a later sampled command.
        session.drain_transition_hardware_audit()
        with self._env_lock:
            raw_observation = self._env.get_observation()
        capture_timing = self._tailrl_capture_timing(raw_observation)
        observation_timestamp = float(capture_timing["snapshot_monotonic_seconds"])
        with self._obs_lock:
            self._latest_obs = raw_observation

        # The second drain includes the sampled message's independent audit
        # copy before its 30 Hz control_step is made visible.
        command = self._read_transition_command_for_observation(raw_observation, observation_timestamp)
        session.drain_transition_hardware_audit()
        action = np.asarray(command.action, dtype=np.float64)
        if action.shape != (14,):
            raise TailRLCollectionProtocolError(
                f"TRANSITION controller command must have shape (14,), got {action.shape}"
            )
        conversion = dict(command.conversion or {})
        conversion = _action_conversion_with_capture_timing(conversion, capture_timing)
        observation_ref = self._write_transition_observation_artifact(raw_observation)
        with self._command_boundary_lock:
            if (
                self._stop_evt.is_set()
                or self._reset_evt.is_set()
                or not self._running.is_set()
                or not self._tailrl_transition_hold_evt.is_set()
                or session.snapshot().state is not _ControlState.TRANSITION
            ):
                return False
            session.record_step(
                observation_timestamp=observation_timestamp,
                command_timestamp=command.command_timestamp,
                source=_ControlSource.TRANSITION,
                raw_prediction=None,
                executed_command=action,
                action_conversion=conversion,
                chunk_metadata=None,
                observation_ref=observation_ref,
            )
        self._step_count += 1
        self._on_event("step", {"step": self._step_count})
        return True

    def _commit_control_step(
        self,
        *,
        source: _ControlSource,
        action: np.ndarray,
        observation_timestamp: float,
        raw_prediction: np.ndarray | None,
        action_conversion: Mapping[str, Any],
        chunk_metadata: Mapping[str, Any] | None,
        observation_ref: Mapping[str, Any] | None,
    ) -> np.ndarray | None:
        """Atomically re-check, publish, and account for one command boundary.

        Policy inference deliberately happens outside this lock.  A GUI
        takeover may therefore invalidate an expensive in-flight proposal,
        but it can never freeze an autonomous boundary between publishing that
        proposal and recording the corresponding executed command.
        """

        with self._command_boundary_lock:
            # An acknowledgement may arrive while preprocessing or inference
            # is blocked. Apply it at this final command boundary and discard
            # the proposal from the old source.
            if self._poll_tailrl_controller():
                return None
            if self._tailrl_transition_hold_evt.is_set():
                return None
            if self._stop_evt.is_set() or not self._running.is_set():
                return None
            if self._manual_control_evt.is_set() or self._reset_evt.is_set():
                return None
            if source is _ControlSource.POLICY:
                self._assert_piper_policy_ready()

            executed_action = action
            conversion = action_conversion
            if source is _ControlSource.POLICY:
                # Saturate only the two physical Piper gripper commands.
                # ``raw_prediction`` and its Flow-SDE trace remain the
                # untouched behavior-policy sample.
                executed_action, gripper_saturation = _saturate_policy_grippers_for_execution(action)
                conversion = dict(action_conversion)
                conversion["gripper_saturation"] = gripper_saturation

            self._emit_gripper_status(executed_action)
            try:
                dispatch_result = self._dispatch_control_command(source, executed_action)
            except Exception:
                # A timed-out exact ACK is ambiguous: the ROS target may still
                # arrive later.  While the command boundary mutex is held,
                # synchronously establish a bridge pause; if that cannot be
                # acknowledged, `_pause_piper_policy` latches an irreversible
                # hold.  No command record is emitted on this path.
                if source is _ControlSource.POLICY and self._uses_piper_bridge_controller():
                    self._pause_piper_policy("POLICY command apply acknowledgement failed")
                raise
            command_timestamp = time.monotonic()
            if isinstance(dispatch_result, Mapping):
                conversion = dict(conversion)
                conversion["policy_apply_ack"] = dict(dispatch_result)
                command_timestamp = float(dispatch_result["ack_receipt_monotonic_seconds"])
            elif source is _ControlSource.HUMAN and self._executes_human_commands_externally():
                controller_timestamp = conversion.get("controller_command_timestamp")
                if (
                    isinstance(controller_timestamp, bool)
                    or not isinstance(controller_timestamp, int | float)
                    or not math.isfinite(controller_timestamp)
                ):
                    self._hold_independent_controller("HUMAN command omitted its hardware ACK timestamp")
                    raise TailRLCollectionProtocolError("HUMAN command timestamp must be a finite hardware ACK time")
                command_timestamp = float(controller_timestamp)
                if command_timestamp < observation_timestamp:
                    self._hold_independent_controller("HUMAN command predates its recorded observation")
                    raise TailRLCollectionProtocolError(
                        "HUMAN hardware command timestamp predates the recorded observation"
                    )
            try:
                if self._tailrl_session is not None:
                    if observation_ref is None:
                        raise TailRLCollectionProtocolError(
                            "TailRL control step is missing its lossless observation reference"
                        )
                    self._tailrl_session.record_step(
                        observation_timestamp=observation_timestamp,
                        command_timestamp=command_timestamp,
                        source=source,
                        raw_prediction=raw_prediction,
                        executed_command=executed_action,
                        action_conversion=conversion,
                        chunk_metadata=chunk_metadata,
                        observation_ref=observation_ref,
                    )
            except Exception:
                # Successful physical dispatch without durable accounting is
                # also an ambiguous boundary.  Revoke POLICY ownership before
                # propagating the storage/validation failure.
                if source is _ControlSource.POLICY and self._uses_piper_bridge_controller():
                    self._pause_piper_policy("POLICY command record failed after apply acknowledgement")
                elif source is _ControlSource.HUMAN and self._executes_human_commands_externally():
                    self._hold_independent_controller("HUMAN command record failed after apply acknowledgement")
                raise
            return executed_action

    # ------------------------------------------------------------------ #
    def _run_loop(self) -> None:
        period = 1.0 / max(1.0, self._cfg.max_hz)
        self._input_log_counter = 0
        artifact_prefix = self._episode_artifact_prefix()
        recorder = self._start_video_recorder(artifact_prefix)
        input_logger = self._start_input_logger(artifact_prefix)
        with self._artifact_lock:
            self._video_recorder = recorder
            self._input_logger = input_logger

        episode_started = False
        try:
            try:
                reserved_identity = None
                if self._tailrl_session is not None:
                    reserved_identity = self._tailrl_session.reserve_attempt(
                        group_id=self._cfg.tailrl_group_id,
                        initial_config_id=self._cfg.tailrl_reset_config_id,
                    )
                try:
                    with self._command_boundary_lock:
                        if self._tailrl_session is None:
                            self._assert_piper_policy_ready()
                            with self._env_lock:
                                reset_result = self._env.reset()
                                reset_obs = getattr(reset_result, "observation", None) or self._env.get_observation()
                            self._assert_piper_policy_ready()
                            self._store_latest_obs(reset_obs)
                        else:
                            self._assert_piper_reset_ready()
                            attempt, _ = self._execute_reserved_tailrl_reset(
                                self._tailrl_session,
                                reserved_identity,
                                reset_confirmed=self._cfg.tailrl_reset_confirmed,
                                confirmed_by=self._cfg.tailrl_reset_confirmed_by,
                            )
                except Exception:
                    raise
                if self._tailrl_session is not None:
                    self._emit_tailrl_status(f"Attempt {attempt} started from confirmed reset config.")
                episode_started = True
                self._on_event("episode_start", {})
            except Exception as e:  # noqa: BLE001
                logger.exception("Reset failed")
                self._on_event("error", {"msg": f"Reset failed: {e}"})
                if self._tailrl_session is not None:
                    self._emit_tailrl_status(f"Attempt start failed: {e}. The reserved member slot remains occupied.")
                return

            while not self._stop_evt.is_set() and (
                self._tailrl_session is not None or self._step_count < self._cfg.max_steps
            ):
                self._drain_tailrl_requests()
                if self._tailrl_transition_hold_evt.is_set():
                    # Preserve the physical ordering: first durably drain the
                    # bridge's 100 Hz applied-command audit, then record at
                    # most one causal 30 Hz observation/command pair, and only
                    # then allow READY/commit to make HUMAN effective.  A fast
                    # transition therefore cannot skip its first real write.
                    transition_started = time.time()
                    try:
                        if (
                            self._running.is_set()
                            and self._executes_transition_commands_externally()
                            and self._tailrl_session is not None
                            and self._tailrl_session.snapshot().state is _ControlState.TRANSITION
                        ):
                            self._record_external_transition_sample()
                        else:
                            with self._env_lock:
                                obs_now = self._env.get_observation()
                            with self._obs_lock:
                                self._latest_obs = obs_now
                        self._poll_tailrl_controller()
                    except Exception as e:  # noqa: BLE001
                        logger.exception("TRANSITION audit/record failed")
                        self._stop_tailrl_motion_after_failure("TRANSITION audit/record failed")
                        if self._tailrl_session is not None:
                            self._tailrl_session.record_collection_failure(
                                str(e),
                                stage="transition_control",
                            )
                        self._running.clear()
                        self._on_event("error", {"msg": f"TailRL TRANSITION audit failed closed: {e}"})
                    transition_period = max(period, 1.0 / 30.0)
                    transition_elapsed = time.time() - transition_started
                    if transition_elapsed < transition_period:
                        time.sleep(transition_period - transition_elapsed)
                    continue

                self._poll_tailrl_controller()
                if self._reset_evt.is_set():
                    with self._command_boundary_lock:
                        self._reset_evt.clear()
                        if self._tailrl_session is not None:
                            self._on_event(
                                "error",
                                {
                                    "msg": "Queued standalone return-to-zero was rejected during TailRL; "
                                    "start a reserved attempt to run audited RESET."
                                },
                            )
                            continue
                        if self._controller_held or self._independent_controller_may_own_motion():
                            self._hold_independent_controller("queued physical reset reached HUMAN control")
                            self._on_event(
                                "error",
                                {
                                    "msg": "Queued return-to-zero rejected because the independent HUMAN "
                                    "controller may own motion; restart/reconnect before resetting."
                                },
                            )
                            continue
                        try:
                            self._on_event("info", {"msg": "Return-to-zero in progress ..."})
                            if not self._resume_piper_policy_with_current_pose("physical reset"):
                                continue
                            if self._tailrl_session is not None and self._tailrl_session.snapshot().attempt_active:
                                self._tailrl_session.abort_attempt(_EndReason.DATA_TRUNCATION)
                            with self._env_lock:
                                self._env.reset()
                            if self._broker is not None:
                                if self._tailrl_session is not None:
                                    self._tailrl_session.cancel_active_policy_decision(reason="physical_reset")
                                self._broker.reset()
                            if self._uses_piper_bridge_controller() and not self._pause_piper_policy(
                                "physical reset completed"
                            ):
                                continue
                            if self._tailrl_session is not None:
                                self._tailrl_pending_takeover_boundary_ref = None
                                self._tailrl_transition_hold_evt.clear()
                                self._running.clear()
                                self._emit_tailrl_status(
                                    "Physical reset completed; confirm a reset config and start a new attempt."
                                )
                            self._on_event("info", {"msg": "Return-to-zero done."})
                        except Exception as e:  # noqa: BLE001
                            if self._uses_piper_bridge_controller():
                                self._latch_piper_controller_unusable(str(e))
                            self._on_event("error", {"msg": f"RTZ failed: {e}"})

                if not self._running.is_set():
                    # Still publish observations to the GUI even when paused.
                    try:
                        with self._env_lock:
                            obs_now = self._env.get_observation()
                        with self._obs_lock:
                            self._latest_obs = obs_now
                    except Exception:  # noqa: BLE001
                        pass
                    time.sleep(0.05)
                    continue

                t0 = time.time()
                failed_chunk_metadata = None
                try:
                    with self._env_lock:
                        raw_obs = self._env.get_observation()
                    observation_timestamp = time.monotonic()
                    capture_timing = None
                    if self._tailrl_session is not None:
                        capture_timing = self._tailrl_capture_timing(raw_obs)
                        observation_timestamp = capture_timing["snapshot_monotonic_seconds"]
                    with self._obs_lock:
                        self._latest_obs = raw_obs

                    source = _ControlSource.POLICY
                    if self._tailrl_session is not None:
                        source = self._tailrl_session.actual_control_source()

                    raw_prediction = None
                    chunk_metadata = None
                    observation_ref = None
                    if source is _ControlSource.HUMAN:
                        human_command = self._read_human_command_for_observation(raw_obs, observation_timestamp)
                        observation_ref = self._write_human_observation_artifact(raw_obs)
                        # The bridge reports the exact float64 values already
                        # applied at 100 Hz.  Do not round the canonical 0.1 m
                        # boundary back above 0.1 via np.float32 here.
                        action_arr = np.asarray(human_command.action, dtype=np.float64)
                        if action_arr.shape != (14,):
                            raise ValueError(f"HUMAN controller command must have shape (14,), got {action_arr.shape}")
                        action_conversion = dict(
                            human_command.conversion
                            or {
                                "name": "controller_adapter",
                                "adapter_status": self._controller_adapter.status,
                            }
                        )
                        action_conversion["controller_command_timestamp"] = human_command.command_timestamp
                    else:
                        if self._tailrl_session is not None:
                            self._tailrl_session.accept_policy_observation(observation_timestamp)
                        with self._handler_lock:
                            handler = self._handler
                        reset_broker = handler.before_control_step(
                            raw_obs,
                            self._runtime,
                            self._step_count,
                            cancel_check=lambda: self._stop_evt.is_set() or not self._running.is_set(),
                        )
                        if reset_broker and self._broker is not None:
                            if self._tailrl_session is not None:
                                self._tailrl_session.cancel_active_policy_decision(
                                    reason="mode_handler_requested_replan"
                                )
                            self._broker.reset()
                        if self._replan_evt.is_set() and self._broker is not None:
                            self._replan_evt.clear()
                            if self._tailrl_session is not None:
                                self._tailrl_session.cancel_active_policy_decision(reason="operator_requested_replan")
                            self._broker.reset()
                        if self._stop_evt.is_set():
                            break
                        if not self._running.is_set():
                            continue

                        action = self._broker.infer(raw_obs)
                        failed_chunk_metadata = action.get("action_chunk_broker")
                        raw_prediction = np.asarray(action["actions"]).copy()
                        action_arr = np.asarray(raw_prediction, dtype=np.float32)
                        if self._tailrl_session is not None:
                            if action_arr.shape != (14,):
                                raise TailRLCollectionProtocolError(
                                    f"TailRL executable action must have shape (14,), got {action_arr.shape}"
                                )
                            chunk_metadata, observation_ref = _accept_tailrl_policy_action(
                                self._tailrl_session,
                                action,
                            )
                        else:
                            chunk_metadata = action.get("action_chunk_broker")
                        action_conversion = {
                            "name": "numpy_float32",
                            "input_dtype": str(raw_prediction.dtype),
                            "input_shape": list(raw_prediction.shape),
                        }
                    if capture_timing is not None:
                        action_conversion = _action_conversion_with_capture_timing(
                            action_conversion,
                            capture_timing,
                        )
                    executed_action = self._commit_control_step(
                        source=source,
                        action=action_arr,
                        observation_timestamp=observation_timestamp,
                        raw_prediction=raw_prediction,
                        action_conversion=action_conversion,
                        chunk_metadata=chunk_metadata,
                        observation_ref=observation_ref,
                    )
                    if executed_action is None:
                        continue
                    self._step_count += 1
                    self._on_event("step", {"step": self._step_count})
                    if source is _ControlSource.POLICY:
                        self._log_step_model_input(self._step_count)
                    if (
                        self._tailrl_session is not None
                        and self._step_count >= self._cfg.max_steps
                        and self._tailrl_session.snapshot().attempt_active
                    ):
                        with self._command_boundary_lock:
                            self._running.clear()
                            self._cancel_tailrl_policy_work("maximum_step_count_reached")
                            state = self._tailrl_session.snapshot().state
                            if self._uses_piper_bridge_controller() and state is _ControlState.POLICY:
                                if not self._pause_piper_policy("maximum step count reached"):
                                    continue
                            elif not self._hold_independent_controller("maximum step count reached"):
                                continue
                            self._end_tailrl_attempt(self._tailrl_session, _EndReason.TIMEOUT)
                            self._emit_tailrl_status("Maximum step count reached; attempt ended as timeout.")
                except _broker.StalePolicyResultError:
                    logger.info("Discarded a cancelled in-flight policy result")
                    continue
                except _TailRLControllerSafetyError as e:
                    logger.exception("Piper controller failed its final POLICY phase gate")
                    if self._tailrl_session is not None:
                        self._tailrl_session.record_collection_failure(
                            str(e),
                            stage="piper_policy_command_gate",
                        )
                        self._tailrl_session.cancel_active_policy_decision(reason="piper_controller_unavailable")
                        if self._tailrl_session.snapshot().attempt_active:
                            self._tailrl_session.abort_attempt(_EndReason.DEVICE_INTERRUPTION)
                    if self._broker is not None:
                        self._broker.cancel_pending()
                    self._running.clear()
                    self._on_event(
                        "error",
                        {"msg": f"TailRL stopped before POLICY command; bridge restart/reconnect required: {e}"},
                    )
                    continue
                except _TailRLCaptureTimingError as e:
                    logger.exception("TailRL rejected unsafe observation capture timing")
                    if self._tailrl_session is not None:
                        self._stop_tailrl_motion_after_failure("TailRL observation capture timing failure")
                        self._tailrl_session.record_collection_failure(
                            str(e),
                            stage="observation_capture_timing",
                        )
                        self._tailrl_session.cancel_active_policy_decision(reason="observation_capture_timing")
                    if self._broker is not None:
                        self._broker.cancel_pending()
                    self._running.clear()
                    self._on_event(
                        "error",
                        {"msg": f"TailRL fail-closed before robot command: {e}"},
                    )
                    continue
                except TailRLCollectionProtocolError as e:
                    logger.exception("TailRL policy protocol rejected the command")
                    if self._tailrl_session is not None:
                        self._stop_tailrl_motion_after_failure("TailRL policy protocol failure")
                        self._tailrl_session.record_policy_protocol_failure(
                            str(e),
                            chunk_metadata=failed_chunk_metadata,
                        )
                        self._tailrl_session.cancel_active_policy_decision(reason="policy_protocol_failure")
                    if self._broker is not None:
                        self._broker.cancel_pending()
                    self._running.clear()
                    self._on_event(
                        "error",
                        {"msg": f"TailRL fail-closed before robot command: {e}"},
                    )
                    continue
                except Exception as e:  # noqa: BLE001
                    logger.exception("Inference / step failed")
                    if self._tailrl_session is not None:
                        self._stop_tailrl_motion_after_failure("collection runtime failure")
                        self._tailrl_session.record_collection_failure(
                            str(e),
                            stage="control_loop",
                        )
                        self._tailrl_session.cancel_active_policy_decision(reason="collection_runtime_failure")
                        if self._broker is not None:
                            self._broker.cancel_pending()
                        self._running.clear()
                    self._on_event("error", {"msg": f"Step failed: {e}"})
                    time.sleep(0.5)
                    continue

                elapsed = time.time() - t0
                if elapsed < period:
                    time.sleep(period - elapsed)
        finally:
            if self._tailrl_session is not None and self._tailrl_session.snapshot().attempt_active:
                reason = (
                    _EndReason.TIMEOUT
                    if self._step_count >= self._cfg.max_steps and not self._stop_evt.is_set()
                    else _EndReason.OPERATOR_STOP
                )
                if reason is _EndReason.TIMEOUT:
                    self._end_tailrl_attempt(self._tailrl_session, reason)
                    self._emit_tailrl_status("Maximum step count reached; attempt ended as timeout.")
                else:
                    self._tailrl_session.abort_attempt(reason)
            self._stop_active_artifacts()
        if episode_started:
            self._on_event("episode_end", {"steps": self._step_count})
