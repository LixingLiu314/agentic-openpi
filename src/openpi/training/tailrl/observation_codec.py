"""Strict, lossless observation artifacts for TailRL policy and correction data."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import os
import pathlib
import tempfile
from typing import Any

import numpy as np

OBSERVATION_CODEC_VERSION = "tailrl_observation_npz_v1"
RESET_CONTROL_KIND_PREFIX = "reset_control_"


class ObservationArtifactError(RuntimeError):
    """Base class for missing, corrupt, or unsupported observation artifacts."""


class ObservationArtifactMissingError(ObservationArtifactError):
    pass


class ObservationArtifactIntegrityError(ObservationArtifactError):
    pass


class ObservationArtifactCodecError(ObservationArtifactError):
    pass


def _sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_component(value: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in "._-" else "_" for char in value)
    return (cleaned.strip("._-") or "artifact")[:100]


def _strict_json(value: Any, path: str = "metadata") -> Any:
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        if not np.isfinite(value):
            raise ObservationArtifactCodecError(f"{path} cannot contain NaN or Inf")
        return value
    if isinstance(value, np.generic):
        return _strict_json(value.item(), path)
    if isinstance(value, list | tuple):
        return [_strict_json(item, f"{path}[{index}]") for index, item in enumerate(value)]
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ObservationArtifactCodecError(f"{path} mapping keys must be strings")
            result[key] = _strict_json(item, f"{path}.{key}")
        return result
    raise ObservationArtifactCodecError(f"{path} is not strict JSON: {type(value).__name__}")


@dataclass(frozen=True)
class ObservationArtifactRef:
    codec_version: str
    kind: str
    inference_index: int
    npz_path: str
    npz_sha256: str
    manifest_path: str
    manifest_sha256: str

    def to_dict(self) -> dict[str, str | int]:
        return {
            "codec_version": self.codec_version,
            "kind": self.kind,
            "inference_index": self.inference_index,
            "npz_path": self.npz_path,
            "npz_sha256": self.npz_sha256,
            "manifest_path": self.manifest_path,
            "manifest_sha256": self.manifest_sha256,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ObservationArtifactRef:
        required = {
            "codec_version",
            "kind",
            "inference_index",
            "npz_path",
            "npz_sha256",
            "manifest_path",
            "manifest_sha256",
        }
        missing = required.difference(value)
        if missing:
            raise ObservationArtifactCodecError(f"observation reference is missing {sorted(missing)}")
        reference = cls(**{key: value[key] for key in required})
        if not isinstance(reference.codec_version, str):
            raise ObservationArtifactCodecError("observation reference codec_version must be a string")
        if not isinstance(reference.kind, str) or not reference.kind:
            raise ObservationArtifactCodecError("observation reference kind must be a non-empty string")
        if (
            isinstance(reference.inference_index, bool)
            or not isinstance(reference.inference_index, int)
            or reference.inference_index < 0
        ):
            raise ObservationArtifactCodecError("observation reference inference_index must be a non-negative integer")
        for name in ("npz_path", "npz_sha256", "manifest_path", "manifest_sha256"):
            if not isinstance(getattr(reference, name), str) or not getattr(reference, name):
                raise ObservationArtifactCodecError(f"observation reference {name} must be a non-empty string")
        return reference


def reset_control_artifact_kind(episode_id: str) -> str:
    """Return the episode-bound artifact kind for one RESET command."""

    if not isinstance(episode_id, str) or not episode_id.strip():
        raise ObservationArtifactCodecError("episode_id must be a non-empty string")
    return f"{RESET_CONTROL_KIND_PREFIX}{episode_id}"


def validate_reset_control_reference(
    value: ObservationArtifactRef | Mapping[str, Any],
    *,
    episode_id: str,
    command_id: int,
) -> ObservationArtifactRef:
    """Bind a RESET sidecar reference to its episode and global command ID."""

    reference = value if isinstance(value, ObservationArtifactRef) else ObservationArtifactRef.from_dict(value)
    if reference.codec_version != OBSERVATION_CODEC_VERSION:
        raise ObservationArtifactCodecError(f"unsupported observation codec {reference.codec_version!r}")
    expected_kind = reset_control_artifact_kind(episode_id)
    if reference.kind != expected_kind:
        raise ObservationArtifactCodecError(f"RESET observation artifact kind must be {expected_kind!r}")
    if isinstance(command_id, bool) or not isinstance(command_id, int) or command_id < 0:
        raise ObservationArtifactCodecError("RESET command_id must be a non-negative integer")
    if reference.inference_index != command_id:
        raise ObservationArtifactCodecError(
            f"RESET observation inference_index {reference.inference_index} does not match command_id {command_id}"
        )
    return reference


def _encode_payload(value: Any, arrays: dict[str, np.ndarray], path: str = "payload") -> dict[str, Any]:
    if isinstance(value, np.ndarray):
        array = np.asarray(value)
        if array.dtype.hasobject:
            raise ObservationArtifactCodecError(f"{path} has object dtype; pickle is forbidden")
        key = f"array_{len(arrays):06d}"
        arrays[key] = np.ascontiguousarray(array)
        return {
            "type": "ndarray",
            "key": key,
            "dtype": array.dtype.str,
            "shape": list(array.shape),
        }
    if isinstance(value, np.generic):
        return _encode_payload(value.item(), arrays, path)
    if value is None:
        return {"type": "none"}
    if isinstance(value, bool):
        return {"type": "bool", "value": value}
    if isinstance(value, int):
        return {"type": "int", "value": value}
    if isinstance(value, float):
        if not np.isfinite(value):
            raise ObservationArtifactCodecError(f"{path} cannot contain NaN or Inf")
        return {"type": "float", "value": value}
    if isinstance(value, str):
        return {"type": "str", "value": value}
    if isinstance(value, Mapping):
        items: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ObservationArtifactCodecError(f"{path} mapping keys must be strings")
            items[key] = _encode_payload(item, arrays, f"{path}.{key}")
        return {"type": "mapping", "items": items}
    if isinstance(value, list | tuple):
        return {
            "type": "tuple" if isinstance(value, tuple) else "list",
            "items": [_encode_payload(item, arrays, f"{path}[{index}]") for index, item in enumerate(value)],
        }
    raise ObservationArtifactCodecError(f"{path} cannot be encoded without pickle: {type(value).__name__}")


def _decode_payload(node: Mapping[str, Any], arrays: Mapping[str, np.ndarray], path: str = "payload") -> Any:
    node_type = node.get("type")
    if node_type == "ndarray":
        key = node.get("key")
        if not isinstance(key, str) or key not in arrays:
            raise ObservationArtifactIntegrityError(f"{path} references missing array {key!r}")
        array = np.asarray(arrays[key])
        if array.dtype.hasobject:
            raise ObservationArtifactIntegrityError(f"{path} decoded an object array")
        if array.dtype.str != node.get("dtype") or list(array.shape) != node.get("shape"):
            raise ObservationArtifactIntegrityError(f"{path} dtype/shape does not match manifest")
        return array.copy()
    if node_type == "none":
        return None
    if node_type in {"bool", "int", "float", "str"}:
        return node.get("value")
    if node_type == "mapping":
        items = node.get("items")
        if not isinstance(items, Mapping):
            raise ObservationArtifactIntegrityError(f"{path} mapping node is malformed")
        return {key: _decode_payload(item, arrays, f"{path}.{key}") for key, item in items.items()}
    if node_type in {"list", "tuple"}:
        items = node.get("items")
        if not isinstance(items, list):
            raise ObservationArtifactIntegrityError(f"{path} sequence node is malformed")
        decoded = [_decode_payload(item, arrays, f"{path}[{index}]") for index, item in enumerate(items)]
        return tuple(decoded) if node_type == "tuple" else decoded
    raise ObservationArtifactIntegrityError(f"{path} has unknown manifest node type {node_type!r}")


class LosslessObservationStore:
    """Write and verify uncompressed NPZ payloads with a separately hashed manifest.

    Uncompressed NPY members avoid CPU-heavy ZIP deflate in the HUMAN control
    path.  NPZ remains lossless; callers that require real-time guarantees must
    benchmark the target storage/controller integration.
    """

    def __init__(self, root: str | pathlib.Path) -> None:
        self.root = pathlib.Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def write(
        self,
        payload: Mapping[str, Any],
        *,
        kind: str,
        inference_index: int,
        identity: Mapping[str, Any],
        audit_metadata: Mapping[str, Any] | None = None,
    ) -> ObservationArtifactRef:
        if not isinstance(payload, Mapping):
            raise ObservationArtifactCodecError("wire payload must be a mapping")
        if not isinstance(kind, str) or not kind.strip():
            raise ObservationArtifactCodecError("artifact kind must be a non-empty string")
        if isinstance(inference_index, bool) or not isinstance(inference_index, int) or inference_index < 0:
            raise ObservationArtifactCodecError("inference_index must be a non-negative integer")
        arrays: dict[str, np.ndarray] = {}
        payload_node = _encode_payload(payload, arrays)
        identity_json = _strict_json(dict(identity), "identity")
        audit_json = _strict_json(dict(audit_metadata or {}), "audit_metadata")
        stem = f"{inference_index:08d}_{_safe_component(kind)}"
        npz_path = self.root / f"{stem}.npz"
        manifest_path = self.root / f"{stem}.manifest.json"
        if npz_path.exists() or manifest_path.exists():
            raise FileExistsError(f"observation artifact {stem!r} already exists")

        fd, temporary_name = tempfile.mkstemp(prefix=f".{stem}.", suffix=".npz", dir=self.root)
        os.close(fd)
        temporary_npz = pathlib.Path(temporary_name)
        try:
            with temporary_npz.open("wb") as file:
                np.savez(file, **arrays)
            npz_digest = _sha256(temporary_npz)
            manifest = {
                "codec_version": OBSERVATION_CODEC_VERSION,
                "kind": kind.strip(),
                "inference_index": inference_index,
                "identity": identity_json,
                # Audit-only metadata deliberately stays outside ``payload``:
                # training and policy readers decode exactly the same model
                # mapping as before.  The reference's manifest SHA-256 covers
                # this field along with the payload description and identity.
                "audit_metadata": audit_json,
                "npz_file": npz_path.name,
                "npz_sha256": npz_digest,
                "payload": payload_node,
                "array_keys": sorted(arrays),
            }
            manifest_bytes = json.dumps(
                manifest,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
            fd, temporary_manifest_name = tempfile.mkstemp(prefix=f".{stem}.", suffix=".manifest.json", dir=self.root)
            os.close(fd)
            temporary_manifest = pathlib.Path(temporary_manifest_name)
            try:
                temporary_manifest.write_bytes(manifest_bytes)
                os.replace(temporary_npz, npz_path)
                os.replace(temporary_manifest, manifest_path)
            finally:
                temporary_manifest.unlink(missing_ok=True)
        finally:
            temporary_npz.unlink(missing_ok=True)

        return ObservationArtifactRef(
            codec_version=OBSERVATION_CODEC_VERSION,
            kind=kind.strip(),
            inference_index=inference_index,
            npz_path=str(npz_path),
            npz_sha256=npz_digest,
            manifest_path=str(manifest_path),
            manifest_sha256=_sha256(manifest_path),
        )

    @staticmethod
    def load(reference: ObservationArtifactRef | Mapping[str, Any]) -> dict[str, Any]:
        return LosslessObservationStore.load_verified(reference)

    @staticmethod
    def load_verified(
        reference: ObservationArtifactRef | Mapping[str, Any],
        *,
        expected_identity: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Load after cross-checking the reference, manifest, and optional log identity."""

        _, manifest, npz_path = LosslessObservationStore._verified_manifest(
            reference,
            expected_identity=expected_identity,
        )
        try:
            with np.load(npz_path, allow_pickle=False) as archive:
                expected_keys = set(manifest.get("array_keys", []))
                if set(archive.files) != expected_keys:
                    raise ObservationArtifactIntegrityError("observation NPZ array keys differ from manifest")
                arrays = {key: archive[key] for key in archive.files}
        except (OSError, ValueError) as exc:
            raise ObservationArtifactIntegrityError("observation NPZ cannot be decoded without pickle") from exc
        payload = _decode_payload(manifest.get("payload", {}), arrays)
        if not isinstance(payload, dict):
            raise ObservationArtifactIntegrityError("decoded observation payload is not a mapping")
        return payload

    @staticmethod
    def load_audit_metadata(
        reference: ObservationArtifactRef | Mapping[str, Any],
        *,
        expected_identity: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return integrity-verified audit metadata without changing payload decoding.

        Legacy manifests without the optional field decode as an empty mapping.
        Both the NPZ and manifest hashes are checked before metadata is exposed.
        """

        _, manifest, _ = LosslessObservationStore._verified_manifest(
            reference,
            expected_identity=expected_identity,
        )
        audit_metadata = manifest.get("audit_metadata", {})
        if not isinstance(audit_metadata, Mapping):
            raise ObservationArtifactIntegrityError("observation manifest audit_metadata is malformed")
        try:
            strict = _strict_json(dict(audit_metadata), "audit_metadata")
        except ObservationArtifactCodecError as exc:
            raise ObservationArtifactIntegrityError("observation manifest audit_metadata is not strict JSON") from exc
        return dict(strict)

    @staticmethod
    def _verified_manifest(
        reference: ObservationArtifactRef | Mapping[str, Any],
        *,
        expected_identity: Mapping[str, Any] | None,
    ) -> tuple[ObservationArtifactRef, dict[str, Any], pathlib.Path]:
        if not isinstance(reference, ObservationArtifactRef):
            reference = ObservationArtifactRef.from_dict(reference)
        if reference.codec_version != OBSERVATION_CODEC_VERSION:
            raise ObservationArtifactCodecError(f"unsupported observation codec {reference.codec_version!r}")
        npz_path = pathlib.Path(reference.npz_path)
        manifest_path = pathlib.Path(reference.manifest_path)
        for path in (npz_path, manifest_path):
            if not path.is_file():
                raise ObservationArtifactMissingError(f"observation artifact is missing: {path}")
        if _sha256(npz_path) != reference.npz_sha256:
            raise ObservationArtifactIntegrityError("observation NPZ sha256 mismatch")
        if _sha256(manifest_path) != reference.manifest_sha256:
            raise ObservationArtifactIntegrityError("observation manifest sha256 mismatch")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ObservationArtifactIntegrityError("observation manifest is not valid JSON") from exc
        if not isinstance(manifest, dict):
            raise ObservationArtifactIntegrityError("observation manifest root is not a mapping")
        if manifest.get("codec_version") != OBSERVATION_CODEC_VERSION:
            raise ObservationArtifactIntegrityError("observation manifest codec mismatch")
        if manifest.get("kind") != reference.kind:
            raise ObservationArtifactIntegrityError("observation manifest kind differs from reference")
        if manifest.get("inference_index") != reference.inference_index:
            raise ObservationArtifactIntegrityError("observation manifest inference_index differs from reference")
        if manifest.get("npz_file") != npz_path.name:
            raise ObservationArtifactIntegrityError("observation manifest NPZ filename mismatch")
        if manifest.get("npz_sha256") != reference.npz_sha256:
            raise ObservationArtifactIntegrityError("observation manifest references a different NPZ")
        manifest_identity = manifest.get("identity")
        if not isinstance(manifest_identity, Mapping):
            raise ObservationArtifactIntegrityError("observation manifest identity is malformed")
        audit_metadata = manifest.get("audit_metadata", {})
        if not isinstance(audit_metadata, Mapping):
            raise ObservationArtifactIntegrityError("observation manifest audit_metadata is malformed")
        try:
            _strict_json(dict(audit_metadata), "audit_metadata")
        except ObservationArtifactCodecError as exc:
            raise ObservationArtifactIntegrityError("observation manifest audit_metadata is not strict JSON") from exc
        if expected_identity is not None:
            expected = _strict_json(dict(expected_identity), "expected_identity")
            mismatched = {
                key: (manifest_identity.get(key), value)
                for key, value in expected.items()
                if manifest_identity.get(key) != value
            }
            if mismatched:
                raise ObservationArtifactIntegrityError(
                    f"observation manifest identity differs from expected log identity: {mismatched}"
                )
        return reference, manifest, npz_path


__all__ = [
    "OBSERVATION_CODEC_VERSION",
    "RESET_CONTROL_KIND_PREFIX",
    "LosslessObservationStore",
    "ObservationArtifactCodecError",
    "ObservationArtifactError",
    "ObservationArtifactIntegrityError",
    "ObservationArtifactMissingError",
    "ObservationArtifactRef",
    "reset_control_artifact_kind",
    "validate_reset_control_reference",
]
