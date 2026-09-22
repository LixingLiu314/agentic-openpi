from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from openpi.training.tailrl.observation_codec import LosslessObservationStore
from openpi.training.tailrl.observation_codec import ObservationArtifactCodecError
from openpi.training.tailrl.observation_codec import ObservationArtifactIntegrityError
from openpi.training.tailrl.observation_codec import ObservationArtifactMissingError
from openpi.training.tailrl.observation_codec import reset_control_artifact_kind
from openpi.training.tailrl.observation_codec import validate_reset_control_reference


def _payload() -> dict:
    return {
        "images": {
            "base_0_rgb": np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3),
            "left_wrist_0_rgb": np.full((3, 2, 3), 17, dtype=np.uint8),
            "right_wrist_0_rgb": np.full((2, 3, 3), 29, dtype=np.uint8),
        },
        "state": np.linspace(-1, 1, 14, dtype=np.float32),
        "prompt": "insert the block",
        "extra": {"mask": np.array([True, False]), "keys": (1, 2)},
    }


def _identity() -> dict[str, object]:
    return {
        "round_id": "round-1",
        "policy_version": "policy-1",
        "group_id": "group-a",
        "episode_id": "round-1/episode-0000",
        "initial_config_id": "reset-a",
        "member_index": 0,
    }


def test_lossless_roundtrip_and_identity_verification(tmp_path) -> None:
    store = LosslessObservationStore(tmp_path)
    reference = store.write(
        _payload(),
        kind="policy_inference",
        inference_index=3,
        identity=_identity(),
    )

    decoded = store.load_verified(reference, expected_identity=_identity())
    assert decoded["prompt"] == "insert the block"
    assert decoded["extra"]["keys"] == (1, 2)
    for key, expected in _payload()["images"].items():
        np.testing.assert_array_equal(decoded["images"][key], expected)
    np.testing.assert_array_equal(decoded["state"], _payload()["state"])


def test_missing_and_tampered_artifacts_are_rejected(tmp_path) -> None:
    store = LosslessObservationStore(tmp_path)
    reference = store.write(
        _payload(),
        kind="policy_inference",
        inference_index=0,
        identity=_identity(),
    )
    npz_path = tmp_path / "00000000_policy_inference.npz"
    npz_path.write_bytes(npz_path.read_bytes() + b"tamper")
    with pytest.raises(ObservationArtifactIntegrityError, match="sha256"):
        store.load(reference)

    missing = dataclasses.replace(reference, npz_path=str(tmp_path / "missing.npz"))
    with pytest.raises(ObservationArtifactMissingError, match="missing"):
        store.load(missing)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("kind", "other", "kind"),
        ("inference_index", 9, "inference_index"),
    ],
)
def test_reference_manifest_cross_fields_cannot_be_swapped(tmp_path, field, value, message) -> None:
    store = LosslessObservationStore(tmp_path)
    reference = store.write(
        _payload(),
        kind="policy_inference",
        inference_index=0,
        identity=_identity(),
    )
    modified = dataclasses.replace(reference, **{field: value})
    with pytest.raises(ObservationArtifactIntegrityError, match=message):
        store.load(modified)


def test_manifest_npz_filename_and_identity_must_match(tmp_path) -> None:
    store = LosslessObservationStore(tmp_path)
    reference = store.write(
        _payload(),
        kind="policy_inference",
        inference_index=0,
        identity=_identity(),
    )
    manifest_path = tmp_path / "00000000_policy_inference.manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["npz_file"] = "other.npz"
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, separators=(",", ":")))
    changed_reference = dataclasses.replace(
        reference,
        manifest_sha256=__import__("hashlib").sha256(manifest_path.read_bytes()).hexdigest(),
    )
    with pytest.raises(ObservationArtifactIntegrityError, match="filename"):
        store.load(changed_reference)

    clean_reference = store.write(
        _payload(),
        kind="policy_inference",
        inference_index=1,
        identity=_identity(),
    )
    wrong_identity = {**_identity(), "episode_id": "round-1/episode-9999"}
    with pytest.raises(ObservationArtifactIntegrityError, match="log identity"):
        store.load_verified(clean_reference, expected_identity=wrong_identity)


def test_object_arrays_are_never_pickled(tmp_path) -> None:
    store = LosslessObservationStore(tmp_path)
    with pytest.raises(ObservationArtifactCodecError, match="pickle is forbidden"):
        store.write(
            {"bad": np.array([object()], dtype=object)},
            kind="policy_inference",
            inference_index=0,
            identity=_identity(),
        )


def test_audit_metadata_roundtrip_is_hashed_but_never_enters_payload(tmp_path) -> None:
    store = LosslessObservationStore(tmp_path)
    capture_timing = {
        "schema_version": "piper_capture_timing_v1",
        "bundle_semantics": "latest_sample_bundle_not_hardware_synchronized",
        "snapshot_monotonic_seconds": 123.5,
        "sources": {
            "cam_high": {
                "receipt_monotonic_seconds": 123.48,
                "ros_header_stamp_seconds": None,
                "age_seconds": 0.02,
            }
        },
        "max_receipt_skew_seconds": 0.0,
    }
    reference = store.write(
        _payload(),
        kind="policy_inference",
        inference_index=4,
        identity=_identity(),
        audit_metadata={"capture_timing": capture_timing},
    )

    decoded = store.load_verified(reference, expected_identity=_identity())
    audit = store.load_audit_metadata(reference, expected_identity=_identity())

    assert decoded.keys() == _payload().keys()
    assert "capture_timing" not in decoded
    assert audit == {"capture_timing": capture_timing}


def test_audit_metadata_tamper_is_rejected_by_manifest_hash(tmp_path) -> None:
    store = LosslessObservationStore(tmp_path)
    reference = store.write(
        _payload(),
        kind="policy_inference",
        inference_index=5,
        identity=_identity(),
        audit_metadata={"capture_timing": {"snapshot_monotonic_seconds": 10.0}},
    )
    manifest_path = tmp_path / "00000005_policy_inference.manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["audit_metadata"]["capture_timing"]["snapshot_monotonic_seconds"] = 99.0
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, separators=(",", ":")))

    with pytest.raises(ObservationArtifactIntegrityError, match="manifest sha256"):
        store.load_audit_metadata(reference)


def test_audit_metadata_must_be_strict_json(tmp_path) -> None:
    store = LosslessObservationStore(tmp_path)
    with pytest.raises(ObservationArtifactCodecError, match="audit_metadata"):
        store.write(
            _payload(),
            kind="policy_inference",
            inference_index=6,
            identity=_identity(),
            audit_metadata={"bad": float("nan")},
        )


def test_reset_reference_is_bound_to_episode_and_global_command_id(tmp_path) -> None:
    store = LosslessObservationStore(tmp_path)
    kind = reset_control_artifact_kind(_identity()["episode_id"])
    reference = store.write(
        _payload(),
        kind=kind,
        inference_index=17,
        identity=_identity(),
        audit_metadata={"reset_transaction_id": "reset:" + "a" * 64},
    )

    assert (
        validate_reset_control_reference(
            reference,
            episode_id=_identity()["episode_id"],
            command_id=17,
        )
        == reference
    )
    with pytest.raises(ObservationArtifactCodecError, match="artifact kind"):
        validate_reset_control_reference(reference, episode_id="other-episode", command_id=17)
    with pytest.raises(ObservationArtifactCodecError, match="does not match command_id"):
        validate_reset_control_reference(reference, episode_id=_identity()["episode_id"], command_id=18)
