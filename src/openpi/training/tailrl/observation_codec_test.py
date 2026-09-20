from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from openpi.training.tailrl.observation_codec import LosslessObservationStore
from openpi.training.tailrl.observation_codec import ObservationArtifactCodecError
from openpi.training.tailrl.observation_codec import ObservationArtifactIntegrityError
from openpi.training.tailrl.observation_codec import ObservationArtifactMissingError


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
def test_reference_manifest_cross_fields_cannot_be_swapped(
    tmp_path, field, value, message
) -> None:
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
