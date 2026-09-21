import json
import os
import pathlib
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from openpi.policies import policy as _policy

from . import serve_tailrl_policy


def test_default_sft_checkpoint_is_anchored_to_repository_not_cwd(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository_root = pathlib.Path(serve_tailrl_policy.__file__).resolve().parents[1]
    expected = (
        repository_root / "checkpoints" / "pi05_aloha_building_block_baseline" / "building_block_baseline_2500" / "2500"
    )

    monkeypatch.chdir(tmp_path)

    assert pathlib.Path(serve_tailrl_policy.DEFAULT_SFT_CHECKPOINT) == expected
    assert pathlib.Path(serve_tailrl_policy.Args().checkpoint_dir) == expected


def test_building_block_launcher_uses_copied_repo_from_arbitrary_cwd(tmp_path: pathlib.Path) -> None:
    source = pathlib.Path(__file__).with_name("train_building_block_baseline.sh")
    repository = tmp_path / "portable-repository"
    script = repository / "scripts" / source.name
    script.parent.mkdir(parents=True)
    shutil.copyfile(source, script)

    (repository / "Datasets" / "building_block-2_lerobot").mkdir(parents=True)
    weights = repository / "checkpoints" / "pi05_base_pytorch"
    weights.mkdir(parents=True)
    (weights / "model.safetensors").write_bytes(b"placeholder")
    torchrun = repository / ".venv" / "bin" / "torchrun"
    torchrun.parent.mkdir(parents=True)
    torchrun.write_text(
        "#!/usr/bin/env bash\n"
        "printf 'cwd=%s\\n' \"$PWD\"\n"
        "printf 'venv=%s\\n' \"$OPENPI_VENV\"\n"
        "printf 'openpi_cache=%s\\n' \"$OPENPI_DATA_HOME\"\n"
        "printf 'hf_cache=%s\\n' \"$HF_HOME\"\n"
        "printf 'arg=%s\\n' \"$@\"\n",
        encoding="utf-8",
    )
    torchrun.chmod(0o755)
    caller_cwd = tmp_path / "unrelated-cwd"
    caller_cwd.mkdir()
    environment = dict(os.environ)
    for name in ("OPENPI_VENV", "OPENPI_DATA_HOME", "HF_HOME", "XDG_CACHE_HOME", "NPROC_PER_NODE"):
        environment.pop(name, None)
    environment["CUDA_VISIBLE_DEVICES"] = "0,1"

    result = subprocess.run(
        ["bash", str(script), "--resume"],
        cwd=caller_cwd,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )

    assert f"cwd={repository}" in result.stdout
    assert f"venv={repository / '.venv'}" in result.stdout
    assert f"openpi_cache={repository / '.cache' / 'openpi'}" in result.stdout
    assert f"hf_cache={repository / '.cache' / 'huggingface'}" in result.stdout
    assert "arg=--nproc_per_node=2" in result.stdout
    assert "arg=scripts/train_pytorch.py" in result.stdout
    assert "arg=--resume" in result.stdout


def test_portable_runtime_files_contain_no_machine_specific_roots() -> None:
    scripts_dir = pathlib.Path(__file__).resolve().parent
    paths = (
        scripts_dir / "serve_tailrl_policy.py",
        scripts_dir / "serve_tailrl_policy_test.py",
        scripts_dir / "train_building_block_baseline.sh",
    )
    forbidden = ("/" + "media/", "/" + "home/")

    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert all(prefix not in text for prefix in forbidden), path


def _write_runtime_metadata(checkpoint: pathlib.Path) -> None:
    sampler = {
        "num_steps": 6,
        "noise_level": 0.25,
        "ignore_last_step": False,
        "step_sampling": "per_sample_uniform",
        "logprob_reduction": "sum_valid",
        "noise_method": "flow_sde",
    }
    action_layout = {
        "network_action_horizon": 50,
        "execution_chunk_horizon": 19,
        "network_action_dim": 32,
        "robot_action_dim": 14,
    }
    (checkpoint / "metadata.json").write_text(
        json.dumps(
            {
                "format_version": "tailrl_pi05_runtime_v1",
                "train_config_name": "pi05_aloha_building_block_baseline",
                "policy_version": "building-block-tailrl-round-0001",
                "sampler_config": sampler,
                "sampling_contract": {
                    "preprocessing_version": "preprocess-v7",
                    "action_normalization_id": "norm-v4",
                    "sampler_version": "flow-sde-v9",
                    "flow_sde_config": sampler,
                    "action_layout": action_layout,
                },
                "experiment_config": {
                    "actions": action_layout,
                },
            }
        ),
        encoding="utf-8",
    )


def test_missing_sft_checkpoint_never_falls_back_to_base(tmp_path: pathlib.Path) -> None:
    missing = tmp_path / "not-trained-yet"

    with pytest.raises(FileNotFoundError, match="will not fall back"):
        serve_tailrl_policy.require_sft_checkpoint(missing)


def test_create_policy_passes_exact_sft_checkpoint_and_tailrl_config(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = tmp_path / "2500"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"test-placeholder")
    train_config = SimpleNamespace(model=SimpleNamespace(pi05=True))
    sentinel_policy = object()
    captured: dict = {}

    monkeypatch.setattr(serve_tailrl_policy._config, "get_config", lambda name: train_config)  # noqa: SLF001

    def fake_create(config, checkpoint_dir, **kwargs):
        captured.update(config=config, checkpoint_dir=checkpoint_dir, kwargs=kwargs)
        return sentinel_policy

    monkeypatch.setattr(
        serve_tailrl_policy._policy_config,  # noqa: SLF001
        "create_trained_policy",
        fake_create,
    )
    args = serve_tailrl_policy.Args(
        checkpoint_dir=str(checkpoint),
        policy_version="round-0-sft50",
        num_steps=4,
        noise_level=0.3,
        executed_action_horizon=17,
    )

    result = serve_tailrl_policy.create_policy(args)

    assert result is sentinel_policy
    assert captured["config"] is train_config
    assert captured["checkpoint_dir"] == checkpoint.resolve()
    inference = captured["kwargs"]["tailrl_inference_config"]
    assert isinstance(inference, _policy.TailRLInferenceConfig)
    assert inference.policy_version == "round-0-sft50"
    assert inference.executed_action_horizon == 17
    assert inference.flow_sde_config.num_steps == 4
    assert inference.flow_sde_config.noise_level == 0.3
    assert inference.flow_sde_config.ignore_last_step is True
    assert captured["kwargs"]["pytorch_device"] is None


def test_create_policy_inherits_deployable_checkpoint_contract(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = tmp_path / "round-0001"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"test-placeholder")
    _write_runtime_metadata(checkpoint)
    train_config = SimpleNamespace(model=SimpleNamespace(pi05=True))
    captured: dict = {}

    monkeypatch.setattr(serve_tailrl_policy._config, "get_config", lambda name: train_config)  # noqa: SLF001

    def fake_create(config, checkpoint_dir, **kwargs):
        captured.update(config=config, checkpoint_dir=checkpoint_dir, kwargs=kwargs)
        return object()

    monkeypatch.setattr(
        serve_tailrl_policy._policy_config,  # noqa: SLF001
        "create_trained_policy",
        fake_create,
    )

    serve_tailrl_policy.create_policy(serve_tailrl_policy.Args(checkpoint_dir=str(checkpoint)))

    inference = captured["kwargs"]["tailrl_inference_config"]
    assert inference.policy_version == "building-block-tailrl-round-0001"
    assert inference.preprocessing_version == "preprocess-v7"
    assert inference.action_normalization_id == "norm-v4"
    assert inference.sampler_version == "flow-sde-v9"
    assert inference.executed_action_horizon == 19
    assert inference.flow_sde_config.num_steps == 6
    assert inference.flow_sde_config.noise_level == 0.25
    assert inference.flow_sde_config.ignore_last_step is False
    assert inference.flow_sde_config.step_sampling == "per_sample_uniform"


def test_checkpoint_contract_rejects_conflicting_manual_override(tmp_path: pathlib.Path) -> None:
    checkpoint = tmp_path / "round-0001"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"test-placeholder")
    _write_runtime_metadata(checkpoint)

    with pytest.raises(ValueError, match="disagrees with checkpoint metadata"):
        serve_tailrl_policy.resolve_inference_contract(
            serve_tailrl_policy.Args(
                checkpoint_dir=str(checkpoint),
                policy_version="wrong-version",
            ),
            checkpoint,
        )

    with pytest.raises(ValueError, match="explicit config=.*disagrees"):
        serve_tailrl_policy.resolve_inference_contract(
            serve_tailrl_policy.Args(
                checkpoint_dir=str(checkpoint),
                config="pi05_other_robot",
            ),
            checkpoint,
        )


def test_malformed_tailrl_checkpoint_metadata_fails_closed(tmp_path: pathlib.Path) -> None:
    checkpoint = tmp_path / "round-0001"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"test-placeholder")
    (checkpoint / "metadata.json").write_text(
        '{"format_version":"tailrl_pi05_runtime_v1"}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="missing fields"):
        serve_tailrl_policy.resolve_inference_contract(
            serve_tailrl_policy.Args(checkpoint_dir=str(checkpoint)),
            checkpoint,
        )


def test_checkpoint_rejects_action_layout_disagreement(tmp_path: pathlib.Path) -> None:
    checkpoint = tmp_path / "round-0001"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"test-placeholder")
    _write_runtime_metadata(checkpoint)
    metadata_path = checkpoint / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["sampling_contract"]["action_layout"]["execution_chunk_horizon"] = 18
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="action layout disagrees"):
        serve_tailrl_policy.resolve_inference_contract(
            serve_tailrl_policy.Args(checkpoint_dir=str(checkpoint)),
            checkpoint,
        )
