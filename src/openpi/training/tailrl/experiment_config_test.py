import json
from pathlib import Path

import pytest

from openpi.training.tailrl.experiment_config import EXPERIMENT_CONFIG_VERSION
from openpi.training.tailrl.experiment_config import TailRLExperimentConfig
from openpi.training.tailrl.experiment_config import load_experiment_config


def _raw_config() -> dict[str, object]:
    return {
        "config_version": EXPERIMENT_CONFIG_VERSION,
        "train_config_name": "pi05_aloha_building_block_baseline",
        "parent_sft_checkpoint": "checkpoints/sft/2500",
        "output_dir": "checkpoints/tailrl",
        "rollout_dir": "tailrl_rollouts",
        "demo_dataset_dir": "Datasets/building_block-2_lerobot",
        "scoring_version": "staged_terminal_v1",
        "group_size": 8,
        "groups_per_round": 4,
        "expected_demo_episodes": 50,
        "sampler": {
            "num_steps": 10,
            "noise_level": 0.4,
            "ignore_last_step": True,
            "step_sampling": "shared_uniform",
            "logprob_reduction": "sum_valid",
        },
        "actions": {
            "network_action_horizon": 50,
            "execution_chunk_horizon": 25,
            "network_action_dim": 32,
            "robot_action_dim": 14,
        },
        "sources": {
            "correction_enabled": True,
            "demo_enabled": True,
            "correction_batch_size": 8,
            "demo_batch_size": 8,
            "tail_loss_coef": 1.0,
            "lambda_corr": 1.0,
            "beta_demo": 0.2,
        },
        "optimization": {
            "learning_rate": 1e-6,
            "weight_decay": 0.0,
            "gradient_clip_norm": 100.0,
            "trajectory_microbatch_size": 4,
        },
    }


def _load(tmp_path: Path, raw: dict[str, object] | None = None) -> TailRLExperimentConfig:
    path = tmp_path / "tailrl.json"
    path.write_text(json.dumps(_raw_config() if raw is None else raw), encoding="utf-8")
    return load_experiment_config(path, repo_root=tmp_path)


def test_building_block_defaults_resolve_and_serialize(tmp_path: Path) -> None:
    config = _load(tmp_path)

    assert config.parent_sft_checkpoint == tmp_path / "checkpoints/sft/2500"
    assert config.trajectories_per_round == 32
    assert config.actions.network_action_horizon == 50
    assert config.actions.execution_chunk_horizon == 25
    assert config.actions.network_action_dim == 32
    assert config.actions.robot_action_dim == 14
    assert config.sources.actual_loss_weights == {
        "tail_loss_coef": 1.0,
        "lambda_corr": 1.0,
        "beta_demo": 0.2,
    }
    assert config.sampler.logprob_reduction == "sum_valid"
    assert config.to_dict()["parent_sft_checkpoint"] == str(config.parent_sft_checkpoint)


def test_missing_sft_fails_without_base_fallback(tmp_path: Path) -> None:
    config = _load(tmp_path)
    config.rollout_dir.mkdir()
    info = config.demo_dataset_dir / "meta" / "info.json"
    info.parent.mkdir(parents=True)
    info.write_text(json.dumps({"total_episodes": 50}), encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="base checkpoint will not be used"):
        config.validate_runtime_paths()


def test_runtime_validation_checks_enabled_sources_and_episode_count(tmp_path: Path) -> None:
    config = _load(tmp_path)
    config.parent_sft_checkpoint.mkdir(parents=True)
    (config.parent_sft_checkpoint / "model.safetensors").touch()

    with pytest.raises(FileNotFoundError, match="rollout directory"):
        config.validate_runtime_paths()
    config.rollout_dir.mkdir()
    info = config.demo_dataset_dir / "meta" / "info.json"
    info.parent.mkdir(parents=True)
    info.write_text(json.dumps({"total_episodes": 49}), encoding="utf-8")
    with pytest.raises(ValueError, match="expected 50"):
        config.validate_runtime_paths()
    info.write_text(json.dumps({"total_episodes": 50}), encoding="utf-8")

    config.validate_runtime_paths()


@pytest.mark.parametrize(
    "output",
    ["checkpoints/sft/2500", "checkpoints/sft/2500/tailrl", "checkpoints"],
)
def test_output_cannot_overlap_parent_sft(tmp_path: Path, output: str) -> None:
    raw = _raw_config()
    raw["output_dir"] = output
    with pytest.raises(ValueError, match="separate sibling trees"):
        _load(tmp_path, raw)


def test_unknown_fields_and_invalid_sampler_are_rejected(tmp_path: Path) -> None:
    raw = _raw_config()
    raw["typo"] = True
    with pytest.raises(ValueError, match="unknown"):
        _load(tmp_path, raw)

    raw = _raw_config()
    raw["sampler"] = {"num_steps": 1, "noise_level": 0.4, "ignore_last_step": True}
    with pytest.raises(ValueError, match="requires num_steps"):
        _load(tmp_path, raw)


def test_disabled_sources_have_zero_actual_weights(tmp_path: Path) -> None:
    raw = _raw_config()
    raw["sources"] = {
        "correction_enabled": False,
        "demo_enabled": False,
        "tail_loss_coef": 1.0,
        "lambda_corr": 1.0,
        "beta_demo": 0.2,
    }
    config = _load(tmp_path, raw)

    assert config.sources.actual_loss_weights == {
        "tail_loss_coef": 1.0,
        "lambda_corr": 0.0,
        "beta_demo": 0.0,
    }
    config.validate_runtime_paths(
        require_parent_sft=False,
        require_rollouts=False,
        require_demo=False,
    )


@pytest.mark.parametrize(
    ("filename", "scoring_version", "output_name"),
    [
        ("tailrl_building_block.json", "staged_terminal_v1", "pi05_aloha_building_block_tailrl"),
        ("tailrl_building_block_binary.json", "binary_v1", "pi05_aloha_building_block_tailrl_binary"),
    ],
)
def test_checked_in_building_block_configs_match_known_pipeline(
    filename: str,
    scoring_version: str,
    output_name: str,
) -> None:
    repository_root = Path(__file__).resolve().parents[4]
    config_path = repository_root / "examples/aloha_real" / filename
    config = load_experiment_config(config_path, repo_root=repository_root)

    assert config.train_config_name == "pi05_aloha_building_block_baseline"
    assert config.parent_sft_checkpoint == repository_root / (
        "checkpoints/pi05_aloha_building_block_baseline/building_block_baseline_2500/2500"
    )
    assert config.demo_dataset_dir == repository_root / "Datasets/building_block-2_lerobot"
    assert config.scoring_version == scoring_version
    assert config.output_dir == repository_root / "checkpoints" / output_name
