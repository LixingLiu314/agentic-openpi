from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

from openpi.training.tailrl.experiment_config import SourceConfig
from openpi.training.tailrl.experiment_config import TailRLExperimentConfig

from . import train_tailrl


def test_cli_exposes_offline_validation_update_diagnostic_and_eval_commands() -> None:
    parser = train_tailrl.build_parser()
    choices = next(action for action in parser._actions if action.dest == "command").choices  # noqa: SLF001

    assert set(choices) == {
        "validate-data",
        "advantage-only",
        "offline-one-step",
        "collection-update",
        "diagnose-gradients",
        "calibrate-weights",
        "eval",
    }


def test_eval_only_loads_saved_episodes_and_separates_outcomes(tmp_path: Path) -> None:
    deps = train_tailrl.Dependencies()
    records = [
        {"record_type": "attempt_started", "episode_id": "a"},
        {
            "record_type": "attempt_ended",
            "episode_id": "a",
            "end_event": {"reason": "success"},
            "autonomous_boundary": {"reason": "first_human"},
            "assisted_success": True,
            "scoring_version": "staged_terminal_v1",
        },
        {
            "record_type": "terminal_annotation",
            "episode_id": "a",
            "annotation": {"reward": 0.4, "scoring_version": "staged_terminal_v1"},
        },
        {"record_type": "attempt_started", "episode_id": "b"},
        {
            "record_type": "attempt_ended",
            "episode_id": "b",
            "end_event": {"reason": "success"},
            "autonomous_boundary": {"reason": "success"},
            "assisted_success": False,
            "scoring_version": "staged_terminal_v1",
        },
        {
            "record_type": "terminal_annotation",
            "episode_id": "b",
            "annotation": {"reward": 1.0, "scoring_version": "staged_terminal_v1"},
        },
        {"record_type": "attempt_started", "episode_id": "cut"},
        {
            "record_type": "attempt_aborted",
            "episode_id": "cut",
            "end_event": {"reason": "device_interruption"},
            "scoring_version": "staged_terminal_v1",
        },
    ]
    collection = tmp_path / "saved.jsonl"
    collection.write_text("\n".join(json.dumps(record) for record in records) + "\n")
    output = io.StringIO()

    status = train_tailrl.main(
        ["eval", "--collection-jsonl", str(collection)],
        dependencies=deps,
        output=output,
    )

    assert status == 0
    report = json.loads(output.getvalue())
    assert report["autonomous_success_rate"] == 0.5
    assert report["assisted_success_rate"] == 0.5
    assert report["mean_autonomous_score"] == 0.7
    assert report["mean_staged_score"] == 0.7
    assert report["aborted_attempts"] == 1
    assert report["device_or_data_interrupted_attempts"] == 1


def test_offline_update_passes_explicit_initial_and_resume_identity(tmp_path: Path) -> None:
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "model.safetensors").write_bytes(b"placeholder")
    experiment = TailRLExperimentConfig(
        train_config_name="fake",
        parent_sft_checkpoint=parent,
        output_dir=tmp_path / "output",
        rollout_dir=tmp_path / "rollouts",
        demo_dataset_dir=tmp_path / "demo",
        sources=SourceConfig(correction_enabled=False, demo_enabled=False),
    )
    assembled = SimpleNamespace(
        round_id="round-1",
        policy_version="policy-1",
        trajectories=(object(),),
        episodes=(object(),),
        loaded_step_observations={},
    )
    captured = {}

    class FakeRuntime:
        def train_round(self, trajectories, **kwargs):
            captured["train"] = (trajectories, kwargs)
            return SimpleNamespace(checkpoint_dir=tmp_path / "saved", log={"policy_version": "policy-2"})

    deps = train_tailrl.Dependencies()
    deps.load_config = lambda path, repo_root: experiment
    deps.load_assembled = lambda *args, **kwargs: assembled

    def create_runtime(config, **kwargs):
        captured["runtime"] = (config, kwargs)
        return FakeRuntime(), object(), object()

    deps.create_runtime = create_runtime
    output = io.StringIO()
    resume = tmp_path / "previous"

    status = train_tailrl.main(
        [
            "offline-one-step",
            "--collection-jsonl",
            str(tmp_path / "round.jsonl"),
            "--next-policy-version",
            "policy-2",
            "--initial-policy-version",
            "policy-1",
            "--resume-checkpoint",
            str(resume),
            "--device",
            "cpu",
        ],
        dependencies=deps,
        output=output,
    )

    assert status == 0
    assert captured["runtime"][1]["expected_initial_policy_version"] == "policy-1"
    assert captured["runtime"][1]["resume_checkpoint"] == resume
    assert captured["train"][1]["next_policy_version"] == "policy-2"
    sampling = captured["train"][1]["source_sampling_metadata"]
    assert sampling["round_id"] == "round-1"
    assert sampling["correction_seed"] is None
    assert sampling["demo_seed"] is None
    assert json.loads(output.getvalue())["status"] == "updated"


def test_source_seed_is_stable_per_round_and_differs_across_rounds_and_sources() -> None:
    first = train_tailrl._derive_source_seed(42, "round-1", "policy-1", "correction")  # noqa: SLF001
    repeated = train_tailrl._derive_source_seed(42, "round-1", "policy-1", "correction")  # noqa: SLF001
    next_round = train_tailrl._derive_source_seed(42, "round-2", "policy-1", "correction")  # noqa: SLF001
    demo = train_tailrl._derive_source_seed(42, "round-1", "policy-1", "demo")  # noqa: SLF001

    assert first == repeated
    assert first != next_round
    assert first != demo


def test_calibration_refuses_to_divide_by_zero_gradient(monkeypatch) -> None:
    diagnostic = SimpleNamespace(
        raw={"tail": 0.0, "correction": 0.0, "demo": 0.0},
        weighted={"tail": 0.0, "correction": 0.0, "demo": 0.0},
        effective_samples={"tail": 32, "correction": 8, "demo": 8},
        trajectory_reductions={"tail": "group mean", "correction": "sample mean", "demo": "sample mean"},
    )
    runtime = SimpleNamespace(expected_policy_version="policy-0", diagnose_round=lambda *args, **kwargs: diagnostic)
    monkeypatch.setattr(
        train_tailrl,
        "_prepare_runtime_inputs",
        lambda args, config, deps: (SimpleNamespace(trajectories=()), runtime, object(), object()),
    )

    report = train_tailrl._calibrate_weights(  # noqa: SLF001
        SimpleNamespace(calibration_batches=2),
        object(),
        train_tailrl.Dependencies(),
    )

    assert report["suggested_lambda_corr"] is None
    assert report["suggested_beta_demo"] is None
    assert report["warnings"]
