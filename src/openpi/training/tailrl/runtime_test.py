from __future__ import annotations

import copy
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from openpi.training.tailrl.corrections import CorrectionAudit
from openpi.training.tailrl.corrections import CorrectionCorpus
from openpi.training.tailrl.corrections import CorrectionSegment
from openpi.training.tailrl.corrections import TakeoverContext
from openpi.training.tailrl.experiment_config import ActionLayoutConfig
from openpi.training.tailrl.experiment_config import OptimizationConfig
from openpi.training.tailrl.experiment_config import SourceConfig
from openpi.training.tailrl.experiment_config import TailRLExperimentConfig
from openpi.training.tailrl.losses import ParameterAudit
from openpi.training.tailrl.runtime import CorrectionFlowMatchingSource
from openpi.training.tailrl.runtime import ExactPi05InputPipeline
from openpi.training.tailrl.runtime import FlowMatchingBatch
from openpi.training.tailrl.runtime import GradientClippedAdamW
from openpi.training.tailrl.runtime import Pi05CurrentLogProb
from openpi.training.tailrl.runtime import TailRLTrainingRuntime
from openpi.training.tailrl.runtime import read_and_validate_runtime_metadata
from openpi.training.tailrl.runtime import require_parent_sft_checkpoint
from openpi.training.tailrl.runtime import restore_deployable_checkpoint
from openpi.training.tailrl.runtime import summarize_collection_evaluation
from openpi.training.tailrl.runtime import summarize_evaluation
from openpi.training.tailrl.runtime import validate_demo_dataset_binding
from openpi.training.tailrl.schema import ControlSource
from openpi.training.tailrl.schema import RolloutGroupKey
from openpi.training.tailrl.schema import RolloutStep
from openpi.training.tailrl.trainer import OnPolicyTrajectory


class _Observation:
    def __init__(self, values):
        self.values = values

    @classmethod
    def from_dict(cls, values):
        return cls(values)

    def to_dict(self):
        return self.values


class _TinyJointPolicy(nn.Module):
    def __init__(self, value: float = 0.2) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(value, dtype=torch.float64))

    def forward(self, observation, actions, *, valid_action_mask):
        del observation, valid_action_mask
        return (actions - self.weight.to(actions.dtype)).square()


class _StochasticJointPolicy(_TinyJointPolicy):
    def __init__(self, value: float = 0.2) -> None:
        super().__init__(value)
        self.sampled_noises: list[float] = []

    def forward(self, observation, actions, *, valid_action_mask):
        del observation, valid_action_mask
        noise = torch.randn((), device=actions.device, dtype=actions.dtype)
        self.sampled_noises.append(float(noise.detach().cpu()))
        return (actions - self.weight.to(actions.dtype) * noise).square()


class _FixedSource:
    def __init__(self, target: float) -> None:
        self.target = target

    def sample(self, *, device):
        actions = torch.full((2, 3, 1), self.target, device=device)
        return FlowMatchingBatch(
            observation=object(),
            actions=actions,
            valid_action_mask=torch.ones_like(actions, dtype=torch.bool),
            sample_ids=("a", "b"),
        )


def _experiment(tmp_path: Path, *, correction: bool = True, demo: bool = True) -> TailRLExperimentConfig:
    parent = tmp_path / "parent-sft" / "2500"
    parent.mkdir(parents=True)
    (parent / "model.safetensors").write_bytes(b"parent-remains-immutable")
    (parent / "assets" / "trossen").mkdir(parents=True)
    (parent / "assets" / "trossen" / "norm_stats.json").write_text("{}")
    demo_dir = tmp_path / "demo"
    (demo_dir / "meta").mkdir(parents=True)
    (demo_dir / "meta" / "info.json").write_text('{"total_episodes": 50}')
    return TailRLExperimentConfig(
        train_config_name="tiny-pi05",
        parent_sft_checkpoint=parent,
        output_dir=tmp_path / "tailrl-output",
        rollout_dir=tmp_path / "rollouts",
        demo_dataset_dir=demo_dir,
        group_size=8,
        groups_per_round=4,
        actions=ActionLayoutConfig(
            network_action_horizon=3,
            execution_chunk_horizon=2,
            network_action_dim=1,
            robot_action_dim=1,
        ),
        sources=SourceConfig(
            correction_enabled=correction,
            demo_enabled=demo,
            correction_batch_size=2,
            demo_batch_size=2,
        ),
        optimization=OptimizationConfig(
            learning_rate=0.03,
            gradient_clip_norm=0.05,
            trajectory_microbatch_size=5,
        ),
    )


def _logprob_fn(model: _TinyJointPolicy):
    def recompute(trajectories):
        return torch.stack(
            [
                -0.5 * (trajectory.transition_payload.to(model.weight) - model.weight).square()
                for trajectory in trajectories
            ]
        )

    return recompute


def _round(
    model: _TinyJointPolicy,
    *,
    round_id: str = "round-0",
    policy_version: str = "policy-0",
) -> tuple[OnPolicyTrajectory, ...]:
    trajectories = []
    current = _logprob_fn(model)
    for group_index in range(4):
        key = RolloutGroupKey(
            round_id=round_id,
            policy_version=policy_version,
            group_id=f"group-{group_index}",
            initial_config_id=f"reset-{group_index}",
        )
        for member in range(8):
            features = torch.tensor([0.1 * member, -0.04 * member], dtype=torch.float64)
            temporary = OnPolicyTrajectory(
                trajectory_id=f"episode-{group_index}-{member}",
                group_key=key,
                reward=member / 7,
                transition_payload=features,
                saved_old_log_probs=torch.zeros(2, dtype=torch.float64),
                decision_mask=torch.tensor([True, member % 2 == 0]),
            )
            trajectories.append(replace(temporary, saved_old_log_probs=current([temporary])[0].detach()))
    return tuple(trajectories)


def test_runtime_executes_one_4x8_step_clips_and_exports_deployable_checkpoint(tmp_path: Path) -> None:
    experiment = _experiment(tmp_path)
    model = _TinyJointPolicy()
    optimizer = GradientClippedAdamW(
        tuple(model.parameters()),
        max_grad_norm=experiment.optimization.gradient_clip_norm,
        lr=experiment.optimization.learning_rate,
    )
    audit = ParameterAudit(("weight",), (), 1, 0)
    runtime = TailRLTrainingRuntime(
        experiment=experiment,
        model=model,
        optimizer=optimizer,
        parameter_audit=audit,
        current_logprob_fn=_logprob_fn(model),
        device="cpu",
        expected_policy_version="policy-0",
    )
    episodes = [
        SimpleNamespace(
            score=SimpleNamespace(
                r_autonomous=trajectory.reward,
                autonomous_success=trajectory.reward == 1,
                assisted_success=index % 3 == 0,
            )
        )
        for index, trajectory in enumerate(_round(model))
    ]
    before = model.weight.detach().clone()
    result = runtime.train_round(
        _round(model),
        next_policy_version="policy-1",
        correction_source=_FixedSource(0.7),
        demo_source=_FixedSource(-0.3),
        episodes=episodes,
    )

    assert optimizer.step_calls == 1
    assert result.update.optimizer_steps == 1
    assert not torch.equal(model.weight, before)
    assert optimizer.last_pre_clip_grad_norm is not None
    assert optimizer.last_post_clip_grad_norm is not None
    assert optimizer.last_post_clip_grad_norm <= 0.0500001
    assert (result.checkpoint_dir / "model.safetensors").is_file()
    assert (result.checkpoint_dir / "optimizer.pt").is_file()
    assert (result.checkpoint_dir / "metadata.json").is_file()
    assert (result.checkpoint_dir / "assets" / "trossen" / "norm_stats.json").is_file()
    assert (experiment.parent_sft_checkpoint / "model.safetensors").read_bytes() == b"parent-remains-immutable"
    assert result.log["sources"]["correction"]["effective_samples"] == 2
    assert result.log["sources"]["demo"]["effective_samples"] == 2
    assert len(result.log["groups"]) == 4
    assert result.log["autonomous_success_rate"] == pytest.approx(4 / 32)
    raw_norms = result.log["gradient_norm"]["source_raw"]
    weighted_norms = result.log["gradient_norm"]["source_weighted"]
    assert all(raw_norms[name] is not None for name in ("tail", "correction", "demo"))
    assert weighted_norms["correction"] == pytest.approx(raw_norms["correction"])
    assert weighted_norms["demo"] == pytest.approx(0.2 * raw_norms["demo"])
    assert result.log["gradient_norm"]["same_step_joint_pre_clip"] == pytest.approx(optimizer.last_pre_clip_grad_norm)
    assert result.log["gradient_norm"]["same_step_joint_reconstruction_error"] == pytest.approx(0.0)
    assert not list(experiment.output_dir.glob(".policy-1.preflight-*"))


def test_existing_checkpoint_fails_before_any_training_state_changes(tmp_path: Path) -> None:
    experiment = _experiment(tmp_path)
    model = _TinyJointPolicy()
    optimizer = GradientClippedAdamW(model.parameters(), max_grad_norm=0.05, lr=0.03)

    # Populate Adam's state so the regression covers more than an empty fresh
    # optimizer.  The runtime snapshot starts after this unrelated setup step.
    model.weight.square().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    existing = experiment.output_dir / "policy-1"
    existing.mkdir(parents=True)
    marker = existing / "belongs-to-another-run"
    marker.write_text("immutable")
    calls = 0

    def forbidden_logprob(_trajectories):
        nonlocal calls
        calls += 1
        raise AssertionError("checkpoint preflight must run before current_logprob_fn")

    runtime = TailRLTrainingRuntime(
        experiment=experiment,
        model=model,
        optimizer=optimizer,
        parameter_audit=ParameterAudit(("weight",), (), 1, 0),
        current_logprob_fn=forbidden_logprob,
        device="cpu",
        expected_policy_version="policy-0",
        global_step=4,
        completed_rounds=4,
    )
    before_model = copy.deepcopy(model.state_dict())
    before_optimizer = copy.deepcopy(optimizer.state_dict())
    before_step_calls = optimizer.step_calls

    with pytest.raises(FileExistsError, match="already exists"):
        runtime.train_round(
            _round(model),
            next_policy_version="policy-1",
            correction_source=_FixedSource(0.7),
            demo_source=_FixedSource(-0.3),
        )

    torch.testing.assert_close(model.state_dict(), before_model, rtol=0, atol=0)
    torch.testing.assert_close(optimizer.state_dict(), before_optimizer, rtol=0, atol=0)
    assert optimizer.step_calls == before_step_calls
    assert model.weight.grad is None
    assert calls == 0
    assert runtime.global_step == runtime.completed_rounds == 4
    assert runtime.expected_policy_version == "policy-0"
    assert marker.read_text() == "immutable"


def test_checkpoint_preflight_rejects_parent_sft_descendant_without_creating_it(tmp_path: Path) -> None:
    experiment = _experiment(tmp_path, correction=False, demo=False)
    model = _TinyJointPolicy()
    calls = 0

    def forbidden_logprob(_trajectories):
        nonlocal calls
        calls += 1
        raise AssertionError("unsafe checkpoint target must fail before current_logprob_fn")

    optimizer = GradientClippedAdamW(model.parameters(), max_grad_norm=0.05, lr=0.03)
    runtime = TailRLTrainingRuntime(
        experiment=experiment,
        model=model,
        optimizer=optimizer,
        parameter_audit=ParameterAudit(("weight",), (), 1, 0),
        current_logprob_fn=forbidden_logprob,
        device="cpu",
        expected_policy_version="policy-0",
    )
    unsafe_target = experiment.parent_sft_checkpoint / "tailrl" / "policy-1"

    with pytest.raises(ValueError, match="parent SFT checkpoint"):
        runtime.train_round(
            _round(model),
            next_policy_version="policy-1",
            checkpoint_dir=unsafe_target,
        )

    assert calls == 0
    assert optimizer.step_calls == 0
    assert runtime.global_step == runtime.completed_rounds == 0
    assert runtime.expected_policy_version == "policy-0"
    assert not unsafe_target.parent.exists()


def test_training_diagnostics_use_the_exact_stochastic_flow_matching_realization(tmp_path: Path) -> None:
    torch.manual_seed(20260920)
    experiment = _experiment(tmp_path)
    model = _StochasticJointPolicy()
    optimizer = GradientClippedAdamW(model.parameters(), max_grad_norm=0.05, lr=0.03)
    runtime = TailRLTrainingRuntime(
        experiment=experiment,
        model=model,
        optimizer=optimizer,
        parameter_audit=ParameterAudit(("weight",), (), 1, 0),
        current_logprob_fn=_logprob_fn(model),
        device="cpu",
        expected_policy_version="policy-0",
    )
    initial_weight = float(model.weight.detach())

    result = runtime.train_round(
        _round(model),
        next_policy_version="policy-1",
        correction_source=_FixedSource(0.7),
        demo_source=_FixedSource(-0.3),
    )

    # One correction and one demo forward: diagnostics did not replay either
    # stochastic loss with a second noise/time sample.
    assert len(model.sampled_noises) == 2
    correction_noise, demo_noise = model.sampled_noises
    expected_correction_raw = abs(-2 * correction_noise * (0.7 - initial_weight * correction_noise))
    expected_demo_raw = abs(-2 * demo_noise * (-0.3 - initial_weight * demo_noise))
    norms = result.log["gradient_norm"]
    assert norms["source_raw"]["correction"] == pytest.approx(expected_correction_raw, rel=1e-5)
    assert norms["source_raw"]["demo"] == pytest.approx(expected_demo_raw, rel=1e-5)
    assert norms["source_weighted"]["demo"] == pytest.approx(0.2 * expected_demo_raw, rel=1e-5)
    assert norms["same_step_joint_pre_clip"] == pytest.approx(norms["pre_clip"])
    assert norms["same_step_reconstructed_joint_pre_clip"] == pytest.approx(norms["pre_clip"])
    assert norms["same_step_joint_reconstruction_error"] == pytest.approx(0.0, abs=1e-12)
    assert norms["same_step_optimizer_pre_clip_error"] == pytest.approx(0.0, abs=1e-12)


def test_missing_parent_sft_never_falls_back_to_base(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="refusing to use base weights"):
        require_parent_sft_checkpoint(tmp_path / "missing")


def test_resume_restores_optimizer_and_second_round_matches_uninterrupted(tmp_path: Path) -> None:
    experiment = _experiment(tmp_path)

    def make_runtime(model, optimizer, *, expected, step=0, resume=None):
        return TailRLTrainingRuntime(
            experiment=experiment,
            model=model,
            optimizer=optimizer,
            parameter_audit=ParameterAudit(("weight",), (), 1, 0),
            current_logprob_fn=_logprob_fn(model),
            device="cpu",
            expected_policy_version=expected,
            global_step=step,
            completed_rounds=step,
            resume_checkpoint=resume,
        )

    model_a = _TinyJointPolicy()
    optimizer_a = GradientClippedAdamW(model_a.parameters(), max_grad_norm=0.05, lr=0.03)
    runtime_a = make_runtime(model_a, optimizer_a, expected="policy-0")
    first = runtime_a.train_round(
        _round(model_a),
        next_policy_version="policy-1",
        correction_source=_FixedSource(0.7),
        demo_source=_FixedSource(-0.3),
    )

    model_b = _TinyJointPolicy(value=-9)
    optimizer_b = GradientClippedAdamW(model_b.parameters(), max_grad_norm=0.05, lr=0.03)
    restored = restore_deployable_checkpoint(first.checkpoint_dir, model_b, optimizer_b, experiment, device="cpu")
    assert restored.policy_version == "policy-1"
    assert restored.global_step == restored.completed_rounds == 1
    torch.testing.assert_close(model_a.weight, model_b.weight)

    runtime_b = make_runtime(
        model_b,
        optimizer_b,
        expected=restored.policy_version,
        step=restored.global_step,
        resume=first.checkpoint_dir,
    )
    second_a = runtime_a.train_round(
        _round(model_a, round_id="round-1", policy_version="policy-1"),
        next_policy_version="policy-2-a",
        checkpoint_dir=tmp_path / "second-a",
        correction_source=_FixedSource(0.7),
        demo_source=_FixedSource(-0.3),
    )
    second_b = runtime_b.train_round(
        _round(model_b, round_id="round-1", policy_version="policy-1"),
        next_policy_version="policy-2-b",
        checkpoint_dir=tmp_path / "second-b",
        correction_source=_FixedSource(0.7),
        demo_source=_FixedSource(-0.3),
    )

    torch.testing.assert_close(model_a.weight, model_b.weight, rtol=0, atol=0)
    assert second_a.update.global_step == second_b.update.global_step == 2
    assert second_a.update.completed_rounds == second_b.update.completed_rounds == 2


def test_resume_metadata_mismatch_fails_before_loading(tmp_path: Path) -> None:
    experiment = _experiment(tmp_path)
    model = _TinyJointPolicy()
    optimizer = GradientClippedAdamW(model.parameters(), max_grad_norm=0.05, lr=0.03)
    runtime = TailRLTrainingRuntime(
        experiment=experiment,
        model=model,
        optimizer=optimizer,
        parameter_audit=ParameterAudit(("weight",), (), 1, 0),
        current_logprob_fn=_logprob_fn(model),
        device="cpu",
        expected_policy_version="policy-0",
    )
    first = runtime.train_round(
        _round(model),
        next_policy_version="policy-1",
        correction_source=_FixedSource(0.7),
        demo_source=_FixedSource(-0.3),
    )
    changed = replace(experiment, scoring_version="binary_v1")

    with pytest.raises(ValueError, match="experiment_config"):
        read_and_validate_runtime_metadata(first.checkpoint_dir, changed)


def test_explicit_gradient_diagnostic_never_steps_or_leaves_gradients(tmp_path: Path) -> None:
    experiment = _experiment(tmp_path)
    model = _TinyJointPolicy()
    optimizer = GradientClippedAdamW(model.parameters(), max_grad_norm=0.05, lr=0.03)
    runtime = TailRLTrainingRuntime(
        experiment=experiment,
        model=model,
        optimizer=optimizer,
        parameter_audit=ParameterAudit(("weight",), (), 1, 0),
        current_logprob_fn=_logprob_fn(model),
        device="cpu",
        expected_policy_version="policy-0",
    )
    before = model.weight.detach().clone()

    diagnostic = runtime.diagnose_round(
        _round(model),
        correction_source=_FixedSource(0.7),
        demo_source=_FixedSource(-0.3),
    )

    torch.testing.assert_close(model.weight, before)
    assert optimizer.step_calls == 0
    assert model.weight.grad is None
    assert diagnostic.raw["tail"] is not None
    assert diagnostic.raw["correction"] is not None
    assert diagnostic.raw["demo"] is not None


def test_gradient_diagnostic_rejects_off_policy_weights_before_advice(tmp_path: Path) -> None:
    experiment = _experiment(tmp_path, correction=False, demo=False)
    model = _TinyJointPolicy()
    saved_round = _round(model)
    optimizer = GradientClippedAdamW(model.parameters(), max_grad_norm=0.05, lr=0.03)
    runtime = TailRLTrainingRuntime(
        experiment=experiment,
        model=model,
        optimizer=optimizer,
        parameter_audit=ParameterAudit(("weight",), (), 1, 0),
        current_logprob_fn=_logprob_fn(model),
        device="cpu",
        expected_policy_version="policy-0",
    )
    with torch.no_grad():
        model.weight.add_(0.4)

    with pytest.raises(RuntimeError, match="refusing off-policy gradient advice"):
        runtime.diagnose_round(saved_round)

    assert optimizer.step_calls == 0
    assert model.weight.grad is None


@pytest.mark.parametrize("mismatch", ["sampler", "action_layout"])
def test_fresh_runtime_rejects_collection_contract_mismatch_before_diagnostic(
    tmp_path: Path,
    mismatch: str,
) -> None:
    experiment = _experiment(tmp_path, correction=False, demo=False)
    model = _TinyJointPolicy()
    optimizer = GradientClippedAdamW(model.parameters(), max_grad_norm=0.05, lr=0.03)
    runtime = TailRLTrainingRuntime(
        experiment=experiment,
        model=model,
        optimizer=optimizer,
        parameter_audit=ParameterAudit(("weight",), (), 1, 0),
        current_logprob_fn=_logprob_fn(model),
        device="cpu",
        expected_policy_version="policy-0",
    )
    sampler = (
        replace(experiment.sampler, noise_level=experiment.sampler.noise_level + 0.1)
        if mismatch == "sampler"
        else experiment.sampler
    )
    network_shape = (3, 2) if mismatch == "action_layout" else (3, 1)
    decision = SimpleNamespace(
        trace=SimpleNamespace(
            preprocessing_version="pre-v1",
            action_normalization_id="norm-v1",
            sampler_version="sampler-v1",
            noise_config={"noise_method": "flow_sde"},
        ),
        transition_record=SimpleNamespace(config=sampler),
        network_action_shape=network_shape,
        maximum_executed_action_shape=(2, 1),
    )
    records = tuple(
        replace(trajectory, transition_payload=SimpleNamespace(decisions=(decision,))) for trajectory in _round(model)
    )

    message = "Flow-SDE config" if mismatch == "sampler" else "action layout"
    with pytest.raises(ValueError, match=message):
        runtime.diagnose_round(records)


def test_demo_path_must_match_train_config_loader_path(tmp_path: Path) -> None:
    experiment = _experiment(tmp_path)
    data = SimpleNamespace(create=lambda assets, model: SimpleNamespace(local_root=str(tmp_path / "different-demo")))
    train_config = SimpleNamespace(data=data, assets_dirs=tmp_path, model=object())

    with pytest.raises(ValueError, match="does not match"):
        validate_demo_dataset_binding(train_config, experiment)


def test_saved_decisions_recompute_exact_observation_and_pad_only_output() -> None:
    def transform(payload):
        return {"state": np.asarray(payload["state"], dtype=np.float32)}

    pipeline = ExactPi05InputPipeline(transform, device="cpu", observation_factory=_Observation.from_dict)
    model = _TinyJointPolicy()

    def recompute(current_model, observation, transition):
        assert not current_model.training
        state = observation.values["state"].to(current_model.weight)
        return -((current_model.weight - transition) ** 2)[None] + state.sum() * 0

    scorer = Pi05CurrentLogProb(
        model,
        pipeline,
        device="cpu",
        recompute_fn=recompute,
        transition_to_device=lambda decision, device: decision.transition_record.to(device),
    )
    key = RolloutGroupKey("r", "p", "g", "i")

    def trajectory(name, transitions):
        decisions = tuple(
            SimpleNamespace(observation={"state": [index]}, transition_record=torch.tensor(value))
            for index, value in enumerate(transitions)
        )
        return OnPolicyTrajectory(
            trajectory_id=name,
            group_key=key,
            reward=0.5,
            transition_payload=SimpleNamespace(decisions=decisions),
            saved_old_log_probs=torch.zeros(len(decisions)),
            decision_mask=torch.ones(len(decisions), dtype=torch.bool),
        )

    scores = scorer((trajectory("a", [0.1]), trajectory("b", [0.3, 0.5])))

    assert scores.shape == (2, 2)
    assert scores[0, 1].item() == 0.0
    assert scores[0, 0].requires_grad
    scores.sum().backward()
    assert model.weight.grad is not None


def _human_step(index: int, action: float) -> RolloutStep:
    return RolloutStep(
        step_index=index,
        command_id=f"command-{index}",
        observation_timestamp=float(index + 1),
        command_timestamp=float(index + 1),
        control_source=ControlSource.HUMAN,
        observation={"observation_ref": {"index": index}},
        executed_action=[action, action + 1],
        intervention_id="intervention-0",
        ever_intervened=True,
        correction_valid=True,
    )


def test_correction_source_transforms_whole_future_chunk_from_offset_state() -> None:
    steps = (_human_step(2, 10), _human_step(3, 20), _human_step(4, 30))
    context = TakeoverContext(
        episode_id="episode-0",
        round_id="round-0",
        policy_version="policy-0",
        group_id="group-0",
        initial_config_id="reset-0",
        intervention_id="intervention-0",
        step_index=2,
        command_id="command-2",
        observation_timestamp=3.0,
        observation=steps[0].observation,
        action_transform={},
        initial_config={},
        episode_metadata={},
    )
    segment = CorrectionSegment("segment-0", "episode-0", "intervention-0", steps, context)
    audit = CorrectionAudit(1, 1, 3, 3, 1, {}, {}, {})
    corpus = CorrectionCorpus(((segment,),), audit)
    transformed_actions = []

    def transform(payload):
        raw = np.asarray(payload.pop("actions"), dtype=np.float32)
        state = np.asarray(payload["state"], dtype=np.float32)
        padded = np.zeros((4, 4), dtype=np.float32)
        padded[:, :2] = raw - state[None, :]
        transformed_actions.append(padded.copy())
        return {
            "state": state,
            "tokenized_prompt": np.array([1]),
            "tokenized_prompt_mask": np.array([True]),
            "actions": padded,
        }

    pipeline = ExactPi05InputPipeline(transform, device="cpu", observation_factory=_Observation.from_dict)
    loaded = {("episode-0", 2): {"state": np.array([1.0, 2.0], dtype=np.float32)}}
    source = CorrectionFlowMatchingSource(
        corpus,
        loaded,
        pipeline,
        batch_size=1,
        action_horizon=4,
        network_action_dim=4,
        robot_action_dim=2,
        seed=0,
    )
    batch = source.sample(device="cpu")

    np.testing.assert_allclose(transformed_actions[0][0, :2], [9, 9])
    np.testing.assert_allclose(transformed_actions[0][1, :2], [19, 19])
    np.testing.assert_allclose(transformed_actions[0][2, :2], [29, 29])
    assert batch.valid_action_mask[0, :3, :2].all()
    assert not batch.valid_action_mask[0, 3].any()
    assert not batch.valid_action_mask[0, :, 2:].any()


def test_evaluation_keeps_autonomous_and_assisted_metrics_separate() -> None:
    episodes = [
        SimpleNamespace(
            score=SimpleNamespace(
                r_autonomous=0.6,
                autonomous_success=False,
                assisted_success=True,
                scoring_version="staged_terminal_v1",
            )
        ),
        SimpleNamespace(
            score=SimpleNamespace(
                r_autonomous=1.0,
                autonomous_success=True,
                assisted_success=False,
                scoring_version="staged_terminal_v1",
            )
        ),
        SimpleNamespace(score=None),
    ]

    result = summarize_evaluation(episodes)

    assert result["autonomous_success_rate"] == 0.5
    assert result["assisted_success_rate"] == 0.5
    assert result["mean_autonomous_score"] == 0.8
    assert result["mean_staged_score"] == 0.8
    assert result["pending_or_invalid_episodes"] == 1


def test_evaluation_names_binary_score_generically_and_groups_mixed_versions() -> None:
    binary = SimpleNamespace(
        score=SimpleNamespace(
            r_autonomous=0.0,
            autonomous_success=False,
            assisted_success=False,
            scoring_version="binary_v1",
        )
    )
    staged = SimpleNamespace(
        score=SimpleNamespace(
            r_autonomous=0.6,
            autonomous_success=False,
            assisted_success=True,
            scoring_version="staged_terminal_v1",
        )
    )

    binary_result = summarize_evaluation((binary,))
    assert binary_result["mean_autonomous_score"] == 0.0
    assert "mean_staged_score" not in binary_result
    assert binary_result["scoring_version_counts"] == {"binary_v1": 1}

    mixed = summarize_evaluation((binary, staged))
    assert mixed["mixed_scoring_versions"] is True
    assert mixed["mean_autonomous_score"] is None
    assert mixed["autonomous_success_rate"] is None
    assert set(mixed["metrics_by_scoring_version"]) == {"binary_v1", "staged_terminal_v1"}


def test_read_only_collection_evaluation_counts_device_abort_without_training_parse(tmp_path: Path) -> None:
    records = [
        {"record_type": "attempt_started", "episode_id": "success"},
        {
            "record_type": "attempt_ended",
            "episode_id": "success",
            "end_event": {"reason": "success"},
            "autonomous_boundary": {"reason": "success"},
            "assisted_success": False,
            "scoring_version": "staged_terminal_v1",
        },
        {
            "record_type": "terminal_annotation",
            "episode_id": "success",
            "annotation": {"reward": 1.0, "scoring_version": "staged_terminal_v1"},
        },
        {"record_type": "attempt_started", "episode_id": "assisted"},
        {
            "record_type": "attempt_ended",
            "episode_id": "assisted",
            "end_event": {"reason": "success"},
            "autonomous_boundary": {"reason": "first_human"},
            "assisted_success": True,
            "scoring_version": "staged_terminal_v1",
        },
        {
            "record_type": "terminal_annotation",
            "episode_id": "assisted",
            "annotation": {"reward": 0.4, "scoring_version": "staged_terminal_v1"},
        },
        {"record_type": "attempt_started", "episode_id": "device-cut"},
        {
            "record_type": "attempt_aborted",
            "episode_id": "device-cut",
            "end_event": {"reason": "device_interruption"},
            "scoring_version": "staged_terminal_v1",
        },
    ]
    collection = tmp_path / "evaluation.jsonl"
    collection.write_text("\n".join(json.dumps(record) for record in records) + "\n")

    result = summarize_collection_evaluation(collection)

    assert result["episodes"] == 3
    assert result["completed_attempts"] == 2
    assert result["aborted_attempts"] == 1
    assert result["device_or_data_interrupted_attempts"] == 1
    assert result["aborted_reason_counts"] == {"device_interruption": 1}
    assert result["annotated_episodes"] == 2
    assert result["pending_or_invalid_episodes"] == 1
    assert result["autonomous_success_rate"] == 0.5
    assert result["assisted_success_rate"] == 0.5
    assert result["mean_autonomous_score"] == pytest.approx(0.7)
    assert result["mean_staged_score"] == pytest.approx(0.7)
