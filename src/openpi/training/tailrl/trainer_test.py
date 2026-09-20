from dataclasses import replace
import json
from pathlib import Path

import pytest
import torch
from torch import nn

from openpi.training.tailrl.losses import SourceLoss
from openpi.training.tailrl.schema import RolloutGroupKey
from openpi.training.tailrl.trainer import OnPolicyTrajectory
from openpi.training.tailrl.trainer import ResumeRequirements
from openpi.training.tailrl.trainer import SynchronousTailRLTrainer
from openpi.training.tailrl.trainer import TailRLTrainerConfig
from openpi.training.tailrl.trainer import load_trainer_checkpoint
from openpi.training.tailrl.trainer import save_trainer_checkpoint


class TinyPolicy(nn.Module):
    def __init__(self, value: float = 0.25) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(value, dtype=torch.float64))


class CountingSGD(torch.optim.SGD):
    def __init__(self, parameters, **kwargs) -> None:
        super().__init__(parameters, **kwargs)
        self.step_calls = 0

    def step(self, closure=None):
        self.step_calls += 1
        return super().step(closure)


def _current_logprob_fn(model: TinyPolicy):
    def current(trajectories: list[OnPolicyTrajectory] | tuple[OnPolicyTrajectory, ...]) -> torch.Tensor:
        rows = []
        for trajectory in trajectories:
            features = trajectory.transition_payload
            assert isinstance(features, torch.Tensor)
            rows.append(-0.5 * (features.to(model.weight) - model.weight).square())
        return torch.stack(rows)

    return current


def _make_round(
    model: TinyPolicy,
    *,
    round_id: str = "round-0",
    policy_version: str = "policy-0",
    config: TailRLTrainerConfig | None = None,
) -> list[OnPolicyTrajectory]:
    config = TailRLTrainerConfig() if config is None else config
    current = _current_logprob_fn(model)
    trajectories = []
    for group_index in range(config.groups_per_round):
        # Reusing the short group name verifies grouping uses the entire
        # compound key, including initial_config_id.
        key = RolloutGroupKey(
            round_id=round_id,
            policy_version=policy_version,
            group_id=f"group-{group_index % 2}",
            initial_config_id=f"reset-{group_index}",
        )
        for member in range(config.group_size):
            features = torch.tensor(
                [0.11 * member + 0.03 * group_index, -0.07 * member + 0.02 * group_index],
                dtype=torch.float64,
            )
            temporary = OnPolicyTrajectory(
                trajectory_id=f"trajectory-{group_index}-{member}",
                group_key=key,
                reward=member / (config.group_size - 1),
                transition_payload=features,
                saved_old_log_probs=torch.zeros(2, dtype=torch.float64),
                decision_mask=torch.tensor([True, member % 3 != 0]),
            )
            old = current([temporary])[0].detach()
            trajectories.append(replace(temporary, saved_old_log_probs=old))
    return trajectories


def _make_trainer(
    model: TinyPolicy,
    *,
    config: TailRLTrainerConfig | None = None,
    version_state: list[str] | None = None,
) -> tuple[SynchronousTailRLTrainer, CountingSGD]:
    optimizer = CountingSGD(model.parameters(), lr=0.04, momentum=0.9)
    trainer = SynchronousTailRLTrainer(
        model,
        optimizer,
        _current_logprob_fn(model),
        policy_version="policy-0",
        config=config,
        policy_version_fn=None if version_state is None else lambda: version_state[0],
    )
    return trainer, optimizer


def test_defaults_are_four_groups_of_eight_and_one_step() -> None:
    config = TailRLTrainerConfig()
    assert config.group_size == 8
    assert config.groups_per_round == 4
    assert config.trajectories_per_round == 32

    model = TinyPolicy()
    trajectories = _make_round(model)
    trainer, optimizer = _make_trainer(model)
    result = trainer.train_round(trajectories, next_policy_version="policy-1")

    assert optimizer.step_calls == 1
    assert result.optimizer_steps == 1
    assert result.global_step == 1
    assert result.completed_rounds == 1
    assert result.round_id == "round-0"
    assert result.previous_policy_version == "policy-0"
    assert result.policy_version == "policy-1"
    assert model.weight.item() != pytest.approx(0.25)


def test_full_and_irregular_microbatch_parameter_updates_match() -> None:
    full_model = TinyPolicy()
    micro_model = TinyPolicy()
    full_round = _make_round(full_model)
    micro_round = _make_round(micro_model)
    full_trainer, full_optimizer = _make_trainer(full_model)
    micro_trainer, micro_optimizer = _make_trainer(micro_model)

    full_result = full_trainer.train_round(full_round, next_policy_version="policy-full", microbatch_size=32)
    micro_result = micro_trainer.train_round(micro_round, next_policy_version="policy-micro", microbatch_size=3)

    torch.testing.assert_close(full_model.weight, micro_model.weight, rtol=1e-12, atol=1e-12)
    assert full_result.raw_losses["tail"] == pytest.approx(micro_result.raw_losses["tail"])
    assert full_result.weighted_losses["tail"] == pytest.approx(micro_result.weighted_losses["tail"])
    assert full_optimizer.step_calls == micro_optimizer.step_calls == 1


def test_tail_loss_is_direct_group_mean_of_advantage_times_decision_sum() -> None:
    model = TinyPolicy()
    trajectories = _make_round(model)
    trainer, _ = _make_trainer(model)

    from openpi.training.tailrl.advantages import compute_grouped_tail_advantages

    rewards = torch.tensor([trajectory.reward for trajectory in trajectories], dtype=torch.float64)
    keys = [trajectory.group_key for trajectory in trajectories]
    advantages = compute_grouped_tail_advantages(rewards, keys, expected_group_size=8).advantages
    log_probs = _current_logprob_fn(model)(trajectories)
    masks = torch.stack([trajectory.decision_mask for trajectory in trajectories])
    trajectory_scores = torch.where(masks, log_probs, torch.zeros_like(log_probs)).sum(dim=1)
    expected = torch.zeros((), dtype=torch.float64)
    for key in set(keys):
        indices = torch.tensor([index for index, candidate in enumerate(keys) if candidate == key])
        expected -= (advantages[indices] * trajectory_scores[indices]).mean() / 4

    result = trainer.train_round(trajectories, next_policy_version="policy-1", microbatch_size=5)

    assert result.raw_losses["tail"] == pytest.approx(float(expected.detach()), abs=1e-12)


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        (lambda records: records[:-1], "exactly 32"),
        (
            lambda records: [
                replace(records[0], group_key=replace(records[0].group_key, round_id="another-round")),
                *records[1:],
            ],
            "mix round_id",
        ),
        (
            lambda records: [
                replace(records[0], group_key=replace(records[0].group_key, policy_version="old-policy")),
                *records[1:],
            ],
            "policy_version",
        ),
        (
            lambda records: [replace(records[0], group_key=records[8].group_key), *records[1:]],
            "complete",
        ),
    ],
)
def test_incomplete_or_mixed_round_is_rejected_before_update(mutation, match: str) -> None:
    model = TinyPolicy()
    records = mutation(_make_round(model))
    trainer, optimizer = _make_trainer(model)

    with pytest.raises(ValueError, match=match):
        trainer.train_round(records, next_policy_version="policy-1")

    assert optimizer.step_calls == 0
    assert model.weight.item() == pytest.approx(0.25)


def test_old_current_mismatch_clears_accumulation_and_prevents_step() -> None:
    model = TinyPolicy()
    trajectories = _make_round(model)
    bad_old = trajectories[-1].saved_old_log_probs.clone()
    bad_old[0] += 0.2
    trajectories[-1] = replace(trajectories[-1], saved_old_log_probs=bad_old)
    trainer, optimizer = _make_trainer(model)

    with pytest.raises(RuntimeError, match="refusing the off-policy round"):
        trainer.train_round(trajectories, next_policy_version="policy-1", microbatch_size=7)

    assert optimizer.step_calls == 0
    assert model.weight.item() == pytest.approx(0.25)
    assert model.weight.grad is None
    assert trainer.global_step == 0
    assert trainer.policy_version == "policy-0"


def test_external_policy_version_change_during_accumulation_prevents_step() -> None:
    model = TinyPolicy()
    trajectories = _make_round(model)
    version_state = ["policy-0"]
    trainer, optimizer = _make_trainer(model, version_state=version_state)
    original_callback = trainer.current_logprob_fn
    calls = 0

    def changing_callback(batch):
        nonlocal calls
        calls += 1
        result = original_callback(batch)
        if calls == 2:
            version_state[0] = "unexpected-policy"
        return result

    trainer.current_logprob_fn = changing_callback
    with pytest.raises(RuntimeError, match="external policy version changed"):
        trainer.train_round(trajectories, next_policy_version="policy-1", microbatch_size=8)

    assert optimizer.step_calls == 0
    assert model.weight.item() == pytest.approx(0.25)


def test_parameter_mutation_during_recompute_prevents_step() -> None:
    model = TinyPolicy()
    trajectories = _make_round(model)
    trainer, optimizer = _make_trainer(model)
    original_callback = trainer.current_logprob_fn

    def mutating_callback(batch):
        result = original_callback(batch)
        with torch.no_grad():
            model.weight.add_(0.01)
        return result

    trainer.current_logprob_fn = mutating_callback
    with pytest.raises(RuntimeError, match="model parameters changed"):
        trainer.train_round(trajectories, next_policy_version="policy-1")

    assert optimizer.step_calls == 0


def test_correction_and_demo_are_independent_losses_in_same_step() -> None:
    config = TailRLTrainerConfig(correction_enabled=True, demo_enabled=True)
    model = TinyPolicy()
    trajectories = _make_round(model, config=config)
    trainer, optimizer = _make_trainer(model, config=config)
    calls = []

    def correction() -> SourceLoss:
        calls.append("correction")
        return SourceLoss((model.weight - 1.0).square(), 3, 3, "correction sample mean")

    def demo() -> SourceLoss:
        calls.append("demo")
        return SourceLoss((model.weight + 0.5).square(), 5, 5, "demo sample mean")

    result = trainer.train_round(
        trajectories,
        next_policy_version="policy-1",
        microbatch_size=6,
        correction_loss_fn=correction,
        demo_loss_fn=demo,
    )

    assert calls == ["correction", "demo"]
    assert optimizer.step_calls == 1
    assert result.raw_losses["correction"] is not None
    assert result.raw_losses["demo"] is not None
    assert result.actual_loss_weights == {
        "tail_loss_coef": 1.0,
        "lambda_corr": 1.0,
        "beta_demo": 0.2,
    }


def test_enabled_and_disabled_source_callbacks_are_strict() -> None:
    model = TinyPolicy()
    trajectories = _make_round(model)
    trainer, optimizer = _make_trainer(model)

    def unused() -> SourceLoss:
        return SourceLoss(model.weight.square(), 1, 1, "mean")

    with pytest.raises(ValueError, match="disabled"):
        trainer.train_round(trajectories, next_policy_version="policy-1", correction_loss_fn=unused)

    enabled_config = TailRLTrainerConfig(correction_enabled=True)
    enabled_model = TinyPolicy()
    enabled_round = _make_round(enabled_model, config=enabled_config)
    enabled_trainer, enabled_optimizer = _make_trainer(enabled_model, config=enabled_config)
    with pytest.raises(ValueError, match="no independent loss callback"):
        enabled_trainer.train_round(enabled_round, next_policy_version="policy-1")

    assert optimizer.step_calls == enabled_optimizer.step_calls == 0


def test_checkpoint_round_trip_restores_model_optimizer_and_audit_metadata(tmp_path: Path) -> None:
    model = TinyPolicy()
    trainer, optimizer = _make_trainer(model)
    trainer.train_round(_make_round(model), next_policy_version="policy-1")
    parent_sft = tmp_path / "sft" / "2500"
    parent_sft.mkdir(parents=True)
    sampler_config = {"num_steps": 10, "noise_level": 0.4, "step_sampling": "shared"}
    metadata = trainer.checkpoint_metadata(
        parent_sft_checkpoint=parent_sft,
        scoring_version="staged_terminal_v1",
        sampler_config=sampler_config,
    )
    saved_weight = model.weight.detach().clone()
    saved_lr = optimizer.param_groups[0]["lr"]
    checkpoint = tmp_path / "tailrl" / "round-1"

    assert save_trainer_checkpoint(checkpoint, model, optimizer, metadata) == checkpoint.absolute()
    assert sorted(path.name for path in checkpoint.iterdir()) == ["metadata.json", "model.pt", "optimizer.pt"]
    serialized = json.loads((checkpoint / "metadata.json").read_text())
    assert serialized["policy_version"] == "policy-1"
    assert serialized["global_step"] == serialized["completed_rounds"] == 1
    assert serialized["actual_loss_weights"] == {
        "tail_loss_coef": 1.0,
        "lambda_corr": 0.0,
        "beta_demo": 0.0,
    }

    with torch.no_grad():
        model.weight.fill_(99.0)
    optimizer.param_groups[0]["lr"] = 9.0
    requirements = ResumeRequirements(
        trainer_config=trainer.config,
        parent_sft_checkpoint=str(parent_sft),
        scoring_version="staged_terminal_v1",
        sampler_config=sampler_config,
    )
    loaded = load_trainer_checkpoint(checkpoint, model, optimizer, requirements)

    torch.testing.assert_close(model.weight, saved_weight)
    assert optimizer.param_groups[0]["lr"] == saved_lr
    assert loaded == metadata


@pytest.mark.parametrize(
    "requirements",
    [
        lambda root: ResumeRequirements(
            TailRLTrainerConfig(old_logprob_atol=2e-5), str(root / "sft"), "staged_terminal_v1", {"steps": 10}
        ),
        lambda root: ResumeRequirements(
            TailRLTrainerConfig(), str(root / "other-sft"), "staged_terminal_v1", {"steps": 10}
        ),
        lambda root: ResumeRequirements(TailRLTrainerConfig(), str(root / "sft"), "binary_v1", {"steps": 10}),
        lambda root: ResumeRequirements(TailRLTrainerConfig(), str(root / "sft"), "staged_terminal_v1", {"steps": 20}),
    ],
)
def test_strict_resume_mismatch_is_rejected_before_model_mutation(tmp_path: Path, requirements) -> None:
    model = TinyPolicy()
    trainer, optimizer = _make_trainer(model)
    metadata = trainer.checkpoint_metadata(
        parent_sft_checkpoint=tmp_path / "sft",
        scoring_version="staged_terminal_v1",
        sampler_config={"steps": 10},
    )
    checkpoint = tmp_path / "tailrl-checkpoint"
    save_trainer_checkpoint(checkpoint, model, optimizer, metadata)
    with torch.no_grad():
        model.weight.fill_(12.0)

    with pytest.raises(ValueError, match="strict resume metadata mismatch"):
        load_trainer_checkpoint(checkpoint, model, optimizer, requirements(tmp_path))

    assert model.weight.item() == pytest.approx(12.0)


def test_checkpoint_never_overwrites_output_or_parent_sft(tmp_path: Path) -> None:
    model = TinyPolicy()
    trainer, optimizer = _make_trainer(model)
    parent_sft = tmp_path / "sft"
    parent_sft.mkdir()
    marker = parent_sft / "base-marker"
    marker.write_text("untouched")
    metadata = trainer.checkpoint_metadata(
        parent_sft_checkpoint=parent_sft,
        scoring_version="binary_v1",
        sampler_config={"steps": 10},
    )

    with pytest.raises(ValueError, match="separate"):
        save_trainer_checkpoint(parent_sft, model, optimizer, metadata)
    with pytest.raises(ValueError, match="separate"):
        save_trainer_checkpoint(parent_sft / "tailrl", model, optimizer, metadata)
    assert marker.read_text() == "untouched"

    output = tmp_path / "output"
    save_trainer_checkpoint(output, model, optimizer, metadata)
    with pytest.raises(FileExistsError):
        save_trainer_checkpoint(output, model, optimizer, metadata)
