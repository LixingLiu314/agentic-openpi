import pytest
import torch
from torch import nn

from openpi.training.tailrl import losses as _losses


def test_masked_flow_matching_reduction_and_invalid_padding() -> None:
    elements = torch.tensor(
        [
            [[1.0, 3.0], [5.0, float("nan")]],
            [[2.0, 4.0], [100.0, 200.0]],
        ]
    )
    mask = torch.tensor(
        [
            [[True, True], [True, False]],
            [[True, True], [False, False]],
        ]
    )

    result = _losses.masked_flow_matching_loss(elements, mask)

    assert result.value.item() == pytest.approx(((1 + 3 + 5) / 3 + (2 + 4) / 2) / 2)
    assert result.effective_samples == 2
    assert result.effective_elements == 5


def test_flow_matching_rejects_sample_without_supervision() -> None:
    with pytest.raises(ValueError, match="no valid"):
        _losses.masked_flow_matching_loss(torch.ones(2, 3, 4), torch.zeros(2, 3, 4, dtype=torch.bool))


def test_tail_loss_sums_decisions_without_length_normalization() -> None:
    log_probs = torch.tensor([[-1.0, -2.0, 99.0], [-4.0, 99.0, 99.0], [-2.0, -3.0, -4.0]])
    mask = torch.tensor([[True, True, False], [True, False, False], [True, True, True]])
    advantages = torch.tensor([2.0, -1.0, 3.0])

    result = _losses.tail_policy_loss(log_probs, mask, advantages, ["a", "a", "b"])

    expected = -((2 * -3 + -1 * -4) / 2 + (3 * -9)) / 2
    assert result.value.item() == pytest.approx(expected)
    assert result.effective_elements == 6
    assert "decisions sum" in result.trajectory_reduction


def test_full_batch_and_micro_batch_gradients_match_for_both_reductions() -> None:
    features = torch.arange(1, 13, dtype=torch.float64).reshape(6, 2)
    targets = torch.linspace(-1, 1, 6, dtype=torch.float64)
    fm_mask = torch.tensor([[True, True], [True, False], [True, True], [True, True], [False, True], [True, True]])
    group_ids = ["a", "a", "a", "b", "b", "b"]
    advantages = torch.tensor([-1.0, 0.0, 1.0, -2.0, 0.5, 1.5], dtype=torch.float64)

    def get_grad(*, micro: bool) -> torch.Tensor:
        model = nn.Linear(2, 1, bias=False, dtype=torch.float64)
        nn.init.constant_(model.weight, 0.1)
        if not micro:
            prediction = model(features).squeeze(-1)
            fm_elements = (prediction[:, None].expand(-1, 2) - targets[:, None]).square()
            fm = _losses.masked_flow_matching_loss(fm_elements, fm_mask).value
            decision_log_probs = torch.stack([prediction, 2 * prediction], dim=1)
            tail = _losses.tail_policy_loss(
                decision_log_probs,
                torch.ones_like(decision_log_probs, dtype=torch.bool),
                advantages,
                group_ids,
            ).value
            (fm + tail).backward()
        else:
            for indices in (slice(0, 2), slice(2, 5), slice(5, 6)):
                prediction = model(features[indices]).squeeze(-1)
                fm_elements = (prediction[:, None].expand(-1, 2) - targets[indices, None]).square()
                fm = _losses.masked_flow_matching_loss(
                    fm_elements,
                    fm_mask[indices],
                    total_sample_count=6,
                ).value
                decision_log_probs = torch.stack([prediction, 2 * prediction], dim=1)
                tail = _losses.tail_policy_loss(
                    decision_log_probs,
                    torch.ones_like(decision_log_probs, dtype=torch.bool),
                    advantages[indices],
                    group_ids[indices],
                    full_group_sizes={"a": 3, "b": 3},
                    total_group_count=2,
                ).value
                (fm + tail).backward()
        return model.weight.grad.detach().clone()

    torch.testing.assert_close(get_grad(micro=False), get_grad(micro=True), rtol=1e-12, atol=1e-12)


class _FakePi05(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.pi05 = True
        self.paligemma_with_expert = nn.Module()
        self.paligemma_with_expert.paligemma = nn.Linear(2, 2)
        self.paligemma_with_expert.gemma_expert = nn.Module()
        self.paligemma_with_expert.gemma_expert.model = nn.Linear(2, 2)
        self.paligemma_with_expert.gemma_expert.lm_head = nn.Linear(2, 2)
        self.action_in_proj = nn.Linear(2, 2)
        self.action_out_proj = nn.Linear(2, 1)
        self.time_mlp_in = nn.Linear(2, 2)
        self.time_mlp_out = nn.Linear(2, 2)
        self.unrelated = nn.Linear(2, 2)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = self.paligemma_with_expert.paligemma(inputs)
        hidden = self.paligemma_with_expert.gemma_expert.model(hidden)
        hidden = self.action_in_proj(hidden) + self.time_mlp_out(self.time_mlp_in(hidden))
        return self.action_out_proj(hidden)


def test_exact_action_module_freeze_and_one_update() -> None:
    torch.manual_seed(1)
    model = _FakePi05()
    audit = _losses.configure_pi05_action_trainable(model)
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}

    assert audit.trainable_names
    assert all(not name.startswith("paligemma_with_expert.paligemma") for name in audit.trainable_names)
    assert all("gemma_expert.lm_head" not in name for name in audit.trainable_names)
    assert any("gemma_expert.model" in name for name in audit.trainable_names)
    assert any(name.startswith("action_out_proj") for name in audit.trainable_names)

    optimizer = torch.optim.SGD((parameter for parameter in model.parameters() if parameter.requires_grad), lr=0.1)
    loss = model(torch.ones(3, 2)).square().mean()
    loss.backward()
    optimizer.step()

    after = dict(model.named_parameters())
    assert all(torch.equal(before[name], after[name]) for name in audit.frozen_names)
    assert any(not torch.equal(before[name], after[name]) for name in audit.trainable_names)


def test_joint_loss_requires_explicit_source_state() -> None:
    source = _losses.SourceLoss(torch.tensor(1.0), 1, 1, "test")
    config = _losses.JointLossConfig()
    with pytest.raises(ValueError, match="enabled"):
        _losses.combine_joint_losses(
            source,
            None,
            source,
            config,
            correction_enabled=True,
            demo_enabled=True,
        )

    joint = _losses.combine_joint_losses(
        source,
        None,
        source,
        config,
        correction_enabled=False,
        demo_enabled=True,
    )
    assert joint.total.item() == pytest.approx(1.2)
    assert joint.actual_weights == {"tail": 1.0, "correction": 0.0, "demo": 0.2}


def test_gradient_diagnostics_match_direct_joint_gradient() -> None:
    parameter = nn.Parameter(torch.tensor([1.0, -2.0], dtype=torch.float64))
    tail = (parameter[0] + 2 * parameter[1]).square()
    correction = (3 * parameter[0] - parameter[1]).square()
    demo = parameter.square().sum()
    weights = {"tail": 1.0, "correction": 0.5, "demo": 0.2}

    report = _losses.diagnose_gradient_norms(
        {"tail": tail, "correction": correction, "demo": demo},
        [parameter],
        weights,
        effective_samples={"tail": 8, "correction": 2, "demo": 4},
        trajectory_reduction="decision sum",
    )
    direct = torch.autograd.grad(tail + 0.5 * correction + 0.2 * demo, parameter)[0].norm().item()

    assert report.joint == pytest.approx(direct)
    assert report.weighted["correction"] == pytest.approx(0.5 * report.raw["correction"])
    assert report.effective_samples["tail"] == 8


def test_weight_calibration_handles_zero_and_extreme_norms() -> None:
    zero_tail = _losses.GradientNormReport(
        raw={"tail": 0.0, "correction": 1.0, "demo": 1.0},
        weighted={},
        joint=0.0,
        effective_samples={},
        trajectory_reduction="test",
    )
    suggestion = _losses.suggest_static_weights([zero_tail])
    assert suggestion.lambda_corr is None
    assert suggestion.beta_demo is None
    assert suggestion.warnings

    extreme = _losses.GradientNormReport(
        raw={"tail": 1.0, "correction": 1e-12, "demo": 2.0},
        weighted={},
        joint=1.0,
        effective_samples={},
        trajectory_reduction="test",
    )
    suggestion = _losses.suggest_static_weights([extreme])
    assert suggestion.lambda_corr is None
    assert suggestion.beta_demo == pytest.approx(0.1)
    assert all(math_fragment not in str(suggestion) for math_fragment in ("inf", "nan"))
