import itertools

import pytest
import torch

from openpi.training.tailrl import advantages as _advantages


def test_reference_four_sample_values() -> None:
    rewards = torch.tensor([0.0, 0.2, 0.6, 1.0], dtype=torch.float64)

    omega, advantage = _advantages.compute_tail_advantage(rewards)

    torch.testing.assert_close(omega, torch.tensor([0.0, 1 / 15, 4 / 15, 2 / 3], dtype=torch.float64))
    torch.testing.assert_close(advantage, torch.tensor([-1.0, -11 / 15, 1 / 15, 5 / 3], dtype=torch.float64))
    assert not advantage.requires_grad


def test_binary_and_constant_groups() -> None:
    binary = torch.tensor([0.0] * 6 + [1.0] * 2)
    _, advantage = _advantages.compute_tail_advantage(binary)
    torch.testing.assert_close(advantage[:6], torch.full((6,), -1.0))
    torch.testing.assert_close(advantage[6:], torch.full((2,), 3.0))

    for value in (0.0, 0.4, 1.0):
        _, constant_advantage = _advantages.compute_tail_advantage(torch.full((8,), value))
        torch.testing.assert_close(constant_advantage, torch.zeros(8))


def test_ties_and_permutation_restore_original_order() -> None:
    rewards = torch.tensor([0.6, 0.2, 0.6, 1.0, 0.2], dtype=torch.float64)
    permutation = torch.tensor([3, 0, 4, 2, 1])

    omega, advantage = _advantages.compute_tail_advantage(rewards)
    permuted_omega, permuted_advantage = _advantages.compute_tail_advantage(rewards[permutation])

    torch.testing.assert_close(permuted_omega, omega[permutation])
    torch.testing.assert_close(permuted_advantage, advantage[permutation])
    assert omega[0] == omega[2]
    assert omega[1] == omega[4]


def test_group_isolation_and_padding() -> None:
    rewards = torch.tensor([0.0, 1.0, 0.2, 0.8, float("nan")])
    group_ids = ["round1/a", "round1/a", "round1/b", "round1/b", "padding"]
    valid = torch.tensor([True, True, True, True, False])

    result = _advantages.compute_grouped_tail_advantages(
        rewards,
        group_ids,
        valid_mask=valid,
        expected_group_size=2,
    )
    changed = _advantages.compute_grouped_tail_advantages(
        torch.tensor([0.0, 1.0, 0.0, 0.0, float("inf")]),
        group_ids,
        valid_mask=valid,
        expected_group_size=2,
    )

    torch.testing.assert_close(result.advantages[:2], changed.advantages[:2])
    assert result.advantages[4] == 0
    assert result.omega[4] == 0
    assert [group.group_id for group in result.groups] == ["round1/a", "round1/b"]
    assert changed.zero_signal_fraction == 0.5


@pytest.mark.parametrize(
    ("rewards", "match"),
    [
        ([0.0, float("nan")], "NaN or Inf"),
        ([0.0, float("inf")], "NaN or Inf"),
        ([-0.1, 0.0], "closed interval"),
        ([0.0, 1.1], "closed interval"),
        ([0.5], "at least 2"),
    ],
)
def test_invalid_groups_fail_explicitly(rewards: list[float], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _advantages.compute_tail_advantage(torch.tensor(rewards))


def test_incomplete_group_fails_explicitly() -> None:
    with pytest.raises(ValueError, match="incomplete"):
        _advantages.compute_grouped_tail_advantages(
            torch.tensor([0.0, 0.2, 0.4]),
            ["a", "a", "b"],
            expected_group_size=2,
        )


def test_rewards_are_detached() -> None:
    rewards = torch.tensor([0.0, 1.0], requires_grad=True)
    omega, advantage = _advantages.compute_tail_advantage(rewards)
    assert not omega.requires_grad
    assert not advantage.requires_grad


def test_enumerated_estimator_matches_finite_binary_tail_objective_gradient() -> None:
    """This compares with an analytic objective, not another weight implementation.

    For Bernoulli success probability p and group size N, the finite-order
    binary TailRL objective is, up to a constant,
    -sum_{k=1}^{N-1}(1-p)^k/k. Its logit gradient is
    (1-p) - (1-p)^N.
    """

    group_size = 4
    probability = 0.37
    expected_estimator = 0.0
    for outcomes in itertools.product((0.0, 1.0), repeat=group_size):
        successes = sum(outcomes)
        sample_probability = probability**successes * (1 - probability) ** (group_size - successes)
        _, advantage = _advantages.compute_tail_advantage(torch.tensor(outcomes, dtype=torch.float64))
        logit_scores = torch.tensor([outcome - probability for outcome in outcomes], dtype=torch.float64)
        expected_estimator += sample_probability * torch.mean(advantage * logit_scores).item()

    analytic_gradient = (1 - probability) - (1 - probability) ** group_size
    assert expected_estimator == pytest.approx(analytic_gradient, abs=1e-12)
