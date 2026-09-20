from __future__ import annotations

import pytest

from openpi.training.tailrl.collection_ledger import RoundCollectionLedger


def test_default_round_reserves_eight_members_in_each_of_four_groups() -> None:
    ledger = RoundCollectionLedger(round_id="round-1", policy_version="policy-1")

    for group_index in range(4):
        group_id = f"group-{group_index}"
        for member_index in range(8):
            identity = ledger.reserve(
                group_id=group_id,
                initial_config_id=f"reset-{group_index}",
                initial_config_metadata={"slot": group_index},
            )
            assert identity.member_index == member_index

    assert ledger.groups_used == 4
    assert ledger.total_reserved == 32
    with pytest.raises(RuntimeError, match="already has 8"):
        ledger.reserve(
            group_id="group-0",
            initial_config_id="reset-0",
            initial_config_metadata={"slot": 0},
        )
    with pytest.raises(RuntimeError, match="already has 4 groups"):
        ledger.reserve(group_id="group-4", initial_config_id="reset-4")


def test_group_initial_configuration_is_immutable() -> None:
    ledger = RoundCollectionLedger(round_id="round-1", policy_version="policy-1")
    ledger.reserve(
        group_id="group-a",
        initial_config_id="reset-a",
        initial_config_metadata={"pose": [1, 2, 3]},
    )

    with pytest.raises(ValueError, match="reuse initial_config_id and metadata"):
        ledger.reserve(
            group_id="group-a",
            initial_config_id="reset-b",
            initial_config_metadata={"pose": [1, 2, 3]},
        )
    with pytest.raises(ValueError, match="reuse initial_config_id and metadata"):
        ledger.reserve(
            group_id="group-a",
            initial_config_id="reset-a",
            initial_config_metadata={"pose": [3, 2, 1]},
        )


def test_each_group_requires_a_distinct_initial_configuration() -> None:
    ledger = RoundCollectionLedger(round_id="round-1", policy_version="policy-1")
    ledger.reserve(group_id="group-a", initial_config_id="reset-shared")

    with pytest.raises(ValueError, match="every group.*distinct initial configuration"):
        ledger.reserve(group_id="group-b", initial_config_id="reset-shared")

    # Reusing the same reset inside its original group remains required.
    second = ledger.reserve(group_id="group-a", initial_config_id="reset-shared")
    assert second.member_index == 1


def test_non_default_two_by_two_limits_are_enforced() -> None:
    ledger = RoundCollectionLedger(
        round_id="round-small",
        policy_version="policy-1",
        group_size=2,
        groups_per_round=2,
    )
    for group_id in ("a", "b"):
        for expected_member in range(2):
            identity = ledger.reserve(group_id=group_id, initial_config_id=f"reset-{group_id}")
            assert identity.member_index == expected_member
        assert ledger.group_progress(group_id).group_size == 2

    with pytest.raises(RuntimeError, match="already has 2 reserved"):
        ledger.reserve(group_id="a", initial_config_id="reset-a")
    with pytest.raises(RuntimeError, match="already has 2 groups"):
        ledger.reserve(group_id="c", initial_config_id="reset-c")


@pytest.mark.parametrize(
    ("group_size", "groups_per_round"),
    [(0, 4), (1, 4), (8, 0), (True, 4), (8, 1.5)],
)
def test_round_limits_must_be_trainable_integers(group_size, groups_per_round) -> None:
    with pytest.raises(ValueError, match="integer"):
        RoundCollectionLedger(
            round_id="round-1",
            policy_version="policy-1",
            group_size=group_size,
            groups_per_round=groups_per_round,
        )
