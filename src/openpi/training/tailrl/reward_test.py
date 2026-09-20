import json

import pytest

from openpi.training.tailrl import reward as _reward
from openpi.training.tailrl import schema as _schema


@pytest.mark.parametrize(
    ("state", "progress", "expected_reward"),
    [
        (
            _reward.StagedTerminalState(correct_block=False),
            _reward.StagedProgress.NO_STABLE_GRASP,
            0.0,
        ),
        (
            _reward.StagedTerminalState(correct_block=True, stably_grasped=True, lifted=True),
            _reward.StagedProgress.LIFTED,
            0.2,
        ),
        (
            _reward.StagedTerminalState(correct_block=True, at_correct_slot=True),
            _reward.StagedProgress.AT_CORRECT_SLOT,
            0.4,
        ),
        (
            _reward.StagedTerminalState(correct_block=True, partially_inserted=True),
            _reward.StagedProgress.PARTIALLY_INSERTED,
            0.6,
        ),
        (
            _reward.StagedTerminalState(correct_block=True, fully_inserted=True),
            _reward.StagedProgress.FULLY_INSERTED,
            0.8,
        ),
        (
            _reward.StagedTerminalState(
                correct_block=True,
                fully_inserted=True,
                gripper_released=True,
                stable_after_release_seconds=1.0,
            ),
            _reward.StagedProgress.RELEASED_AND_STABLE,
            1.0,
        ),
    ],
)
def test_staged_terminal_v1_levels(
    state: _reward.StagedTerminalState,
    progress: _reward.StagedProgress,
    expected_reward: float,
) -> None:
    result = _reward.evaluate_terminal_state(state)
    assert result.progress is progress
    assert result.reward == expected_reward
    assert result.autonomous_success is (expected_reward == 1.0)
    assert result.scoring_version == "staged_terminal_v1"


def test_dropped_object_loses_stale_approach_progress() -> None:
    dropped = _reward.StagedTerminalState(
        correct_block=True,
        at_correct_slot=True,
        block_dropped=True,
    )
    still_partially_inserted = _reward.StagedTerminalState(
        correct_block=True,
        partially_inserted=True,
        block_dropped=True,
    )

    assert _reward.evaluate_terminal_state(dropped).reward == 0.0
    assert _reward.evaluate_terminal_state(still_partially_inserted).reward == 0.6


def test_release_and_one_second_hold_are_both_required_for_success() -> None:
    not_released = _reward.StagedTerminalState(
        correct_block=True,
        fully_inserted=True,
        stable_after_release_seconds=2.0,
    )
    insufficient_hold = _reward.StagedTerminalState(
        correct_block=True,
        fully_inserted=True,
        gripper_released=True,
        stable_after_release_seconds=0.999,
    )

    assert _reward.evaluate_terminal_state(not_released).reward == 0.8
    assert _reward.evaluate_terminal_state(insufficient_hold).reward == 0.8


def test_binary_mode_is_one_only_for_unassisted_complete_success() -> None:
    partial = _reward.StagedTerminalState(correct_block=True, partially_inserted=True)
    complete = _reward.StagedTerminalState(
        correct_block=True,
        fully_inserted=True,
        gripper_released=True,
        stable_after_release_seconds=1.1,
    )

    assert _reward.evaluate_terminal_state(partial, mode=_reward.RewardMode.BINARY).reward == 0.0
    result = _reward.evaluate_terminal_state(complete, mode=_reward.RewardMode.BINARY)
    assert result.reward == 1.0
    assert result.scoring_version == "binary_v1"


def test_assisted_success_never_overwrites_first_takeover_score() -> None:
    boundary = _schema.AutonomousBoundary(
        reason=_schema.TerminationReason.FIRST_INTERVENTION,
        timestamp=12.5,
        command_step_index=8,
        intervention_id="intervention-3",
    )
    autonomous_state = _reward.StagedTerminalState(correct_block=True, partially_inserted=True)

    score = _reward.annotate_autonomous_boundary(
        boundary,
        autonomous_state,
        annotation_timestamp=30.0,
        assisted_success=True,
        assisted_score=1.0,
    )

    assert score.r_autonomous == 0.6
    assert not score.autonomous_success
    assert score.assisted_success
    assert score.assisted_score == 1.0
    assert score.score_timestamp == 12.5
    assert score.annotation_timestamp == 30.0


def test_first_takeover_boundary_may_already_satisfy_autonomous_success() -> None:
    boundary = _schema.AutonomousBoundary(
        reason=_schema.TerminationReason.FIRST_INTERVENTION,
        timestamp=12.5,
        command_step_index=8,
        intervention_id="intervention-late",
    )
    already_complete = _reward.StagedTerminalState(
        correct_block=True,
        fully_inserted=True,
        gripper_released=True,
        stable_after_release_seconds=1.0,
    )

    score = _reward.annotate_autonomous_boundary(boundary, already_complete)

    assert score.r_autonomous == 1.0
    assert score.autonomous_success
    assert not score.assisted_success


def test_termination_reason_must_match_complete_success_state() -> None:
    complete = _reward.StagedTerminalState(
        correct_block=True,
        fully_inserted=True,
        gripper_released=True,
        stable_after_release_seconds=1.0,
    )
    failed = _reward.StagedTerminalState(correct_block=False)
    success_boundary = _schema.AutonomousBoundary(
        reason=_schema.TerminationReason.SUCCESS,
        timestamp=1.0,
        command_step_index=2,
    )
    timeout_boundary = _schema.AutonomousBoundary(
        reason=_schema.TerminationReason.TIMEOUT,
        timestamp=1.0,
        command_step_index=2,
    )

    with pytest.raises(ValueError, match="does not satisfy"):
        _reward.annotate_autonomous_boundary(success_boundary, failed)
    with pytest.raises(ValueError, match="failure or timeout"):
        _reward.annotate_autonomous_boundary(timeout_boundary, complete)


@pytest.mark.parametrize(
    "reason",
    [_schema.TerminationReason.DEVICE_TRUNCATION, _schema.TerminationReason.DATA_TRUNCATION],
)
def test_unscorable_truncation_remains_pending_not_failure(reason: _schema.TerminationReason) -> None:
    boundary = _schema.AutonomousBoundary(reason=reason, timestamp=5.0, command_step_index=4)
    score = _reward.annotate_autonomous_boundary(
        boundary,
        _reward.StagedTerminalState(correct_block=False),
    )

    assert score.annotation_status is _schema.AnnotationStatus.PENDING
    assert score.r_autonomous is None
    assert score.autonomous_success is None


def test_missing_boundary_evidence_remains_pending() -> None:
    boundary = _schema.AutonomousBoundary(
        reason=_schema.TerminationReason.TIMEOUT,
        timestamp=5.0,
        command_step_index=4,
    )
    score = _reward.annotate_autonomous_boundary(boundary, None)
    assert score.annotation_status is _schema.AnnotationStatus.PENDING


def test_terminal_reward_is_zero_then_emitted_once() -> None:
    boundary = _schema.AutonomousBoundary(
        reason=_schema.TerminationReason.TIMEOUT,
        timestamp=5.0,
        command_step_index=4,
    )
    score = _reward.annotate_autonomous_boundary(
        boundary,
        _reward.StagedTerminalState(correct_block=True, at_correct_slot=True),
    )
    emitter = _reward.TerminalRewardEmitter()

    assert emitter.emit(terminal=False) == 0.0
    assert emitter.emit(terminal=False) == 0.0
    assert emitter.emit(terminal=True, score=score) == 0.4
    assert emitter.terminated
    with pytest.raises(RuntimeError, match="already"):
        emitter.emit(terminal=True, score=score)


def test_terminal_reward_rejects_pending_score_and_early_score() -> None:
    emitter = _reward.TerminalRewardEmitter()
    pending = _schema.EpisodeScore.pending("staged_terminal_v1")
    with pytest.raises(ValueError, match="only valid on the terminal"):
        emitter.emit(terminal=False, score=pending)
    with pytest.raises(ValueError, match="requires an annotated"):
        emitter.emit(terminal=True, score=pending)
    assert not emitter.terminated


def test_terminal_state_is_json_serializable_and_round_trips() -> None:
    state = _reward.StagedTerminalState(
        correct_block=True,
        fully_inserted=True,
        gripper_released=True,
        stable_after_release_seconds=1.25,
    )
    payload = json.loads(json.dumps(state.to_dict(), allow_nan=False))
    assert _reward.StagedTerminalState.from_dict(payload) == state
