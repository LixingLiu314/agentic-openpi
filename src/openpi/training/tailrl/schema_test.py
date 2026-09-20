from dataclasses import replace
import json

import pytest

from openpi.training.tailrl import schema as _schema


def _trace(decision_id: str = "decision-0") -> _schema.FlowSDETrace:
    return _schema.FlowSDETrace(
        decision_id=decision_id,
        observation_timestamp=1.0,
        sampler_version="flow-sde-v1",
        preprocessing_version="pi05-preprocess-v1",
        action_normalization_id="building-block-norm-v1",
        noise_config={"sde_scale": 0.7, "num_steps": 2},
        predicted_action_chunk=[[0.1, 0.2], [0.3, 0.4]],
        executed_action_mask=[[True, True], [True, True]],
        backend_record={
            "config": {
                "num_steps": 2,
                "noise_level": 0.7,
                "ignore_last_step": False,
                "step_sampling": "shared_uniform",
                "logprob_reduction": "sum_valid",
                "noise_method": "flow_sde",
            },
            "chain_states": [[[[0.2, -0.1], [0.3, 0.0]], [[0.15, -0.05], [0.2, 0.1]], [[0.1, 0.0], [0.1, 0.2]]]],
            "step_index": [0],
            "time_grid": [1.0, 0.5, 0.0],
            "time": [1.0],
            "next_time": [0.5],
            "dt": [0.5],
            "noise_scale": [0.7],
            "transition_std": [0.4949747468],
            "transition_mean": [[[0.145, -0.04], [0.19, 0.09]]],
            "noise_method": "flow_sde",
            "valid_action_mask": [[[True, True], [True, True]]],
            "old_logprob_per_action": [[[-0.2, -0.1], [-0.25, -0.2]]],
            "old_logprob": [-0.75],
        },
        transitions=(
            _schema.FlowSDETransition(
                denoising_step=0,
                latent_before=[0.2, -0.1],
                latent_after=[0.15, -0.05],
                sampled_noise=[0.01, -0.02],
                old_logprob=-0.75,
                transition_metadata={"time": 1.0, "next_time": 0.5, "dt": 0.5},
            ),
            _schema.FlowSDETransition(
                denoising_step=1,
                latent_before=[0.15, -0.05],
                latent_after=[0.1, 0.0],
                sampled_noise=[0.03, 0.01],
                old_logprob=-0.5,
            ),
        ),
    )


def _policy_step(*, ever_intervened: bool = False) -> _schema.RolloutStep:
    return _schema.RolloutStep(
        step_index=0,
        command_id="command-0",
        observation_timestamp=1.0,
        command_timestamp=1.1,
        control_source=_schema.ControlSource.POLICY,
        observation={"joint": [0.0, 0.1], "image_ref": "frame-0"},
        executed_action=[0.1, 0.2],
        policy_decision_id="decision-0",
        action_chunk_index=0,
        raw_policy_action=[0.1, 0.2],
        action_transform={"clip": [-1.0, 1.0]},
        ever_intervened=ever_intervened,
    )


def _annotated_score(
    *,
    reward: float = 0.2,
    scoring_version: str = "staged_terminal_v1",
    timestamp: float = 1.2,
    assisted_success: bool = False,
) -> _schema.EpisodeScore:
    return _schema.EpisodeScore(
        annotation_status=_schema.AnnotationStatus.ANNOTATED,
        scoring_version=scoring_version,
        r_autonomous=reward,
        autonomous_success=reward == 1.0,
        assisted_success=assisted_success,
        score_timestamp=timestamp,
        annotation_timestamp=3.0,
    )


def _complete_episode(
    episode_id: str,
    *,
    round_id: str = "round-7",
    policy_version: str = "policy-12",
    group_id: str = "group-slot-a",
    initial_config_id: str = "slot-a-pose-3",
    scoring_version: str = "staged_terminal_v1",
    score: _schema.EpisodeScore | None = None,
    reason: _schema.TerminationReason = _schema.TerminationReason.TIMEOUT,
    traces: tuple[_schema.FlowSDETrace, ...] | None = None,
) -> _schema.RolloutEpisode:
    boundary = _schema.AutonomousBoundary(reason=reason, timestamp=1.2, command_step_index=0)
    return _schema.RolloutEpisode(
        round_id=round_id,
        policy_version=policy_version,
        group_id=group_id,
        episode_id=episode_id,
        initial_config_id=initial_config_id,
        initial_config={"block_xy": [0.42, -0.08], "angle": 0.1},
        steps=(_policy_step(),),
        events=(
            _schema.RolloutEvent(
                event_id=f"{episode_id}-start",
                event_type=_schema.RolloutEventType.EPISODE_STARTED,
                timestamp=0.9,
            ),
            _schema.RolloutEvent(
                event_id=f"{episode_id}-terminal",
                event_type=_schema.RolloutEventType.AUTONOMOUS_TERMINATED,
                timestamp=1.2,
                command_step_index=0,
                termination_reason=reason,
            ),
        ),
        flow_sde_traces=(_trace(),) if traces is None else traces,
        autonomous_boundary=boundary,
        score=_annotated_score(scoring_version=scoring_version) if score is None else score,
        metadata={"operator": "test", "retry": False},
    )


def test_full_episode_is_json_serializable_and_round_trips() -> None:
    boundary = _schema.AutonomousBoundary(
        reason=_schema.TerminationReason.FIRST_INTERVENTION,
        timestamp=2.0,
        command_step_index=0,
        intervention_id="intervention-1",
    )
    autonomous_score = _annotated_score(reward=0.6, timestamp=2.0, assisted_success=True)
    human_step = _schema.RolloutStep(
        step_index=1,
        command_id="command-1",
        observation_timestamp=2.0,
        command_timestamp=2.1,
        control_source=_schema.ControlSource.HUMAN,
        observation={"joint": [0.2, 0.3]},
        executed_action=[0.4, 0.5],
        intervention_id="intervention-1",
        ever_intervened=True,
    )
    episode = _schema.RolloutEpisode(
        round_id="round-7",
        policy_version="policy-12",
        group_id="group-slot-a",
        episode_id="episode-0",
        initial_config_id="slot-a-pose-3",
        initial_config={"block_xy": [0.42, -0.08]},
        steps=(_policy_step(), human_step),
        events=(
            _schema.RolloutEvent(
                event_id="started",
                event_type=_schema.RolloutEventType.EPISODE_STARTED,
                timestamp=0.9,
            ),
            _schema.RolloutEvent(
                event_id="requested",
                event_type=_schema.RolloutEventType.TAKEOVER_REQUESTED,
                timestamp=1.9,
                command_step_index=0,
                intervention_id="intervention-1",
            ),
            _schema.RolloutEvent(
                event_id="effective",
                event_type=_schema.RolloutEventType.TAKEOVER_EFFECTIVE,
                timestamp=2.0,
                command_step_index=0,
                intervention_id="intervention-1",
            ),
            _schema.RolloutEvent(
                event_id="terminal",
                event_type=_schema.RolloutEventType.AUTONOMOUS_TERMINATED,
                timestamp=2.0,
                command_step_index=0,
                intervention_id="intervention-1",
                termination_reason=_schema.TerminationReason.FIRST_INTERVENTION,
            ),
        ),
        flow_sde_traces=(_trace(),),
        autonomous_boundary=boundary,
        score=autonomous_score,
        metadata={"nested": {"values": [1, True, None]}},
    )

    payload = episode.to_dict()
    encoded = json.dumps(payload, allow_nan=False)
    restored = _schema.RolloutEpisode.from_dict(json.loads(encoded))

    assert restored == episode
    assert payload["score"]["R_autonomous"] == 0.6
    assert restored.group_key == _schema.RolloutGroupKey("round-7", "policy-12", "group-slot-a", "slot-a-pose-3")


def test_validated_group_exposes_rewards_and_collision_safe_key() -> None:
    result = _schema.validate_rollout_group(
        [_complete_episode("episode-0"), _complete_episode("episode-1")],
        expected_group_size=2,
        expected_scoring_version="staged_terminal_v1",
    )

    assert result.rewards == (0.2, 0.2)
    assert result.key.round_id == "round-7"
    assert result.key.policy_version == "policy-12"


def test_group_rejects_missing_members_and_duplicate_episode_ids() -> None:
    episode = _complete_episode("episode-0")
    with pytest.raises(ValueError, match="incomplete"):
        _schema.validate_rollout_group([episode], expected_group_size=2)
    with pytest.raises(ValueError, match="duplicate episode_id"):
        _schema.validate_rollout_group([episode, episode], expected_group_size=2)


@pytest.mark.parametrize(
    ("changed_field", "match"),
    [
        ({"round_id": "round-8"}, "mixes round_id"),
        ({"policy_version": "policy-13"}, "mixes round_id"),
        ({"group_id": "same-name-but-other-group"}, "mixes round_id"),
        ({"initial_config_id": "slot-b-pose-1"}, "mixes round_id"),
    ],
)
def test_group_rejects_mixed_identity(changed_field: dict[str, str], match: str) -> None:
    first = _complete_episode("episode-0")
    second = _complete_episode("episode-1", **changed_field)
    with pytest.raises(ValueError, match=match):
        _schema.validate_rollout_group([first, second], expected_group_size=2)


def test_group_rejects_same_initial_config_id_with_different_reset_metadata() -> None:
    first = _complete_episode("episode-0")
    second = replace(
        _complete_episode("episode-1"),
        initial_config={"block_xy": [0.1, 0.2], "angle": 0.9},
    )

    with pytest.raises(ValueError, match="different reset configuration"):
        _schema.validate_rollout_group([first, second], expected_group_size=2)


def test_group_rejects_mixed_flow_distribution_metadata() -> None:
    first = _complete_episode("episode-0")
    changed_trace = replace(_trace(), preprocessing_version="pi05-preprocess-v2")
    second = _complete_episode("episode-1", traces=(changed_trace,))

    with pytest.raises(ValueError, match="mixes Flow-SDE"):
        _schema.validate_rollout_group([first, second], expected_group_size=2)


def test_group_rejects_mixed_scoring_versions() -> None:
    episodes = [
        _complete_episode("episode-0", scoring_version="staged_terminal_v1"),
        _complete_episode("episode-1", scoring_version="staged_terminal_v2"),
    ]
    with pytest.raises(ValueError, match="mixes scoring_version"):
        _schema.validate_rollout_group(episodes, expected_group_size=2)


@pytest.mark.parametrize(
    ("scoring_version", "reward", "success", "match"),
    [
        ("staged_terminal_v1", 0.3, False, "fixed six"),
        ("binary_v1", 0.2, False, "0 or 1"),
        ("staged_terminal_v1", 1.0, False, "autonomous_success"),
    ],
)
def test_known_scoring_versions_reject_inconsistent_scores(
    scoring_version: str,
    reward: float,
    success: bool,  # noqa: FBT001 - pytest supplies this parameter positionally
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        _schema.EpisodeScore(
            annotation_status=_schema.AnnotationStatus.ANNOTATED,
            scoring_version=scoring_version,
            r_autonomous=reward,
            autonomous_success=success,
            score_timestamp=1.0,
        )


@pytest.mark.parametrize("status", [_schema.AnnotationStatus.PENDING, _schema.AnnotationStatus.INVALID])
def test_group_rejects_unannotated_score(status: _schema.AnnotationStatus) -> None:
    pending = _schema.EpisodeScore(annotation_status=status, scoring_version="staged_terminal_v1")
    episodes = [_complete_episode("episode-0"), _complete_episode("episode-1", score=pending)]
    with pytest.raises(ValueError, match="pending score annotation"):
        _schema.validate_rollout_group(episodes, expected_group_size=2)


def test_group_rejects_missing_flow_sde_trace_but_can_run_format_only_validation() -> None:
    episodes = [_complete_episode("episode-0"), _complete_episode("episode-1", traces=())]
    with pytest.raises(ValueError, match="missing Flow-SDE traces"):
        _schema.validate_rollout_group(episodes, expected_group_size=2)

    result = _schema.validate_rollout_group(episodes, expected_group_size=2, require_flow_sde=False)
    assert len(result.episodes) == 2


def test_flow_sde_trace_requires_full_chain_record_and_executed_mask() -> None:
    payload = _trace().to_dict()
    del payload["backend_record"]["chain_states"]
    with pytest.raises(ValueError, match="chain_states"):
        _schema.FlowSDETrace.from_dict(payload)

    payload = _trace().to_dict()
    payload["executed_action_mask"] = [[False, False], [False, False]]
    with pytest.raises(ValueError, match="select at least one"):
        _schema.FlowSDETrace.from_dict(payload)


def test_group_rejects_executed_step_that_probability_mask_excludes() -> None:
    payload = _trace().to_dict()
    payload["executed_action_mask"] = [[False, False], [True, True]]
    masked_trace = _schema.FlowSDETrace.from_dict(payload)
    episodes = [
        _complete_episode("episode-0"),
        _complete_episode("episode-1", traces=(masked_trace,)),
    ]

    with pytest.raises(ValueError, match="masked out"):
        _schema.validate_rollout_group(episodes, expected_group_size=2)


def test_device_truncation_cannot_be_encoded_as_zero_reward_failure() -> None:
    boundary = _schema.AutonomousBoundary(
        reason=_schema.TerminationReason.DEVICE_TRUNCATION,
        timestamp=1.2,
        command_step_index=0,
    )
    with pytest.raises(ValueError, match="cannot be automatically annotated"):
        _schema.RolloutEpisode(
            round_id="round-7",
            policy_version="policy-12",
            group_id="group-slot-a",
            episode_id="episode-device-cut",
            initial_config_id="slot-a-pose-3",
            steps=(_policy_step(),),
            events=(
                _schema.RolloutEvent(
                    event_id="terminal",
                    event_type=_schema.RolloutEventType.AUTONOMOUS_TERMINATED,
                    timestamp=1.2,
                    command_step_index=0,
                    termination_reason=_schema.TerminationReason.DEVICE_TRUNCATION,
                ),
            ),
            flow_sde_traces=(_trace(),),
            autonomous_boundary=boundary,
            score=_annotated_score(reward=0.0),
        )

    pending_episode = _schema.RolloutEpisode(
        round_id="round-7",
        policy_version="policy-12",
        group_id="group-slot-a",
        episode_id="episode-device-cut",
        initial_config_id="slot-a-pose-3",
        initial_config={"block_xy": [0.42, -0.08], "angle": 0.1},
        steps=(_policy_step(),),
        events=(
            _schema.RolloutEvent(
                event_id="terminal",
                event_type=_schema.RolloutEventType.AUTONOMOUS_TERMINATED,
                timestamp=1.2,
                command_step_index=0,
                termination_reason=_schema.TerminationReason.DEVICE_TRUNCATION,
            ),
        ),
        flow_sde_traces=(_trace(),),
        autonomous_boundary=boundary,
        score=_schema.EpisodeScore.pending("staged_terminal_v1"),
    )
    with pytest.raises(ValueError, match="requires repair"):
        _schema.validate_rollout_group(
            [pending_episode, _complete_episode("episode-1")],
            expected_group_size=2,
        )


def test_first_takeover_freezes_autonomous_score_across_assistance_and_policy_return() -> None:
    score = _annotated_score(reward=0.6, timestamp=2.0)
    updated = score.with_assisted_outcome(success=True, score=1.0)

    assert updated.r_autonomous == 0.6
    assert not updated.autonomous_success
    assert updated.assisted_success
    assert updated.assisted_score == 1.0
    assert updated.score_timestamp == 2.0


def test_takeover_after_an_already_frozen_timeout_does_not_move_boundary() -> None:
    base = _complete_episode("episode-0")
    events = (
        *base.events,
        _schema.RolloutEvent(
            event_id="late-takeover",
            event_type=_schema.RolloutEventType.TAKEOVER_EFFECTIVE,
            timestamp=2.0,
            command_step_index=0,
            intervention_id="intervention-late",
        ),
    )
    episode = _schema.RolloutEpisode(
        round_id=base.round_id,
        policy_version=base.policy_version,
        group_id=base.group_id,
        episode_id=base.episode_id,
        initial_config_id=base.initial_config_id,
        steps=base.steps,
        events=events,
        flow_sde_traces=base.flow_sde_traces,
        autonomous_boundary=base.autonomous_boundary,
        score=base.score,
    )
    assert episode.autonomous_boundary.timestamp == 1.2


def test_intervention_latch_cannot_be_cleared_after_policy_return() -> None:
    policy_after_return = _schema.RolloutStep(
        step_index=2,
        command_id="command-2",
        observation_timestamp=3.0,
        command_timestamp=3.1,
        control_source=_schema.ControlSource.POLICY,
        observation={},
        executed_action=[0.0],
        policy_decision_id="decision-2",
        action_chunk_index=0,
        ever_intervened=False,
    )
    human = _schema.RolloutStep(
        step_index=1,
        command_id="command-1",
        observation_timestamp=2.0,
        command_timestamp=2.1,
        control_source=_schema.ControlSource.HUMAN,
        observation={},
        executed_action=[0.0],
        intervention_id="intervention-1",
        ever_intervened=True,
    )
    with pytest.raises(ValueError, match="cannot be cleared"):
        _schema.RolloutEpisode(
            round_id="round-7",
            policy_version="policy-12",
            group_id="group-slot-a",
            episode_id="episode-0",
            initial_config_id="slot-a-pose-3",
            steps=(_policy_step(), human, policy_after_return),
            events=(),
            flow_sde_traces=(_trace(),),
        )


def test_only_human_commands_can_be_correction_supervision() -> None:
    with pytest.raises(ValueError, match="only HUMAN"):
        _schema.RolloutStep(
            step_index=0,
            command_id="command-0",
            observation_timestamp=1.0,
            command_timestamp=1.1,
            control_source=_schema.ControlSource.POLICY,
            observation={},
            executed_action=[0.0],
            policy_decision_id="decision-0",
            action_chunk_index=0,
            correction_valid=True,
        )

    human = _schema.RolloutStep(
        step_index=1,
        command_id="command-1",
        observation_timestamp=2.0,
        command_timestamp=2.1,
        control_source=_schema.ControlSource.HUMAN,
        observation={},
        executed_action=[0.0],
        intervention_id="intervention-1",
        ever_intervened=True,
        correction_valid=True,
    )
    assert _schema.RolloutStep.from_dict(human.to_dict()) == human


def test_human_correction_review_can_remain_pending_but_policy_cannot() -> None:
    pending_human = _schema.RolloutStep(
        step_index=1,
        command_id="command-1",
        observation_timestamp=2.0,
        command_timestamp=2.1,
        control_source=_schema.ControlSource.HUMAN,
        observation={},
        executed_action=[0.0],
        intervention_id="intervention-1",
        ever_intervened=True,
        correction_valid=None,
    )
    assert _schema.RolloutStep.from_dict(pending_human.to_dict()).correction_valid is None

    with pytest.raises(ValueError, match="pending correction"):
        _schema.RolloutStep(
            step_index=0,
            command_id="command-0",
            observation_timestamp=1.0,
            command_timestamp=1.1,
            control_source=_schema.ControlSource.POLICY,
            observation={},
            executed_action=[0.0],
            policy_decision_id="decision-0",
            action_chunk_index=0,
            correction_valid=None,
        )


def test_duplicate_autonomous_termination_is_rejected() -> None:
    terminal = _schema.RolloutEvent(
        event_id="terminal-0",
        event_type=_schema.RolloutEventType.AUTONOMOUS_TERMINATED,
        timestamp=1.2,
        command_step_index=0,
        termination_reason=_schema.TerminationReason.TIMEOUT,
    )
    with pytest.raises(ValueError, match="terminate only once"):
        _schema.RolloutEpisode(
            round_id="round-7",
            policy_version="policy-12",
            group_id="group-slot-a",
            episode_id="episode-0",
            initial_config_id="slot-a-pose-3",
            steps=(_policy_step(),),
            events=(terminal, _schema.RolloutEvent.from_dict({**terminal.to_dict(), "event_id": "terminal-1"})),
            flow_sde_traces=(_trace(),),
            autonomous_boundary=_schema.AutonomousBoundary(
                reason=_schema.TerminationReason.TIMEOUT,
                timestamp=1.2,
                command_step_index=0,
            ),
        )


@pytest.mark.parametrize(
    "bad_value",
    [float("nan"), float("inf"), object()],
)
def test_non_json_or_nonfinite_payload_is_rejected(bad_value: object) -> None:
    expected_error = ValueError if isinstance(bad_value, float) else TypeError
    with pytest.raises(expected_error):
        _schema.RolloutStep(
            step_index=0,
            command_id="command-0",
            observation_timestamp=1.0,
            command_timestamp=1.1,
            control_source=_schema.ControlSource.POLICY,
            observation={"bad": bad_value},
            executed_action=[0.0],
            policy_decision_id="decision-0",
            action_chunk_index=0,
        )
