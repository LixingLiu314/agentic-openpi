from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from openpi.training.tailrl import corrections
from openpi.training.tailrl import dataset
from openpi.training.tailrl import flow_sde
from openpi.training.tailrl import flow_sde_codec
from openpi.training.tailrl import observation_codec
from openpi.training.tailrl import schema


def _velocity(state: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
    return 0.15 * state - 0.05 * time[:, None, None]


def _trace(decision_id: str, *, observation_timestamp: float = 1.0) -> schema.FlowSDETrace:
    initial_state = torch.linspace(-1.0, 1.0, 50 * 32, dtype=torch.float64).reshape(1, 50, 32)
    sample = flow_sde.sample_flow_sde(
        _velocity,
        initial_state,
        flow_sde.FlowSDEConfig(num_steps=3, noise_level=0.35, ignore_last_step=True),
        stochastic_step=1,
        generator=torch.Generator().manual_seed(7),
    )
    executed_mask = torch.zeros((50, 32), dtype=torch.bool)
    executed_mask[:3, :14] = True
    return flow_sde_codec.flow_sample_to_trace(
        sample,
        decision_id=decision_id,
        observation_timestamp=observation_timestamp,
        preprocessing_version="pi05-v1",
        action_normalization_id="building-block-v1",
        executed_action_mask=executed_mask,
    )


def _score(reward: float, *, timestamp: float = 1.2, scoring_version: str = "staged_terminal_v1"):
    return schema.EpisodeScore(
        annotation_status=schema.AnnotationStatus.ANNOTATED,
        scoring_version=scoring_version,
        r_autonomous=reward,
        autonomous_success=reward == 1.0,
        assisted_success=False,
        score_timestamp=timestamp,
        annotation_timestamp=timestamp + 0.1,
    )


def _episode(
    group_index: int,
    member: int,
    *,
    round_id: str = "round-0",
    policy_version: str = "policy-0",
    scoring_version: str = "staged_terminal_v1",
) -> schema.RolloutEpisode:
    episode_id = f"episode-{group_index}-{member}"
    decision_id = f"{episode_id}/decision-0"
    trace = _trace(decision_id)
    steps = tuple(
        schema.RolloutStep(
            step_index=index,
            command_id=f"{episode_id}/command-{index}",
            observation_timestamp=1.0 + 0.05 * index,
            command_timestamp=1.05 + 0.05 * index,
            control_source=schema.ControlSource.POLICY,
            observation={"state": [member, index], "image_ref": f"obs-{episode_id}-{index}"},
            executed_action=[0.1 * index, -0.1 * index],
            policy_decision_id=decision_id,
            raw_policy_action=[0.1 * index, -0.1 * index],
            action_chunk_index=index,
        )
        for index in range(2)
    )
    reward = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 0.4, 0.2)[member]
    boundary = schema.AutonomousBoundary(
        reason=schema.TerminationReason.TIMEOUT,
        timestamp=1.2,
        command_step_index=1,
    )
    terminal = schema.RolloutEvent(
        event_id=f"{episode_id}/terminal",
        event_type=schema.RolloutEventType.AUTONOMOUS_TERMINATED,
        timestamp=1.2,
        command_step_index=1,
        termination_reason=schema.TerminationReason.TIMEOUT,
    )
    if scoring_version == "binary_v1":
        reward = float(member == 7)
    return schema.RolloutEpisode(
        round_id=round_id,
        policy_version=policy_version,
        group_id=f"group-{group_index}",
        episode_id=episode_id,
        initial_config_id=f"reset-{group_index}",
        initial_config={"slot": group_index},
        steps=steps,
        events=(terminal,),
        flow_sde_traces=(trace,),
        autonomous_boundary=boundary,
        score=_score(reward, scoring_version=scoring_version),
    )


def _identity(episode: schema.RolloutEpisode, member: int) -> dict[str, object]:
    return {
        "round_id": episode.round_id,
        "policy_version": episode.policy_version,
        "group_id": episode.group_id,
        "episode_id": episode.episode_id,
        "initial_config_id": episode.initial_config_id,
        "member_index": member,
    }


def _tailrl_wire(episode: schema.RolloutEpisode) -> dict[str, object]:
    trace = episode.flow_sde_traces[0]
    return {
        "backend": "flow_sde",
        "decision_id": trace.decision_id,
        "policy_version": episode.policy_version,
        "preprocessing_version": trace.preprocessing_version,
        "action_normalization_id": trace.action_normalization_id,
        "sampler_version": trace.sampler_version,
        "observation_timestamp": trace.observation_timestamp,
        "network_action_shape": [50, 32],
        "maximum_executed_action_shape": [3, 14],
        "flow_sde_trace": trace.to_dict(),
    }


def _fake_observation_ref(*, kind: str, inference_index: int, key: str) -> dict[str, object]:
    digest = "0" * 64
    return {
        "codec_version": observation_codec.OBSERVATION_CODEC_VERSION,
        "kind": kind,
        "inference_index": inference_index,
        "npz_path": key,
        "npz_sha256": digest,
        "manifest_path": f"{key}.manifest.json",
        "manifest_sha256": digest,
    }


def _collection_records(episode: schema.RolloutEpisode, member: int) -> list[dict[str, object]]:
    identity = _identity(episode, member)
    trace = episode.flow_sde_traces[0]
    observation_ref = _fake_observation_ref(
        kind="policy_inference",
        inference_index=member,
        key=f"{episode.episode_id}/policy-observation",
    )
    boundary_observation_ref = _fake_observation_ref(
        kind=f"autonomous_boundary_{episode.episode_id}",
        inference_index=2,
        key=f"{episode.episode_id}/autonomous-boundary-observation",
    )
    records: list[dict[str, object]] = [
        {
            "record_type": "attempt_started",
            **identity,
            "reset_config_id": episode.initial_config_id,
            "initial_config_metadata": episode.initial_config,
            "monotonic_timestamp": 0.9,
        },
        {
            "record_type": "policy_decision",
            **identity,
            "tailrl": _tailrl_wire(episode),
            "observation_ref": observation_ref,
            "policy_chunk_id": 0,
            "policy_chunk_generation": 0,
            "maximum_executed_steps": 3,
            "action_layout": {
                "tailrl_network_action_horizon": 50,
                "tailrl_network_action_dim": 32,
                "tailrl_max_executed_action_horizon": 3,
                "tailrl_robot_action_dim": 14,
            },
        },
    ]
    records.extend(
        [
            {
                "record_type": "control_step",
                **identity,
                "command_id": step.command_id,
                "source": "policy",
                "observation_timestamp": step.observation_timestamp,
                "command_timestamp": step.command_timestamp,
                "raw_prediction": step.raw_policy_action,
                "executed_command": step.executed_action,
                "action_conversion": {},
                "observation_ref": observation_ref,
                "chunk_metadata": {
                    "chunk_id": 0,
                    "chunk_index": step.action_chunk_index,
                    "generation": 0,
                    "policy_decision_id": trace.decision_id,
                },
                "correction_valid": False,
            }
            for step in episode.steps
        ]
    )
    records.extend(
        [
            {
                "record_type": "attempt_ended",
                **identity,
                "autonomous_boundary": {
                    "reason": "timeout",
                    "timestamp": 1.2,
                    "command_seq": 2,
                    "intervention_id": None,
                },
                "scoring_version": episode.score.scoring_version,
                "autonomous_boundary_observation_ref": boundary_observation_ref,
                "assisted_success": False,
            },
            {
                "record_type": "terminal_annotation",
                **identity,
                "annotation": {
                    "reward": episode.score.r_autonomous,
                    "scoring_version": episode.score.scoring_version,
                    "autonomous_boundary_timestamp": 1.2,
                    "autonomous_boundary_observation_ref": boundary_observation_ref,
                    "annotated_at": 1.3,
                },
                "autonomous_boundary_observation_ref": boundary_observation_ref,
            },
        ]
    )
    return records


def _collection_records_with_pending_human(
    episode: schema.RolloutEpisode,
    member: int,
) -> list[dict[str, object]]:
    records = _collection_records(episode, member)
    identity = _identity(episode, member)
    human = {
        "record_type": "control_step",
        **identity,
        "command_id": 2,
        "source": "human",
        "observation_timestamp": 1.25,
        "command_timestamp": 1.3,
        "raw_prediction": None,
        "executed_command": [0.7, -0.2],
        "action_conversion": {},
        "chunk_metadata": None,
        "observation_ref": _fake_observation_ref(
            kind=f"human_control_{episode.episode_id}",
            inference_index=2,
            key=f"{episode.episode_id}/human-observation",
        ),
        "intervention_id": "intervention-0",
        "ever_intervened": True,
        "correction_valid": None,
        "correction_exclusion_reason": None,
    }
    ended_index = next(index for index, record in enumerate(records) if record["record_type"] == "attempt_ended")
    records.insert(ended_index, human)
    ended = records[ended_index + 1]
    ended["autonomous_boundary"] = {
        "reason": "first_human",
        "timestamp": 1.2,
        "command_seq": 2,
        "intervention_id": "intervention-0",
    }
    return records


def _transition_hardware_apply(*, source: str, sequence: int, command_timestamp: float) -> dict[str, object]:
    return {
        "source": source,
        "bridge_command_sequence": sequence,
        "driver_boot_ids": {"left": "a" * 32, "right": "b" * 32},
        "driver_ack_receipt_monotonic": {
            "left": command_timestamp - 0.001,
            "right": command_timestamp,
        },
        "active_master_sides": [],
        "master_jointctrl_returned": False,
        "ack_semantics": (
            "both_puppet_sdk_writes_returned_without_exception_no_master_position_write_not_physical_settle"
        ),
    }


def _transition_conversion(
    *,
    sequence: int,
    observation_timestamp: float,
    command_timestamp: float,
    phase: str = "standby",
    intent_source: str = "hold",
) -> dict[str, object]:
    return {
        "name": "piper_transition_hold_alignment",
        "layout": "left_joints_6_gripper_m_right_joints_6_gripper_m",
        "joint_units": "rad",
        "gripper_units": "m",
        "transition_sequence": sequence,
        "transition_command_id": f"transition:1:1:{sequence}",
        "observation_timestamp": observation_timestamp,
        "phase": phase,
        "intent_source": intent_source,
        "request_id": 1,
        "attempt_number": 1,
        "requested_command_seq": 5,
        "intervention_id": "intervention-0",
        "servo_rate_hz": 100.0,
        "active_sides": ["left", "right"],
        "training_eligible": False,
        "correction_exclusion_reason": "transition_control",
        "hardware_apply": _transition_hardware_apply(
            source=intent_source,
            sequence=sequence,
            command_timestamp=command_timestamp,
        ),
    }


def _collection_records_with_v4_transition(
    episode: schema.RolloutEpisode,
    member: int,
    *,
    include_human: bool = True,
    transition_samples: int = 2,
    terminal_seal: bool = False,
) -> list[dict[str, object]]:
    if terminal_seal and include_human:
        raise ValueError("a terminal TRANSITION seal cannot include committed HUMAN commands")
    records = _collection_records(episode, member)
    identity = _identity(episode, member)
    boundary_ref = _fake_observation_ref(
        kind=f"autonomous_boundary_{episode.episode_id}",
        inference_index=5,
        key=f"{episode.episode_id}/autonomous-boundary-observation",
    )
    request = {
        "request_id": 1,
        "attempt_number": 1,
        "from_state": "policy",
        "target_state": "human",
        "intervention_id": "intervention-0",
        "requested_at": 1.2,
        "requested_command_seq": 5,
        "reason": "operator_toggle",
        "generation_token": 1,
    }
    action = [0.01 * index for index in range(14)]
    transition_records: list[dict[str, object]] = [
        {
            "record_type": "control_requested",
            **identity,
            "request": request,
            "broker_generation": 1,
            "autonomous_boundary_observation_ref": boundary_ref,
            "monotonic_timestamp": 1.2,
        }
    ]
    audits: list[dict[str, object]] = []
    conversions: list[dict[str, object]] = []
    for sequence in range(1, 3):
        observation_timestamp = 1.20 + 0.02 * sequence
        command_timestamp = observation_timestamp + 0.01
        conversion = _transition_conversion(
            sequence=sequence,
            observation_timestamp=observation_timestamp,
            command_timestamp=command_timestamp,
            phase="standby" if sequence == 1 else "aligning",
            intent_source="hold" if sequence == 1 else "alignment",
        )
        conversions.append(conversion)
        audits.append(
            {
                "record_type": "transition_hardware_command",
                **identity,
                "attempt_number": 1,
                "request_id": 1,
                "intervention_id": "intervention-0",
                "requested_command_seq": 5,
                "transition_sequence": sequence,
                "command_id": f"transition:1:1:{sequence}",
                "observation_timestamp": observation_timestamp,
                "command_timestamp": command_timestamp,
                "control_source": "transition",
                "ever_intervened": True,
                "executed_command": action,
                "action_conversion": conversion,
            }
        )
    boundary = {
        "attempt_number": 1,
        "reason": "first_human",
        "timestamp": 1.23,
        "command_seq": 5,
        "intervention_id": "intervention-0",
        "request_id": 1,
        "requested_at": 1.2,
        "requested_command_seq": 5,
        "hardware_command_id": "transition:1:1:1",
    }
    transition_records.extend(
        [
            audits[0],
            {
                "record_type": "autonomous_boundary_sealed",
                **identity,
                "scoring_version": episode.score.scoring_version,
                "attempt_number": 1,
                "boundary": boundary,
                "autonomous_boundary_observation_ref": boundary_ref,
                "first_transition_command": {
                    "command_id": "transition:1:1:1",
                    "observation_timestamp": 1.22,
                    "command_timestamp": 1.23,
                    "intervention_id": "intervention-0",
                    "transition_sequence": 1,
                    "action_conversion": conversions[0],
                },
            },
        ]
    )
    for index in range(transition_samples):
        command_id = 5 + index
        conversion = {**conversions[index], "capture_timing": {"snapshot_monotonic_seconds": 1.215 + 0.02 * index}}
        transition_records.extend(
            [
                *([audits[index]] if index > 0 else []),
                {
                    "record_type": "control_step",
                    **identity,
                    "command_id": command_id,
                    "source": "transition",
                    "observation_timestamp": 1.215 + 0.02 * index,
                    "command_timestamp": 1.23 + 0.02 * index,
                    "raw_prediction": None,
                    "executed_command": action,
                    "action_conversion": conversion,
                    "chunk_metadata": None,
                    "observation_ref": _fake_observation_ref(
                        kind=f"transition_control_{episode.episode_id}",
                        inference_index=command_id,
                        key=f"{episode.episode_id}/transition-observation-{command_id}",
                    ),
                    "intervention_id": "intervention-0",
                    "ever_intervened": True,
                    "correction_valid": False,
                    "correction_exclusion_reason": "transition_control",
                },
            ]
        )
    # Even if no 30 Hz sample was captured, both 100 Hz hardware writes are durable.
    if transition_samples < 2:
        transition_records.append(audits[1])
    if terminal_seal:
        hold_ack = {
            "protocol_version": "tailrl_piper_bridge_v4",
            "message_type": "hold_ack",
            "phase": "fault",
            "fault": "client hold: operator ended attempt during TRANSITION",
            "reason": "operator ended attempt during TRANSITION",
            "ack_timestamp": 1.27,
            "last_transition_sequence": 2,
            "last_bridge_command_sequence": 2,
            "hardware_fail_closed": True,
            "ack_semantics": "hardware_fail_closed_returned_without_exception",
            "active_sides": ["left", "right"],
            "request_id": 1,
            "attempt_number": 1,
            "target_state": "human",
            "requested_command_seq": 5,
            "intervention_id": "intervention-0",
        }
        transition_records.append(
            {
                "record_type": "transition_audit_sealed",
                **identity,
                "attempt_number": 1,
                "request_id": 1,
                "intervention_id": "intervention-0",
                "requested_command_seq": 5,
                "final_transition_sequence": 2,
                "terminal_phase": "fault",
                "hold_ack": hold_ack,
                "monotonic_timestamp": 1.27,
            }
        )
    else:
        transition_records.append(
            {
                "record_type": "control_effective",
                **identity,
                "change": {
                    **request,
                    "effective_at": 1.27,
                    "effective_command_seq": 5 + transition_samples,
                },
                "transition_watermark": 2,
                "monotonic_timestamp": 1.27,
            }
        )
    if include_human:
        human_command_id = 5 + transition_samples
        transition_records.append(
            {
                "record_type": "control_step",
                **identity,
                "command_id": human_command_id,
                "source": "human",
                "observation_timestamp": 1.28,
                "command_timestamp": 1.29,
                "raw_prediction": None,
                "executed_command": action,
                "action_conversion": {},
                "chunk_metadata": None,
                "observation_ref": _fake_observation_ref(
                    kind=f"human_control_{episode.episode_id}",
                    inference_index=human_command_id,
                    key=f"{episode.episode_id}/human-observation",
                ),
                "intervention_id": "intervention-0",
                "ever_intervened": True,
                "correction_valid": None,
                "correction_exclusion_reason": None,
            }
        )
    ended_index = next(index for index, record in enumerate(records) if record["record_type"] == "attempt_ended")
    records[ended_index:ended_index] = transition_records
    ended = records[ended_index + len(transition_records)]
    ended["autonomous_boundary"] = boundary
    ended["autonomous_boundary_observation_ref"] = boundary_ref
    ended["assisted_success"] = include_human
    annotation = next(record for record in records if record["record_type"] == "terminal_annotation")
    annotation["annotation"]["autonomous_boundary_timestamp"] = 1.23
    annotation["annotation"]["autonomous_boundary_observation_ref"] = boundary_ref
    annotation["autonomous_boundary_observation_ref"] = boundary_ref
    return records


def _collection_records_with_zero_write_transition_seal(
    episode: schema.RolloutEpisode,
    member: int,
) -> list[dict[str, object]]:
    records = _collection_records(episode, member)
    identity = _identity(episode, member)
    request_ref = _fake_observation_ref(
        kind=f"autonomous_boundary_{episode.episode_id}",
        inference_index=2,
        key=f"{episode.episode_id}/autonomous-boundary-observation",
    )
    request = {
        "request_id": 1,
        "attempt_number": 1,
        "from_state": "policy",
        "target_state": "human",
        "intervention_id": "intervention-never-applied",
        "requested_at": 1.2,
        "requested_command_seq": 2,
        "reason": "operator_toggle",
        "generation_token": 1,
    }
    hold_ack = {
        "protocol_version": "tailrl_piper_bridge_v4",
        "message_type": "hold_ack",
        "phase": "fault",
        "fault": "client hold: immediate operator end",
        "reason": "immediate operator end",
        "ack_timestamp": 1.21,
        "last_transition_sequence": 0,
        "last_bridge_command_sequence": 2,
        "hardware_fail_closed": True,
        "ack_semantics": "hardware_fail_closed_returned_without_exception",
        "active_sides": ["left", "right"],
        "request_id": 1,
        "attempt_number": 1,
        "target_state": "human",
        "requested_command_seq": 2,
        "intervention_id": "intervention-never-applied",
    }
    inserted = [
        {
            "record_type": "control_requested",
            **identity,
            "request": request,
            "autonomous_boundary_observation_ref": request_ref,
            "monotonic_timestamp": 1.2,
        },
        {
            "record_type": "transition_audit_sealed",
            **identity,
            "attempt_number": 1,
            "request_id": 1,
            "intervention_id": "intervention-never-applied",
            "requested_command_seq": 2,
            "final_transition_sequence": 0,
            "terminal_phase": "fault",
            "hold_ack": hold_ack,
            "monotonic_timestamp": 1.21,
        },
    ]
    ended_index = next(index for index, record in enumerate(records) if record["record_type"] == "attempt_ended")
    records[ended_index:ended_index] = inserted
    return records


def _collection_header(episode: schema.RolloutEpisode) -> dict[str, object]:
    trace = episode.flow_sde_traces[0]
    return {
        "record_type": "collection_opened",
        "round_id": episode.round_id,
        "policy_version": episode.policy_version,
        "group_id": None,
        "episode_id": None,
        "initial_config_id": None,
        "member_index": None,
        "tailrl_protocol": {
            "tailrl_backend": "flow_sde",
            "policy_version": episode.policy_version,
            "preprocessing_version": trace.preprocessing_version,
            "action_normalization_id": trace.action_normalization_id,
            "sampler_version": trace.sampler_version,
            "tailrl_network_action_horizon": 50,
            "tailrl_network_action_dim": 32,
            "tailrl_max_executed_action_horizon": 3,
            "tailrl_robot_action_dim": 14,
        },
        "action_layout": {
            "tailrl_network_action_horizon": 50,
            "tailrl_network_action_dim": 32,
            "tailrl_max_executed_action_horizon": 3,
            "tailrl_robot_action_dim": 14,
        },
        "group_size": 8,
        "groups_per_round": 4,
        "scoring_version": episode.score.scoring_version,
    }


def _write_direct_collection(
    path: Path,
    records: list[dict[str, object]],
    episode: schema.RolloutEpisode,
) -> None:
    all_records = [_collection_header(episode), *records]
    path.write_text("".join(json.dumps(record) + "\n" for record in all_records))


@pytest.fixture(scope="module")
def complete_round() -> tuple[schema.RolloutEpisode, ...]:
    return tuple(_episode(group, member) for group in range(4) for member in range(8))


def test_save_and_load_collection_jsonl_with_required_trace_sidecars(
    tmp_path: Path, complete_round: tuple[schema.RolloutEpisode, ...]
) -> None:
    collection = tmp_path / "collection.jsonl"
    collection.write_text(json.dumps({"record_type": "collection_opened", "wall_timestamp": 1.0}) + "\n")

    sidecars = dataset.save_rollout_jsonl(collection, complete_round, append=True)
    loaded = dataset.load_rollout_jsonl(collection)

    assert len(sidecars) == len(loaded) == 32
    assert [episode.to_dict() for episode in loaded] == [episode.to_dict() for episode in complete_round]
    assert json.loads(collection.read_text().splitlines()[0])["record_type"] == "collection_opened"


def test_assembler_keeps_original_trace_and_restricts_to_executed_prefix(
    complete_round: tuple[schema.RolloutEpisode, ...],
) -> None:
    result = dataset.assemble_on_policy_round(
        complete_round,
        expected_scoring_version="staged_terminal_v1",
    )

    assert result.round_id == "round-0"
    assert result.policy_version == "policy-0"
    assert result.scoring_version == "staged_terminal_v1"
    assert len(result.trajectories) == 32
    trajectory = result.trajectories[0]
    payload = trajectory.transition_payload
    assert isinstance(payload, dataset.TrajectoryReplayPayload)
    assert len(payload.decisions) == 1
    decision = payload.decisions[0]
    assert isinstance(decision, dataset.PolicyDecisionReplay)
    assert decision.observation == {"state": [0, 0], "image_ref": "obs-episode-0-0-0"}
    assert decision.executed_chunk_indices == (0, 1)
    assert torch.as_tensor(decision.trace.executed_action_mask).sum().item() == 42
    assert decision.effective_action_mask.sum().item() == 28
    assert not decision.effective_action_mask[:, 2].any()
    assert torch.as_tensor(decision.trace.backend_record["valid_action_mask"]).sum().item() == 42
    torch.testing.assert_close(trajectory.saved_old_log_probs, decision.transition_record.old_logprob.cpu())
    assert trajectory.decision_mask.tolist() == [True]


def test_observation_loader_receives_reference_step_trace_and_episode(
    complete_round: tuple[schema.RolloutEpisode, ...],
) -> None:
    calls = []

    def loader(episode, step, trace):
        calls.append((episode.episode_id, step.action_chunk_index, trace.decision_id))
        return {"loaded": step.observation["image_ref"]}

    result = dataset.assemble_on_policy_round(complete_round, observation_loader=loader)
    first_payload = result.trajectories[0].transition_payload
    assert isinstance(first_payload, dataset.TrajectoryReplayPayload)
    assert first_payload.decisions[0].observation == {"loaded": "obs-episode-0-0-0"}
    assert len(calls) == 32


def test_assisted_outcome_and_returned_policy_never_change_autonomous_trajectory(
    complete_round: tuple[schema.RolloutEpisode, ...],
) -> None:
    base = complete_round[0]
    pre_trace = base.flow_sde_traces[0]
    intervention_id = "intervention-0"
    boundary = schema.AutonomousBoundary(
        reason=schema.TerminationReason.FIRST_INTERVENTION,
        timestamp=1.2,
        command_step_index=1,
        intervention_id=intervention_id,
    )
    human = schema.RolloutStep(
        step_index=2,
        command_id="human-2",
        observation_timestamp=1.3,
        command_timestamp=1.35,
        control_source=schema.ControlSource.HUMAN,
        observation={"state": [9]},
        executed_action=[0.9, 0.9],
        intervention_id=intervention_id,
        ever_intervened=True,
    )
    returned_decision_id = f"{base.episode_id}/returned-decision"
    returned = schema.RolloutStep(
        step_index=3,
        command_id="returned-3",
        observation_timestamp=1.4,
        command_timestamp=1.45,
        control_source=schema.ControlSource.POLICY,
        observation={"state": [10]},
        executed_action=[1.0, 1.0],
        policy_decision_id=returned_decision_id,
        action_chunk_index=0,
        ever_intervened=True,
    )
    returned_trace = _trace(returned_decision_id, observation_timestamp=1.4)
    events = (
        schema.RolloutEvent(
            event_id="takeover",
            event_type=schema.RolloutEventType.TAKEOVER_EFFECTIVE,
            timestamp=1.2,
            command_step_index=1,
            intervention_id=intervention_id,
        ),
        schema.RolloutEvent(
            event_id="terminal",
            event_type=schema.RolloutEventType.AUTONOMOUS_TERMINATED,
            timestamp=1.2,
            command_step_index=1,
            intervention_id=None,
            termination_reason=schema.TerminationReason.FIRST_INTERVENTION,
        ),
    )
    assisted_score = replace(
        _score(0.4),
        assisted_success=True,
        assisted_score=1.0,
    )
    assisted_episode = replace(
        base,
        steps=(*base.steps, human, returned),
        events=events,
        flow_sde_traces=(pre_trace, returned_trace),
        autonomous_boundary=boundary,
        score=assisted_score,
    )

    trajectory = dataset.assemble_on_policy_trajectory(assisted_episode)
    payload = trajectory.transition_payload
    assert isinstance(payload, dataset.TrajectoryReplayPayload)
    assert trajectory.reward == pytest.approx(0.4)
    assert [decision.decision_id for decision in payload.decisions] == [pre_trace.decision_id]
    assert trajectory.saved_old_log_probs.numel() == 1


def test_noncontiguous_or_duplicate_chunk_prefix_is_rejected(complete_round: tuple[schema.RolloutEpisode, ...]) -> None:
    base = complete_round[0]
    bad_second = replace(base.steps[1], action_chunk_index=2)
    bad_episode = replace(base, steps=(base.steps[0], bad_second))

    with pytest.raises(ValueError, match="contiguous chunk prefix"):
        dataset.assemble_on_policy_trajectory(bad_episode)


def test_server_trace_and_runner_control_timestamps_are_independent(
    complete_round: tuple[schema.RolloutEpisode, ...],
) -> None:
    base = complete_round[0]
    server_clock_trace = replace(base.flow_sde_traces[0], observation_timestamp=1_700_000_000.5)
    episode = replace(base, flow_sde_traces=(server_clock_trace,))

    trajectory = dataset.assemble_on_policy_trajectory(episode)

    payload = trajectory.transition_payload
    assert isinstance(payload, dataset.TrajectoryReplayPayload)
    assert payload.decisions[0].trace.observation_timestamp == pytest.approx(1_700_000_000.5)
    assert payload.decisions[0].policy_steps[0].observation_timestamp == pytest.approx(1.0)


@pytest.mark.parametrize("case", ["pending", "truncation"])
def test_pending_score_and_truncation_are_rejected(
    complete_round: tuple[schema.RolloutEpisode, ...], case: str
) -> None:
    episodes = list(complete_round)
    base = episodes[0]
    if case == "pending":
        episodes[0] = replace(base, score=schema.EpisodeScore.pending("staged_terminal_v1"))
        match = "pending score"
    else:
        boundary = replace(base.autonomous_boundary, reason=schema.TerminationReason.DATA_TRUNCATION)
        terminal = replace(
            base.events[0],
            termination_reason=schema.TerminationReason.DATA_TRUNCATION,
        )
        episodes[0] = replace(
            base,
            events=(terminal,),
            autonomous_boundary=boundary,
            score=schema.EpisodeScore(
                annotation_status=schema.AnnotationStatus.INVALID,
                scoring_version="staged_terminal_v1",
            ),
        )
        match = "truncation"

    with pytest.raises(ValueError, match=match):
        dataset.validate_rollout_round(episodes)


def test_scoring_version_cannot_mix_across_otherwise_complete_groups(
    complete_round: tuple[schema.RolloutEpisode, ...],
) -> None:
    episodes = list(complete_round)
    episodes[8:16] = [_episode(1, member, scoring_version="binary_v1") for member in range(8)]

    with pytest.raises(ValueError, match="mixes scoring_version"):
        dataset.validate_rollout_round(episodes)


def test_round_requires_exact_four_complete_compound_groups_and_one_policy(
    complete_round: tuple[schema.RolloutEpisode, ...],
) -> None:
    with pytest.raises(ValueError, match="exactly 32"):
        dataset.validate_rollout_round(complete_round[:-1])

    mixed = list(complete_round)
    mixed[0] = replace(mixed[0], policy_version="other-policy")
    with pytest.raises(ValueError, match="composite-key groups|complete"):
        dataset.validate_rollout_round(mixed)

    bad_reset = list(complete_round)
    bad_reset[0] = replace(bad_reset[0], initial_config={"slot": 99})
    with pytest.raises(ValueError, match="reset configuration metadata"):
        dataset.validate_rollout_round(bad_reset)


def test_round_rejects_initial_config_id_reused_by_different_groups(
    complete_round: tuple[schema.RolloutEpisode, ...],
) -> None:
    episodes = list(complete_round)
    for index in range(8, 16):
        episodes[index] = replace(
            episodes[index],
            initial_config_id="reset-0",
            initial_config={"slot": 0},
        )

    with pytest.raises(ValueError, match="reused across groups.*distinct initial configuration"):
        dataset.validate_rollout_round(episodes)


def test_round_rejects_flow_decision_id_reused_across_episodes(
    complete_round: tuple[schema.RolloutEpisode, ...],
) -> None:
    episodes = list(complete_round)
    reused_id = episodes[0].flow_sde_traces[0].decision_id
    copied = episodes[1]
    episodes[1] = replace(
        copied,
        steps=tuple(replace(step, policy_decision_id=reused_id) for step in copied.steps),
        flow_sde_traces=(replace(copied.flow_sde_traces[0], decision_id=reused_id),),
    )

    with pytest.raises(ValueError, match="decision_id.*duplicated across episodes"):
        dataset.validate_rollout_round(episodes)


def test_malformed_duplicate_and_missing_sidecar_fail_clearly(
    tmp_path: Path, complete_round: tuple[schema.RolloutEpisode, ...]
) -> None:
    malformed = tmp_path / "malformed.jsonl"
    malformed.write_text("{broken\n")
    with pytest.raises(ValueError, match="malformed collection JSONL at line 1"):
        dataset.load_rollout_jsonl(malformed)

    collection = tmp_path / "collection.jsonl"
    dataset.save_rollout_jsonl(collection, (complete_round[0],))
    envelope = collection.read_text()
    collection.write_text(envelope + envelope)
    with pytest.raises(ValueError, match="duplicate episode_id"):
        dataset.load_rollout_jsonl(collection)

    collection.write_text(envelope)
    for path in (tmp_path / "collection.jsonl.sidecars").iterdir():
        path.unlink()
    with pytest.raises(FileNotFoundError, match="missing Flow-SDE sidecar"):
        dataset.load_rollout_jsonl(collection)


def test_final_action_without_full_backend_record_is_rejected_on_load(
    tmp_path: Path, complete_round: tuple[schema.RolloutEpisode, ...]
) -> None:
    collection = tmp_path / "collection.jsonl"
    sidecar_paths = dataset.save_rollout_jsonl(collection, (complete_round[0],))
    sidecar = json.loads(sidecar_paths[0].read_text())
    sidecar["flow_sde_traces"][0]["backend_record"] = {
        "chain_states": sidecar["flow_sde_traces"][0]["predicted_action_chunk"]
    }
    sidecar_paths[0].write_text(json.dumps(sidecar))

    with pytest.raises(ValueError, match="probability-bearing fields"):
        dataset.load_rollout_jsonl(collection)


def test_collection_jsonl_to_typed_trainer_payload_with_observation_sidecar_loader(
    tmp_path: Path, complete_round: tuple[schema.RolloutEpisode, ...]
) -> None:
    collection = tmp_path / "direct-collection.jsonl"
    records = []
    expected_observations = {}
    for index, episode in enumerate(complete_round):
        records.extend(_collection_records(episode, index % 8))
        expected_observations[f"{episode.episode_id}/policy-observation"] = {
            "state": torch.tensor([index, 0], dtype=torch.float32)
        }
        expected_observations[f"{episode.episode_id}/autonomous-boundary-observation"] = {
            "frozen_boundary": torch.tensor([index], dtype=torch.float32)
        }
    _write_direct_collection(collection, records, complete_round[0])

    def load_reference(reference, *, expected_identity):
        assert expected_identity["episode_id"] in reference["npz_path"]
        return expected_observations[reference["npz_path"]]

    episodes = dataset.load_collection_episodes(collection)
    result = dataset.load_and_assemble_collection_round(
        collection,
        observation_ref_loader=load_reference,
        expected_scoring_version="staged_terminal_v1",
    )

    assert len(episodes) == len(result.trajectories) == 32
    payload = result.trajectories[3].transition_payload
    assert isinstance(payload, dataset.TrajectoryReplayPayload)
    torch.testing.assert_close(payload.decisions[0].observation["state"], torch.tensor([3.0, 0.0]))
    assert payload.decisions[0].observation_reference["observation_ref"]["kind"] == "policy_inference"
    assert payload.decisions[0].transition_record.valid_action_mask.sum().item() == 28
    assert payload.decisions[0].network_action_shape == (50, 32)
    assert payload.decisions[0].maximum_executed_action_shape == (3, 14)
    assert result.loaded_step_observations is not None
    assert len(result.loaded_step_observations) == 64
    assert result.loaded_boundary_observations is not None
    assert len(result.loaded_boundary_observations) == 32


def test_collection_opened_protocol_and_round_shape_are_strictly_locked(
    tmp_path: Path,
    complete_round: tuple[schema.RolloutEpisode, ...],
) -> None:
    base = complete_round[0]
    records = _collection_records(base, 0)

    missing_header = tmp_path / "missing-header.jsonl"
    missing_header.write_text("".join(json.dumps(record) + "\n" for record in records))
    with pytest.raises(ValueError, match="exactly one collection_opened"):
        dataset.load_collection_episodes(missing_header)

    bad_protocol = _collection_header(base)
    bad_protocol["tailrl_protocol"]["preprocessing_version"] = "wrong-preprocessing"
    protocol_path = tmp_path / "bad-protocol.jsonl"
    protocol_path.write_text("".join(json.dumps(record) + "\n" for record in [bad_protocol, *records]))
    with pytest.raises(ValueError, match="protocol lock"):
        dataset.load_collection_episodes(protocol_path)

    bad_layout = _collection_header(base)
    bad_layout["tailrl_protocol"]["tailrl_max_executed_action_horizon"] = 4
    bad_layout["action_layout"]["tailrl_max_executed_action_horizon"] = 4
    layout_records = _collection_records(base, 0)
    layout_decision = next(record for record in layout_records if record["record_type"] == "policy_decision")
    layout_decision["action_layout"]["tailrl_max_executed_action_horizon"] = 4
    layout_path = tmp_path / "bad-layout.jsonl"
    layout_path.write_text("".join(json.dumps(record) + "\n" for record in [bad_layout, *layout_records]))
    with pytest.raises(ValueError, match="maximum_executed_action_shape.*collection_opened"):
        dataset.load_collection_episodes(layout_path)

    full_records = []
    for index, episode in enumerate(complete_round):
        full_records.extend(_collection_records(episode, index % 8))
    bad_shape = _collection_header(base)
    bad_shape["group_size"] = 7
    shape_path = tmp_path / "bad-shape.jsonl"
    shape_path.write_text("".join(json.dumps(record) + "\n" for record in [bad_shape, *full_records]))
    with pytest.raises(ValueError, match="group_size 7 does not match trainer group_size 8"):
        dataset.load_and_assemble_collection_round(shape_path, observation_ref_loader=lambda *_args, **_kwargs: {})


def test_tailrl_wire_contract_cross_checks_top_level_and_full_trace(
    complete_round: tuple[schema.RolloutEpisode, ...],
) -> None:
    wire = _tailrl_wire(complete_round[0])
    parsed = dataset.parse_persisted_policy_decision(wire)
    assert parsed.decision_id == complete_round[0].flow_sde_traces[0].decision_id
    assert parsed.network_action_shape == (50, 32)

    mismatched = dict(wire)
    mismatched["preprocessing_version"] = "wrong"
    with pytest.raises(ValueError, match="disagrees"):
        dataset.parse_persisted_policy_decision(mismatched)

    final_action_only = dict(wire)
    final_action_only["flow_sde_trace"] = {
        **wire["flow_sde_trace"],
        "backend_record": {"chain_states": [[1.0, 2.0]]},
    }
    with pytest.raises(ValueError, match="probability-bearing fields"):
        dataset.parse_persisted_policy_decision(final_action_only)


def test_collection_missing_decision_or_observation_sidecar_reference_fails(
    tmp_path: Path, complete_round: tuple[schema.RolloutEpisode, ...]
) -> None:
    records = _collection_records(complete_round[0], 0)
    no_decision = [record for record in records if record["record_type"] != "policy_decision"]
    path = tmp_path / "missing-decision.jsonl"
    _write_direct_collection(path, no_decision, complete_round[0])
    with pytest.raises(ValueError, match="missing full policy_decision"):
        dataset.load_collection_episodes(path)

    no_observation = _collection_records(complete_round[0], 0)
    control = next(record for record in no_observation if record["record_type"] == "control_step")
    control.pop("observation_ref")
    path = tmp_path / "missing-observation-ref.jsonl"
    _write_direct_collection(path, no_observation, complete_round[0])
    with pytest.raises(FileNotFoundError, match="observation sidecar reference"):
        dataset.load_collection_episodes(path)

    no_boundary = _collection_records(complete_round[0], 0)
    ended = next(record for record in no_boundary if record["record_type"] == "attempt_ended")
    ended.pop("autonomous_boundary_observation_ref")
    path = tmp_path / "missing-boundary-ref.jsonl"
    _write_direct_collection(path, no_boundary, complete_round[0])
    with pytest.raises(ValueError, match="autonomous boundary.*reference"):
        dataset.load_collection_episodes(path)

    wrong_annotation = _collection_records(complete_round[0], 0)
    annotation = next(record for record in wrong_annotation if record["record_type"] == "terminal_annotation")
    annotation["annotation"]["autonomous_boundary_observation_ref"] = _fake_observation_ref(
        kind=f"autonomous_boundary_{complete_round[0].episode_id}",
        inference_index=9,
        key="later-live-frame",
    )
    path = tmp_path / "changed-boundary-ref.jsonl"
    _write_direct_collection(path, wrong_annotation, complete_round[0])
    with pytest.raises(ValueError, match="does not reference the frozen autonomous boundary"):
        dataset.load_collection_episodes(path)


@pytest.mark.parametrize("case", ["active", "aborted", "duplicate"])
def test_collection_requires_one_successful_physical_terminal(
    tmp_path: Path,
    complete_round: tuple[schema.RolloutEpisode, ...],
    case: str,
) -> None:
    records = _collection_records(complete_round[0], 0)
    ended_index = next(index for index, record in enumerate(records) if record["record_type"] == "attempt_ended")
    if case == "active":
        records.pop(ended_index)
        match = "exactly one physical terminal"
    elif case == "aborted":
        records[ended_index]["record_type"] = "attempt_aborted"
        match = "was aborted"
    else:
        records.insert(ended_index + 1, dict(records[ended_index]))
        match = "exactly one physical terminal"
    path = tmp_path / f"{case}.jsonl"
    _write_direct_collection(path, records, complete_round[0])

    with pytest.raises(ValueError, match=match):
        dataset.load_collection_episodes(path)


def test_every_policy_control_step_must_reference_its_decision_artifact(
    tmp_path: Path,
    complete_round: tuple[schema.RolloutEpisode, ...],
) -> None:
    records = _collection_records(complete_round[0], 0)
    controls = [record for record in records if record["record_type"] == "control_step"]
    controls[1]["observation_ref"] = _fake_observation_ref(
        kind="policy_inference",
        inference_index=99,
        key="unrelated-valid-policy-artifact",
    )
    path = tmp_path / "changed-policy-ref.jsonl"
    _write_direct_collection(path, records, complete_round[0])

    with pytest.raises(ValueError, match="observation_ref does not match policy_decision"):
        dataset.load_collection_episodes(path)


def test_collection_observation_loader_missing_sidecar_has_decision_context(
    tmp_path: Path, complete_round: tuple[schema.RolloutEpisode, ...]
) -> None:
    records = []
    for index, episode in enumerate(complete_round):
        records.extend(_collection_records(episode, index % 8))
    path = tmp_path / "collection.jsonl"
    _write_direct_collection(path, records, complete_round[0])

    def missing(_reference, *, expected_identity):
        del expected_identity
        raise FileNotFoundError("manifest entry absent")

    with pytest.raises(FileNotFoundError, match="episode-0-0.*step 0.*observation sidecar"):
        dataset.load_and_assemble_collection_round(path, observation_ref_loader=missing)


def test_collection_rejects_duplicate_episode_member_index(
    tmp_path: Path, complete_round: tuple[schema.RolloutEpisode, ...]
) -> None:
    records = []
    for index, episode in enumerate(complete_round):
        member = index % 8
        if index == 1:
            member = 0
        records.extend(_collection_records(episode, member))
    path = tmp_path / "duplicate-member.jsonl"
    _write_direct_collection(path, records, complete_round[0])

    episodes = dataset.load_collection_episodes(path)
    with pytest.raises(ValueError, match="collection member indices"):
        dataset.validate_rollout_round(episodes)


def test_collection_preserves_and_loads_human_correction_observation_reference(
    tmp_path: Path, complete_round: tuple[schema.RolloutEpisode, ...]
) -> None:
    base = complete_round[0]
    records = _collection_records_with_v4_transition(base, 0)
    identity = _identity(base, 0)
    review = {
        "record_type": "correction_reviewed",
        **identity,
        "intervention": {
            "intervention_id": "intervention-0",
            "correction_valid": True,
            "exclusion_reason": None,
        },
    }
    ended_index = next(index for index, record in enumerate(records) if record["record_type"] == "attempt_ended")
    records.insert(ended_index, review)
    human = next(
        record for record in records if record.get("record_type") == "control_step" and record.get("source") == "human"
    )
    human_ref = human["observation_ref"]
    annotation = next(record for record in records if record["record_type"] == "terminal_annotation")
    annotation["annotation"]["reward"] = 0.4
    path = tmp_path / "human.jsonl"
    _write_direct_collection(path, records, base)

    episodes = dataset.load_collection_episodes(path)
    refs = {}
    for record in records:
        if record["record_type"] == "policy_decision":
            refs[record["observation_ref"]["npz_path"]] = {"kind": "policy-inference"}
        elif record["record_type"] == "control_step":
            refs[record["observation_ref"]["npz_path"]] = {"kind": record["source"]}

    def load_reference(reference, *, expected_identity):
        assert expected_identity == _identity(base, 0)
        return refs[reference["npz_path"]]

    loaded = dataset.load_collection_observations(
        episodes,
        observation_ref_loader=load_reference,
    )

    episode = episodes[0]
    human_step = episode.steps[-1]
    transition_step = episode.steps[-2]
    assert human_step.control_source is schema.ControlSource.HUMAN
    assert human_step.observation == {"observation_ref": human_ref}
    assert human_step.correction_valid is True
    assert loaded[(episode.episode_id, human_step.step_index)] == {"kind": "human"}
    assert transition_step.control_source is schema.ControlSource.TRANSITION
    assert transition_step.intervention_id == "intervention-0"
    assert transition_step.correction_valid is False
    assert episode.score.r_autonomous == pytest.approx(0.4)
    assert episode.score.assisted_success is True


@pytest.mark.parametrize("case", ["missing_valid", "unknown"])
def test_collection_correction_reviews_fail_closed(
    tmp_path: Path,
    complete_round: tuple[schema.RolloutEpisode, ...],
    case: str,
) -> None:
    base = complete_round[0]
    records = _collection_records_with_pending_human(base, 0)
    identity = _identity(base, 0)
    intervention: dict[str, object] = {
        "intervention_id": "intervention-0",
        "correction_valid": True,
        "exclusion_reason": None,
    }
    match = "missing correction_valid"
    if case == "missing_valid":
        intervention.pop("correction_valid")
    elif case == "unknown":
        intervention["intervention_id"] = "unknown-intervention"
        match = "unknown HUMAN intervention_id"
    records.append(
        {
            "record_type": "correction_reviewed",
            **identity,
            "intervention": intervention,
        }
    )
    path = tmp_path / f"correction-{case}.jsonl"
    _write_direct_collection(path, records, base)

    with pytest.raises(ValueError, match=match):
        dataset.load_collection_episodes(path)


@pytest.mark.parametrize(
    ("snapshot", "final_review"),
    [
        ((True, None), (False, "unsafe_motion")),
        ((False, "initial_reject"), (True, None)),
    ],
)
def test_collection_correction_review_replacement_is_append_only_and_last_wins(
    tmp_path: Path,
    complete_round: tuple[schema.RolloutEpisode, ...],
    snapshot: tuple[bool, str | None],
    final_review: tuple[bool, str | None],
) -> None:
    snapshot_valid, snapshot_reason = snapshot
    final_valid, final_reason = final_review
    base = complete_round[0]
    records = _collection_records_with_pending_human(base, 0)
    identity = _identity(base, 0)
    human_index = next(
        index
        for index, record in enumerate(records)
        if record["record_type"] == "control_step" and record["source"] == "human"
    )
    human = records[human_index]
    human["correction_valid"] = snapshot_valid
    human["correction_exclusion_reason"] = snapshot_reason
    records.insert(
        human_index,
        {
            "record_type": "correction_reviewed",
            **identity,
            "review_revision": 1,
            "replaces_review_revision": None,
            "replacement": False,
            "intervention": {
                "intervention_id": "intervention-0",
                "correction_valid": snapshot_valid,
                "exclusion_reason": snapshot_reason,
            },
        },
    )
    records.append(
        {
            "record_type": "correction_reviewed",
            **identity,
            "review_revision": 2,
            "replaces_review_revision": 1,
            "replacement": True,
            "intervention": {
                "intervention_id": "intervention-0",
                "correction_valid": final_valid,
                "exclusion_reason": final_reason,
            },
        }
    )
    path = tmp_path / "correction-replaced.jsonl"
    _write_direct_collection(path, records, base)

    episode = dataset.load_collection_episodes(path)[0]
    human_step = next(step for step in episode.steps if step.control_source is schema.ControlSource.HUMAN)
    assert human_step.correction_valid is final_valid
    assert human_step.correction_exclusion_reason == final_reason


def test_human_observation_reference_must_match_raw_command_id(
    tmp_path: Path,
    complete_round: tuple[schema.RolloutEpisode, ...],
) -> None:
    records = _collection_records_with_pending_human(complete_round[0], 0)
    human = next(
        record for record in records if record["record_type"] == "control_step" and record["source"] == "human"
    )
    human["observation_ref"]["inference_index"] = 7
    path = tmp_path / "human-index.jsonl"
    _write_direct_collection(path, records, complete_round[0])

    with pytest.raises(ValueError, match="inference_index 7 does not match command_id 2"):
        dataset.load_collection_episodes(path)


def test_v4_transition_only_episode_is_auditable_but_excluded_from_training_sources(
    tmp_path: Path,
    complete_round: tuple[schema.RolloutEpisode, ...],
) -> None:
    base = complete_round[0]
    records = _collection_records_with_v4_transition(base, 0, include_human=False)
    path = tmp_path / "transition-only.jsonl"
    _write_direct_collection(path, records, base)

    episode = dataset.load_collection_episodes(path)[0]

    assert [step.control_source for step in episode.steps] == [
        schema.ControlSource.POLICY,
        schema.ControlSource.POLICY,
        schema.ControlSource.TRANSITION,
        schema.ControlSource.TRANSITION,
    ]
    assert episode.autonomous_boundary.command_step_index == 2
    assert episode.steps[2].command_id == "5"
    assert episode.steps[2].correction_valid is False
    assert episode.steps[2].correction_exclusion_reason == "transition_control"
    trajectory = dataset.assemble_on_policy_trajectory(episode)
    replay = trajectory.transition_payload
    assert isinstance(replay, dataset.TrajectoryReplayPayload)
    assert [step.command_id for step in replay.decisions[0].policy_steps] == [
        base.steps[0].command_id,
        base.steps[1].command_id,
    ]
    correction_corpus = corrections.extract_correction_segments((episode,))
    assert correction_corpus.segments == ()
    assert correction_corpus.audit.excluded_steps == {"source_policy": 2, "source_transition": 2}


def test_v4_immediate_end_with_hardware_audits_and_no_30hz_step_is_trainable(
    tmp_path: Path,
    complete_round: tuple[schema.RolloutEpisode, ...],
) -> None:
    base = complete_round[0]
    records = _collection_records_with_v4_transition(
        base,
        0,
        include_human=False,
        transition_samples=0,
        terminal_seal=True,
    )
    path = tmp_path / "transition-immediate-end.jsonl"
    _write_direct_collection(path, records, base)

    episode = dataset.load_collection_episodes(path)[0]

    assert [step.control_source for step in episode.steps] == [
        schema.ControlSource.POLICY,
        schema.ControlSource.POLICY,
    ]
    assert episode.autonomous_boundary.reason is schema.TerminationReason.FIRST_INTERVENTION
    assert episode.autonomous_boundary.command_step_index is None
    assert episode.metadata["autonomous_boundary_hardware_command_id"] == "transition:1:1:1"
    trajectory = dataset.assemble_on_policy_trajectory(episode)
    assert len(trajectory.transition_payload.decisions[0].policy_steps) == 2


def test_v4_zero_write_terminal_seal_is_not_an_intervention(
    tmp_path: Path,
    complete_round: tuple[schema.RolloutEpisode, ...],
) -> None:
    base = complete_round[0]
    records = _collection_records_with_zero_write_transition_seal(base, 0)
    path = tmp_path / "transition-zero-write.jsonl"
    _write_direct_collection(path, records, base)

    episode = dataset.load_collection_episodes(path)[0]

    assert episode.autonomous_boundary.reason is schema.TerminationReason.TIMEOUT
    assert all(step.ever_intervened is False for step in episode.steps)
    assert episode.autonomous_boundary.intervention_id is None
    assert dataset.assemble_on_policy_trajectory(episode).trajectory_id == base.episode_id


def test_v4_uncommitted_transition_audit_requires_terminal_seal(
    tmp_path: Path,
    complete_round: tuple[schema.RolloutEpisode, ...],
) -> None:
    records = _collection_records_with_v4_transition(
        complete_round[0],
        0,
        include_human=False,
        transition_samples=0,
        terminal_seal=True,
    )
    records = [record for record in records if record["record_type"] != "transition_audit_sealed"]
    path = tmp_path / "transition-tail-unsealed.jsonl"
    _write_direct_collection(path, records, complete_round[0])

    with pytest.raises(ValueError, match="neither a HUMAN commit watermark nor a terminal"):
        dataset.load_collection_episodes(path)


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("missing_sequence", "globally contiguous"),
        ("watermark", "watermark does not match"),
        ("training_eligible", "identity/training fields disagree"),
        ("ack_timestamp", "latest driver ACK"),
        ("first_transition", "first_transition_command"),
        ("boundary_hardware_id", "boundary disagrees with the first TRANSITION audit"),
        ("observation_kind", "observation artifact kind"),
        ("observation_index", "does not match command_id 5"),
        ("sample_hardware_id", "does not reference a durable"),
    ],
)
def test_v4_transition_contract_fails_closed(
    tmp_path: Path,
    complete_round: tuple[schema.RolloutEpisode, ...],
    case: str,
    match: str,
) -> None:
    records = _collection_records_with_v4_transition(complete_round[0], 0)
    audits = [record for record in records if record["record_type"] == "transition_hardware_command"]
    transition_steps = [
        record for record in records if record["record_type"] == "control_step" and record["source"] == "transition"
    ]
    if case == "missing_sequence":
        audits[1]["transition_sequence"] = 3
    elif case == "watermark":
        effective = next(record for record in records if record["record_type"] == "control_effective")
        effective["transition_watermark"] = 1
    elif case == "training_eligible":
        audits[0]["action_conversion"]["training_eligible"] = True
    elif case == "ack_timestamp":
        audits[0]["command_timestamp"] = 1.24
    elif case == "first_transition":
        sealed = next(record for record in records if record["record_type"] == "autonomous_boundary_sealed")
        sealed["first_transition_command"]["command_id"] = "transition:1:1:999"
    elif case == "boundary_hardware_id":
        for record in records:
            boundary = record.get("boundary", record.get("autonomous_boundary"))
            if isinstance(boundary, dict):
                boundary["hardware_command_id"] = "transition:1:1:999"
    elif case == "observation_kind":
        transition_steps[0]["observation_ref"]["kind"] = f"human_control_{complete_round[0].episode_id}"
    elif case == "observation_index":
        transition_steps[0]["observation_ref"]["inference_index"] = 99
    elif case == "sample_hardware_id":
        transition_steps[0]["action_conversion"]["transition_command_id"] = "transition:1:1:999"
    else:  # pragma: no cover - parameter list invariant
        raise AssertionError(case)
    path = tmp_path / f"bad-transition-{case}.jsonl"
    _write_direct_collection(path, records, complete_round[0])

    with pytest.raises(ValueError, match=match):
        dataset.load_collection_episodes(path)


def test_default_observation_loader_verifies_npz_manifest_and_hash(
    tmp_path: Path, complete_round: tuple[schema.RolloutEpisode, ...]
) -> None:
    base = complete_round[0]
    store = observation_codec.LosslessObservationStore(tmp_path / "observations")
    reference = store.write(
        {"image": np.full((2, 2, 3), 7, dtype=np.uint8), "state": np.array([7])},
        kind="policy_inference",
        inference_index=17,
        identity=_identity(base, 0),
    )
    steps = tuple(replace(step, observation={"observation_ref": reference.to_dict()}) for step in base.steps)
    episode = replace(base, steps=steps, metadata={"collection_group_member_index": 0})

    loaded = dataset.load_collection_observations((episode,))

    assert loaded[(episode.episode_id, 0)]["image"].shape == (2, 2, 3)
    np.testing.assert_array_equal(loaded[(episode.episode_id, 1)]["state"], np.array([7]))

    manifest = Path(steps[0].observation["observation_ref"]["manifest_path"])
    manifest.write_text(manifest.read_text() + "corrupt")
    with pytest.raises(ValueError, match="invalid observation sidecar.*sha256 mismatch"):
        dataset.load_collection_observations((episode,))


def test_valid_observation_artifact_from_another_episode_is_rejected(
    tmp_path: Path,
    complete_round: tuple[schema.RolloutEpisode, ...],
) -> None:
    base = complete_round[0]
    wrong_identity = {**_identity(base, 0), "episode_id": "different-episode"}
    store = observation_codec.LosslessObservationStore(tmp_path / "observations")
    reference = store.write(
        {"state": np.array([3.0], dtype=np.float32)},
        kind="policy_inference",
        inference_index=4,
        identity=wrong_identity,
    )
    steps = tuple(replace(step, observation={"observation_ref": reference.to_dict()}) for step in base.steps)
    episode = replace(base, steps=steps, metadata={"collection_group_member_index": 0})

    with pytest.raises(ValueError, match="manifest identity differs from expected log identity"):
        dataset.load_collection_observations((episode,))
