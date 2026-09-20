"""TailRL training utilities for the PyTorch pi0.5 path."""

from openpi.training.tailrl.advantages import GroupAdvantageStats
from openpi.training.tailrl.advantages import TailAdvantageResult
from openpi.training.tailrl.advantages import compute_grouped_tail_advantages
from openpi.training.tailrl.advantages import compute_tail_advantage
from openpi.training.tailrl.reward import RewardMode
from openpi.training.tailrl.reward import StagedProgress
from openpi.training.tailrl.reward import StagedTerminalState
from openpi.training.tailrl.reward import TerminalEvaluation
from openpi.training.tailrl.reward import TerminalRewardEmitter
from openpi.training.tailrl.reward import annotate_autonomous_boundary
from openpi.training.tailrl.reward import classify_staged_progress
from openpi.training.tailrl.reward import evaluate_terminal_state
from openpi.training.tailrl.schema import AnnotationStatus
from openpi.training.tailrl.schema import AutonomousBoundary
from openpi.training.tailrl.schema import ControlSource
from openpi.training.tailrl.schema import EpisodeScore
from openpi.training.tailrl.schema import FlowSDETrace
from openpi.training.tailrl.schema import FlowSDETransition
from openpi.training.tailrl.schema import RolloutEpisode
from openpi.training.tailrl.schema import RolloutEvent
from openpi.training.tailrl.schema import RolloutEventType
from openpi.training.tailrl.schema import RolloutGroupKey
from openpi.training.tailrl.schema import RolloutStep
from openpi.training.tailrl.schema import TerminationReason
from openpi.training.tailrl.schema import ValidatedRolloutGroup
from openpi.training.tailrl.schema import validate_rollout_group

__all__ = [
    "AnnotationStatus",
    "AutonomousBoundary",
    "ControlSource",
    "EpisodeScore",
    "FlowSDETrace",
    "FlowSDETransition",
    "GroupAdvantageStats",
    "RewardMode",
    "RolloutEpisode",
    "RolloutEvent",
    "RolloutEventType",
    "RolloutGroupKey",
    "RolloutStep",
    "StagedProgress",
    "StagedTerminalState",
    "TailAdvantageResult",
    "TerminalEvaluation",
    "TerminalRewardEmitter",
    "TerminationReason",
    "ValidatedRolloutGroup",
    "annotate_autonomous_boundary",
    "classify_staged_progress",
    "compute_grouped_tail_advantages",
    "compute_tail_advantage",
    "evaluate_terminal_state",
    "validate_rollout_group",
]
