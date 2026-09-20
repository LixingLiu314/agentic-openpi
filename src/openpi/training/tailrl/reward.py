"""Terminal reward protocols for the initial single-arm insertion task.

Scores describe the state at the frozen autonomous boundary.  They are not a
running maximum and are never replaced by a later human-assisted outcome.
Intermediate control steps receive zero reward; the boundary score is emitted
once with ``gamma=1``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import math

from openpi.training.tailrl.schema import BINARY_V1_SCORING_VERSION
from openpi.training.tailrl.schema import STAGED_TERMINAL_V1_SCORING_VERSION
from openpi.training.tailrl.schema import AnnotationStatus
from openpi.training.tailrl.schema import AutonomousBoundary
from openpi.training.tailrl.schema import EpisodeScore
from openpi.training.tailrl.schema import TerminationReason

STAGED_TERMINAL_V1 = STAGED_TERMINAL_V1_SCORING_VERSION
BINARY_V1 = BINARY_V1_SCORING_VERSION
SUCCESS_HOLD_SECONDS = 1.0


class RewardMode(StrEnum):
    """Supported autonomous terminal reward modes."""

    STAGED_TERMINAL_V1 = STAGED_TERMINAL_V1
    BINARY = "binary"

    @property
    def scoring_version(self) -> str:
        if self is RewardMode.STAGED_TERMINAL_V1:
            return STAGED_TERMINAL_V1
        return BINARY_V1


class StagedProgress(StrEnum):
    """Auditable stage selected from the current boundary state."""

    NO_STABLE_GRASP = "no_stable_grasp"
    LIFTED = "lifted"
    AT_CORRECT_SLOT = "at_correct_slot"
    PARTIALLY_INSERTED = "partially_inserted"
    FULLY_INSERTED = "fully_inserted"
    RELEASED_AND_STABLE = "released_and_stable"


STAGED_TERMINAL_V1_SCORES: dict[StagedProgress, float] = {
    StagedProgress.NO_STABLE_GRASP: 0.0,
    StagedProgress.LIFTED: 0.2,
    StagedProgress.AT_CORRECT_SLOT: 0.4,
    StagedProgress.PARTIALLY_INSERTED: 0.6,
    StagedProgress.FULLY_INSERTED: 0.8,
    StagedProgress.RELEASED_AND_STABLE: 1.0,
}


@dataclass(frozen=True)
class StagedTerminalState:
    """Observable facts at one autonomous terminal boundary.

    ``block_dropped`` overrides grasp/approach facts, but not an object that is
    still validly inserted.  This prevents a stale "once reached the slot"
    flag from retaining progress after the object falls back to the table.
    """

    correct_block: bool
    stably_grasped: bool = False
    lifted: bool = False
    at_correct_slot: bool = False
    partially_inserted: bool = False
    fully_inserted: bool = False
    gripper_released: bool = False
    stable_after_release_seconds: float = 0.0
    block_dropped: bool = False

    def __post_init__(self) -> None:
        boolean_fields = (
            "correct_block",
            "stably_grasped",
            "lifted",
            "at_correct_slot",
            "partially_inserted",
            "fully_inserted",
            "gripper_released",
            "block_dropped",
        )
        for name in boolean_fields:
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be boolean")
        if isinstance(self.stable_after_release_seconds, bool) or not isinstance(
            self.stable_after_release_seconds, int | float
        ):
            raise TypeError("stable_after_release_seconds must be a finite number")
        seconds = float(self.stable_after_release_seconds)
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("stable_after_release_seconds must be finite and non-negative")
        object.__setattr__(self, "stable_after_release_seconds", seconds)

    def to_dict(self) -> dict[str, bool | float]:
        return {
            "correct_block": self.correct_block,
            "stably_grasped": self.stably_grasped,
            "lifted": self.lifted,
            "at_correct_slot": self.at_correct_slot,
            "partially_inserted": self.partially_inserted,
            "fully_inserted": self.fully_inserted,
            "gripper_released": self.gripper_released,
            "stable_after_release_seconds": self.stable_after_release_seconds,
            "block_dropped": self.block_dropped,
        }

    @classmethod
    def from_dict(cls, data: dict[str, bool | float]) -> StagedTerminalState:
        if "correct_block" not in data:
            raise ValueError("StagedTerminalState is missing required field: correct_block")
        return cls(
            correct_block=data["correct_block"],
            stably_grasped=data.get("stably_grasped", False),
            lifted=data.get("lifted", False),
            at_correct_slot=data.get("at_correct_slot", False),
            partially_inserted=data.get("partially_inserted", False),
            fully_inserted=data.get("fully_inserted", False),
            gripper_released=data.get("gripper_released", False),
            stable_after_release_seconds=data.get("stable_after_release_seconds", 0.0),
            block_dropped=data.get("block_dropped", False),
        )


@dataclass(frozen=True)
class TerminalEvaluation:
    """Pure result of applying a versioned reward protocol."""

    reward: float
    autonomous_success: bool
    progress: StagedProgress
    scoring_version: str

    def to_dict(self) -> dict[str, bool | float | str]:
        return {
            "reward": self.reward,
            "autonomous_success": self.autonomous_success,
            "progress": self.progress.value,
            "scoring_version": self.scoring_version,
        }


def classify_staged_progress(state: StagedTerminalState) -> StagedProgress:
    """Classify current state, never the highest stage reached historically."""

    if not isinstance(state, StagedTerminalState):
        raise TypeError("state must be a StagedTerminalState")
    if not state.correct_block:
        return StagedProgress.NO_STABLE_GRASP

    # A still-inserted block remains valid even if it is no longer grasped.
    if state.fully_inserted:
        if state.gripper_released and state.stable_after_release_seconds >= SUCCESS_HOLD_SECONDS:
            return StagedProgress.RELEASED_AND_STABLE
        return StagedProgress.FULLY_INSERTED
    if state.partially_inserted:
        return StagedProgress.PARTIALLY_INSERTED
    if state.block_dropped:
        return StagedProgress.NO_STABLE_GRASP
    if state.at_correct_slot:
        return StagedProgress.AT_CORRECT_SLOT
    if state.stably_grasped and state.lifted:
        return StagedProgress.LIFTED
    return StagedProgress.NO_STABLE_GRASP


def evaluate_terminal_state(
    state: StagedTerminalState,
    *,
    mode: RewardMode | str = RewardMode.STAGED_TERMINAL_V1,
) -> TerminalEvaluation:
    """Score an autonomous boundary using staged or binary reward."""

    mode = RewardMode(mode)
    progress = classify_staged_progress(state)
    autonomous_success = progress is StagedProgress.RELEASED_AND_STABLE
    reward = STAGED_TERMINAL_V1_SCORES[progress] if mode is RewardMode.STAGED_TERMINAL_V1 else float(autonomous_success)
    return TerminalEvaluation(
        reward=reward,
        autonomous_success=autonomous_success,
        progress=progress,
        scoring_version=mode.scoring_version,
    )


def annotate_autonomous_boundary(
    boundary: AutonomousBoundary,
    state: StagedTerminalState | None,
    *,
    mode: RewardMode | str = RewardMode.STAGED_TERMINAL_V1,
    annotation_timestamp: float | None = None,
    assisted_success: bool = False,
    assisted_score: float | None = None,
) -> EpisodeScore:
    """Create an annotation tied to the frozen autonomous boundary.

    Device/data truncation and missing visual evidence remain pending instead
    of silently becoming a zero-reward task failure.  A later assisted success
    is recorded independently and cannot alter ``R_autonomous``.
    """

    if not isinstance(boundary, AutonomousBoundary):
        raise TypeError("boundary must be an AutonomousBoundary")
    mode = RewardMode(mode)
    if not isinstance(assisted_success, bool):
        raise TypeError("assisted_success must be boolean")
    if boundary.reason in {TerminationReason.DEVICE_TRUNCATION, TerminationReason.DATA_TRUNCATION} or state is None:
        pending = EpisodeScore.pending(mode.scoring_version, assisted_success=assisted_success)
        if assisted_score is not None:
            pending = pending.with_assisted_outcome(success=assisted_success, score=assisted_score)
        return pending

    evaluation = evaluate_terminal_state(state, mode=mode)
    if boundary.reason is TerminationReason.SUCCESS and not evaluation.autonomous_success:
        raise ValueError("success termination does not satisfy release-and-hold success conditions")
    if boundary.reason in {TerminationReason.TASK_FAILURE, TerminationReason.TIMEOUT} and evaluation.autonomous_success:
        raise ValueError("a task failure or timeout cannot be annotated as autonomous success")
    if annotation_timestamp is None:
        annotation_timestamp = boundary.timestamp
    return EpisodeScore(
        annotation_status=AnnotationStatus.ANNOTATED,
        scoring_version=evaluation.scoring_version,
        r_autonomous=evaluation.reward,
        autonomous_success=evaluation.autonomous_success,
        assisted_success=assisted_success,
        score_timestamp=boundary.timestamp,
        annotation_timestamp=annotation_timestamp,
        assisted_score=assisted_score,
    )


@dataclass
class TerminalRewardEmitter:
    """Emit zero on intermediate steps and one terminal reward exactly once."""

    _terminated: bool = False

    @property
    def terminated(self) -> bool:
        return self._terminated

    def emit(self, *, terminal: bool, score: EpisodeScore | None = None) -> float:
        if not isinstance(terminal, bool):
            raise TypeError("terminal must be boolean")
        if self._terminated:
            raise RuntimeError("terminal reward has already been emitted")
        if not terminal:
            if score is not None:
                raise ValueError("score is only valid on the terminal step")
            return 0.0
        if score is None or score.annotation_status is not AnnotationStatus.ANNOTATED:
            raise ValueError("terminal reward requires an annotated autonomous score")
        self._terminated = True
        # EpisodeScore guarantees this is a finite float in [0, 1].
        return score.r_autonomous  # type: ignore[return-value]
