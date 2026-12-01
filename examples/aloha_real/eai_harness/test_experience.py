"""Persistent feedback, eligibility, isolation and controlled comparison semantics."""

import json
import sqlite3

import pytest

from .rpent_native.experience import ReasoningExperience


SCOPE = dict(
    task='Construct the letters "EAI" using sticks',
    execution_mode="shadow",
    model_profile="profile-1",
)


def record(identifier="attempt-1", **changes):
    return dict(
        dict(
            attempt_id=identifier,
            run_id="run-1",
            task=SCOPE["task"],
            letter="E",
            modes=["traj", "subgoal"],
            status="succeeded",
            evidence="E remains arranged and released on the confirmation image",
            execution_mode="shadow",
            completed_chunks=4,
            frame_id="frame-7",
            confirmed=True,
            failure_kind="unknown",
            label_source="main_agent_visual",
            selection_reason="Current scene and prior attempts",
        ),
        **changes,
    )


def choice(report, modes=("traj", "subgoal"), letter="E"):
    return next(
        item for item in report["letters"][letter]["combinations"] if item["modes"] == list(modes)
    )


def test_restart_deduplicates_and_credits_only_the_executed_combination(tmp_path):
    store = ReasoningExperience(tmp_path)
    before = store.report(SCOPE)["version"]
    assert store.ingest(SCOPE, [record()]) == 1
    store.close()
    store = ReasoningExperience(tmp_path)
    try:
        assert store.ingest(SCOPE, [record()]) == 0
        report = store.report(SCOPE)
        assert report["version"] != before
        assert choice(report)["successes"] == 1
        assert choice(report)["posterior_mean"] == 0.6667
        assert choice(report, ["traj"])["eligible_attempts"] == 0
        assert choice(report, ["subgoal"])["eligible_attempts"] == 0
        assert choice(report, letter="A")["eligible_attempts"] == 0
        assert (tmp_path / "global/eai_reasoning_experience.md").is_file()
        with pytest.raises(ValueError, match="Conflicting"):
            store.ingest(SCOPE, [record(evidence="Rewritten outcome")])
        assert choice(store.report(SCOPE))["successes"] == 1
    finally:
        store.close()


@pytest.mark.parametrize(
    "changes,eligible",
    [
        ({}, True),
        (dict(status="failed", failure_kind="no_progress", confirmed=False), True),
        (dict(status="failed", failure_kind="grasp_miss"), True),
        (dict(status="failed", failure_kind="placement_error"), True),
        (dict(status="failed", failure_kind="wrong_target"), True),
        (dict(status="failed", failure_kind="other_semantic"), True),
        (dict(status="failed", failure_kind="unknown"), False),
        (dict(status="failed", failure_kind="transport"), False),
        (dict(status="failed", failure_kind="sensor"), False),
        (dict(status="failed", failure_kind="condition_conflict"), False),
        (dict(status="timeout", failure_kind="budget"), False),
        (dict(status="interrupted"), False),
        (dict(status="abandoned"), False),
        (dict(completed_chunks=0), False),
        (dict(confirmed=False), False),
        (dict(frame_id=""), False),
        (dict(evidence=""), False),
        (dict(label_source="guessed"), False),
    ],
)
def test_only_executed_and_supported_visual_labels_enter_priors(tmp_path, changes, eligible):
    store = ReasoningExperience(tmp_path)
    try:
        store.ingest(SCOPE, [record(**changes)])
        report = store.report(SCOPE)
        assert choice(report)["eligible_attempts"] == int(eligible)
        assert choice(report)["excluded_attempts"] == int(not eligible)
        assert report["letters"]["E"]["recent_evidence"][0]["eligible"] == eligible
    finally:
        store.close()


@pytest.mark.parametrize(
    "key,value",
    [("execution_mode", "live"), ("model_profile", "profile-2"), ("task", "different task")],
)
def test_task_execution_and_model_scopes_never_mix(tmp_path, key, value):
    store = ReasoningExperience(tmp_path)
    try:
        store.ingest(SCOPE, [record()])
        other = dict(SCOPE, **{key: value})
        assert choice(store.report(other))["eligible_attempts"] == 0
        assert choice(store.report(SCOPE))["successes"] == 1
    finally:
        store.close()


def test_frozen_uses_a_startup_snapshot_and_off_never_reads_or_writes(tmp_path):
    writer = ReasoningExperience(tmp_path)
    writer.ingest(SCOPE, [record()])
    frozen = ReasoningExperience(tmp_path, mode="frozen")
    off = ReasoningExperience(tmp_path, mode="off")
    try:
        version = frozen.report(SCOPE)["version"]
        writer.ingest(SCOPE, [record("attempt-2", status="failed", failure_kind="no_progress")])
        assert frozen.ingest(SCOPE, [record("attempt-3")]) == 0
        assert frozen.report(SCOPE)["version"] == version
        assert choice(frozen.report(SCOPE))["successes"] == 1
        assert choice(frozen.report(SCOPE))["failures"] == 0
        assert off.ingest(SCOPE, [record("attempt-4")]) == 0
        assert choice(off.report(SCOPE))["eligible_attempts"] == 0
        assert choice(writer.report(SCOPE))["eligible_attempts"] == 2
    finally:
        writer.close()
        frozen.close()
        off.close()
    empty = ReasoningExperience(tmp_path / "off-only", mode="off")
    empty.close()
    assert not (tmp_path / "off-only").exists()
    with pytest.raises(ValueError, match="existing"):
        ReasoningExperience(tmp_path / "missing", mode="frozen")


def test_unknown_schema_is_rejected_without_overwriting_it(tmp_path):
    path = tmp_path / "_internal/eai_reasoning.sqlite"
    path.parent.mkdir()
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA user_version=999")
    with pytest.raises(ValueError, match="schema"):
        ReasoningExperience(tmp_path)
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 999


def test_multilingual_evidence_fits_native_tool_text_without_truncating_history(tmp_path):
    store = ReasoningExperience(tmp_path)
    try:
        store.ingest(
            SCOPE,
            [
                record(
                    f"{letter}-{i}",
                    letter=letter,
                    evidence="确认笔画已经释放并保持目标位置" * 100,
                    selection_reason="根据当前场景和以往失败经验选择" * 100,
                )
                for letter in "EAI"
                for i in range(4)
            ],
        )
        report = store.report(SCOPE)
        assert len(json.dumps(report, indent=2, ensure_ascii=True)) < 45000
        assert all(len(entry["recent_evidence"]) == 3 for entry in report["letters"].values())
    finally:
        store.close()
