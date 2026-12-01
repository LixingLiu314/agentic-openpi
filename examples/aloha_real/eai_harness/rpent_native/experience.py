"""Persistent, scoped feedback for reasoning combinations; no model-weight updates."""

import hashlib
from contextlib import contextmanager
from itertools import combinations
import json
from pathlib import Path
import sqlite3
import tempfile
import threading

MODES = ("subtask", "traj", "subgoal")
SEMANTIC_FAILURES = {
    "grasp_miss",
    "placement_error",
    "no_progress",
    "wrong_target",
    "other_semantic",
}
SCHEMA = 1


class ReasoningExperience:
    """Store immutable attempt evidence and derive advisory, not causal, priors."""

    def __init__(self, root, mode="learn"):
        if mode not in ("learn", "frozen", "off"):
            raise ValueError("Experience mode must be learn, frozen or off")
        self.root, self.mode = Path(root), mode
        self.path = self.root / "_internal/eai_reasoning.sqlite"
        self.lock = threading.RLock()
        self.db = None
        if mode == "off":
            return
        if mode == "frozen":
            if not self.path.is_file():
                raise ValueError("Frozen experience requires an existing EAI experience database")
            source = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)
            self.db = sqlite3.connect(":memory:", check_same_thread=False)
            try:
                source.backup(self.db)
            finally:
                source.close()
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(self.path, timeout=15, check_same_thread=False)
            if self.db.execute("PRAGMA user_version").fetchone()[0] not in (0, SCHEMA):
                self.db.close()
                raise ValueError("Unsupported EAI experience schema")
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS reasoning_attempts(
                    seq INTEGER PRIMARY KEY, attempt_id TEXT NOT NULL, scope TEXT NOT NULL,
                    letter TEXT NOT NULL, modes TEXT NOT NULL, status TEXT NOT NULL,
                    eligible INTEGER NOT NULL, exclusion TEXT NOT NULL, record TEXT NOT NULL,
                    UNIQUE(scope,attempt_id)
                );
                CREATE INDEX IF NOT EXISTS reasoning_scope_letter ON reasoning_attempts(scope,letter);
                PRAGMA user_version=1;
            """)
        self.db.row_factory = sqlite3.Row
        if self.db.execute("PRAGMA user_version").fetchone()[0] != SCHEMA:
            raise ValueError("Unsupported EAI experience schema")

    @staticmethod
    def scope(payload):
        for key in ("task", "execution_mode", "model_profile"):
            if not isinstance(payload.get(key), str) or not payload[key]:
                raise ValueError(
                    "Update both RPent planner and model bridge: missing experience scope"
                )
        return {key: payload[key] for key in ("task", "execution_mode", "model_profile")}

    @staticmethod
    def _key(scope):
        return json.dumps(scope, sort_keys=True, separators=(",", ":"))

    @staticmethod
    def _qualify(record):
        if record.get("label_source") != "main_agent_visual":
            return False, "unrecognized_label_source"
        if record.get("status") not in ("succeeded", "failed"):
            return False, record.get("status", "unknown")
        if not record.get("frame_id") or not str(record.get("evidence", "")).strip():
            return False, "missing_visual_evidence"
        if type(record.get("completed_chunks")) is not int or record["completed_chunks"] < 1:
            return False, "no_completed_execution"
        if record["status"] == "succeeded" and record.get("confirmed") is not True:
            return False, "unconfirmed_success"
        if record["status"] == "failed" and record.get("failure_kind") not in SEMANTIC_FAILURES:
            return False, "non_semantic_or_unknown_failure"
        return True, ""

    def ingest(self, scope, records):
        """Deduplicate closed attempts; hardware/unknown/no-execution rows get no credit."""
        if self.mode != "learn":
            return 0
        inserted = 0
        with self.lock, self.db:
            for original in records:
                if (
                    original.get("task") != scope["task"]
                    or original.get("execution_mode") != scope["execution_mode"]
                ):
                    raise ValueError("Attempt evidence does not match its task/execution scope")
                selected = original.get("modes")
                if (
                    original.get("letter") not in ("E", "A", "I")
                    or not isinstance(selected, list)
                    or not selected
                    or len(set(selected)) != len(selected)
                    or any(mode not in MODES for mode in selected)
                    or not original.get("attempt_id")
                    or original.get("status")
                    not in ("succeeded", "failed", "abandoned", "interrupted", "timeout")
                ):
                    raise ValueError("Malformed reasoning attempt evidence")
                record = dict(original)
                record["modes"] = [mode for mode in MODES if mode in selected]
                record["evidence"] = str(record.get("evidence", ""))[:1600]
                record["selection_reason"] = str(record.get("selection_reason", ""))[:1000]
                eligible, exclusion = self._qualify(record)
                serialized = json.dumps(record, sort_keys=True, allow_nan=False)
                previous = self.db.execute(
                    "SELECT record FROM reasoning_attempts WHERE scope=? AND attempt_id=?",
                    (self._key(scope), record["attempt_id"]),
                ).fetchone()
                if previous is not None and previous["record"] != serialized:
                    raise ValueError("Conflicting evidence for an already recorded attempt")
                cursor = self.db.execute(
                    "INSERT OR IGNORE INTO reasoning_attempts(attempt_id,scope,letter,modes,status,eligible,exclusion,record) VALUES (?,?,?,?,?,?,?,?)",
                    (
                        record["attempt_id"],
                        self._key(scope),
                        record["letter"],
                        json.dumps(record["modes"]),
                        record["status"],
                        int(eligible),
                        exclusion,
                        serialized,
                    ),
                )
                inserted += cursor.rowcount
        if inserted:
            self._publish()
        return inserted

    @contextmanager
    def _read_snapshot(self):
        # Keep the counts, examples and version consistent even with another writer.
        with self.lock:
            if self.db is None:
                yield
                return
            self.db.execute("BEGIN")
            try:
                yield
            finally:
                self.db.rollback()

    def report(self, scope):
        """Return all seven combinations and bounded evidence, scoped to current models."""
        with self._read_snapshot():
            rows = (
                []
                if self.db is None
                else self.db.execute(
                    "SELECT letter,modes,status,eligible,exclusion,COUNT(*) AS n FROM reasoning_attempts WHERE scope=? GROUP BY letter,modes,status,eligible,exclusion",
                    (self._key(scope),),
                ).fetchall()
            )
            sequence = (
                0
                if self.db is None
                else self.db.execute(
                    "SELECT COALESCE(MAX(seq),0) FROM reasoning_attempts WHERE scope=?",
                    (self._key(scope),),
                ).fetchone()[0]
            )
            letters = {}
            for letter in "EAI":
                choices = []
                for n in (1, 2, 3):
                    for subset in combinations(MODES, n):
                        matching = [
                            row
                            for row in rows
                            if row["letter"] == letter and json.loads(row["modes"]) == list(subset)
                        ]
                        successes = sum(
                            row["n"]
                            for row in matching
                            if row["eligible"] and row["status"] == "succeeded"
                        )
                        failures = sum(
                            row["n"]
                            for row in matching
                            if row["eligible"] and row["status"] == "failed"
                        )
                        choices.append(
                            dict(
                                modes=list(subset),
                                successes=successes,
                                failures=failures,
                                eligible_attempts=successes + failures,
                                excluded_attempts=sum(
                                    row["n"] for row in matching if not row["eligible"]
                                ),
                                posterior_mean=round(
                                    (successes + 1) / (successes + failures + 2), 4
                                ),
                            )
                        )
                evidence = (
                    []
                    if self.db is None
                    else [
                        dict(
                            json.loads(row["record"]),
                            eligible=bool(row["eligible"]),
                            exclusion=row["exclusion"],
                        )
                        for row in self.db.execute(
                            "SELECT record,eligible,exclusion FROM reasoning_attempts WHERE scope=? AND letter=? ORDER BY seq DESC LIMIT 3",
                            (self._key(scope), letter),
                        )
                    ]
                )
                for item in evidence:
                    item["evidence"] = item.get("evidence", "")[:300]
                    item["selection_reason"] = item.get("selection_reason", "")[:120]
                    item.pop("task", None)  # Already supplied once in the report scope.
                letters[letter] = dict(combinations=choices, recent_evidence=evidence)
            version = hashlib.sha256(
                json.dumps(
                    dict(scope=scope, sequence=sequence, mode=self.mode), sort_keys=True
                ).encode()
            ).hexdigest()[:20]
            return dict(
                schema=SCHEMA,
                mode=self.mode,
                scope=scope,
                version=version,
                letters=letters,
                label_quality="Main-agent visual assessments; not independent ground-truth task SR",
                interpretation="Beta(1,1) advisory prior for the tried combination only; small samples and context differences do not establish causality. Untried combinations are unknown.",
            )

    def _publish(self):
        """Publish a derived RPent-readable note; the private SQLite store is authoritative."""
        with self.lock:
            rows = self.db.execute(
                "SELECT scope,letter,modes,status,eligible,exclusion,COUNT(*) AS n FROM reasoning_attempts GROUP BY scope,letter,modes,status,eligible,exclusion ORDER BY scope,letter,modes,status"
            ).fetchall()
            content = "# EAI reasoning experience\n\nManaged summary of main-agent-assessed attempts, not verified robot success rates.\nThe private SQLite store is authoritative; scopes separate task, execution mode and model profile.\n\n```json\n"
            content += (
                json.dumps([dict(row) for row in rows], ensure_ascii=False, indent=2) + "\n```\n"
            )
            target = self.root / "global/eai_reasoning_experience.md"
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=target.parent, delete=False
            ) as stream:
                stream.write(content)
                temporary = Path(stream.name)
            temporary.replace(target)

    def close(self):
        with self.lock:
            if self.db is not None:
                self.db.close()
                self.db = None
