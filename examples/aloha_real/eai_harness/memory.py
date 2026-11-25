"""Durable per-attempt evidence and a versioned library of bounded tool recipes."""

from contextlib import closing
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import time
import numpy as np

from PIL import Image

from .tools import rgb


class Memory:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.root / "experience.sqlite", timeout=15, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, run TEXT, attempt TEXT, ts REAL,
                kind TEXT, data TEXT);
            CREATE TABLE IF NOT EXISTS outcomes(attempt TEXT PRIMARY KEY, run TEXT, task TEXT,
                goal TEXT, mode TEXT, subset TEXT, status TEXT, evidence TEXT, ts REAL);
            CREATE INDEX IF NOT EXISTS events_attempt_kind ON events(attempt, kind, id);
            CREATE INDEX IF NOT EXISTS outcomes_task_mode_time ON outcomes(task, mode, ts);
            CREATE TABLE IF NOT EXISTS skills(id INTEGER PRIMARY KEY, task TEXT, goal TEXT,
                name TEXT, ops TEXT, source TEXT, validation TEXT);
        """)

    def picture(self, image):
        buf = io.BytesIO()
        Image.fromarray(rgb(image)).save(buf, format="PNG")
        blob = buf.getvalue()
        key = hashlib.sha256(blob).hexdigest() + ".png"
        path = self.root / key
        if not path.exists():
            from tempfile import NamedTemporaryFile

            with NamedTemporaryFile(dir=self.root, delete=False) as tmp:
                tmp.write(blob)
            Path(tmp.name).replace(path)
        return key

    def event(self, run, attempt, kind, data):
        with self.db:
            self.db.execute(
                "INSERT INTO events(run,attempt,ts,kind,data) VALUES (?,?,?,?,?)",
                (run, attempt, time.time(), kind, json.dumps(data, allow_nan=False)),
            )

    def outcome(self, run, attempt, task, goal, mode, subset, status, evidence):
        with self.db:
            self.db.execute(
                "INSERT INTO outcomes VALUES (?,?,?,?,?,?,?,?,?)",
                (attempt, run, task, goal, mode, json.dumps(subset), status, evidence, time.time()),
            )

    @staticmethod
    def signature(state, image):
        grey = Image.fromarray(rgb(image)).convert("L").resize((8, 8))
        return {
            "state": np.asarray(state, dtype=float).tolist(),
            "scene": np.asarray(grey, dtype=float).ravel().tolist(),
        }

    def recall(self, task, goal, mode, run, signature=None, *, reader=None):
        db = self.db if reader is None else reader
        rows = db.execute(
            """SELECT o.attempt,o.goal,o.subset,o.status,o.evidence,e.data FROM outcomes o
            LEFT JOIN events e ON e.attempt=o.attempt AND e.kind='start'
            WHERE o.task=? AND o.mode=? AND o.run<>? ORDER BY o.ts DESC LIMIT 128""",
            (task, mode, run),
        )
        ranked = []
        for row in rows:
            item = dict(row)
            initial = json.loads(item.pop("data") or "{}").get("signature")
            distance = 1e9
            if signature and initial:
                scene = np.mean(np.abs(np.asarray(signature["scene"]) - initial["scene"])) / 255
                pose = np.mean(np.abs(np.asarray(signature["state"]) - initial["state"]))
                distance = float(scene + pose)
            ranked.append(((bool(goal and item["goal"] != goal), distance), item))
        ranked.sort(key=lambda pair: pair[0])
        return [item for _, item in ranked[:6]]

    def verifier_memory(self, task, goal, mode, run, signature):
        uri = (self.root / "experience.sqlite").resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=5)) as reader:
            reader.row_factory = sqlite3.Row
            cases = self.recall(task, goal, mode, run, signature, reader=reader)
            for case in cases:
                # Older runs have verdicts without timing; keep their outcome and evidence.
                rows = reader.execute(
                    "SELECT data FROM events WHERE attempt=? AND kind='verify' ORDER BY id DESC LIMIT 3",
                    (case["attempt"],),
                )
                case["checks"] = [json.loads(row[0]) for row in reversed(list(rows))]
            return cases

    def skills(self, task, goal):
        return [
            dict(r)
            for r in self.db.execute(
                """SELECT id,name,ops FROM skills
            WHERE task=? AND goal=? AND validation IS NOT NULL ORDER BY id DESC LIMIT 8""",
                (task, goal),
            )
        ]

    def propose(self, attempt, name, ops):
        src = self.db.execute("SELECT * FROM outcomes WHERE attempt=?", (attempt,)).fetchone()
        if not src or not isinstance(name, str) or not name.strip() or not isinstance(ops, list):
            raise ValueError("A candidate needs a completed source attempt, name and ordered operations")
        if not 1 <= len(ops) <= 3 or any(op not in ("check", "refresh") for op in ops):
            raise ValueError("Skills may only inspect or regenerate the locked subset")
        with self.db:
            row = self.db.execute(
                """INSERT INTO skills(task,goal,name,ops,source)
                VALUES (?,?,?,?,?)""",
                (src["task"], src["goal"], name, json.dumps(ops), attempt),
            )
            return row.lastrowid

    def validate(self, skill_id, validation_attempt):
        # An independent reviewer calls this after checking the referenced real rollout.
        skill = self.db.execute("SELECT * FROM skills WHERE id=?", (skill_id,)).fetchone()
        row = self.db.execute("SELECT * FROM outcomes WHERE attempt=?", (validation_attempt,)).fetchone()
        if not skill or not row:
            raise ValueError("Missing candidate or validation attempt")
        source = self.db.execute("SELECT run FROM outcomes WHERE attempt=?", (skill["source"],)).fetchone()
        used = self.db.execute("SELECT data FROM events WHERE attempt=? AND kind='skill_trial'", (validation_attempt,))
        if (
            source["run"] == row["run"]
            or row["mode"] != "live"
            or row["status"] != "succeeded"
            or (row["task"], row["goal"]) != (skill["task"], skill["goal"])
            or not any(json.loads(x[0])["id"] == skill_id for x in used)
        ):
            raise ValueError("Require a successful independent live trial of this exact skill and goal")
        with self.db:
            self.db.execute(
                "UPDATE skills SET validation=? WHERE id=? AND validation IS NULL", (validation_attempt, skill_id)
            )
