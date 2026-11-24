"""Review completed attempts offline. Candidate skills can be trialed and promoted explicitly."""

import argparse
import json
from .agent import REVIEW, configured_agent
from .memory import Memory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("memory")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("propose")
    p.add_argument("attempt")
    p = sub.add_parser("validate")
    p.add_argument("skill", type=int)
    p.add_argument("independent_attempt")
    args = parser.parse_args()
    mem = Memory(args.memory)
    if args.command == "validate":
        mem.validate(args.skill, args.independent_attempt)
        return
    row = mem.db.execute("SELECT * FROM outcomes WHERE attempt=?", (args.attempt,)).fetchone()
    if not row:
        raise ValueError("No completed attempt with this id")
    events = []
    for r in mem.db.execute("SELECT kind,data FROM events WHERE attempt=? ORDER BY id", (args.attempt,)):
        if r["kind"] in ("observation", "model_call"):
            continue
        detail = json.loads(r["data"])
        if r["kind"] == "prediction":
            detail.pop("actions", None)
        events.append({"kind": r["kind"], "data": detail})
    reply = configured_agent().ask(
        REVIEW,
        {
            "outcome": dict(row),
            "events": events,
            "related": mem.recall(row["task"], row["goal"], row["mode"], row["run"]),
        },
        {},
    )
    if reply.get("ops"):
        reply["candidate"] = mem.propose(args.attempt, reply["name"], reply["ops"])
    mem.event(row["run"], args.attempt, "review", reply)
    print(json.dumps(reply))


if __name__ == "__main__":
    main()
