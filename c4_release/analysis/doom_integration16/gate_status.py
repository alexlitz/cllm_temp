#!/usr/bin/env python3
"""Read the queue's gate receipts. A retry is explicit and never changes any original receipt."""
import argparse
import collections
import json
from pathlib import Path

Q = Path.home() / "c4_runs/proof_queue"
RESULT_FIELDS = {"id", "verdict", "detail", "exit", "wall_s", "log", "finished"}


def receipts(tag):
    prefix = f"w16int{tag}-"
    wait = [p.stem for d in ("running", "pending") for p in sorted((Q / d).glob(prefix + "*.json"))]
    done = {}
    for p in sorted((Q / "done").glob(prefix + "*.json")):
        j = json.loads(p.read_text())
        if j["id"] != p.stem:
            raise ValueError(f"receipt ID differs from filename: {p}")
        done[p.stem[len(prefix):]] = j
    print(tag, dict(collections.Counter(j.get("verdict") for j in done.values())),
          "waiting or running:", len(wait), *wait[:3])
    for j in done.values():
        if j.get("verdict") != "PROVEN":
            print(j["id"], j.get("verdict"), str(j.get("detail"))[:300], j.get("log"))
    return done, wait


def submission(job):
    return {key: value for key, value in job.items() if key not in RESULT_FIELDS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("expected", nargs="?", type=int, default=43)
    parser.add_argument("--retry", action="append", default=[], help="later tag for identical failed jobs")
    args = parser.parse_args()
    done, wait = receipts(args.tag)
    for tag in args.retry:
        retry, pending = receipts(tag)
        wait.extend(pending)
        if not retry and not pending:
            parser.error(f"no receipts for retry tag {tag}")
        for name, job in retry.items():
            previous = done.get(name)
            if not previous or previous.get("verdict") not in ("INCONCLUSIVE", "REFUTED"):
                parser.error(f"{job['id']} does not match a failed gate")
            if submission(job) != submission(previous) or job["finished"] <= previous["finished"]:
                parser.error(f"{job['id']} is not a later run of exactly the same submission")
            print(previous["id"], "retried as", job["id"], job["verdict"])
            done[name] = job
    if wait:
        print("NOT FINISHED")
        return 2
    if len(done) == args.expected and all(j.get("verdict") == "PROVEN" for j in done.values()):
        print(f"ALL {args.expected} PROVEN")
        return 0
    print(f"NOT ACCEPTED: {len(done)} of {args.expected} jobs have a verdict")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
