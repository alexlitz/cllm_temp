"""Collect the wave-14 open-cell queue records (ids w14oc-*) and their result files.
*[draft — AI-written, pending review]*  docs/CHECKLIST_ONNX_BUNDLER_QUINE.md §11.

    python3 analysis/w14_open_cells/collect.py [--copy]

Prints one line per record (verdict, wall, verbatim detail) and, per bundler kind, the per-program counts read
from the result files (listing == compiler32, C4-C bundler == Python bundler, tokens, exit). --copy copies the
result files from the frozen queue worktree into this directory and writes queue_records.json.
"""
import glob
import json
import os
import shutil
import sys

Q = os.path.expanduser("~/c4_runs/proof_queue")
QOUT = "/home/alexlitz/c4_wt/w14-open-cells-q/c4_release/analysis/w14_open_cells"
HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    copy = "--copy" in sys.argv
    recs = {}
    for d in ("pending", "running", "done"):
        for f in sorted(glob.glob(f"{Q}/{d}/w14oc-*.json")):
            j = json.load(open(f))
            if j.get("author") != "wave14-open-cells-cpu":      # another wave-14 task shares the id prefix
                continue
            j["_state"] = d
            recs[j["id"]] = j
    for jid, j in sorted(recs.items()):
        if j["_state"] == "done":
            print(f"{jid}: {j['verdict']} {j['wall_s']} s, finished {j['finished']}: {j['detail']}")
        else:
            print(f"{jid}: {j['_state']}")
    for kind in ("fp64", "fp32"):
        tot = dict(programs=0, listing=0, identical=0, tokens_eq=0, exit_eq=0, passed=0, tokens=0, skipped=0)
        fps, shards, ids = set(), 0, set()
        for f in sorted(glob.glob(f"{QOUT}/bundle_{kind}_all_*of8.json")):
            jid = "w14oc-bundlers-" + kind + "-all-" + f.rsplit("_", 1)[1][:-5]
            if recs.get(jid, {}).get("_state") != "done":
                continue
            r = json.load(open(f))
            fps.add(r["fingerprint"][:8])
            shards += 1
            for pid, row in r["rows"].items():
                assert pid not in ids
                ids.add(pid)
                tot["programs"] += 1
                tot["listing"] += bool(row.get("listing_equals_compiler32"))
                if row["verdict"].startswith("skipped"):
                    tot["skipped"] += 1
                    continue
                tot["identical"] += bool(row["c4_bundler_identical"])
                tot["tokens_eq"] += bool(row["tokens_equal_reference"])
                tot["exit_eq"] += bool(row["exit_equal_reference"])
                tot["passed"] += row["verdict"] == "pass"
                tot["tokens"] += row["tokens"]
        print(kind, "finished shards", shards, "fingerprints", sorted(fps), tot)
    if copy:
        for f in glob.glob(f"{QOUT}/*.json"):
            shutil.copy(f, HERE)
        done = {k: {a: b for a, b in v.items() if a != "_state"} for k, v in recs.items() if v["_state"] == "done"}
        json.dump(done, open(f"{HERE}/queue_records.json", "w"), indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
