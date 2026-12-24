"""(round 13) copy the gate records of the frozen copies into results13/gates/ (a record written by more than one frozen
commit keeps the commit in its name), write the queue's own records of this round's jobs (id, verdict, wall, the
PROOF_RESULT line verbatim) to results13/gates/queue_records.json, and print the status table.
*[draft -- AI-written, pending review]*
    collect13.py [PREFIX=w14ns] [--full]"""
import glob
import json
import os
import shutil
import sys
from pathlib import Path

pre = next((x for x in sys.argv[1:] if not x.startswith("--")), "w14ns")
full = "--full" in sys.argv
here = Path(__file__).resolve().parent
out = here.parent / "results13" / "gates"
out.mkdir(parents=True, exist_ok=True)
W = Path.home() / "c4_runs/wave14_netspeed_fp64_mixed"
seen = {}
for fz in sorted(W.glob("frozen_*")):
    commit = fz.name.split("_", 1)[1]
    for f in sorted((fz / "c4_release/analysis/doom_netspeed/results13/gates").glob("*.json")):
        seen.setdefault(f.name, []).append((commit, f))
for name, lst in seen.items():
    for commit, f in lst:
        dst = out / (name if len(lst) == 1 else f"{f.stem}_{commit}.json")
        shutil.copyfile(f, dst)
q = Path.home() / "c4_runs/proof_queue"
recs = []
for f in sorted(glob.glob(str(q / "done" / f"{pre}*-*.json"))):
    d = json.load(open(f))
    recs.append({k: d.get(k) for k in ("id", "verdict", "wall_s", "detail", "claim", "cmd", "cwd", "finished", "method", "domain")})
(out / "queue_records.json").write_text(json.dumps(recs, indent=1))
for d in recs:
    det = d.get("detail") or ""
    print(f"{d['id']} | {d['verdict']} | {d['wall_s']} s | {det if full else det[:200]}")
pend = [os.path.basename(f)[:-5] for f in sorted(glob.glob(str(q / "pending" / f"{pre}*-*.json")))]
run = [os.path.basename(f)[:-5] for f in sorted(glob.glob(str(q / "running" / f"{pre}*-*.json")))]
print(f"done {len(recs)} ({sum(1 for d in recs if d['verdict'] == 'PROVEN')} PROVEN), running {run}, pending {len(pend)}")
