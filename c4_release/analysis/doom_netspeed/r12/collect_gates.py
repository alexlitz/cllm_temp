"""(round 12) copy the gate records of the frozen copies into results12/gates/ (a record written by more than one
frozen commit keeps the commit in its name) and write the queue's own records of this round's jobs (id, verdict, wall,
the PROOF_RESULT line verbatim) to results12/gates/queue_records.json.  *[draft -- AI-written, pending review]*"""
import glob
import json
import os
import shutil
from pathlib import Path

here = Path(__file__).resolve().parent
out = here.parent / "results12" / "gates"
out.mkdir(parents=True, exist_ok=True)
W = Path.home() / "c4_runs/wave13_netspeed14"
seen = {}
for fz in sorted(W.glob("frozen_*")):
    commit = fz.name.split("_", 1)[1]
    for f in sorted((fz / "c4_release/analysis/doom_netspeed/results12/gates").glob("*.json")):
        seen.setdefault(f.name, []).append((commit, f))
for name, lst in seen.items():
    for commit, f in lst:
        dst = out / (name if len(lst) == 1 else f"{f.stem}_{commit}.json")
        shutil.copyfile(f, dst)
q = Path.home() / "c4_runs/proof_queue/done"
recs = []
for f in sorted(glob.glob(str(q / "w13ns14*-*.json"))):
    d = json.load(open(f))
    recs.append({k: d.get(k) for k in ("id", "verdict", "wall_s", "detail", "claim", "cmd", "cwd", "finished", "method", "domain")})
(out / "queue_records.json").write_text(json.dumps(recs, indent=1))
print(len(recs), "queue records;", len(list(out.glob("*.json"))), "files,",
      round(sum(os.path.getsize(p) for p in out.glob("*.json")) / 1e6, 2), "MB")
