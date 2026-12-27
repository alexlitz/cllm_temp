"""collect2.py QUEUE_DIR -- the second AMD queue (2026-12-26): copies status + verified.json per job, job lists and logs into results2/,
and checks that runs of the same image, key log and frame count have one stream digest and token total.  Prints the groups.
*[draft -- AI-written, pending review]*"""
import json
import shutil
import sys
from pathlib import Path

Q, OUT = Path(sys.argv[1]), Path(__file__).resolve().parent / "results2"
OUT.mkdir(exist_ok=True)
for sub in ("jobs", "jobs-done"):
    (OUT / "jobs").mkdir(exist_ok=True)
    for f in sorted((Q / sub).glob("*.txt")):
        shutil.copyfile(f, OUT / "jobs" / f.name)
groups, bad, refused = {}, [], []
for d in sorted((Q / "results").iterdir()):
    if not (d / "status").exists():
        continue
    o = OUT / "jobs_out" / d.name
    o.mkdir(parents=True, exist_ok=True)
    st = (d / "status").read_text().strip()
    (o / "status").write_text(st + "\n")
    if "rc=0" not in st:
        refused.append(d.name)
    if not (d / "out/verified.json").exists():
        continue
    v = json.loads((d / "out/verified.json").read_text())
    shutil.copyfile(d / "out/verified.json", o / "verified.json")
    n = v["intervals"] + 1
    if not (v["frames_equal"] == n == v["step_offsets_equal"] and v["checkpoints"] == 0):
        bad.append(d.name)
    groups.setdefault((v["image"], (v["keys_sha256"] or "walk_7")[:8], n), []).append((d.name, v["stream_sha256"], v["tokens"], v["fingerprint"], v["kind"]))
rows = [dict(image=k[0], keys=k[1], frames=k[2], runs=[x[0] for x in g], kinds=sorted({x[4] for x in g}),
             streams=sorted({x[1] for x in g}), tokens=sorted({x[2] for x in g}), fingerprints=sorted({x[3] for x in g})) for k, g in groups.items()]
(OUT / "crosscheck.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
print(json.dumps(dict(verified=sum(map(len, groups.values())), rc_nonzero=refused, frames_or_steps_unequal=bad,
                      groups=len(rows), groups_with_two_streams=[r["runs"] for r in rows if len(r["streams"]) > 1 or len(r["tokens"]) > 1])))
for r in rows:
    print(r["image"], r["keys"], r["frames"], len(r["runs"]), r["kinds"], [s[:12] for s in r["streams"]], r["tokens"], [f[:8] for f in r["fingerprints"]])
