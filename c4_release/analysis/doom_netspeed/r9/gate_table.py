"""(round 9) summary of the w9ns11 queue jobs: verdicts and, for gate shards, totals / coverage / controls from their
records in the frozen copies.  *[draft -- AI-written, pending review]*"""
import glob
import json
import os

Q = os.path.expanduser("~/c4_runs/proof_queue/done")
F = os.path.expanduser("~/c4_runs/wave9_netspeed11")
recs = {}
for f in glob.glob(f"{F}/frozen_*/c4_release/analysis/doom_netspeed/results9/gates/*.json"):
    recs[os.path.basename(f)] = json.load(open(f))
for f in sorted(glob.glob(f"{Q}/w9ns11*.json")):
    d = json.load(open(f))
    line = f"{d['id']:40s} {d['verdict']:15s} {d.get('wall_s', 0):7.0f}s"
    out = d["cmd"].split("--out ")[-1].split()[0] if "--out " in d["cmd"] else None
    r = recs.get(os.path.basename(out)) if out else None
    if r and "totals" in r:
        t = r["totals"]
        line += (f" rows {t['rows']} v11rows {t['v11_rows']} steps {t['v11_steps']} lanes {t['lanes_compared']} zero "
                 f"{t['lanes_zero_checked']} other {t['other_rows_lanes']} caches {t['cache_states']} safe {t['safe_chunks']}"
                 f" cov0 {r.get('coverage_zero')} opc {json.dumps(r.get('coverage', {}).get('opcode', {}), sort_keys=True)}")
        if r.get("controls"):
            line += " controls " + json.dumps({k: (v["caught"], v["n_programs"], (v["by"] or "")[:50]) for k, v in r["controls"].items()})
    print(line)
