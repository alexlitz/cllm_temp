"""(round 14) totals of the netspeed gate records in results14/gates/ per build and device (as r13/gate_summary13.py), and the
records' catch-type summary.  *[draft — AI-written, pending review]*"""
import glob
import json
import re
from pathlib import Path

d = Path(__file__).resolve().parent.parent / "results14" / "gates"
for k in ("mixed-plan", "fp64", "fp32"):
    for dev in ("cuda0", "cuda1"):
        fs = sorted(glob.glob(str(d / f"gate_v14_{k}_{dev}_s*of4.json")))
        if not fs:
            continue
        tot, progs, ok, cov, sinkd = {}, 0, 0, {}, 0
        for f in fs:
            r = json.load(open(f))
            for key, v in (r.get("totals") or {}).items():
                tot[key] = tot.get(key, 0) + v
            rows = r["rows"].values()
            progs += len(rows)
            ok += sum(1 for x in rows if x.get("verdict") == "pass")
            for o, n in (r.get("coverage") or {}).get("opcode", {}).items():
                cov[o] = cov.get(o, 0) + n
        print(f"{k} {dev}: {len(fs)} shards, {ok}/{progs} programs; rows {tot.get('rows')} (kernel rows {tot.get('v11_rows')}, "
              f"steps {tot.get('v11_steps')}, v11 chunks {tot.get('v11_chunks')}, safe {tot.get('safe_chunks')}); lanes compared "
              f"{tot.get('lanes_compared')}; zero checked {tot.get('lanes_zero_checked')}; other rows' lanes {tot.get('other_rows_lanes')}; "
              f"cache states {tot.get('cache_states')} (table {tot.get('store_table_states')}); v9 rows classified {tot.get('v9_rows_classified')}; "
              f"sink-order values {tot.get('sink_order_values')} (differing in v2 {tot.get('sink_order_values_differing_in_v2')})")
        print("    opcode coverage", json.dumps(dict(sorted(cov.items(), key=lambda kv: -kv[1]))))
for f in sorted(glob.glob(str(d / "controls_v14_*.json"))):
    r = json.load(open(f))
    c = r.get("controls") or {}
    by = lambda v: str(v.get("by") or "")   # noqa: E731
    n = dict(cmp=sum(1 for v in c.values() if v.get("caught") and by(v).startswith("gate comparison:")),
             draft=sum(1 for v in c.values() if v.get("caught") and by(v).startswith("prediction of row")),
             prem=sum(1 for v in c.values() if v.get("caught") and by(v).startswith("run-time premise")),
             vac=sum(1 for v in c.values() if "VACUOUS" in by(v)), notc=sum(1 for v in c.values() if not v.get("caught") and "VACUOUS" not in by(v)))
    print(Path(f).name, f"{sum(1 for v in c.values() if v.get('caught'))}/{len(c)} caught", n, f"{r.get('seconds')} s")
q = json.load(open(d / "queue_records.json")) if (d / "queue_records.json").exists() else []
for rec in q:
    if rec.get("verdict") != "PROVEN":
        print("NOT PROVEN:", rec["id"], rec.get("verdict"))
