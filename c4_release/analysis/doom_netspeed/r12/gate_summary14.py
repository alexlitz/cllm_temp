"""(round 12) totals of the netspeed gate's shard records (results12/gates/gate_v14_*.json, controls_v14_*.json).
*[draft -- AI-written, pending review]*"""
import glob
import json
import sys
from pathlib import Path

d = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "results12" / "gates"
for dev in ("cuda1", "cuda0", "cuda1_retry"):
    tot, cov, n, progs, ok, opc = {}, [], 0, 0, 0, {}
    for f in sorted(glob.glob(str(d / f"gate_v14_fp32_{dev}_s*of4.json"))):
        if dev in ("cuda1", "cuda0") and "retry" in f:
            continue
        r = json.load(open(f))
        n += 1
        for k, v in (r.get("totals") or {}).items():
            tot[k] = tot.get(k, 0) + v
        rows = r["rows"]
        progs += len(rows)
        ok += sum(1 for x in rows.values() if x.get("verdict") == "pass")
        c = r.get("coverage") or {}
        cov.append((sum(1 for v in c.get("layout", {}).values() if v), sum(1 for k, v in c.get("opcode", {}).items()
                                                                           if v and k != "GENERIC"),
                    r.get("coverage_zero")))
        for k, v in c.get("opcode", {}).items():
            opc[k] = opc.get(k, 0) + v
        ev = r.get("ev")
    if n:
        print(dev, "shards", n, "ev", ev, "programs", f"{ok}/{progs}", json.dumps(tot))
        print("   coverage per shard (layout, opcode classes, zero):", cov)
        print("   opcode steps:", json.dumps(dict(sorted(opc.items(), key=lambda kv: -kv[1]))))
for f in sorted(glob.glob(str(d / "controls_v14_fp32_*.json"))):
    r = json.load(open(f))
    print(Path(f).name, {k: (v["caught"], v["n_programs"], v["by"][:70]) for k, v in r["controls"].items()})
