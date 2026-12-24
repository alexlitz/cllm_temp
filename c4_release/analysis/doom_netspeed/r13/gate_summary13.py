"""(round 13) totals of the netspeed gate records in results13/gates/ per build, device and mode; the controls.
*[draft -- AI-written, pending review]*"""
import glob
import json
from pathlib import Path

d = Path(__file__).resolve().parent.parent / "results13" / "gates"
for k in ("fp64", "mixed", "fp32"):
    for dev in ("cuda1", "cuda0"):
        for mode in ("", "_retry"):
            fs = sorted(glob.glob(str(d / f"gate_v14_{k}_{dev}{mode}_s*of4.json")))
            if not fs:
                continue
            tot, progs, ok, cov = {}, 0, 0, {}
            for f in fs:
                r = json.load(open(f))
                for key, v in (r.get("totals") or {}).items():
                    tot[key] = tot.get(key, 0) + v
                rows = r["rows"].values()
                progs += len(rows)
                ok += sum(1 for x in rows if x.get("verdict") == "pass")
                for o, n in (r.get("coverage") or {}).get("opcode", {}).items():
                    cov[o] = cov.get(o, 0) + n
            print(f"{k} {dev}{mode}: {len(fs)} shards, {ok}/{progs} programs;", json.dumps(tot))
            if not mode:
                print("    opcode coverage", json.dumps(dict(sorted(cov.items(), key=lambda kv: -kv[1]))))
    for f in sorted(glob.glob(str(d / f"controls_v14_{k}_*.json"))):
        r = json.load(open(f))
        c = r.get("controls") or {}
        print(Path(f).name, f"{sum(1 for v in c.values() if v['caught'])}/{len(c)} caught")
        for name, v in c.items():
            print(f"    {name}: caught={v['caught']} after {v['n_programs']} program(s): {v['by']}")
