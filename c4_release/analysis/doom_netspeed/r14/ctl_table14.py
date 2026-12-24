"""(round 14) the control lines of a controls record as the doc's table: per control the catch type, `fired`, the programs
run, and for the float32-part controls the cell's kind and the lanes it writes (the record's `note`).
    ctl_table14.py controls_v14_mixed_cudaX.json [--md]"""
import json
import sys

r = json.load(open(sys.argv[1]))
md = "--md" in sys.argv
c = r.get("controls") or {}
print(f"{sys.argv[1].split('/')[-1]}: {sum(1 for v in c.values() if v.get('caught'))}/{len(c)} caught; ev {r.get('ev')}; {r.get('seconds')} s")
for k, v in c.items():
    by = v.get("by") or ""
    how = ("comparison" if by.startswith("gate comparison:") else "draft-token check" if by.startswith("prediction of row")
           else "premise only" if by.startswith("run-time premise") else by[:40])
    n = v.get("note") or {}
    cell = f" {n.get('tag')} {n.get('cell')} {n.get('kind')}; {' '.join(n.get('lanes') or [])[:60]}" if n else ""
    fired = v.get("fired")
    fs = "" if fired is None else f" fired {fired}"
    if md:
        print(f"| `{k}` | {how} | {'' if fired is None else fired} | {v.get('n_programs')} | {by.replace('|', '/')} |")
    else:
        print(f"{k:40s} {how:18s}{fs} after {v.get('n_programs'):2d} programs{cell}  -- {by}")
