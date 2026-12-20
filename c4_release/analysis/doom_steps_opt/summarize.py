#!/usr/bin/env python3
"""Steps/frame table from the gate results (results/gate_<name>_*.json).
*[draft — AI-written, pending review]*  docs/DOOM_STEPS_OPT.md

    python analysis/doom_steps_opt/summarize.py faithful faithful_o2 lean lean_o2 lean_hot2 lean_hot2_o2
"""
import json
import statistics as st
import sys
from pathlib import Path

R = Path(__file__).resolve().parent / "results"


def stats(j, skip_first=True):
    pf = [p["steps"] for p in j["per_frame"]]          # per_frame[k] = steps of frame k+1
    return dict(mean=st.mean(pf), lo=min(pf), hi=max(pf), n=len(pf))


def main():
    rows = {}
    for name in sys.argv[1:]:
        row = {}
        for kind in ("script26_compact", "script26_full", "walk7_1100", "combat7_1100"):
            p = R / f"gate_{name}_{kind}.json"
            if not p.exists():
                continue
            j = json.loads(p.read_text())
            row[kind] = dict(equal=sum(1 for f in j["frames"] if f.get("equal")), frames=j["n_frames"],
                             all_equal=j["all_equal"], frame0_step=j["frames"][0]["detected_at_step"],
                             image=j["program"]["image_sha256"][:8], n_code=j["program"]["n_code"], **stats(j))
        rows[name] = row
    base = rows.get(sys.argv[1], {})
    print("| image | sha | instr | frame 0 at step | script 1-25 compact (mean, min-max) | script full transl. | walk_7 1-1099 | combat_7 1-1099 | gates |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, row in rows.items():
        def f(k):
            if k not in row:
                return "—"
            r = row[k]
            fac = ""
            if k in base and name != sys.argv[1]:
                fac = f" (**{base[k]['mean'] / r['mean']:.2f}x**)"
            return f"{r['mean'] / 1e6:.2f}M ({r['lo'] / 1e6:.2f}–{r['hi'] / 1e6:.2f}M){fac}"
        any_r = next(iter(row.values()))
        gates = ", ".join(f"{k.split('_')[0]} {v['equal']}/{v['frames']}" for k, v in row.items())
        print(f"| {name} | `{any_r['image']}` | {any_r['n_code']:,} | {row.get('script26_compact', any_r)['frame0_step']:,} | "
              f"{f('script26_compact')} | {f('script26_full')} | {f('walk7_1100')} | {f('combat7_1100')} | {gates} |")
    (R / "steps_table.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
