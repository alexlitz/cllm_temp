"""Summarize the golden-vs-combined 1096 corpus sample (corpus_sample_lane.sh).

    python corpus_sample_summary.py <plan.json> <out_dir> <result.json>

Pairs golden_<id>.json / combined_<id>.json (tools/cpu_full_trace.py output),
reports per-id status in both states, pass->fail REGRESSIONS, fail->pass
flips, per-category counts, and the ids not yet run.
"""

import json
import os
import sys
from collections import Counter, defaultdict


def _row(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return None
    d = json.load(open(path))
    r = d["results"][0]
    return {"status": r["status"], "neural_exit": r.get("neural_exit"),
            "divergence_step": r.get("divergence_step"),
            "wall_s": round(d.get("wall_seconds", 0.0), 1)}


def main(plan_path, out_dir, result_path):
    plan = json.load(open(plan_path))
    rows = []
    for p in plan["plan"]:
        if p["decl_steps"] > plan["cap"]:
            continue
        g = _row(os.path.join(out_dir, f"golden_{p['id']}.json"))
        c = _row(os.path.join(out_dir, f"combined_{p['id']}.json"))
        v = None
        if g and c:
            gs, cs = g["status"] == "ok", c["status"] == "ok"
            v = ("same" if gs == cs and g["divergence_step"] == c["divergence_step"]
                 else "REGRESSION" if gs and not cs
                 else "flip_to_pass" if cs and not gs else "changed")
        rows.append({**{k: p[k] for k in ("id", "desc", "category",
                                          "decl_steps")},
                     "golden": g, "combined": c, "verdict": v})
    done = [r for r in rows if r["verdict"] is not None]
    by_cat = defaultdict(lambda: Counter())
    for r in done:
        by_cat[r["category"]]["n"] += 1
        by_cat[r["category"]]["golden_pass"] += r["golden"]["status"] == "ok"
        by_cat[r["category"]]["combined_pass"] += r["combined"]["status"] == "ok"
    res = {
        "criterion": "full_trace (tools/cpu_full_trace.py --spec-k 0, efficient build)",
        "cap_steps": plan["cap"],
        "n_selected": plan["n_selected"],
        "n_planned": len(rows),
        "n_completed_both_states": len(done),
        "golden_pass": sum(r["golden"]["status"] == "ok" for r in done),
        "combined_pass": sum(r["combined"]["status"] == "ok" for r in done),
        "verdicts": dict(Counter(r["verdict"] for r in done)),
        "regressions": [r for r in done if r["verdict"] == "REGRESSION"],
        "flips_to_pass": [r for r in done if r["verdict"] == "flip_to_pass"],
        "changed": [r for r in done if r["verdict"] == "changed"],
        "by_category": {k: dict(v) for k, v in sorted(by_cat.items())},
        "not_completed": [r["id"] for r in rows if r["verdict"] is None],
        "skipped_over_cap": [(p["id"], p["desc"], p["decl_steps"])
                             for p in plan["skipped_over_cap"]],
        "wall_s_total": round(sum((r["golden"] or {}).get("wall_s", 0)
                                  + (r["combined"] or {}).get("wall_s", 0)
                                  for r in rows), 1),
        "rows": rows,
    }
    with open(result_path, "w") as f:
        json.dump(res, f, indent=1, default=str)
    print(json.dumps({k: v for k, v in res.items()
                      if k not in ("rows", "skipped_over_cap",
                                   "not_completed")}, indent=1, default=str))


if __name__ == "__main__":
    main(*sys.argv[1:4])
