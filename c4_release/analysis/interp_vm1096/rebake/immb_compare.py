"""Position-exact regression compare: a validate.py result (flag ON) vs the
golden baseline (results/baseline_golden.json).  A program REGRESSES if any
(step, offset) arbitrated mismatch appears in ON that is absent in the
baseline, or a production verdict goes pass -> non-pass.

  python immb_compare.py results/immb_on.json [results/baseline_golden.json] OUT.json
"""
import json
import sys

on = json.load(open(sys.argv[1]))
base = json.load(open(sys.argv[2] if len(sys.argv) > 3 else
                      "results/baseline_golden.json"))
out_path = sys.argv[-1]


def key(m):
    return (m["step"], m["off"])


rep = {"on_hash": on["build"]["state_dict_sha256"],
       "base_hash": base["build"]["state_dict_sha256"], "diff": {}, "prod": {}}
for s, d in on["diff"].items():
    b = {x["name"]: x for x in base["diff"].get(s, {}).get("results", [])}
    rows, n_better, n_worse, n_new_pos = [], 0, 0, 0
    for x in d.get("results", []):
        bb = b.get(x["name"])
        if bb is None:
            rows.append({"name": x["name"], "on": x["n_arbitrated_mismatches"],
                         "base": None})
            continue
        mo = {key(m): m for m in x["classified"]}
        mb = {key(m): m for m in bb["classified"]}
        new = [mo[k] for k in mo if k not in mb]
        fixed = [mb[k] for k in mb if k not in mo]
        changed = [(mb[k], mo[k]) for k in mo if k in mb
                   and mo[k]["real"] != mb[k]["real"]]
        trunc = (len(x["classified"]) < x["n_arbitrated_mismatches"]
                 or len(bb["classified"]) < bb["n_arbitrated_mismatches"])
        if new:
            n_worse += 1
            n_new_pos += len(new)
        elif fixed:
            n_better += 1
        rows.append({
            "name": x["name"], "on": x["n_arbitrated_mismatches"],
            "base": bb["n_arbitrated_mismatches"],
            "new_mismatch_positions": [
                {k: m[k] for k in ("step", "off", "op", "real", "oracle")
                 if k in m} for m in new],
            "fixed_positions": len(fixed),
            "same_pos_value_changed": [
                {"step": a["step"], "off": a["off"], "base_real": a["real"],
                 "on_real": c["real"], "oracle": a["oracle"]}
                for a, c in changed],
            "classified_truncated": trunc,
        })
    rep["diff"][s] = {
        "n_programs": len(rows), "n_programs_better": n_better,
        "n_programs_with_new_mismatch": n_worse,
        "n_new_mismatch_positions": n_new_pos,
        "total_mismatch_on": sum(r["on"] for r in rows),
        "total_mismatch_base": sum((r["base"] or 0) for r in rows),
        "rows": rows,
    }
    print(f"[diff {s}] programs {len(rows)} better {n_better} "
          f"with-new-mismatch {n_worse} ({n_new_pos} positions); total "
          f"{rep['diff'][s]['total_mismatch_base']} -> "
          f"{rep['diff'][s]['total_mismatch_on']}")
for s, d in on["prod"].items():
    b = {x["name"]: x for x in base["prod"].get(s, {}).get("rows", [])}
    flips = []
    for x in d["rows"]:
        bb = b.get(x["name"])
        if bb is None:
            continue
        if bb["status"] != x["status"] or bb.get("exit_code") != x.get("exit_code"):
            flips.append({"name": x["name"], "base": bb["status"],
                          "on": x["status"], "base_exit": bb.get("exit_code"),
                          "on_exit": x.get("exit_code"),
                          "base_div": bb.get("divergence_step"),
                          "on_div": x.get("divergence_step")})
    rep["prod"][s] = {
        "n": len(d["rows"]),
        "pass_on": sum(r["status"] == "pass" for r in d["rows"]),
        "pass_base": sum(r["status"] == "pass" for r in b.values()),
        "flips": flips,
    }
    print(f"[prod {s}] pass {rep['prod'][s]['pass_base']} -> "
          f"{rep['prod'][s]['pass_on']}  flips {flips}")
json.dump(rep, open(out_path, "w"), indent=1)
print("wrote", out_path)
