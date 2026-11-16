"""Compare a validate.py run against the golden baseline, per program:
step-differential mismatch sets (fixed / new) and production verdict flips.

usage: python jsr_compare_results.py results/baseline_golden.json results/jsr_on.json [out.json]
"""
import json
import sys

base = json.load(open(sys.argv[1]))
new = json.load(open(sys.argv[2]))


def key(m):
    return (m["step"], m["off"])


rep = {"base_hash": base["build"]["state_dict_sha256"],
       "new_hash": new["build"]["state_dict_sha256"], "diff": {}, "prod": {}}
for s, d in new["diff"].items():
    if s not in base["diff"] or s == "p4":
        continue
    bm = {r["name"]: r for r in base["diff"][s]["results"]}
    rows = []
    for r in d["results"]:
        b = bm.get(r["name"])
        if b is None:
            continue
        bs = {key(m): m for m in b["classified"]}
        ns = {key(m): m for m in r["classified"]}
        fixed = sorted(set(bs) - set(ns))
        newm = sorted(set(ns) - set(bs))
        changed = sorted(k for k in set(bs) & set(ns)
                         if bs[k]["real"] != ns[k]["real"])
        if fixed or newm or changed:
            rows.append({"name": r["name"],
                         "base_n": b["n_arbitrated_mismatches"],
                         "new_n": r["n_arbitrated_mismatches"],
                         "fixed": [bs[k] for k in fixed],
                         "new": [ns[k] for k in newm],
                         "changed_value": [{"base": bs[k], "new": ns[k]}
                                           for k in changed]})
    tot_b = sum(x["n_arbitrated_mismatches"] for x in base["diff"][s]["results"])
    tot_n = sum(x["n_arbitrated_mismatches"] for x in d["results"])
    rep["diff"][s] = {"n_programs": len(d["results"]),
                      "total_mismatches_base": tot_b,
                      "total_mismatches_new": tot_n,
                      "programs_changed": rows,
                      "n_programs_with_new_mismatches": sum(
                          1 for x in rows if x["new"] or x["changed_value"])}
for s, d in new["prod"].items():
    if s not in base["prod"]:
        continue
    bm = {r["name"]: r for r in base["prod"][s]["rows"]}
    flips = []
    for r in d["rows"]:
        b = bm.get(r["name"])
        if b and (b["status"] != r["status"]
                  or b["divergence_step"] != r["divergence_step"]):
            flips.append({"name": r["name"], "base": [b["status"], b["divergence_step"]],
                          "new": [r["status"], r["divergence_step"]]})
    rep["prod"][s] = {"n": len(d["rows"]),
                      "pass_base": sum(1 for r in base["prod"][s]["rows"] if r["status"] == "pass"),
                      "pass_new": sum(1 for r in d["rows"] if r["status"] == "pass"),
                      "changes": flips,
                      "pass_to_fail": [f for f in flips if f["base"][0] == "pass" and f["new"][0] != "pass"]}
out = json.dumps(rep, indent=1, default=str)
if len(sys.argv) > 3:
    open(sys.argv[3], "w").write(out)
for s, d in rep["diff"].items():
    print("diff", s, d["n_programs"], "mm", d["total_mismatches_base"], "->", d["total_mismatches_new"],
          "changed progs", len(d["programs_changed"]), "with new", d["n_programs_with_new_mismatches"])
    for x in d["programs_changed"]:
        print("   ", x["name"], x["base_n"], "->", x["new_n"], "fixed", [(m["step"], m["off"], m["real"], m["oracle"]) for m in x["fixed"]][:6],
              "new", [(m["step"], m["off"], m["real"], m["oracle"]) for m in x["new"]][:6],
              "chg", [(c["base"]["step"], c["base"]["off"], c["base"]["real"], c["new"]["real"]) for c in x["changed_value"]][:6])
for s, d in rep["prod"].items():
    print("prod", s, d["pass_base"], "->", d["pass_new"], "/", d["n"], "changes", d["changes"])
