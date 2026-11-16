"""Compare two validate.py result JSONs (BASE vs NEW), position-exact.

    python compare_runs.py results/baseline_golden.json results/combined_all_on.json \
        --out results/combined_vs_golden.json

Per differential suite and program: the arbitrated mismatch SET (step, slice
offset, real, oracle).  A program is
  * "worse" if NEW has any mismatch position (step, off) absent from BASE, or
    a position present in both whose emitted byte changed;
  * "improved" if NEW's position set is a strict subset of BASE's with no
    changed values;
  * "same" otherwise (identical sets).
Production: per-row status / divergence_step changes (pass->fail = regression).
The p4 suite (proof_phase4.step_differential) is compared on its own
real-vs-oracle mismatch records.
"""

import argparse
import json
from collections import Counter


def _mm_set_p3(res):
    out = {}
    for c in res.get("classified", []):
        out[(c["step"], c["off"])] = (c["real"], c["oracle"])
    return out, res.get("n_arbitrated_mismatches")


def _mm_set_p4(res):
    out = {}
    for key in ("real_vs_oracle_mismatch_sample", "real_vs_oracle_sample",
                "mismatches", "real_vs_oracle"):
        v = res.get(key)
        if isinstance(v, list):
            for m in v:
                st = m.get("step")
                off = m.get("slice_offset", m.get("off"))
                out[(st, off)] = (m.get("real"), m.get("oracle"))
            break
    n = res.get("real_vs_oracle_pcax_mismatch", len(out))
    return out, n


def cmp_diff(base, new, suite):
    bres = {r["name"]: r for r in base["diff"].get(suite, {}).get("results", [])}
    nres = {r["name"]: r for r in new["diff"].get(suite, {}).get("results", [])}
    f = _mm_set_p4 if suite == "p4" else _mm_set_p3
    rows = []
    for name in sorted(set(bres) | set(nres)):
        if name not in bres or name not in nres:
            rows.append({"name": name, "verdict": "missing",
                         "in_base": name in bres, "in_new": name in nres})
            continue
        bs, bn = f(bres[name])
        ns, nn = f(nres[name])
        new_pos = sorted(set(ns) - set(bs))
        fixed_pos = sorted(set(bs) - set(ns))
        changed = sorted(k for k in set(bs) & set(ns) if bs[k] != ns[k])
        if new_pos or changed:
            v = "worse" if not fixed_pos else "mixed"
        elif fixed_pos:
            v = "improved"
        else:
            v = "same"
        extra = {}
        if suite == "p4":
            extra = {"putchar_stream_match": [
                bres[name].get("putchar_stream_match"),
                nres[name].get("putchar_stream_match")],
                "model_side_output_stream": [
                bres[name].get("model_side_output_stream"),
                nres[name].get("model_side_output_stream")]}
        rows.append({"name": name, "verdict": v, "n_base": bn, "n_new": nn,
                     **extra,
                     "new_positions": [[*k, *ns[k]] for k in new_pos][:20],
                     "fixed_positions": [[*k, *bs[k]] for k in fixed_pos][:20],
                     "changed_values": [[*k, bs[k], ns[k]] for k in changed][:20]})
    tot_b = sum(r.get("n_base") or 0 for r in rows)
    tot_n = sum(r.get("n_new") or 0 for r in rows)
    return {"counts": dict(Counter(r["verdict"] for r in rows)),
            "total_mismatches_base": tot_b, "total_mismatches_new": tot_n,
            "rows": rows}


def cmp_prod(base, new, suite):
    b = {r["name"]: r for r in base["prod"].get(suite, {}).get("rows", [])}
    n = {r["name"]: r for r in new["prod"].get(suite, {}).get("rows", [])}
    rows = []
    for name in sorted(set(b) | set(n)):
        rb, rn = b.get(name, {}), n.get(name, {})
        sb, sn = rb.get("status"), rn.get("status")
        if sb == sn and rb.get("divergence_step") == rn.get("divergence_step"):
            v = "same"
        elif sb == "pass" and sn != "pass":
            v = "REGRESSION"
        elif sb != "pass" and sn == "pass":
            v = "flip_to_pass"
        else:
            v = "changed"
        rows.append({"name": name, "verdict": v,
                     "base": [sb, rb.get("divergence_step"), rb.get("exit_code")],
                     "new": [sn, rn.get("divergence_step"), rn.get("exit_code")]})
    return {"counts": dict(Counter(r["verdict"] for r in rows)),
            "n_pass_base": sum(1 for r in rows if r["base"][0] == "pass"),
            "n_pass_new": sum(1 for r in rows if r["new"][0] == "pass"),
            "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("new")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base = json.load(open(a.base))
    new = json.load(open(a.new))
    rep = {"base": {"file": a.base, "build": base.get("build"),
                    "flags": base.get("flags")},
           "new": {"file": a.new, "build": new.get("build"),
                   "flags": new.get("flags")},
           "diff": {}, "prod": {}}
    for s in sorted(set(base["diff"]) & set(new["diff"])):
        rep["diff"][s] = cmp_diff(base, new, s)
        d = rep["diff"][s]
        print(f"[diff {s}] {d['counts']}  mismatches "
              f"{d['total_mismatches_base']} -> {d['total_mismatches_new']}")
        for r in d["rows"]:
            if r["verdict"] in ("worse", "mixed", "missing"):
                print("    ", r["verdict"], r["name"],
                      "new:", r.get("new_positions"),
                      "changed:", r.get("changed_values"))
    for s in sorted(set(base["prod"]) & set(new["prod"])):
        rep["prod"][s] = cmp_prod(base, new, s)
        d = rep["prod"][s]
        print(f"[prod {s}] {d['counts']}  pass {d['n_pass_base']} -> "
              f"{d['n_pass_new']}")
        for r in d["rows"]:
            if r["verdict"] != "same":
                print("    ", r["verdict"], r["name"], r["base"], "->", r["new"])
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=1, default=str)


if __name__ == "__main__":
    main()
