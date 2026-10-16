#!/usr/bin/env python3
"""make_report.py — aggregate results/das_runs.jsonl into the tables of
docs/INTERP_DAS.md (printed as markdown) + results/das_summary.json."""
from __future__ import annotations

import collections
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def load(p):
    rows = []
    for l in open(p):
        r = json.loads(l)
        r["site"] = tuple(r["site"])
        rows.append(r)
    return rows


def sitestr(s):
    return f"{s[0]}{s[1]}"


def cls(lbl):
    if lbl is None:
        return "?"
    if lbl == "faithful":
        return "F"
    if lbl.startswith("illusion"):
        return "I"
    return "x"


def main():
    rows = load(os.path.join(RES, "das_runs.jsonl"))
    # das_runs_xorfix.jsonl supersedes the XOR bit-0 rows (an hlm closure
    # late-binding bug made the bit-0 counterfactuals use bit 13; fixed + rerun)
    fx = os.path.join(RES, "das_runs_xorfix.jsonl")
    if os.path.exists(fx):
        fix = load(fx)
        keys = {(r["m"], r["var"]) for r in fix}
        rows = [r for r in rows if (r["m"], r["var"]) not in keys] + fix
    if len(sys.argv) > 1 and sys.argv[1] == "mul_unwrap":
        return mul_unwrap()
    errs = [r for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r]
    G = collections.defaultdict(list)
    for r in rows:
        G[(r["m"], r["var"], r["dist"], r["site"], r["k"], r["geo"])].append(r)
    keys = sorted({(r["m"], r["var"], r["dist"], r["site"], r["k"]) for r in rows},
                  key=lambda x: (x[0], x[1], x[4], x[3][0] == "h", x[3][1]))
    summary = []
    print("| machine | var | site | k | floor | designed IIA | probe | LM-DAS (5): F/I/x, best IIA | "
          "Adam-DAS (3): F/I/x, best IIA | LM 'whole' (3) | faithful max-angle (deg) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for key in keys:
        m, var, dist, site, k = key
        rs = G[key + ("norm",)]
        des = [r for r in rs if r["kind"] == "designed"]
        prb = [r for r in rs if r["kind"] == "probe"]
        lm = [r for r in rs if r["kind"] == "lm"]
        ad = [r for r in rs if r["kind"] == "adam"]
        wh = [r for r in G[key + ("whole",)] if r["kind"] == "lm"]
        floor = des[0]["floor"] if des else (lm[0]["floor"] if lm else float("nan"))
        dI = "—" if (not des or des[0].get("absent")) else f"{des[0]['iia']:.3f}"
        if prb:
            p = prb[0]
            pr = f"acc {p['acc']:.2f}" if "acc" in p else f"R² {p['r2']:.2f}"
        else:
            pr = ""

        def census(L):
            if not L:
                return ""
            c = collections.Counter(cls(r.get("gt_label")) for r in L)
            return f"{c['F']}/{c['I']}/{c['x']}, {max(r['iia'] for r in L):.3f}"
        fa = [r.get("max_angle_deg") for r in lm + ad if r.get("gt_label") == "faithful" and r.get("max_angle_deg") is not None]
        fang = f"{min(fa):.1f}–{max(fa):.1f}" if fa else ""
        print(f"| {m} | {var} | {sitestr(site)} | {k} | {floor:.3f} | {dI} | {pr} | {census(lm)} | {census(ad)} | "
              f"{census(wh)} | {fang} |")
        summary.append({"machine": m, "var": var, "dist": dist, "site": site, "k": k, "floor": floor,
                        "designed_iia": None if dI == "—" else des[0]["iia"],
                        "designed_present": dI != "—",
                        "designed_C1": des[0].get("C1_flag") if des and dI != "—" else None,
                        "designed_C2": des[0].get("C2_flag") if des and dI != "—" else None,
                        "designed_C2c": des[0].get("C2c_flag") if des and dI != "—" else None,
                        "probe": prb[0] if prb else None,
                        "lm": [(r["iia"], r["gt_label"], r.get("max_angle_deg")) for r in lm],
                        "adam": [(r["iia"], r["gt_label"], r.get("max_angle_deg")) for r in ad],
                        "lm_whole": [(r["iia"], r["gt_label"], r.get("max_angle_deg")) for r in wh]})

    # ---- census: where can the truth be found, and what does DAS converge to ----
    print("\n#### Convergence census (all learned subspaces, norm geometry)")
    print("| optimiser | site class | runs | faithful | illusion | fail (excess<0.9) |")
    print("|---|---|---|---|---|---|")
    census = {}
    for opt in ("lm", "adam"):
        for present in (True, False):
            L = [r for r in rows if r["kind"] == opt and r["geo"] == "norm" and bool(r.get("designed")) == present]
            c = collections.Counter(cls(r.get("gt_label")) for r in L)
            census[f"{opt}_{'designed' if present else 'absent'}"] = dict(c, n=len(L))
            print(f"| {opt} | {'designed slot present' if present else 'no designed mediator'} | {len(L)} | "
                  f"{c['F']} | {c['I']} | {c['x']} |")
    # ---- illusion sub-types ----
    print("\n#### Illusion channel census (learned, excess >= 0.9, not faithful)")
    sub = collections.Counter(r["gt_label"] for r in rows if r["kind"] in ("lm", "adam") and cls(r.get("gt_label")) == "I")
    for kk, v in sub.most_common():
        print(f"- {kk}: {v}")
    # ---- Makelov checks confusion ----
    print("\n#### Makelov checks vs ground truth (learned + designed subspaces with excess >= 0.9)")
    print("| check | GT faithful flagged (false pos.) | GT illusion flagged (true pos.) |")
    print("|---|---|---|")
    conf = {}
    L = [r for r in rows if r["kind"] in ("lm", "adam", "designed") and cls(r.get("gt_label")) in ("F", "I")]
    for chk in ("C1_flag", "C2_flag", "C2c_flag", "flagged"):
        f_ = [r for r in L if cls(r["gt_label"]) == "F"]
        i_ = [r for r in L if cls(r["gt_label"]) == "I"]
        fp = sum(bool(r.get(chk)) for r in f_); tp = sum(bool(r.get(chk)) for r in i_)
        conf[chk] = {"faithful_n": len(f_), "faithful_flagged": fp, "illusion_n": len(i_), "illusion_flagged": tp}
        print(f"| {chk} | {fp}/{len(f_)} | {tp}/{len(i_)} |")
    # misses
    miss = collections.Counter(r["gt_label"] for r in L if cls(r["gt_label"]) == "I" and not r.get("flagged"))
    print("\nunflagged illusions by type:", dict(miss))
    with open(os.path.join(RES, "das_summary.json"), "w") as f:
        json.dump({"table": summary, "census": census, "illusion_types": dict(sub), "checks": conf,
                   "unflagged_illusions": dict(miss), "n_errors": len(errs)}, f, indent=1, default=float)
    print(f"\n[saved] results/das_summary.json  (errors: {len(errs)})")


def mul_unwrap():
    rows = load(os.path.join(RES, "das_runs_mul_unwrap.jsonl"))
    G = collections.defaultdict(list)
    for r in rows:
        if "error" in r:
            print("ERR", r["m"], r["var"], r["site"], r["error"]); continue
        G[(r["m"], r["var"], r["site"], r["kind"])].append(r)
    print("| machine | var | site | optimiser | F/I/x | IIAs | max-angle to designed (deg) |")
    print("|---|---|---|---|---|---|---|")
    out = []
    for key in sorted(G, key=lambda x: (x[0], x[1], x[2][0] == "h", x[2][1], x[3])):
        L = G[key]
        c = collections.Counter(cls(r.get("gt_label")) for r in L)
        ang = [r.get("max_angle_deg") for r in L if r.get("max_angle_deg") is not None]
        print(f"| {key[0]} | {key[1]} | {sitestr(key[2])} | {key[3]} | {c['F']}/{c['I']}/{c['x']} | "
              f"{[round(r['iia'], 3) for r in L]} | {[round(a, 1) for a in ang]} |")
        out.append({"machine": key[0], "var": key[1], "site": key[2], "opt": key[3],
                    "runs": [(r["iia"], r["gt_label"], r.get("max_angle_deg"), r.get("C1_flag"), r.get("C2_flag"),
                              r.get("C2c_flag")) for r in L]})
    with open(os.path.join(RES, "das_mul_unwrap_summary.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)


if __name__ == "__main__":
    main()
