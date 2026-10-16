# summarize.py — aggregate the S1 / S2 sweep JSONs (/dev/shm/wave3_spd/s{1,2}/)
# into results/summary_s1.json, results/summary_s2.json and markdown tables.
from __future__ import annotations

import glob
import json
import os
import statistics as st
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
SCR = "/dev/shm/wave3_spd"
OPS = ["ADD", "SUB", "MUL", "AND4", "EQ"]
TINY_LIVE = ["contrib_add_b0", "contrib_sub_b0"]


def ms(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return (st.mean(xs), st.pstdev(xs) if len(xs) > 1 else 0.0, len(xs))


def fmt(m, d=2):
    if m is None:
        return "n/a"
    mu, sd, n = m
    return f"{mu:.{d}f}±{sd:.{d}f}" if n > 1 else f"{mu:.{d}f}"


def load(sub):
    rows = []
    for p in sorted(glob.glob(os.path.join(SCR, sub, "*.json"))):
        r = json.load(open(p))
        r["_file"] = os.path.basename(p)
        rows.append(r)
    return rows


def group_key_s1(c):
    return (c["units"], c["norm"], c["p"], c["C"], c["loss"], c["init"], c["b_i"])


def s1_run_metrics(r):
    c = r["cfg"]
    ops = [o for o in OPS if o in r["exact_all"]]
    pp = r["pre_polish"]
    ps = r["per_slice"]
    # slices of the 7 exactly-dead neg units (the -SCALE SwiGLU half)
    neg = [k for k in ps if k.split(":")[1].endswith("_neg")]
    live_tiny = ["down:add_b0", "down:sub_b0"]
    m = dict(
        exact_all_pre={o: pp["exact_all"][o] for o in ops},
        exact_all_post={o: r["exact_all"][o] for o in ops},
        exact_g_post={o: r["exact_g"][o] for o in ops},
        exact_g_delta_post={o: r["exact_g_delta"][o] for o in ops},
        relmse_all_pre=pp["relmse_all"], relmse_g_post=r["relmse_g"],
        n_imp=r["n_important_union"],
        n_imp_total=sum(r["n_important_union"].values()),
        prec_union=r["pr"]["UNION"]["prec"], rec_union=r["pr"]["UNION"]["rec"],
        prec_op={o: r["pr"][o]["prec"] for o in ops}, rec_op={o: r["pr"][o]["rec"] for o in ops},
        prec_union_pre=pp["pr"]["UNION"]["prec"], rec_union_pre=pp["pr"]["UNION"]["rec"],
        frac_cos09=sum(v["cos_best"] >= 0.9 for v in ps.values()) / len(ps),
        frac_cos09_normcoords=sum(v["cos_best_norm_coords"] >= 0.9 for v in ps.values()) / len(ps),
        mean_cos=st.mean(v["cos_best"] for v in ps.values()),
        align={k: (v["frac_aligned"], v["frac_dedicated"]) for k, v in r["align"].items()},
        neg_fp_frac=sum(ps[k]["imp_mass_UNION"] >= 0.5 for k in neg) / max(1, len(neg)),
        neg_imp_mass=st.mean(ps[k]["imp_mass_UNION"] for k in neg) if neg else None,
        live_tiny_onsupp_pre={k: pp["per_slice"][k]["faith_onsupp_rel_err"] for k in live_tiny},
        live_tiny_onsupp_post={k: ps[k]["faith_onsupp_rel_err"] for k in live_tiny},
        live_tiny_leak_pre={k: pp["per_slice"][k]["leak"] for k in live_tiny},
        live_tiny_imp_mass={k: ps[k]["imp_mass_UNION"] for k in live_tiny},
        live_tiny_imp_mass_pre={k: pp["per_slice"][k]["imp_mass_UNION"] for k in live_tiny},
        big_ref_onsupp_pre={k: pp["per_slice"][k]["faith_onsupp_rel_err"]
                            for k in ("down:add_b3", "down:sub_b3", "down:mul_ll_pos")
                            if k in pp["per_slice"]},
        g_vs_knock={o: r["g_vs_own_knockout"][o] for o in ops},
        polish_drift=r.get("polish_rel_component_drift"),
        final_faith=[h for h in r["hist"] if "faith" in h and "recon" in h][-1]["faith"],
        final_recon=[h for h in r["hist"] if "faith" in h and "recon" in h][-1]["recon"],
        final_imp=[h for h in r["hist"] if "faith" in h and "recon" in h][-1]["imp"],
    )
    return m


def summarize_s1():
    rows = [r for r in load("s1") if "error" not in r]
    errs = [r["_file"] for r in load("s1") if "error" in r]
    groups = defaultdict(list)
    for r in rows:
        groups[group_key_s1(r["cfg"])].append(s1_run_metrics(r))
    out = {}
    lines = []
    hdr = ("| units | norm | p | C | loss | init | b_i | n | faith(train) | exact ADD/SUB/MUL/AND4 (all comps, SPD as trained) "
           "| same after fp64 polish | exact under g>0.5 masks (post) | #important comps up/gate/down | slice P / R vs gold (UNION) "
           "| neg-half slices marked important | add_b0,sub_b0 own-weight rel.err (as trained) | W_up series aligned |")
    lines.append(hdr)
    lines.append("|" + "---|" * 17)
    for key in sorted(groups, key=lambda k: tuple(str(x) for x in k)):
        ms_ = groups[key]
        ops = list(ms_[0]["exact_all_pre"].keys())
        agg = dict(
            n=len(ms_),
            final_faith=ms([m["final_faith"] for m in ms_]),
            final_recon=ms([m["final_recon"] for m in ms_]),
            final_imp=ms([m["final_imp"] for m in ms_]),
            exact_all_pre={o: ms([m["exact_all_pre"][o] for m in ms_]) for o in ops},
            exact_all_post={o: ms([m["exact_all_post"][o] for m in ms_]) for o in ops},
            exact_g_post={o: ms([m["exact_g_post"][o] for m in ms_]) for o in ops},
            exact_g_delta_post={o: ms([m["exact_g_delta_post"][o] for m in ms_]) for o in ops},
            relmse_g_post=ms([m["relmse_g_post"] for m in ms_]),
            n_imp={k: ms([m["n_imp"][k] for m in ms_]) for k in ms_[0]["n_imp"]},
            prec_union=ms([m["prec_union"] for m in ms_]), rec_union=ms([m["rec_union"] for m in ms_]),
            prec_op={o: ms([m["prec_op"][o] for m in ms_]) for o in ops},
            rec_op={o: ms([m["rec_op"][o] for m in ms_]) for o in ops},
            frac_cos09=ms([m["frac_cos09"] for m in ms_]),
            frac_cos09_normcoords=ms([m["frac_cos09_normcoords"] for m in ms_]),
            mean_cos=ms([m["mean_cos"] for m in ms_]),
            align={k: ms([m["align"][k][0] for m in ms_]) for k in ms_[0]["align"]},
            align_dedicated={k: ms([m["align"][k][1] for m in ms_]) for k in ms_[0]["align"]},
            neg_fp_frac=ms([m["neg_fp_frac"] for m in ms_]),
            neg_imp_mass=ms([m["neg_imp_mass"] for m in ms_]),
            live_tiny_onsupp_pre={k: ms([m["live_tiny_onsupp_pre"][k] for m in ms_]) for k in ("down:add_b0", "down:sub_b0")},
            live_tiny_onsupp_post={k: ms([m["live_tiny_onsupp_post"][k] for m in ms_]) for k in ("down:add_b0", "down:sub_b0")},
            live_tiny_imp_mass={k: ms([m["live_tiny_imp_mass"][k] for m in ms_]) for k in ("down:add_b0", "down:sub_b0")},
            big_ref_onsupp_pre={k: ms([m["big_ref_onsupp_pre"][k] for m in ms_]) for k in ms_[0]["big_ref_onsupp_pre"]},
            g_vs_knock_exact={o: (ms([m["g_vs_knock"][o]["prec"] for m in ms_]),
                                  ms([m["g_vs_knock"][o]["rec"] for m in ms_])) for o in ops},
            g_vs_knock_mse1e4={o: (ms([m["g_vs_knock"][o]["mse0.0001"]["prec"] for m in ms_]),
                                   ms([m["g_vs_knock"][o]["mse0.0001"]["rec"] for m in ms_])) for o in ops},
            polish_drift={k: ms([m["polish_drift"][k] for m in ms_ if m["polish_drift"]]) for k in ("up", "gate", "down")},
        )
        out["|".join(str(x) for x in key)] = agg
        lt = agg["live_tiny_onsupp_pre"]
        lines.append(
            f"| {key[0]} | {key[1]} | {key[2]:g} | {key[3]} | {key[4]} | {key[5]} | {key[6]:g} | {agg['n']} "
            f"| {agg['final_faith'][0]:.1e} "
            f"| {' / '.join(fmt(agg['exact_all_pre'][o]) for o in ops)} "
            f"| {' / '.join(fmt(agg['exact_all_post'][o]) for o in ops)} "
            f"| {' / '.join(fmt(agg['exact_g_post'][o]) for o in ops)} "
            f"| {' / '.join(fmt(agg['n_imp'][k], 1) for k in ('up', 'gate', 'down'))} "
            f"| {fmt(agg['prec_union'])} / {fmt(agg['rec_union'])} "
            f"| {fmt(agg['neg_fp_frac'])} "
            f"| {lt['down:add_b0'][0]:.1e}, {lt['down:sub_b0'][0]:.1e} "
            f"| {fmt(agg['align']['up'])} |")
    return out, lines, errs, rows


TINY16 = (["mul_ll_neg", "mul_lh_neg", "mul_hl_neg", "bitp0_neg", "bitp1_neg", "bitp2_neg", "bitp3_neg"]
          + [f"contrib_{u}" for u in ("mul_ll_neg", "mul_lh_neg", "mul_hl_neg", "bitp0_neg", "bitp1_neg",
                                      "bitp2_neg", "bitp3_neg", "add_b0", "sub_b0")])


def tiny_table(rows):
    """per tiny unit x matrix: fraction of runs in which SPD (as trained, pre-polish)
    (a) REPRESENTS the unit's own weight (on-support rel.err < 0.5) and
    (b) puts it in IMPORTANT components (signed projection >= 0.5)."""
    out = {}
    for t in TINY16:
        for mat in (["down"] if t.startswith("contrib_") else ["up", "gate", "down"]):
            rep, imp, errs = [], [], []
            for r in rows:
                v = r["pre_polish"]["tiny16"][t].get(mat)
                if v is None:
                    continue
                rep.append(v["faith_onsupp_rel_err"] < 0.5)
                imp.append(v["imp_mass_union"] >= 0.5)
                errs.append(v["faith_onsupp_rel_err"])
            if not rep:
                continue
            errs.sort()
            out[f"{t}|{mat}"] = dict(n=len(rep), frac_represented=sum(rep) / len(rep),
                                     frac_important=sum(imp) / len(imp),
                                     median_onsupp_rel_err=errs[len(errs) // 2],
                                     min_onsupp_rel_err=errs[0])
    return out


def per_op_table(rows):
    ops = [o for o in OPS if o in rows[0]["pr"]]
    return {o: dict(prec=ms([r["pr"][o]["prec"] for r in rows]), rec=ms([r["pr"][o]["rec"] for r in rows]))
            for o in ops + ["UNION"]}


def verdicts(rows):
    """binary verdicts, fraction of runs in which each holds."""
    def frac(f):
        v = [bool(f(r)) for r in rows]
        return sum(v) / len(v) if v else None
    ps = lambda r: r["per_slice"]
    neg = lambda r: [k for k in ps(r) if k.split(":")[1].endswith("_neg")]
    return {
        "ADD/SUB/MUL byte-exact (>=0.99) with ALL components, as trained":
            frac(lambda r: all(r["pre_polish"]["exact_all"][o] >= 0.99 for o in ("ADD", "SUB", "MUL"))),
        "ADD/SUB/MUL byte-exact (>=0.99) with ALL components after fp64 polish":
            frac(lambda r: all(r["exact_all"][o] >= 0.99 for o in ("ADD", "SUB", "MUL"))),
        "any of ADD/SUB/MUL >1% byte-exact under g>0.5 masks":
            frac(lambda r: any(r["exact_g"][o] > 0.01 for o in ("ADD", "SUB", "MUL"))),
        "AND4 byte-exact (>=0.99) under g>0.5 masks":
            frac(lambda r: r["exact_g"]["AND4"] >= 0.99),
        "add_b0 AND sub_b0 W_down weight represented (on-supp rel.err<0.5), as trained":
            frac(lambda r: all(r["pre_polish"]["per_slice"][k]["faith_onsupp_rel_err"] < 0.5
                               for k in ("down:add_b0", "down:sub_b0"))),
        ">=50% of the 21 neg-half slices marked important (false positives vs gold)":
            frac(lambda r: sum(ps(r)[k]["imp_mass_UNION"] >= 0.5 for k in neg(r)) >= 0.5 * len(neg(r))),
        "slice precision vs UNION gold >= 0.9":
            frac(lambda r: (r["pr"]["UNION"]["prec"] or 0) >= 0.9),
        "slice recall vs UNION gold >= 0.9":
            frac(lambda r: (r["pr"]["UNION"]["rec"] or 0) >= 0.9),
        "W_down uses <= 6 important components (bus-group structure)":
            frac(lambda r: r["n_important_union"]["down"] <= 6),
        "W_up series-aligned fraction >= 0.5":
            frac(lambda r: r["align"]["up"]["frac_aligned"] >= 0.5),
        "g>0.5 masked circuit MSE-close (rel MSE < 1e-2)":
            frac(lambda r: r["relmse_g"] < 1e-2),
    }


def summarize_s2():
    rows = [r for r in load("s2") if "error" not in r]
    errs = [r["_file"] for r in load("s2") if "error" in r]
    groups = defaultdict(list)
    for r in rows:
        c = r["cfg"]
        groups[(c["norm"], c["loss"], c["p"], c["C"])].append(r)
    out, lines = {}, []
    lines.append("| norm | loss | p | C | n | important matrices (mass>=0.5) per seed | imp. mass q / k / v / o "
                 "| exact: all comps (post-polish) | exact: g>0.5 masks | exact: important-only + delta |")
    lines.append("|" + "---|" * 10)
    for key in sorted(groups):
        rs = groups[key]
        agg = dict(
            n=len(rs),
            important_sets=[r["spd_important_matrices"] for r in rs],
            imp_mass={m: ms([r["matrix_importance"][m]["imp_mass"] for r in rs]) for m in "qkvo"},
            mean_g={m: ms([r["matrix_importance"][m]["mean_g"] for r in rs]) for m in "qkvo"},
            exact_all=ms([r["exact_all"][0] for r in rs]),
            exact_all_pre=ms([r["pre_polish"]["exact_all"][0] for r in rs]),
            exact_g=ms([r["exact_g"][0] for r in rs]),
            exact_g_delta=ms([r["exact_g_delta"][0] for r in rs]),
            exact_imp_only=ms([r["exact_important_only_delta"][0] for r in rs]),
            relmse_g=ms([r["exact_g"][1] for r in rs]),
            matrix_ablation_exact={m: ms([r["matrix_ablation_exact"][m] for r in rs]) for m in "qkvo"},
            align={m: ms([r["align"][m]["mean_best_cos"] for r in rs]) for m in "qkvo"},
        )
        out["|".join(str(x) for x in key)] = agg
        lines.append(
            f"| {key[0]} | {key[1]} | {key[2]:g} | {key[3]} | {agg['n']} "
            f"| {'; '.join('{' + ','.join(s) + '}' for s in agg['important_sets'])} "
            f"| {' / '.join(fmt(agg['imp_mass'][m]) for m in 'qkvo')} "
            f"| {fmt(agg['exact_all'])} | {fmt(agg['exact_g'])} | {fmt(agg['exact_imp_only'])} |")
    gold = rows[0]["gold"] if rows else None
    # per (norm, loss): verdict frequencies over all p x C x seed runs
    by = defaultdict(list)
    for r in rows:
        by[(r["cfg"]["norm"], r["cfg"]["loss"])].append(r)
    lines.append("")
    lines.append("| norm | loss | runs | q or k important | v or o important | nothing important (= ACDC ∅) "
                 "| mean g q,k | mean g v,o | exact: g>0.5 masks | exact: all comps |")
    lines.append("|" + "---|" * 10)
    verd = {}
    for (nm, ls), rs in sorted(by.items()):
        n = len(rs)
        qk = sum(any(m in r["spd_important_matrices"] for m in "qk") for r in rs)
        vo = sum(any(m in r["spd_important_matrices"] for m in "vo") for r in rs)
        none = sum(not r["spd_important_matrices"] for r in rs)
        gqk = ms([r["matrix_importance"][m]["mean_g"] for r in rs for m in "qk"])
        gvo = ms([r["matrix_importance"][m]["mean_g"] for r in rs for m in "vo"])
        eg = ms([r["exact_g"][0] for r in rs])
        ea = ms([r["exact_all"][0] for r in rs])
        verd[f"{nm}|{ls}"] = dict(n=n, qk_important=qk, vo_important=vo, none_important=none,
                                  mean_g_qk=gqk, mean_g_vo=gvo, exact_g=eg, exact_all=ea)
        lines.append(f"| {nm} | {ls} | {n} | {qk}/{n} | {vo}/{n} | {none}/{n} | {gqk[0]:.1e} | {gvo[0]:.1e} "
                     f"| {fmt(eg)} | {fmt(ea)} |")
    out["_verdicts_by_norm_loss"] = verd
    return out, lines, errs, gold


def main():
    os.makedirs(RES, exist_ok=True)
    s1, l1, e1, rows1 = summarize_s1()
    nozd = [r for r in rows1 if r["cfg"]["units"] == "nozd"]
    sweep = [r for r in nozd if r["cfg"]["loss"] == "lmse" and r["cfg"]["init"] == "svd"
             and r["cfg"]["b_i"] == 1e-3]
    std_sweep = [r for r in sweep if r["cfg"]["norm"] == "std"]
    raw_sweep = [r for r in sweep if r["cfg"]["norm"] == "raw"]
    tiny = tiny_table(rows1)
    extra = dict(
        tiny16_all_runs=tiny,
        per_op_pr_std_sweep=per_op_table(std_sweep), per_op_pr_raw_sweep=per_op_table(raw_sweep),
        verdict_stability={
            "std sweep (12 runs: p x C x seed)": verdicts(std_sweep),
            "raw sweep (12 runs)": verdicts(raw_sweep),
            "all noZD runs (39)": verdicts(nozd),
        })
    json.dump(dict(groups=s1, errors=e1, n_runs=len(rows1), **extra),
              open(os.path.join(RES, "summary_s1.json"), "w"), indent=1, default=float)
    print("\n".join(l1))
    print("S1 errors:", e1)
    print("\nTINY-16 (all", len(rows1), "S1 runs; SPD as trained):")
    for k, v in tiny.items():
        print(f"  {k:28s} represented {v['frac_represented']:.2f}  important {v['frac_important']:.2f}  "
              f"median on-supp rel.err {v['median_onsupp_rel_err']:.2e}  min {v['min_onsupp_rel_err']:.2e}")
    for name, rr in (("std", std_sweep), ("raw", raw_sweep)):
        print(f"\nper-op slice P/R ({name} sweep):",
              {o: (fmt(v['prec']), fmt(v['rec'])) for o, v in per_op_table(rr).items()})
    print("\nVERDICT STABILITY")
    for g, vv in extra["verdict_stability"].items():
        print(" ", g)
        for k, v in vv.items():
            print(f"     {v:.2f}  {k}")
    if glob.glob(os.path.join(SCR, "s2", "*.json")):
        s2, l2, e2, gold = summarize_s2()
        json.dump(dict(groups=s2, errors=e2, gold=gold), open(os.path.join(RES, "summary_s2.json"), "w"),
                  indent=1, default=float)
        print("\n".join(l2))
        print("S2 errors:", e2)
    # compact per-run copies (drop the bulky per-component dumps) for the repo
    for sub in ("s1", "s2"):
        dst = os.path.join(RES, sub)
        os.makedirs(dst, exist_ok=True)
        for p in glob.glob(os.path.join(SCR, sub, "*.json")):
            r = json.load(open(p))
            for k in ("comp_stats", "comp_knockout"):
                r.pop(k, None)

            def rnd(x):
                if isinstance(x, float):
                    return float(f"{x:.4g}")
                if isinstance(x, dict):
                    return {k: rnd(v) for k, v in x.items()}
                if isinstance(x, list):
                    return [rnd(v) for v in x]
                return x
            json.dump(rnd(r), open(os.path.join(dst, os.path.basename(p)), "w"), default=float)


if __name__ == "__main__":
    main()
