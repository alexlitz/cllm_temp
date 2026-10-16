# summarize.py — headline tables from results/*.json (prints markdown-ish
# tables used in docs/INTERP_TRANSCODERS.md; writes results/summary.json).
from __future__ import annotations

import json
import os
from collections import defaultdict

import numpy as np

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
OPS = ["ADD", "SUB", "MUL", "EQ", "AND4", "OR4", "XOR4", "DIV", "MOD", "LT", "SHL", "SHR"]


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def fam(r):
    m = "topk" if r["method"].startswith("topk") else "l1"
    return m


def main():
    S = {}
    tc = load("sweep_tc.json")
    sae = load("sweep_sae.json")
    keys = ["frac_aligned63", "frac_aligned_mlp25", "frac_aligned_live18",
            "frac_dedicated_live18", "frac_aligned_groups12", "tiny_aligned63"]
    print("== Q1 ALIGNMENT (mean / max over runs) ==")
    rows = defaultdict(list)
    if tc:
        for r in tc:
            rows[("TC" + ("-skip" if r["skip"] else ""), r["norm"], fam(r))].append(r)
    if sae:
        for r in sae:
            rows[(f"SAE({r['site']})", r["norm"], fam(r))].append(r)
    S["q1"] = {}
    for k, rs in sorted(rows.items()):
        v = np.array([[r[kk] for kk in keys] for r in rs])
        S["q1"]["|".join(k)] = dict(n=len(rs), mean=dict(zip(keys, v.mean(0).round(4).tolist())),
                                    max=dict(zip(keys, v.max(0).round(4).tolist())))
        print(f"{'|'.join(k):22s} n={len(rs):3d} " + " ".join(
            f"{kk.replace('frac_', '')}={v[:, i].mean():.3f}/{v[:, i].max():.3f}" for i, kk in enumerate(keys)))
    if tc:
        print("\n== Q1 knee? TC std: frac_aligned_live18 / groups12 by K (mean over methods+seeds) ==")
        S["q1_by_K"] = {}
        for skip in (False, True):
            for norm in ("std", "raw"):
                byK = defaultdict(list)
                for r in tc:
                    if r["skip"] == skip and r["norm"] == norm:
                        byK[r["K"]].append((r["frac_aligned_live18"], r["frac_aligned_groups12"],
                                            r["frac_aligned63"], r["dead"] / r["K"], r["fvu_support"]))
                line = {K: np.array(v).mean(0).round(4).tolist() for K, v in sorted(byK.items())}
                S["q1_by_K"][f"skip={skip}|{norm}"] = line
                print(f" skip={int(skip)} {norm}: " + "  ".join(
                    f"K{K}: live18={v[0]:.3f} grp={v[1]:.3f} al63={v[2]:.3f} dead={v[3]:.2f} fvu={v[4]:.2e}"
                    for K, v in line.items()))
        print("\n== per-unit best |corr| over ALL TC runs vs ALL SAE runs ==")
        best_tc = defaultdict(float)
        best_tc_std = defaultdict(float)
        for r in tc:
            for u, c in r["per_unit_corr"].items():
                best_tc[u] = max(best_tc[u], c)
                if r["norm"] == "std":
                    best_tc_std[u] = max(best_tc_std[u], c)
        best_g = defaultdict(float)
        for r in tc:
            for u, c in r["per_group_corr"].items():
                best_g[u] = max(best_g[u], c)
        best_sae = {s: defaultdict(float) for s in ("h", "x1")}
        if sae:
            for r in sae:
                for u, c in r["per_unit_corr"].items():
                    best_sae[r["site"]][u] = max(best_sae[r["site"]][u], c)
        S["per_unit_best"] = {u: dict(tc=round(best_tc[u], 4), sae_h=round(best_sae["h"][u], 4),
                                      sae_x1=round(best_sae["x1"][u], 4)) for u in best_tc}
        S["per_group_best_tc"] = {g: round(v, 4) for g, v in best_g.items()}
        for u in best_tc:
            print(f"  {u:12s} TC={best_tc[u]:.3f}  SAE(h)={best_sae['h'][u]:.3f}  SAE(x1)={best_sae['x1'][u]:.3f}")
        print("  groups (TC best):", S["per_group_best_tc"])

        print("\n== Q3 FIDELITY: per-op byte-exact (mean over K/method/seed; [best config]) ==")
        S["q3"] = {}
        for skip in (False, True):
            for norm in ("std", "raw"):
                for var in ("fid", "fid_refit"):
                    rs = [r for r in tc if r["skip"] == skip and r["norm"] == norm]
                    if not rs:
                        continue
                    ex = np.array([[r[var]["exact"][o] for o in OPS] for r in rs])
                    best = max(rs, key=lambda r: r[var]["mlp_ops_mean"])
                    k = f"skip={skip}|{norm}|{var}"
                    S["q3"][k] = dict(mean={o: round(float(x), 4) for o, x in zip(OPS, ex.mean(0))},
                                      max={o: round(float(x), 4) for o, x in zip(OPS, ex.max(0))},
                                      best_cfg=dict(K=best["K"], method=best["method"], seed=best["seed"],
                                                    exact=best[var]["exact"]),
                                      err_med_dT_median={o: float(np.median([r[var]["err_med_dT"][o] for r in rs]))
                                                         for o in rs[0][var]["err_med_dT"]},
                                      err_rms_offsupport_median=float(np.median([r[var]["err_rms_offsupport"] for r in rs])),
                                      err_rms_support_median=float(np.median([r[var]["err_rms_support"] for r in rs])))
                    print(f" {k:28s} " + " ".join(f"{o}={x:.2f}" for o, x in zip(OPS, ex.mean(0)))
                          + f" | maxMLP={max(r[var]['mlp_ops_mean'] for r in rs):.3f}")
    tiny = load("tiny_units.json")
    if tiny:
        S["q2_units"] = [dict(unit=r["unit"], absmax=r["series_absmax"], nonzero=r["h_nonzero_75k"],
                              verdict=r["verdict"][:20]) for r in tiny["a_units"]]
        S["q2_precision"] = tiny["b_precision"]
        print("\n== Q2 transcoder variants (mean over seeds) ==")
        agg = defaultdict(list)
        for r in tiny["cd_transcoders"]:
            agg[(r["skip"], r["precision"], r["loss"])].append(r)
        S["q2_variants"] = {}
        for k, rs in agg.items():
            d = {}
            for var in ("trained", "refit_fp64"):
                d[var] = dict(
                    exact={o: round(float(np.mean([r[var]["exact"][o] for r in rs])), 4) for o in OPS},
                    add_bytes=np.mean([r[var]["byte_correct"]["ADD"] for r in rs], 0).round(4).tolist(),
                    sub_bytes=np.mean([r[var]["byte_correct"]["SUB"] for r in rs], 0).round(4).tolist(),
                    corr_add_b0=round(float(np.max([r[var]["tiny_unit_corr"]["add_b0"]["corr"] for r in rs])), 4),
                    corr_sub_b0=round(float(np.max([r[var]["tiny_unit_corr"]["sub_b0"]["corr"] for r in rs])), 4))
            S["q2_variants"][f"skip={k[0]}|{k[1]}|{k[2]}"] = d
            t, f = d["trained"], d["refit_fp64"]
            print(f" skip={int(k[0])} {k[1]} {k[2]:8s} trained ADD={t['exact']['ADD']:.2f} bytes={t['add_bytes']} "
                  f"AND4={t['exact']['AND4']:.2f} | refit ADD={f['exact']['ADD']:.2f} SUB={f['exact']['SUB']:.2f} "
                  f"bytes={f['add_bytes']} | corr(add_b0)<={t['corr_add_b0']:.3f} corr(sub_b0)<={t['corr_sub_b0']:.3f}")
    att = load("attribution.json")
    if att:
        print("\n== Q4 ATTRIBUTION GRAPHS vs zero-patch ACDC gold (mean F1 over seeds) ==")
        S["q4"] = {"READ_head": att["READ_head"]}
        cfgs = defaultdict(list)
        for k, v in att.items():
            if k == "READ_head":
                continue
            name = k.rsplit("_s", 1)[0]
            var = k.rsplit("_", 1)[-1] if k.endswith("fp64") else "trained"
            cfgs[(k.split("_s")[0] if False else name.replace("_refit", ""), "refit" if "refit" in k else "trained")].append(v)
        for (name, var), vs in sorted(cfgs.items()):
            agg = {kk: round(float(np.mean([v["_aggregate"][kk] for v in vs])), 4) for kk in vs[0]["_aggregate"]}
            perop = {o: {lvl: round(float(np.mean([v[o][lvl]["F1"] for v in vs])), 3)
                         for lvl in ("input_level", "path_level", "unit_level", "path_level_ge50pct")}
                     for o in OPS}
            v1 = {o: {kk: round(float(np.mean([v[o]["V1_input_knockout"]["kept_vs_output_changes"][kk]
                                                for v in vs if "V1_input_knockout" in v[o]])), 3)
                      for kk in ("P", "R")}
                  for o in OPS if any("V1_input_knockout" in v[o] for v in vs)}
            v1rel = {o: float(np.median([v[o]["V1_input_knockout"]["median_rel_err_graph_vs_real"]
                                         for v in vs if "V1_input_knockout" in v[o]]))
                     for o in OPS if any("V1_input_knockout" in v[o] for v in vs)}
            v1tc = {o: float(np.median([v[o]["V1_input_knockout"]["median_rel_err_graph_vs_replacement"]
                                        for v in vs if "V1_input_knockout" in v[o]]))
                    for o in OPS if any("V1_input_knockout" in v[o] for v in vs)}
            v2 = {o: (round(float(np.median([v[o]["V2_feature_vs_unit_ablation"]["median_rel_err"]
                                              for v in vs if "V2_feature_vs_unit_ablation" in v[o]])), 4),
                      round(float(np.mean([v[o]["V2_feature_vs_unit_ablation"]["sign_agree"]
                                           for v in vs if "V2_feature_vs_unit_ablation" in v[o]])), 3))
                  for o in OPS if any("V2_feature_vs_unit_ablation" in v[o] for v in vs)}
            xor = dict(label_attr=[v["XOR4"].get("xor_feature_label_signed_attr") for v in vs],
                       direct_kept=[v["XOR4"].get("xor_direct_bit_paths_kept_frac") for v in vs],
                       no_direct=[v["XOR4"].get("xor_prompts_with_no_direct_path_frac") for v in vs],
                       share=[v["XOR4"]["attribution_share"] for v in vs])
            mapped = [v["_n_features_mapped"] for v in vs]
            S["q4"][f"{name}|{var}"] = dict(aggregate=agg, per_op_F1=perop, V1_kept_vs_matters=v1,
                                            V1_median_relerr_vs_real=v1rel, V1_median_relerr_vs_replacement=v1tc,
                                            V2=v2, xor=xor, n_mapped=mapped,
                                            claimed_inputs_union={o: vs[0][o]["claimed_inputs_union"] for o in OPS},
                                            share={o: vs[0][o]["attribution_share"] for o in OPS})
            print(f" {name:28s} {var:7s} mapped={mapped} " + " ".join(f"{kk}={vv}" for kk, vv in agg.items()))
            for o in OPS:
                print(f"     {o:5s} F1 in/path/unit/path50={list(perop[o].values())} "
                      f"V1 kept P/R={v1.get(o)} relerr real={v1rel.get(o, float('nan')):.2e} "
                      f"repl={v1tc.get(o, float('nan')):.2e} V2={v2.get(o)}")
            print(f"     XOR: {xor}")
    tl = load("tuned_lens.json")
    if tl:
        S["q5"] = tl
    with open(os.path.join(RES, "summary.json"), "w") as f:
        json.dump(S, f, indent=1, default=str)
    print("saved summary.json")


if __name__ == "__main__":
    main()
