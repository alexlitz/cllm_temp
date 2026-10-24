# summarize2.py — aggregate sweep2.json + attribution2.json into the
# scorecard tables for docs/INTERP_2MLP.md  ->  results/summary2.json
from __future__ import annotations

import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def agg(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return dict(mean=round(float(np.mean(vals)), 4),
                max=round(float(np.max(vals)), 4),
                min=round(float(np.min(vals)), 4), n=len(vals))


def main():
    sweep = json.load(open(os.path.join(RES, "sweep2.json")))
    try:
        attr = json.load(open(os.path.join(RES, "attribution2.json")))
    except FileNotFoundError:
        attr = {}
    out = {}

    # ---------- sweep aggregation ----------
    by = defaultdict(list)
    for r in sweep:
        by[(r["machine"], r["mtype"])].append(r)
    tab = {}
    for (mach, mtype), rs in sorted(by.items()):
        tab[f"{mach}/{mtype}"] = dict(
            n_runs=len(rs),
            aligned_l1=agg([r.get("aligned_l1") for r in rs]),
            aligned_l2=agg([r.get("aligned_l2") for r in rs]),
            dedicated_l1=agg([r.get("dedicated_l1") for r in rs]),
            dedicated_l2=agg([r.get("dedicated_l2") for r in rs]),
            exact_out=agg([r["exact_out"] for r in rs]),
            exact_out_best=agg([max(x["exact_out"] for x in rs
                                    if x["seed"] == s)
                                for s in {x["seed"] for x in rs}]),
            exact_out_refit=agg([r["exact_out_refit"] for r in rs]),
            exact_r1=agg([r["exact_r1"] for r in rs]),
            exact_r1_refit=agg([r["exact_r1_refit"] for r in rs]),
            feat_unit_frac=agg([r["feat_class_frac"].get("unit", 0.0) for r in rs]),
            feat_group_frac=agg([r["feat_class_frac"].get("group", 0.0) for r in rs]),
            feat_merged_frac=agg([r["feat_class_frac"].get("merged", 0.0) for r in rs]),
        )
    out["per_machine_type"] = tab

    # by norm (the normalization-dependence table)
    for key, grouper in (("norm", lambda r: r["norm"]),
                         ("method", lambda r: r["method"]),
                         ("skip", lambda r: "skip" if r["skip"] else "noskip")):
        t = defaultdict(list)
        for r in sweep:
            t[(r["mtype"], grouper(r))].append(r)
        out[f"by_{key}"] = {f"{k[0]}/{k[1]}": dict(
            exact_out=agg([r["exact_out"] for r in rs]),
            exact_out_refit=agg([r["exact_out_refit"] for r in rs]),
            aligned_l1=agg([r.get("aligned_l1") for r in rs]),
            aligned_l2=agg([r.get("aligned_l2") for r in rs]),
            feat_unit_frac=agg([r["feat_class_frac"].get("unit", 0.0) for r in rs]),
            feat_merged_frac=agg([r["feat_class_frac"].get("merged", 0.0) for r in rs]),
        ) for (k0, k1), rs in sorted(t.items()) for k in [(k0, k1)]}

    # CLT cross-layer recovery
    clt = [r for r in sweep if r["mtype"] == "CLT"]
    out["clt"] = dict(
        l1_units_aligned=agg([r.get("clt_l1_units_aligned") for r in clt]),
        exact_r1_refit=agg([r["exact_r1_refit"] for r in clt]),
        exact_out_refit=agg([r["exact_out_refit"] for r in clt]),
        feat_merged_frac=agg([r["feat_class_frac"].get("merged", 0.0) for r in clt]),
        feat_unit_frac=agg([r["feat_class_frac"].get("unit", 0.0) for r in clt]))

    # best single config per machine/type (max exact_out_refit)
    best = {}
    for r in sweep:
        k = f"{r['machine']}/{r['mtype']}"
        if k not in best or r["exact_out_refit"] > best[k]["exact_out_refit"]:
            best[k] = dict(cfg=f"{r['norm']} {'skip' if r['skip'] else 'noskip'} "
                           f"{r['method']} K{r['K']} s{r['seed']}",
                           exact_out=round(r["exact_out"], 4),
                           exact_out_refit=round(r["exact_out_refit"], 4),
                           exact_r1=r["exact_r1"],
                           exact_r1_refit=r["exact_r1_refit"],
                           aligned_l1=r.get("aligned_l1"),
                           aligned_l2=r.get("aligned_l2"),
                           feat_class_frac=r["feat_class_frac"])
    out["best_config"] = best

    # ---------- illusion / invariance stats ----------
    ill = {}
    for (mach, mtype), rs in sorted(by.items()):
        lay = "aligned_l1" if mtype == "TC1" else "aligned_l2"
        ill[f"{mach}/{mtype}"] = dict(
            # aligned (>= half the layer's live units at corr>=.95) yet the
            # spliced replacement is NOT byte-exact on even 50% of tokens
            aligned_not_exact=agg(
                [1.0 if (r.get(lay, 0) >= 0.5 and r["exact_out"] < 0.5) else 0.0
                 for r in rs]),
            # byte-exact replacement (>= .99 after refit) whose dictionary
            # has NO unit-aligned feature majority
            exact_not_aligned=agg(
                [1.0 if (r["exact_out_refit"] >= 0.99
                         and r["feat_class_frac"].get("unit", 0) < 0.5) else 0.0
                 for r in rs]))
    out["illusion"] = ill
    # CLT representation invariance: is the merged-vs-true factorization
    # picked regardless of the objective?  (std vs raw x L1 vs TopK x skip)
    inv = {}
    for mach in sorted({r["machine"] for r in clt}):
        cfgs = defaultdict(list)
        for r in clt:
            if r["machine"] != mach:
                continue
            cfgs[(r["norm"], r["method"], r["skip"])].append(
                r["feat_class_frac"].get("merged", 0.0))
        means = {str(k): round(float(np.mean(v)), 4) for k, v in cfgs.items()}
        within = float(np.mean([np.std(v) for v in cfgs.values() if len(v) > 1]))
        across = float(np.std(list(means.values())))
        inv[mach] = dict(cfg_means=means,
                         std_within_config=round(within, 4),
                         std_across_configs=round(across, 4))
    out["clt_objective_invariance"] = inv

    # ---------- attribution aggregation ----------
    if attr:
        rows = defaultdict(list)
        for name, r in attr.items():
            if not name.endswith("_trained"):
                continue
            parts = name.split("_")
            mach, mtype = parts[0], parts[1]
            rows[(mach, mtype)].append(r)
        at = {}
        for (mach, mtype), rs in sorted(rows.items()):
            v1 = [r["V1_input_knockout"]["kept_vs_output_changes"] for r in rs
                  if "V1_input_knockout" in r]
            v2 = [r["V2_feature_vs_unit_ablation"] for r in rs
                  if "V2_feature_vs_unit_ablation" in r]
            d = dict(
                n_configs=len(rs),
                input_F1=agg([r["input_level"]["F1"] for r in rs]),
                path_F1=agg([r["path_level"]["F1"] for r in rs]),
                unit_F1=agg([r["unit_level"]["F1"] for r in rs]),
                unit_F1_lenient=agg([r["unit_level_lenient"]["F1"] for r in rs]),
                V1_P=agg([v["P"] for v in v1]), V1_R=agg([v["R"] for v in v1]),
                V2_sign_agree=agg([v["sign_agree"] for v in v2]),
                V2_median_rel_err=agg([v["median_rel_err"] for v in v2]),
                n_features_mapped=agg([r["n_features_mapped"] for r in rs]))
            if mtype == "TC2":
                d["cross_F1"] = agg([r["cross_edges"]["F1"] for r in rs])
                d["cross_R"] = agg([r["cross_edges"]["R"] for r in rs])
                d["phantom_edges"] = agg(
                    [float(r["phantom_operand_edges_n"]) for r in rs])
            at[f"{mach}/{mtype}"] = d
        out["attribution"] = at
        # CLT routing tables (mean over configs/seeds per machine)
        rt = defaultdict(lambda: defaultdict(list))
        for name, r in attr.items():
            if not name.endswith("_trained") or "routing_frac" not in r:
                continue
            parts = name.split("_")
            mach = parts[0]
            normtag = "raw" if "raw" in name else "std"
            for k, v in r["routing_frac"].items():
                rt[f"{mach}/{normtag}"][k].append(v)
        out["clt_routing"] = {k: {kk: round(float(np.mean(vv)), 4)
                                  for kk, vv in sorted(v.items())}
                              for k, v in rt.items()}

    with open(os.path.join(RES, "summary2.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("saved", os.path.join(RES, "summary2.json"))
    # console digest
    for k, v in tab.items():
        print(f"{k:10s} runs={v['n_runs']:3d} alL1={v['aligned_l1']['mean']:.2f} "
              f"alL2={v['aligned_l2']['mean']:.2f} "
              f"exact={v['exact_out']['mean']:.3f}/best={v['exact_out_best']['mean']:.3f} "
              f"refit={v['exact_out_refit']['mean']:.3f} "
              f"unit_frac={v['feat_unit_frac']['mean']:.2f} "
              f"merged_frac={v['feat_merged_frac']['mean']:.2f}")


if __name__ == "__main__":
    main()
