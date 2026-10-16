# aggregate.py — build the report tables from results/{train,census,sae}_*.json.
# Writes results/summary.json and results/tables.md.
# usage: python aggregate.py
import os, sys, json, glob, gzip
from collections import defaultdict, Counter
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
sys.path.insert(0, HERE)
from common import TASK_SETS, task_status2, shortcut_em

SP_ORDER = ["uniform", "zipf1", "zipf2"]
LB_CLASSES = ["dedicated", "shared", "mixing"]
ALL_CLASSES = ["inert", "quiet", "redundant", "dedicated", "shared", "mixing"]
SEL_CLASSES = ["mono", "mixed", "multi_shared", "multi_poly", "weak", "inert"]


def ms(v, pct=True, nd=0):
    v = [x for x in v if x is not None and not (isinstance(x, float) and np.isnan(x))]
    if not v:
        return "—"
    f = 100 if pct else 1
    m, s = np.mean(v) * f, np.std(v) * f
    if len(v) == 1:
        return f"{m:.{nd}f}"
    return f"{m:.{nd}f}±{s:.{nd}f}"


def load():
    train, census, sae = {}, {}, {}
    for f in glob.glob(os.path.join(RES, "train_K*_d*_L2.json")):
        D = json.load(open(f))
        for m in D["models"]:
            train[(m["K"], m["d"], m["sparsity"], m["seed"])] = m
    for f in glob.glob(os.path.join(RES, "census_K*_d*_L2.json")):
        for s in json.load(open(f)):
            c = s["cfg"]
            census[(c["K"], c["d"], c["sparsity"], c["seed"])] = s
    for f in glob.glob(os.path.join(RES, "sae_K*_d*_L2.json")):
        for name, r in json.load(open(f)).items():
            c = r["cfg"]
            sae[(c["K"], c["d"], c["sparsity"], c["seed"])] = r
    return train, census, sae


def components(corr, S, thr, use_abs=False):
    """Same rule as census.n_functions, returning the component id per task.
    corr entries are None where the swap direction was invalid. use_abs: treat a
    sign-flipped function (corr ~ -1) as the SAME function (sensitivity variant)."""
    parent = {i: i for i in S}

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for a in range(len(S)):
        for b in range(a + 1, len(S)):
            i, j = S[a], S[b]
            v = [x for x in (corr[i][j], corr[j][i]) if x is not None and not np.isnan(x)]
            if v and (abs(np.mean(v)) if use_abs else np.mean(v)) >= thr:
                parent[find(i)] = find(j)
    return {i: find(i) for i in S}


def dce_classes(K, d, delta, sp="*"):
    """Re-classify with a GRADED load-bearing criterion: LB_t iff the tmean ablation
    raises task-t answer CE by >= delta nats/token (sees redundancy-masked effects
    that never flip an argmax). Returns per-model dicts."""
    out = []
    for f in sorted(glob.glob(os.path.join(RES, "neurons", f"K{K}_d{d}_L2_{sp}_s*.json.gz"))):
        if "_long" in f: continue
        c = Counter()
        units = json.load(gzip.open(f, "rt"))["units"]
        for u in units:
            lb = [i for i, x in enumerate(u["dce_tmean"]) if x >= delta]
            if not lb:
                c["nonLB"] += 1
            elif len(lb) == 1:
                c["dedicated"] += 1
            else:
                c["mixing" if len(set(components(u["corr"], lb, 0.5).values())) >= 2 else "shared"] += 1
        c["n"] = len(units)
        out.append(c)
    return out


def abs_corr_mixing_share(K, d):
    """Mixing share of LB neurons when sign-flipped functions count as the same."""
    out = []
    for f in glob.glob(os.path.join(RES, "neurons", f"K{K}_d{d}_L2_*.json.gz")):
        if "_long" in f: continue
        mix = nlb = 0
        for u in json.load(gzip.open(f, "rt"))["units"]:
            lb = u["lb_tmean"]
            if not lb: continue
            nlb += 1
            if len(lb) >= 2 and len(set(components(u["corr"], lb, 0.5, use_abs=True).values())) >= 2:
                mix += 1
        if nlb: out.append(mix / nlb)
    return out


def cells(keys):
    out = defaultdict(list)
    for k in keys:
        out[k[:3]].append(k)
    return out


def main():
    train, census, sae = load()
    md = []
    summary = dict(frontier={}, census={}, sparsity={}, sae={}, partial={})
    # ------------------------------------------------------------ A. accuracy frontier
    md.append("## A. Accuracy frontier (greedy exact-match, 1000 fresh samples/task; mean over seeds)\n")
    md.append("Cell = solved/partial/failed task counts (mean over seeds) and mean EM over tasks.\n")
    C = cells(train.keys())
    Ks = sorted({k[0] for k in C}); ds = sorted({k[1] for k in C})
    md.append("| K | sparsity | " + " | ".join(f"d={d}" for d in ds) + " |")
    md.append("|---|---|" + "---|" * len(ds))
    for K in Ks:
        for sp in SP_ORDER:
            row = []
            for d in ds:
                ks = C.get((K, d, sp))
                if not ks:
                    row.append("—"); continue
                st = [Counter(task_status2(t, train[k]["eval"][t]["exact_match"]) for t in train[k]["tasks"]) for k in ks]
                em = [np.mean([train[k]["eval"][t]["exact_match"] for t in train[k]["tasks"]]) for k in ks]
                s = np.mean([x["solved"] for x in st]); p = np.mean([x["partial"] for x in st]); f = np.mean([x["failed"] for x in st])
                row.append(f"{s:.1f}/{p:.1f}/{f:.1f} ({np.mean(em):.2f})")
                summary["frontier"][f"K{K}_d{d}_{sp}"] = dict(solved=s, partial=p, failed=f, mean_em=float(np.mean(em)),
                                                               n_seeds=len(ks))
            if any(C.get((K, d, sp)) for d in ds):
                md.append(f"| {K} | {sp} | " + " | ".join(row) + " |")
    md.append("")
    # per-task EM for K=8 uniform and zipf2
    for sp in ["uniform", "zipf2"]:
        md.append(f"\n### Per-task exact-match, K=8 {sp} (mean over 3 seeds; zipf ranks are seed-specific)\n")
        tasks = TASK_SETS[8]
        md.append("| d | " + " | ".join(tasks) + " |")
        md.append("|---|" + "---|" * len(tasks))
        for d in ds:
            ks = C.get((8, d, sp))
            if not ks: continue
            md.append(f"| {d} | " + " | ".join(f"{np.mean([train[k]['eval'][t]['exact_match'] for k in ks]):.2f}" for t in tasks) + " |")
    # ------------------------------------------------------------ B. census
    CC = cells(census.keys())
    md.append("\n## B. Selectivity census (already_clean definitions), FINAL MLP layer, % of neurons (mean±sd over seeds)\n")
    md.append("| K | sparsity | d | acc (mean EM) | mono | mixed (within-task) | multi_shared | multi_poly | weak | inert |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for K in Ks:
        for sp in SP_ORDER:
            for d in ds:
                ks = CC.get((K, d, sp))
                if not ks: continue
                L = census[ks[0]]["cfg"]["layers"]
                vals = {c: [census[k][f"sel_L{L-1}"].get(c, 0.0) for k in ks] for c in SEL_CLASSES}
                acc = np.mean([np.mean([census[k]["eval"][t]["exact_match"] for t in census[k]["cfg"]["tasks"]]) for k in ks])
                md.append(f"| {K} | {sp} | {d} | {acc:.2f} | " + " | ".join(ms(vals[c]) for c in SEL_CLASSES) + " |")
                summary["census"].setdefault(f"K{K}_d{d}_{sp}", {})["sel_final"] = {c: float(np.mean(v)) for c, v in vals.items()}
    md.append("\n## C. Causal census (task-mean ablation, PRIMARY), ALL MLP neurons, % of neurons; last column = mixing share of load-bearing (LB) neurons\n")
    md.append("| K | sparsity | d | acc | inert | quiet | redundant | dedicated | shared | MIXING | mixing/LB | mixing/LB (zero-abl) |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for K in Ks:
        for sp in SP_ORDER:
            for d in ds:
                ks = CC.get((K, d, sp))
                if not ks: continue
                fr = {c: [census[k]["causal_tmean_Lall"].get(c, 0) / census[k]["n_units"] for k in ks] for c in ALL_CLASSES}
                mlb = []; mlbz = []
                for k in ks:
                    c = census[k]["causal_tmean_Lall"]; n = sum(c.get(x, 0) for x in LB_CLASSES)
                    mlb.append(c.get("mixing", 0) / n if n else np.nan)
                    c = census[k]["causal_zero_Lall"]; n = sum(c.get(x, 0) for x in LB_CLASSES)
                    mlbz.append(c.get("mixing", 0) / n if n else np.nan)
                acc = np.mean([np.mean([census[k]["eval"][t]["exact_match"] for t in census[k]["cfg"]["tasks"]]) for k in ks])
                md.append(f"| {K} | {sp} | {d} | {acc:.2f} | " + " | ".join(ms(fr[c]) for c in ALL_CLASSES) +
                          f" | {ms(mlb)} | {ms(mlbz)} |")
                e = summary["census"].setdefault(f"K{K}_d{d}_{sp}", {})
                e["causal_tmean_frac"] = {c: float(np.mean(v)) for c, v in fr.items()}
                e["mixing_share_of_LB_tmean"] = float(np.nanmean(mlb)); e["mixing_share_of_LB_zero"] = float(np.nanmean(mlbz))
                e["mixing_share_of_LB_tmean_seeds"] = [float(x) for x in mlb]
    # ------------------------------------------------------------ D. sensitivity
    md.append("\n## D. Sensitivity of the mixing share of LB neurons (pooled over sparsities and seeds; mean±sd over models)\n")
    md.append("| K | d | mean #LB (primary) / #neurons | " + " | ".join(["tmean τ=.002 c=.5", "tmean τ=.01 c=.3", "**tmean τ=.01 c=.5 (PRIMARY)**", "tmean τ=.01 c=.7",
                                      "tmean τ=.05 c=.5", "zero τ=.01 c=.5", "tmean τ=.01 k0-corr .5", "tmean τ=.01 rho≥.5",
                                      "tmean τ=.01 abs-corr .5 (sign-flip=same)"]) + " |")
    md.append("|---|---|---|" + "---|" * 9)
    skeys = ["tmean_tau0.002_corr0.5", "tmean_tau0.01_corr0.3", "tmean_tau0.01_corr0.5", "tmean_tau0.01_corr0.7",
             "tmean_tau0.05_corr0.5", "zero_tau0.01_corr0.5", "tmean_tau0.01_corrk0_0.5", "tmean_tau0.01_rho0.5"]
    for K in [k for k in Ks if k > 1]:
        for d in ds:
            ks = [k for k in census if k[0] == K and k[1] == d]
            if not ks: continue
            row = []
            for sk in skeys:
                v = []
                for k in ks:
                    s = census[k]["sensitivity"].get(sk)
                    if s and s["n_lb"]:
                        v.append(s["mixing"] / s["n_lb"])
                row.append(ms(v))
            row.append(ms(abs_corr_mixing_share(K, d)))
            nlb = [census[k]["sensitivity"]["tmean_tau0.01_corr0.5"]["n_lb"] for k in ks]
            md.append(f"| {K} | {d} | {np.mean(nlb):.0f} / {census[ks[0]]['n_units']} | " + " | ".join(row) + " |")
    md.append("\n### Graded load-bearing criterion (ΔCE under tmean ablation ≥ δ nats/token): sees effects that redundancy keeps below an argmax flip\n")
    md.append("| K | d | δ | % neurons LB≥1 task | % neurons dedicated | % neurons shared | % neurons MIXING | mixing share of LB |")
    md.append("|---|---|---|---|---|---|---|---|")
    for K in [k for k in Ks if k > 1]:
        for d in ds:
            for delta in (0.001, 0.01):
                cs = dce_classes(K, d, delta)
                if not cs: continue
                fr = lambda key: [c[key] / c["n"] for c in cs]
                lbn = [(c["dedicated"] + c["shared"] + c["mixing"]) for c in cs]
                share = [c["mixing"] / n for c, n in zip(cs, lbn) if n > 0]
                md.append(f"| {K} | {d} | {delta} | {ms([n / c['n'] for c, n in zip(cs, lbn)])} | {ms(fr('dedicated'))} | "
                          f"{ms(fr('shared'))} | {ms(fr('mixing'))} | {ms(share)} |")
                summary.setdefault("dce_classes", {})[f"K{K}_d{d}_delta{delta}"] = dict(
                    lb=float(np.mean([n / c["n"] for c, n in zip(cs, lbn)])), mixing=float(np.mean(fr("mixing"))),
                    mixing_share=float(np.mean(share)) if share else None, n_models=len(cs))
    # ------------------------------------------------------------ E. per-task: sparsity + partial regime
    md.append("\n## E. Per-task allocation vs task frequency (K>1; tmean; tasks with ≥1 LB neuron)\n")
    rows = []
    for k, s in census.items():
        K, d, sp, seed = k
        if K == 1: continue
        tasks = s["cfg"]["tasks"]; probs = s["cfg"]["probs"]
        for i, t in enumerate(tasks):
            a = s["alloc_tmean"][t]
            st = task_status2(t, s["eval"][t]["exact_match"])
            rows.append(dict(K=K, d=d, sp=sp, seed=seed, task=t, p=probs[i], status=st, em=s["eval"][t]["exact_match"],
                             n_lb=a["n_lb"], ded=a["n_dedicated"], mix=a["n_mixing"], sh=a["n_shared"]))
    summary["per_task_rows"] = rows
    bins = [(0, 0.02), (0.02, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.35), (0.35, 0.6), (0.6, 1.01)]
    md.append("| task freq p_t | n (task-models) | solved/partial/failed | mean #LB neurons | dedicated share | shared share | MIXING share |")
    md.append("|---|---|---|---|---|---|---|")
    for lo, hi in bins:
        rr = [r for r in rows if lo <= r["p"] < hi]
        if not rr: continue
        st = Counter(r["status"] for r in rr)
        lbr = [r for r in rr if r["n_lb"] > 0]
        ded = [r["ded"] / r["n_lb"] for r in lbr]; sh = [r["sh"] / r["n_lb"] for r in lbr]; mx = [r["mix"] / r["n_lb"] for r in lbr]
        md.append(f"| [{lo:.2f},{hi:.2f}) | {len(rr)} | {st['solved']}/{st['partial']}/{st['failed']} | "
                  f"{np.mean([r['n_lb'] for r in rr]):.1f} | {ms(ded)} | {ms(sh)} | {ms(mx)} |")
        summary["sparsity"][f"{lo}-{hi}"] = dict(n=len(rr), solved=st["solved"], partial=st["partial"], failed=st["failed"],
                                                 dedicated=float(np.mean(ded)) if ded else None,
                                                 shared=float(np.mean(sh)) if sh else None,
                                                 mixing=float(np.mean(mx)) if mx else None)
    # within-model paired test: is a RARER task implemented with MORE mixing? (zipf models only)
    from scipy.stats import spearmanr
    md.append("\n### Within-model paired test (zipf1/zipf2 models, K≥4): Spearman ρ between task frequency p_t and the task's MIXING share of LB neurons (tasks with ≥3 LB neurons). Superposition theory predicts ρ < 0 (rarer → more superposed).\n")
    md.append("| K | sparsity | d | n models | mean ρ (all tasks) | #ρ<0 / #ρ>0 | mean ρ (solved tasks only) | #ρ<0 / #ρ>0 |")
    md.append("|---|---|---|---|---|---|---|---|")
    sp_tests = []
    for K in [k for k in Ks if k >= 4]:
        for sp in ["zipf1", "zipf2"]:
            for d in ds:
                mods = defaultdict(list)
                for r in rows:
                    if r["K"] == K and r["sp"] == sp and r["d"] == d:
                        mods[r["seed"]].append(r)
                if not mods: continue
                rho_all, rho_sol = [], []
                for seed, rr in mods.items():
                    a = [(r["p"], r["mix"] / r["n_lb"]) for r in rr if r["n_lb"] >= 3]
                    if len(a) >= 4 and len({x[1] for x in a}) > 1:
                        rho_all.append(spearmanr([x[0] for x in a], [x[1] for x in a])[0])
                    a = [(r["p"], r["mix"] / r["n_lb"]) for r in rr if r["n_lb"] >= 3 and r["status"] == "solved"]
                    if len(a) >= 4 and len({x[1] for x in a}) > 1:
                        rho_sol.append(spearmanr([x[0] for x in a], [x[1] for x in a])[0])
                sp_tests.append(dict(K=K, sp=sp, d=d, rho_all=rho_all, rho_solved=rho_sol))
                f = lambda v: (f"{np.mean(v):+.2f}", f"{sum(x < 0 for x in v)}/{sum(x > 0 for x in v)}") if v else ("—", "—")
                a1, b1 = f(rho_all); a2, b2 = f(rho_sol)
                md.append(f"| {K} | {sp} | {d} | {len(mods)} | {a1} | {b1} | {a2} | {b2} |")
    allr = [x for t in sp_tests for x in t["rho_all"]]
    sol = [x for t in sp_tests for x in t["rho_solved"]]
    if allr:
        md.append(f"\nPooled: all-task ρ mean {np.mean(allr):+.2f} ({sum(x < 0 for x in allr)} neg / {sum(x > 0 for x in allr)} pos of {len(allr)} models); "
                  f"solved-only ρ mean {np.mean(sol) if sol else float('nan'):+.2f} ({sum(x < 0 for x in sol)} neg / {sum(x > 0 for x in sol)} pos of {len(sol)}).\n")
    summary["sparsity_paired"] = sp_tests
    md.append("\n### By task status (K>1, all widths): how are SOLVED vs PARTIAL vs FAILED tasks implemented?\n")
    md.append("| status | n | mean #LB neurons | % with 0 LB neurons | dedicated share | shared share | MIXING share |")
    md.append("|---|---|---|---|---|---|---|")
    for st in ["solved", "partial", "failed"]:
        rr = [r for r in rows if r["status"] == st]
        if not rr: continue
        lbr = [r for r in rr if r["n_lb"] > 0]
        md.append(f"| {st} | {len(rr)} | {np.mean([r['n_lb'] for r in rr]):.1f} | {100*np.mean([r['n_lb']==0 for r in rr]):.0f}% | "
                  f"{ms([r['ded']/r['n_lb'] for r in lbr])} | {ms([r['sh']/r['n_lb'] for r in lbr])} | {ms([r['mix']/r['n_lb'] for r in lbr])} |")
        summary["partial"][st] = dict(n=len(rr), mean_lb=float(np.mean([r["n_lb"] for r in rr])),
                                      mixing=float(np.mean([r["mix"] / r["n_lb"] for r in lbr])) if lbr else None)
    # LB overlap vs independence
    md.append("\n## F. LB-set overlap between task pairs vs an independence null (ratio = |LB_i ∩ LB_j| / (|LB_i||LB_j|/U); tmean)\n")
    md.append("| K | sparsity | d | mean ratio over pairs | % pairs with ratio>1 |")
    md.append("|---|---|---|---|---|")
    for K in [k for k in Ks if k > 1]:
        for sp in SP_ORDER:
            for d in ds:
                ks = CC.get((K, d, sp))
                if not ks: continue
                rat = [v["ratio"] for k in ks for v in census[k]["lb_overlap_tmean"].values() if v["ratio"] is not None]
                if not rat: continue
                md.append(f"| {K} | {sp} | {d} | {np.mean(rat):.2f} | {100*np.mean([r > 1 for r in rat]):.0f}% |")
    # ------------------------------------------------------------ G. SAE vs probe
    if sae:
        md.append("\n## G. Dictionaries vs probes: final residual, one binary factor per task, AUC (mean over k in {1,2,4} and tasks)\n")
        md.append("HIDDEN = intermediate not equal to the output token (ADD carry, SUB borrow, DMUL prod>=10, PAR local parity, SMUL carry>0); "
                  "OUT-ALIGNED = factor equals / nearly equals the token being predicted (XOR bit, AND bit, CMP a_k<b_k). "
                  "bestSAE = best single atom over 3 SAE configs (protocol relu-L1 3e-3, relu-L1 3e-2, TopK-8).\n")
        md.append("| K | sparsity | d | seed | mean EM | HIDDEN: probe | HIDDEN: SAE protocol | HIDDEN: best SAE | HIDDEN: best raw resid dim | HIDDEN: best MLP neuron | HIDDEN gap probe-bestSAE | OUT-ALIGNED: probe | OUT-ALIGNED: best SAE | best-atom task purity (protocol, hidden) | recon R2 (protocol) | sum dims90 / d | mean abs cos of factor dirs (random) |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        HIDDEN = {"ADD", "SUB", "DMUL", "PAR", "SMUL"}
        for k in sorted(sae):
            r = sae[k]
            acc = defaultdict(list)
            r2 = []
            for kk, res in r["per_k"].items():
                for t, v in res["probe"].items():
                    grp = "h" if t in HIDDEN else "o"
                    a = [res["sae"][n]["per_task"][t]["best_atom_auc"] for n in ("relu_l1_3e-3", "relu_l1_3e-2", "topk8")]
                    acc[grp + "probe"].append(v); acc[grp + "s1"].append(a[0]); acc[grp + "sb"].append(max(a))
                    acc[grp + "rr"].append(res["raw_resid"][t]); acc[grp + "rm"].append(res["raw_mlp"][t])
                    pu = res["sae"]["relu_l1_3e-3"]["per_task"][t]["purity"]
                    if pu is not None: acc[grp + "pur"].append(pu)
                r2.append(res["sae"]["relu_l1_3e-3"]["recon_r2"])
            g = r["geometry_k2"]
            mem = np.mean(list(r["eval"].values()))
            f3 = lambda key: f"{np.mean(acc[key]):.3f}" if acc[key] else "-"
            gap = (np.mean(acc["hprobe"]) - np.mean(acc["hsb"])) if acc["hprobe"] else float("nan")
            cosv = g["mean_abs_cos_factor_dirs"]
            md.append(f"| {k[0]} | {k[2]} | {k[1]} | {k[3]} | {mem:.2f} | {f3('hprobe')} | {f3('hs1')} | {f3('hsb')} | {f3('hrr')} | {f3('hrm')} | "
                      f"{gap:+.3f} | {f3('oprobe')} | {f3('osb')} | {f3('hpur')} | {np.mean(r2):.3f} | {g['sum_dims_over_d']:.2f} | "
                      f"{'-' if cosv is None else round(cosv, 2)} ({g['random_baseline']:.2f}) |")
            summary["sae"][f"K{k[0]}_d{k[1]}_{k[2]}_s{k[3]}"] = dict(
                mean_em=float(mem), **{key: float(np.mean(v)) for key, v in acc.items()},
                hidden_gap=float(gap), recon_r2=float(np.mean(r2)), sum_dims_over_d=g["sum_dims_over_d"],
                cos=cosv, cos_rand=g["random_baseline"])
    # ------------------------------------------------------------ J. K axis (= per-task sparsity 1-1/K under uniform mixing)
    md.append("\n## J. The K axis at matched width (uniform mixing: each task active with p = 1/K)\n")
    md.append("final-layer mono / multi_poly from the selectivity census; mixing share of LB under the primary (argmax) and graded ΔCE≥0.001 criteria.\n")
    md.append("| d | K | p per task | mean EM | final mono | final multi_poly | mixing/LB (primary) | mixing/LB (ΔCE≥.001) | % neurons LB (ΔCE≥.001) |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for d in ds:
        for K in Ks:
            ks = CC.get((K, d, "uniform"))
            if not ks: continue
            L = census[ks[0]]["cfg"]["layers"]
            mono = [census[k][f"sel_L{L-1}"].get("mono", 0) for k in ks]
            mp = [census[k][f"sel_L{L-1}"].get("multi_poly", 0) for k in ks]
            mlb = []
            for k in ks:
                c = census[k]["causal_tmean_Lall"]; n = sum(c.get(x, 0) for x in LB_CLASSES)
                if n: mlb.append(c.get("mixing", 0) / n)
            em = np.mean([np.mean([census[k]["eval"][t]["exact_match"] for t in census[k]["cfg"]["tasks"]]) for k in ks])
            if K > 1:
                cs = dce_classes(K, d, 0.001, sp="uniform")
                share = [c["mixing"] / (c["dedicated"] + c["shared"] + c["mixing"]) for c in cs if (c["dedicated"] + c["shared"] + c["mixing"])]
                lbf = [(c["dedicated"] + c["shared"] + c["mixing"]) / c["n"] for c in cs]
                md.append(f"| {d} | {K} | {1/K:.3f} | {em:.2f} | {ms(mono)} | {ms(mp)} | {ms(mlb) if mlb else '—'} | {ms(share)} | {ms(lbf)} |")
            else:
                md.append(f"| {d} | {K} | 1 | {em:.2f} | {ms(mono)} | (n/a) | (n/a: one task) | (n/a) | — |")
    # ------------------------------------------------------------ H. which task pairs get mixed / shared (K=8)
    md.append("\n## H. Which task pairs share a neuron as ONE function vs as DIFFERENT functions (K=8, all widths/sparsities/seeds; tmean LB pairs)\n")
    tasks8 = TASK_SETS[8]
    same = np.zeros((8, 8)); diff = np.zeros((8, 8))
    nfun = Counter()
    for f in [x for x in glob.glob(os.path.join(RES, "neurons", "K8_d*_L2_*.json.gz")) if "_long" not in x]:
        D = json.load(gzip.open(f, "rt"))
        for u in D["units"]:
            lb = u["lb_tmean"]
            if len(lb) < 2: continue
            comp = components(u["corr"], lb, 0.5)
            nfun[len(set(comp.values()))] += 1
            for a in range(len(lb)):
                for b in range(a + 1, len(lb)):
                    i, j = lb[a], lb[b]
                    (same if comp[i] == comp[j] else diff)[i, j] += 1
    if nfun:
        md.append(f"Distinct functions per multi-task LB neuron: {dict(sorted(nfun.items()))}\n")
        md.append("| pair | #neurons: same function | #neurons: different functions | %different |")
        md.append("|---|---|---|---|")
        pairs = sorted(((same[i, j] + diff[i, j], i, j) for i in range(8) for j in range(i + 1, 8)), reverse=True)
        for tot, i, j in pairs:
            if tot == 0: continue
            md.append(f"| {tasks8[i]}-{tasks8[j]} | {int(same[i, j])} | {int(diff[i, j])} | {100 * diff[i, j] / tot:.0f}% |")
        summary["pair_mixing_K8"] = {f"{tasks8[i]}-{tasks8[j]}": dict(same=int(same[i, j]), diff=int(diff[i, j]))
                                     for _, i, j in pairs}
        summary["n_functions_K8"] = dict(nfun)
    # ------------------------------------------------------------ I. selectivity x causal cross-tab (does 'looks polysemantic' = 'is causally mixing'?)
    md.append("\n## I. Does LOOKING polysemantic (selectivity) mean BEING causally mixing? K>1, all neurons, pooled over seeds+sparsities\n")
    md.append("Rows: selectivity class (multi_poly = selective in ≥2 engaged tasks with ≥2 distinct functions). Cells: % of that row's neurons in each causal (tmean) class.\n")
    for K in [k for k in Ks if k > 1]:
        md.append(f"\n**K={K}**\n")
        md.append("| d | sel class | n | non-LB (inert/quiet/redundant) | dedicated | shared | MIXING |")
        md.append("|---|---|---|---|---|---|---|")
        for d in ds:
            files = [x for x in glob.glob(os.path.join(RES, "neurons", f"K{K}_d{d}_L2_*.json.gz")) if "_long" not in x]
            if not files: continue
            tab = defaultdict(Counter)
            for f in files:
                for u in json.load(gzip.open(f, "rt"))["units"]:
                    tab[u["sel_class"]][u["causal_tmean"]] += 1
            for sc in ["multi_poly", "multi_shared", "mono", "mixed"]:
                c = tab.get(sc)
                if not c: continue
                n = sum(c.values())
                nl = c["inert"] + c["quiet"] + c["redundant"]
                md.append(f"| {d} | {sc} | {n} | {100*nl/n:.0f}% | {100*c['dedicated']/n:.0f}% | {100*c['shared']/n:.0f}% | {100*c['mixing']/n:.0f}% |")
                summary.setdefault("crosstab", {})[f"K{K}_d{d}_{sc}"] = dict(c)
    open(os.path.join(RES, "tables.md"), "w").write("\n".join(md) + "\n")
    json.dump(summary, open(os.path.join(RES, "summary.json"), "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
