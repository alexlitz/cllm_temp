# census.py — per-neuron SELECTIVITY + CAUSAL + TASK-SWAP census for every
# model in a trained group (see train_grid.py), on BALANCED fresh eval sets.
#
# (a) SELECTIVITY (same definitions as analysis/already_clean/census.py, applied
#     WITHIN each task): eta^2 of the post-GELU MLP activation by each of the
#     task's ground-truth factors at each answer position k (mean over k);
#     dominant factor, margin. Thresholds identical: mono = eta1>=0.30 and
#     margin>=0.15; mixed = eta1>=0.30, small margin; inert = eta1<0.10 and
#     causal sum<0.005; weak = rest. A task counts for a neuron only if the
#     neuron is ENGAGED there (within-task variance >= 10% of its max over tasks).
#     For K=1 this reduces EXACTLY to already_clean's verdict.
# (b) CAUSAL, two ablations, teacher-forced, at every answer-predicting position:
#       zero  : activation <- 0                      (already_clean's protocol)
#       tmean : activation <- its mean for (task, k)  (removes only the WITHIN-
#               task variation = the factor information; keeps the task-conditional
#               mean, so pure "bias"/task-identity roles are NOT counted)
#     per task: newly-wrong answer-token rate (base_ok & ~ok) and delta-CE.
#     Load-bearing (LB) for task t iff newly-wrong rate >= TAU (1% of tokens).
# (c) TASK-SWAP: replace the task token t1 -> t2 keeping operands and answer
#     prefix (in-distribution directions only: never decimal operands under a
#     binary-task token). Two statistics per neuron and ordered pair:
#       corr : Pearson correlation (over samples, per k, mean over k) between the
#              neuron's activation under t1's token and under t2's token on the
#              SAME inputs. Affine-invariant: a neuron computing the same function
#              of the inputs with a task-dependent gain/offset keeps corr ~1;
#              one that computes a DIFFERENT function under t2 has low corr.
#       rho  : mean squared activation change / pooled activation variance
#              (task-MODULATION magnitude; conflates gain/offset with re-purposing
#              — the pilot showed a_k-tuned neurons with rho>1, so rho is secondary).
#     (Needed because "dominant factor" NAMES differ across tasks even for one
#     shared input feature: a_k+b_k is 's' in ADD, 'dlt'-correlated in SUB...)
#
# CLASSES:
#   inert      : LB for 0 tasks, no engaged-task eta1 >= 0.10
#   redundant  : LB for 0 tasks, selective (engaged eta1 >= 0.30)  [copies]
#   quiet      : LB for 0 tasks, otherwise
#   dedicated  : LB for exactly 1 task                             [partition]
#   shared     : LB for >=2 tasks, all LB tasks see ONE function (swap-corr >= C_MIX) [one feature, many users]
#   mixing     : LB for >=2 tasks that split into >=2 distinct functions        [causally polysemantic:
#                the neuron's within-task variation is needed by >=2 tasks AND it
#                computes a different function of the same inputs in each]
# PRIMARY = tmean ablation + swap-corr (C_MIX=0.5). The rho-based variant and
# zero-ablation variant are reported as sensitivity analyses. (Design note: the
# pre-pilot draft used rho as the arbiter; it was replaced by corr after a
# 2-model pilot, before the grid was run, for the reason above.)
#
# usage: CUDA_VISIBLE_DEVICES=1 python census.py --group K8_d16_L2 [--models 0,1]
import os, sys, json, gzip, argparse, time
from collections import Counter
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (TASKS, ND, EQ_POS, ANS_POS, TASK_TOK0, BINARY_TASKS, forward, make_batch, slice_model,
                    factors_np, DEV, HERE)

torch.set_num_threads(12)
N_SEL, N_ABL, N_SW = 3000, 1000, 300
ETA_MONO, MARGIN_MONO, INERT_ETA = 0.30, 0.15, 0.10
INERT_CAUSAL_SUM = 0.005   # already_clean: causal_total (SUM over answer digits) < 0.005
ENGAGE = 0.10
TAU = 0.01            # LB threshold: >=1% of the task's answer tokens newly wrong
TAUS = [0.002, 0.005, 0.01, 0.02, 0.05]   # sensitivity
C_MIX = 0.5
CS = [0.3, 0.5, 0.7]
RHO_MIX = 0.5
RHOS = [0.25, 0.5, 1.0]
RES = os.path.join(HERE, "results")


def balanced(tasks, n, seed):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    tid = torch.arange(len(tasks), device=DEV).repeat_interleave(n)
    return tid, make_batch(tid, tasks, gen)


@torch.no_grad()
def acts_at_ans(p, toks, L, bs=4096):
    """post-GELU acts at the 6 answer-predicting positions, all layers concatenated:
    returns (N, ND, L*4d) float32 on DEV."""
    outs = []
    for i in range(0, toks.shape[0], bs):
        c = {}
        forward(p, toks[None, i:i + bs, :-1], L, cache=c)
        outs.append(torch.cat([c[f"L{l}_act"][0][:, ANS_POS] for l in range(L)], -1))
    return torch.cat(outs)


def eta2_batch(X, g, nlev):
    """X (n, U) float64, g (n,) long in [0, nlev). Returns eta^2 per unit (U,)."""
    mu = X.mean(0)
    tot = ((X - mu) ** 2).sum(0)
    oh = F.one_hot(g, nlev).double()
    cnt = oh.sum(0)
    sums = oh.T @ X
    keep = cnt > 0
    means = sums[keep] / cnt[keep, None]
    between = (cnt[keep, None] * (means - mu) ** 2).sum(0)
    return torch.where(tot > 1e-12, between / tot.clamp(min=1e-30), torch.zeros_like(tot))


def selectivity(p, tasks, L, seed=4242):
    tid, toks = balanced(tasks, N_SEL, seed)
    A = acts_at_ans(p, toks, L).double()                    # (N, ND, U)
    tk = toks.cpu().numpy()
    U = A.shape[-1]
    per_task = {}
    mu = torch.zeros(len(tasks), ND, U, device=DEV)
    for i, t in enumerate(tasks):
        m = (tid == i)
        Xt = A[m]                                           # (n, ND, U)
        mu[i] = Xt.mean(0).float()
        mi = m.cpu().numpy()
        fac = factors_np(t, tk[mi, 1:7], tk[mi, 7:13], tk[mi, 14:20])
        etas = {}
        for f, arr in fac.items():
            g_all = torch.tensor(arr - arr.min(), device=DEV)
            nlev = int(g_all.max().item()) + 1
            etas[f] = torch.stack([eta2_batch(Xt[:, k], g_all[:, k], nlev) for k in range(ND)], 0)  # (ND, U)
        var_t = Xt.var(0).mean(0)                           # (U,) mean over k of within-task var
        per_task[t] = dict(eta={f: v.mean(0).cpu().numpy() for f, v in etas.items()},
                           best_k={f: v.argmax(0).cpu().numpy() for f, v in etas.items()},
                           var=var_t.cpu().numpy())
    task_eta = torch.stack([eta2_batch(A[:, k], tid, len(tasks)) for k in range(ND)]).mean(0).cpu().numpy()
    pooled_var = A.var(0).mean(0).cpu().numpy()             # pooled over tasks, mean over k
    pooled_var0 = A[:, 0].var(0).cpu().numpy()              # pooled over tasks, k=0 only
    # shuffled-label chance eta^2 (k=3, every factor, all units)
    rng = np.random.default_rng(999)
    chance = {}
    for i, t in enumerate(tasks):
        m = (tid == i); Xt = A[m][:, 3]
        mi = m.cpu().numpy()
        fac = factors_np(t, tk[mi, 1:7], tk[mi, 7:13], tk[mi, 14:20])
        vals = []
        for f, arr in fac.items():
            g = arr[:, 3] - arr[:, 3].min(); rng.shuffle(g)
            g = torch.tensor(g, device=DEV)
            vals.append(float(eta2_batch(Xt, g, int(g.max()) + 1).mean()))
        chance[t] = float(np.mean(vals))
    return per_task, task_eta, (pooled_var, pooled_var0), chance, mu


@torch.no_grad()
def causal(p, tasks, L, mu, seed=555):
    """Returns dict mode -> (err (U,K), dce (U,K)) for mode in {zero, tmean}, + base acc."""
    tid, toks = balanced(tasks, N_ABL, seed)
    x = toks[:, :-1]; gold = toks[:, EQ_POS + 1:]
    n = x.shape[0]
    d4 = p["l0.W1"].shape[-1]
    K = len(tasks); U = L * d4

    def run(xx, um=None):
        return forward(p, xx[None], L, unit_mask=um, mask_pos=ANS_POS)[0][:, ANS_POS]   # (N, ND, V)

    lg0 = run(x)
    base_ok = (lg0.argmax(-1) == gold)
    base_ce = F.cross_entropy(lg0.transpose(1, 2), gold, reduction="none")      # (N, ND)
    # per-task averaging as a matmul with a normalized task one-hot (no host syncs in the loop)
    Tn = F.one_hot(tid, K).double()
    Tn = Tn / Tn.sum(0, keepdim=True)                                          # (n, K)
    acc_gpu = {m: (torch.zeros(U, K, device=DEV, dtype=torch.float64), torch.zeros(U, K, device=DEV, dtype=torch.float64)) for m in ("zero", "tmean")}
    d = p["emb"].shape[-1]
    G = max(1, min(64, int(48000 * min(1.0, 64 / d)) // n))   # memory scales with d (d=128 OOM'd at 48k seqs)
    for l in range(L):
        mul_t = mu[:, :, l * d4:(l + 1) * d4][tid]                # (n, ND, d4): each sample's (task, k) mean
        for j0 in range(0, d4, G):
            js = list(range(j0, min(d4, j0 + G)))
            g = len(js)
            xx = x.repeat(g, 1)
            keep = torch.ones(g, d4, device=DEV)
            keep[torch.arange(g), js] = 0.0
            keep = keep.repeat_interleave(n, 0)[None, :, None, :]                 # (1, g*n, 1, d4)
            for mode in ("zero", "tmean"):
                if mode == "zero":
                    um = {l: keep}
                else:
                    add = torch.zeros(g, n, ND, d4, device=DEV)
                    for gi, j in enumerate(js):
                        add[gi, :, :, j] = mul_t[:, :, j]
                    um = {l: (keep, add.reshape(1, g * n, ND, d4))}
                lg = run(xx, um)
                ok = (lg.argmax(-1) == gold.repeat(g, 1))
                ce = F.cross_entropy(lg.transpose(1, 2), gold.repeat(g, 1), reduction="none")
                newly = (base_ok.repeat(g, 1) & ~ok).float().mean(1).reshape(g, n)
                dc = (ce - base_ce.repeat(g, 1)).mean(1).reshape(g, n)
                eg, dg = acc_gpu[mode]
                eg[l * d4 + j0:l * d4 + j0 + g] = newly.double() @ Tn
                dg[l * d4 + j0:l * d4 + j0 + g] = dc.double() @ Tn
    out = {m: (v[0].double().cpu().numpy(), v[1].double().cpu().numpy()) for m, v in acc_gpu.items()}
    base_acc = [float(base_ok[tid == i].float().mean()) for i in range(K)]
    return out, base_acc


def swap_valid(tasks, i, j):
    """Swap direction i->j (task-i operands under task-j token) is in-distribution
    for task j unless i has decimal operands and j is a binary-operand task."""
    return not (tasks[i] not in BINARY_TASKS and tasks[j] in BINARY_TASKS)


@torch.no_grad()
def task_swap(p, tasks, L, pooled_var, pooled_var0, seed=777):
    """rho[i,j,u]: all answer positions (teacher-forced task-i prefix);
    rho0[i,j,u]: k=0 only (the '=' position: NO answer prefix, the task token
    is the only difference). NaN for off-distribution directions."""
    K = len(tasks)
    tid, toks = balanced(tasks, N_SW, seed)
    A0 = acts_at_ans(p, toks, L)                                  # (N, ND, U)
    U = A0.shape[-1]
    rho = np.full((K, K, U), np.nan); rho0 = np.full((K, K, U), np.nan)
    corr = np.full((K, K, U), np.nan); corr0 = np.full((K, K, U), np.nan)
    for i in range(K):
        m = tid == i
        base = A0[m].double()
        for j in range(K):
            if i == j or not swap_valid(tasks, i, j): continue
            tk = toks[m].clone()
            tk[:, 0] = TASK_TOK0 + TASKS.index(tasks[j])
            Aj = acts_at_ans(p, tk, L).double()
            dd = (Aj - base) ** 2
            rho[i, j] = dd.mean((0, 1)).cpu().numpy() / np.maximum(pooled_var, 1e-12)
            rho0[i, j] = dd[:, 0].mean(0).cpu().numpy() / np.maximum(pooled_var0, 1e-12)
            xc = base - base.mean(0); yc = Aj - Aj.mean(0)
            sx = (xc ** 2).sum(0); sy = (yc ** 2).sum(0)
            ok = (sx > 1e-10) & (sy > 1e-10)
            c = torch.where(ok, (xc * yc).sum(0) / (sx * sy).clamp(min=1e-30).sqrt(), torch.nan)   # (ND, U)
            corr[i, j] = torch.nanmean(c, 0).cpu().numpy()
            corr0[i, j] = c[0].cpu().numpy()
    return dict(rho=rho, rho0=rho0, corr=corr, corr0=corr0)


def pair_mean(mat, S):
    v = [mat[i][j] for i in S for j in S if i != j and not np.isnan(mat[i][j])]
    return float(np.mean(v)) if v else float("nan")


def n_functions(corr, S, thr):
    """Number of DISTINCT FUNCTIONS a neuron implements across the task set S:
    connected components of the graph on S with an edge (i,j) iff the symmetrized
    swap-correlation (mean of the valid, non-NaN directions) >= thr. Chaining
    merges components, so this is conservative (under-counts mixing)."""
    S = list(S)
    parent = {i: i for i in S}

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for a in range(len(S)):
        for b in range(a + 1, len(S)):
            i, j = S[a], S[b]
            v = [x for x in (corr[i][j], corr[j][i]) if not np.isnan(x)]
            if v and np.mean(v) >= thr:
                parent[find(i)] = find(j)
    return len({find(i) for i in S})


def is_mix(sw, S, crit, thr):
    """crit 'corr' (PRIMARY): mixing iff the neuron implements >=2 distinct functions
    over S (n_functions >= 2); crit 'rho': mixing iff mean rho over pairs >= thr."""
    if crit == "corr":
        return n_functions(sw["corr"], S, thr) >= 2
    v = pair_mean(sw["rho"], S)
    return (not np.isnan(v)) and v >= thr


def classify(units_eta, var, err_zero, err, sw, K, tau=TAU, crit="corr", thr=C_MIX):
    """Return (sel_class, causal_class, lb_set) for one neuron; `err` = the ablation
    used for the causal class, `err_zero` = zero-ablation (for the inert rule);
    sw = per-neuron swap stats {'corr': (K,K), 'rho': (K,K)}."""
    vmax = max(var) if max(var) > 0 else 1.0
    engaged = [i for i in range(K) if var[i] >= ENGAGE * vmax]
    eta1 = {i: units_eta[i]["eta1"] for i in engaged}
    sel = [i for i in engaged if eta1[i] >= ETA_MONO]
    lb = [i for i in range(K) if err[i] >= tau]
    max_eta_eng = max(eta1.values()) if eta1 else 0.0
    if max_eta_eng < INERT_ETA and max(err_zero) * ND < INERT_CAUSAL_SUM:
        sc = "inert"
    elif len(sel) == 0:
        sc = "weak"
    elif len(sel) == 1:
        sc = "mono" if units_eta[sel[0]]["margin"] >= MARGIN_MONO else "mixed"
    else:
        sc = "multi_poly" if is_mix(sw, sel, crit, thr) else "multi_shared"
    if len(lb) == 0:
        cc = "inert" if max_eta_eng < INERT_ETA else ("redundant" if len(sel) >= 1 else "quiet")
    elif len(lb) == 1:
        cc = "dedicated"
    else:
        cc = "mixing" if is_mix(sw, lb, crit, thr) else "shared"
    return sc, cc, lb


def census_model(p, cfg, L):
    tasks = cfg["tasks"]; K = len(tasks)
    t0 = time.time()
    per_task, task_eta, pooled_var, chance, mu = selectivity(p, tasks, L)
    cz, base_acc = causal(p, tasks, L, mu)
    U = cz["zero"][0].shape[0]; d4 = U // L
    if K > 1:
        SW = task_swap(p, tasks, L, *pooled_var)
    else:
        SW = {k: np.full((1, 1, U), np.nan) for k in ("rho", "rho0", "corr", "corr0")}
    units = []
    r4 = lambda a: [[None if np.isnan(v) else round(float(v), 4) for v in row] for row in a]
    for u in range(U):
        ue = []
        for i, t in enumerate(tasks):
            e = {f: float(v[u]) for f, v in per_task[t]["eta"].items()}
            r = sorted(e.items(), key=lambda kv: -kv[1])
            ue.append(dict(eta={f: round(v, 4) for f, v in e.items()}, dominant=r[0][0], eta1=r[0][1],
                           margin=r[0][1] - r[1][1], best_k=int(per_task[t]["best_k"][r[0][0]][u])))
        var = [float(per_task[t]["var"][u]) for t in tasks]
        ez = cz["zero"][0][u]; em = cz["tmean"][0][u]
        sw = {k: v[:, :, u] for k, v in SW.items()}
        sw0 = {"corr": sw["corr0"], "rho": sw["rho0"]}
        sc, cc_m, lb_m = classify(ue, var, ez, em, sw, K)
        _, cc_z, lb_z = classify(ue, var, ez, ez, sw, K)
        sens = {}
        for tau in TAUS:
            for c in CS:
                sens[f"tmean_tau{tau}_corr{c}"] = classify(ue, var, ez, em, sw, K, tau, "corr", c)[1]
                sens[f"zero_tau{tau}_corr{c}"] = classify(ue, var, ez, ez, sw, K, tau, "corr", c)[1]
                sens[f"tmean_tau{tau}_corrk0_{c}"] = classify(ue, var, ez, em, sw0, K, tau, "corr", c)[1]
            for rm in RHOS:
                sens[f"tmean_tau{tau}_rho{rm}"] = classify(ue, var, ez, em, sw, K, tau, "rho", rm)[1]
        sc_rho = classify(ue, var, ez, em, sw, K, TAU, "rho", RHO_MIX)[0]
        units.append(dict(layer=u // d4, unit=u % d4, per_task=ue, var=var, task_eta=float(task_eta[u]),
                          err_zero=[float(x) for x in ez], err_tmean=[float(x) for x in em],
                          dce_zero=[float(x) for x in cz["zero"][1][u]], dce_tmean=[float(x) for x in cz["tmean"][1][u]],
                          rho=r4(sw["rho"]), corr=r4(sw["corr"]), corr0=r4(sw["corr0"]),
                          sel_class=sc, sel_class_rho=sc_rho,
                          causal_tmean=cc_m, lb_tmean=lb_m, causal_zero=cc_z, lb_zero=lb_z, sens=sens))
    return dict(units=units, chance_eta2=chance, base_tok_acc=base_acc, secs=round(time.time() - t0, 1))


def summarize(res, cfg, L):
    units = res["units"]; tasks = cfg["tasks"]; K = len(tasks)
    out = dict(n_units=len(units))
    for lay in list(range(L)) + ["all"]:
        us = units if lay == "all" else [u for u in units if u["layer"] == lay]
        n = len(us)
        out[f"sel_L{lay}"] = {k: v / n for k, v in Counter(u["sel_class"] for u in us).items()}
        for mode in ("tmean", "zero"):
            out[f"causal_{mode}_L{lay}"] = dict(Counter(u[f"causal_{mode}"] for u in us))
    sens = {}
    for key in units[0]["sens"]:
        c = Counter(u["sens"][key] for u in units)
        sens[key] = dict(n_lb=c["dedicated"] + c["shared"] + c["mixing"], dedicated=c["dedicated"],
                         shared=c["shared"], mixing=c["mixing"])
    out["sensitivity"] = sens
    for mode in ("tmean", "zero"):
        alloc = {}
        for i, t in enumerate(tasks):
            lbu = [u for u in units if i in u[f"lb_{mode}"]]
            alloc[t] = dict(n_lb=len(lbu), n_dedicated=sum(1 for u in lbu if len(u[f"lb_{mode}"]) == 1),
                            n_mixing=sum(1 for u in lbu if u[f"causal_{mode}"] == "mixing"),
                            n_shared=sum(1 for u in lbu if u[f"causal_{mode}"] == "shared"))
        out[f"alloc_{mode}"] = alloc
        Ut = len(units); ov = {}
        for i in range(K):
            for j in range(i + 1, K):
                a = {(u["layer"], u["unit"]) for u in units if i in u[f"lb_{mode}"]}
                b = {(u["layer"], u["unit"]) for u in units if j in u[f"lb_{mode}"]}
                exp = len(a) * len(b) / Ut
                ov[f"{tasks[i]}-{tasks[j]}"] = dict(n_i=len(a), n_j=len(b), both=len(a & b), expected=round(exp, 3),
                                                    ratio=(len(a & b) / exp) if exp > 0 else None)
        out[f"lb_overlap_{mode}"] = ov
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True)
    ap.add_argument("--models", default=None)
    args = ap.parse_args()
    ck = torch.load(os.path.join(HERE, "ckpts", f"{args.group}.pt"), weights_only=False)
    cfgs = ck["cfgs"]; P = {k: v.to(DEV) for k, v in ck["params"].items()}
    tr = json.load(open(os.path.join(RES, f"train_{args.group}.json")))
    ms = range(len(cfgs)) if args.models is None else [int(x) for x in args.models.split(",")]
    os.makedirs(os.path.join(RES, "neurons"), exist_ok=True)
    allsum = []
    for m in ms:
        cfg = cfgs[m]; L = cfg["layers"]
        p = slice_model(P, m)
        res = census_model(p, cfg, L)
        summ = summarize(res, cfg, L)
        summ.update(cfg={k: cfg[k] for k in ("K", "d", "layers", "sparsity", "seed", "probs", "tasks")},
                    eval=tr["models"][m]["eval"], base_tok_acc=res["base_tok_acc"], chance_eta2=res["chance_eta2"])
        name = f"{args.group}_{cfg['sparsity']}_s{cfg['seed']}"
        with gzip.open(os.path.join(RES, "neurons", f"{name}.json.gz"), "wt") as fh:
            json.dump(dict(cfg=summ["cfg"], units=res["units"]), fh)
        allsum.append(dict(name=name, **summ))
        print(f"{name}: {res['secs']}s tmean={summ['causal_tmean_Lall']} zero={summ['causal_zero_Lall']} "
              f"sel_final={ {k: round(v, 2) for k, v in summ[f'sel_L{L-1}'].items()} }", flush=True)
    out = os.path.join(RES, f"census_{args.group}.json")
    if args.models is not None and os.path.exists(out):
        prev = {s["name"]: s for s in json.load(open(out))}
        for s in allsum: prev[s["name"]] = s
        allsum = list(prev.values())
    json.dump(allsum, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
