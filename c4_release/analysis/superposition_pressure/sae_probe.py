# sae_probe.py — dictionaries vs probes in the SUPERPOSED vs CLEAN regime, plus
# residual-stream superposition geometry.
#
# Per selected model, on the FINAL residual stream (after the last block, pre-lnf
# — same site as already_clean/sae_width.py) at answer positions k in {1,2,4}:
#  * SAE trained on 60k activations drawn from the model's OWN training task mix
#    (natural distribution; rare tasks stay rare). Configs:
#       relu_l1_3e-3 : EXACT already_clean protocol (unit-norm decoder, L1 3e-3,
#                      8d atoms, 3000 steps, lr 1e-3, bs 2048)
#       relu_l1_3e-2 : 10x sparser
#       topk8        : TopK SAE, k=8 (modern standard), 8d atoms
#  * per task t, its binary intermediate y_t (common.binary_factor), evaluated on
#    task-t samples only (balanced fresh eval, 2000/task):
#       best single-atom AUC (+ that atom's task purity = share of its activation
#       mass on task t), linear-probe AUC (logreg on 4000 separate task-t samples),
#       best raw residual-dim AUC, best final-layer MLP-neuron AUC.
#  * geometry (k=2): per-task within-task PCA dims for 90% variance, sum/d
#    (= superposition ratio: >1 means tasks must share residual dims), mean
#    |cos| between different tasks' factor directions (class-mean difference)
#    vs the random-direction baseline sqrt(2/(pi d)).
#
# usage: CUDA_VISIBLE_DEVICES=1 python sae_probe.py --group K8_d16_L2 --models 0,3
import os, sys, json, argparse, time
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (ND, EQ_POS, ANS_POS, forward, make_batch, slice_model, factors_np, binary_factor,
                    DEV, HERE)

torch.set_num_threads(12)
RES = os.path.join(HERE, "results")
N_TRAIN, N_EVAL, N_PROBE = 60000, 2000, 4000
KS = [1, 2, 4]


class SAE:
    """ReLU-L1 SAE identical to already_clean/sae_width.py (or TopK if topk>0)."""

    def __init__(self, d, Kd, l1=3e-3, steps=3000, lr=1e-3, bs=2048, seed=0, topk=0):
        g = torch.Generator().manual_seed(seed)
        self.We = torch.randn(Kd, d, generator=g) / d ** 0.5
        self.be = torch.zeros(Kd)
        self.Wd = torch.randn(d, Kd, generator=g) / Kd ** 0.5
        self.bd = torch.zeros(d)
        self.l1, self.steps, self.lr, self.bs, self.topk = l1, steps, lr, bs, topk

    def _z(self, x, We, be):
        z = torch.relu(x @ We.T + be)
        if self.topk:
            v, i = z.topk(self.topk, -1)
            z = torch.zeros_like(z).scatter_(-1, i, v)
        return z

    def fit(self, X):
        X = X.to(DEV).float()
        self.bd = X.mean(0).clone()
        ps = [p.to(DEV).requires_grad_(True) for p in [self.We, self.be, self.Wd, self.bd]]
        We, be, Wd, bd = ps
        opt = torch.optim.Adam(ps, lr=self.lr)
        g = torch.Generator().manual_seed(0)
        n = X.shape[0]
        torch.backends.cuda.matmul.allow_tf32 = True     # SAE TRAINING only; encode/eval in fp32
        for step in range(self.steps):
            x = X[torch.randint(0, n, (min(self.bs, n),), generator=g).to(DEV)]
            z = self._z(x, We, be)
            rec = z @ Wd.T + bd
            loss = ((rec - x) ** 2).mean() + (0.0 if self.topk else self.l1 * z.mean())
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                Wd.data = Wd.data / Wd.data.norm(dim=0, keepdim=True).clamp(min=1e-8)
        torch.backends.cuda.matmul.allow_tf32 = False
        self.We, self.be, self.Wd, self.bd = (p.detach() for p in ps)
        return self

    @torch.no_grad()
    def encode(self, X):
        return self._z(X.to(DEV).float(), self.We, self.be)


SAE_CFGS = {"relu_l1_3e-3": dict(l1=3e-3), "relu_l1_3e-2": dict(l1=3e-2), "topk8": dict(topk=8)}


def auc(y, s):
    a = roc_auc_score(y, s)
    return max(a, 1 - a)


def best_col_auc(y, Z):
    """max over columns of single-column AUC (vectorized rank AUC). Z (n, m) numpy."""
    from scipy.stats import rankdata
    y = np.asarray(y).astype(bool)
    n1, n0 = y.sum(), (~y).sum()
    keep = Z.std(0) > 1e-9
    if keep.sum() == 0 or n1 == 0 or n0 == 0:
        return 0.5, -1
    R = rankdata(Z[:, keep], axis=0)
    a = (R[y].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)
    a = np.maximum(a, 1 - a)
    j = int(np.argmax(a))
    return float(a[j]), int(np.flatnonzero(keep)[j])


@torch.no_grad()
def collect(p, L, tids, tasks, gen):
    toks = make_batch(tids, tasks, gen)
    R, Mx = [], []
    for i in range(0, toks.shape[0], 4096):
        c = {}
        forward(p, toks[None, i:i + 4096, :-1], L, cache=c)
        R.append(c[f"L{L-1}_resid"][0][:, ANS_POS].cpu())
        Mx.append(c[f"L{L-1}_act"][0][:, ANS_POS].cpu())
    return toks.cpu().numpy(), torch.cat(R), torch.cat(Mx)


def run_model(p, cfg):
    tasks = cfg["tasks"]; K = len(tasks); L = cfg["layers"]; d = cfg["d"]
    gen = torch.Generator(device=DEV).manual_seed(2024)
    probs = torch.tensor(cfg["probs"], device=DEV, dtype=torch.float)
    tr_ids = torch.multinomial(probs, N_TRAIN, replacement=True, generator=gen)
    _, Rtr, _ = collect(p, L, tr_ids, tasks, gen)
    ev_ids = torch.arange(K, device=DEV).repeat_interleave(N_EVAL)
    tk_ev, Rev, Mev = collect(p, L, ev_ids, tasks, gen)
    pr_ids = torch.arange(K, device=DEV).repeat_interleave(N_PROBE)
    tk_pr, Rpr, _ = collect(p, L, pr_ids, tasks, gen)
    ev_t = ev_ids.cpu().numpy(); pr_t = pr_ids.cpu().numpy()
    ys_ev, ys_pr = {}, {}
    for i, t in enumerate(tasks):
        m = ev_t == i
        ys_ev[t] = binary_factor(t, factors_np(t, tk_ev[m, 1:7], tk_ev[m, 7:13], tk_ev[m, 14:20]))
        m = pr_t == i
        ys_pr[t] = binary_factor(t, factors_np(t, tk_pr[m, 1:7], tk_pr[m, 7:13], tk_pr[m, 14:20]))
    out = dict(per_k={})
    for k in KS:
        Xtr = Rtr[:, k]; Xev = Rev[:, k].numpy(); Xpr = Rpr[:, k].numpy(); Mk = Mev[:, k].numpy()
        res = dict(sae={}, probe={}, raw_resid={}, raw_mlp={})
        for t in tasks:
            i = tasks.index(t)
            y = ys_ev[t][:, k]; ypr = ys_pr[t][:, k]
            if y.min() == y.max() or ypr.min() == ypr.max():
                continue
            me, mp = ev_t == i, pr_t == i
            lr = LogisticRegression(max_iter=2000).fit(Xpr[mp], ypr)
            res["probe"][t] = auc(y, lr.decision_function(Xev[me]))
            res["raw_resid"][t] = best_col_auc(y, Xev[me])[0]
            res["raw_mlp"][t] = best_col_auc(y, Mk[me])[0]
        for name, kw in SAE_CFGS.items():
            sae = SAE(d, 8 * d, **kw).fit(Xtr)
            Z = sae.encode(torch.tensor(Xev)).cpu().numpy()
            rec = Z @ sae.Wd.T.cpu().numpy() + sae.bd.cpu().numpy()
            r2 = 1 - ((rec - Xev) ** 2).sum() / ((Xev - Xev.mean(0)) ** 2).sum()
            l0 = float((Z > 0).sum(1).mean()); alive = float((Z > 0).any(0).mean())
            per = {}
            mass = np.abs(Z)
            for t in res["probe"]:
                i = tasks.index(t); me = ev_t == i
                a, j = best_col_auc(ys_ev[t][:, k], Z[me])
                pur = float(mass[me, j].sum() / max(mass[:, j].sum(), 1e-12)) if j >= 0 else None
                per[t] = dict(best_atom_auc=a, purity=pur)
            res["sae"][name] = dict(per_task=per, recon_r2=float(r2), l0=l0, alive_frac=alive)
        out["per_k"][f"k{k}"] = res
    # geometry at k=2
    k = 2
    X = Rev[:, k].numpy().astype(np.float64)
    dims, dirs = {}, {}
    for i, t in enumerate(tasks):
        m = ev_t == i
        Xt = X[m] - X[m].mean(0)
        ev = np.linalg.svd(Xt, compute_uv=False) ** 2
        cum = np.cumsum(ev) / ev.sum()
        dims[t] = int(np.searchsorted(cum, 0.90) + 1)
        y = ys_ev[t][:, k]
        if y.min() != y.max():
            v = X[m][y == 1].mean(0) - X[m][y == 0].mean(0)
            dirs[t] = v / (np.linalg.norm(v) + 1e-12)
    cosv = [abs(float(dirs[a] @ dirs[b])) for ia, a in enumerate(dirs) for b in list(dirs)[ia + 1:]]
    out["geometry_k2"] = dict(dims90=dims, sum_dims_over_d=sum(dims.values()) / d,
                              mean_abs_cos_factor_dirs=float(np.mean(cosv)) if cosv else None,
                              random_baseline=float(np.sqrt(2 / (np.pi * d))))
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
    path = os.path.join(RES, f"sae_{args.group}.json")
    allr = json.load(open(path)) if os.path.exists(path) else {}
    for m in ms:
        cfg = cfgs[m]; t0 = time.time()
        r = run_model(slice_model(P, m), cfg)
        name = f"{args.group}_{cfg['sparsity']}_s{cfg['seed']}"
        r.update(cfg={k: cfg[k] for k in ("K", "d", "layers", "sparsity", "seed", "probs", "tasks")},
                 eval={t: tr["models"][m]["eval"][t]["exact_match"] for t in cfg["tasks"]}, secs=round(time.time() - t0, 1))
        allr[name] = r
        json.dump(allr, open(path, "w"), indent=1)
        k2 = r["per_k"]["k2"]
        print(f"{name} ({r['secs']}s) k=2 probe={ {t: round(v, 3) for t, v in k2['probe'].items()} }", flush=True)
        print(f"   sae(protocol) best-atom={ {t: round(v['best_atom_auc'], 3) for t, v in k2['sae']['relu_l1_3e-3']['per_task'].items()} } "
              f"r2={k2['sae']['relu_l1_3e-3']['recon_r2']:.3f}", flush=True)
        print(f"   geometry {r['geometry_k2']}", flush=True)


if __name__ == "__main__":
    main()
