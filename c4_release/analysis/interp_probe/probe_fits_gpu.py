"""fits-0.5B probe runner (GPU) — linear (softmax-regression) + MLP probes over
the 140-depth residual stream captured by capture_fits.py.

Linear probe here = full-batch Adam multinomial logistic regression on GPU
(mathematically the same linear probe as sklearn lbfgs; GPU because 140 depths
x 8 variables x 2560 dims is >1000 fits).  Protocol identical to probes.run_probe:
BY-PROGRAM split primary, random split control, untrained + chance + majority
baselines, and explicit n_train/n_test rows/programs in every record.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

SHM = "/dev/shm/interp_probe"
DEV = "cuda:1" if torch.cuda.is_available() and torch.cuda.device_count() > 1 \
    else ("cuda:0" if torch.cuda.is_available() else "cpu")


def nibble(y32, i):
    return ((y32 >> (4 * i)) & 0xF).astype(np.int64)


class TorchLogistic(torch.nn.Module):
    def __init__(self, d, K):
        super().__init__()
        self.lin = torch.nn.Linear(d, K)

    def forward(self, x):
        return self.lin(x)


def fit_linear_gpu(Xtr, ytr, K, iters=400, lr=0.05, wd=1e-4):
    net = TorchLogistic(Xtr.shape[1], K).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    for _ in range(iters):
        opt.zero_grad()
        loss = F.cross_entropy(net(Xtr), ytr)
        loss.backward()
        opt.step()
    return net


@torch.no_grad()
def acc(net, X, y):
    return float((net(X).argmax(-1) == y).float().mean())


def fit_mlp_gpu(Xtr, ytr, K, hidden=512, epochs=150, lr=1e-3):
    net = torch.nn.Sequential(torch.nn.Linear(Xtr.shape[1], hidden), torch.nn.GELU(),
                              torch.nn.Linear(hidden, K)).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    bs = 256
    for ep in range(epochs):
        perm = torch.randperm(len(Xtr), device=DEV)
        for i in range(0, len(Xtr), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            F.cross_entropy(net(Xtr[idx]), ytr[idx]).backward()
            opt.step()
    net.eval()
    return net


def main():
    torch.manual_seed(0)
    t = np.load(os.path.join(SHM, "fits_targets.npz"))
    X = np.load(os.path.join(SHM, "fits_resid.npy"), mmap_mode="r")
    N, D, H = X.shape
    prog, op, pre_pc, pre_ax, ax, sp, stk, pc = (
        t["prog"], t["op"], t["pre_pc"], t["pre_ax"], t["ax"], t["sp"],
        t["stk"], t["pc"])
    sp_depth = ((0x100 - (sp & 0xFF)) // 4) & 0xF
    vars_ = {
        "op": (np.minimum(op, 39).astype(np.int64), 40),
        "pre_pc": (np.minimum(pre_pc, 63).astype(np.int64), 64),
        "pc_next": (np.minimum(pc, 63).astype(np.int64), 64),
        "ax_nib0": (nibble(ax & 0xFF, 0), 16),
        "ax_nib1": (nibble(ax & 0xFF, 1), 16),
        "pre_ax_nib0": (nibble(pre_ax & 0xFF, 0), 16),
        "sp_depth": (sp_depth.astype(np.int64), 16),
        "stk_nib0": (nibble(stk & 0xFF, 0), 16),
    }
    rng = np.random.default_rng(0)
    progs = np.unique(prog)
    test_progs = rng.permutation(progs)[:max(1, len(progs) // 4)]
    te_mask = np.isin(prog, test_progs)
    idx = rng.permutation(N)
    n_te = N // 4
    te2, tr2 = idx[:n_te], idx[n_te:]

    mlp_depths = set(list(range(0, D, 8)) + [D - 1])
    res = {}
    # precompute per-depth standardized tensors once (fp32 GPU)
    for dep in range(D):
        Xd = np.asarray(X[:, dep, :], dtype=np.float32)
        mu, sd = Xd[~te_mask].mean(0), Xd[~te_mask].std(0) + 1e-6
        Xg = torch.from_numpy((Xd - mu) / sd).to(DEV)
        Xtr, Xte = Xg[~te_mask], Xg[te_mask]
        Xtr2, Xte2 = Xg[tr2], Xg[te2]
        del Xd
        for vname, (y, K) in vars_.items():
            yg = torch.from_numpy(y).to(DEV)
            ytr, yte = yg[~te_mask], yg[te_mask]
            ytr2, yte2 = yg[tr2], yg[te2]
            vals, counts = np.unique(y[te_mask], return_counts=True)
            rec = {"depth": dep,
                   "chance": round(1.0 / K, 4),
                   "majority": round(float(counts.max() / te_mask.sum()), 4),
                   "n_train": int((~te_mask).sum()), "n_test": int(te_mask.sum()),
                   "n_train_progs": int(len(progs) - len(test_progs)),
                   "n_test_progs": int(len(test_progs))}
            net = fit_linear_gpu(Xtr, ytr, K)
            rec["lin_crossp"] = round(acc(net, Xte, yte), 4)
            # untrained control (fixed seed)
            torch.manual_seed(1234)
            un = TorchLogistic(Xtr.shape[1], K).to(DEV)
            rec["untrained"] = round(acc(un, Xte, yte), 4)
            net2 = fit_linear_gpu(Xtr2, ytr2, K)
            rec["lin_random"] = round(acc(net2, Xte2, yte2), 4)
            if dep in mlp_depths:
                m = fit_mlp_gpu(Xtr, ytr, K)
                rec["mlp_crossp"] = round(acc(m, Xte, yte), 4)
                m2 = fit_mlp_gpu(Xtr2, ytr2, K)
                rec["mlp_random"] = round(acc(m2, Xte2, yte2), 4)
            res.setdefault(vname, []).append(rec)
        if dep % 10 == 0:
            print(f"depth {dep}/{D} done", flush=True)
    with open(os.path.join(SHM, "results_fits.json"), "w") as f:
        json.dump(res, f, indent=1)
    # quick summary
    for v, recs in res.items():
        fa = next((r["depth"] for r in recs if r["lin_crossp"] >= 0.95), None)
        print(f"{v}: lin_first@0.95={fa} final={recs[-1]['lin_crossp']} "
              f"best={max(r['lin_crossp'] for r in recs)}")


if __name__ == "__main__":
    main()
