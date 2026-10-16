# sae_width.py — EXPERIMENT 3: dictionary cross-check at each width.
#
# Prior result (analysis/interp_sae, docs/INTERP_SAE.md): on the HAND-BUILT
# machine (perfectly clean by construction) standard dictionaries found no
# monosemanticity while the units were trivially legible — tooling made a
# clean machine look messy. Here: the same question on the TRAINED adder at
# each width. Train a ReLU SAE (same protocol as interp_sae: unit-norm decoder
# cols, L1, fp32 cuda:0) on the final residual stream at answer-predicting
# positions; measure (i) best single-atom carry AUC, (ii) best single-atom
# operand-digit AUC, vs (iii) a plain LINEAR PROBE on the same activations
# (the "right tool" control). Question: does the dictionary ever beat / match
# the neurons' own legibility, and does the answer change with width?
from __future__ import annotations
import os, sys, json
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Adder, make_batch, encode, features, DEV, ND, ANS_START
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
K = ND + 1
N_TRAIN, N_EVAL = 60000, 10000
DEV_T = DEV


def collect_resid(model, rng, n):
    a, b = make_batch(rng, n)
    feats = features(a, b)
    acts = {f"L{l}_resid": [] for l in range(model.n_layers)}
    B = 2048
    model.eval()
    with torch.no_grad():
        for i in range(0, n, B):
            xs = torch.tensor([encode(int(ai), int(bi)) for ai, bi in zip(a[i:i + B], b[i:i + B])], device=DEV)
            c = {}
            model(xs, c)
            for k in acts: acts[k].append(c[k][0].cpu())
    acts = {k: torch.cat(v) for k, v in acts.items()}
    return feats, acts


class SAE:
    def __init__(self, d, Kd, l1=3e-3, steps=3000, lr=1e-3, bs=2048, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.K = Kd
        self.We = torch.randn(Kd, d, generator=g) / d ** 0.5
        self.be = torch.zeros(Kd)
        self.Wd = torch.randn(d, Kd, generator=g) / Kd ** 0.5
        self.bd = torch.zeros(d)
        self.l1, self.steps, self.lr, self.bs = l1, steps, lr, bs

    def fit(self, X):
        X = X.to(DEV_T).float()
        self.bd = X.mean(0).clone()
        ps = [self.We, self.be, self.Wd, self.bd]
        ps = [p.to(DEV_T).requires_grad_(True) for p in ps]
        We, be, Wd, bd = ps
        opt = torch.optim.Adam(ps, lr=self.lr)
        g = torch.Generator().manual_seed(0)
        n = X.shape[0]
        for step in range(self.steps):
            idx = torch.randint(0, n, (min(self.bs, n),), generator=g)
            x = X[idx]
            z = torch.relu(x @ We.T + be)
            rec = z @ Wd.T + bd
            loss = ((rec - x) ** 2).mean() + self.l1 * z.mean()
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                Wd.data = Wd.data / Wd.data.norm(dim=0, keepdim=True).clamp(min=1e-8)
        self.We, self.be, self.Wd, self.bd = (p.detach().cpu() for p in ps)
        return self

    def encode(self, X):
        with torch.no_grad():
            X = X.to(DEV_T).float()
            return torch.relu(X @ self.We.T.to(DEV_T) + self.be.to(DEV_T)).cpu()


def binary_auc(y, s):
    auc = roc_auc_score(y, s)
    return max(auc, 1 - auc)


def run_width(d, L):
    model = Adder(d, L, 4).to(DEV)
    model.load_state_dict(torch.load(os.path.join(HERE, "ckpts", f"adder_d{d}_L{L}.pt"), weights_only=True))
    model.eval()
    feats_tr, acts_tr = collect_resid(model, np.random.default_rng(101), N_TRAIN)
    feats_ev, acts_ev = collect_resid(model, np.random.default_rng(202), N_EVAL)
    out = {}
    for lname in [f"L{l}_resid" for l in range(model.n_layers)] + ["final"]:
        if lname == "final":
            # final residual = post last block, pre lnf == same as L{n-1}_resid; use last-layer mlp too
            key = "final"
            # use residual after last block already covered; skip duplicate
            continue
        A_tr = acts_tr[lname]  # (n, T, d)
        A_ev = acts_ev[lname]
        res = {}
        for k in [1, 2, 4]:   # carry-in at answer positions (k=0 carry always 0)
            X_tr = A_tr[:, ANS_START - 1 + k].numpy()
            X_ev = A_ev[:, ANS_START - 1 + k].numpy()
            y_tr = feats_tr["c"][:, k]; y_ev = feats_ev["c"][:, k]
            # SAE on these positions
            sae = SAE(X_tr.shape[1], 8 * X_tr.shape[1]).fit(torch.tensor(X_tr))
            Z_ev = sae.encode(torch.tensor(X_ev)).numpy()  # (n, K)
            atom_aucs = [binary_auc(y_ev, Z_ev[:, j]) for j in range(Z_ev.shape[1]) if Z_ev[:, j].std() > 1e-9]
            best_atom = float(np.max(atom_aucs)) if atom_aucs else 0.5
            # linear probe control
            m = LogisticRegression(max_iter=1000).fit(X_tr, y_tr)
            probe_auc = binary_auc(y_ev, m.decision_function(X_ev))
            # best RAW NEURON control (the units themselves)
            # neurons are ~static per layer; single-dim AUC:
            neu_aucs = [binary_auc(y_ev, X_ev[:, j]) for j in range(X_ev.shape[1]) if X_ev[:, j].std() > 1e-9]
            best_neu = float(np.max(neu_aucs)) if neu_aucs else 0.5
            # reconstruction quality
            rec = sae.encode(torch.tensor(X_ev)) @ sae.Wd.T + sae.bd
            r2 = 1 - ((rec.numpy() - X_ev) ** 2).sum() / ((X_ev - X_ev.mean(0)) ** 2).sum()
            res[f"k{k}"] = dict(sae_best_atom_auc=best_atom, linear_probe_auc=float(probe_auc),
                                best_raw_neuron_auc=best_neu, sae_atoms=int(Z_ev.shape[1]),
                                active_atoms=int(np.mean((Z_ev > 0).any(0))), recon_r2=float(r2))
        out[lname] = res
        print(d, L, lname, json.dumps(res), flush=True)
    del model
    torch.cuda.empty_cache()
    return out


if __name__ == "__main__":
    all_out = {}
    for fn in sorted(os.listdir(os.path.join(HERE, "ckpts"))):
        if not fn.endswith(".pt"): continue
        d = int(fn.split("_d")[1].split("_")[0]); L = int(fn.split("_L")[1].split(".")[0])
        key = f"d{d}_L{L}"
        if os.path.exists(os.path.join(HERE, f"sae_{key}.json")):
            print("skip", key); continue
        all_out[key] = run_width(d, L)
        json.dump(all_out[key], open(os.path.join(HERE, f"sae_{key}.json"), "w"), indent=1)
