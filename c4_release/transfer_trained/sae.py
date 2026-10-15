#!/usr/bin/env python3
"""5. Small SAE on the best layer's residual stream; test carry-feature alignment."""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, os
from train_addition import TinyAdder, encode, ND, DEV
from battery import model, make_data, full_seq, ANS, cache_acts

HERE = os.path.dirname(os.path.abspath(__file__))
torch.manual_seed(2); np.random.seed(2)
DICT = 256
LAYER = int(os.environ.get("SAE_LAYER", "1"))  # 1 = post-L1 residual

a, b = make_data(20000, 55)
seqs = [full_seq(ai, bi) for ai, bi in zip(a, b)]
caches, _, xs = cache_acts(seqs[:16000])
caches_te, _, xs_te = cache_acts(seqs[16000:])
X = caches[LAYER][:, ANS - 1:ANS + ND].reshape(-1, 128).float()
Xte = caches_te[LAYER][:, ANS - 1:ANS + ND].reshape(-1, 128).float()

# carry labels at each answer position
def carries(a, b):
    A = np.array([[int(c) for c in str(x).zfill(ND)[::-1]] for x in a])
    B = np.array([[int(c) for c in str(x).zfill(ND)[::-1]] for x in b])
    out = np.zeros((len(a), ND + 1), dtype=np.int64)
    c = np.zeros(len(a), dtype=np.int64)
    for k in range(ND):
        c = (A[:, k] + B[:, k] + c) // 10
        out[:, k + 1] = c
    return out
C = carries(a[:16000], b[:16000]).reshape(-1)
Cte = carries(a[16000:], b[16000:]).reshape(-1)

# mean-centered SAE (with dead-feature resampling-lite)
mu = X.mean(0, keepdim=True)
Xc = X - mu; Xte_c = Xte - mu
W = torch.randn(128, DICT, device=DEV) / np.sqrt(128)
b_dec = torch.zeros(128, device=DEV)
W.requires_grad_(); b_dec.requires_grad_()
opt = torch.optim.Adam([W, b_dec], lr=1e-3)
l1 = 0.05
for it in range(4000):
    i = torch.randperm(len(Xc), device=DEV)[:2048]
    x = Xc[i]
    z = F.relu(x @ W)
    recon = z @ W.T + b_dec
    loss = ((recon - x) ** 2).sum(-1).mean() + l1 * z.sum(-1).mean()
    opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    z_te = F.relu(Xte_c.to(DEV) @ W).cpu()
    # carry-feature alignment: per feature, AUC of |activation| vs carry==1
    Cte_t = torch.tensor(Cte)
    aucs = {}
    for f in range(DICT):
        act = z_te[:, f]
        pos = act[Cte_t == 1]; neg = act[Cte_t == 0]
        if len(pos) < 50 or len(neg) < 50: continue
        # AUC via rank statistic
        ranks = act.argsort().argsort().float() + 1
        r_pos = ranks[Cte_t == 1].sum()
        n1 = len(pos); n0 = len(neg)
        auc = (r_pos - n1 * (n1 + 1) / 2) / (n1 * n0)
        aucs[f] = auc.item()
best = sorted(aucs.items(), key=lambda kv: -abs(kv[1] - 0.5))[:10]
print("recon MSE:", (((F.relu(Xte_c.to(DEV) @ W) @ W.T + b_dec) - Xte_c.to(DEV)) ** 2).sum(-1).mean().item(),
      "| raw var:", Xte_c.pow(2).sum(-1).mean().item())
print("top |AUC-0.5| carry-aligned SAE features (feature, AUC):")
for f, auc in best: print(f"  f{f}: AUC={auc:.3f}")
json_out = {"recon_mse": None, "top_features": best}
import json; json.dump({str(k): v for k, v in aucs.items()}, open(os.path.join(HERE, "sae_aucs.json"), "w"))
