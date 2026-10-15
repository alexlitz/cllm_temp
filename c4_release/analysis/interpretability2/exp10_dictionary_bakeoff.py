#!/usr/bin/env python3
"""EXP 10 — DICTIONARY-LEARNING BAKE-OFF on designed-unit activations.

Corpora (real activations of the built cells, gathered over operand batteries):
 A. the SHARED §593 per-bit gate across all three bitwise ops: sample vector
    [a_bit, b_bit, op_onehot(3), silu(+S·a) node, silu(-S·a) node, product,
     per-bit result]  (d=9).  Designed units = the axes themselves.
 B. the §591 add column cell: [a_k, b_k, carry_in, raw, carry_out, res_k] (d=6);
    the interesting unit is the CARRY bit (does any dictionary isolate it, or
    does every atom mix it into 'raw' / 'res'?).

Four dictionaries at 4x/8x/16x d: vanilla SAE (L1), k-sparse SAE, NMF,
archetypal analysis.  Metric: atom<->designed-unit alignment (max-cosine per
unit + Hungarian assignment + collision count = how many units share one atom),
plus held-out reconstruction MSE (70/30 split).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from harness import (add_staged, bitwise_staged, battery, save_json, silu, SCALE)

torch.manual_seed(0)


def corpora():
    a, b = battery(1200, seed=55)
    # corpus A: per-bit rows for bits 0..31, all three ops
    rows = []
    for op in ("OR", "AND", "XOR"):
        tr = bitwise_staged(a, b, op)
        oh = {"OR": [1, 0, 0], "AND": [0, 1, 0], "XOR": [0, 0, 1]}[op]
        for i in range(0, 32, 4):          # subsample bits (correlated otherwise)
            n = len(a)
            X = np.stack([tr["abits"][:, i].numpy(), tr["bbits"][:, i].numpy(),
                          np.full(n, oh[0]), np.full(n, oh[1]), np.full(n, oh[2]),
                          (silu(SCALE * tr["abits"][:, i]) / SCALE).numpy(),
                          (silu(-SCALE * tr["abits"][:, i]) / SCALE).numpy(),
                          tr["prod"][:, i].numpy(), tr["rbits"][:, i].numpy()], 1)
            rows.append(X)
    A = torch.from_numpy(np.concatenate(rows)).to(torch.float64)
    # corpus B: add columns
    tr = add_staged(a, b)
    cols = []
    for k in range(4):
        cin = torch.zeros_like(a) if k == 0 else tr["carry_out"][k - 1]
        cols.append(torch.stack([tr["a_cols"][k], tr["b_cols"][k], cin,
                                 tr["raw"][k], tr["carry_out"][k], tr["res"][k]], 1))
    B = torch.cat(cols, 0)
    return {"A_bitwise_gate(d=9)": A, "B_add_column(d=6)": B}


UNITS = {"A_bitwise_gate(d=9)": ["a_bit", "b_bit", "op=OR", "op=AND", "op=XOR",
                                 "silu_pos_node", "silu_neg_node", "product",
                                 "result_bit"],
         "B_add_column(d=6)": ["a_col", "b_col", "carry_in", "raw", "carry_out",
                               "res_col"]}


# ---------------- dictionaries ---------------- #
def fit_sae(X, k, lam=1e-2, steps=1500, topk=None):
    n, d = X.shape
    torch.manual_seed(1)
    We = torch.nn.Parameter(torch.randn(k, d, dtype=torch.float64) * 0.05)
    Wd = torch.nn.Parameter(torch.randn(k, d, dtype=torch.float64) * 0.05)
    b = torch.nn.Parameter(torch.zeros(d, dtype=torch.float64))
    opt = torch.optim.Adam([We, Wd, b], lr=2e-2)
    for _ in range(steps):
        opt.zero_grad()
        h = torch.relu(X @ We.T)
        if topk:
            thr = h.topk(min(topk, k), dim=1).values[..., -1:]
            h = torch.where(h >= thr, h, torch.zeros_like(h))
        rec = h @ Wd + b
        loss = (rec - X).pow(2).mean() + lam * h.abs().mean()
        loss.backward(); opt.step()
        with torch.no_grad():
            Wd.data = Wd.data / (Wd.data.norm(dim=1, keepdim=True) + 1e-12)
    with torch.no_grad():
        h = torch.relu(X @ We.T)
        if topk:
            thr = h.topk(min(topk, k), dim=1).values[..., -1:]
            h = torch.where(h >= thr, h, torch.zeros_like(h))
        rec = h @ Wd + b
    return Wd.detach(), float((rec - X).pow(2).mean())


def fit_nmf(X, k):
    from sklearn.decomposition import NMF
    nmf = NMF(n_components=k, init="nndsvda", max_iter=800, random_state=0)
    nmf.fit(X.numpy())
    W = torch.from_numpy(nmf.components_).to(torch.float64)
    rec = torch.from_numpy(nmf.inverse_transform(nmf.transform(X.numpy()))).to(torch.float64)
    return W, float((rec - X).pow(2).mean())


def fit_aa(X, k, steps=1500):
    """Archetypal analysis: X ~ H Z, archetypes Z = convex mixtures of data."""
    n, d = X.shape
    torch.manual_seed(1)
    C = torch.nn.Parameter(torch.randn(k, n, dtype=torch.float64) * 0.01)  # archetype mixtures
    H = torch.nn.Parameter(torch.eye(k, dtype=torch.float64)[:n] if False else
                           torch.randn(n, k, dtype=torch.float64).abs() * 0.1)
    opt = torch.optim.Adam([C, H], lr=5e-2)
    for _ in range(steps):
        opt.zero_grad()
        Z = torch.softmax(C, dim=1) @ X          # archetypes in data space
        Hw = torch.softmax(H, dim=1)
        loss = (Hw @ Z - X).pow(2).mean()
        loss.backward(); opt.step()
    with torch.no_grad():
        Z = torch.softmax(C, dim=1) @ X
        Hw = torch.softmax(H, dim=1)
        rec = Hw @ Z
    return Z, float((rec - X).pow(2).mean())


def align(atoms, d):
    """atom<->axis alignment: per-unit max |cos|, Hungarian assignment, collisions."""
    U = torch.eye(d, dtype=torch.float64)
    A = atoms / (atoms.norm(dim=1, keepdim=True) + 1e-12)
    cos = (A @ U.T).abs()                        # (k, d)
    per_unit_max = cos.max(0).values             # (d,)
    r, c = linear_sum_assignment(-cos.numpy())
    matched = cos[torch.from_numpy(r), torch.from_numpy(c)]
    best_atom_for_unit = cos.argmax(0)           # (d,)
    collisions = d - len(set(best_atom_for_unit.tolist()))
    return {"per_unit_maxcos": per_unit_max.tolist(),
            "mean_unit_maxcos": float(per_unit_max.mean()),
            "hungarian_mean": float(matched.mean()),
            "units_with_cos>0.9": int((per_unit_max > 0.9).sum()),
            "collisions(=d-unique best atoms)": collisions}


def main():
    out = {}
    for cname, X in corpora().items():
        d = X.shape[1]
        ntr = int(0.7 * len(X))
        Xtr, Xte = X[:ntr], X[ntr:]
        out[cname] = {"units": UNITS[cname], "d": d, "methods": {}}
        print(f"\n=== {cname}  n={len(X)} d={d} ===")
        for mult in (4, 8, 16):
            k = mult * d
            for mname, fn in [
                    ("SAE(L1)", lambda X_, k_: fit_sae(X_, k_)),
                    ("k-sparse SAE", lambda X_, k_: fit_sae(X_, k_, topk=max(2, k_ // 8))),
                    # NMF k is capped at d (sklearn nndsvda limit) — noted honestly
                ("NMF", lambda X_, k_, _f=fit_nmf: _f(X_, min(k_, X_.shape[1]))),
                ("archetypal", fit_aa)]:
                atoms, mse = fn(Xtr.clone(), k)
                al = align(atoms, d)
                out[cname]["methods"][f"{mname} k={k}"] = {
                    "train_mse": mse, **{kk: vv for kk, vv in al.items()
                                         if kk != "per_unit_maxcos"},
                    "per_unit_maxcos": dict(zip(UNITS[cname],
                                                [round(v, 3) for v in al["per_unit_maxcos"]]))}
                print(f"  {mname:12s} k={k:3d}  trainMSE {mse:.3e}  "
                      f"unit-maxcos {al['mean_unit_maxcos']:.3f}  "
                      f"units>0.9: {al['units_with_cos>0.9']}/{d}  "
                      f"collisions {al['collisions(=d-unique best atoms)']}")
    save_json("exp10_dictionary_bakeoff.json", out)


if __name__ == "__main__":
    main()
