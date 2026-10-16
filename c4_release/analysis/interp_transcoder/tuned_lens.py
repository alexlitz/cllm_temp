# tuned_lens.py — Q5 (optional): tuned lens (Belrose et al. 2023) vs the
# wave-2 exp-11 logit-lens XOR->AND failure, on the SAME staged XOR depth scan
# (analysis/interpretability2/harness.py bitwise_staged, validated byte-exact
# vs BitExplodeBitwiseCell) and on the R1 residual stream.
#
# logit lens  = the commit readout (place-combine + round + mask) applied to
#               the depth-d RESULT band (the exp-11 protocol)
# tuned lens  = an affine translator per depth, fit by least squares (70/30
#               split) from the depth-d state to the 32 final output bits,
#               decoded by threshold 0.5.  Two state choices:
#                 band : only the depth-d result band (what exp 11 read)
#                 full : everything computed up to depth d (the residual-
#                        stream analogue: abits, bbits, prod, rbits, ...)
# For each lens cell we report byte-exact fraction vs XOR and WHICH Boolean
# function the decoded output equals most often (AND/OR/XOR/NAND/a/b/...).
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "analysis", "interpretability2"))

from harness import bitwise_staged, battery, MASK32  # noqa: E402
from analysis.interp_transcoder.substrate import R1Machine, battery as r1_battery  # noqa: E402
from analysis.interp_sae.minflop_machine import D  # noqa: E402

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def bits32(v):
    return ((v.unsqueeze(-1) >> torch.arange(32)) & 1).double()


def which_function(out, a, b, nbits=32):
    m = (1 << nbits) - 1
    cands = {"XOR": a ^ b, "AND": a & b, "OR": a | b, "NAND": (~(a & b)) & m,
             "NOR": (~(a | b)) & m, "XNOR": (~(a ^ b)) & m, "a": a & m, "b": b & m,
             "a+b": (a + b) & m, "zero": torch.zeros_like(a)}
    sc = {k: float((out == (v & m)).double().mean()) for k, v in cands.items()}
    bit = {k: float((bits32(out)[:, :nbits] == bits32(v & m)[:, :nbits]).double().mean())
           for k, v in cands.items()}
    best = max(bit, key=bit.get)
    return dict(exact_vs=sc, bitacc_vs=bit, reads_as=best)


def affine_lens(Str, Ytr, Sev):
    A = torch.cat([Str, torch.ones(Str.shape[0], 1, dtype=torch.float64)], 1)
    W = torch.linalg.lstsq(A, Ytr, driver="gelsd").solution
    return torch.cat([Sev, torch.ones(Sev.shape[0], 1, dtype=torch.float64)], 1) @ W


def decode_bits(P):
    return ((P >= 0.5).long() * (1 << torch.arange(P.shape[1]))).sum(-1)


def staged_scan(n=4000, seed=11):
    a, b = battery(n, seed=seed)
    ai, bi = a.round().to(torch.int64), b.round().to(torch.int64)
    tr = bitwise_staged(a, b, "XOR")
    sh = 2.0 ** torch.arange(32, dtype=torch.float64)
    states_full = {0: torch.cat([tr["abits"], tr["bbits"]], 1),
                   1: torch.cat([tr["abits"], tr["bbits"], tr["prod"]], 1),
                   2: torch.cat([tr["abits"], tr["bbits"], tr["prod"], tr["rbits"]], 1)}
    bands = {1: tr["prod"], 2: tr["rbits"]}
    Y = bits32(ai ^ bi)
    cut = int(0.7 * n)
    out = {}
    for d in (0, 1, 2):
        cell = {}
        if d in bands:
            ll = ((bands[d] * sh).sum(-1).round().to(torch.int64)) & MASK32
            cell["logit_lens_band"] = which_function(ll[cut:], ai[cut:], bi[cut:])
            P = affine_lens(bands[d][:cut], Y[:cut], bands[d][cut:])
            cell["tuned_lens_band"] = which_function(decode_bits(P), ai[cut:], bi[cut:])
        P = affine_lens(states_full[d][:cut], Y[:cut], states_full[d][cut:])
        cell["tuned_lens_full"] = which_function(decode_bits(P), ai[cut:], bi[cut:])
        out[f"depth{d}"] = cell
    return out


def r1_scan(n=4000, seed=12):
    """R1 residual stream at xa (pre-MLP) and x1 (post-MLP), XOR4 prompts."""
    M = R1Machine()
    ops, a, b, imm = r1_battery("XOR4", n, seed=seed)
    f = M.forward(ops, a, b, imm)
    Y = bits32((a ^ b) & 15)[:, :4]
    cut = int(0.7 * n)
    out = {}
    for site in ("xa", "x1"):
        X = f[site]
        bsum = sum((2.0 ** i) * (X[:, D["abit"] + i] + X[:, D["bbit"] + i]) for i in range(4))
        ll = (bsum - 2.0 * X[:, D["res_and"]]).round().to(torch.int64)   # XOR4 unembed (logit lens)
        band = X[:, D["res_and"]].round().to(torch.int64)                 # the MLP's output band
        P = affine_lens(X[:cut], Y[:cut], X[cut:])
        V = ((a ^ b) & 15).double().unsqueeze(1)
        Pv = affine_lens(X[:cut], V[:cut], X[cut:])[:, 0].round().clamp(0, 15).to(torch.int64)
        out[site] = dict(
            tuned_lens_full_value_target=which_function(Pv, a[cut:], b[cut:], nbits=4),
            logit_lens_xor_unembed=which_function(ll[cut:] & 0xF, a[cut:], b[cut:], nbits=4),
            logit_lens_xor_unembed_raw_value_equals_nibble_sum=float(
                (ll[cut:] == ((a[cut:] & 15) + (b[cut:] & 15))).double().mean()),
            mlp_band_dim59=which_function(band[cut:] & 0xF, a[cut:], b[cut:], nbits=4),
            tuned_lens_full_bit_targets=which_function(decode_bits(P), a[cut:], b[cut:], nbits=4))
    return out


def main():
    res = dict(staged_xor_depth_scan=staged_scan(), r1_residual_xor4=r1_scan())
    for k, v in res.items():
        print("==", k)
        for d, cell in v.items():
            for lens, w in cell.items():
                if isinstance(w, dict):
                    print(f"  {d:7s} {lens:30s} reads_as={w['reads_as']:5s} "
                          f"exact_vs_XOR={w['exact_vs']['XOR']:.3f} bitacc_vs_XOR={w['bitacc_vs']['XOR']:.3f} "
                          f"exact_vs_reads_as={w['exact_vs'][w['reads_as']]:.3f}")
                else:
                    print(f"  {d:7s} {lens:30s} {w}")
    with open(os.path.join(RES, "tuned_lens.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
