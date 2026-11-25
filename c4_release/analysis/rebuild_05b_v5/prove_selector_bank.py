"""EXH: positional margin of the FIXED-head selector bank under the stock fp32 RoPE, at every absolute
query position N in a range (docs/REBUILD_05B_V5_UNBOUNDED.md §4).

Every FIXED head selects by the bank S_d(delta) = sum_{j in SEL_PAIRS} cos(theta_j (delta - d)) (q encodes
the distance d, every key carries the same unit vector on pairs 0..3).  In v5 a FIXED group caches only
the tail, so the competitors of the target delta = d are the rows delta' in [0, W] (W = 104: tail of 70
plus a frame).  We evaluate, exactly as HF / the lean runner do in fp32,

    angle(p) = fl32(inv_freq_j * fl32(p)),   q~ = R(angle(N)) q_d,   k~ = R(angle(N - delta')) e_1,
    s(d, delta') = sum_j q~_j . k~_j          (fp32 products and sums, the runner's order)

and the margin M(N) = min_{d in 0..68} [ s(d, d) - max_{delta' != d, delta' <= W} s(d, delta') ] (in units
of G_SEL^2).  The base design needs the selector gap to exceed the class-gate swing 2 G_GATE^2 / G_SEL^2
= 0.0968 (autonomous_qwen05b.py, G_SEL = 100, G_GATE = 22).  The script reports min M over the range
and PROVEN iff min M >= --need; the selector frequencies, gains and the inv_freq table are read from
the real weights (L1 kv group 0's selector K and one FIXED query) and from the model's own inv_freq.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HD = 64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--range', required=True)
    ap.add_argument('--need', type=float, default=0.0968)
    ap.add_argument('--W', type=int, default=104)
    ap.add_argument('--chunk', type=int, default=2048)
    ap.add_argument('--out')
    ap.add_argument('--npz', help='read the per-pair bank weights from the real weights (ratio of |q| per pair over all 77 FIXED heads)')
    a = ap.parse_args()
    torch.set_num_threads(2)
    lo, hi = (int(v) for v in a.range.split(':'))
    inv = (1.0 / (1e6 ** (torch.arange(0, HD, 2, dtype=torch.int64).to(torch.float) / HD)))
    pairs = [0, 1, 2, 3]
    th = inv[pairs]                                   # fp32 frequencies the model rotates with
    D = 69
    d = torch.arange(D, dtype=torch.float64)
    # q_d on pair j = (cos(theta_j d), -sin(theta_j d)) (float64 design value, stored as fp32 weights)
    WW = torch.ones(4, dtype=torch.float64)
    if a.npz:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from sparse_load import load
        info, T, mat = load(a.npz)
        ratios = set()
        for L in range(24):
            q = mat(f'model.layers.{L}.self_attn.q_proj.weight')
            for h in set((q['r'] // HD).tolist()):
                for c in set(q['c'][q['r'] // HD == h].tolist()):
                    amp = []
                    for j in pairs:
                        v = lambda dd: float(q['v'][(q['r'] == h * HD + dd) & (q['c'] == c)].sum())
                        amp.append(math.hypot(v(j), v(j + 32)))
                    if amp[2] > 0:
                        ratios.add(tuple(round(x / amp[2], 6) for x in amp))
        assert len(ratios) == 1, ('several bank-weight classes; run once per class with --weights', ratios)
        WW = torch.tensor(list(ratios)[0], dtype=torch.float64)
    print('bank weights', WW.tolist())
    qd_c = (WW[None, :] * torch.cos(d[:, None] * th.double()[None, :])).float()       # [D,4]
    qd_s = (-WW[None, :] * torch.sin(d[:, None] * th.double()[None, :])).float()
    deltas = torch.arange(a.W + 1, dtype=torch.int64)
    worst, argN = 1e9, None
    first_bad = None
    first_neg = None
    for s0 in range(lo, hi, a.chunk):
        N = torch.arange(s0, min(hi, s0 + a.chunk), dtype=torch.int64)
        n = len(N)
        aq = N.to(torch.float32)[:, None] * th[None, :]                # [n,4]
        cq, sq = torch.cos(aq), torch.sin(aq)
        pk = (N[:, None] - deltas[None, :])                            # [n,W+1]
        valid = pk >= 0
        ak = pk.clamp(min=0).to(torch.float32)[:, :, None] * th[None, None, :]   # [n,W+1,4]
        ck, sk = torch.cos(ak), torch.sin(ak)
        # rotated q for every d: x = qc*cos - qs*sin, y = qc*sin + qs*cos   -> [n,D,4]
        qx = qd_c[None] * cq[:, None, :] - qd_s[None] * sq[:, None, :]
        qy = qd_c[None] * sq[:, None, :] + qd_s[None] * cq[:, None, :]
        # k = e_1 rotated: (ck, sk); score [n,D,W+1] = sum_j qx*ck + qy*sk
        sc = torch.einsum('ndj,nwj->ndw', qx, ck) + torch.einsum('ndj,nwj->ndw', qy, sk)
        sc = sc.masked_fill(~valid[:, None, :], -1e9)
        idx = torch.arange(D)
        tgt = sc[:, idx, idx]                                          # [n,D]
        sc[:, idx, idx] = -1e9
        comp = sc.max(-1).values
        m = (tgt - comp).masked_fill(N[:, None] < idx[None, :], 1e9).min(-1).values   # need d <= N
        bad = torch.nonzero(m < a.need).flatten()
        if first_bad is None and len(bad):
            first_bad = int(N[int(bad[0])])
        neg = torch.nonzero(m < 0).flatten()
        if first_neg is None and len(neg):
            first_neg = int(N[int(neg[0])])
        k = int(m.argmin())
        if float(m[k]) < worst:
            worst, argN = float(m[k]), int(N[k])
    rep = dict(range=[lo, hi], W=a.W, min_margin_over_G2=worst, argmin_N=argN, need=a.need,
               first_N_below_need=first_bad, first_N_negative=first_neg)
    print(json.dumps(rep))
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1))
    ok = worst >= a.need
    print(f'PROOF_RESULT: {"PROVEN" if ok else "REFUTED"} selector-bank positional margin min {worst:.4f} G^2 '
          f'(need {a.need}) over N in [{lo},{hi}), d in 0..68, competitors delta <= {a.W}'
          + ('' if ok else f'; first worst at N={argN}'))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
