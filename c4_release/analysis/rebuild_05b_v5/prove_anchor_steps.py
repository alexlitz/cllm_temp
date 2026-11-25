"""EXH: the v5 anchor step lanes are exact 0/1 functions of x on the REAL built weights.

For bump layer L (0: fetch readout, 8: memory readout) the 32 AK lanes are each written by exactly two
FFN units u1, u2 with gate rows {x lane: A, ONE: b_k}, up row {ONE: 1}, down entries +-1.  For every
float32 x in [0, 1] (all 1,065,353,217 bit patterns) we evaluate, with torch's own fp32 kernels,

    z_k = fl(A*x + b_k)          (A*x is exact: A is a power of two; a two-term sum = one rounding,
                                  in either order; every other gate entry is 0)
    AK  = fl(silu(z_1)*d_1 + silu(z_2)*d_2)   (the lane's only two non-zero down terms)

under BOTH silu formulas  x*sigmoid(x)  and  x/(1+exp(-x)).  Claim: AK(x) in {0, 1} exactly for every
x outside a band of width (17 + 89)/A around the lane's threshold, AK = [x >= t] there, and every value
fl(1/n) (n = 1 .. 2^26; x = 1/count is what the uniform head writes) is outside every band.  Hence for
prompt row p (x = fl(1/(p+1))), AK_l = [p <= l] exactly, and every row with count >= 34 has AK = 0.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sparse_load import load  # noqa: E402


def units_for(npz, L, x_lane=893, one=0):
    info, T, mat = load(npz)
    f = f'model.layers.{L}.mlp.'
    G, U, Dn = mat(f + 'gate_proj.weight'), mat(f + 'up_proj.weight'), mat(f + 'down_proj.weight')
    xs_units = np.unique(G['r'][G['c'] == x_lane])
    lanes = {}
    for u in xs_units:
        gc = G['c'][G['r'] == u]
        if set(gc.tolist()) != {x_lane, one}:
            continue
        uc = U['c'][U['r'] == u]
        if uc.tolist() != [one] or float(U['v'][U['r'] == u][0]) != 1.0:
            continue
        drow = Dn['r'][Dn['c'] == u]
        if len(drow) != 1:
            continue
        lane = int(drow[0])
        A = float(G['v'][(G['r'] == u) & (G['c'] == x_lane)][0])
        b = float(G['v'][(G['r'] == u) & (G['c'] == one)][0])
        d = float(Dn['v'][Dn['c'] == u][0])
        lanes.setdefault(lane, []).append((A, b, d))
    lanes = {k: v for k, v in lanes.items() if len(v) == 2 and abs(v[0][0]) == 2.0 ** 22}
    # the lane must have no other non-zero down entry in this layer
    for lane in lanes:
        assert int((Dn['r'] == lane).sum()) == 2, lane
    return lanes


def silu_a(z):
    return z * torch.sigmoid(z)


def silu_b(z):
    return z / (1 + torch.exp(-z))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', required=True)
    ap.add_argument('--layer', type=int, required=True)
    ap.add_argument('--chunk-bits', type=int, default=24)
    a = ap.parse_args()
    torch.set_num_threads(2)
    lanes = units_for(a.npz, a.layer)
    assert len(lanes) == 32, len(lanes)
    order = sorted(lanes, key=lambda ln: -min(-b for A, b, d in lanes[ln] if d > 0) / 2.0 ** 22)
    thr = {ln: [-b / A for A, b, d in lanes[ln] if d > 0][0] for ln in lanes}
    top = np.uint32(0x3F800000)
    bad = 0
    bands = {ln: (thr[ln] - 89 / 2.0 ** 22, thr[ln] + 17 / 2.0 ** 22) for ln in lanes}
    step = 1 << a.chunk_bits
    for s in range(0, int(top) + 1, step):
        bits = np.arange(s, min(int(top) + 1, s + step), dtype=np.uint32)
        x = torch.from_numpy(bits.view(np.float32))
        for ln, us in lanes.items():
            (A1, b1, d1), (A2, b2, d2) = us
            z1 = x * np.float32(A1) + np.float32(b1)
            z2 = x * np.float32(A2) + np.float32(b2)
            for sil in (silu_a, silu_b):
                ak = sil(z1) * np.float32(d1) + sil(z2) * np.float32(d2)
                lo, hi = bands[ln]
                outside = (x < lo) | (x > hi)
                want = (x >= thr[ln]).to(torch.float32)
                wrong = outside & (ak != want)
                if bool(wrong.any()):
                    i = int(torch.nonzero(wrong)[0])
                    print('REFUTE', ln, float(x[i]), float(ak[i]), float(want[i]))
                    bad += 1
                    break
        if bad:
            break
    # reachable x = fl(1/n): none in a band; pattern for prompt rows
    n = torch.arange(1, 2 ** 26 + 1, dtype=torch.float32)
    xr = torch.tensor(1.0, dtype=torch.float32) / n
    inband = torch.zeros_like(xr, dtype=torch.bool)
    for ln, (lo, hi) in bands.items():
        inband |= (xr >= lo) & (xr <= hi)
    nb = int(inband.sum())
    ths = sorted(thr.values(), reverse=True)
    pattern_ok = all(sum(1.0 / (p + 1) >= t for t in ths) == (32 if p == 0 else max(0, 33 - p) if p <= 32 else 0)
                     for p in range(0, 200))
    ok = bad == 0 and nb == 0 and pattern_ok
    msg = (f'layer {a.layer}: 32 AK lanes exact 0/1 = [x >= t] for every fp32 x in [0,1] outside the bands '
           f'(both silu formulas); no fl(1/n), n <= 2^26, in a band; prompt row p has {32} lanes on at p=0 '
           f'(BOS), 33-p for 1<=p<=32, none for p>=33')
    print(f'PROOF_RESULT: PROVEN {msg}' if ok else f'PROOF_RESULT: REFUTED bad={bad} inband={nb} pattern={pattern_ok}')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
