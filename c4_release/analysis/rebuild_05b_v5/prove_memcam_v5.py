"""Memory-CAM read margins of the v5 candidate (no recency), for every query position < 2^24, every key
age and every cache allowed by the eviction invariant.  Real built weights; analytic interval bounds.

v5's L22 head 7 scores a load query against a cached row with
    content  sum_n Re(q~_n conj k~_n)        (8 nibble phasors on RoPE pairs 24..31, gain G)
    sink     g_s^2 cos(theta_22 * s)          (rows END / SEED / G_MNPE / BOS; q lane 22 = g_s ONE)
and NOTHING ELSE (asserted from the weights: no lane 23 / 55, no other column), so no term depends on
the key's age.  After the L9 anchor readout and the L10 rotation, the post-RoPE content phasors are
G e^{i alpha} up to a relative error eps = E_comp + E_RAW + rounding, at every absolute position:
E_comp is the readout residual proven EXH over N in [33, 2^24) by prove_readout.py (`--e-comp`).

Eviction invariant (c4_min/unbounded_qwen05b.py, checked separately): at every load row the cache of
L22 g1 holds at most one store key per byte address (the latest writer) and at least one sink at
distance <= 68 (the previous frame's END / G_MNPE row, or the seed's T_SEED).

Cases (W = total attention mass on wrongly-valued rows, n_rows <= 2^40):
  (a) the byte was written: target = its unique key; competitors = keys of other addresses (>= one
      nibble differs), every sink (any distance), plain rows.
  (c) never written: target = the sinks (all carry the zero byte); competitors = keys, plain rows.
W < 1/4 makes every LMV bit decode by sign (DECODE, as in PROOF_05B_MEMORY_READ_PATH).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sparse_load import load, dense  # noqa: E402

U = 2.0 ** -24
HD = 64


def gamma(n):
    return n * U / (1 - n * U)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', required=True)
    ap.add_argument('--e-comp', type=float, default=1e-3, help='readout residual bound (prove_readout robust)')
    ap.add_argument('--e-raw', type=float, default=2e-6, help='raw MQB/ADRB phasor envelope (assumption E_RAW)')
    ap.add_argument('--max-sink-distance', type=int, default=68)
    ap.add_argument('--log2-rows', type=int, default=40)
    a = ap.parse_args()
    info, T, mat = load(a.npz)
    Wq = dense(mat('model.layers.22.self_attn.q_proj.weight'))[7 * HD:8 * HD]
    Wk = dense(mat('model.layers.22.self_attn.k_proj.weight'))[HD:2 * HD]
    one, mqb, adrb = 0, 182, 214
    sink_cols = {269, 271, 272, 321}           # END, SEED, BOS (MID lanes), G_MNPE
    # ---- structure ---------------------------------------------------------------------------------
    qrows = {d: {int(c): float(Wq[d, c]) for c in np.nonzero(Wq[d])[0]} for d in range(HD) if Wq[d].any()}
    krows = {d: {int(c): float(Wk[d, c]) for c in np.nonzero(Wk[d])[0]} for d in range(HD) if Wk[d].any()}
    assert set(qrows) == set(krows) == {22} | set(range(24, 32)) | set(range(56, 64)), (sorted(qrows), sorted(krows))
    gs = qrows[22][one]
    assert qrows[22] == {one: gs} and set(krows[22]) == sink_cols and all(v == gs for v in krows[22].values())
    G = None
    for n in range(8):
        for comp, d in ((0, 24 + n), (1, 56 + n)):
            (cq, vq), = qrows[d].items()
            (ck, vk), = krows[d].items()
            assert cq == mqb + 2 * n + comp and ck == adrb + 2 * n + comp, (d, cq, ck)
            G = vq if G is None else G
            assert vq == G and vk == G
    inv22 = 1.0 / (1e6 ** (22 / 32))
    # ---- bounds (logits before the 1/8 scale) ----------------------------------------------------------
    rot = 8 * U                                 # L10 product units + residual add, relative
    rope = 3 * U                                # RoPE t*c + half*s, relative per component
    eps = a.e_comp + a.e_raw + rot + rope       # per side, relative phasor error
    e2 = 2 * eps + eps * eps
    dot_q = 8 * G * G * (1 + eps) ** 2 + gs * gs   # sum |q_l k_l| upper bound for a content+sink score
    rnd = gamma(64) * dot_q
    G2 = G * G
    hit_lb = 8 * G2 * (1 - e2) - rnd
    mis_ub = (7 + math.cos(math.pi / 8)) * G2 + 8 * G2 * e2 + rnd
    plain_ub = 8 * G2 * (1 + eps) * (a.e_raw + eps * 0) + rnd       # plain rows: |ADRB| <= E_RAW
    sink_ub = gs * gs * (1 + 2 * rope) + 8 * G * (1 + eps) * G * a.e_raw + rnd     # any distance (BOS)
    sink_near_lb = gs * gs * math.cos(inv22 * a.max_sink_distance) * (1 - 2 * rope) - 8 * G2 * (1 + eps) * a.e_raw - rnd
    margin_a = (hit_lb - max(mis_ub, sink_ub, plain_ub)) / 8
    margin_c = (sink_near_lb - max(mis_ub, plain_ub)) / 8
    need = a.log2_rows * math.log(2) + math.log(4)
    rep = dict(G=G, sink_gain=gs, sigma=gs * gs / G2, eps_per_side=eps, hit_lb=hit_lb, mismatch_ub=mis_ub,
               sink_ub=sink_ub, sink_near_lb=sink_near_lb, plain_ub=plain_ub,
               margin_hit_nats=margin_a, margin_zero_nats=margin_c, required_nats=need,
               assumptions=dict(E_RAW=a.e_raw, E_COMP=a.e_comp, RMSNORM_IDENTITY=True,
                                EVICTION_INVARIANT='<=1 key per byte address, a sink within 68 tokens',
                                DECODE='LMV bits by sign'))
    print(json.dumps(rep, indent=1))
    ok = margin_a > need and margin_c > need
    if ok:
        print(f'PROOF_RESULT: PROVEN v5 memcam: live hit wins by >= {margin_a:.0f} nats and the zero sink by >= '
              f'{margin_c:.0f} nats (need {need:.1f}) at every query position < 2^24, every key age, every cache '
              f'of <= 2^{a.log2_rows} rows satisfying the eviction invariant (E_comp <= {a.e_comp}, E_RAW <= {a.e_raw})')
    else:
        print(f'PROOF_RESULT: REFUTED margins {margin_a:.1f} / {margin_c:.1f} < {need:.1f}')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
