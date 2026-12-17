"""Analytic bound on the real weights: the v5i L0 kv-group-0 selector veto (docs/REBUILD_05B_V5_UNBOUNDED.md
§11.3, §12.2).

v5i keeps BOS and every input-section row (T_IB/T_IS/T_IE/T_IEOF) cached in L0 g0 for the whole run (the
input counter, q-head 5, needs them at any distance).  The FIXED role heads of that group (q-heads 0..3)
must then never select one of those far rows.  v5i removes the rows' selector-bank key in L0 g0
(K[sel lane, flag] = -K[sel lane, ONE] on the in-class flag columns).  This script checks, on the real
exported weights (no retyped constants):

 (S) structure: v5i differs from v5h ONLY in L0 k_proj, kv group 0, selector lanes 0..3 / 32..35, on the
     four in-class flag columns (INB, INS, INMARK, MID BOS); every other tensor is identical entry by entry.
     So no key of a non-in-class token changes, and the selector-bank proof (05b-v5hio-selbank-*) still
     covers every competitor in the tail.
 (Q) every token of the protocol range [VBASE, VBASE+1000) that has ONE (all but the 32 anchors) gives each
     of q-heads 0..3 the full selector query (amplitudes read from the weights); the 32 anchor tokens give a
     zero query (they are never queries after the prompt: prompt rows sit before every input row).
 (V) the far rows' values are exactly 0 on every value lane that heads 0..3's o_proj reads, so far rows can
     only dilute a head's output, never add to it.
 (M) margin: for every live query token t, every head h in 0..3, every far token f, at every absolute query
     position N < 2^24, every far-row distance (any rotation) and the design target at its distance d <= 68
     in the tail (a row with ONE, selector key amplitude read from the weights):
         LB_target(h,t) - UB_far(h,t,f) >= M  (logits before the 1/8 scale), with
         UB_far = sum over pairs |q_p||k_p| + fp32 bounds,  (any distance: |rotation| = 1)
         LB_target = sum_j |q_j||k_j| cos(e_j) - |class-lane term| - fp32 bounds,
         e_j = ulp(fl32(inv_freq_j) * 2^24) + 1e-5 (q and k angle rounding at N < 2^24, inv_freq and design
               phase storage, cos/sin evaluation).
     The far rows' total softmax weight relative to the target is then <= 2^L2 * exp(-M/8); PROVEN needs that
     below 2^-30 for 2^L2 = 2^40 cached far rows.
 (C) the counter head (q-head 5) reads only lane 31, where every far row's key is exactly 0 (design: in-class
     rows score 0 at every distance), and the veto did not touch lane 31.
Every fp32 rounding is bounded for any summation order (gamma_n on |terms|; FMA residuals included).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'rebuild_05b_v5'))
from sparse_load import load, dense  # noqa: E402

HD = 64
U = 2.0 ** -24
VBASE = 100_000
NTOK = 1000
SEL = (0, 1, 2, 3)


def gamma(n):
    return n * U / (1 - n * U)


def ulp(x):
    return float(np.spacing(np.float32(x)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', required=True, help='v5i export')
    ap.add_argument('--base', required=True, help='v5h export (the build before the veto)')
    ap.add_argument('--log2-rows', type=int, default=40)
    a = ap.parse_args()
    z5i, z5h = np.load(a.npz), np.load(a.base)
    info, T, mat = load(a.npz)
    infoh, Th, math_ = load(a.base)
    # ---- (S) structure ----------------------------------------------------------------------------------
    assert set(T) == set(Th), 'tensor sets differ'
    changed = []
    for key in sorted(T):
        m, mh = T[key], Th[key]
        i1, v1 = z5i[f"i{m['slot']}"], z5i[f"v{m['slot']}"]
        i0, v0 = z5h[f"i{mh['slot']}"], z5h[f"v{mh['slot']}"]
        if not (np.array_equal(i1, i0) and np.array_equal(v1, v0)):
            changed.append(key)
    assert changed == ['model.layers.0.self_attn.k_proj.weight'], changed
    K1 = dense(mat('model.layers.0.self_attn.k_proj.weight'))
    K0 = dense(math_('model.layers.0.self_attn.k_proj.weight'))
    diff = np.argwhere(K1 != K0)
    rows = sorted(set(diff[:, 0].tolist()))
    cols = sorted(set(diff[:, 1].tolist()))
    assert set(rows) <= set(SEL) | {j + HD // 2 for j in SEL}, rows      # kv group 0, selector lanes only
    assert len(cols) == 4, cols                                          # the four in-class flag columns
    for r, c in diff:
        assert K0[r, c] == 0.0 and K1[r, c] == -K1[r, 0], (r, c)          # veto = -K[lane, ONE]
    flag_cols = cols
    # ---- per-token q / k / v of L0 (layer-0 input is the embedding) ------------------------------------
    E = mat('model.embed_tokens.weight')
    D = E['shape'][1]
    sel_rows = (E['r'] >= VBASE) & (E['r'] < VBASE + NTOK)
    Ed = np.zeros((NTOK, D), np.float64)
    Ed[E['r'][sel_rows] - VBASE, E['c'][sel_rows]] = E['v'][sel_rows]
    ln1 = mat('model.layers.0.input_layernorm.weight').astype(np.float64)
    eps_rms = 1e-6
    for key in ('q_proj.bias', 'k_proj.bias', 'v_proj.bias'):
        assert not np.any(mat(f'model.layers.0.self_attn.{key}')), key
    rms = np.sqrt((Ed ** 2).mean(-1, keepdims=True) + eps_rms)
    Hn = Ed / rms * ln1
    Wq = dense(mat('model.layers.0.self_attn.q_proj.weight')).astype(np.float64)
    Wv = dense(mat('model.layers.0.self_attn.v_proj.weight')).astype(np.float64)
    Wo = dense(mat('model.layers.0.self_attn.o_proj.weight')).astype(np.float64)
    Kw = K1.astype(np.float64)
    Q, K, V = Hn @ Wq.T, Hn @ Kw.T, Hn @ Wv.T
    # fp32 error bounds (any order, FMA allowed): rmsnorm relative 8u on every entry of Hn, then gamma_nnz
    nnz_q = int(np.count_nonzero(Wq, axis=1).max())
    nnz_k = int(np.count_nonzero(Kw, axis=1).max())
    Qerr = (np.abs(Hn) @ np.abs(Wq).T) * (gamma(nnz_q) + 8 * U * (1 + gamma(nnz_q)))
    Kerr = (np.abs(Hn) @ np.abs(Kw).T) * (gamma(nnz_k) + 8 * U * (1 + gamma(nnz_k)))
    one = 0
    far = [t for t in range(NTOK) if any(Ed[t, c] != 0 for c in flag_cols)]
    assert (256 in far) and len(far) == 1 + 256 + 256 + 2, len(far)   # BOS + T_IB + T_IS + T_IE/T_IEOF
    live = [t for t in range(NTOK) if Ed[t, one] != 0 and t not in far]
    anchors = [t for t in range(NTOK) if Ed[t, one] == 0]
    assert len(anchors) == 32, len(anchors)
    g0 = slice(0, HD)
    Kg, Kge = K[:, g0], Kerr[:, g0]
    rep = dict(changed_tensor='model.layers.0.self_attn.k_proj.weight', changed_entries=int(len(diff)),
               changed_lanes=rows, flag_columns=flag_cols, far_tokens=len(far), live_query_tokens=len(live))
    # ---- (C) counter head -------------------------------------------------------------------------------
    qc = Q[:, 5 * HD:6 * HD]
    assert set(np.nonzero(np.abs(qc).sum(0))[0].tolist()) == {31}
    assert all(Kw[31, c] == K0[31, c] for c in range(D))
    assert np.all(Kg[far, 31] == 0) and np.all(Kg[far, 31 + HD // 2] == 0)
    # ---- (Q), (V), (M) ----------------------------------------------------------------------------------
    inv = (1.0 / (1e6 ** (np.arange(0, HD, 2) / HD))).astype(np.float32)
    e_ang = [ulp(float(inv[j]) * 2.0 ** 24) + 1e-5 for j in SEL]
    worst = math.inf
    per_head = {}
    for h in (0, 1, 2, 3):
        q, qe = Q[:, h * HD:(h + 1) * HD], Qerr[:, h * HD:(h + 1) * HD]
        lanes = set(np.nonzero(np.abs(Wq[h * HD:(h + 1) * HD]).sum(1))[0].tolist())
        pairs = sorted({l % (HD // 2) for l in lanes})
        assert set(pairs) - set(SEL) <= {21, 22}, pairs
        # (V)
        vl = np.nonzero(np.abs(Wo[:, h * HD:(h + 1) * HD]).sum(0))[0]
        assert np.all(V[np.ix_(far, vl)] == 0), (h, 'far rows carry value on a read lane')
        # (Q)
        assert np.all(np.abs(q[anchors]) == 0)
        amp_q = np.stack([np.hypot(q[live, j], q[live, j + 32]) for j in SEL], 1)       # [live, 4]
        assert amp_q.min() > 1.0
        # tail target: a row with ONE carries the selector key; its amplitude per pair (min over live keys)
        amp_k = np.stack([np.hypot(Kg[live, j], Kg[live, j + 32]) for j in SEL], 1)
        amp_k_min = amp_k.min(0) - np.stack([Kge[live, j] + Kge[live, j + 32] for j in SEL], 1).max(0)
        P = len(pairs)
        qabs = np.stack([np.abs(q[:, p]) + qe[:, p] + np.abs(q[:, p + 32]) + qe[:, p + 32] for p in pairs], 1)   # [NTOK,P]
        kabs = np.stack([np.abs(Kg[:, p]) + Kge[:, p] + np.abs(Kg[:, p + 32]) + Kge[:, p + 32] for p in pairs], 1)
        kmax = np.abs(Kg).max(0) + Kge.max(0)                                                   # [HD]
        best_h = math.inf
        for ii, t in enumerate(live):
            qa = amp_q[ii] - np.array([qe[t, j] + qe[t, j + 32] for j in SEL])
            cls = sum(qabs[t, pi] * max(kmax[p], kmax[p + 32]) for pi, p in enumerate(pairs) if p not in SEL)
            dotq = float(((np.abs(q[t]) + qe[t]) * kmax).sum())
            rnd = (gamma(HD) + 6 * U) * dotq                                      # RoPE products + the dot
            lb_t = sum(qa[k] * amp_k_min[k] * math.cos(e_ang[k]) for k in range(4)) - cls - rnd
            ub_f = float((kabs[far] @ qabs[t]).max()) + rnd
            best_h = min(best_h, lb_t - ub_f)
        per_head[h] = best_h
        worst = min(worst, best_h)
    need = 8 * (a.log2_rows * math.log(2) + 30 * math.log(2))
    rep.update(angle_error_bound_rad=e_ang, margin_logits_per_head=per_head, min_margin_logits=worst,
               min_margin_nats=worst / 8, required_logits=need)
    print(json.dumps(rep, indent=1))
    ok = worst > need
    if ok:
        print(f'PROOF_RESULT: PROVEN v5i L0 g0 veto: the veto changes only L0 g0 selector-lane keys of the in-class '
              f'tokens; every live query of role heads 0..3 puts its design target >= {worst / 8:.0f} nats above every '
              f'far BOS/input row at any distance and every N < 2^24 (fp32, any summation order); far rows carry 0 on '
              f'every value lane read; 2^{a.log2_rows} far rows weigh < 2^-30 of the target; counter lane untouched')
    else:
        print(f'PROOF_RESULT: REFUTED min margin {worst:.1f} logits < {need:.1f}')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
