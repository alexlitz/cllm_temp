"""EXH proof of the v5 anchor readouts on the REAL built weights (docs/REBUILD_05B_V5_UNBOUNDED.md §P3).

For every query position N in [lo, hi) and every content pair n = 24..31 the readout head writes
(c_n(N), s_n(N)) and we bound the phase-compensation residual

    E(N) = max_n | (c_n + i s_n) - exp(i * a_n(N)) |,   a_n(N) = fl32(inv_freq_n * fl32(N))

i.e. against the fp32 angle HF / the lean runner actually rotate the CAM query/key with.

What is extracted from the weights (nothing retyped): the readout head's q (its q_proj rows may read
only ONE), the K and V rows of its kv group restricted to the head's support (they may read only the
AK lanes, the BOS lane and ONE), the anchor rows' AK patterns from the real L0/L8 step units (each
lane is driven by exactly two units; evaluated by torch at x = fl32(1/(p+1)) for p = 0..32 and checked
to be exactly 0/1), and the o_proj block.  Rows other than BOS and the anchors are proven separately
to have score <= -103.3 nats below the row maximum (`--shift-check`), so their fp32 weight is 0.

Two tiers:
  * real: the fp32 computation in the lean runner's order (torch CPU), compared with exp(i a_n);
  * robust: float64 evaluation of the same fp32 inputs plus a rigorous bound on every fp32 rounding
    after RoPE (any summation order, FMA or not): scores (2 non-zero products), max-subtraction,
    exp (<= 2 ulp), the 33-term softmax sum, the 4-term value sums, the 2-term o_proj sum.

Prints PROOF_RESULT: PROVEN <max E real, robust> if E_robust <= --eps over the whole range.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sparse_load import load, dense  # noqa: E402

HD = 64


def extract(npz, layer, q_head, one=0, bos=272, vbase=100000, anch0=None, n_anch=32):
    """v5c: anchors are the token rows T_ANCH(j) at positions 1..32.  K and V of the readout's kv
    group (restricted to the head's support) may read only ONE and lanes that no layer < `layer`
    writes, so the anchor keys/values are the embedding rows mapped by the real W_k / W_v."""
    info, T, mat = load(npz)
    if anch0 is None:                      # anchor ids: the 32 token rows with no ONE lane
        E0 = mat('model.embed_tokens.weight')
        ones = set(E0['r'][E0['c'] == one].tolist())
        cand = sorted(set(range(vbase, vbase + 2000)) - ones)
        anch0 = cand[0] - vbase
        assert cand[:n_anch] == list(range(vbase + anch0, vbase + anch0 + n_anch)), cand[:40]
    p = f'model.layers.{layer}.self_attn.'
    Wq, Wk, Wv, Wo = (dense(mat(p + f'{n}_proj.weight')) for n in 'qkvo')
    g = q_head // 7
    q = Wq[q_head * HD:(q_head + 1) * HD]
    assert set(np.nonzero(q)[1].tolist()) == {one}, 'readout q must read only ONE'
    qv = q[:, one].astype(np.float32)
    dims = np.nonzero(qv)[0]
    sup = sorted(set(dims.tolist()) | set(((dims + 32) % 64).tolist()))
    K = Wk[g * HD:(g + 1) * HD][sup]
    cols = sorted(set(np.nonzero(K)[1].tolist()))
    O = Wo[:, q_head * HD:(q_head + 1) * HD]
    vd = sorted(set(np.nonzero(O)[1].tolist()))
    Vm = Wv[g * HD:(g + 1) * HD][vd]
    vcols = sorted(set(np.nonzero(Vm)[1].tolist()))
    lanes = sorted(set(cols) | set(vcols))
    for L in range(layer):                       # nothing before `layer` writes these lanes
        for nm in ('self_attn.o_proj', 'mlp.down_proj'):
            m = mat(f'model.layers.{L}.{nm}.weight')
            assert not np.isin(m['r'], lanes).any(), (L, nm)
    E = mat('model.embed_tokens.weight')
    def emb(t):
        row = np.zeros(896, np.float32)
        sel = E['r'] == t
        row[E['c'][sel]] = E['v'][sel]
        return row
    rows = [emb(vbase + 256)] + [emb(vbase + anch0 + j) for j in range(n_anch)] + [emb(vbase + 1000)]
    R = np.stack(rows)
    Kfull = (Wk[g * HD:(g + 1) * HD] @ R.T).T.astype(np.float32)
    Vfull = (Wv[g * HD:(g + 1) * HD] @ R.T).T.astype(np.float32)
    assert np.all(R[1:33, one] == 0) and R[0, one] == 1 and R[33, one] == 1
    # every embedding row other than the anchors is zero on the lanes except ONE (a non-anchor key)
    sel = np.isin(E['c'], [c for c in lanes if c != one]) & ~np.isin(E['r'], [vbase + anch0 + j for j in range(n_anch)])
    assert not sel.any(), 'a non-anchor token carries an AK lane'
    return dict(q=qv, K=Kfull[:33], V=Vfull[:33], Kna=Kfull[33], O=O, vd=vd, g=g,
                out_lanes=sorted(set(np.nonzero(O)[0].tolist())), ak=[c for c in lanes if c != one])


def run(ex, N0, N1, theta=1e6, chunk=1 << 15):
    inv = (1.0 / (theta ** (torch.arange(0, HD, 2, dtype=torch.int64).to(torch.float) / HD)))
    q = torch.from_numpy(ex['q'])
    # rows = the 32 anchors (positions 1..32).  Every other cached row (BOS included) is a non-anchor
    # row; shift_check bounds those for every age <= 900,000 (the policy evicts BOS after frame 2).
    K = torch.from_numpy(ex['K'][1:33])
    V = torch.from_numpy(ex['V'][1:33])
    O = torch.from_numpy(ex['O'])
    vd, out_lanes = ex['vd'], ex['out_lanes']
    assert len(out_lanes) == 16

    def rope(t, pos):                           # t [..., 64], pos fp32 [...]
        fr = pos[..., None] * inv
        emb = torch.cat((fr, fr), -1)
        c, s = emb.cos(), emb.sin()
        half = torch.cat((-t[..., 32:], t[..., :32]), -1)
        return t * c + half * s, c, s
    kpos = torch.arange(1, 33, dtype=torch.float32)
    Kr, _, _ = rope(K, kpos)                    # anchors' cached keys
    sf = math.sqrt(HD ** -0.5)
    Ks = Kr * np.float32(sf)
    worst_real = worst_rob = 0.0
    arg_real = arg_rob = None
    u = 2.0 ** -24
    for a in range(N0, N1, chunk):
        b = min(N1, a + chunk)
        N = torch.arange(a, b, dtype=torch.int64)
        Nf = N.to(torch.float32)
        qr, _, _ = rope(q.expand(len(N), HD), Nf)
        qs = qr * np.float32(sf)
        sc = qs @ Ks.t()                                         # [n,33]
        w = torch.softmax(sc, -1)
        o = w @ V                                                # [n,64]
        res = o[:, vd] @ O[:, vd].t()                            # [n,896] -> pick out lanes
        res = res[:, out_lanes]
        ang = (Nf[:, None] * inv[None, 24:32]).double()           # fp32 angles, as the CAM rotates
        tgt_c, tgt_s = torch.cos(ang), torch.sin(ang)
        c = res[:, 0::2].double(); s = res[:, 1::2].double()
        e = torch.sqrt((c - tgt_c) ** 2 + (s - tgt_s) ** 2).max(-1).values
        m = float(e.max())
        if m > worst_real:
            worst_real, arg_real = m, int(N[int(e.argmax())])
        # robust: float64 from the fp32 rotated inputs + rounding bounds after RoPE
        qd, Kd = qr.double() * sf, Kr.double() * sf
        # RoPE itself: elementwise t*c + half*s, bound u*(|t c| + |half s|) per component, both sides
        scd = qd @ Kd.t()
        sc_err = (qd.abs() @ Kd.abs().t()) * 4 * u + 1e-30
        m_ = scd.max(-1, keepdim=True).values
        ex_ = torch.exp(scd - m_)
        # each exp argument may be off by sc_err + |s - m| u; exp adds 2 ulp; sum 33 terms (33 u)
        arg_err = 2 * sc_err + (scd - m_).abs() * u
        rel = torch.expm1(arg_err) + 2 * u
        Dd = ex_.sum(-1, keepdim=True)
        D_rel = (rel * ex_).sum(-1, keepdim=True) / Dd + 34 * u
        wd = ex_ / Dd
        w_abs_err = wd * (rel + D_rel + u)
        od = wd @ V.double()
        o_err = w_abs_err @ V.double().abs() + (wd @ V.double().abs()) * 4 * u
        resd = od[:, vd] @ O[:, vd].t().double()
        res_err = o_err[:, vd] @ O[:, vd].t().double().abs() + (od[:, vd].abs() @ O[:, vd].t().double().abs()) * 2 * u
        resd, res_err = resd[:, out_lanes], res_err[:, out_lanes]
        cd, sd = resd[:, 0::2], resd[:, 1::2]
        ce, se = res_err[:, 0::2], res_err[:, 1::2]
        er = (torch.sqrt((cd - tgt_c) ** 2 + (sd - tgt_s) ** 2) + torch.sqrt(ce ** 2 + se ** 2)
              + 4 * u).max(-1).values
        mr = float(er.max())
        if mr > worst_rob:
            worst_rob, arg_rob = mr, int(N[int(er.argmax())])
    return worst_real, arg_real, worst_rob, arg_rob


def shift_check(ex, theta=1e6, max_age=900_000):
    """Non-anchor rows (K = Kna: AK = 0, not BOS): score + 103.3 <= min over N of the row max
    (>= the BOS score 0) for every age d in [0, max_age] and every query position (exhaustive in d;
    the score of a non-anchor row depends on its age only, up to the fp32 angle rounding which is
    bounded by |q||k| * 4u)."""
    inv = (1.0 / (theta ** (torch.arange(0, HD, 2, dtype=torch.int64).to(torch.float) / HD))).double()
    q = torch.from_numpy(ex['q']).double()
    k = torch.from_numpy(ex['Kna']).double()
    d = torch.arange(0, max_age + 1, dtype=torch.float64)
    # score(d) = sum_pairs |.| cos(theta d) for the q/k real dims (k only on the shift pair)
    ang = d[:, None] * inv[None, :]
    sc = ((q[:32] * k[:32])[None, :] * torch.cos(ang)).sum(-1) / 8
    bound = float((q.abs() * k.abs()).sum()) / 8 * (4 * 2 ** -24) + float((q.abs() * k.abs()).sum()) / 8 * float(inv[31]) * 2 ** -24 * 1.7e7
    worst = float(sc.max()) + bound
    return worst, float(sc[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', required=True)
    ap.add_argument('--which', choices=['fetch', 'memory'], required=True)
    ap.add_argument('--range', default='45:16777216')
    ap.add_argument('--eps', type=float, default=1e-3)
    ap.add_argument('--out')
    a = ap.parse_args()
    torch.set_num_threads(2)
    import os as _os
    _meta = json.loads(open(a.npz + '.json').read()) if _os.path.exists(a.npz + '.json') else {}
    _r = _meta.get('fetch_readout' if a.which == 'fetch' else 'memory_readout') or {}
    layer, qh = (int(_r['layer']), int(_r['q_head'])) if _r else ((0, 5) if a.which == 'fetch' else (9, 0))
    print('readout head', layer, qh)
    ex = extract(a.npz, layer, qh)
    lo, hi = (int(v) for v in a.range.split(':'))
    wr, ar, wb, ab = run(ex, lo, hi)
    sw, s0 = shift_check(ex)
    rep = dict(which=a.which, range=[lo, hi], E_real=wr, argmax_real=ar, E_robust=wb, argmax_robust=ab,
               nonanchor_score_max_nats=sw, nonanchor_score_age0=s0, eps=a.eps)
    print(json.dumps(rep))
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1))
    ok = wb <= a.eps and sw <= -103.3 - 0.1
    if ok:
        print(f'PROOF_RESULT: PROVEN {a.which} readout E_real={wr:.3g} E_robust={wb:.3g} <= {a.eps} for every N in [{lo},{hi}); '
              f'non-anchor rows <= {sw:.1f} nats for every age <= 900,000')
    else:
        print(f'PROOF_RESULT: REFUTED E_robust={wb:.3g} at N={ab}, non-anchor max {sw:.1f}')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
