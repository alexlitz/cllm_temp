"""P1 (EXH): offset recovery of the 0.5B I/O build, on the real exported weights.

Claim.  For every input-section row index i in [0, N_MAX) (= 1024) and every row kind
(T_IB data byte, T_IS stdin byte, T_IE/T_IEOF flag), given
  (H1) the counting head delivers x in [x_i (1 - EPSX), x_i (1 + EPSX)], x_i = 1/(i+2),
  (H2) every RMSNorm factor at L0..L3 on the row lies in [1 - 4u, 1 + 4u],
  (H3) at the L0 input the row's lanes are its embedding (ONE = 1, its kind lane = 1, scratch,
       ADRB, G_MEME = 0), and no unit other than the I/O build's added L0..L3 units writes the
       scratch / ADRB lanes (checked here on the weights),
the added units leave, after the L3 FFN,
  * every ADRB lane within EPS_A of the exact cos/sin of the address's nibble
    (address = 0x10000 + i, 0xC00000 + i, 0xE00000 + i by kind),
  * the added G_MEME contribution within EPS_G of 1,
  * every scratch lane within EPS_S of 0.
Every step is a worst-case interval bound valid for ANY fp32 summation order (gamma_K bound
for each K-term dot product, FMA included), SiLU bounded on the whole gate interval.

The counting head itself (H1) is checked structurally here: over the whole vocabulary its key
lane is exactly 0 (input tokens, BOS) or exactly -16 (every other token), its query is the
constant 24 on the ONE lane, power-of-two weights, value = BOS one-hot, so x = n_BOS/(m+1)
up to <= 4 roundings and the out-of-class mass <= 32768 * exp(-47.9) (cos(theta_31 * 32767)
>= 0.9987); EPSX = 16u covers it.

  python p1_offset_bank.py --full [--mode neural|tool] [--shard a/b]
"""
import argparse, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
from wload import W  # noqa: E402

U = 2.0 ** -24
EPSX = 16 * U
NORM = 4 * U
EPS_A, EPS_G, EPS_S = 1e-5, 1e-5, 1e-4


def gamma(k):
    return k * U / (1 - k * U)


def silu_iv(lo, hi):
    """bounds of fp32 SiLU over [lo, hi] (float64 envelope, widened for implementation rounding)."""
    def s(z):
        return 0.0 if z < -700 else z / (1.0 + math.exp(-z))
    pts = [lo, hi] + ([-1.2784645] if lo < -1.2784645 < hi else [])
    v = [s(p) for p in pts]
    a, b = min(v), max(v)
    w = 4 * U * max(abs(a), abs(b)) + 1e-37
    return a - w, b + w


def mul_iv(a, b):
    p = [a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]]
    return min(p), max(p)


def dot_iv(weights, ivs):
    """sum_c w_c * iv_c with gamma_K rounding bound (any order, FMA)."""
    lo = hi = mag = 0.0
    k = 0
    for w, (a, b) in zip(weights, ivs):
        if w == 0.0:
            continue
        p = mul_iv((w, w), (a, b))
        lo += p[0]
        hi += p[1]
        mag += max(abs(p[0]), abs(p[1]))
        k += 1
    e = gamma(max(k, 1)) * mag
    return lo - e, hi + e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--full', action='store_true')
    ap.add_argument('--mode', default='neural')
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--rows', type=int, default=0, help='smoke: only the first N row indices')
    a = ap.parse_args()
    from c4_min import autonomous_qwen05b_io as IO
    from c4_min import autonomous_qwen05b_divmod_endpark as EP
    B = EP.Bands()
    w = W(a.mode)
    base = W.__new__(W)
    base.z = np.load(os.environ.get('IO05B_BASE_NPZ', os.path.join(os.path.dirname(ROOT), 'hf_release/llmvm-qwen2.5-0.5b/weights/llmvm_qwen05b.sparse.npz')))
    import json
    base.info = json.loads(bytes(base.z['meta']).decode())
    assert base.info['state_dict_sha256'].startswith(os.environ.get('IO05B_BASE_SHA', '8306321d')), 'base must be v2'
    ONE = B.ONE[0]
    kinds = {'T_IB': (IO.CH_INB, IO.IN_BASE), 'T_IS': (IO.CH_INS, IO.STDIN_BASE), 'T_IE': (IO.CH_INMARK, IO.FLAG_BASE)}
    scratch = list(range(B.ANIB[0], B.ANIB[0] + 32)) + list(range(B.BNIB[0], B.BNIB[0] + 16))
    adrb = list(range(B.ADRB[0], B.ADRB[0] + 16))
    gmeme = B.G_MEME[0]
    targets = scratch + adrb + [gmeme]

    # ---- counting head: structural check over the whole vocabulary --------------------------
    E = w.dense('model.embed_tokens.weight')
    att = lambda n: w.dense(f'model.layers.0.self_attn.{n}.weight')
    q, k, v, o = att('q_proj'), att('k_proj'), att('v_proj'), att('o_proj')
    h, lane = IO.COUNT_HEAD, IO.COUNT_LANE
    qrow = q[h * 64:(h + 1) * 64]
    assert set(map(tuple, np.argwhere(qrow != 0))) == {(lane, ONE)} and qrow[lane, ONE] == 24.0
    krow = k[lane]                                        # kv group 0
    nz = np.nonzero(krow)[0]
    assert all(abs(krow[c]) == 16.0 for c in nz), krow[nz]
    keyval = E[:, nz] @ krow[nz]                          # exact: integer-valued lanes x +-16
    in_class = np.nonzero(keyval == 0.0)[0]
    out_vals = set(np.unique(keyval[keyval != 0.0]).tolist())
    assert out_vals == {-16.0}, out_vals
    expect_in = set(IO.INPUT_IDS) | {EP.T_BOS}
    assert set(in_class.tolist()) == expect_in, (len(in_class), len(expect_in))
    assert np.count_nonzero(k[64 + lane]) == 0 and np.count_nonzero(k[lane + 32]) == 0
    for hh in range(7):
        if hh != h:
            assert np.count_nonzero(q[hh * 64 + lane]) == 0 and np.count_nonzero(q[hh * 64 + lane + 32]) == 0
    bos_lane = 8 + EP.MID_NAMES.index('BOS')
    vr = v[bos_lane]
    assert np.count_nonzero(vr) == 1 and vr[B.MID[0] + EP.MID_NAMES.index('BOS')] == 1.0
    ocol = o[:, h * 64:(h + 1) * 64]
    assert set(map(tuple, np.argwhere(ocol != 0))) == {(IO.CH_IN_RECIP, bos_lane)} and ocol[IO.CH_IN_RECIP, bos_lane] == 1.0
    theta31 = 1e6 ** (-31 / 32)
    score = 24 * 16 / 8 * math.cos(theta31 * 32767)
    assert score > 47.9, score
    out_mass = 32768 * math.exp(-47.9)
    assert out_mass < U, out_mass

    # ---- added units, layers 0..3 ----------------------------------------------------------
    layers = {}
    for L in range(4):
        g = w.L(L, 'mlp.gate_proj'); up = w.L(L, 'mlp.up_proj'); d = w.L(L, 'mlp.down_proj')
        layers[L] = (g, up, d)
    # base writers of the target lanes at L0..L3 (FFN down + attention o_proj): none except the
    # base G_MEME store-op units at L3 (gated on opcode AND frame-row MSEL lanes).
    def bdense(key):
        m = base.info['tensors'][key]
        out = np.zeros(int(np.prod(m['shape'])), np.float32)
        out[base.z[f"i{m['slot']}"]] = base.z[f"v{m['slot']}"]
        return out.reshape(m['shape'])
    added = {}
    for L in range(4):
        bd = bdense(f'model.layers.{L}.mlp.down_proj.weight')
        bg = bdense(f'model.layers.{L}.mlp.gate_proj.weight')
        g, up, d = layers[L]
        new = np.nonzero((np.abs(bg).sum(1) == 0) & (np.abs(g).sum(1) != 0))[0]
        old = np.nonzero(np.abs(bg).sum(1) != 0)[0]
        assert np.array_equal(g[old], bg[old]) and np.array_equal(d[:, old], bd[:, old]), L
        for c in scratch + adrb:
            assert np.count_nonzero(bd[c]) == 0, (L, c)
        bo = bdense(f'model.layers.{L}.self_attn.o_proj.weight')
        io_ = w.L(L, 'self_attn.o_proj')
        for c in targets:
            assert np.count_nonzero(io_[c]) == np.count_nonzero(bo[c]) == 0 or c == gmeme, (L, c)
        added[L] = new
    base_gmeme_writers = {L: int(np.count_nonzero(bdense(f'model.layers.{L}.mlp.down_proj.weight')[gmeme])) for L in range(4)}

    plan = {}
    for L in range(4):
        g, up, d = layers[L]
        plan[L] = []
        for u in added[L]:
            gc = np.nonzero(g[u])[0]; uc = np.nonzero(up[u])[0]
            dw = [(c, float(d[c, u])) for c in targets if d[c, u] != 0.0]
            plan[L].append((u, [(int(c), float(g[u, c])) for c in gc], [(int(c), float(up[u, c])) for c in uc], dw))
        # group SiLU pairs: same gate except the ONE coefficient, same up, opposite down
        grouped, k_ = [], 0
        P = plan[L]
        while k_ < len(P):
            if k_ + 1 < len(P):
                u1, g1, u1l, d1 = P[k_]; u2, g2, u2l, d2 = P[k_ + 1]
                strip = lambda gl: sorted((c, x) for c, x in gl if c != ONE)
                if (strip(g1) == strip(g2) and u1l == u2l and [c for c, _ in d1] == [c for c, _ in d2]
                        and all(x == -y for (_, x), (_, y) in zip(d1, d2)) and d1):
                    a1 = dict(g1).get(ONE, 0.0); a2 = dict(g2).get(ONE, 0.0)
                    grouped.append(('pair', strip(g1), a1, a2, u1l, d1))
                    k_ += 2
                    continue
            u0, g0, ul0, d0 = P[k_]
            if (g0 == [(ONE, 32.0)] and len(ul0) == 1 and ul0[0][1] == 1.0 and len(d0) == 1
                    and d0[0][0] == ul0[0][0] and d0[0][1] == -1.0 / 32):
                grouped.append(('clear', d0[0][0]))      # lane <- lane * (1 - (1 +- 12u))
                k_ += 1
                continue
            grouped.append(('unit',) + P[k_])
            k_ += 1
        plan[L] = grouped
    lo_s, hi_s = (int(x) for x in a.shard.split('/'))
    n_rows = a.rows or IO.N_MAX
    worst = dict(adrb=0.0, gmeme=0.0, scratch=0.0, units=sum(len(x) for x in added.values()))
    checked = 0
    for kname, (kch, kbase) in kinds.items():
        for i in range(n_rows):
            if i % hi_s != lo_s:
                continue
            xi = 1.0 / (i + 2)
            res = {c: (0.0, 0.0) for c in targets}       # added-unit contributions so far
            fixed = {ONE: (1.0, 1.0), IO.CH_IN_RECIP: (xi * (1 - EPSX), xi * (1 + EPSX)),
                     IO.CH_INB: (0.0, 0.0), IO.CH_INS: (0.0, 0.0), IO.CH_INMARK: (0.0, 0.0)}
            fixed[kch] = (1.0, 1.0)
            for L in range(4):
                normed = {}
                for c, (x0, x1) in list(fixed.items()) + list(res.items()):
                    normed[c] = (min(x0 * (1 - NORM), x0 * (1 + NORM)), max(x1 * (1 - NORM), x1 * (1 + NORM)))
                acc = {}
                cleared = set()
                for item in plan[L]:
                    if item[0] == 'clear':
                        cleared.add(item[1])
                        continue
                    if item[0] == 'unit':
                        _, u, gl, ul, dw = item
                        gi = dot_iv([wt for _, wt in gl], [normed[c] for c, _ in gl])
                        ui = dot_iv([wt for _, wt in ul], [normed[c] for c, _ in ul])
                        oi = mul_iv(silu_iv(*gi), ui)
                        e = U * max(abs(oi[0]), abs(oi[1]))
                        oi = (oi[0] - e, oi[1] + e)
                        for c, wt in dw:
                            p_ = mul_iv((wt, wt), oi)
                            acc.setdefault(c, []).append((p_, max(abs(p_[0]), abs(p_[1]))))
                        continue
                    _, gl, a1, a2, ul, dw = item
                    kk = len(gl) + 1
                    C = (sum(min(wt * normed[c][0], wt * normed[c][1]) for c, wt in gl),
                         sum(max(wt * normed[c][0], wt * normed[c][1]) for c, wt in gl))
                    magC = sum(abs(wt) * max(abs(normed[c][0]), abs(normed[c][1])) for c, wt in gl)
                    n1 = normed[ONE]
                    gs = []
                    for aa in (a1, a2):
                        r = gamma(kk) * (magC + abs(aa) * n1[1])
                        t_ = mul_iv((aa, aa), n1)
                        gs.append((C[0] + t_[0] - r, C[1] + t_[1] + r, r))
                    ui = dot_iv([wt for _, wt in ul], [normed[c] for c, _ in ul])
                    if gs[0][0] >= 18 and gs[1][0] >= 18:
                        # both on the identity branch: the common part cancels exactly
                        dd = mul_iv((a1 - a2, a1 - a2), n1)
                        big = max(abs(gs[0][1]), abs(gs[1][1]))
                        err = gs[0][2] + gs[1][2] + 2 * big * (4 * U + math.exp(-min(gs[0][0], gs[1][0])))
                        diff = (dd[0] - err, dd[1] + err)
                        o = mul_iv(diff, ui)
                        for c, wt in dw:
                            p_ = mul_iv((wt, wt), o)
                            acc.setdefault(c, []).append((p_, 2 * abs(wt) * ui[1] * big * (1 + U)))
                        continue
                    for (glo, ghi, _), wsign in ((gs[0], 1.0), (gs[1], -1.0)):
                        oi = mul_iv(silu_iv(glo, ghi), ui)
                        e = U * max(abs(oi[0]), abs(oi[1]))
                        oi = (oi[0] - e, oi[1] + e)
                        for c, wt in dw:
                            p_ = mul_iv((wsign * wt, wsign * wt), oi)
                            acc.setdefault(c, []).append((p_, max(abs(p_[0]), abs(p_[1]))))
                new = {}
                for c in cleared:
                    acc.setdefault(c, [])
                for c, terms in acc.items():
                    lo = res[c][0]; hi = res[c][1]; mag = max(abs(lo), abs(hi))
                    if c in cleared:                 # old value minus its own (1 +- 12u) copy
                        lo, hi = -12 * U * mag, 12 * U * mag
                    for p, m_ in terms:
                        lo += p[0]; hi += p[1]; mag += m_
                    e = gamma(len(terms) + 1) * mag
                    new[c] = (lo - e, hi + e)
                res.update(new)
            addr = kbase + i
            for n in range(8):
                ang = 2 * math.pi * ((addr >> (4 * n)) & 15) / 16
                for comp, val in ((0, math.cos(ang)), (1, math.sin(ang))):
                    lo, hi = res[adrb[2 * n + comp]]
                    err = max(abs(lo - val), abs(hi - val))
                    worst['adrb'] = max(worst['adrb'], err)
                    if err > EPS_A:
                        print(f'PROOF_RESULT: REFUTED {kname} i={i} ADRB nibble {n}.{comp} in [{lo},{hi}] want {val}')
                        sys.exit(1)
            lo, hi = res[gmeme]
            worst['gmeme'] = max(worst['gmeme'], abs(lo - 1), abs(hi - 1))
            if max(abs(lo - 1), abs(hi - 1)) > EPS_G:
                print(f'PROOF_RESULT: REFUTED {kname} i={i} G_MEME in [{lo},{hi}]'); sys.exit(1)
            for c in scratch:
                lo, hi = res[c]
                worst['scratch'] = max(worst['scratch'], abs(lo), abs(hi))
                if max(abs(lo), abs(hi)) > EPS_S:
                    print(f'PROOF_RESULT: REFUTED {kname} i={i} scratch lane {c} in [{lo},{hi}]'); sys.exit(1)
            checked += 1
    summary = (f"mode={a.mode} weights sha {w.sha[:16]} (npz file sha {w.file_sha[:16]}); rows {checked} "
               f"(i in [0,{n_rows}) shard {a.shard} x 3 kinds); worst |ADRB err| {worst['adrb']:.3g}, "
               f"|G_MEME-1| {worst['gmeme']:.3g}, |scratch| {worst['scratch']:.3g}; added units L0-3 "
               f"{worst['units']}; base G_MEME writers L0-3 {base_gmeme_writers}; counting head: "
               f"{len(in_class)} in-class ids with key exactly 0, all others exactly -16")
    if a.full and n_rows == IO.N_MAX:
        print('PROOF_RESULT: PROVEN ' + summary); sys.exit(0)
    print('PROOF_RESULT: INCONCLUSIVE smoke only: ' + summary); sys.exit(2)


if __name__ == '__main__':
    main()
