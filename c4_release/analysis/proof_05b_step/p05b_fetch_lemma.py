"""FETCH LEMMA (opcode / immediate fetch by PC) for the canonical 0.5B weights.

Statement (checked exhaustively by this script against the real layer-2 q/k weights):

  Heads L2.h0 (fetch_op, kv group 0) and L2.h7 (fetch_imm, kv group 1).  Let the
  normalised layer-2 input satisfy the hypothesis H_F(delta):
    * query row (any emitting row):  ONE in 1+-delta, PCB_b in 1.5*s_b(P)+-delta (b<16),
      where P = low 16 bits of the PC of the instruction being executed;
    * the instruction-anchor row of instruction i (its last immediate byte; the only row
      with G_INSTRE = 1):  ONE, G_INSTRE in 1+-delta, IDXB_b in 1.5*s_b(i)+-delta;
    * every other row:  ONE in 1+-delta, G_INSTRE in 0+-delta, IDXB_b in 0+-delta.
  Then for EVERY P in [0, 2^16), every key index i != P (mod 2^16), every query-key
  distance 0 <= Delta <= D for the matching and for every competing key, and every
  absolute position <= PMAX, the pre-softmax score of the matching anchor row exceeds
  that of every other row by at least GAP, including the fp32 RoPE angle error and an
  fp32 dot-product error bound that holds for any summation order.  With the 1/8 SDPA
  scale, GAP/8 > 104 means exp(score - max) underflows to exactly 0.0 in fp32 for every
  non-matching row, so the head output is exactly the matching row's value vector.

  The program can therefore hold up to 65,536 instructions (distinct low-16-bit
  indices); the positional reach is D (context positions between the current frame and
  the first instruction).  The script also reports the largest D (power-of-2 search)
  for which the statement holds.

Columns and RoPE frequencies are taken from the stored weights / the stock Qwen2 RoPE
formula; the lane->band mapping is read from the builder's ``Bands`` (no retyped
constants) and the script asserts the two heads read nothing else on the lanes that
carry signal.

  python p05b_fetch_lemma.py [--delta 0.1] [--D 4096] [--pmax 1048576] [--scan]
"""
from __future__ import annotations
import argparse, itertools, json, math, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import p05b_model as PM  # noqa: E402

U = 2.0 ** -24
HD = 64


def bands():
    from c4_min import autonomous_qwen05b_divmod_endpark as E
    B = E.Bands()
    return dict(ONE=B.ONE[0], PCB=B.PCB[0], IDXB=B.IDXB[0], G=B.G_INSTRE[0])


def mats():
    raw = PM._raw()
    out = {}
    for nm in ("q", "k"):
        i, v, (o, inn) = raw[f"model.layers.2.self_attn.{nm}_proj.weight"]
        M = np.zeros((o, inn))
        M[i // inn, i % inn] = v
        out[nm] = M
    return out


# ---------------------------------------------------------------- intervals ----
def imul(a, b):
    p = [a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]]
    return (min(p), max(p))


def iadd(*xs):
    return (sum(x[0] for x in xs), sum(x[1] for x in xs))


def lin(row, box):
    """interval of sum_c row[c] * x_c, x_c in box[c] (box: dict col -> (lo, hi))"""
    cols = np.nonzero(row)[0]
    lo = hi = 0.0
    for c in cols:
        a, b = box.get(int(c), (0.0, 0.0))
        lo += min(row[c] * a, row[c] * b)
        hi += max(row[c] * a, row[c] * b)
    return (lo, hi)


def trig(theta, D, pmax):
    """intervals of cos(phi), sin(phi) for phi in [0, theta*D] widened by the fp32
    angle error of the absolute-angle RoPE (two angles, each <= pmax*theta)."""
    eps = 8 * U * pmax * theta + 1e-6
    a, b = -eps, theta * D + eps
    assert b < math.pi / 2
    c = (math.cos(max(abs(a), b)) - 1e-12, 1.0)
    s = (math.sin(a) - 1e-12, math.sin(b) + 1e-12)
    return c, s


def run(D, delta, pmax, want_detail=False):
    bd = bands()
    W = mats()
    theta = [PM.THETA ** (-(2 * j) / HD) for j in range(HD // 2)]
    res = {}
    for head, grp in ((0, 0), (7, 1)):
        Q = W["q"][head * HD:(head + 1) * HD]
        K = W["k"][grp * HD:(grp + 1) * HD]
        sig = [j for j in range(HD) if np.any(Q[j])]
        allowed = {bd["ONE"]} | set(range(bd["PCB"], bd["PCB"] + 16))
        kallowed = {bd["ONE"], bd["G"]} | set(range(bd["IDXB"], bd["IDXB"] + 16))
        for j in sig:
            assert set(np.nonzero(Q[j])[0].tolist()) <= allowed, (head, j)
            assert set(np.nonzero(K[j])[0].tolist()) <= kallowed, (grp, j)
        pairs = sorted({j % 32 for j in sig})

        def qbox(bits):
            b = {bd["ONE"]: (1 - delta, 1 + delta)}
            for k in range(16):
                s = 1.5 if (bits >> k) & 1 else -1.5
                b[bd["PCB"] + k] = (s - delta, s + delta)
            return b

        def kbox(bits):            # bits None: non-anchor row
            b = {bd["ONE"]: (1 - delta, 1 + delta)}
            b[bd["G"]] = (1 - delta, 1 + delta) if bits is not None else (-delta, delta)
            for k in range(16):
                if bits is None:
                    b[bd["IDXB"] + k] = (-delta, delta)
                else:
                    s = 1.5 if (bits >> k) & 1 else -1.5
                    b[bd["IDXB"] + k] = (s - delta, s + delta)
            return b

        # which PC / index bits feed each RoPE pair (lane j and j+32)
        def bits_of(lanes, M, base):
            out = set()
            for j in lanes:
                for c in np.nonzero(M[j])[0]:
                    if base <= c < base + 16:
                        out.add(int(c) - base)
            return sorted(out)

        # Score of key k at RoPE angle phi on pair (a, b):  q . g(k, phi) with
        #   g_a = k_a cos + k_b sin,   g_b = k_b cos - k_a sin.
        # The query is ONE vector shared by all keys, so the gap match - other is
        # q . (g(k_match, phi) - g(k_other, phi')), bounded with q used once.
        def isub(x, y):
            return (x[0] - y[1], x[1] - y[0])

        tables, absS = {}, 0.0
        for p in pairs:
            la, lb = p, p + 32
            qb = bits_of((la, lb), Q, bd["PCB"])
            kb = bits_of((la, lb), K, bd["IDXB"])
            assert qb == kb, (p, qb, kb)
            c, s = trig(theta[p], D, pmax)
            kinds = list(range(1 << len(kb))) + [None]

            def kiv(kind):
                if len(kb) == 0:           # gate pair: kind 0 = anchor row, None = other
                    I = 0 if kind is not None else None
                else:
                    I = None if kind is None else sum(((kind >> t) & 1) << b
                                                       for t, b in enumerate(kb))
                return lin(K[la], kbox(I)), lin(K[lb], kbox(I))
            KI = {kd: kiv(kd) for kd in kinds}
            kabs = max(max(map(abs, a)) + max(map(abs, b)) for a, b in KI.values())
            # The gap term of this pair is multilinear in the 10 interval variables
            # (qa, qb, ka_m, kb_m, ka_o, kb_o, c_m, s_m, c_o, s_o): its minimum over the
            # box is attained at a vertex, so enumerating the 1024 vertices is exact
            # (the (c, s) box over-approximates the circle arc: sound).
            V = np.array(list(itertools.product((0, 1), repeat=10)), dtype=np.int64)
            tab = {}
            for pv in range(1 << len(qb)):
                P = sum(((pv >> t) & 1) << b for t, b in enumerate(qb))
                qa, qbv = lin(Q[la], qbox(P)), lin(Q[lb], qbox(P))
                tab.setdefault("abs", {})[pv] = (max(map(abs, qa)) + max(map(abs, qbv))) * kabs
                mkind = pv if len(qb) else 0
                for ko in kinds:
                    iv = [qa, qbv, KI[mkind][0], KI[mkind][1], KI[ko][0], KI[ko][1], c, s, c, s]
                    X = np.array([[iv[j][V[r, j]] for j in range(10)] for r in range(len(V))])
                    QA, QB, KAm, KBm, KAo, KBo, Cm, Sm, Co, So = X.T
                    f = (QA * ((KAm * Cm + KBm * Sm) - (KAo * Co + KBo * So)) +
                         QB * ((KBm * Cm - KAm * Sm) - (KBo * Co - KAo * So)))
                    fmin = float(f.min())
                    tab.setdefault(ko, {})[pv] = fmin - 1e-9 * (1 + abs(fmin))
            tables[p] = (qb, tab, kinds)
            absS += max(tab["abs"].values())
        nbits = {p: len(tables[p][0]) for p in pairs}
        cam = [p for p in pairs if nbits[p] > 0]
        gate = [p for p in pairs if nbits[p] == 0]
        assert sum(nbits.values()) == 16 and len(gate) >= 1
        g_instr = sum(tables[p][1][0][0] for p in gate)      # other key is an anchor row
        g_non = sum(tables[p][1][None][0] for p in gate)     # other key is a non-anchor row
        n_terms = 2 * len(pairs)
        # each score: dot of rotated vectors (n_terms products, any order) + rotation
        # (2 products + 1 add per lane on each side): relative error <= gamma_n + 8u
        fp_err = 2 * (n_terms * U / (1 - n_terms * U) + 8 * U) * absS
        worst = (math.inf, None)
        for P in range(1 << 16):
            base, alt, non = 0.0, [], 0.0
            for p in cam:
                qb, tab, kinds = tables[p]
                pv = sum(((P >> b) & 1) << t for t, b in enumerate(qb))
                lows = [tab[ko][pv] for ko in kinds if ko is not None]
                lo_any = min(lows)
                lo_diff = min(v for ko, v in enumerate(lows) if ko != pv)
                base += lo_any
                alt.append(lo_diff - lo_any)
                non += tab[None][pv]
            # at least one CAM pair differs: choose the pair whose forced difference
            # costs the least (alt >= 0), the others take their minimum over all kinds
            gap_mis = base + min(alt) + g_instr
            gap_non = non + g_non
            gap = min(gap_mis, gap_non) - fp_err
            if gap < worst[0]:
                worst = (gap, P, gap_mis, gap_non)
        res[f"L2h{head}"] = dict(gap=worst[0], worst_pc=worst[1], gap_vs_anchor=worst[2],
                                 gap_vs_nonanchor=worst[3], fp_err=fp_err, rope_pairs=pairs)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--D", type=int, default=4096)
    ap.add_argument("--pmax", type=int, default=1 << 20)
    ap.add_argument("--scan", action="store_true")
    a = ap.parse_args()
    r = run(a.D, a.delta, a.pmax)
    gmin = min(v["gap"] for v in r.values())
    out = dict(D=a.D, delta=a.delta, pmax=a.pmax, heads=r, min_gap=gmin,
               exact_zero=bool(gmin / 8 > 104))
    if a.scan:
        best = None
        for e in range(8, 20):
            D = 1 << e
            try:
                rr = run(D, a.delta, a.pmax)
            except AssertionError:
                break
            g = min(v["gap"] for v in rr.values())
            out.setdefault("scan", {})[D] = g
            if g / 8 > 104:
                best = D
        out["max_D_exact_zero"] = best
    res = Path(__file__).resolve().parent / "results"
    res.mkdir(exist_ok=True)
    (res / f"fetch_lemma_D{a.D}_d{a.delta}.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, default=float))
    if gmin / 8 > 104:
        print("PROOF_RESULT: PROVEN fetch lemma: L2 heads 0/7, all 65,536 PC values x all "
              "index patterns x Delta<=%d x abs pos<=%d, box delta=%g: min score gap %.1f "
              "(%.1f nats > 104: non-matching softmax weights are exactly 0 in fp32)"
              % (a.D, a.pmax, a.delta, gmin, gmin / 8))
        sys.exit(0)
    if gmin > 0:
        print("PROOF_RESULT: INCONCLUSIVE gap %.1f > 0 but %.1f nats < 104 (not exact-zero)"
              % (gmin, gmin / 8))
    else:
        print("PROOF_RESULT: REFUTED min gap %.2f <= 0 at %s" % (gmin, r))
    sys.exit(1)


if __name__ == "__main__":
    main()
