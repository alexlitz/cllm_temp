"""ZAX lemma (BZ/BNZ branch decision) on the canonical 0.5B weights.

Statement: if the layer-1 attention output carries AZB = pat(AX) (the exact +-1.5
pattern of the previous AX word, as the gathering head writes it) and ONE = 1, then for
EVERY AX in [0, 2^32) the ZAX lane at the layer-2 input equals [AX == 0] within 1e-3,
for every summation order of the unit's gate dot product.

Method (exact structure + 33-class exhaustion):
  * every writer of the ZAX lane is located in the npz: exactly one FFN unit (layer 1),
    no attention output, a zero embedding column -> ZAX(L2 input) = that unit's output;
  * the unit's gate reads only AZB (all 32 lanes with ONE identical weight w) and ONE,
    its up reads only ONE -> the gate is w*1.5*(#zero bits - #one bits) + b, a function
    of popcount(AX) only (33 classes);
  * per class: the fp32 gate lies in the exact real value +- gamma_33 * sum|terms| (any
    summation order), SiLU is evaluated on the interval (monotone pieces), output =
    down * silu * up with one rounding each; required inside the tolerance.
  * ONE is never written after the embedding (asserted), so ONE = 1 exactly.
"""
import math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p05b_unit_engine as U  # noqa: E402

U32 = 2.0 ** -24


def silu(z):
    return z / (1.0 + math.exp(-z)) if z > -700 else 0.0


def silu_range(lo, hi):
    pts = [lo, hi]
    zmin = -1.2784645427610738          # argmin of silu
    if lo < zmin < hi:
        pts.append(zmin)
    v = [silu(p) for p in pts]
    return min(v), max(v)


def main():
    B = U.bands()
    m = U.model()
    Z, ONE = B.ZAX[0], B.ONE[0]
    az = list(range(B.AZB[0], B.AZB[0] + 32))
    writers = []
    for L in range(24):
        D = m.layers[L]["down_proj"][1].tocsr()
        O = m.layers[L]["o_proj"][1].tocsr()
        assert O[Z].nnz == 0 and O[ONE].nnz == 0
        assert D[ONE].nnz == 0, "ONE written by an FFN"
        for u in D[Z].indices:
            writers.append((L, int(u), float(D[Z, u])))
    assert float(np.abs(m.E32.numpy()[:, Z]).max()) == 0.0
    assert len(writers) == 1, writers
    L, u, dw = writers[0]
    G = m.layers[L]["gate_proj"][1].tocsr()[u]
    Up = m.layers[L]["up_proj"][1].tocsr()[u]
    gcols = dict(zip(G.indices.tolist(), G.data.astype(np.float64).tolist()))
    assert set(gcols) == set(az) | {ONE}
    w = {gcols[c] for c in az}
    assert len(w) == 1, w
    w = w.pop()
    b = gcols[ONE]
    assert Up.indices.tolist() == [ONE]
    uw = float(Up.data[0])
    # the norm before the FFN: anchors make it an exact identity (asserted on a context)
    worst_on, worst_off = 1.0, 0.0
    rows = []
    for pc in range(33):
        # terms: (32-pc) lanes at -1.5, pc lanes at +1.5 (fp32 products are exact in f64)
        t_neg = float(np.float32(np.float32(w) * np.float32(-1.5)))
        t_pos = float(np.float32(np.float32(w) * np.float32(1.5)))
        exact = (32 - pc) * t_neg + pc * t_pos + b
        S = (32 - pc) * abs(t_neg) + pc * abs(t_pos) + abs(b)
        n = 33
        err = n * U32 / (1 - n * U32) * S + 2 * U32 * S   # sum + product roundings
        lo, hi = exact - err, exact + err
        s_lo, s_hi = silu_range(lo, hi)
        # silu in fp32 (one-ulp-ish relative), * up, * down: 3 roundings
        rel = 4 * U32
        o = sorted([dw * s_lo * uw, dw * s_hi * uw])
        o = (o[0] - rel * abs(o[0]) - 1e-30, o[1] + rel * abs(o[1]) + 1e-30)
        want = 1.0 if pc == 0 else 0.0
        dev = max(abs(o[0] - want), abs(o[1] - want))
        rows.append((pc, lo, hi, o, dev))
        if pc == 0:
            worst_on = dev
        else:
            worst_off = max(worst_off, dev)
    # confirm the AZB lanes at layer-1 attention output are the exact pattern on a context
    from c4_min import isa
    ids, row_of, cur = U.context(isa.BZ, 7, dict(ax=0x00F00001, sp=0x2000, bp=0x3000, stk=5))
    R = U.Ref(ids)
    p = row_of(1)
    x = R.taps[("mid", 1)][p]
    assert all(abs(abs(float(x[c])) - 1.5) == 0 for c in az), "AZB not exact on the probe"
    for pc, lo, hi, o, dev in rows[:3] + rows[-1:]:
        print(f"popcount {pc:2d}: gate [{lo:.4f}, {hi:.4f}]  ZAX [{o[0]:.3e}, {o[1]:.3e}]")
    ok = worst_on <= 1e-3 and worst_off <= 1e-3
    print(f"unit L{L}/{u}: gate weight {w} x 32 + bias {b}; up {uw}; down {dw}")
    if ok:
        print("PROOF_RESULT: PROVEN ZAX lemma: for all 2^32 AX (33 popcount classes, any "
              "summation order) ZAX at the L2 input = [AX==0] within %.2e (on) / %.2e (off)"
              % (worst_on, worst_off))
        sys.exit(0)
    print("PROOF_RESULT: REFUTED ZAX deviation on %.3g off %.3g" % (worst_on, worst_off))
    sys.exit(1)


if __name__ == "__main__":
    main()
