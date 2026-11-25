"""FETCH LEMMA over the whole context for the v2 weights (fetch CAM phase-compensated).

Same statement and the same exhaustive vertex/PC enumeration as p05b_fetch_lemma.py (L2 heads
0/7, every P in [0, 2^16), every competing index, hypothesis H_F with box delta), but for
every query/key distance 0 <= Delta <= 32,767 at every absolute position <= 32,767:

  * The fetch CAM pairs (24..31) are pre-rotated in the L1 FFN by the L0-FFN spline
    coefficients c_n(p) ~ exp(i theta_n p) (autonomous_qwen05b_v2_fixes.
    apply_fetch_phase_compensation).  After RoPE each side carries the residual phasor
    g_n(p) = T_n(p) * conj(c_n(p)) where T_n(p) is the fp32 RoPE table the stock module
    computes.  The L0 spline is asserted identical to the memory CAM's L9 spline and the
    L1 rotation to the L10 pattern, so the per-position bound E_n(p) of
    PROOF_05B_MEMORY_READ_PATH C1 (prove_memcam.spline_eps, every p in [0, 32768), robust
    tier = any fp32 summation order) applies; E_n = max_p E_n(p).
    The relative factor g_n(p_q) conj(g_n(p_k)) then lies in the box
    [1 - e_n, 1 + e_n] x [-e_n, e_n], e_n = 2 E_n + E_n^2, which replaces the
    uncompensated RoPE arc of the CAM pairs in the vertex enumeration (sound: the box
    contains the disk).
  * The gate pair (23, G_INSTRE) is NOT compensated: it keeps the exact arc
    [-eps, theta_23 * D], now with a general cos/sin interval valid past pi/2.
Structure asserted on the stored weights: the L1 FFN rewrites PCB/IDXB only through the
rotation pattern, the L0 FFN writes QAXB[0:16] only through the spline, the L1 FFN clears it.

  python p05b_fetch_lemma_comp.py [--delta 0.01] [--D 32767] [--pmax 32767]
"""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p05b_fetch_lemma as FL  # noqa: E402
import p05b_model as PM  # noqa: E402

U = 2.0 ** -24
NPOS = 32768


def silu(z):
    return z / (1.0 + np.exp(-z))


def sparse_rows(name):
    i, v, (o, inn) = PM._raw()[name]
    return i // inn, i % inn, v.astype(np.float64), (o, inn)


def compensation_eps(dump, tier):
    """Per-pair bound E_n = max_p |g_n(p) - 1| for the fetch compensation.

    The L0 fetch spline is asserted unit-for-unit identical (gate/up/down values, same ONE /
    x-scalar inputs, same QAXB[0:16] outputs) to the L9 memory spline, and every L1 rotation /
    clear unit has the L10 pattern (one +-1 coefficient gate, one source, one +-1 destination;
    clears gate ONE 32, down -1/32).  The fp32 function evaluated is therefore the one
    PROOF_05B_MEMORY_READ_PATH's C1 bounds; its spline_eps (robust tier: any summation order;
    includes the x-scalar error, SiLU, down sum, rotation, RoPE table and an L8-clear slack that
    only over-covers L0) is reused on the same weight dump.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "proof_05b_memread"))
    import prove_memcam as PMC
    from memread_lib import W
    w = W(dump)
    S = PMC.structure(w)
    PMC.l8_clear_and_l10_rotation(w, S)
    phase, xs = S["phase"], S["xs"]

    def spline_units(L):
        gi, gv = w.sparse(L, "gate_proj"); ui, uv = w.sparse(L, "up_proj"); di, dv = w.sparse(L, "down_proj")
        units = np.unique(di[np.isin(di[:, 0], phase), 1])
        rows = []
        for u in units:
            g = tuple(sorted((int(c), float(v)) for (r, c), v in zip(gi, gv) if r == u))
            up = tuple(sorted((int(c), float(v)) for (r, c), v in zip(ui, uv) if r == u))
            dn = tuple(sorted((int(r), float(v)) for (r, c), v in zip(di, dv) if c == u))
            rows.append((g, up, dn))
        return sorted(rows)
    l0 = spline_units(0)
    assert all(set(c for c, _ in g) <= {S["ONE"], xs} for g, _, _ in l0)
    assert l0 == spline_units(9), "fetch spline differs from the memory spline"
    # L1 rotation/clear pattern
    from c4_min import autonomous_qwen05b_divmod_endpark as E
    B = E.Bands()
    band = set(range(B.PCB[0], B.PCB[0] + 16)) | set(range(B.IDXB[0], B.IDXB[0] + 16))
    gi, gv = w.sparse(1, "gate_proj"); ui, uv = w.sparse(1, "up_proj"); di, dv = w.sparse(1, "down_proj")
    units = np.unique(di[np.isin(di[:, 0], sorted(band | set(phase))), 1])
    assert len(units) == 176, len(units)
    for u in units:
        g = {int(c): float(v) for (r, c), v in zip(gi, gv) if r == u}
        up = {int(c): float(v) for (r, c), v in zip(ui, uv) if r == u}
        dn = {int(r): float(v) for (r, c), v in zip(di, dv) if c == u}
        assert len(up) == 1 and len(dn) == 1 and list(up.values()) == [1.0], (u, g, up, dn)
        if list(g) == [S["ONE"]]:
            assert g[S["ONE"]] == 32.0 and list(dn.values()) == [-1 / 32] and list(dn) == list(up)
        else:
            assert len(g) == 1 and list(g)[0] in phase and abs(list(g.values())[0]) == 1.0
            assert list(up)[0] in band and list(dn)[0] in band and abs(list(dn.values())[0]) == 1.0
    A = PMC.ASSUMPTIONS
    Er, Ecomp, _ = PMC.spline_eps(w, S, A)
    if tier == "real":
        Er = Ecomp * (1 + A["E_RAW"]) + A["E_RAW"]
    return Er.max(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delta", type=float, default=0.01)
    ap.add_argument("--D", type=int, default=NPOS - 1)
    ap.add_argument("--pmax", type=int, default=NPOS - 1)
    ap.add_argument("--weights", required=True, help="weight dump of analysis/proof_05b_memread/extract_weights.py")
    ap.add_argument("--tier", default="robust", choices=["robust", "real"])
    a = ap.parse_args()
    E = compensation_eps(a.weights, a.tier)
    eps = {24 + n: 2 * E[n] + E[n] ** 2 for n in range(8)}
    theta = [PM.THETA ** (-(2 * j) / 64) for j in range(32)]
    orig_trig = FL.trig

    def trig(th, D, pmax):
        pair = min(range(32), key=lambda j: abs(theta[j] - th))
        if pair in eps:
            e = eps[pair]
            return (1 - e, 1 + e), (-e, e)
        ea = 8 * U * pmax * th + 1e-6
        lo, hi = -ea, th * D + ea
        assert hi < math.pi
        c = (math.cos(hi) - 1e-12, 1.0)
        s = (math.sin(lo) - 1e-12, (1.0 if hi >= math.pi / 2 else math.sin(hi)) + 1e-12)
        return c, s
    FL.trig = trig
    r = FL.run(a.D, a.delta, a.pmax)
    FL.trig = orig_trig
    gmin = min(v["gap"] for v in r.values())
    out = dict(D=a.D, delta=a.delta, pmax=a.pmax, tier=a.tier, compensation_E=E.tolist(),
               box_eps={str(k): v for k, v in eps.items()}, heads=r, min_gap=gmin)
    res = Path(__file__).resolve().parent / "results"
    res.mkdir(exist_ok=True)
    (res / f"fetch_lemma_comp_D{a.D}_d{a.delta}.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, default=float))
    if gmin / 8 > 104:
        print("PROOF_RESULT: PROVEN fetch lemma (phase-compensated fetch): L2 heads 0/7, all 65,536 PC "
              "values x all index patterns x Delta<=%d x abs pos<=%d, box delta=%g, %s-tier compensation "
              "residual max E=%.2e: min score gap %.1f (%.1f nats > 104: non-matching softmax "
              "weights are exactly 0 in fp32)" % (a.D, a.pmax, a.delta, a.tier, float(E.max()), gmin, gmin / 8))
        sys.exit(0)
    print("PROOF_RESULT: %s min gap %.2f (%.1f nats), E=%s" % ("INCONCLUSIVE" if gmin > 0 else "REFUTED",
          gmin, gmin / 8, E.tolist()))
    sys.exit(1)


if __name__ == "__main__":
    main()
