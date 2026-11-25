"""P2 (EXH): neural-mode output byte routing of the 0.5B I/O build, on the real exported weights.

Claim (A) char head, L7 q-head 0 / kv group 0.  For a query on a frame row with MSEL[25] = 1
(the PRTF frame's MEM-marker row) at any position p <= 32767, over every key position
p - D (D in [0, p]) and every key type (ISBYTE in {0,1}, BOS/END park lane in {0,1}), the key
at D = 19 (the AX byte-0 token, a byte) out-scores every other key by at least MARGIN logits
(after the 1/8 scale), with the fp32 RoPE angle error (<= 2 * 2^-24 * theta_j * 32767 rad per
side) included.  Hence its softmax weight is >= 1 - 32768 exp(-MARGIN), and IO_CH (L7 output)
is within 3 * 1.5 * (1 - weight) + rounding of the byte's +-1.5 pattern (BITB lanes are the
embedding at L7: no writer before L10, checked).
Claim (B) route units, L7 FFN.  For all 256 byte values and every 0/1 assignment (+- TAU) of the
gating lanes ROLE[MADDR], OPB[PRTF], BIDX[0..3], the 8 added units write A_BITS[j] within EPS of
bit j of the byte when ROLE=OPB=1 and BIDX=0, and within EPS of 0 otherwise.

  python p2_putc_route.py --full
"""
import argparse, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from wload import W  # noqa: E402

U = 2.0 ** -24
TAU = 0.005
EPS = 0.1   # L21 nib_decode of A_BITS has a 0.5 threshold margin per bit


def silu(z):
    return 0.0 if z < -700 else z / (1.0 + math.exp(-z))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--full', action='store_true'); a = ap.parse_args()
    from c4_min import autonomous_qwen05b_io as IO, autonomous_qwen05b_divmod_endpark as EP, isa
    B = EP.Bands()
    w = W('neural')
    q = w.L(7, 'self_attn.q_proj')[0:64]
    k = w.L(7, 'self_attn.k_proj')[0:64]
    v = w.L(7, 'self_attn.v_proj')[0:64]
    o = w.L(7, 'self_attn.o_proj')
    ONE, M25 = B.ONE[0], B.MSEL[0] + 25
    ISB, BOS, END = B.ISBYTE[0], B.MID[0] + EP.MID_NAMES.index('BOS'), B.MID[0] + EP.MID_NAMES.index('END')
    qcols = set(np.nonzero(q)[1].tolist()); kcols = set(np.nonzero(k)[1].tolist())
    assert qcols <= {ONE, M25}, qcols
    assert kcols <= {ONE, ISB, BOS, END}, kcols
    # other q-heads of kv group 0 at L7: none (fresh group)
    qall = w.L(7, 'self_attn.q_proj')
    for hh in range(1, 7):
        assert np.count_nonzero(qall[hh * 64:(hh + 1) * 64]) == 0
    qvec = q[:, ONE] + q[:, M25]                          # MSEL[25] = 1 row
    theta = np.array([1e6 ** (-j / 32) for j in range(32)])

    def keyvec(isb, park):
        return k[:, ONE] + isb * k[:, ISB] + park * (k[:, BOS])

    def score(D, kv):
        # RoPE: pair j (dims j, j+32) rotated by theta_j * D relative
        qa, qb = qvec[:32], qvec[32:]
        ka, kb = kv[:32], kv[32:]
        c, s = np.cos(np.outer(D, theta)), np.sin(np.outer(D, theta))
        # q_rot(p) . k_rot(p-D) = sum_j (qa ka + qb kb) cos(theta D) + (qa kb - qb ka) sin(theta D)  (HF rotate_half)
        return (c * (qa * ka + qb * kb) + s * (qa * kb - qb * ka)).sum(1) / 8.0

    D = np.arange(0, 32768, dtype=np.float64)
    # angle error bound per pair: both sides' fp32 angle (theta_j * pos) rounding
    dphi = 2 * 2.0 ** -24 * theta * 32767 + 2 * 2.0 ** -24
    target = score(np.array([19.0]), keyvec(1, 0))[0]
    worst_comp, worst_at = -1e9, None
    for isb, park in ((1, 0), (0, 0), (0, 1)):          # byte, other marker/token, BOS/END
        if True:
            kv = keyvec(isb, park)
            sc = score(D, kv)
            amp = np.sqrt(qvec[:32] ** 2 + qvec[32:] ** 2) * np.sqrt(kv[:32] ** 2 + kv[32:] ** 2)
            err = float((amp * dphi).sum()) / 8.0 * 2           # target and competitor both perturbed
            if isb == 1 and park == 0:
                sc[19] = -1e9
            m = int(np.argmax(sc))
            if sc[m] + err > worst_comp:
                worst_comp, worst_at = sc[m] + err, (int(D[m]), isb, park)
    margin = target - worst_comp
    weight_lo = 1.0 / (1.0 + 32768 * math.exp(-margin)) if margin < 700 else 1.0
    io_err = 3 * 1.5 * (1 - weight_lo) + 8 * U
    # value / output wiring
    vcols = {j: np.nonzero(v[j])[0].tolist() for j in range(64) if np.count_nonzero(v[j])}
    assert vcols == {j: [B.BITB[0] + j] for j in range(8)} and all(v[j, B.BITB[0] + j] == 1.0 for j in range(8))
    oc = o[:, 0:64]
    assert set(map(tuple, np.argwhere(oc != 0))) == {(IO.CH_IO[j], j) for j in range(8)}
    for L in range(0, 7):                                   # BITB is the embedding at L7
        for nm in ('self_attn.o_proj', 'mlp.down_proj'):
            assert np.count_nonzero(w.L(L, nm)[B.BITB[0]:B.BITB[0] + 8]) == 0, (L, nm)

    # ---- (B) route units -----------------------------------------------------------------
    g, up, d = w.L(7, 'mlp.gate_proj'), w.L(7, 'mlp.up_proj'), w.L(7, 'mlp.down_proj')
    units = [u for u in range(g.shape[0]) if any(d[B.A_BITS[0] + j, u] != 0 for j in range(8))]
    assert len(units) == 8, units
    ROLE_MADDR, OP = B.ROLE[0] + EP.ROLE_NAMES.index('MADDR'), B.OPB[0] + isa.PRTF
    BIDX = [B.BIDX[0] + r for r in range(4)]
    worst_on, worst_off = 0.0, 0.0
    for u in units:
        gc = {c: float(g[u, c]) for c in np.nonzero(g[u])[0]}
        uc = {c: float(up[u, c]) for c in np.nonzero(up[u])[0]}
        dc = {c: float(d[c, u]) for c in np.nonzero(d[:, u])[0]}
        assert set(gc) == {ONE, ROLE_MADDR, OP, *BIDX}, gc
        (j_dst, dval), = dc.items()
        j = j_dst - B.A_BITS[0]
        assert set(uc) == {IO.CH_IO[j], ONE}
        for combo in range(64):
            lanes = {ROLE_MADDR: combo & 1, OP: (combo >> 1) & 1}
            for r in range(4):
                lanes[BIDX[r]] = (combo >> (2 + r)) & 1
            on = lanes[ROLE_MADDR] == 1 and lanes[OP] == 1 and not any(lanes[b] for b in BIDX)
            for bit in (0, 1):
                io_val = 1.5 if bit else -1.5
                # extreme gate over the +-TAU box on every one-hot lane
                gl = gc[ONE] + sum(gc[c] * (lanes[c] - math.copysign(TAU, gc[c])) for c in lanes)
                gh = gc[ONE] + sum(gc[c] * (lanes[c] + math.copysign(TAU, gc[c])) for c in lanes)
                ul = uc[ONE] + uc[IO.CH_IO[j]] * (io_val - io_err * (1 if uc[IO.CH_IO[j]] > 0 else -1))
                uh = uc[ONE] + uc[IO.CH_IO[j]] * (io_val + io_err * (1 if uc[IO.CH_IO[j]] > 0 else -1))
                outs = [silu(z) * uu * dval for z in (gl, gh) for uu in (ul, uh)]
                lo, hi = min(outs) - 1e-6, max(outs) + 1e-6
                want = float(bit) if on else 0.0
                err = max(abs(lo - want), abs(hi - want))
                if on:
                    worst_on = max(worst_on, err)
                else:
                    worst_off = max(worst_off, err)
    ok = margin > 30 and worst_on < EPS and worst_off < EPS
    summary = (f"weights sha {w.sha[:16]}: char head target score {target:.1f}, best competitor "
               f"{worst_comp:.1f} at (D, isbyte, park)={worst_at} incl. RoPE angle error -> margin {margin:.1f} "
               f"nats, target weight >= {weight_lo:.12f}, IO_CH error <= {io_err:.2e}; route units: "
               f"worst |A_BITS - bit| on {worst_on:.2e}, off {worst_off:.2e} over 256 bytes x 64 gate "
               f"assignments (+-{TAU})")
    if not ok:
        print('PROOF_RESULT: REFUTED ' + summary); sys.exit(1)
    if a.full:
        print('PROOF_RESULT: PROVEN ' + summary); sys.exit(0)
    print('PROOF_RESULT: INCONCLUSIVE (no --full) ' + summary); sys.exit(2)


if __name__ == '__main__':
    main()
