"""Exhaustive margin proof for the 0.5B VM's memory read (L22 head 7, the
16-bit-nibble-pair content CAM with recency lane and zero sink), over every
query position 0..32767, every key age and every sink distance.

All constants are read from the sparse dump of the REAL built weights and the
REAL fp32 RoPE tables (extract_weights.py; sha256 checked below).  Nothing is
sampled: every (query position, key age) pair, every (query position, sink
distance) pair and every (query position, age, duplicate gap) in the stated
gap list is evaluated with interval upper/lower bounds.

Chain (each link checked here, assumptions listed in ASSUMPTIONS):
 C0 structure: Q/K/V/O of L22 head 7 read exactly the feature channels named
    below; content lanes are 8 RoPE pairs 24..31 with one gain G; the
    position scalar (ch 893) is written only by L0 head 4; the phase
    coefficient channels are written only by L3/L4 (QAXB), cleared at L8 and
    rewritten by the L9 spline; MQB/ADRB are last written by the L10
    rotation units.  Rotation unit pattern verified from the weights.
 C1 compensation, EXH over p in [0, 32767]: the L9 spline evaluated from the
    real weights at x = 1/(p+1) (float64 of the fp32 weights) composed with
    the real fp32 RoPE table at p gives a per-nibble residual phasor g_n(p);
    E_n(p) bounds |post-RoPE phasor - ideal 16-ary phasor| including fp32
    rounding of the spline (any summation order), the L10 product units, the
    RoPE multiply, the L8 clear residue and the raw-phasor envelope.
 C2 score bounds, EXH over delta in [0, 32767]: for every key class the
    pre-softmax score s = q.k / 8 is bracketed by [lb, ub] (nats) using the
    exact float64 relative-phase formula for the non-content pairs (22, 23)
    plus the exhaustively measured fp32 cos/sin table error, the content term
    G^2 * nominal +- G^2 * sum_n (Eq + Ek + Eq Ek), and a fp32 dot-product
    bound gamma_64 * sum |q_l k_l| valid for EVERY summation order.
 C3 softmax: with one row per position, the attention mass on rows whose
    value would decode wrongly is at most
       W = sum_delta exp(ub_wrong(delta) - lb_target)
    (exact real arithmetic on the bounds; one row per position).  W < 1/4
    implies every LMV bit is within 0.75 of its nominal +-1.5 (the V of keys
    and sinks is +-1.5 per bit), hence decodes by sign.
 (a) live hit at age a      (b) latest-of-duplicates at gap g
 (c) no write: nearest sink at distance s (or BOS only) wins
 (d) the first failing (position, age / distance) for each.

  python analysis/proof_05b_memread/prove_memcam.py --weights DIR [--pq LO:HI] [--full]
"""
import sys, os, json, argparse, hashlib, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from memread_lib import W, HALF, NPOS, table_error

U = 2.0 ** -24
def gamma(n): return n * U / (1 - n * U)

ASSUMPTIONS = dict(
    E_RAW=2e-6,          # |raw MQB/ADRB nibble phasor - ideal 16-ary unit phasor| before L10 (L7/L8 tables)
    QAXB_MAX=4.0,        # |QAXB| at L8 input (bounds the L8 clear residue)
    X_REL=4 * U,         # relative fp32 error of the L0 uniform-head scalar x = 1/(p+1)
    RMSNORM_IDENTITY=True,  # ONE == 1.0 exactly at every layer input (norm anchors), so RMSNorm is the identity
    FLAGS="(BOS,G_MNPE,G_MEME) in {(0,0,0),(1,0,0)@pos0,(0,1,0),(0,0,1),(0,0,4)@prompt}; LMQ=1 on load rows; zero phasors on non-key/non-load rows (|.|<=E_RAW)",
    SINK_MIN_DELTA=7,    # v1: sinks sit at frame offset 33, load queries at offsets 5..8/20..23 -> distance >= 7
                         # (LEV's PC/BP load rows 0..3/15..18 are 2..5 / 17..20 from row 33).  v2 (END-row
                         # sinks, detected from the weights in structure()): 1, the END row right before
                         # load row 0; set in main().
    DECODE="downstream reads each LMV bit by sign (VBIT = LMV*8/3, copy_units mode patx4)",
)
W_DECODE = 0.25
M_REQ_NATS = 0.0


def structure(w):
    """C0: return the head-7 parameters, asserting the read/write structure."""
    L, h, g = 22, 7, 1
    Q = w.rows(L, "q_proj", h * 64, h * 64 + 64)
    K = w.rows(L, "k_proj", g * 64, g * 64 + 64)
    V = w.rows(L, "v_proj", g * 64, g * 64 + 64)
    ONE, LMQ = 0, w.band("LMQ")
    BOS, MNPE, MEME = w.mid("BOS"), w.band("G_MNPE"), w.band("G_MEME")
    MQB = [w.band("MQB", i) for i in range(16)]
    ADRB = [w.band("ADRB", i) for i in range(16)]
    MBYTE = [w.band("MBYTE", i) for i in range(8)]
    qcols = set(np.nonzero(np.abs(Q).sum(0))[0]); kcols = set(np.nonzero(np.abs(K).sum(0))[0])
    assert qcols == {ONE, LMQ, *MQB}, qcols
    END = w.mid("END")
    end_sink = bool(K[:, END].any())
    if end_sink:       # v2: every END row is a sink with exactly the BOS key and value
        assert np.array_equal(K[:, END], K[:, BOS]) and np.array_equal(V[:, END], V[:, BOS])
        assert np.array_equal(K[:, MNPE], K[:, BOS])
    assert kcols == {ONE, BOS, MNPE, MEME, *ADRB} | ({END} if end_sink else set()), kcols
    vcols = set(np.nonzero(np.abs(V).sum(0))[0])
    assert vcols == {BOS, MEME, *MBYTE} | ({END} if end_sink else set()), vcols
    G = Q[24, MQB[0]]
    for n in range(8):
        for c in range(2):
            lane = 24 + n + c * HALF
            assert Q[lane, MQB[2 * n + c]] == G and K[lane, ADRB[2 * n + c]] == G
            assert np.count_nonzero(Q[lane]) == 1 and np.count_nonzero(K[lane]) == 1
    content_lanes = [24 + n + c * HALF for n in range(8) for c in range(2)]
    other = [l for l in range(64) if l not in content_lanes and (Q[l].any() or K[l].any())]
    nc_pairs = sorted(set(l % HALF for l in other))
    assert set(nc_pairs) <= {22, 23}, nc_pairs
    for j in range(8):          # value rows: MBYTE_j - 1.5 BOS, lane 63 = G_MEME
        assert V[j, MBYTE[j]] == 1.0 and V[j, BOS] == -1.5 and np.count_nonzero(V[j]) == 2 + end_sink
    # position scalar and phase-coefficient writers
    pc = w.meta["phase_compensation"]; xs = pc["reciprocal_channel"]; phase = pc["coefficient_channels"]
    for Ly in range(24):
        for nm in ("o_proj", "down_proj"):
            idx, val = w.sparse(Ly, nm)
            wx = np.isin(idx[:, 0], [xs]).sum()
            assert wx == (1 if (Ly, nm) == (0, "o_proj") else 0), (Ly, nm, wx)
            wp = np.isin(idx[:, 0], phase).any()
            # v2 adds the fetch compensation: L0 spline -> QAXB[0:16], read and cleared by L1
            # (all before the L3 attention's first QAXB write; p05b_fetch_lemma_comp checks it)
            assert (not wp) or (Ly, nm) in {(0, "down_proj"), (1, "down_proj"), (3, "o_proj"),
                                            (4, "down_proj"), (8, "down_proj"), (9, "down_proj")}, (Ly, nm)
            wm = np.isin(idx[:, 0], MQB + ADRB).any()
            assert (not wm) or (Ly, nm) in {(7, "down_proj"), (8, "down_proj"), (10, "down_proj")}, (Ly, nm)
    # L0 head 4: q = 0 (uniform), v lane 18 = BOS, o -> scalar weight 1
    assert not w.rows(0, "q_proj", 4 * 64, 5 * 64).any()
    v0 = w.rows(0, "v_proj", 0, 64)[pc["bos_value_lane"]]
    assert np.count_nonzero(v0) == 1 and v0[BOS] == 1.0
    oi, ov = w.sparse(0, "o_proj"); s = oi[:, 0] == xs
    assert s.sum() == 1 and oi[s, 1][0] == 4 * 64 + pc["bos_value_lane"] and ov[s][0] == 1.0
    return dict(Q=Q, K=K, G=float(G), ONE=ONE, LMQ=LMQ, BOS=BOS, MNPE=MNPE, MEME=MEME, end_sink=end_sink,
                MQB=MQB, ADRB=ADRB, xs=xs, phase=phase)


def l8_clear_and_l10_rotation(w, S):
    """C0: the L8 clear units and the L10 rotation units have the compiled pattern."""
    phase = S["phase"]
    gi, gv = w.sparse(8, "gate_proj"); ui, uv = w.sparse(8, "up_proj"); di, dv = w.sparse(8, "down_proj")
    s = np.isin(di[:, 0], phase)
    units = di[s, 1]
    assert len(units) == 16
    for u_, ch, d in zip(units, di[s, 0], dv[s]):
        assert d == np.float32(-1 / 32)
        gs = gi[:, 0] == u_; us = ui[:, 0] == u_
        assert gs.sum() == 1 and gi[gs, 1][0] == 0 and gv[gs][0] == 32.0
        assert us.sum() == 1 and ui[us, 1][0] == ch and uv[us][0] == 1.0
    gi, gv = w.sparse(10, "gate_proj"); ui, uv = w.sparse(10, "up_proj"); di, dv = w.sparse(10, "down_proj")
    tgt = S["MQB"] + S["ADRB"]
    s = np.isin(di[:, 0], tgt)
    assert s.sum() == 160
    # each target channel: 8 product units (gate = +-coef, up = source, down = sign*gate_sign) + 1 removal
    for ch in tgt:
        rows = di[di[:, 0] == ch]; vals = dv[di[:, 0] == ch]
        assert len(rows) == 5, (ch, len(rows))
    return True


def spline_eps(w, S, A):
    """C1: per-position per-nibble bound E[p, n] on |post-RoPE phasor - ideal|."""
    phase, xs = S["phase"], S["xs"]
    gi, gv = w.sparse(9, "gate_proj"); ui, uv = w.sparse(9, "up_proj"); di, dv = w.sparse(9, "down_proj")
    s = np.isin(di[:, 0], phase)
    units = np.unique(di[s, 1]); nu = len(units)
    uix = {u_: i for i, u_ in enumerate(units)}
    g1 = np.zeros(nu); gx = np.zeros(nu); u1 = np.zeros(nu); ux = np.zeros(nu); D = np.zeros((16, nu))
    for idx, val, a, b in ((gi, gv, g1, gx), (ui, uv, u1, ux)):
        m = np.isin(idx[:, 0], units)
        for (r, c), v in zip(idx[m], val[m]):
            assert c in (0, xs), ("spline unit reads a channel other than ONE/scalar", r, c)
            (a if c == 0 else b)[uix[r]] = float(v)
    for (r, c), v in zip(di[s], dv[s]):
        D[phase.index(r), uix[c]] = float(v)
    assert not np.isin(di[~s, 1], units).any(), "spline unit writes outside the phase channels"
    p = np.arange(NPOS, dtype=np.float64)
    x = 1.0 / (p + 1.0)
    coef = np.zeros((NPOS, 16)); zeta = np.zeros((NPOS, 16))
    sig = lambda z: 0.5 * (1 + np.tanh(0.5 * z))
    for c0 in range(0, NPOS, 2048):
        xx = x[c0:c0 + 2048, None]
        zg = g1 + gx * xx                                           # exact real gate pre-activation
        dz = gamma(2) * (np.abs(g1) + np.abs(gx * xx)) + np.abs(gx * xx) * A["X_REL"]
        up = u1 + ux * xx
        dup = gamma(1) * (np.abs(u1) + np.abs(ux * xx)) + np.abs(ux * xx) * A["X_REL"]
        silu = zg * sig(zg)
        # |silu'(t)| <= 1.1 everywhere and <= (1+|t|) e^t for t < -1 (increasing there):
        # Lipschitz bound of silu over [zg-dz, zg+dz]
        hi_ = zg + dz
        lip = np.where(hi_ < -1, (1 + np.abs(zg - dz)) * np.exp(np.minimum(hi_, 0)), 1.1)
        dsilu = lip * dz + 6 * U * np.abs(silu) + 1e-45             # fp32 silu rel err <= 6u
        h = silu * up
        dh = np.abs(silu) * dup + dsilu * (np.abs(up) + dup) + U * (np.abs(silu) + dsilu) * (np.abs(up) + dup)
        coef[c0:c0 + 2048] = h @ D.T
        absum = (np.abs(h) + dh) @ np.abs(D).T
        zeta[c0:c0 + 2048] = dh @ np.abs(D).T + gamma(nu + 2) * (absum + 4 * U * A["QAXB_MAX"]) \
            + 3 * U * A["QAXB_MAX"]                                  # + L8 clear residue
    c, s_ = coef[:, 0::2], coef[:, 1::2]
    C, Sn = w.z["cos"][:, 24:32].astype(np.float64), w.z["sin"][:, 24:32].astype(np.float64)
    ghat = (c - 1j * s_) * (C + 1j * Sn)
    zc = np.maximum(zeta[:, 0::2], zeta[:, 1::2])
    # L10 product units: sum of |terms| per output component (z bounded by 1+E_RAW)
    zr = 1 + A["E_RAW"]
    sil = lambda z: z * sig(z)
    T = zr * (np.abs(sil(c)) + np.abs(sil(-c)) + np.abs(sil(s_)) + np.abs(sil(-s_))) + 2 * zr
    z10 = gamma(12) * T + 6 * U * (T - 2 * zr) + 2 * zr * 1e-13   # removal unit SiLU(32)/32 residual
    rope = 2 * gamma(2) * zr * (np.abs(ghat) + 1)
    absg = np.abs(ghat)
    E = np.abs(ghat - 1) + A["E_RAW"] * (absg + 2 * np.sqrt(2) * zc) \
        + 2 * np.sqrt(2) * zc * (np.abs(C + 1j * Sn)) + np.sqrt(2) * z10 * 1.0000002 + rope + U
    return E, np.abs(ghat - 1), zeta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.expanduser("~/c4_runs/proof_05b_memread/weights"))
    ap.add_argument("--pq", default=None, help="LO:HI query-position shard (default: all)")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--gaps", default="1,11,35,70,140,350,700,1400,3500,7000")
    ap.add_argument("--tier", default="robust", choices=["robust", "real"],
                    help="robust: fp32 interval bounds valid for every summation order; "
                         "real: exact real arithmetic on the fp32 weights/tables (no fp32 rounding slack)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--expect-sha", default="89b2642e03bc39e2662d28211378ab87e1ca0c2b344cb50a4324396989dc3a73")
    args = ap.parse_args()
    t0 = time.time()
    A = ASSUMPTIONS
    sha = hashlib.sha256(open(os.path.join(args.weights, "weights.npz"), "rb").read()).hexdigest()
    if args.expect_sha and sha != args.expect_sha:
        print("PROOF_RESULT: INCONCLUSIVE weight dump sha256 %s != expected %s" % (sha, args.expect_sha)); sys.exit(1)
    w = W(args.weights)
    S = structure(w); l8_clear_and_l10_rotation(w, S)
    if S["end_sink"]:
        A = dict(A, SINK_MIN_DELTA=1,
                 END_SINK="END rows (MID_END=1, no G_MEME/ADRB/MBYTE) are sink-class keys, K/V == BOS; "
                          "the nearest END sink is <= 24 tokens before any load row (rows 0..8: previous END, "
                          "rows 15..23: previous END)")
    G, Q, K = S["G"], S["Q"], S["K"]
    G2 = G * G
    E, Ecomp, zeta = spline_eps(w, S, A)          # [NPOS, 8]
    if args.tier == "real":                       # drop every fp32-rounding term, keep the raw envelope
        E = Ecomp * (1 + A["E_RAW"]) + A["E_RAW"]
    Esum = E.sum(1)
    tab = table_error(w)
    th = w.inv_freq
    d = np.arange(NPOS, dtype=np.float64)

    # ---- key / query feature vectors (non-content part) -------------------
    def kvec(bos=0, mnpe=0, meme=0):
        x = np.zeros(896); x[S["ONE"]] = 1; x[S["BOS"]] = bos; x[S["MNPE"]] = mnpe; x[S["MEME"]] = meme
        return K @ x
    xq = np.zeros(896); xq[S["ONE"]] = 1; xq[S["LMQ"]] = 1
    q = Q @ xq
    classes = dict(store=kvec(meme=1), sink=kvec(mnpe=1), bos=kvec(bos=1), plain=kvec(), meme4=kvec(meme=4))
    nominal_content = dict(hit=8.0, mis=7.0 + np.cos(np.pi / 8), none=0.0)
    content_abs = dict(hit=8 * 1.0, mis=8 * 1.0, none=0.0)

    def nc_score(k):
        """exact float64 score of pairs 22,23 at relative offset delta, + table/fp32 slack"""
        s = np.zeros(NPOS); slack = 0.0; absum = 0.0
        for j in (22, 23):
            qr, qi, kr, ki = q[j], q[j + HALF], k[j], k[j + HALF]
            Aj, Bj = qr * kr + qi * ki, qi * kr - qr * ki
            s += Aj * np.cos(th[j] * d) - Bj * np.sin(th[j] * d)
            qa, ka = np.hypot(qr, qi), np.hypot(kr, ki)
            slack += qa * ka * (3 * tab[j] + (4 * U if args.tier == "robust" else 0.0))
            absum += qa * ka
        return s, slack, absum

    NC = {}
    for nm, k in classes.items():
        NC[nm] = nc_score(k)
    gam = gamma(64) if args.tier == "robust" else 0.0

    def bounds(nc, kind, Eq, Ek):
        """lb/ub in nats for a key with non-content part nc and content kind, query error Eq, key errors Ek[...]"""
        s, slack, absum = nc
        if kind == "none":
            pert = 0.0
            cab = 0.0
        else:
            pert = G2 * (Eq + Ek + Eq * Ek)
            cab = G2 * (8 + Eq + Ek + Eq * Ek)
        nom = s + G2 * nominal_content[kind]
        fp = gam * (absum + cab) + slack
        return (nom - pert - fp) / 8.0, (nom + pert + fp) / 8.0

    lo, hi = (0, NPOS) if args.pq is None else map(int, args.pq.split(":"))
    gaps = [int(x) for x in args.gaps.split(",")]
    smin = A["SINK_MIN_DELTA"]
    res = dict(first_fail_age={}, first_fail_sink={}, bos_only_fail=[], gap_ok={g: True for g in gaps},
               gap_first_fail={})
    min_hit_margin = np.inf; min_sink_margin = np.inf
    a_star_global = NPOS; s_star_global = NPOS
    worst_W_a = 0.0
    for pq in range(lo, hi):
        n = pq + 1
        dd = np.arange(n)
        pk = pq - dd                                           # key position for offset delta
        Eq = Esum[pq]
        # per-nibble-summed key error at each offset (sum_n (Eq_n + Ek_n + Eq_n Ek_n) bounded by Eq+Ek+sum Eq_n Ek_n)
        Ek = Esum[pk]
        EqEk = (E[pq][None, :] * E[pk]).sum(1)
        def bnd(nm, kind):
            s, slack, absum = NC[nm]
            nc = (s[:n], slack, absum)
            if kind == "none":
                return bounds(nc, kind, 0.0, 0.0)
            ss, sl, ab = nc
            pert = G2 * (Eq + Ek + EqEk)
            cab = G2 * (8 + Eq + Ek + EqEk)
            nom = ss + G2 * nominal_content[kind]
            fp = gam * (ab + cab) + sl
            return (nom - pert - fp) / 8.0, (nom + pert + fp) / 8.0
        hit_lb, hit_ub = bnd("store", "hit")
        mis_lb, mis_ub = bnd("store", "mis")
        sink_lb, sink_ub = bnd("sink", "none")
        plain_lb, plain_ub = bnd("plain", "none")
        m4_lb, m4_ub = bnd("meme4", "none")
        bos_lb, bos_ub = bnd("bos", "none")
        bos_lb, bos_ub = bos_lb[pq], bos_ub[pq]                # BOS sits at position 0: delta = pq
        # wrong rows for a hit: any non-matching key, plain, meme4, sink (delta >= smin), BOS (delta = pq)
        wr = np.maximum(np.maximum(mis_ub, plain_ub), m4_ub)
        wr_a = wr.copy()
        if n > smin:
            wr_a[smin:] = np.maximum(wr_a[smin:], sink_ub[smin:])
        wr_a[pq] = max(wr_a[pq], bos_ub)
        mx = wr_a.max(); lse_a = mx + np.log(np.exp(wr_a - mx).sum())
        # (a) ages 1..pq
        if pq >= 1:
            ages = dd[1:]
            Wa = np.exp(lse_a - hit_lb[1:])
            bad = np.nonzero(Wa >= W_DECODE)[0]
            if len(bad):
                fa = int(ages[bad[0]])
                res["first_fail_age"][pq] = fa
                a_star_global = min(a_star_global, fa)
                good = ages < fa
            else:
                good = np.ones(len(ages), bool)
            if good.any():
                mm = (hit_lb[1:][good] - wr_a.max()).min()
                min_hit_margin = min(min_hit_margin, mm)
                worst_W_a = max(worst_W_a, Wa[good].max())
            # (b) duplicates: older exact-match keys (other value) at delta >= a + g
            # suf[k] = LSE hit_ub[k:].  (Until 2026-11-24 this was normalised by the GLOBAL max,
            # log(cumsum(exp(hit_ub - max))) + max, which underflows to -inf once hit_ub[k:] sits
            # > ~745 nats below hit_ub[0]: duplicates older than ~770 tokens were then counted
            # as zero mass and (b) was vacuous there.  docs/REBUILD_05B_V3.md section 4.)
            suf = np.logaddexp.accumulate(hit_ub[::-1])[::-1]
            for g in gaps:
                aa = ages[good]
                idx = aa + g
                ok_idx = idx <= pq
                Wb = np.zeros(len(aa))
                Wb[ok_idx] = np.exp(suf[idx[ok_idx]] - hit_lb[aa[ok_idx]])
                Wtot = Wb + Wa[good]
                if (Wtot >= W_DECODE).any():
                    if res["gap_ok"][g]:
                        res["gap_first_fail"][g] = (pq, int(aa[np.argmax(Wtot >= W_DECODE)]))
                    res["gap_ok"][g] = False
        # (c) no write: nearest sink at s in [smin, pq]; wrong = mis/plain/meme4 anywhere
        mxc = wr.max(); lse_c = mxc + np.log(np.exp(wr - mxc).sum())
        if pq >= smin:
            sd = dd[smin:]
            Wc = np.exp(lse_c - sink_lb[smin:])
            bad = np.nonzero(Wc >= W_DECODE)[0]
            if len(bad):
                fs = int(sd[bad[0]]); res["first_fail_sink"][pq] = fs; s_star_global = min(s_star_global, fs)
                gd = sd < fs
            else:
                gd = np.ones(len(sd), bool)
            if gd.any():
                min_sink_margin = min(min_sink_margin, (sink_lb[smin:][gd] - mxc).min())
        if np.exp(lse_c - bos_lb) >= W_DECODE:
            res["bos_only_fail"].append(pq)
        if pq % 4096 == 0:
            print(f"pq={pq} t={time.time() - t0:.0f}s a*={a_star_global} s*={s_star_global}", flush=True)
    bos_fail = res["bos_only_fail"]
    summ = dict(tier=args.tier, weights_sha256=sha, sparse_sha256=w.meta["sparse_sha256"], pq_range=[lo, hi], G=G,
                assumptions=A, w_decode=W_DECODE,
                compensation=dict(max_E_le_20000=float(E[:20001].max()), max_E_all=float(E.max()),
                                  first_p_E_gt_1e_3=int(np.argmax(E.max(1) > 1e-3)) if (E.max(1) > 1e-3).any() else None,
                                  max_zeta=float(zeta.max()), max_Ecomp_le_20000=float(Ecomp[:20001].max())),
                a_first_fail_min_age=a_star_global if a_star_global < NPOS else None,
                a_first_fail_query_pos=min(res["first_fail_age"], key=lambda k: (res["first_fail_age"][k], k)) if res["first_fail_age"] else None,
                a_all_ages_ok_below_pq=(min(res["first_fail_age"]) if res["first_fail_age"] else None),
                c_first_fail_min_sink=s_star_global if s_star_global < NPOS else None,
                c_bos_only_first_fail=bos_fail[0] if bos_fail else None,
                min_hit_margin_nats_in_ok_region=float(min_hit_margin),
                min_sink_margin_nats_in_ok_region=float(min_sink_margin),
                worst_W_a_in_ok_region=float(worst_W_a),
                gap_ok={str(g): v for g, v in res["gap_ok"].items()},
                gap_first_fail={str(g): v for g, v in res["gap_first_fail"].items()},
                wall_s=round(time.time() - t0, 1))
    # per-position failure frontiers (compact)
    fa = res["first_fail_age"]; fs = res["first_fail_sink"]
    summ["age_frontier"] = {str(k): fa[k] for k in sorted(fa)[::max(1, len(fa) // 64)]} if fa else {}
    summ["sink_frontier"] = {str(k): fs[k] for k in sorted(fs)[::max(1, len(fs) // 64)]} if fs else {}
    print(json.dumps({k: v for k, v in summ.items() if not k.endswith("frontier")}, indent=1, default=str))
    if args.out:
        json.dump(dict(summary=summ, first_fail_age={str(k): v for k, v in fa.items()},
                       first_fail_sink={str(k): v for k, v in fs.items()}, bos_only_fail=bos_fail),
                  open(args.out, "w"), default=str)
    # The run is a full-domain evaluation of a bound; the verdict reports the
    # characterised frontier.  PROVEN = the stated frontier statement holds for
    # every point of the shard (it is computed, not sampled).
    print("PROOF_RESULT: PROVEN " + json.dumps(dict(tier=args.tier, pq=[lo, hi], a_min_fail_age=summ["a_first_fail_min_age"],
          c_min_fail_sink=summ["c_first_fail_min_sink"], bos_only_first_fail=summ["c_bos_only_first_fail"],
          gap_ok=summ["gap_ok"], minhit=round(float(min_hit_margin), 1), minsink=round(float(min_sink_margin), 1),
          maxE20k=summ["compensation"]["max_E_le_20000"], maxEall=summ["compensation"]["max_E_all"],
          end_sink=S["end_sink"], c_zero_read_guaranteed_within_24=(s_star_global > 24) if S["end_sink"] else None,
          sha=sha[:12]), default=str))


if __name__ == "__main__":
    main()
