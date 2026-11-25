"""Hole H1 of the 0.5B compaction census (docs/PROOF_05B_COMPACTION.md section 4),
machine-checked on the real v2 weights (state-dict sha256 8306321d).

H1: a gated-off non-key row (G_MEME = G_MNPE = 0: rows 0..32 of a frame whose
fetched opcode is not a store, including run heads whose stream predecessor is
not the true predecessor after compaction) may carry ANY address phase in ADRB.
Claim checked here, for every load query position pq in the shard and every
such row at every relative offset delta in [0, pq]:

  score(non-key row, ADRB worst case: every nibble phasor of amplitude
        <= 1 + E_RAW at the phase that maximises the score)
    <  score(nearest zero sink: an END row 1..24 tokens back, or BOS at delta=pq)
       - M_sink                                      (M_sink printed, nats)
  and the total softmax mass of ALL such rows relative to that sink is
  <= exp(-X) (X printed); and relative to a live exact-match key at age a it is
  <= exp(-X_a) for every age a < a_H1(pq) (a_H1 printed; compare with the
  memcam (a) frontier 11,121 robust / 11,956 real).

Every constant is read from the sparse dump of the real build (weights.npz
sha256 33910110..., sparse sha256 a7a4dc6c..., 915,996 non-zeros; the dump ==
fresh v2 build is queue job 05b-memread-dump-provenance-v2d): G, R_REC, the
pair-22/23 lanes and lane 55 (all as entries of the L22 head-7 Q/K matrices),
the RoPE inv_freq and the fp32 cos/sin tables, the L22 input RMSNorm weight,
the norm-anchor channels/values (embedding rows), eps.  Nothing is retyped.

Error model ("robust" tier, every fp32 summation order, FMA included):
 * RMSNorm: s = w / sqrt(mean(x^2) + eps).  The anchor channels (embedding
   values, asserted: no residual writer before L22) give mean = A2/896 + R/896,
   R = sum of squares of the non-anchor channels, 0 <= R <= R_MAX (assumption,
   default 2^36, i.e. non-anchor RMS <= 8,760; the margin tolerance in R is
   printed).  fp32: variance relative error <= gamma_898 (896 squares, any
   order, FMA or not, the /896 and +eps), rsqrt <= 4u, two products <= 2u.
   Scores are s_q * s_k * raw with s in [s_lo, s_hi] per row.
 * projections Q x, K x: gamma_{nnz} relative per lane (nnz <= 4 inputs).
 * RoPE: exhaustively measured table error (3 * tab + 4u per pair, as in
   prove_memcam) + the compensated content error E_n(p) of prove_memcam.C1.
 * dot product: gamma_64 * sum |q_l k_l|.
 * flags: |G_MEME|, |G_MNPE| <= EPS_FLAG on the non-key row (hypothesis; the
   census proves G_MEME = AND(opcode,row) / sink = row33 AND NOT LST; the
   tolerance in EPS_FLAG is printed).  BOS, END are embedding one-hots with no
   residual writer before L22 (asserted), so they are exactly 0 on rows 0..32.
 * ADRB: amplitude envelope |ADRB nibble phasor| <= 1 + E_RAW (E_RAW the
   memcam assumption, BATTERY); the amplitude tolerance alpha_max is printed.
   Supporting structure (asserted): every ADRB writer before L22 is either an
   L7 unit whose gate reads G_MEME, or an L10 rotation unit (norm-preserving).
 * the query row: ONE = 1, LMQ = 1 (memcam FLAGS assumption).

  python analysis/proof_05b_h1/prove_h1.py --pq LO:HI [--weights DIR]
"""
import sys, os, json, argparse, hashlib, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "proof_05b_memread"))
import prove_memcam as PM
from memread_lib import W, HALF, NPOS, table_error

U = 2.0 ** -24
gamma = PM.gamma
EXPECT_NPZ = "33910110002c7b623cc2558a4a3970c689b8fc8249f7818d38e86d292500c8b0"
EXPECT_SPARSE = "a7a4dc6c9cb583a80126ca6bce52084e6a1799965ccb45745175f5c7856d55ac"
EXPECT_NNZ = 915996


def writers(w, cols, upto):
    out = []
    for L in range(upto):
        for nm in ("o_proj", "down_proj"):
            idx, _ = w.sparse(L, nm)
            if np.isin(idx[:, 0], cols).any():
                out.append((L, nm))
    return out


def structure_h1(w, S):
    """Exact structural facts the margin uses (all from the dump)."""
    E = w.z["embed_vm_rows"].astype(np.float64)
    anc, ancv = w.meta["norm_anchor_channels"], w.meta["norm_anchor_values"]
    # anchors and ONE: embedding-only before L22, identical on every VM token
    assert writers(w, anc + [S["ONE"]], 22) == [], writers(w, anc + [S["ONE"]], 22)
    assert np.all(E[:, anc] == np.array(ancv)[None, :]), "anchor values differ across VM tokens"
    assert np.all(E[:, S["ONE"]] == 1.0)
    # BOS / END: embedding one-hots, no writer before L22
    for nm in ("BOS", "END"):
        c = w.mid(nm)
        assert writers(w, [c], 22) == [], (nm, writers(w, [c], 22))
        nzr = np.nonzero(E[:, c])[0]
        assert len(nzr) == 1 and E[nzr[0], c] == 1.0, (nm, nzr)
    # ADRB writers before L22: L7 units gated by G_MEME; L10 rotation units
    ADRB = S["ADRB"]
    wr = writers(w, ADRB, 22)
    assert wr == [(7, "down_proj"), (10, "down_proj")], wr
    di, dv = w.sparse(7, "down_proj"); gi, gv = w.sparse(7, "gate_proj")
    units = np.unique(di[np.isin(di[:, 0], ADRB), 1])
    gated = {int(u) for u in gi[(gi[:, 1] == S["MEME"]) & (gv > 0), 0]}
    assert all(int(u) in gated for u in units), "an L7 ADRB writer is not G_MEME-gated"
    # RMSNorm weight of L22 input (extractor asserts it is uniform)
    g22 = w.z["L22_input_layernorm"].astype(np.float64)
    assert g22.shape == (1,)
    return dict(anchors=anc, anchor_values=ancv, norm_w=float(g22[0]), eps=float(w.meta["eps"]),
                adrb_l7_units=int(len(units)), D=int(E.shape[1]))


def spline_eps_cached(w, S, A, sha):
    """prove_memcam.C1 (robust tier E, real-tier compensation residual, zeta), cached
    per weight sha + script hash so shards / smokes do not recompute it (~75 s)."""
    src = hashlib.sha256(open(PM.__file__, "rb").read()).hexdigest()[:12]
    key = hashlib.sha256((sha + src + json.dumps(A, sort_keys=True, default=str)).encode()).hexdigest()[:16]
    fn = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"h1_spline_{key}.npz")
    if os.path.exists(fn):
        z = np.load(fn)
        return z["E"], z["Ecomp"], z["zeta"]
    E, Ecomp, zeta = PM.spline_eps(w, S, A)
    np.savez(fn + ".tmp.npz", E=E, Ecomp=Ecomp, zeta=zeta)
    os.replace(fn + ".tmp.npz", fn)
    return E, Ecomp, zeta


def rms_scale(info, R_MAX):
    A2 = float(np.sum(np.array(info["anchor_values"], dtype=np.float64) ** 2))
    n = 896
    lo_ex = info["norm_w"] / np.sqrt(A2 / n + R_MAX / n + info["eps"])
    hi_ex = info["norm_w"] / np.sqrt(A2 / n + info["eps"])
    gv = gamma(n + 2)
    s_lo = lo_ex / np.sqrt(1 + gv) * (1 - 4 * U) * (1 - U) ** 2
    s_hi = hi_ex / np.sqrt(1 - gv) * (1 + 4 * U) * (1 + U) ** 2
    return s_lo, s_hi, A2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.expanduser("~/c4_runs/rebuild_05b_v2/memread_weights_v2d"))
    ap.add_argument("--pq", default="0:32768")
    ap.add_argument("--r-max", type=float, default=2.0 ** 36)
    ap.add_argument("--eps-flag", type=float, default=1e-3)
    ap.add_argument("--sink-window", type=int, default=24)
    ap.add_argument("--m-req", type=float, default=100.0, help="required margin in nats")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    t0 = time.time()
    sha = hashlib.sha256(open(os.path.join(args.weights, "weights.npz"), "rb").read()).hexdigest()
    w = W(args.weights)
    if sha != EXPECT_NPZ or w.meta["sparse_sha256"] != EXPECT_SPARSE or w.meta["total_nonzero"] != EXPECT_NNZ:
        print("PROOF_RESULT: INCONCLUSIVE weight dump is not the v2 (8306321d) dump: %s" % sha[:12]); sys.exit(1)
    A = dict(PM.ASSUMPTIONS)
    S = PM.structure(w); PM.l8_clear_and_l10_rotation(w, S)
    assert S["end_sink"], "v2 END sinks expected"
    info = structure_h1(w, S)
    s_lo, s_hi, A2 = rms_scale(info, args.r_max)
    G = S["G"]; G2 = G * G; Q, K = S["Q"], S["K"]
    E, Ecomp, zeta = spline_eps_cached(w, S, A, sha)  # robust tier per-nibble envelope [NPOS, 8]
    Esum = E.sum(1)
    tab = table_error(w); th = w.inv_freq
    E_RAW = A["E_RAW"]

    def feat(**kw):
        x = np.zeros(896); x[S["ONE"]] = 1.0
        for k, v in kw.items():
            x[S[k]] = v
        return x
    xq = feat(LMQ=1.0)
    q = Q @ xq
    # projection rounding: relative gamma_nnz per lane
    nnzQ = max(int(np.count_nonzero(Q[l][np.nonzero(xq)[0]])) for l in range(64))
    nnzK = max(int(np.count_nonzero(K[l])) for l in range(64))
    rho_proj = gamma(max(nnzQ, 1)) + gamma(max(nnzK, 1)) + gamma(max(nnzQ, 1)) * gamma(max(nnzK, 1))
    nc_lanes = (22, 23)
    for l in range(64):           # q only has pairs 22/23 + content lanes
        if l % HALF not in nc_lanes and not (24 <= l % HALF < 32):
            assert q[l] == 0.0, l
    d = np.arange(NPOS, dtype=np.float64)
    gam64 = gamma(64)

    def nc(k):
        """exact float64 pair-22/23 score at offset delta + table slack + |.| sum"""
        s = np.zeros(NPOS); slack = 0.0; absum = 0.0
        for j in nc_lanes:
            qr, qi, kr, ki = q[j], q[j + HALF], k[j], k[j + HALF]
            Aj, Bj = qr * kr + qi * ki, qi * kr - qr * ki
            s += Aj * np.cos(th[j] * d) - Bj * np.sin(th[j] * d)
            qa, ka = np.hypot(qr, qi), np.hypot(kr, ki)
            slack += qa * ka * (3 * tab[j] + 4 * U)
            absum += qa * ka
        return s, slack, absum
    kplain, ksink, kstore = K @ feat(), K @ feat(MNPE=1.0), K @ feat(MEME=1.0)
    assert np.array_equal(K @ feat(BOS=1.0), ksink) and np.array_equal(K[:, w.mid("END")], K[:, S["BOS"]])
    NCp, NCs, NCk = nc(kplain), nc(ksink), nc(kstore)
    # flag leak bound on the non-key row: |eps * (q . rot(K[:,c]))| <= eps * sum_pairs |q_j||K_j,c|
    def colmag(c):
        return sum(np.hypot(q[j], q[j + HALF]) * np.hypot(K[j, c], K[j + HALF, c]) for j in range(HALF))
    leak_unit = colmag(S["MNPE"]) + colmag(S["MEME"])
    leak = args.eps_flag * leak_unit
    lo, hi = map(int, args.pq.split(":"))
    W_ = args.sink_window

    res = dict(min_sink_margin_nats=np.inf, min_sink_X=np.inf, min_aH1=None, min_live_X=np.inf,
               worst_pq_sink=None, min_alpha_max=np.inf, min_eps_flag_max=np.inf)
    aH1_min = NPOS
    P_lo, P_hi = s_lo * s_lo, s_hi * s_hi        # s_q * s_k
    for pq in range(lo, hi):
        n = pq + 1
        dd = np.arange(n); pk = pq - dd
        Eq = Esum[pq]; Ek = Esum[pk]; EqEk = (E[pq][None, :] * E[pk]).sum(1)
        cmax = G2 * (8 + Eq + Ek + EqEk)                         # |content| <= G^2 sum |q_n||k_n|
        # non-key row, worst-case ADRB (full-amplitude match), raw upper bound
        s, sl, ab = NCp
        fp_p = (gam64 + rho_proj) * (ab + cmax + leak_unit * args.eps_flag) + sl
        plain_ub_raw = s[:n] + cmax + leak + fp_p
        # sinks: END at delta 1..min(W, pq) (content: |ADRB| <= E_RAW envelope), BOS at delta = pq
        s2, sl2, ab2 = NCs
        csink = G2 * np.sum((1 + E[pq][None, :]) * (E_RAW * (1 + E[pk])), 1)
        fp_s = (gam64 + rho_proj) * (ab2 + csink) + sl2
        sink_lb_raw = s2[:n] - csink - fp_s
        # the nearest zero sink: an END row at delta in [1, W] (memcam END_SINK assumption, v2), or,
        # while pq <= W (no END before the load yet), BOS at delta = pq.  We use the WORST candidate.
        cand = list(range(1, min(W_, pq) + 1)) + ([pq] if pq <= W_ else [])
        if pq == 0:
            cand = [0]
        worst_sink_raw = min(sink_lb_raw[c] for c in cand)
        # scaled: target lb uses s_lo, wrong ub uses s_hi (scores are positive here; asserted)
        assert worst_sink_raw > 0 and plain_ub_raw.max() > 0
        sink_lb = P_lo * worst_sink_raw / 8.0
        plain_ub = P_hi * plain_ub_raw / 8.0
        mx = plain_ub.max()
        lse = mx + np.log(np.exp(plain_ub - mx).sum())
        marg = sink_lb - mx
        X = sink_lb - lse
        if marg < res["min_sink_margin_nats"]:
            res["min_sink_margin_nats"] = float(marg); res["worst_pq_sink"] = pq
            res["worst_delta_plain"] = int(np.argmax(plain_ub))
        res["min_sink_X"] = min(res["min_sink_X"], float(X))
        # tolerances at this pq (first order; reported, not part of the claim)
        gap_raw = P_lo * worst_sink_raw - P_hi * plain_ub_raw.max()
        res["min_alpha_max"] = min(res["min_alpha_max"], 1 + gap_raw / (P_hi * 8 * G2))
        res["min_eps_flag_max"] = min(res["min_eps_flag_max"], args.eps_flag + gap_raw / (P_hi * leak_unit))
        # live exact-match key at age a: lb
        s3, sl3, ab3 = NCk
        fp_k = (gam64 + rho_proj) * (ab3 + cmax) + sl3
        pert = G2 * (Eq + Ek + EqEk)
        hit_lb_raw = s3[:n] + G2 * 8 - pert - fp_k
        hit_lb = np.where(hit_lb_raw > 0, P_lo * hit_lb_raw, P_hi * hit_lb_raw) / 8.0
        if pq >= 1:
            Xa = hit_lb[1:] - lse
            bad = np.nonzero(Xa < args.m_req)[0]
            a1 = int(bad[0]) + 1 if len(bad) else NPOS
            aH1_min = min(aH1_min, a1)
            ok = Xa[: (a1 - 1)] if a1 < NPOS else Xa
            if len(ok):
                res["min_live_X"] = min(res["min_live_X"], float(ok.min()))
        if pq % 2048 == 0:
            print(f"pq={pq} t={time.time() - t0:.0f}s marg={res['min_sink_margin_nats']:.0f} aH1={aH1_min}", flush=True)
    res["min_aH1"] = aH1_min if aH1_min < NPOS else "none (every age <= pq)"
    summ = dict(pq=[lo, hi], weights_npz_sha256=sha, sparse_sha256=w.meta["sparse_sha256"], G=G,
                R_REC_lane23_q=float(q[23]), plain_k23=float(kplain[23]), plain_k55=float(kplain[23 + HALF]),
                sink_k22=float(ksink[22]), rms=dict(norm_w=info["norm_w"], A2=A2, s_lo=s_lo, s_hi=s_hi, r_max=args.r_max),
                eps_flag=args.eps_flag, leak_unit=leak_unit, rho_proj=rho_proj, E_RAW=E_RAW,
                max_E=float(E.max()), sink_window=W_, m_req_nats=args.m_req,
                adrb_l7_units_all_G_MEME_gated=info["adrb_l7_units"], **{k: v for k, v in res.items()},
                wall_s=round(time.time() - t0, 1))
    print(json.dumps(summ, indent=1, default=float))
    if args.out:
        json.dump(summ, open(args.out, "w"), indent=1, default=float)
    ok = res["min_sink_margin_nats"] >= args.m_req and res["min_sink_X"] >= args.m_req
    if ok:
        print("PROOF_RESULT: PROVEN H1 on v2 for pq in [%d,%d): every gated-off non-key row with worst-case "
              "full-amplitude ADRB scores >= %.0f nats below the worst sink in the END window (all-rows mass "
              "<= exp(-%.0f)); vs a live key: mass <= exp(-%d) for every age < %s; tolerances alpha_max=%.5f "
              "eps_flag_max=%.4g (robust fp32, R_MAX=%.3g)" % (lo, hi, res["min_sink_margin_nats"], res["min_sink_X"],
              args.m_req, res["min_aH1"], res["min_alpha_max"], res["min_eps_flag_max"], args.r_max))
        sys.exit(0)
    print("PROOF_RESULT: REFUTED H1 margin below %.0f nats at pq=%s: margin %.1f nats, X %.1f" % (
        args.m_req, res["worst_pq_sink"], res["min_sink_margin_nats"], res["min_sink_X"]))
    sys.exit(1)


if __name__ == "__main__":
    main()
