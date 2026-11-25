"""Latest-wins at SHORT duplicate gaps for the 0.5B v2 memory CAM (L22 head 7),
real-arithmetic tier, with the correlated (same-address) decomposition.

prove_memcam (b) bounds an older same-address key D (other value) and the
target key T independently: each carries its own +-G^2 sum_n(Eq+Ek+EqEk)
content error, so the q-side error is counted twice and the small recency
difference of close keys (~0.97 nats/token) is swamped below a 70-token gap.
Here the content DIFFERENCE is bounded directly:

  content(D) - content(T) = G^2 Re sum_n conj(qhat_n) (khat_D,n - khat_T,n)

and both keys carry the SAME address, so after phase compensation their ideal
phasors are equal: khat_X,n = ghat_n(p_X) r_X,n, |r_X,n - u_n| <= E_RAW,
|u_n| = 1.  Hence

  |content(D) - content(T)| <= G^2 sum_n |ghat_n(pq)|(1+E_RAW) *
          ( |ghat_n(pD) - ghat_n(pT)| (1+E_RAW) + 2 E_RAW |ghat_n(pT)| )

with ghat_n(p) the per-nibble residual phasor of the compensation spline
(real fp32 L9 weights at x = 1/(p+1), composed with the real fp32 RoPE
table at p; identical to prove_memcam C1, asserted).  The pair-22/23 parts of
D and T use the exact float64 relative-phase formula plus 3*tab slack each.

Decode (as prove_memcam C3): W = sum over wrong-valued rows of
exp(s_wrong - s_T) < 1/4.  Wrong rows: everything prove_memcam (a) counts
(mismatch/plain/meme4 at every offset, sinks at offset >= 1, BOS at pq) PLUS
older same-address duplicates at EVERY offset >= a + g: offsets a+g .. a+69
with the correlated bound, >= a+70 with the independent bound.  (Duplicates
are double-counted as mismatch rows too: conservative.)

For every query position pq in the shard, every gap g in 1..69 and every age
a in [1, min(pq, A_CAP)], the script finds the first failing age a_g(pq)
(W >= 1/4) and reports min over pq of a_g.  Ages beyond the (a) frontier fail
already without duplicates.  Tier: REAL (exact real arithmetic on the fp32
weights and tables, E_RAW envelope as in prove_memcam real tier; no fp32
rounding slack) -- the order-robust tier cannot separate close keys
(uncorrelated spline rounding ~1e-4 per nibble, ~1,000 nats).

  python analysis/proof_05b_h1/prove_latest_wins.py --pq LO:HI
"""
import sys, os, json, argparse, hashlib, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "proof_05b_memread"))
sys.path.insert(0, HERE)
import prove_memcam as PM
from memread_lib import W, HALF, NPOS, table_error
from prove_h1 import EXPECT_NPZ, EXPECT_SPARSE, EXPECT_NNZ, spline_eps_cached

W_DECODE = 0.25
K_NEAR = 70


def ghat_real(w, S, sha):
    """exact-real-arithmetic residual phasor ghat[p, n] (complex), cached."""
    key = hashlib.sha256((sha + "ghat-v1").encode()).hexdigest()[:16]
    fn = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"lw_ghat_{key}.npy")
    if os.path.exists(fn):
        return np.load(fn)
    phase, xs = S["phase"], S["xs"]
    gi, gv = w.sparse(9, "gate_proj"); ui, uv = w.sparse(9, "up_proj"); di, dv = w.sparse(9, "down_proj")
    s = np.isin(di[:, 0], phase)
    units = np.unique(di[s, 1]); nu = len(units)
    uix = {u_: i for i, u_ in enumerate(units)}
    g1 = np.zeros(nu); gx = np.zeros(nu); u1 = np.zeros(nu); ux = np.zeros(nu); D = np.zeros((16, nu))
    for idx, val, a, b in ((gi, gv, g1, gx), (ui, uv, u1, ux)):
        m = np.isin(idx[:, 0], units)
        for (r, c), v in zip(idx[m], val[m]):
            assert c in (0, xs)
            (a if c == 0 else b)[uix[r]] = float(v)
    for (r, c), v in zip(di[s], dv[s]):
        D[phase.index(r), uix[c]] = float(v)
    p = np.arange(NPOS, dtype=np.float64); x = 1.0 / (p + 1.0)
    coef = np.zeros((NPOS, 16))
    sig = lambda z: 0.5 * (1 + np.tanh(0.5 * z))
    for c0 in range(0, NPOS, 2048):
        xx = x[c0:c0 + 2048, None]
        zg = g1 + gx * xx
        coef[c0:c0 + 2048] = (zg * sig(zg) * (u1 + ux * xx)) @ D.T
    c, s_ = coef[:, 0::2], coef[:, 1::2]
    C, Sn = w.z["cos"][:, 24:32].astype(np.float64), w.z["sin"][:, 24:32].astype(np.float64)
    gh = (c - 1j * s_) * (C + 1j * Sn)
    np.save(fn + ".tmp.npy", gh); os.replace(fn + ".tmp.npy", fn)
    return gh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.expanduser("~/c4_runs/rebuild_05b_v2/memread_weights_v2d"))
    ap.add_argument("--pq", default="0:32768")
    ap.add_argument("--a-cap", type=int, default=12500)
    ap.add_argument("--out", default=None)
    ap.add_argument("--expect-npz", default=None, help="sha256 of a non-v2 dump's weights.npz to accept")
    args = ap.parse_args()
    t0 = time.time()
    sha = hashlib.sha256(open(os.path.join(args.weights, "weights.npz"), "rb").read()).hexdigest()
    w = W(args.weights)
    if args.expect_npz:          # another build (e.g. v3): the dump sha must be the stated one
        if sha != args.expect_npz:
            print("PROOF_RESULT: INCONCLUSIVE weight dump sha %s != --expect-npz" % sha[:12]); sys.exit(1)
    elif sha != EXPECT_NPZ or w.meta["sparse_sha256"] != EXPECT_SPARSE or w.meta["total_nonzero"] != EXPECT_NNZ:
        print("PROOF_RESULT: INCONCLUSIVE weight dump is not the v2 (8306321d) dump: %s" % sha[:12]); sys.exit(1)
    A = dict(PM.ASSUMPTIONS)
    S = PM.structure(w); PM.l8_clear_and_l10_rotation(w, S)
    assert S["end_sink"]
    A["SINK_MIN_DELTA"] = 1
    _, Ecomp, _ = spline_eps_cached(w, S, A, sha)
    gh = ghat_real(w, S, sha)
    assert np.max(np.abs(np.abs(gh - 1) - Ecomp)) < 1e-12, "ghat differs from prove_memcam C1"
    E_RAW = A["E_RAW"]
    E = Ecomp * (1 + E_RAW) + E_RAW                      # prove_memcam real tier
    Esum = E.sum(1)
    agh = np.abs(gh)
    MD = np.zeros_like(agh)                               # MD[p, n] = max_{1<=k<K_NEAR, p-k>=0} |gh[p-k,n] - gh[p,n]|
    for k in range(1, K_NEAR):
        MD[k:] = np.maximum(MD[k:], np.abs(gh[:-k] - gh[k:]))
    G = S["G"]; G2 = G * G; Q, K = S["Q"], S["K"]
    tab = table_error(w); th = w.inv_freq
    d = np.arange(NPOS, dtype=np.float64)

    def kvec(bos=0, mnpe=0, meme=0):
        x = np.zeros(896); x[S["ONE"]] = 1; x[S["BOS"]] = bos; x[S["MNPE"]] = mnpe; x[S["MEME"]] = meme
        return K @ x
    xq = np.zeros(896); xq[S["ONE"]] = 1; xq[S["LMQ"]] = 1
    q = Q @ xq

    def nc_score(k):
        s = np.zeros(NPOS); slack = 0.0
        for j in (22, 23):
            qr, qi, kr, ki = q[j], q[j + HALF], k[j], k[j + HALF]
            Aj, Bj = qr * kr + qi * ki, qi * kr - qr * ki
            s += Aj * np.cos(th[j] * d) - Bj * np.sin(th[j] * d)
            slack += np.hypot(qr, qi) * np.hypot(kr, ki) * 3 * tab[j]
        return s, slack
    classes = dict(store=kvec(meme=1), sink=kvec(mnpe=1), bos=kvec(bos=1), plain=kvec(), meme4=kvec(meme=4))
    NC = {nm: nc_score(k) for nm, k in classes.items()}
    nominal = dict(hit=8.0, mis=7.0 + np.cos(np.pi / 8), none=0.0)
    lo, hi = map(int, args.pq.split(":"))
    gaps = np.arange(1, K_NEAR)                            # 1..69
    first_fail = {int(g): NPOS for g in gaps}               # min over pq of the first failing age
    first_fail_pq = {}
    a_front = NPOS                                          # (a) frontier without duplicates, recomputed
    min_margin_nats = {int(g): np.inf for g in gaps}        # min over ok (pq, a) of -log(W) - log 4
    s_st, sl_st = NC["store"]
    for pq in range(lo, hi):
        n = pq + 1
        dd = np.arange(n); pk = pq - dd
        Eq = Esum[pq]; Ek = Esum[pk]; EqEk = (E[pq][None, :] * E[pk]).sum(1)

        def bnd(nm, kind):
            s, sl = NC[nm]
            ss = s[:n]
            if kind == "none":
                return (ss - sl) / 8.0, (ss + sl) / 8.0
            pert = G2 * (Eq + Ek + EqEk)
            nom = ss + G2 * nominal[kind]
            return (nom - pert - sl) / 8.0, (nom + pert + sl) / 8.0
        hit_lb, hit_ub = bnd("store", "hit")
        mis_lb, mis_ub = bnd("store", "mis")
        sink_lb, sink_ub = bnd("sink", "none")
        plain_lb, plain_ub = bnd("plain", "none")
        m4_lb, m4_ub = bnd("meme4", "none")
        bos_lb, bos_ub = bnd("bos", "none")
        bos_ub = bos_ub[pq]
        wr = np.maximum(np.maximum(mis_ub, plain_ub), m4_ub)
        wr_a = wr.copy()
        if n > 1:
            wr_a[1:] = np.maximum(wr_a[1:], sink_ub[1:])
        wr_a[pq] = max(wr_a[pq], bos_ub)
        mx = wr_a.max(); lse_a = mx + np.log(np.exp(wr_a - mx).sum())
        if pq < 1:
            continue
        amax = min(pq, args.a_cap)
        ages = np.arange(1, amax + 1)
        Wa = np.exp(lse_a - hit_lb[ages])
        bad = np.nonzero(Wa >= W_DECODE)[0]
        if len(bad):
            a_front = min(a_front, int(ages[bad[0]]))
        # far duplicates (offset >= a + K_NEAR): independent bound, suffix LSE of hit_ub
        # (2026-11-25: was log(cumsum(exp(hit_ub - max))) + max, which underflows to -inf for
        # offsets whose hit_ub sits > ~745 nats below the global max, i.e. far duplicates were
        # counted as zero mass; see docs/REBUILD_05B_V3.md section 4.)
        suf = np.logaddexp.accumulate(hit_ub[::-1])[::-1]
        idx = ages + K_NEAR
        Wfar = np.zeros(len(ages)); okf = idx <= pq
        Wfar[okf] = np.exp(suf[idx[okf]] - hit_lb[ages[okf]])
        # near duplicates, correlated bound: k in 1..69, dup at offset a+k (position pT - k)
        pT = pq - ages                                       # target positions
        qmag = agh[pq] * (1 + E_RAW)                         # [8]
        # |ghat_n(pT - k) - ghat_n(pT)| <= MD[pT, n] for every k in 1..69 (exact max, precomputed)
        dg = MD[pT] * (1 + E_RAW) + 2 * E_RAW * agh[pT]                            # [na, 8]
        cd = G2 * (dg * qmag[None, :]).sum(1)                                      # [na]
        kk = np.arange(K_NEAR)[:, None]
        valid = (ages[None, :] + kk <= pq) & (kk >= 1)
        dnc = s_st[np.minimum(ages[None, :] + kk, pq)] - s_st[ages][None, :] + 2 * sl_st
        Wnear = np.where(valid, np.exp((dnc + cd[None, :]) / 8.0), 0.0)            # row k: dup at gap k
        # cumulative from k = 69 down: Wnear_ge[g] = sum_{k >= g}
        Wge = np.cumsum(Wnear[::-1], axis=0)[::-1]
        for g in gaps:
            Wt = Wa + Wfar + Wge[g]
            badg = np.nonzero(Wt >= W_DECODE)[0]
            fa = int(ages[badg[0]]) if len(badg) else NPOS
            if fa < first_fail[int(g)]:
                first_fail[int(g)] = fa; first_fail_pq[int(g)] = pq
            okm = Wt[: (badg[0] if len(badg) else len(Wt))]
            if len(okm):
                min_margin_nats[int(g)] = min(min_margin_nats[int(g)], float(-np.log(okm.max()) - np.log(4)))
        if pq % 2048 == 0:
            print(f"pq={pq} t={time.time() - t0:.0f}s a_front={a_front} ff11={first_fail[11]} ff35={first_fail[35]}",
                  flush=True)
    # a gap g is "proven to the (a) frontier" when its first failing age equals the no-duplicate frontier
    front = min(a_front, args.a_cap + 1)
    full = [int(g) for g in gaps if first_fail[int(g)] >= front]
    summ = dict(tier="real", pq=[lo, hi], weights_npz_sha256=sha, a_cap=args.a_cap, E_RAW=E_RAW,
                a_frontier_no_dup=(a_front if a_front < NPOS else None),
                first_fail_age_by_gap={str(g): (v if v < NPOS else None) for g, v in first_fail.items()},
                first_fail_pq_by_gap={str(g): v for g, v in first_fail_pq.items()},
                gaps_proven_to_frontier=full,
                smallest_gap_proven_to_frontier=(min(full) if full else None),
                min_margin_nats_by_gap={str(g): v for g, v in min_margin_nats.items()},
                wall_s=round(time.time() - t0, 1))
    print(json.dumps(summ, indent=1, default=float))
    if args.out:
        json.dump(summ, open(args.out, "w"), indent=1, default=float)
    print("PROOF_RESULT: PROVEN " + json.dumps(dict(
        tier="real", pq=[lo, hi], a_frontier_no_dup=summ["a_frontier_no_dup"],
        smallest_gap_proven_to_frontier=summ["smallest_gap_proven_to_frontier"],
        first_fail_age={g: summ["first_fail_age_by_gap"][str(g)] for g in (1, 8, 9, 10, 11, 12, 13, 14, 21, 24, 32, 35, 38, 43, 49, 56, 62, 67)},
        sha=sha[:12])))


if __name__ == "__main__":
    main()
