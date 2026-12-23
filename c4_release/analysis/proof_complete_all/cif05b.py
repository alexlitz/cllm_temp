"""CIF — certified interval forward of llmvm-qwen2.5-0.5b (stored v2 weights, never densified).

Claim proved for one token stream tau = prompt + reference trace (see docs/PROOF_COMPLETE_ALL.md §2):

  THEOREM (order invariance + per-trace step correctness).  Let F be the set of float32
  executions of the stock Qwen2 forward on the stored weights described by assumptions
  A1-A8 below (any summation order / tree / split-K / FMA or not / sparse or dense kernel /
  KV cache or recompute / any chunking / lanes with masked padding / CUDA-graph replay of
  the same ops).  If `certify(tau)` returns ok, then EVERY execution in F of the greedy
  loop started on the prompt emits exactly tau's trace tokens (and its HALT).

Proof structure: every value v that any execution in F computes for row t (prefix tau[:t+1])
lies in the box [C - R, C + R] computed here (each op rule below is sound for every
execution in F); the head boxes then force argmax = tau[t+1]; induction over t (the input
at t+1 is tau[t+1] in every execution, by the previous step).

Arithmetic model (A1-A8, checked by cif_impl_check.py for torch CPU and CUDA):
  A1  sums  : any binary tree of fp32 additions of the terms (fused or separately rounded
              products), each node rounded to nearest (or computed at >= fp32 precision and
              rounded once); zero-weight terms (dense kernels) add exact zeros.  No TF32.
  A2  mul/add/div of two values (RoPE, SiLU*up, residual add, RMS scale, mean): correctly
              rounded fp32.  `mean` = fl(S/896) or fl(S*fl(1/896)) (both covered).
  A3  rsqrt : relative error <= EPS_RS; exact (2^-k) on 4^k.
  A4  exp   : exp(0) == 1 exactly; otherwise relative error <= EPS_EXP plus 2^-149 absolute;
              softmax subtracts the computed max (or uses an online rescale whose factors are
              exp(m_old - m_new) <= 1); the exponent argument may be formed as s*c - m*c
              (c ~ log2 e) — covered by a 3u|s| slack.
  A5  silu  : silu(x) == x exactly for x >= 32; for x <= -80 any value in
              [silu(x)(1+EPS_SILU) - 2^-149, 0] (flush-to-zero allowed; widened 2026-11-25 after
              ca-cif-impl-cpu-2of8 / -cuda found -0.0 at x in [-104, -88.72]); otherwise relative
              error <= EPS_SILU plus 2^-149 absolute.
  A6  rope  : inv_freq is the HF CPU table (1/(theta ** (arange(0,64,2)/64)) in fp32) on every
              runner; angle = fl(pos * inv_freq); |cos/sin error| <= EPS_TRIG absolute.
  A7  scores: q.k computed in any order, optionally with both q and k pre-multiplied by
              fl(sqrt(1/8)) (lean runner / SDPA math), else times 1/8 (exact).
  A8  masked keys contribute exactly 0 (mask = -inf); padding lanes never read (O3, PROVEN).

Representation: per value a float64 center C and radius R >= 0.  R == 0 means "every
execution in F computes exactly C" (C is then an fp32 number).
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "proof_05b_step"))
import p05b_model as PM  # noqa: E402

U = 2.0 ** -24
U64 = 2.0 ** -53
SUB = 2.0 ** -149          # smallest subnormal
EPS_RS = 2.0 ** -22
EPS_EXP = 2.0 ** -22
EPS_SILU = 2.0 ** -20
EPS_TRIG = 2.0 ** -22
HARD_TINY = 2.0 ** -26
THETA = 2.0 ** -100      # 'significant' magnitude threshold for the n_eff rounding counts     # total non-target softmax mass below which the target weight is exactly 1
HID, NL, NH, NKV, HD = PM.HID, PM.NL, PM.NH, PM.NKV, PM.HD
F32_MAX = float(np.finfo(np.float32).max)
# Bounded-KV visibility (None = the plain causal cache): {layer: int64 [NKV, T]} = the last row index
# computed while row j was still cached in (layer, kv group); np.iinfo(int64).max = never evicted.
VIS = None
# Lemma RDO (rebuild/05b-v5-mul; v5 anchor readouts): {layer: spec} (see rdo_override), None = off.
RDO = None


def rdo_override(sp, L, ids, pre, oC, oR, stats):
    """Lemma RDO: the v5 anchor-readout head's o_proj output on its 16 out lanes, row t >= 33.

    Imported fact (queue, EXH on the real weights): prove_readout.py --which <sp['which']> PROVEN over
    N in [sp['nlo'], sp['nhi']) with E_robust <= sp['eps']: with the design query q (reads ONE only), the
    32 anchor rows' keys/values = the real W_k/W_v of the anchor embedding rows at positions 1..32, every
    other cached row a non-anchor row (key Kna, value 0 on the head's value dims, age <= 900,000) and fp32
    RoPE as HF/torch computes it, the fp32 output on the out lanes is within E_robust (Euclidean, per
    content pair n = 24..31) of (cos, sin)(fl32(inv_freq_n * fl32(N))), for ANY summation order of the
    scores, max subtraction, exp (<= 2 ulp), softmax sum, value sums and o_proj (proof's robust tier).
    The proof's tier has the softmax subtract the exact max (no online rescale) and uses torch's RoPE
    values.  The certifier checks here, per row, that every precondition holds on the CIF boxes and
    widens the box by a Lipschitz bound for what the proof does not cover:
      * the query box (pre-RoPE) may differ from q by dq (norm radius): |d s_j| <= sum |dq||k_j| / 8;
      * A6 (any cos/sin within EPS_TRIG of the fp32 angle's): |d s_j| <= 4 EPS_TRIG |q|_1 |k_j|_1 / 8;
      * A4 online rescale (sp['k_online'] rescales of a term, each <= EPS_EXP relative) = a score shift
        of <= k_online * EPS_EXP per term (only if sp['k_online'] > 0; 0 = the proof's exact-max tier);
      the output is softmax-weighted, so per lane |d out| <= Lip * max_j |d s_j| with
      Lip = sum_j p_j |(O v_j)_l - (O v-bar)_l| <= 2 p_up sum_j |(O v_j)_l|, p_up = e^{2 smax}/32.
      * non-anchor rows: value exactly 0 on the head's value dims (R = 0) and key within the proof's
        shift-check slack (the score moves by <= 1 nat), so they add only to the denominator, by a mass
        <= n e^{-100} relative (added to the bound).
    Rows failing a precondition keep the generic box."""
    qC, qR, kC, kR, vC, vR = pre
    h, g, sup, vd, out = sp["head"], sp["g"], sp["sup"], sp["vd"], sp["out"]
    T = len(ids)
    if T <= 33 or list(ids[1:33]) != list(sp["anchor_ids"]):
        return oC, oR
    # anchors: exact pre-RoPE K (support) and V (value dims) equal to the proof's extraction
    A = np.arange(1, 33)
    akr, avr = float(kR[A][:, g, sup].max()), float(vR[A][:, g, vd].max())     # subnormal slack of the linear rule
    if not (np.array_equal(kC[A][:, g, sup], sp["K"][:, sup]) and akr <= 1e-20
            and np.array_equal(vC[A][:, g, vd], sp["V"][:, vd]) and avr <= 1e-20):
        stats["rdo_anchor_mismatch"] = stats.get("rdo_anchor_mismatch", 0) + 1
        return oC, oR
    # non-anchor rows: value 0 on vd exactly, key within slack of Kna on the support
    na_v = (vC[:, g, vd] == 0).all(1) & (vR[:, g, vd] <= 1e-20).all(1)
    dk = (np.abs(kC[:, g, sup] - sp["Kna"][sup][None, :]) + kR[:, g, sup]).max(1)
    na_ok = na_v & (sp["q1"] * 2 * dk / 8 <= 1.0)
    na_ok[A] = True
    rows = np.arange(T)
    vis = VIS[L][g] if (VIS is not None and L in VIS) else np.full(T, np.iinfo(np.int64).max)
    bad_na = np.nonzero(~na_ok)[0]
    # query perturbation (pre-RoPE)
    dq = (np.abs(qC[:, h, :] - sp["q"][None, :]) + qR[:, h, :])                  # [T, 64]
    ds_q = (dq @ sp["kabs"].T).max(1) / 8                                          # max over anchors
    ds = ds_q + sp["ds_a6"] + sp["k_online"] * EPS_EXP + sp["q1"] * 2 * akr / 8
    E = sp["eps"] + sp["lip"][None, :] * ds[:, None] * (1 + 1e-6) + sp["oabs"][None, :] * avr + 1e-30
    n_done = 0
    for t in range(max(33, sp["nlo"]), min(T, sp["nhi"])):
        if vis[1:33].min() < t or ds[t] > 1e-3:
            continue
        if len(bad_na) and ((bad_na <= t) & (vis[bad_na] >= t)).any():
            continue
        Nf = np.float32(t)
        ang = (Nf * sp["inv"]).astype(np.float32).astype(np.float64)              # fl32(inv * fl32(N)), n = 24..31
        tgt = np.empty(16)
        tgt[0::2], tgt[1::2] = np.cos(ang), np.sin(ang)
        oC[t, out] = tgt
        oR[t, out] = up64(E[t] + T * (np.exp(-100.0) + sp["oabs"] * float(vR[:, g, vd].max())))
        n_done += 1
    stats[f"rdo{L}"] = n_done
    return oC, oR


def gam(n):
    n = np.asarray(n, dtype=np.float64)
    return n * U / (1.0 - n * U)


def up64(x):
    """Outward slack for float64 evaluation of bounds (tiny, but keeps every bound sound)."""
    return x * (1.0 + 8 * U64) + 1e-300


def is_f32(x):
    return np.asarray(x, np.float64) == np.asarray(x, np.float64).astype(np.float32).astype(np.float64)


def san(C, R):
    """Unknown (NaN/inf) values become the unbounded box: sound, and keeps NaN out of comparisons."""
    bad = ~np.isfinite(C) | ~np.isfinite(R)
    if bad.any():
        C = np.where(bad, 0.0, C)
        R = np.where(bad, np.inf, R)
    return C, R


def lsb_bits(x):
    """For float64 x: (lsb exponent, significant bits); lsb=+inf / bits=0 for x == 0."""
    x = np.asarray(x, np.float64)
    m, e = np.frexp(np.abs(x))
    M = (m * 2.0 ** 53).astype(np.int64)
    low = M & -M
    tz = np.where(M != 0, np.rint(np.log2(np.where(low > 0, low, 1).astype(np.float64))), 0).astype(np.int64)
    lsb = np.where(x != 0, (e - 53 + tz).astype(np.float64), np.inf)
    bits = np.where(x != 0, 53 - tz, 0)
    return lsb, bits


def f32_cell(v):
    """Half-gaps below/above the fp32 number v (round-to-nearest cell is (v-lo, v+hi))."""
    v32 = np.asarray(v, np.float32)
    below = (v32.astype(np.float64) - np.nextafter(v32, np.float32(-np.inf)).astype(np.float64)) / 2
    above = (np.nextafter(v32, np.float32(np.inf)).astype(np.float64) - v32.astype(np.float64)) / 2
    return below, above


def round_cell(lo, hi, slack=0.0):
    """Result of ONE correctly rounded fp32 op whose exact real result lies in [lo, hi]
    (lo/hi as computed in float64; `slack` bounds that float64 evaluation error)."""
    lo = np.asarray(lo, np.float64)
    hi = np.asarray(hi, np.float64)
    lo = lo - np.abs(lo) * 4 * U64 - slack
    hi = hi + np.abs(hi) * 4 * U64 + slack
    mid = (lo + hi) / 2
    v = np.clip(mid, -F32_MAX, F32_MAX).astype(np.float32).astype(np.float64)
    b, a = f32_cell(v)
    snap = (lo > v - b) & (hi < v + a)
    lo2 = lo - np.abs(lo) * U - SUB
    hi2 = hi + np.abs(hi) * U + SUB
    C = np.where(snap, v, (lo2 + hi2) / 2)
    R = np.where(snap, 0.0, up64((hi2 - lo2) / 2))
    return C, R


def recenter(C, R):
    """Same set, simplest center: the coarsest dyadic inside [C-R, C+R] (0 if it is inside)."""
    C = np.asarray(C, np.float64).copy()
    R = np.asarray(R, np.float64).copy()
    m = R > 0
    if not m.any():
        return C, R
    c, r = C[m], R[m]
    lo, hi = c - r, c + r
    out = c.copy()
    zero = (lo <= 0) & (hi >= 0)
    out[zero] = 0.0
    rest = ~zero
    if rest.any():
        a, b = np.minimum(np.abs(lo[rest]), np.abs(hi[rest])), np.maximum(np.abs(lo[rest]), np.abs(hi[rest]))
        s = np.sign(c[rest])
        g = np.floor(np.log2(b))          # coarsest grid 2^g with a multiple in [a, b]
        best = np.full_like(a, np.nan)
        for _ in range(80):
            k = np.ceil(a / 2.0 ** g) * 2.0 ** g
            ok = (k <= b) & np.isnan(best)
            best[ok] = k[ok]
            g = np.where(np.isnan(best), g - 1, g)
            if not np.isnan(best).any():
                break
        best = np.where(np.isnan(best), np.abs(c[rest]), best)
        out[rest] = s * best
    newR = np.abs(c - out) + r
    C[m] = out
    R[m] = up64(newR)
    return C, R


def snap_reduce(P, lsbP, valid, starts, counts, A, B, n):
    """Lemma SNAP for row sums sum_k P[:, k] (terms grouped by row: starts/counts, sorted).

    P: exact term values (float64) of the CENTERS; lsbP: their lsb exponents; valid: term
    exactly known & non-zero.  A = sum |P| per row (all terms), B = sum of the term
    perturbation bounds (|w| r) per row, n = terms per row.
    A term is GOOD if it is a multiple of 2^e, e = ceil(log2 A) - 24 (then every partial sum
    of good terms is an fp32 number); all other terms + B are perturbations.  If every
    non-zero good partial sum is >= 2^gg in magnitude (gg = min good lsb, or floor log2 of
    the smallest good term when all good terms share a sign) and the total perturbation
    (1+u)^(n+1)(bad + B) + 2n*2^-149 < 2^(gg-25) (strictly below every half-gap), then in
    EVERY summation tree (fused or not) each node whose good-part is non-zero rounds back
    to exactly that good-part, so the result is exactly sum(good) if that is non-zero, and
    |result| <= (1+u)^n * perturbation otherwise.  Returns (ok, C, R) per row.
    """
    e = np.where(A > 0, np.ceil(np.log2(np.where(A > 0, A, 1.0))) - 24, np.inf)
    e_rep = np.repeat(e, counts, axis=1)
    good = valid & (lsbP >= e_rep)
    goodsum = np.add.reduceat(np.where(good, P, 0.0), starts, axis=1)
    bad = np.add.reduceat(np.where(good, 0.0, np.abs(P)), starts, axis=1)
    g = np.minimum.reduceat(np.where(good, lsbP, np.inf), starts, axis=1)
    ap = np.where(good, np.abs(P), np.inf)
    pmin = np.minimum.reduceat(ap, starts, axis=1)
    sg = np.where(good, np.sign(P), 0.0)
    smax = np.maximum.reduceat(np.where(good, sg, -2.0), starts, axis=1)
    smin = np.minimum.reduceat(np.where(good, sg, 2.0), starts, axis=1)
    same = (smax == smin) & np.isfinite(pmin)
    gg = np.where(same, np.maximum(g, np.floor(np.log2(np.where(np.isfinite(pmin), pmin, 1.0)))), g)
    pert = up64((1 + U) ** (n + 1) * (bad + B) + 2 * n * SUB)
    ok = np.isfinite(e) & np.isfinite(gg) & (gg - 25 >= -140)
    thr = np.where(ok, 2.0 ** np.where(ok, gg - 25, 0.0), 0.0)
    ok &= (pert < thr) & (np.abs(goodsum) <= 2.0 ** np.where(np.isfinite(e), e + 24, 0.0))
    R = np.where(goodsum != 0, 0.0, up64(pert * (1 + U) ** n))
    return ok, goodsum, R


class Linear:
    """y = W x, W the stored fp32 matrix [out, in]; snap-aware interval rule (lemma SNAP)."""

    def __init__(self, idx, val, shape):
        out_f, in_f = shape
        rows, cols = idx // in_f, idx % in_f
        o = np.lexsort((cols, rows))
        self.rows, self.cols = rows[o].astype(np.int64), cols[o].astype(np.int64)
        self.w = val[o].astype(np.float64)
        self.shape = (out_f, in_f)
        self.W = sp.csr_matrix((self.w, (self.rows, self.cols)), shape=shape)
        self.A = sp.csr_matrix((np.abs(self.w), (self.rows, self.cols)), shape=shape)
        self.n = np.bincount(self.rows, minlength=out_f).astype(np.float64)
        self.Pat = sp.csr_matrix((np.ones(len(self.w)), (self.rows, self.cols)), shape=shape)
        self.lsbw, self.bitsw = lsb_bits(self.w)
        self.Ind = sp.csr_matrix((np.ones(len(self.w)), (np.arange(len(self.w)), self.rows)),
                                 shape=(len(self.w), out_f))
        self.nnz = len(self.w)
        self.rnz, self.starts, self.counts = np.unique(self.rows, return_index=True, return_counts=True)

    def __call__(self, C, R, stats=None):
        T = C.shape[0]
        out_f = self.shape[0]
        Co = np.zeros((T, out_f))
        Ro = np.zeros((T, out_f))
        if self.nnz == 0:
            return Co, Ro
        C, R = recenter(C, R)
        n = self.n[None, :]
        tc = max(1, int(1.5e7 // self.nnz))
        for s in range(0, T, tc):
            c, r = C[s:s + tc], R[s:s + tc]
            A = (self.A @ np.abs(c).T).T
            B = (self.A @ r.T).T
            gen_C = (self.W @ c.T).T
            # rounding error <= sum over adding-nodes of min(u|node|, |smaller child|): nodes joining
            # two subtrees that both hold a SIGNIFICANT term (|x| > THETA) are <= n_sig - 1, every
            # other node errs by at most the (tiny) insignificant mass below it (<= n times)
            sig = (np.abs(c) + r) > THETA
            n_sig = (self.Pat @ sig.T.astype(np.float64)).T
            tinym = (self.A @ np.where(sig, 0.0, np.abs(c) + r).T).T
            gen_R = up64(B + gam(n_sig + 1) * (A + B) + 2 * n * U64 * A + n * tinym + 2 * n * SUB)
            cs = c[:, self.cols]                                         # [tc, nnz]
            lsbc, bitsc = lsb_bits(cs)
            P = self.w[None, :] * cs                                     # exact in float64 when bits fit
            valid = (cs != 0) & (bitsc + self.bitsw[None, :] <= 53)
            ok, snapC, snapR = snap_reduce(P, self.lsbw[None, :] + lsbc, valid, self.starts, self.counts,
                                           A[:, self.rnz], B[:, self.rnz], self.n[self.rnz][None, :])
            zero_row = A == 0
            zR = up64((1 + U) ** (n + 1) * B + 2 * n * SUB)
            Cs = np.where(zero_row, 0.0, gen_C)
            Rs = np.where(zero_row, zR, gen_R)
            Cs[:, self.rnz] = np.where(ok, snapC, Cs[:, self.rnz])
            Rs[:, self.rnz] = np.where(ok, snapR, Rs[:, self.rnz])
            if stats is not None:
                stats["snap"] = stats.get("snap", 0) + int(ok.sum())
                stats["gen"] = stats.get("gen", 0) + int((~ok).sum() - zero_row[:, self.rnz].sum())
            Co[s:s + tc], Ro[s:s + tc] = Cs, Rs
        return Co, Ro


def iv_add(C1, R1, C2, R2):
    sl = 4 * U64 * (np.abs(C1) + R1 + np.abs(C2) + R2)
    exact = (R1 == 0) & (R2 == 0) & is_f32(C1) & is_f32(C2)
    # two fp32 numbers: their float64 sum is exact unless the exponent gap exceeds 29 bits,
    # in which case the slack above still bounds it
    return round_cell((C1 - R1) + (C2 - R2), (C1 + R1) + (C2 + R2), np.where(exact, sl * 0 + 2 * U64 * np.abs(C1 + C2), sl))


def iv_mul(C1, R1, C2, R2):
    a = [(C1 - R1) * (C2 - R2), (C1 - R1) * (C2 + R2), (C1 + R1) * (C2 - R2), (C1 + R1) * (C2 + R2)]
    lo = np.minimum(np.minimum(a[0], a[1]), np.minimum(a[2], a[3]))
    hi = np.maximum(np.maximum(a[0], a[1]), np.maximum(a[2], a[3]))
    exact = (R1 == 0) & (R2 == 0) & is_f32(C1) & is_f32(C2)
    lo = np.where(exact, C1 * C2, lo)                     # fp32 x fp32 is exact in float64
    hi = np.where(exact, C1 * C2, hi)
    sl = np.where(exact, 0.0, 6 * U64 * (np.abs(C1) + R1) * (np.abs(C2) + R2))
    return round_cell(lo, hi, sl)


def silu64(x):
    return x / (1.0 + np.exp(-np.clip(x, -700, 700)))


SILU_MIN_X = -1.2784645427610738


def iv_silu(C, R):
    lo, hi = C - R, C + R
    flo, fhi = silu64(lo), silu64(hi)
    rlo = np.where(hi <= SILU_MIN_X, fhi, np.where(lo >= SILU_MIN_X, flo, silu64(SILU_MIN_X)))
    rhi = np.maximum(flo, fhi)
    rlo = rlo - np.abs(rlo) * EPS_SILU - SUB
    rhi = rhi + np.abs(rhi) * EPS_SILU + SUB
    Co = (rlo + rhi) / 2
    Ro = up64((rhi - rlo) / 2)
    ident = lo >= 32                                   # A5: silu(x) == x exactly
    Co = np.where(ident, C, Co)
    Ro = np.where(ident, R, Ro)
    # A5 (widened 2026-11-25): for x <= -80 an implementation may return anything in
    # [silu(x)(1+eps) - 2^-149, 0] (flush-to-zero / exp overflow in x/(1+exp(-x)): torch CPU and
    # CUDA return -0.0 for x in [-104, -88.72]); so the box must contain 0 there.
    low = lo <= -80
    lo2, hi2 = Co - Ro, Co + Ro
    hi2 = np.where(low, np.maximum(hi2, 0.0), hi2)
    Co = np.where(low & ~ident, (lo2 + hi2) / 2, Co)
    Ro = np.where(low & ~ident, up64((hi2 - lo2) / 2), Ro)
    return Co, Ro


def rmsnorm(C, R, w):
    """y = w * fl(x * rsqrt(fl(mean(x^2)) + eps)); w = stored norm weight (fp32 vector)."""
    T = C.shape[0]
    C, R = recenter(C, R)
    # sum of squares: SNAP lemma with terms x^2 (centers c^2, perturbation 2|c|r + r^2)
    sq = C * C
    lsb, bits = lsb_bits(C)
    A = np.abs(sq).sum(1, keepdims=True)
    pertterm = (2 * np.abs(C) * R + R * R)
    Bp = pertterm.sum(1, keepdims=True)
    n = np.array([[float(HID)]])
    ok, gC, gR = snap_reduce(sq, 2 * lsb, (C != 0) & (bits <= 26), np.array([0]), np.array([HID]), A, Bp, n)
    ok, gC, gR, A, Bp = ok[:, 0], gC[:, 0], gR[:, 0], A[:, 0], Bp[:, 0]
    SC = np.where(ok, gC, A)
    SR = np.where(ok, gR, up64(Bp + gam(HID + 1) * (A + Bp) + 2 * HID * SUB))
    # A2: mean = fl(S/896), fl(S*fl32(1/896)) or fl(S*fl64(1/896)); union of the three
    outs = [round_cell((SC - SR) / 896, (SC + SR) / 896)]
    for k in (float(np.float32(1.0 / 896)), 1.0 / 896):
        outs.append(round_cell((SC - SR) * k, (SC + SR) * k))
    lo = np.minimum.reduce([c - r for c, r in outs])
    hi = np.maximum.reduce([c + r for c, r in outs])
    same = np.logical_and.reduce([(r == 0) & (c == outs[0][0]) for c, r in outs])
    MC = np.where(same, outs[0][0], (lo + hi) / 2)
    MR = np.where(same, 0.0, up64((hi - lo) / 2))
    # + eps (correctly rounded add; eps = fl32(1e-6))
    eps = float(np.float32(PM.EPS))
    VC, VR = round_cell(MC - MR + eps, MC + MR + eps)
    # rsqrt
    lo, hi = VC - VR, VC + VR
    pow4 = (VR == 0) & (VC > 0)
    k = np.where(pow4, np.log2(np.where(VC > 0, VC, 1.0)) / 2, 0.5)
    pow4 &= (k == np.round(k))
    rlo = 1.0 / np.sqrt(np.maximum(hi, 1e-300)) * (1 - EPS_RS)
    rhi = 1.0 / np.sqrt(np.maximum(lo, 1e-300)) * (1 + EPS_RS)
    rC = np.where(pow4, 2.0 ** (-k), (rlo + rhi) / 2)
    rR = np.where(pow4, 0.0, up64((rhi - rlo) / 2))
    rmsnorm.last = (rC.copy(), rR.copy())        # per-row rsqrt box (used by lemma CLR)
    # x * r, then w * (.)
    hC, hR = iv_mul(C, R, rC[:, None] + 0 * C, rR[:, None] + 0 * C)
    wv = w[None, :] + 0 * C
    return iv_mul(wv, np.zeros_like(wv), hC, hR)


def rope_iv(xC, xR, cC, sC):
    """A6 + A2: x*cos + rotate_half(x)*sin with cos/sin boxes (cC, sC) +- EPS_TRIG, each product and the add
    correctly rounded.  xC/xR [n, heads, HD]; cC/sC [n, 1, HD] (the rows' own positions)."""
    tr = EPS_TRIG
    rC = np.concatenate([-xC[..., HD // 2:], xC[..., :HD // 2]], -1)
    rR = np.concatenate([xR[..., HD // 2:], xR[..., :HD // 2]], -1)
    aC, aR = iv_mul(xC, xR, cC + 0 * xC, tr + 0 * xC)
    bC, bR = iv_mul(rC, rR, sC + 0 * xC, tr + 0 * xC)
    return iv_add(aC, aR, bC, bR)


class CIF:
    def __init__(self):
        raw = PM._raw()
        self.raw = raw
        self.layers = []
        for L in range(NL):
            p = f"model.layers.{L}."
            d = {}
            for nm in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                       "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
                d[nm.split(".")[1]] = Linear(*raw[p + nm + ".weight"])
            for b in ("q_proj", "k_proj", "v_proj"):
                assert len(raw[p + f"self_attn.{b}.bias"][0]) == 0
            for nm, key in (("n1", "input_layernorm"), ("n2", "post_attention_layernorm")):
                idx, val, shape = raw[p + key + ".weight"]
                v = np.zeros(shape[0])
                v[idx] = val
                d[nm] = v
            # active q-heads = non-zero o_proj column block
            oc = d["o_proj"].cols
            d["heads"] = sorted(set((oc // HD).tolist()))
            d["clear"] = self._clear_channels(d)
            self.layers.append(d)
        idx, val, shape = raw["model.norm.weight"]
        self.nf = np.zeros(shape[0])
        self.nf[idx] = val
        # reduced embedding / tied head (309 rows; generic rows identical: lemma V, PROVEN)
        idx, val, (V, D) = raw["model.embed_tokens.weight"]
        rows, cols = idx // D, idx % D
        E = np.zeros((PM.NVM + 1, D))
        sel = (rows >= PM.VBASE) & (rows < PM.VBASE + PM.NVM)
        E[rows[sel] - PM.VBASE, cols[sel]] = val[sel]
        E[PM.OTHER, cols[rows == 0]] = val[rows == 0]
        self.E = E
        r, c = np.nonzero(E)
        self.head = Linear(r * D + c, E[r, c].astype(np.float32), E.shape)
        self.inv_freq = self._hf_inv_freq()

    @staticmethod
    def _clear_channels(d):
        """Lemma CLR channels of one layer's FFN: channel c whose down row has exactly one non-zero
        unit u, with gate row {ONE: g}, g >= 32 a power of two, up row {c: 1} and down[c, u] = -1/g."""
        dn, gt, up = d["down_proj"], d["gate_proj"], d["up_proj"]
        Wd = dn.W.tocsr(); Wg = gt.W.tocsr(); Wu = up.W.tocsr()
        out = []
        for c in range(Wd.shape[0]):
            row = Wd[c]
            if row.nnz != 1:
                continue
            u = int(row.indices[0]); w = float(row.data[0])
            g = Wg[u]; uu = Wu[u]
            if g.nnz != 1 or int(g.indices[0]) != 0 or uu.nnz != 1 or int(uu.indices[0]) != c or float(uu.data[0]) != 1.0:
                continue
            gv = float(g.data[0])
            if gv >= 32 and np.frexp(gv)[0] == 0.5 and w == -1.0 / gv:
                # the unit must write nothing else
                if dn.W.tocsc()[:, u].nnz == 1:
                    out.append(c)
        return np.array(out, dtype=np.int64)

    @staticmethod
    def _hf_inv_freq():
        """A6: the HF CPU table, computed exactly as HF/fast_qwen05b do (torch, CPU, fp32)."""
        import torch
        t = 1.0 / (PM.THETA ** (torch.arange(0, HD, 2, dtype=torch.int64).to(torch.float) / HD))
        assert t.dtype == torch.float32
        return t.numpy().astype(np.float64)

    def rope_tables(self, T, start=0):
        pos = np.arange(start, T, dtype=np.float32)
        assert T <= 1 << 24                                   # row index exact in fp32
        ang = (pos[:, None] * self.inv_freq.astype(np.float32)[None, :]).astype(np.float32)  # fl(pos*inv)
        ang = np.concatenate([ang, ang], 1).astype(np.float64)
        return np.cos(ang), np.sin(ang)

    @np.errstate(all='ignore')
    def attention(self, L, d, Q, K, V, T, stats):
        """Q: (C,R) [T, NH, HD] after RoPE; K: (C,R) [T, NKV, HD]; V: (C,R) [T, NKV, HD].

        Scores are bounded RELATIVE to the best key j* (largest center): the softmax depends
        only on the differences s_j - s_j*, and the query's radius enters a difference as
        qr . |k_j* - k_j| (correlated), not as qr . (|k_j*| + |k_j|).  Rounding of each score
        (any order, n_big significant terms) and the key radii are independent per score.
        """
        # unbounded rows (R = inf) become huge-but-finite so that a masked key (weight exactly 0)
        # contributes 0 instead of 0*inf = NaN; an unmasked unbounded key still yields an
        # unbounded output (sanitised by the caller)
        cl = lambda a: np.clip(np.nan_to_num(a, nan=1e300, posinf=1e300, neginf=-1e300), -1e300, 1e300)
        QC, QR = cl(Q[0]), cl(Q[1])
        KC, KR = cl(K[0]), cl(K[1])
        VC, VR = cl(V[0]), cl(V[1])
        OC = np.zeros((T, NH * HD))
        OR = np.zeros((T, NH * HD))
        FR = (1 + EPS_EXP) ** (math.ceil(T / 16) + 1)   # A4: online-softmax key blocks >= 16
        info = dict(hard=0, soft=0, min_gap=np.inf)
        ar = np.arange(T)
        for h in d["heads"]:
            g = h // (NH // NKV)
            vc, vr = VC[:, g], VR[:, g]
            hull = None
            if not os.environ.get("CIF_NO_HULL"):
                hull = (np.minimum.accumulate(vc - vr, axis=0), np.maximum.accumulate(vc + vr, axis=0))
            kvis = VIS[L][g] if (VIS is not None and L in VIS) else None
            hC, hR = self.attn_head(L, h, QC[:, h], QR[:, h], KC[:, g], KR[:, g], vc, vr, ar, ar, kvis, hull, FR, T, info)
            OC[:, h * HD:(h + 1) * HD] = hC
            OR[:, h * HD:(h + 1) * HD] = hR
        stats[f"attn{L}"] = info
        return OC, OR

    @np.errstate(all='ignore')
    def attn_head(self, L, h, qc, qr, kc, kr, vc, vr, qrow, krow, kvis, hull, FR, Tg, info):
        """One q-head's output boxes for the query rows `qrow` over the key rows `krow` (absolute row indices,
        ascending; every key a query can see must be present).  qc/qr [nq, HD], kc/kr/vc/vr [nk, HD] (post-RoPE
        q and k).  kvis [nk] = VIS[L][g] of the key rows (None = plain causal cache).  hull = (lo, hi) [nq, HD]:
        the prefix hull of the value boxes over ALL rows <= the query row (lemma HULL), or None with CIF_NO_HULL.
        Key rows that a query row does not see (evicted before it, or later than it) are masked for that row
        and contribute exactly 0 to every bound below (mask -> tiny = rl = rh = pl = ph = 0, not a j* candidate,
        not counted in nv / n_t, not in badrow), so a row's box depends only on its visible key set: calling
        this on any superset of the visible keys gives the same box up to the float64 evaluation of the
        centers.  `attention` calls it with all T rows as queries and keys; cif_stream.py calls it per
        segment with the rows still cached (wave14-05b-certifier)."""
        nqr = len(qrow)
        HC = np.zeros((nqr, HD))
        HR = np.zeros((nqr, HD))
        vabs = np.abs(vc) + vr
        ka = np.abs(kc) + kr
        nk = (ka > THETA).sum(1)
        qr_sig = float(qr.max()) > 0
        tq = max(1, int(2e6 // max(len(krow), 1)))
        for s in range(0, nqr, tq):
            e_ = min(nqr, s + tq)
            n_ = e_ - s
            rows = np.arange(n_)
            q_c, q_r = qc[s:e_], qr[s:e_]
            qa = np.abs(q_c) + q_r
            c = (q_c @ kc.T) / 8
            nq = (qa > THETA).sum(1)
            nbig = np.minimum(nq[:, None], nk[None, :])
            # independent part of each score's radius: key radius x |q center|, rounding
            ind = (np.abs(q_c) @ kr.T) / 8 + (5 * U + gam(nbig + 1)) * (qa @ ka.T) / 8
            ind += HD * ((np.where(qa > THETA, 0.0, qa) @ ka.T) + (qa @ np.where(ka > THETA, 0.0, ka).T)) / 8
            qkr = (q_r @ kr.T) / 8                                     # q radius x k radius
            mask = krow[None, :] > (qrow[s:e_])[:, None]
            if kvis is not None:
                # bounded KV (v5, rebuild/05b-v5-mul): row j was evicted from (L, g) after row
                # VIS[L][g][j] was computed, so later queries do not see it (A8: an absent cache row is
                # an exactly-masked key).  HULL stays sound: its prefix hull contains the visible set.
                mask = mask | (kvis[None, :] < (qrow[s:e_])[:, None])
            # Row-local A4/A1 counts (rebuild/05b-v5-mul): row t's softmax has only the keys it sees, so the
            # online-rescale count is <= min(ceil((t+1)/16) + 1, n_vis + 1) (blocks >= 16 over keys 0..t, or
            # over the cached rows; a block with no visible key never raises the max) and the sums have
            # n_vis terms.  The old global ceil(T/16) + 1 / T made early rows' bounds depend on the stream
            # length (CIF_FR_GLOBAL=1 restores it).
            nv = (~mask).sum(1).astype(np.float64)[:, None]
            if os.environ.get("CIF_FR_GLOBAL"):
                FRr, nT = np.full((n_, 1), FR), np.full((n_, 1), float(Tg))
            else:
                tt = (qrow[s:e_] + 1).astype(np.float64)[:, None]
                FRr = (1 + EPS_EXP) ** np.minimum(np.ceil(tt / 16) + 1, nv + 1)
                nT = nv
            # a query that sees an unbounded score gets an unbounded output
            badrow = (~mask & ~(np.isfinite(c) & np.isfinite(ind) & np.isfinite(qkr))).any(1)
            c = np.where(np.isfinite(c), c, 0.0)
            ind = np.where(np.isfinite(ind), ind, 0.0)
            qkr = np.where(np.isfinite(qkr), qkr, 0.0)
            cm = np.where(mask, -np.inf, c)
            jstar = cm.argmax(1)
            cst = c[rows, jstar]
            Dc = cst[:, None] - c                                      # >= 0 by choice of j*
            # correlated q-radius part sum_d qr_d |k_j*,d - k_j,d| (+ qr.kr of both keys).
            # First an uncorrelated upper bound qr.(|k_j*|+kr_j*) + qr.(|k_j|+kr_j); the exact
            # correlated term is computed only for pairs where the bound leaves < 80 nats.
            Dr = ind[rows, jstar][:, None] + ind
            if qr_sig:
                qka = (q_r @ ka.T) / 8
                unc = qka[rows, jstar][:, None] + qka
                need = (~mask) & ((Dc - Dr - unc - 3 * U * (np.abs(c) + np.abs(cst)[:, None] + Dr + unc)) < 80.0)
                need[rows, jstar] = False
                Dr = Dr + unc
                ri, ji = np.nonzero(need)
                for p0 in range(0, len(ri), 200000):
                    r_, j_ = ri[p0:p0 + 200000], ji[p0:p0 + 200000]
                    corr = (q_r[r_] * np.abs(kc[jstar[r_]] - kc[j_])).sum(1) / 8
                    Dr[r_, j_] = ind[r_, jstar[r_]] + ind[r_, j_] + corr + qkr[r_, jstar[r_]] + qkr[r_, j_]
            Dr = up64(Dr)
            sl = 3 * U * (np.abs(c) + np.abs(cst)[:, None] + Dr)       # exponent-argument formation
            lowD = np.where(mask, np.inf, Dc - Dr - sl)                # s_j* - s_j >= lowD (every execution)
            lowD[rows, jstar] = np.inf
            tiny = np.where(np.isinf(lowD), 0.0, np.minimum(1.0, (1 + EPS_EXP) * np.exp(-np.maximum(lowD, -50.0)) + SUB))
            mass = tiny.sum(1)
            hard = (mass < HARD_TINY) & (lowD.min(1) > 0)
            info["hard"] += int(hard.sum())
            info["soft"] += int((~hard).sum())
            if hard.any():
                info["min_gap"] = min(info["min_gap"], float(lowD[hard].min()))
            if os.environ.get("CIF_DEBUG_ROW") and int(os.environ["CIF_DEBUG_ROW"]) in qrow[s:e_] and L == int(os.environ.get("CIF_DEBUG_L", -1)):
                rr = int(np.nonzero(qrow[s:e_] == int(os.environ["CIF_DEBUG_ROW"]))[0][0])
                o = np.argsort(lowD[rr])[:3]
                print(f"DEBUG L{L} h{h} row {int(qrow[s + rr])}: j*={int(krow[jstar[rr]])} mass={mass[rr]:.3g} hard={hard[rr]} "
                      f"closest {list(zip(krow[o].tolist(), lowD[rr][o].tolist(), Dc[rr][o].tolist(), Dr[rr][o].tolist()))}", flush=True)
            # hard rows (see module doc): numerator = 1*v* + tiny terms; denominator exactly 1
            pn = up64(FRr * (1 + U) ** (nT + 1) * (tiny @ vabs) + (nT + 2) * SUB)
            vstar_c, vstar_r = vc[jstar], vr[jstar]
            cb, ca = f32_cell(vstar_c)
            snapv = (vstar_r == 0) & (vstar_c != 0) & (pn < np.minimum(cb, ca))
            zerov = (vstar_r == 0) & (vstar_c == 0)
            genR = up64(vstar_r + pn + gam(nT + 1) * (np.abs(vstar_c) + vstar_r + pn) + SUB)
            hC = vstar_c.copy()
            hR = np.where(snapv, 0.0, np.where(zerov, pn, genR))
            if (~hard).any():
                idx = np.nonzero(~hard)[0]
                m_s = mask[idx]
                Dc_s, Dr_s, sl_s = Dc[idx], Dr[idx], sl[idx]
                js = jstar[idx]
                # ratios r_j = e_j / e_j* in [rl, rh]; r_j* = 1 (both exps carry A4 error)
                up_ = np.minimum(-Dc_s + Dr_s + sl_s, 60.0)
                lo_ = -Dc_s - Dr_s - sl_s
                big = np.exp(np.maximum(0.0, np.where(m_s, 0.0, up_)).max(1, keepdims=True))   # e_j*'s scale floor
                FRs = FRr[idx]
                rl = np.where(m_s, 0.0, np.maximum(0.0, np.exp(np.maximum(lo_, -745)) / FRs ** 2 * (1 - EPS_EXP) ** 2 - SUB * big))
                rh = np.where(m_s, 0.0, np.exp(up_) * FRs ** 2 * (1 + EPS_EXP) ** 2 + SUB * big)
                rl[np.arange(len(idx)), js] = 1.0
                rh[np.arange(len(idx)), js] = 1.0
                Sl, Sh = rl.sum(1, keepdims=True), rh.sum(1, keepdims=True)
                n_t = (~m_s).sum(1, keepdims=True)
                pl = rl / np.maximum(rl + (Sh - rh), 1e-300) * (1 - gam(n_t + 3))
                ph = np.minimum(1.0, rh / np.maximum(rh + (Sl - rl), 1e-300) * (1 + gam(n_t + 3)))
                pl = np.where(m_s, 0.0, np.maximum(pl, 0.0))
                ph = np.where(m_s, 0.0, ph)
                # rows whose unmasked scores are all EXACTLY equal: e_j = exp(0) = 1 exactly (A4)
                cc_s, ind_s = c[idx], ind[idx]
                cmax = np.where(m_s, -np.inf, cc_s).max(1, keepdims=True)
                cmin = np.where(m_s, np.inf, cc_s).min(1, keepdims=True)
                exact_sc = (np.where(m_s, 0.0, ind_s).max(1, keepdims=True) == 0) & (q_r[idx].max(1, keepdims=True) == 0)
                eq = ((cmax == cmin) & exact_sc)[:, 0]
                if eq.any():
                    nn = n_t[eq].astype(np.float64)
                    pl[eq] = np.where(m_s[eq], 0.0, (1.0 / nn) * (1 - 2 * U))
                    ph[eq] = np.where(m_s[eq], 0.0, (1.0 / nn) * (1 + 2 * U))
                pc, pr = (pl + ph) / 2, (ph - pl) / 2
                a_ = vc[js]
                dev = pc @ vc - pc.sum(1, keepdims=True) * a_
                devr = pr @ np.abs(vc) + pr.sum(1, keepdims=True) * np.abs(a_)
                # correlated value deviation sum_j p_j |v_j - a| (per row); in row blocks so that it is applied
                # at every stream length (rebuild/05b-v5-mul: the old "only if rows*T*HD < 4e7" made rows of
                # streams longer than ~790 tokens fall back to the loose bound -- the v4 "cascade from
                # position 41" class; CIF_EINSUM_CAP=1 restores the old behaviour)
                if os.environ.get("CIF_EINSUM_CAP"):
                    if pr.shape[0] * vc.shape[0] * HD < 4e7:
                        devr = np.minimum(devr, np.einsum('kj,kjd->kd', pr, np.abs(vc[None, :, :] - a_[:, None, :])))
                else:
                    blk = max(1, int(4e7 // max(1, vc.shape[0] * HD)))
                    for b0 in range(0, pr.shape[0], blk):
                        b1 = min(pr.shape[0], b0 + blk)
                        devr[b0:b1] = np.minimum(devr[b0:b1], np.einsum('kj,kjd->kd', pr[b0:b1],
                                                                        np.abs(vc[None, :, :] - a_[b0:b1, None, :])))
                hC[idx] = a_ + dev
                hR[idx] = up64(devr + ph @ vr + gam(n_t + 3) * (ph @ vabs) + gam(n_t + 3) * np.abs(a_) + (n_t + 2) * SUB)
                if eq.any() and not os.environ.get("CIF_NO_UNIFORM_EXACT"):
                    # Lemma UNI (rebuild/05b-order-gaps): every unmasked score is EXACTLY equal (q.k exact,
                    # same value), so every execution in F has e_j = exp(0) = 1 exactly (A4; online
                    # rescale factors are exp(0) = 1 too), sum_j e_j = n exactly (n < 2^24 ones, any tree),
                    # and p_j = fl(1/n) (or the unnormalised form sum_j e_j v_j, divided once by n).  In an
                    # output dim let v* be the largest |v_j| (exact, R = 0, a power of two) and let every other
                    # unmasked v_j satisfy pert = (1+u)^(n+1) sum_{j != *} (|v_j| + r_j) + 2n 2^-149 < half the
                    # fp32 gaps at v*/n and at v*.  Every term p v_j (j != *) is <= |v_j| + r_j in magnitude, so in every
                    # summation tree (normalised or not, fused or not) each node holding the v* term rounds back
                    # to that term (lemma SNAP, single good term), and the result is fl(1/n) v* = fl(v*/n),
                    # exactly (v* a power of two: no rounding in the scaling).  Radius 0.
                    for row_ in np.nonzero(eq)[0]:
                        i_ = idx[row_]
                        um = ~m_s[row_]
                        vv, vrr = vc[um], vr[um]
                        n_ = float(um.sum())
                        jm = np.abs(vv).argmax(0)
                        vstar = vv[jm, np.arange(vv.shape[1])]
                        rstar = vrr[jm, np.arange(vv.shape[1])]
                        rest = (np.abs(vv) + vrr).sum(0) - np.abs(vstar) - rstar
                        pert = up64((1 + U) ** (n_ + 1) * rest + 2 * n_ * SUB)
                        mant_, _ = np.frexp(np.abs(vstar))
                        pow2 = (vstar != 0) & (mant_ == 0.5) & (rstar == 0)
                        p32 = float(np.float32(1.0) / np.float32(n_))   # correctly rounded fp32 division
                        res = p32 * vstar
                        lo_g, hi_g = f32_cell(np.where(pow2, res, 1.0))        # normalised form: node = p v*
                        lo_v, hi_v = f32_cell(np.where(pow2, vstar, 1.0))      # unnormalised form: node = v*
                        gap_ = np.minimum(np.minimum(lo_g, hi_g), np.minimum(lo_v, hi_v))
                        ok_ = pow2 & (pert < gap_) & is_f32(res)
                        if ok_.any():
                            hC[i_, ok_] = res[ok_]
                            hR[i_, ok_] = 0.0
                            info["uniform_exact"] = info.get("uniform_exact", 0) + int(ok_.sum())
            if hull is not None:
                # Lemma HULL (rebuild/05b-order-gaps): on a row whose scores are all finite in every
                # execution (badrow False), the computed weights are >= 0 and sum to 1 within
                # gamma_{n+3}, so every fp32 output lies in the convex hull of the unmasked (causal:
                # j <= i) value boxes, widened by gamma_{n+3} * max|v| + (n+2) 2^-149 (normalised or
                # unnormalised softmax, any tree).  Intersect the CIF box with that hull box.
                vlo, vhi = hull[0][s:e_], hull[1][s:e_]
                nn_ = (qrow[s:e_] + 1)[:, None].astype(np.float64)
                vmx = np.maximum(np.abs(vlo), np.abs(vhi))
                sl_h = up64(gam(nn_ + 3) * vmx + (nn_ + 2) * SUB)
                hlo, hhi = vlo - sl_h, vhi + sl_h
                blo, bhi = hC - hR, hC + hR
                nlo, nhi = np.maximum(blo, hlo), np.minimum(bhi, hhi)
                tighter = (np.isfinite(nlo) & np.isfinite(nhi) & (nhi >= nlo) & ((nhi - nlo) < (bhi - blo))
                           & ~badrow[:, None])
                if tighter.any():
                    hC = np.where(tighter, (nlo + nhi) / 2, hC)
                    hR = np.where(tighter, up64((nhi - nlo) / 2), hR)
                    info["hull"] = info.get("hull", 0) + int(tighter.sum())
            hR = np.where(badrow[:, None], np.inf, hR)
            HC[s:e_] = hC
            HR[s:e_] = hR
        return HC, HR


    def ffn_block(self, d, C, R, stats):
        """post-attention RMSNorm + SwiGLU FFN + residual add + lemma CLR for the rows of (C, R); row-local
        (each row's box depends on that row only).  Returns (C, R, dR, gC, gR)."""
        hC, hR = san(*rmsnorm(C, R, d["n2"]))
        nrC, nrR = rmsnorm.last
        Cp, Rp = C, R
        gC, gR = d["gate_proj"](hC, hR, stats)
        uC, uR = d["up_proj"](hC, hR, stats)
        sC_, sR_ = san(*iv_silu(*san(gC, gR)))
        mC, mR = san(*iv_mul(sC_, sR_, uC, uR))
        dC, dR = d["down_proj"](mC, mR, stats)
        C, R = san(*iv_add(C, R, dC, dR))
        cl = d["clear"]
        if len(cl) and not os.environ.get("CIF_NO_EXACT_CLEAR"):
            # Lemma CLR (rebuild/05b-order-gaps): channel c's FFN output is the single unit
            # silu(g)*h_c*(-1/g) with g >= 32 exact (A5: silu = identity) and powers of two, so it is
            # exactly -h_c; if the row's norm is an exact power-of-two scaling with rsqrt*w_c == 1
            # (rsqrt box exact, A3 on powers of 4), h_c = x_c exactly (no under/overflow when
            # |x_c| >= 2^-100 or x_c == 0), and the residual x_c + (-x_c) is exactly 0 in every
            # execution in F, whatever x_c is.  The gate reads ONE: required exact (1, radius 0) with
            # rsqrt*w_ONE == 1 as well.  (Tiny |x_c| < 2^-100: |result| <= 2^-100.)
            ident = ((nrR[:, None] == 0) & (nrC[:, None] * d["n2"][cl][None, :] == 1.0)
                     & (nrC * d["n2"][0] == 1.0)[:, None] & (Cp[:, 0] == 1.0)[:, None] & (Rp[:, 0] == 0)[:, None])
            xc, xr = Cp[:, cl], Rp[:, cl]
            fin = np.isfinite(xc) & np.isfinite(xr)
            zero = (xc == 0) & (xr == 0)
            big = (np.abs(xc) - xr) >= 2.0 ** -100
            Cn = np.where(ident & fin, 0.0, C[:, cl])
            Rn = np.where(ident & fin, np.where(zero | big, 0.0, 2.0 ** -100), R[:, cl])
            C[:, cl], R[:, cl] = Cn, Rn
            stats["clear"] = stats.get("clear", 0) + int((ident & fin).sum())
        return C, R, dR, gC, gR

    def forward(self, ids, log=None, record=None):
        """ids: list of ORIGINAL token ids (one stream).  Returns head-logit boxes [T, 309]."""
        T = len(ids)
        red = np.array([PM.to_reduced(t) for t in ids])
        C = self.E[red].copy()
        R = np.zeros_like(C)
        cos, sin = self.rope_tables(T)
        stats = {}
        for L, d in enumerate(self.layers):
            if record is not None:
                record[("pre", L)] = (C.copy(), R.copy())
            hC, hR = san(*rmsnorm(C, R, d["n1"]))
            if d["heads"]:
                qC, qR = d["q_proj"](hC, hR, stats)
                kC, kR = d["k_proj"](hC, hR, stats)
                vC, vR = d["v_proj"](hC, hR, stats)
                qC, qR = qC.reshape(T, NH, HD), qR.reshape(T, NH, HD)
                kC, kR = kC.reshape(T, NKV, HD), kR.reshape(T, NKV, HD)
                vC, vR = vC.reshape(T, NKV, HD), vR.reshape(T, NKV, HD)
                cC, sC = cos[:, None, :], sin[:, None, :]
                rope = lambda xC, xR: rope_iv(xC, xR, cC, sC)

                pre = (qC, qR, kC, kR, vC, vR)
                qC, qR = san(*rope(qC, qR))
                kC, kR = san(*rope(kC, kR))
                aC, aR = san(*self.attention(L, d, (qC, qR), (kC, kR), (vC, vR), T, stats))
                oC, oR = d["o_proj"](aC, aR, stats)
                if RDO is not None and L in RDO:
                    oC, oR = rdo_override(RDO[L], L, ids, pre, oC, oR, stats)
                C, R = san(*iv_add(C, R, oC, oR))
            C, R, dR, gC, gR = self.ffn_block(d, C, R, stats)
            if os.environ.get("CIF_TRACE_ROW"):
                tr_ = int(os.environ["CIF_TRACE_ROW"])
                ln = int(np.argmax(R[tr_]))
                print(f"TRACE L{L} row {tr_}: max R {R[tr_].max():.3g} at lane {ln} (C {C[tr_, ln]:.6g}); "
                      f"attn-out max R {float(oR[tr_].max()) if d['heads'] else 0:.3g}; ffn-out max R {float(dR[tr_].max()):.3g}; "
                      f"gate-in-transition units {int(((gC[tr_] - gR[tr_] < 32) & (gC[tr_] + gR[tr_] > -104) & (gR[tr_] > 0)).sum())}", flush=True)
            if log is not None:
                log(f"L{L}: nan C/R {int(np.isnan(C).sum())}/{int(np.isnan(R).sum())} inf R {int(np.isinf(R).sum())} attn-nan {int(np.isnan(oR).sum()) if d['heads'] else 0} resid max R {float(np.nanmax(R)):.3g}  exact rows {(R.max(1) == 0).sum()}/{T}  "
                    f"attn {stats.get(f'attn{L}')}  linear snap/gen {stats.get('snap', 0)}/{stats.get('gen', 0)}")
        hC, hR = san(*rmsnorm(C, R, self.nf))
        lC, lR = san(*self.head(hC, hR, stats))
        return lC, lR, stats


def certify(cif, ids, npr, log=None):
    """Check every prediction position npr-1 .. len-2: lower(target) > upper(any other)."""
    lC, lR, stats = cif.forward(ids, log=log)
    tgt = np.array([PM.to_reduced(t) for t in ids[npr:]])
    rows = np.arange(npr - 1, len(ids) - 1)
    lo = lC[rows, tgt] - lR[rows, tgt]
    up = lC[rows] + lR[rows]
    up[np.arange(len(rows)), tgt] = -np.inf
    other = up.max(1)
    margin = lo - other
    bad = np.nonzero(~(margin > 0))[0]
    return dict(positions=len(rows), bad=bad.tolist(), n_bad=int(len(bad)),
                min_margin=float(margin.min()) if len(margin) else None,
                max_head_radius=float(lR[rows].max()) if len(rows) else None, stats=stats, margins=margin)
