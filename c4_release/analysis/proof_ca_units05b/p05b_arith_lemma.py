"""MUL / SHL / SHR datapath lemmas on the stored llmvm-qwen2.5-0.5b v2 weights
(sha 8306321d...), by decomposition into pieces that are each exhausted, with fp32
bounds valid for ANY summation order (with or without FMA).

Row: the AX-marker row (frame offset 5) of a step whose fetched opcode is op in
{MUL, SHL, SHR}; the 32-bit result is formed there in ARITH_BITS (= OPB2 lanes) and
copied by the L23 arith heads to the AX byte rows (selector lemma, other job).

Inputs at that row (each discharged elsewhere, named here):
  ONE = 1; MSEL = one-hot(5) +- DQ (H_Q); OPB = one-hot(op) +- DO (lemma F + selector
  dead-query bound for L1 h9);  CMP_STK = pat(STK) and AZB = pat(AX) EXACTLY
  (selector lemma: L2 h2,4,5,6 / L1 h2-5 SELECT at MSEL[5], bit-exact; no other writer of
  those lanes, asserted);  H_ISO(EF): every FFN unit of layers 0..22 that writes a
  tracked lane (MUL_EN, ARITH_ROWS, SHIFT_SMALL, MUL_COL, MUL_CARRY, ARITH_BITS) but
  reads a lane outside the known set {ONE, MSEL, OPB, CMP_STK, AZB, tracked} ("foreign"
  unit: the LEA/IMM sign units, the divide pipeline) contributes in total at most EF to
  each tracked lane at this row (battery: --battery measures it).  Every other writer
  is evaluated here.  N: RMSNorm scale relative error dN (as the selector lemma).

Pieces (all from the weights; nominal values from the Z3-bridged decomposition):
  P0  L8/L9 enables: MUL_EN, ARITH_ROWS[0..3], SHIFT_SMALL intervals (SHIFT_SMALL
      exhaustive over the 28 popcount classes of AZB[5..31]; the 27 gate coefficients
      are asserted equal).
  P1  L10: each of the 528 bit-product units u(l, r) in all 4 cases of (STK_l, AX_r):
      contribution interval; per column c: |MUL_COL[c] - S_c/128| <= D_c for ALL 2^64
      operand pairs (units are independent: each reads only its two bits).
  P2  L11..L18, column c: exhaustive over every integer T = S_c + K_{c-1} in
      [0, Tmax_c]: ARITH_BITS[4c..4c+3] in bits(T mod 16) +- beta and
      MUL_CARRY[c] in floor(T/16)/128 +- Dk_c.  With Z3 M1-M3 (job ca-units05b-arith-z3):
      ARITH_BITS = bits(A*B mod 2^32) +- beta.
  S0  shifts: for every count C (C < 32: each of 32 counts; C >= 32: one class, by the
      SHIFT_SMALL lemma) and every output bit b and source-bit value x in {0,1} (other
      sources free in [0,1]): ARITH_BITS[b] in [sel - beta, sel + beta] with sel the
      per-count selection of SH1.
  Off-ness of the other ops' units for each op is part of the same interval evaluation.

  python p05b_arith_lemma.py --op mul|shl|shr [--ef 1e-4]
"""
from __future__ import annotations
import argparse, json, math, os, sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "proof_05b_step"))
sys.path.insert(0, str(HERE))
import p05b_model as PM  # noqa: E402
from p05b_selector_lemma import W, V2_SHA, U, gamma, R_MAX, D  # noqa: E402
from c4_min import isa  # noqa: E402
from c4_min import autonomous_qwen05b_divmod_endpark as Eb  # noqa: E402

B = Eb.Bands()
RES = HERE / "results"
A_SILU_MIN = -1.2784645427610738          # argmin of silu
SILU_MIN = A_SILU_MIN / (1 + math.exp(-A_SILU_MIN))


def lanes(name, k=None):
    s, n = getattr(B, name)
    return list(range(s, s + n)) if k is None else s + k


def silu(z):
    return z / (1.0 + math.exp(-z)) if z > -700 else 0.0


def silu_iv(lo, hi):
    vals = [silu(lo), silu(hi)]
    if lo <= A_SILU_MIN <= hi:
        vals.append(SILU_MIN)
    a, b = min(vals), max(vals)
    # fp32 silu: relative error <= 4u (exp, add, div) plus underflow
    pad = 4 * U * max(abs(a), abs(b)) + 1e-44
    return a - pad, b + pad


def imul(a, b):
    p = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
    return min(p), max(p)


class FFN:
    def __init__(self, w, L):
        def csr(key):
            i, v, (o, inn) = w.raw[key]
            return sp.csr_matrix((v.astype(np.float64), (i // inn, i % inn)), shape=(o, inn))
        p = f"model.layers.{L}.mlp."
        self.G, self.Up = csr(p + "gate_proj.weight"), csr(p + "up_proj.weight")
        self.Dn = csr(p + "down_proj.weight").tocsc()
        self.n2 = w.vec(f"model.layers.{L}.post_attention_layernorm.weight")
        self.L = L

    def row(self, M, u):
        s, e = M.indptr[u], M.indptr[u + 1]
        return M.indices[s:e], M.data[s:e]

    def writes(self, u):
        s, e = self.Dn.indptr[u], self.Dn.indptr[u + 1]
        return self.Dn.indices[s:e], self.Dn.data[s:e]

    def writers_of(self, lanes_):
        R = self.Dn.tocsr()[lanes_]
        return sorted(set(R.indices.tolist()))


class Ctx:
    def __init__(self, w, ef, dq, do):
        self.w, self.ef, self.dq, self.do = w, ef, dq, do
        self.r0 = 1.0 / math.sqrt(w.A / D + PM.EPS)
        # RMSNorm scale, any order: the 3 anchor squares (multiples of 2^46) dominate; an
        # addition of a small partial (<= R) to an anchor-scale partial errs by at most that
        # small operand, small+small additions by u*2R, anchor-scale+anchor-scale (<= 2 of
        # them) by half an ulp (<= 2^25 each): |fl(sum x^2) - sum x^2| <= 2R + 2^26 + 1800uR;
        # then /896, +eps, rsqrt, *x (<= 8u relative together); norm weight 2^20 exact.
        self.dN = (2 * R_MAX + 2.0 ** 26 + 1800 * U * R_MAX) / w.A / 2 + 8 * U
        self.ffn = {L: FFN(w, L) for L in range(0, 23)}
        self.dnr = {L: f.Dn.tocsr() for L, f in self.ffn.items()}

    def norm_iv(self, L, c, iv):
        s = self.ffn[L].n2[c] * self.r0
        lo, hi = iv[0] * s, iv[1] * s
        lo, hi = min(lo, hi), max(lo, hi)
        m = max(abs(lo), abs(hi)) * self.dN
        return lo - m, hi + m

    def lin_iv(self, L, cols, vals, env):
        lo = hi = mag = 0.0
        for c, v in zip(cols, vals):
            a, b = self.norm_iv(L, int(c), env[int(c)])
            lo += min(v * a, v * b)
            hi += max(v * a, v * b)
            mag += abs(v) * max(abs(a), abs(b))
        e = gamma(len(cols) + 1) * mag
        return lo - e, hi + e

    def unit_iv(self, L, u, env):
        """interval of silu(gate) * up for unit u given pre-norm lane intervals env"""
        f = self.ffn[L]
        g = self.lin_iv(L, *f.row(f.G, u), env)
        up = self.lin_iv(L, *f.row(f.Up, u), env)
        s = silu_iv(*g)
        p = imul(s, up)
        m = max(abs(p[0]), abs(p[1])) * U
        return (p[0] - m, p[1] + m), g


KNOWN_BANDS = ("ONE", "MSEL", "OPB", "CMP_STK", "AZB")
TRACKED_BANDS = ("MUL_EN", "ARITH_ROWS", "SHIFT_SMALL", "MUL_COL", "MUL_CARRY", "ARITH_BITS")


def classify(ctx):
    """per layer: writer units of tracked lanes -> 'path' (reads only known/tracked lanes)
    or 'foreign'.  Also asserts the operand lanes have no FFN writer."""
    tracked = sorted(set(sum((lanes(b) for b in TRACKED_BANDS), [])))
    known = set(sum((lanes(b) for b in KNOWN_BANDS), [])) | set(tracked)
    out = {}
    for L, f in ctx.ffn.items():
        for b in ("CMP_STK", "AZB", "OPB", "MSEL"):
            ws = f.writers_of(lanes(b))
            assert not ws or b == "MSEL" and L == 0, (L, b, ws[:5])
        path, foreign = [], []
        for u in f.writers_of(tracked):
            rd = set(f.row(f.G, u)[0].tolist()) | set(f.row(f.Up, u)[0].tolist())
            (path if rd <= known else foreign).append(u)
        if path or foreign:
            out[L] = (path, foreign)
    # attention writers of tracked lanes before L23: none (asserted)
    for L in range(23):
        i, v, (o, inn) = ctx.w.raw[f"model.layers.{L}.self_attn.o_proj.weight"]
        assert not (set((i // inn).tolist()) & set(tracked)), ("attn writes tracked", L)
    return tracked, out


def base_env(ctx, op, a_bits=None, b_bits=None):
    """lane intervals at the row; operand lanes: exact patterns if given, else [-1.5, 1.5]"""
    env = {}
    dflt = (0.0, 0.0)
    for c in range(D):
        env[c] = dflt
    env[0] = (1.0, 1.0)
    for k, c in enumerate(lanes("MSEL")):
        env[c] = (1 - ctx.dq, 1 + ctx.dq) if k == 5 else (-ctx.dq, ctx.dq)
    for k, c in enumerate(lanes("OPB")):
        env[c] = (1 - ctx.do, 1 + ctx.do) if k == op else (-ctx.do, ctx.do)
    for nm, bits in (("CMP_STK", a_bits), ("AZB", b_bits)):
        for k, c in enumerate(lanes(nm)):
            if bits is None or bits[k] is None:
                env[c] = (-1.5, 1.5)
            else:
                env[c] = (1.5, 1.5) if bits[k] else (-1.5, -1.5)
    return env


def apply_layer(ctx, L, units, env, tracked=None, order="any"):
    """add the contributions of the path `units` of layer L (all of the layer's path
    writers must be passed together) to the lanes they write.  The down-projection dot of
    lane d has nnz_d terms (path + foreign units; the foreign ones total <= EF, H_ISO).
    fp32 error of that dot:
      order='any': gamma_{nnz_d + 1} * (sum |t| + EF)   (any order, FMA or not)
      order='csr': sequential in increasing unit index (scipy/torch CSR, with or without
                   FMA): sum_k u (|P_k| + E_{k-1}) over the exact prefix sums P_k (interval)
                   + u sum |t| (product rounding) + nnz_d u EF.
    plus the residual add (u |result|)."""
    f = ctx.ffn[L]
    terms = {}
    for u in sorted(units):
        p, _ = ctx.unit_iv(L, u, env)
        for d, v in zip(*f.writes(u)):
            terms.setdefault(int(d), []).append((min(v * p[0], v * p[1]), max(v * p[0], v * p[1])))
    new = dict(env)
    Dr = ctx.dnr[L]
    for d, ts in terms.items():
        nnz = Dr.indptr[d + 1] - Dr.indptr[d]
        lo = sum(t[0] for t in ts)
        hi = sum(t[1] for t in ts)
        mag = sum(max(abs(t[0]), abs(t[1])) for t in ts)
        if order == "any":
            e = gamma(int(nnz) + 1) * (mag + ctx.ef)
        else:
            plo = phi = 0.0
            e = 0.0
            for t in ts:
                plo += t[0]
                phi += t[1]
                e += U * (max(abs(plo), abs(phi)) + ctx.ef + e)
            e += U * mag + int(nnz) * U * (max(abs(plo), abs(phi)) + 2 * ctx.ef) * 0 + \
                gamma(int(nnz) + 1) * ctx.ef
        r = U * (max(abs(env[d][0]), abs(env[d][1])) + max(abs(lo), abs(hi)) + e)
        new[d] = (env[d][0] + lo - e - r, env[d][1] + hi + e + r)
    return new


def widen(env, lanes_, ef):
    out = dict(env)
    for c in lanes_:
        out[c] = (env[c][0] - ef, env[c][1] + ef)
    return out


# ------------------------------------------------------------------ enables ----
def enables(ctx, op, tracked, cls, azb_hi_popcount=None, azb_lo=None):
    """layers 0..9 path units -> MUL_EN, ARITH_ROWS, SHIFT_SMALL intervals.  The operand
    lanes: CMP_STK free in [-1.5,1.5]; AZB bits 5..31 with popcount given (exhaustive
    classes) or free; AZB bits 0..4 = azb_lo (count) or free."""
    env = base_env(ctx, op)
    env = widen(env, tracked, ctx.ef)                     # foreign contributions (H_ISO)
    if azb_lo is not None:
        for k in range(5):
            env[lanes("AZB", k)] = (1.5, 1.5) if (azb_lo >> k) & 1 else (-1.5, -1.5)
    for L in range(0, 10):
        if L not in cls:
            continue
        path, _ = cls[L]
        if L == 9 and azb_hi_popcount is not None:
            env = shift_small_layer(ctx, env, path, azb_hi_popcount, tracked)
            continue
        env = apply_layer(ctx, L, path, env, tracked)
    return env


def shift_small_layer(ctx, env, path, pc, tracked):
    """L9: the SHIFT_SMALL units read AZB[5..31] with one common coefficient; with
    popcount pc of those bits the gate's AZB part is exactly c * 1.5 * (27 - 2 pc) *
    (-1)... evaluated by setting a canonical pattern with that popcount (exact by the
    asserted symmetry)."""
    f = ctx.ffn[9]
    hi_lanes = [lanes("AZB", k) for k in range(5, 32)]
    for u in path:
        cols, vals = f.row(f.G, u)
        cv = {int(c): v for c, v in zip(cols, vals)}
        co = [cv.get(c) for c in hi_lanes]
        assert all(x is not None for x in co) and len(set(co)) == 1, "AZB coefficients not symmetric"
    e2 = dict(env)
    for i, c in enumerate(hi_lanes):
        e2[c] = (1.5, 1.5) if i < pc else (-1.5, -1.5)
    out = apply_layer(ctx, 9, path, e2, tracked)
    for c in hi_lanes:                                     # restore the free box
        out[c] = env[c]
    return out


# --------------------------------------------------------------------- MUL ----
def mul_lemma(ctx, tracked, cls, log, p01_only=False):
    op = isa.MUL
    env = enables(ctx, op, tracked, cls)
    en = env[lanes("MUL_EN", 0)]
    log["MUL_EN"] = en
    log["ARITH_ROWS"] = [env[c] for c in lanes("ARITH_ROWS")]
    log["SHIFT_SMALL"] = env[lanes("SHIFT_SMALL", 0)]
    f = ctx.ffn[10]
    path10, _ = cls[10]
    colL = lanes("MUL_COL")
    prod = []
    other10 = []
    for u in path10:
        cols, vals = f.row(f.G, u)
        cs = set(int(c) for c in cols)
        st = [c for c in cs if c in lanes("CMP_STK")]
        az = [c for c in cs if c in lanes("AZB")]
        wr = [int(d) for d in f.writes(u)[0]]
        if len(st) == 1 and len(az) == 1 and lanes("MUL_EN", 0) in cs and len(cs) == 4:
            assert len(wr) == 1 and wr[0] in colL, ("product unit writes", wr)
            l, r = st[0] - lanes("CMP_STK", 0), az[0] - lanes("AZB", 0)
            assert wr[0] - colL[0] == (l + r) // 4, (l, r, wr)
            prod.append((u, l, r, wr[0]))
        else:
            other10.append(u)
    assert len(prod) == 528 and sorted((l, r) for _, l, r, _ in prod) == \
        sorted((l, r) for l in range(32) for r in range(32 - l)), "528 products"
    # P1: per unit, 4 cases (each unit reads only its two operand bits + MUL_EN)
    dev = np.zeros(8)
    mag = np.zeros(8)
    for u, l, r, d in prod:
        nominal_on = 2.0 ** ((l + r) % 4) / 128.0
        dv, mc = 0.0, 0.0
        v = float(f.writes(u)[1][0])
        for bl in (0, 1):
            for br in (0, 1):
                e = dict(env)
                e[lanes("CMP_STK", l)] = (1.5, 1.5) if bl else (-1.5, -1.5)
                e[lanes("AZB", r)] = (1.5, 1.5) if br else (-1.5, -1.5)
                p, _ = ctx.unit_iv(10, u, e)
                c = (min(v * p[0], v * p[1]), max(v * p[0], v * p[1]))
                want = nominal_on if (bl and br) else 0.0
                dv = max(dv, abs(c[0] - want), abs(c[1] - want))
                mc = max(mc, abs(c[0]), abs(c[1]))
        dev[(l + r) // 4] += dv
        mag[(l + r) // 4] += mc
    assert not other10, ("unexpected L10 path units", other10[:5])
    Dr = ctx.dnr[10]
    Dc = []
    for c in range(8):
        nnz = Dr.indptr[colL[c] + 1] - Dr.indptr[colL[c]]
        e = gamma(int(nnz) + 1) * (mag[c] + ctx.ef)          # any order, FMA or not
        Dc.append(dev[c] + e + U * (mag[c] + 2 * ctx.ef) + 2 * ctx.ef)   # + residual add, H_ISO
    log["P1_column_dev"] = Dc
    if p01_only:
        return max(Dc)
    # P2: columns, exhaustive over the column total T
    carryL = lanes("MUL_CARRY")
    bitsL = lanes("ARITH_BITS")
    smax = [sum((deg + 1) * 2 ** (deg % 4) for deg in range(4 * c, 4 * c + 4)) for c in range(8)]
    kmax, Dk = 0, 0.0
    beta = 0.0
    worst = {}
    for c in range(8):
        L = 11 + c
        path, _ = cls[L]
        f = ctx.ffn[L]
        colu = [u for u in path if colL[c] in set(int(x) for x in f.row(f.G, u)[0])]
        for u in colu:
            cols, vals = f.row(f.G, u)
            cv = {int(x): y for x, y in zip(cols, vals)}
            assert set(cv) <= {0, lanes("MUL_EN", 0), colL[c]} | ({carryL[c - 1]} if c else set())
            if c:
                assert cv[colL[c]] == cv[carryL[c - 1]], "column/carry weights differ"
            assert set(int(x) for x in f.row(f.Up, u)[0]) == {0}
        # n-range of the threshold units covers every reachable T
        tmax = smax[c] + kmax
        width = Dc[c] + (Dk if c else 0.0)
        res_bits, res_carry = [0.0] * 4, 0.0
        for T in range(0, tmax + 1):
            e = dict(env)
            # gate sees MUL_COL[c] + MUL_CARRY[c-1] with equal weights (asserted): put the
            # whole interval on MUL_COL, carry 0 (exact re-association of the same sum is
            # covered by the gate's gamma bound)
            e[colL[c]] = (T / 128.0 - width, T / 128.0 + width)
            if c:
                e[carryL[c - 1]] = (0.0, 0.0)
            for d in bitsL + carryL[c:c + 1]:
                e[d] = (-ctx.ef, ctx.ef)                     # before this layer: H_ISO only
            out = apply_layer(ctx, L, path, e, order=ctx.order)
            want = T % 16
            for bit in range(4):
                lo, hi = out[bitsL[4 * c + bit]]
                tgt = float((want >> bit) & 1)
                res_bits[bit] = max(res_bits[bit], abs(lo - tgt), abs(hi - tgt))
            lo, hi = out[carryL[c]]
            tgt = (T // 16) / 128.0
            res_carry = max(res_carry, abs(lo - tgt), abs(hi - tgt))
            # the other ARITH_BITS lanes (other columns' digits) must be unchanged here
            other = [d for d in bitsL if not 4 * c <= d - bitsL[0] < 4 * c + 4]
            offd = max(max(abs(out[d][0] - e[d][0]), abs(out[d][1] - e[d][1])) for d in other)
            res_bits.append(offd) if False else None
            worst.setdefault(c, {})["other_lanes_dev"] = max(
                worst.get(c, {}).get("other_lanes_dev", 0.0), offd)
        worst[c].update(tmax=tmax, input_width=width, bit_dev=max(res_bits),
                        carry_dev=res_carry, n_units=len(colu))
        beta = max(beta, max(res_bits) + 8 * worst[c]["other_lanes_dev"] + ctx.ef)
        Dk = res_carry + ctx.ef
        kmax = tmax // 16
    log["P2_columns"] = worst
    log["beta"] = beta
    return beta


# ------------------------------------------------------------------ shifts ----
def unit_terms(ctx, L, units, env):
    return {u: ctx.unit_iv(L, u, env)[0] for u in units}


def lane_sum(ctx, L, d, terms_d, base):
    """terms_d: list of (down value, p interval) for lane d; any-order bound"""
    Dr = ctx.dnr[L]
    nnz = Dr.indptr[d + 1] - Dr.indptr[d]
    lo = hi = mag = 0.0
    for v, p in terms_d:
        lo += min(v * p[0], v * p[1])
        hi += max(v * p[0], v * p[1])
        mag += abs(v) * max(abs(p[0]), abs(p[1]))
    e = gamma(int(nnz) + 1) * (mag + ctx.ef)
    r = U * (max(abs(base[0]), abs(base[1])) + max(abs(lo), abs(hi)) + e)
    return base[0] + lo - e - r, base[1] + hi + e + r


def shift_lemma(ctx, op, tracked, cls, log):
    """per-count decomposition.  For each count class (C = 0..31 via AZB[0..4] with
    AZB[5..31] = 0; C >= 32: every popcount class >= 1 of AZB[5..31]) all path units of
    L10..L18 are evaluated with every operand-STK lane free in [-1.5, 1.5] except the one
    source bit of the output bit under study, which takes both values."""
    bitsL = lanes("ARITH_BITS")
    small = {}
    for pc in range(28):
        e = enables(ctx, op, tracked, cls, azb_hi_popcount=pc)
        small[pc] = e[lanes("SHIFT_SMALL", 0)]
    log["SHIFT_SMALL_by_popcount"] = {k: v for k, v in small.items()}
    assert small[0][0] > 0.99 and all(v[1] < 0.01 for k, v in small.items() if k), small
    beta, cases = 0.0, 0
    f11 = ctx.ffn[11]
    path11 = cls[11][0]
    for count in list(range(32)) + ["large"]:
        if count == "large":
            env = enables(ctx, op, tracked, cls, azb_hi_popcount=1, azb_lo=None)
            env[lanes("SHIFT_SMALL", 0)] = (min(v[0] for k, v in small.items() if k),
                                            max(v[1] for k, v in small.items() if k))
            for k in range(5, 32):                         # AZB[5..31] free (any class >= 1)
                env[lanes("AZB", k)] = (-1.5, 1.5)
        else:
            env = enables(ctx, op, tracked, cls, azb_hi_popcount=0, azb_lo=count)
        # L10: MUL product units (MUL_EN ~ 0): must leave MUL_COL / ARITH_BITS ~ unchanged
        env = apply_layer(ctx, 10, cls[10][0], env)
        T = unit_terms(ctx, 11, path11, env)
        for b in range(32):
            if count == "large":
                src = 31 if op == isa.SHR else None
            else:
                src = (b - count) if op == isa.SHL else min(b + count, 31)
                if src is not None and src < 0:
                    src = None
            d = bitsL[b]
            writers = [(u, v) for u in path11 for dd, v in zip(*f11.writes(u)) if int(dd) == d]
            for x in ((0, 1) if src is not None else (0,)):
                e = dict(env)
                if src is not None:
                    e[lanes("CMP_STK", src)] = (1.5, 1.5) if x else (-1.5, -1.5)
                tl = []
                for u, v in writers:
                    cs = set(int(c) for c in f11.row(f11.Up, u)[0])
                    if src is not None and lanes("CMP_STK", src) in cs:
                        tl.append((v, ctx.unit_iv(11, u, e)[0]))     # re-evaluate with x
                    else:
                        tl.append((v, T[u]))
                lo, hi = lane_sum(ctx, 11, d, tl, env[d])
                beta = max(beta, abs(lo - x), abs(hi - x))
                cases += 1
        # layers 12..18: the MUL column units must leave ARITH_BITS ~ unchanged
        e2 = widen(env, bitsL, 1.0)
        for L in range(12, 19):
            out = apply_layer(ctx, L, cls[L][0], e2)
            dev = max(max(abs(out[d][0] - e2[d][0]), abs(out[d][1] - e2[d][1])) for d in bitsL)
            log["mul_units_off_dev_max"] = max(log.get("mul_units_off_dev_max", 0.0), dev)
            e2 = out
    log["cases"] = cases
    beta = beta + 7 * log["mul_units_off_dev_max"] + ctx.ef
    log["beta"] = beta
    return beta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", required=True, choices=["mul", "shl", "shr"])
    ap.add_argument("--ef", type=float, default=1e-4)
    ap.add_argument("--dq", type=float, default=2e-5)
    ap.add_argument("--do", type=float, default=1e-6)
    ap.add_argument("--order", default="any", choices=["any", "csr"])
    ap.add_argument("--p01", action="store_true", help="MUL: pieces P0/P1 only")
    a = ap.parse_args()
    w = W()
    assert PM.SHA == V2_SHA
    ctx = Ctx(w, a.ef, a.dq, a.do)
    ctx.order = a.order
    tracked, cls = classify(ctx)
    log = dict(op=a.op, ef=a.ef, dq=a.dq, do=a.do,
               layers={L: dict(path=len(p), foreign=len(fo)) for L, (p, fo) in cls.items()})
    if a.op == "mul":
        beta = mul_lemma(ctx, tracked, cls, log, p01_only=a.p01)
    else:
        beta = shift_lemma(ctx, isa.SHL if a.op == "shl" else isa.SHR, tracked, cls, log)
    RES.mkdir(exist_ok=True)
    (RES / f"arith_{a.op}.json").write_text(json.dumps(log, indent=1, default=str))
    print(json.dumps(log, default=str)[:3000])
    foreign = {L: v["foreign"] for L, v in log["layers"].items() if v["foreign"]}
    hyp = ("any fp32 summation order with or without FMA, under H_Q(%g), OPB one-hot +-%g, "
           "exact operand bit patterns at the AX-marker row (selector lemma), N, and H_ISO(%g) "
           "for the foreign writer units per layer %s" % (a.dq, a.do, a.ef, foreign))
    if a.op == "mul" and a.p01:
        ok = max(log["P1_column_dev"]) < 0.25 / 128
        msg = ("MUL pieces P0/P1 on v2 8306321d: MUL_EN in %s, SHIFT_SMALL in %s at the AX-marker "
               "row of a MUL step; after L10, |MUL_COL[c] - S_c(a,b)/128| <= %s (c = 0..7) for ALL "
               "2^64 operand pairs (528 bit-product units x 4 cases each, units independent), %s" % (
                   ["%.6g" % x for x in log["MUL_EN"]], ["%.3g" % x for x in log["SHIFT_SMALL"]],
                   ["%.3g" % x for x in log["P1_column_dev"]], hyp))
    else:
        ok = beta < 0.03
        msg = ("%s datapath on v2 8306321d: ARITH_BITS[0..31] at the L23 input of the AX-marker "
               "row = bits of the %s result within beta=%.3g for ALL 32-bit operands (pieces "
               "exhausted: %s), %s" % (
                   a.op.upper(), a.op.upper(), beta,
                   "528 products x 4 cases, every column total T" if a.op == "mul" else
                   "32 counts + the count>=32 class (28 popcount classes) x 32 bits x source bit",
                   hyp))
    if ok:
        print("PROOF_RESULT: PROVEN " + msg)
        sys.exit(0)
    print("PROOF_RESULT: INCONCLUSIVE bound did not close (beta=%.3g): %s" % (beta, msg))
    sys.exit(1)


if __name__ == "__main__":
    main()
