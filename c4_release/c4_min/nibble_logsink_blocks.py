"""§653 LOG-SINK division as NEURAL BLOCKS — the shallow divide (~14 blocks) that
replaces the 262-block base-16 recurrent long division.

In-model wiring of ``nibble_logsink_div`` (Python reference verified 56,514/56,514
byte-exact vs //,%).  ``a // b`` / ``a % b`` for the full 32-bit range as a stack of
SwiGLU FFN blocks + ONE dedicated attention head (the softmax1 sink → ``1/b``):

  1. **bm1**       (FFN) ``(b-1)`` nibbles ``d_j`` (closed-form borrow) + the
                   divisor-zero flag ``BZ``.
  2. **log-query** (FFN) sink QUERY lanes ``LOGQ_j = j·log16 + log(d_j)`` (a 16-way
                   log lookup, ``d_j==0 → NEG``) + the query self flag.
  3. **recip-attn**(ATTN) softmax1 sink over 8 PRE-SEEDED reserved-KV log-key rows:
                   the sink weight is ``1/(1+Σ_j 16^j·d_j) = 1/b`` — the log-key rows
                   are seeded at INIT (position-independent), so a leading DIV works.
  4. **newton**    (FFN) one Newton step ``r ← r·(2 − b·r)`` lifts the ~5e-7 sink
                   reciprocal (the residual RoPE phase) to fp64-exact.
  5. **qf**        (FFN) ``QF = a·r`` (the quotient-scale scalar, carried at K_DIV).
  6. **q-scalar**  (FFN) ``QSC = ⌊QF⌋`` and the quotient nibbles ``Q_c``.
  7. **qb**        (FFN×few) ``QB = q·b`` via the schoolbook nibble product +
                   carry-normalise + recombine to a scalar (bounded, ``< 2^34``).
  8. **rem**       (FFN) ``REM = a − QB`` (scalar), ``[REM<0]`` (q too big),
                   ``[REM≥b]`` (q too small).
  9. **correct**   (FFN) ``QSC ± 1`` ; ``REM ± b`` — a single ±1 step (Newton makes
                   ``q0`` within ±1 of the true quotient).
 10. **finalize**  (FFN) decompose corrected ``QSC`` → DIV_RES, ``REM`` → MOD_RES
                   (nibbles the AX mux copies out); ``b==0 → 0`` (ISA_SPEC 4.2).

fp64: the reciprocal (softmax1 precision) and the correction ``q·b`` compare
(``q·b < 2^34`` after Newton — beyond fp32's 2^24) both need doubles, so the div
blocks (and the model that runs them) are fp64.  The quotient-scale scalars (``QF``,
``QSC``, ``QB``, ``REM``) live on a band whose containing blocks use a LARGER RMSNorm
compensator ``K_DIV`` so RMSNorm stays ≈ identity for a value up to 2^34
(``1−r_norm ~ v²/2K_DIV² < 1e-10`` at K_DIV=1e15).
"""
from __future__ import annotations

import math
import os
from typing import Dict, List, Tuple

import torch

from . import isa
from .nibble_vm import S, RELU_S, SILU_S, SILU_HALF

# ------------------------------------------------------------------ constants
NEG = -80.0            # log(d_j==0) sink mask (e^NEG ~ 0 under softmax)
BIG = 200.0            # query self / non-log-key penalty
LOG16 = math.log(16.0)
# RMSNorm compensator K for the whole div_logsink model.  Two constraints:
#   (a) the quotient-scale scalars (qf, q·b up to ~2^34 = 1.7e10) must be preserved to
#       < 0.5 for the floor -> 1-r < 0.5/1.7e10 -> K > ~2e15;
#   (b) the SET-semantics (``-old + new``) every nibble op uses is EXACT only when
#       RMSNorm r == 1; a residual 1-r leaks ``value·(1-r)`` into each SET, and the
#       schoolbook q·b multiplies a nibble error by up to 2^32, so the div nibbles must
#       be preserved to ~1e-16 -> 1-r < 1e-16 for values up to 2^34 -> K > ~1.2e18.
# 1e18 satisfies both (fp64 has the range; the softmax reciprocal is scale-invariant).
K_DIV = 1.0e18

_ONE = None            # layout ONE lane, set by the builders


def mul_direct() -> bool:
    """DIRECT §593 MUL toggle (``C4_MUL_DIRECT``, DEFAULT ON in the fp64 log-sink
    build).  ON  -> the whole-value radix-16 direct product (8 SiLU multiplies with
    the CLEAN operand-A nibbles on the SiLU side + a per-nibble ``(16^i·b) mod 2^32``
    LINEAR-FORM gate, accumulated to one fp64 scalar, then MSB-decomposed into the 8
    MUL_RES nibbles) — the §593 form the fp64-whole ``MulCell`` uses, replacing the
    nibble SCHOOLBOOK (36 products + split + Kogge-Stone carry resolve).  OFF
    (``C4_MUL_DIRECT=0``) -> the schoolbook ``compile_mul_blocks`` (byte-identical to
    the pre-port build).  Only consulted on the log-sink (fp64) path — the fp32
    golden build never routes through here.

    FULL-32-BIT (``C4_FULL32_K=1``, the #fits05b-full32 path): the direct §593 MUL
    materialises a WHOLE-VALUE scalar accumulator ``MUL_ACC`` (Σ A_i·(16^i·b) up to
    ~15·2^32 ≈ 2^36) which OVERFLOWS the RMSNorm compensator envelope (byte-exact
    only for products < 2^16); the nibble SCHOOLBOOK keeps every column sum < ~1920
    (fp-exact) so it is byte-exact for ALL 32-bit products.  So on the full-32-bit
    path the DEFAULT flips to the schoolbook (``C4_MUL_DIRECT`` unset -> 0); set
    ``C4_MUL_DIRECT=1`` explicitly to force the leaner-but-narrow direct MUL back.
    Full-32-bit DEFAULTS ON, so the schoolbook is the default MUL; ``C4_FULL32_K=0``
    restores the narrow direct §593 MUL of the golden build."""
    if os.environ.get("C4_FULL32_K", "1") == "1":
        return os.environ.get("C4_MUL_DIRECT", "0") == "1"   # schoolbook (full-32) default
    return os.environ.get("C4_MUL_DIRECT", "1") != "0"


# ==========================================================================
# fp64 SwiGLU unit emitters (weights float64 so log-lookup coefficients keep
# full precision — a float32 log(v)/RELU_S loses ~1e-7 which the reciprocal
# AMPLIFIES ~quotient-fold).
# ==========================================================================
def _empty64(dim: int, n: int) -> Dict[str, torch.Tensor]:
    return {
        "W_up": torch.zeros(n, dim, dtype=torch.float64),
        "b_up": torch.zeros(n, dtype=torch.float64),
        "W_gate": torch.zeros(n, dim, dtype=torch.float64),
        "b_gate": torch.zeros(n, dtype=torch.float64),
        "W_down": torch.zeros(dim, n, dtype=torch.float64),
        "b_down": torch.zeros(dim, dtype=torch.float64),
    }


def _truncate(spec, u, dim):
    u = max(1, u)
    return {
        "W_up": spec["W_up"][:u].contiguous(), "b_up": spec["b_up"][:u].contiguous(),
        "W_gate": spec["W_gate"][:u].contiguous(), "b_gate": spec["b_gate"][:u].contiguous(),
        "W_down": spec["W_down"][:, :u].contiguous(), "b_down": spec["b_down"].contiguous(),
    }


def _grow(spec, u):
    """Ensure the spec's hidden dim covers unit ``u`` (double when exhausted); lets
    the block builders over-shoot their unit estimate without an IndexError."""
    n = spec["W_up"].shape[0]
    if u < n:
        return
    dim = spec["W_up"].shape[1]
    add = max(n, u - n + 1)
    z = lambda r, c: torch.zeros(r, c, dtype=torch.float64)
    spec["W_up"] = torch.cat([spec["W_up"], z(add, dim)], 0)
    spec["b_up"] = torch.cat([spec["b_up"], torch.zeros(add, dtype=torch.float64)], 0)
    spec["W_gate"] = torch.cat([spec["W_gate"], z(add, dim)], 0)
    spec["b_gate"] = torch.cat([spec["b_gate"], torch.zeros(add, dtype=torch.float64)], 0)
    spec["W_down"] = torch.cat([spec["W_down"], z(dim, add)], 1)


def _ident(spec, u, gate_terms, gate_const, dst, scale):
    _grow(spec, u)
    spec["W_up"][u, _ONE] = S
    for band, coeff in gate_terms.items():
        spec["W_gate"][u, band] += coeff
    spec["b_gate"][u] += gate_const
    spec["W_down"][dst, u] += scale / SILU_S
    return u + 1


def _relu(spec, u, terms, const, dst, scale):
    _grow(spec, u)
    for band, coeff in terms.items():
        spec["W_up"][u, band] += RELU_S * coeff
    spec["b_up"][u] += RELU_S * const
    spec["W_gate"][u, _ONE] = 1.0
    spec["W_down"][dst, u] += scale / RELU_S
    return u + 1


def _clear(spec, u, band):
    return _ident(spec, u, {band: 1.0}, 0.0, band, -1.0)


_RAMP_W = 0.25


def _step_ge(spec, u, terms, const, thr, dst, scale):
    """dst += scale * [ (terms·x + const) >= thr ]  (sharp ramp at thr-0.5)."""
    c = thr - 0.5
    w = _RAMP_W
    u = _relu(spec, u, terms, const - (c - w), dst, scale / w)
    u = _relu(spec, u, terms, const - c, dst, -scale / w)
    return u


def _floor_div_pow(spec, u, terms, const, m, kmax, dst, scale):
    """dst += scale * floor(form/m) = scale * sum_{k=1..kmax}[form >= k*m]."""
    for k in range(1, kmax + 1):
        u = _step_ge(spec, u, terms, const, k * m, dst, scale)
    return u


_SHARP_W = 0.02          # steep ramp half-width (for rounding a fractional scalar)

# Snap passes per stage of the FRACTIONAL-input decompose (``ls-q`` / ``ls-r``:
# the running rem is floor(QF − 0.5), whose fractional part can sit at a ramp
# CENTRE — the W-FITS FORK class).  When frac(QF) ≈ 0.9898 (any integer part;
# the c=0 round extracts at k−0.5 for EVERY n_0, and the c ≥ 1 floor extracts
# when the low c nibbles of the integer part are all 0xF), a stage-c extract
# ramp at its boundary threshold is exactly mid-transition and the extract
# emits a FRACTIONAL nibble (g(centre) = 0.5).  One snap pass does NOT
# converge it (the snap map is repelling at t* ≈ 0.4898: 0.5 → 0.982 → 1.0),
# and the fractional nibble is amplified by ``ls-qb`` as 16^c·b/2 — defeating
# the ±1 corrector (W-FITS L10/L11/W: 4/524,288 random pairs wrong, 9/13
# witnesses divergent; e.g. 30381/1900 → (16,528) want (15,1881); the worst
# witness 3989828/10^6 converged only at pass 4).  Each additional snap pass
# shrinks the surviving (non-converged) frac(QF) window ≈ 60×; MEASURED on the
# real block chain over the exhaustive k/b pair grid: 1.6e-3..4.5e-3 at 1 pass
# → 1.29e-6 (3) → 1.86e-8 (4) → 3.19e-10 (5, still 2 failing k-points at
# b = 3134018729, i.e. right at the 1/b ≈ 3.2e-10 grid quantum) → 0 hits at
# EVERY tested (b, N) at 6 (window ~5e-12, ≈ 46× below the finest reachable
# frac(a/b) grid quantum 1/b = 2.3e-10 at b → 2^32).  6 passes it is.
# The INTEGER-domain result decomposes (``ls-d`` / ``ls-m`` / ``clean=True``,
# offset 0) keep ONE pass: their input is an integer ± ≤ 1e-3, never inside a
# ramp span (L5's margin ≥ 0.486).
DECOMPOSE_SNAP_PASSES = 6


def _step_ge_sharp(spec, u, terms, thr, dst, scale):
    """dst += scale * [ (terms·x) >= thr ] with a STEEP ramp (transition width
    ``_SHARP_W``) centred just below ``thr``.  For rounding a fractional scalar at a
    half-integer ``thr``: a generic fractional value is >> ``_SHARP_W`` away from a
    half-integer, so the output is a CLEAN 0/1."""
    w = _SHARP_W
    u = _relu(spec, u, terms, -(thr - w), dst, scale / w)
    u = _relu(spec, u, terms, -thr, dst, -scale / w)
    return u


def _step_ge_mid(spec, u, terms, center, dst, scale):
    """dst += scale * [ (terms·x) >= center ] with a SHARP ramp (width ``_SHARP_W``)
    centred exactly at ``center`` (a bucket midpoint).  The running rem's integer part
    is a multiple of 16^c plus a sub-bucket value; ``center`` sits half a bucket below
    the boundary, so a rem in the higher bucket is >> center and one in the lower is
    << center — the fractional part cannot flip the result."""
    w = _SHARP_W
    u = _relu(spec, u, terms, -(center - w), dst, scale / w)
    u = _relu(spec, u, terms, -center, dst, -scale / w)
    return u


# ===========================================================================
# The ±1 FLAG ramp — EXACT UNDER ANY ACCUMULATION ORDER (the W-FITS L12 fix).
#
# ``REM_NEG`` / ``REM_GEB`` are formed by cancelling two ~200·rem-scale relu
# terms.  The generic ``_step_ge`` ramp (w = 0.25) gives them down weights
# ±scale/(w·RELU_S) = ±fl(0.02) = ±1/50 — NOT dyadic — so each product
# ``hidden·W_down`` must be individually rounded for the two large
# silu-identity terms to cancel: with round-after-multiply each product is
# EXACTLY the integer 4·rem+3 / 4·rem+2 (fl(0.02) = 0.02(1+d), |d| = 2^-55.4,
# inside the half-ulp for every |rem| < 2^33) and the flag is a clean 0/1 —
# the B=1 GEMV path every deployed driver uses.  A BATCHED/FUSED GEMM (torch
# fp64 at B > 1 over the full-width residual) accumulates the products with
# fused multiply-adds: the cancellation then happens INSIDE the fused op and
# the low bits (4·rem+3)·d survive as flag dust |dust| ≈ |rem|·4·2^-55.4 —
# measured 3.2e-7 at rem ≈ 2^31 (W-FITS L12: 56/57 random large-b pairs wrong
# at B=57, |REM2 − r| up to 1316, because ``ls-correct`` multiplies the dust
# by b ≤ 2^32).
#
# The fix: give the two ramp units INTEGER biases and DYADIC down weights —
#   unit 1: up = 200·form + 132   (= 200·(form + 0.5 + _FLAG_W); 200·_FLAG_W = 32)
#   unit 2: up = 200·form + 100   (= 200·(form + 0.5))
#   W_down  = ±2^-5              (= 1/(200·_FLAG_W) = 1/32, exactly dyadic)
# so silu(up) is the exact identity (up ≥ 100 > 37 whenever the ramp reads 1;
# the far-tail leak below the span is |silu(−68)|/32 ≈ 1e-29), every product
# ``hidden·W_down`` is exact (dyadic × integer, < 2^53), and every partial sum
# is an integer multiple of 2^-5 below 2^53 — the flag is bit-exact 0/1 under
# ANY summation order, fused or not.  The threshold span [−0.66, −0.5] keeps
# the semantics of the w = 0.25 ramp it replaces ([−0.75, −0.5]) for every
# reachable input: the form (a − q·b, a − q·b − b) is an integer ± ≤ ~1e-3 of
# nibble/QB dust, never inside the span.
# ===========================================================================
_FLAG_W = 0.16             # 200·_FLAG_W rounds to exactly 32 (asserted below)
_FLAG_STEP = 32.0          # == RELU_S * _FLAG_W, exact integer by construction
_FLAG_DOWN = 0.03125       # == 1 / (RELU_S * _FLAG_W) = 2^-5, exact dyadic
assert _FLAG_STEP == RELU_S * _FLAG_W and _FLAG_DOWN * _FLAG_STEP == 1.0


def _step_ge_flag(spec, u, terms, dst, scale):
    """dst += scale * [ (terms·x) >= 0 ] — the ±1 flag ramp with INTEGER biases
    and DYADIC down weights, bit-exact under ANY accumulation order (see the
    block comment above).  Threshold span [-0.66, -0.5]."""
    for bias, wdn in ((RELU_S * 0.5 + _FLAG_STEP, scale * _FLAG_DOWN),
                      (RELU_S * 0.5, -scale * _FLAG_DOWN)):
        _grow(spec, u)
        for band, coeff in terms.items():
            spec["W_up"][u, band] += RELU_S * coeff
        spec["b_up"][u] += bias
        spec["W_gate"][u, _ONE] = 1.0
        spec["W_down"][dst, u] += wdn
        u += 1
    return u


def _mul_gate(spec, u, a_band, b_band, dst, scale):
    """dst += scale * (A * B), A a byte multiplicand.  6-weight SiLU multiply."""
    _grow(spec, u + 1)
    spec["W_up"][u, a_band] += S
    spec["W_gate"][u, b_band] += 1.0
    spec["W_down"][dst, u] += scale / S
    u += 1
    spec["W_up"][u, a_band] += -S
    spec["W_gate"][u, b_band] += 1.0
    spec["W_down"][dst, u] += scale / S
    u += 1
    return u


def _nibble_carry_round(spec, u, src, dst, n):
    """One base-16 carry-normalise round on n columns kept < 256."""
    for c in range(n):
        u = _clear(spec, u, dst + c)
        u = _ident(spec, u, {src + c: 1.0}, 0.0, dst + c, 1.0)
        u = _floor_div_pow(spec, u, {src + c: 1.0}, 0.0, 16, 15, dst + c, -16.0)
        if c > 0:
            u = _floor_div_pow(spec, u, {src + c - 1: 1.0}, 0.0, 16, 15, dst + c, 1.0)
    return u


# ==========================================================================
# Scratch layout (attaches onto L, past the ALU32 bands).
# ==========================================================================
class LogSinkBands:
    def __init__(self, L, div_res=None, mod_res=None, mul_res=None):
        # If the model already has DIV_RES/MOD_RES result bands (the nibble_alu32
        # scratch the ax-mux reads), WRITE the log-sink quotient/remainder there so
        # the existing opcode-gated ax-mux picks them up unchanged.  Otherwise allocate
        # private result bands (the standalone-test path).
        self._shared_res = div_res is not None
        self.BM1 = L._band("LS_BM1", 8)            # nibbles of (b-1)
        self.BZ = L._scalar("LS_BZ")               # [b == 0]
        self.LOGQ = L._band("LS_LOGQ", 8)          # sink query LOGQ_j
        self.LOGKEY = L._band("LS_LOGKEY", 8)      # 8 reserved log-key row inds
        self.IS_RECIPQ = L._scalar("LS_IS_RECIPQ")  # query self flag (sink penalty)
        self.IS_SINK = L._scalar("LS_IS_SINK")     # the sink row flag (value 1)
        self.IS_RECIP_ROW = L._scalar("LS_IS_RECIP_ROW")  # 1 on log-key + sink rows
        self.IS_RECIP_Q = L._scalar("LS_IS_RECIP_Q")      # 1 on the recip QUERY row
        self.RECIP = L._scalar("LS_RECIP")         # sink weight ~= 1/b
        self.RECIP2 = L._scalar("LS_RECIP2")       # Newton-refined 1/b (fp64-exact)
        self.QF = L._scalar("LS_QF")               # a*RECIP2 (quotient est, ~2^32)
        self.QSC = L._scalar("LS_QSC")             # floor(QF) scalar quotient
        self.Q = L._band("LS_Q", 8)                # quotient nibbles
        self.QB_PP = L._band("LS_QB_PP", 45)       # raw nibble products q_i*b_j
        self.QB_COL = L._band("LS_QB_COL", 9)      # 9 nibble columns of q*b
        self.QB_C1 = L._band("LS_QB_C1", 9)        # carry double-buffer
        self.QB = L._scalar("LS_QB")               # q*b recombined scalar (<2^34)
        self.REM = L._scalar("LS_REM")             # a - q*b (scalar; may be <0)
        self.REM_NEG = L._scalar("LS_REM_NEG")     # [rem < 0]  (q too big)
        self.REM_GEB = L._scalar("LS_REM_GEB")     # [rem >= b] (q too small)
        self.QSC2 = L._scalar("LS_QSC2")           # corrected quotient scalar
        self.REM2 = L._scalar("LS_REM2")           # corrected remainder scalar
        self.QREM = L._scalar("LS_QREM")           # running-rem for the Q decompose
        self.DREM = L._scalar("LS_DREM")           # running-rem for DIV_RES decompose
        self.MREM = L._scalar("LS_MREM")           # running-rem for MOD_RES decompose
        # result nibble bands: reuse the ALU32 ones (ax-mux reads them) if given.
        self.DIV_RES = div_res if div_res is not None else L._band("LS_DIV_RES", 8)
        self.MOD_RES = mod_res if mod_res is not None else L._band("LS_MOD_RES", 8)
        # DIRECT §593 MUL scratch (C4_MUL_DIRECT): MUL_ACC accumulates the whole-value
        # low-32 product Σ_i A_i·((16^i·b) mod 2^32) as one fp64 SCALAR (< 2^40, exact),
        # and MULREM is the running-rem the MSB-decompose reduces into MUL_RES nibbles.
        # 2 scalars — negligible dim.  MUL_RES reuses the ALU32 band the ax-mux reads.
        self.MUL_ACC = L._scalar("LS_MUL_ACC")     # whole-value low-32 product scalar
        self.MULREM = L._scalar("LS_MULREM")       # running-rem for the MUL_RES decompose
        # HALF-WORD (16-bit chunk) §593 MUL scratch (C4_MUL_HALFWORD, task-wholeval):
        # the four 16-bit halves + the mid accumulator (all kept < 2^33 for the RMS envelope).
        self.MUL_AL = L._scalar("LS_MUL_AL")       # a low 16 bits
        self.MUL_AH = L._scalar("LS_MUL_AH")       # a high 16 bits
        self.MUL_BL = L._scalar("LS_MUL_BL")       # b low 16 bits
        self.MUL_BH = L._scalar("LS_MUL_BH")       # b high 16 bits
        self.MULMID = L._scalar("LS_MULMID")       # p_lh + p_hl (< 2^33)
        self.MUL_RES = mul_res if mul_res is not None else L._band("LS_MUL_RES", 8)


def extend_layout_for_logsink(L, div_res=None, mod_res=None, mul_res=None):
    if getattr(L, "LOGSINK", None) is not None:
        return L.LOGSINK
    L.LOGSINK = LogSinkBands(L, div_res=div_res, mod_res=mod_res, mul_res=mul_res)
    while L._off % L.n_heads != 0:
        L._scalar(f"_lspad{L._off}")
    L.D = L._off
    return L.LOGSINK


# ==========================================================================
# 1. bm1 : (b-1) nibbles + divisor-zero flag.  b lives in the AX nibble band.
#    Closed-form borrow (all reads are of the block INPUT, so single block):
#      borrow_in_j  = [b_0..b_{j-1} all zero]  (=[sum of lower nibbles == 0])
#      borrow_out_j = [b_0..b_j   all zero]
#      d_j = b_j - borrow_in_j + 16*borrow_out_j    (in [0,15])
# ==========================================================================
def compile_bm1(L, dim) -> Dict[str, torch.Tensor]:
    global _ONE
    _ONE = L.ONE
    a = L.LOGSINK
    spec = _empty64(dim, 8 * 8 + 8)
    u = 0
    for j in range(8):
        dst = a.BM1 + j
        u = _clear(spec, u, dst)
        u = _ident(spec, u, {L.AX + j: 1.0}, 0.0, dst, 1.0)                 # + b_j
        # borrow_in_j = [b_0..b_{j-1} all zero].  For j==0 there are no lower nibbles,
        # so borrow_in_0 = 1 UNCONDITIONALLY (the -1 of b-1 always hits nibble 0).
        lower = {L.AX + k: 1.0 for k in range(j)}                          # sum lower
        if lower:
            u = _ident(spec, u, {L.ONE: 1.0}, 0.0, dst, -1.0)             # -1 (borrow_in)
            u = _step_ge(spec, u, lower, 0.0, 1, dst, 1.0)                 # +[sum_lower>=1]
        else:
            u = _ident(spec, u, {L.ONE: 1.0}, 0.0, dst, -1.0)             # -1 (borrow_in_0=1)
        lower_j = {L.AX + k: 1.0 for k in range(j + 1)}                    # incl b_j
        # borrow_out_j = [b_0..b_j all zero] = 1 - [sum_{0..j} >= 1]
        u = _ident(spec, u, {L.ONE: 1.0}, 0.0, dst, 16.0)                  # +16*borrow_out
        u = _step_ge(spec, u, lower_j, 0.0, 1, dst, -16.0)                # -16*[sum>=1]
    # BZ = [b == 0] = 1 - [sum(b nibbles) >= 1]
    u = _clear(spec, u, a.BZ)
    u = _ident(spec, u, {L.ONE: 1.0}, 0.0, a.BZ, 1.0)
    u = _step_ge(spec, u, {L.AX + c: 1.0 for c in range(8)}, 0.0, 1, a.BZ, -1.0)
    return _truncate(spec, u, dim)


# ==========================================================================
# 2. log-query : the sink QUERY lanes LOGQ_j = j*log16 + log(d_j), d_j==0 -> NEG.
#    16-way log lookup: LOGQ_j = (NEG + j*log16) + sum_{v=1..15}(log v - prev)*[d_j>=v].
#    Plus the query self flag IS_RECIPQ (the sink head penalises the query row).
# ==========================================================================
def compile_log_query(L, dim) -> Dict[str, torch.Tensor]:
    global _ONE
    _ONE = L.ONE
    a = L.LOGSINK
    spec = _empty64(dim, 8 * (1 + 15 * 2) + 2)
    u = 0
    for j in range(8):
        dst = a.LOGQ + j
        u = _ident(spec, u, {L.ONE: 1.0}, 0.0, dst, NEG + j * LOG16)
        prev = NEG
        for v in range(1, 16):
            lv = math.log(v)
            u = _step_ge(spec, u, {a.BM1 + j: 1.0}, 0.0, v, dst, lv - prev)
            prev = lv
    u = _clear(spec, u, a.IS_RECIPQ)
    u = _ident(spec, u, {L.ONE: 1.0}, 0.0, a.IS_RECIPQ, 1.0)
    return _truncate(spec, u, dim)


# ==========================================================================
# 4. newton : RECIP2 = RECIP*(2 - b*RECIP) = 2*RECIP - RECIP*(b*RECIP).
#    b reconstructed from its 8 AX nibbles (linear form, up to 2^32 in the GATE).
#    BR = b*RECIP ~ 1 (bounded).  All silu-identity multiplies (RECIP, BR >= 0).
# ==========================================================================
def compile_newton_br(L, dim, seed) -> Dict[str, torch.Tensor]:
    """Compute BR = b*seed into the a.QB scratch (does NOT touch the reciprocals).
    ``b`` (LARGE integer) on ``up`` -> silu(S*b)/SILU_S = b exact (b>=1; b==0 -> 0,
    handled by BZ); ``seed`` on the ``gate``."""
    global _ONE
    _ONE = L.ONE
    a = L.LOGSINK
    b_up = {L.AX + c: float(S * 16 ** c) for c in range(8)}
    spec = _empty64(dim, 2)
    u = 0
    u = _clear(spec, u, a.QB)
    for band, coeff in b_up.items():
        spec["W_up"][u, band] += coeff
    spec["W_gate"][u, seed] += 1.0
    spec["W_down"][a.QB, u] += 1.0 / SILU_S
    u += 1
    return _truncate(spec, u, dim)


def compile_newton_step(L, dim, seed, dst) -> Dict[str, torch.Tensor]:
    """Newton refine: dst = seed*(2 - BR) = 2*seed - seed*BR  (BR = b*seed ~ 1 in the
    a.QB scratch, from ``compile_newton_br``).  All reads are of the block INPUT, so
    seed/BR are the pre-refinement values.  BR (>=~0.5) on ``up``, seed on ``gate``."""
    global _ONE
    _ONE = L.ONE
    a = L.LOGSINK
    spec = _empty64(dim, 4)
    u = 0
    u = _clear(spec, u, dst)
    u = _ident(spec, u, {seed: 1.0}, 0.0, dst, 2.0)               # 2*seed
    spec["W_up"][u, a.QB] = S                                     # up = S*BR
    spec["W_gate"][u, seed] += 1.0                               # gate = seed
    spec["W_down"][dst, u] += -1.0 / SILU_S                       # - seed*BR
    u += 1
    return _truncate(spec, u, dim)


def compile_newton(L, dim) -> Dict[str, torch.Tensor]:
    """(legacy 2-block Newton, kept for the standalone test path.)  RECIP2 = 2*RECIP
    and BR = b*RECIP into a.QB."""
    global _ONE
    _ONE = L.ONE
    a = L.LOGSINK
    b_up = {L.AX + c: float(S * 16 ** c) for c in range(8)}
    spec = _empty64(dim, 4)
    u = 0
    u = _clear(spec, u, a.RECIP2)
    u = _ident(spec, u, {a.RECIP: 1.0}, 0.0, a.RECIP2, 2.0)
    u = _clear(spec, u, a.QB)
    for band, coeff in b_up.items():
        spec["W_up"][u, band] += coeff
    spec["W_gate"][u, a.RECIP] += 1.0
    spec["W_down"][a.QB, u] += 1.0 / SILU_S
    u += 1
    return _truncate(spec, u, dim)


def compile_newton2(L, dim) -> Dict[str, torch.Tensor]:
    """(legacy) RECIP2 -= RECIP*BR."""
    global _ONE
    _ONE = L.ONE
    a = L.LOGSINK
    spec = _empty64(dim, 4)
    u = 0
    spec["W_up"][u, a.QB] = S
    spec["W_gate"][u, a.RECIP] += 1.0
    spec["W_down"][a.RECIP2, u] += -1.0 / SILU_S       # -RECIP*BR
    u += 1
    u = _clear(spec, u, a.QB)                           # clear the scratch
    return _truncate(spec, u, dim)


# ==========================================================================
# 5. qf : QF = a*RECIP2  (a on the ``up`` side, RECIP2 on the gate; a==0 -> QF=0).
#    Runs at K_DIV.
# ==========================================================================
def compile_qf(L, dim) -> Dict[str, torch.Tensor]:
    global _ONE
    _ONE = L.ONE
    a = L.LOGSINK
    a_up = {L.STACK0 + c: float(S * 16 ** c) for c in range(8)}   # up = S*a_form
    spec = _empty64(dim, 2)
    u = 0
    u = _clear(spec, u, a.QF)
    for band, coeff in a_up.items():
        spec["W_up"][u, band] += coeff
    spec["W_gate"][u, a.RECIP2] += 1.0
    spec["W_down"][a.QF, u] += 1.0 / SILU_S
    u += 1
    return _truncate(spec, u, dim)


# ==========================================================================
# 6. q-decompose : the quotient nibbles Q_c from the QF scalar, MSB-first with a
#    RUNNING REMAINDER (each block extracts nibble c = floor(rem/16^c) with kmax=15
#    — bounded — then subtracts it out; the running scalar rem stays < 16^(c+1)).
#    One block per nibble (8), each reading the running-rem scalar (input) and
#    writing nib_c + the reduced rem.  QF may sit a hair below the exact integer
#    for an exact division, so the first block subtracts 0.5 (the ±1 correction
#    fixes any slip).  Runs at K_DIV (the running rem is a quotient-scale scalar).
#    The generic helper ``_msb_decompose_block`` is reused for QSC2->DIV_RES and
#    REM2->MOD_RES.
# ==========================================================================
def _msb_extract_block(L, dim, rem_band, nib_dst, c, round_low=False) -> Dict:
    """EXTRACT nibble ``c`` into ``nib_dst + c`` (0..15) from the running rem WITHOUT
    reducing rem — the reduction is a SEPARATE block reading the SNAPPED clean nibble,
    so the sharp ramp's ~4e-7 residue never accumulates into the running rem and gets
    amplified by 16^c (the residual-cascade bug).

    ``rem`` was seeded ``QF - 0.5`` so its fractional part sits in [-0.5, 0.5).  For a
    MIDDLE nibble the ``k*16^c - 0.5`` boundary is then clean.  For the LOW nibble
    (``round_low``) rem is ``q_low + frac - 0.5`` and we ROUND (ramp at the half
    integers ``k-0.5``) -> a CLEAN integer within +-1 of q_low (the iterated snap +
    the +-1 correction handle any residue / off-by-one)."""
    global _ONE
    _ONE = L.ONE
    m = 16 ** c
    spec = _empty64(dim, 1 + 16 * 2)
    u = 0
    rem = {rem_band: 1.0}
    u = _clear(spec, u, nib_dst + c)
    if round_low:
        for k in range(1, 17):
            u = _step_ge_sharp(spec, u, rem, k - 0.5, nib_dst + c, 1.0)
    else:
        for k in range(1, 16):
            u = _step_ge_sharp(spec, u, rem, k * m - 0.5, nib_dst + c, 1.0)
    return _truncate(spec, u, dim)


def _msb_reduce_block(L, dim, rem_band, nib_dst, c) -> Dict:
    """REDUCE the running rem by the CLEAN (already snapped-to-integer) nibble:
        rem_band -= nib_dst[c] * 16^c.
    ``nib_dst[c]`` is an exact integer, so this subtraction is exact and the running
    rem stays clean for the next nibble."""
    global _ONE
    _ONE = L.ONE
    m = 16 ** c
    spec = _empty64(dim, 2)
    u = 0
    u = _ident(spec, u, {nib_dst + c: 1.0}, 0.0, rem_band, -float(m))
    return _truncate(spec, u, dim)


def compile_snap_nibbles(L, dim, band, n) -> Dict[str, torch.Tensor]:
    """Re-round each nibble ``band + c`` (c=0..n-1) to a CLEAN integer (the sharp
    round leaves a ~4e-7 residue on the first pass; re-rounding drives it to <1e-12,
    so the schoolbook ``q·b`` — which multiplies by up to 2^32 — does not amplify it
    into a several-hundred error)."""
    global _ONE
    _ONE = L.ONE
    spec = _empty64(dim, n * (1 + 16 * 2))
    u = 0
    for c in range(n):
        u = _clear(spec, u, band + c)
        for k in range(1, 17):
            u = _step_ge_sharp(spec, u, {band + c: 1.0}, k - 0.5, band + c, 1.0)
    return _truncate(spec, u, dim)


def compile_seed_rem(L, dim, src, rem_band, offset=0.0) -> Dict[str, torch.Tensor]:
    """Seed a running-remainder scratch ``rem_band := src + offset`` (a scalar copy
    the MSB-decompose blocks reduce in place without destroying ``src``)."""
    global _ONE
    _ONE = L.ONE
    spec = _empty64(dim, 3)
    u = 0
    u = _clear(spec, u, rem_band)
    u = _ident(spec, u, {src: 1.0}, 0.0, rem_band, 1.0)
    if offset != 0.0:
        u = _ident(spec, u, {L.ONE: 1.0}, 0.0, rem_band, offset)
    return _truncate(spec, u, dim)


# ==========================================================================
# DIRECT §593 MUL — the whole-value low-32 product, replacing the nibble SCHOOLBOOK.
#
#   a·b mod 2^32 = Σ_i A_i · ((16^i · b) mod 2^32)
# where A_i are the 8 CLEAN operand-A nibbles (STACK0, 0..15) and b is the linear form
# of the operand-B nibbles (AX).  (16^i·b) mod 2^32 = Σ_{j: i+j<8} B_j·16^(i+j) (the
# j with i+j>=8 give a multiple of 2^32 and vanish), a linear form < 2^32.  Each term
# A_i·((16^i·b) mod 2^32) < 15·2^32 < 2^36 is fp64-EXACT; summed over the 8 nibbles it
# is < 8·15·2^32 < 2^40 (still fp64-exact).  ONE §593 SiLU multiply per nibble puts the
# CLEAN nibble A_i on the SiLU side (RMSNorm-preserved to ~1e-16, like the divide's Q_c)
# and the (16^i·b)-mod-2^32 LINEAR form on the gate.  This is exactly the fp64-whole
# ``MulCell`` §593 product (radix chunks + place-value), collapsed to the nibble
# register: it replaces the ~7.7k-nnz schoolbook (36 products + split + carry resolve)
# with ONE accumulate block + the MSB-decompose the register (nibbles) already needs.
#
# The MSB-decompose reads the ~2^40 MUL_ACC scalar; the low 8 nibbles are the result
# and the top nibbles (c>=8) fall off the running rem (the implicit mod 2^32).  It
# reuses the SAME extract/snap/reduce library as the divide's result decompose.
# ==========================================================================
_MUL_NHI = 10          # decompose nibbles 9..0 (MUL_ACC < 2^40 = 16^10); write c<8.


def compile_mul_acc(L, dim) -> Dict[str, torch.Tensor]:
    """MUL_ACC = Σ_i A_i·((16^i·b) mod 2^32) via 8 §593 SiLU multiplies.
    A_i = STACK0+i (clean nibble on the SiLU side); the gate is the (16^i·b)-mod-2^32
    linear form Σ_{j:i+j<8} B_j·16^(i+j) over the AX nibbles."""
    global _ONE
    _ONE = L.ONE
    a = L.LOGSINK
    spec = _empty64(dim, 1 + 8)
    u = 0
    u = _clear(spec, u, a.MUL_ACC)
    for i in range(8):
        # up = S*A_i (clean STACK0 nibble) ; gate = Σ_{j:i+j<8} B_j·16^(i+j) ;
        # down = 1/SILU_S  ->  silu(S*A_i)/SILU_S · gate = A_i·((16^i·b) mod 2^32).
        spec["W_up"][u, L.STACK0 + i] = S
        for j in range(8):
            if i + j < 8:
                spec["W_gate"][u, L.AX + j] += float(16 ** (i + j))
        spec["W_down"][a.MUL_ACC, u] += 1.0 / SILU_S
        u += 1
    return _truncate(spec, u, dim)


def mul_halfword() -> bool:
    """HALF-WORD (16-bit chunk) §593 MUL toggle (``C4_MUL_HALFWORD``, DEFAULT OFF).

    The WHOLE-VALUE redesign probe (task-wholeval).  ON -> the fp64-whole ``MulCell``
    method: split each 32-bit operand into 2 16-bit HALVES, form the 3 low half-products
    ``p_ll = al·bl``, ``p_lh = al·bh``, ``p_hl = ah·bl`` (each ``< 2^32``, ONE §593
    6-weight SwiGLU gate; ``p_hh`` contributes only ``>= 2^32`` so it is dropped), then
    the low-32 product is ``(p_ll + (p_lh + p_hl)·2^16) mod 2^32``.  To keep every
    residual scalar SMALL (the shared-RMSNorm envelope is the byte-exact constraint —
    the whole-value nibble accumulator ``Σ A_i·(16^i·b)`` reaches ~2^40 and its own
    MSB-decompose mis-fires), the mid term is FOLDED to its low 16 bits BEFORE the
    2^16 scale, so ``MUL_ACC`` never exceeds ~2^33.  3 §593 products vs the schoolbook's
    36 nibble products (the "split only where 2^53/RMS forces it" hybrid)."""
    if os.environ.get("C4_MUL_HALFWORD", "0") != "0":
        return True
    return False


def compile_mul_halfword_blocks(L, dim) -> List[Tuple[str, Dict[str, torch.Tensor]]]:
    """HALF-WORD (16-bit chunk) §593 MUL — the fp64-whole ``MulCell`` method wired into
    the shared-residual transformer with SMALL intermediates (probe: is a 16-bit split
    byte-exact full-32 AND leaner than the nibble schoolbook?).

    Blocks:
      1. halves: al,ah,bl,bh = 16-bit halves of a(STACK0 nibbles)/b(AX nibbles).
      2. p_ll = al·bl (< 2^32) -> MUL_ACC ; mid = al·bh + ah·bl (< 2^33) -> MULMID.
      3. mid16 = mid mod 2^16 (decompose 4 low nibbles of MULMID) ; MUL_ACC += mid16·2^16
         (so MUL_ACC < 2^32 + 2^32 = 2^33, exact) ; then the MSB-decompose reads MUL_ACC
         mod 2^32 into the 8 MUL_RES nibbles (the top nibble c=8 falls off).
    Every §593 chunk product is < 2^32 and MUL_ACC/MULMID stay < 2^33 — inside the
    RMS envelope the whole-value 2^40 accumulator violated."""
    a = L.LOGSINK
    H16 = 65536.0
    blocks: List[Tuple[str, Dict[str, torch.Tensor]]] = []

    # -- block 1: build the four 16-bit halves as scalars from the nibble operands. --
    def _halves(L, dim):
        spec = _empty64(dim, 8)
        u = 0
        # al = Σ_{i<4} a_i·16^i ; ah = Σ_{4<=i<8} a_i·16^(i-4)   (a = STACK0 nibbles)
        u = _clear(spec, u, a.MUL_AL); u = _clear(spec, u, a.MUL_AH)
        u = _clear(spec, u, a.MUL_BL); u = _clear(spec, u, a.MUL_BH)
        u = _ident(spec, u, {L.STACK0 + i: float(16 ** i) for i in range(4)}, 0.0, a.MUL_AL, 1.0)
        u = _ident(spec, u, {L.STACK0 + i: float(16 ** (i - 4)) for i in range(4, 8)}, 0.0, a.MUL_AH, 1.0)
        u = _ident(spec, u, {L.AX + j: float(16 ** j) for j in range(4)}, 0.0, a.MUL_BL, 1.0)
        u = _ident(spec, u, {L.AX + j: float(16 ** (j - 4)) for j in range(4, 8)}, 0.0, a.MUL_BH, 1.0)
        return _truncate(spec, u, dim)
    blocks.append(("alu-mulhw-halves", _halves(L, dim)))

    # -- block 2: the 3 §593 half-products.  p_ll -> MUL_ACC ; p_lh + p_hl -> MULMID. --
    def _products(L, dim):
        spec = _empty64(dim, 8)
        u = 0
        u = _clear(spec, u, a.MUL_ACC); u = _clear(spec, u, a.MULMID)
        u = _mul_gate(spec, u, a.MUL_AL, a.MUL_BL, a.MUL_ACC, 1.0)   # p_ll < 2^32
        u = _mul_gate(spec, u, a.MUL_AL, a.MUL_BH, a.MULMID, 1.0)    # p_lh < 2^32
        u = _mul_gate(spec, u, a.MUL_AH, a.MUL_BL, a.MULMID, 1.0)    # p_hl < 2^32  (sum < 2^33)
        return _truncate(spec, u, dim)
    blocks.append(("alu-mulhw-prod", _products(L, dim)))

    # -- block 3: fold mid to its low 16 bits (only the low 4 nibbles survive the 2^16
    #    scale into the low-32 product; bits >= 16 of mid become bits >= 32, dropped).
    #    mid16 = mid mod 2^16.  We extract the low 16 bits by removing floor(mid/2^16)·2^16.
    blocks.append(("alu-mulhw-midseed", compile_seed_rem(L, dim, a.MULMID, a.MULREM, offset=0.0)))
    # decompose MULREM (=mid, < 2^33) MSB-first, but we only need to STRIP the bits >= 16:
    # subtract floor(mid/2^16)·2^16 out of MULREM so MULREM holds mid mod 2^16 (< 2^16).
    # mid < 2^33 so floor(mid/2^16) < 2^17; extract it nibble-by-nibble (nibbles 4..8 of mid)
    # and reduce.  Reuse the MUL hi-extract-reduce block for c=4..8 (writes nothing to RES,
    # just reduces the running rem), leaving MULREM = mid mod 2^16.
    for c in range(8, 3, -1):
        blocks.append((f"alu-mulhw-strip{c}", _mul_hi_extract_reduce_block(L, dim, a.MULREM, c)))
    # MUL_ACC += (mid mod 2^16)·2^16  (MUL_ACC now < 2^32 + 2^32 = 2^33, exact)
    def _combine(L, dim):
        spec = _empty64(dim, 2)
        u = 0
        u = _ident(spec, u, {a.MULREM: 1.0}, 0.0, a.MUL_ACC, H16)
        return _truncate(spec, u, dim)
    blocks.append(("alu-mulhw-combine", _combine(L, dim)))
    # seed the MSB-decompose running rem from MUL_ACC and clear MUL_ACC/MULMID/MULREM so
    # only the shrinking decompose rem is present (as the whole-value direct path does).
    blocks.append(("alu-mulhw-seed", compile_seed_rem(L, dim, a.MUL_ACC, a.MULREM, offset=0.0)))
    for p in range(2):
        blocks.append((f"alu-mulhw-clracc{p}", compile_mul_clear(L, dim, only_acc=True)))
    # MSB-decompose MULREM (< 2^33) into the 8 MUL_RES nibbles (c=8 falls off = mod 2^32).
    for c in range(_MUL_NHI - 1, -1, -1):
        blocks.append((f"alu-mulhw-ext{c}",
                       _msb_extract_block(L, dim, a.MULREM, a.MUL_RES, c,
                                          round_low=(c == 0)) if c < 8
                       else _mul_hi_extract_reduce_block(L, dim, a.MULREM, c)))
        if c < 8:
            blocks.append((f"alu-mulhw-snap{c}",
                           compile_snap_nibbles(L, dim, a.MUL_RES + c, 1)))
            if c > 0:
                blocks.append((f"alu-mulhw-red{c}",
                               _msb_reduce_block(L, dim, a.MULREM, a.MUL_RES, c)))
    for p in range(3):
        blocks.append((f"alu-mulhw-clr{p}", compile_mul_clear(L, dim)))
    return blocks


def compile_mul_direct_blocks(L, dim) -> List[Tuple[str, Dict[str, torch.Tensor]]]:
    """The direct §593 MUL block stack: accumulate MUL_ACC (1 block) then MSB-decompose
    it into the 8 MUL_RES nibbles the ax-mux reads (the top nibbles c>=8 fall off the
    running rem = the implicit mod 2^32).  MUL_ACC is a clean-integer sum, so each
    nibble needs one extract -> snap -> reduce pass (extract at offset 0)."""
    a = L.LOGSINK
    blocks: List[Tuple[str, Dict[str, torch.Tensor]]] = []
    blocks.append(("alu-muld-acc", compile_mul_acc(L, dim)))
    blocks.append(("alu-muld-seed", compile_seed_rem(L, dim, a.MUL_ACC, a.MULREM, offset=0.0)))
    # Clear MUL_ACC now (it is copied into MULREM) so ONLY the shrinking MULREM scalar is
    # present through the decompose — halving the large-scalar RMS deviation the decompose
    # itself sees.  Chained with the tail clears the ~1e7 residue is driven below 1.
    for p in range(2):
        blocks.append((f"alu-muld-clracc{p}", compile_mul_clear(L, dim, only_acc=True)))
    for c in range(_MUL_NHI - 1, -1, -1):
        # extract nibble c of the running rem; write only the kept low-8 into MUL_RES
        # (higher c reduce the rem but are discarded => mod 2^32).  A clean-integer sum
        # -> round_low keeps the LSB extract robust to the ~4e-7 sharp-floor residue.
        blocks.append((f"alu-muld-ext{c}",
                       _msb_extract_block(L, dim, a.MULREM, a.MUL_RES, c,
                                          round_low=(c == 0)) if c < 8
                       else _mul_hi_extract_reduce_block(L, dim, a.MULREM, c)))
        if c < 8:
            blocks.append((f"alu-muld-snap{c}",
                           compile_snap_nibbles(L, dim, a.MUL_RES + c, 1)))
            if c > 0:
                blocks.append((f"alu-muld-red{c}",
                               _msb_reduce_block(L, dim, a.MULREM, a.MUL_RES, c)))
    # CLEAR the MUL scratch (MUL_ACC ~2^40, MULREM residue): the MUL blocks run
    # UNCONDITIONALLY every step (not opcode-gated; the ax-mux selects the active op),
    # so on a DIV/MOD instruction any leftover MUL scalar deviates the residual RMS from
    # unity (~v²/COMP²) and that ~1e-5 leak, x the divide's dividend, tips the ±1
    # correction (measured: 65535%%255 -> REM2 slips to 1.46 instead of 0).  A SET-clear
    # (-old) leaves ~1-2% because the RMS scaling isn't exactly 1 while a ~1e7 scalar is
    # present, so we ITERATE across 3 SEPARATE blocks: each reads the PREVIOUS block's
    # residue and removes ~98.6% of it (1.67e7 -> 2.3e5 -> 3.3e3 -> 46 -> <1), so by the
    # divide's first block the MUL scratch is < 1 and cannot pollute its RMS.
    for p in range(3):
        blocks.append((f"alu-muld-clr{p}", compile_mul_clear(L, dim)))
    return blocks


def compile_logsink_scratch_clear(L, dim) -> Dict[str, torch.Tensor]:
    """FULL-32-BIT (C4_FULL32_K): SET-clear the large quotient-scale divide scalars
    (QF~2^32, QB~2^34, REM/REM2, QSC/QSC2, QREM/DREM/MREM) — GATED on NOT(DIV|MOD),
    SIGN-AGNOSTIC.

    The log-sink divide blocks run UNCONDITIONALLY every step; on a CMP / bitwise /
    non-div step they leave ``QF ~ a/b·scale`` (~4.5e11 for a,b~2^31) in the residual,
    which DOMINATES the final RMSNorm and ATTENUATES the small (0/1) CMP verdict + the
    32-bit bitwise nibbles below the LM argmax threshold (measured: EQ verdict 1 ->
    0.216 -> snaps to 0).  Clearing them on non-div steps drops the final rms back to
    the compensator floor so the verdict/nibbles decode byte-exact.  On a real DIV/MOD
    step the gate is 0 (no clear) — the result (DIV_RES/MOD_RES) is already captured
    into AX by the ax-mux upstream, so this is a pure post-result scrub.  ONE pass;
    chain a few blocks to drive the ~1% RMS-scaling residue below 1.

    FX-8 (2026-11): SIGN-AGNOSTIC two-sided clear.  The original one-sided form read
    ``silu(S·lane)`` on the up side — for a NEGATIVE lane (the current compact-divide
    leaves ``QF = −2.13e13`` on the top-edge operand class) silu(−large) is exactly
    −0.0, so the scrub silently did NOTHING and the final RMSNorm still attenuated
    the minimum-granularity nibble write (the AX nibble0 = 1.0 of ``0xFFFFFFFE ^
    0xFFFFFFFF = 1`` landed at 0.420 < the 0.5 snap boundary -> decoded 0).  Each
    lane now emits TWO units: A ``up = +S·lane, down = −lane·g/SILU_S`` (cancels a
    positive lane) and B ``up = −S·lane, down = +|lane|·g/SILU_S`` (cancels a
    negative lane) — ``silu(S·x) − silu(−S·x) = S·x`` on both signs, so the gated
    delta is exactly ``−g·xn2[band]`` whatever the sign; S == SILU_S exactly (L0).
    """
    global _ONE
    _ONE = L.ONE
    a = L.LOGSINK
    big = [a.QF, a.QSC, a.QB, a.REM, a.QSC2, a.REM2, a.QREM, a.DREM, a.MREM]
    spec = _empty64(dim, 2 * len(big) + 2)
    u = 0
    # NOT(DIV|MOD) gate value: g = 1 - OP_IS[DIV] - OP_IS[MOD] (in {0,1} since one-hot).
    # SET-clear each big lane BOTH-SIDED, gated: down += -lane · g for lane > 0 and
    # down += |lane| · g for lane < 0 (unit B's down weight is POSITIVE so a negative
    # lane is cancelled toward zero, not driven further from it).
    for band in big:
        # unit A: up = S*(band); gate = (1 - OP_IS[DIV] - OP_IS[MOD]); cancels lane>0.
        spec["W_up"][u, band] = S
        spec["W_gate"][u, L.ONE] = 1.0
        spec["W_gate"][u, L.OP_IS + isa.DIV] = -1.0
        spec["W_gate"][u, L.OP_IS + isa.MOD] = -1.0
        spec["W_down"][band, u] += -1.0 / SILU_S
        u += 1
        # unit B: up = -S*(band) (silu -> S*|lane| when lane < 0, -0 when lane > 0);
        # POSITIVE down weight so the delta is +|lane|*g = -lane*g for lane < 0.
        spec["W_up"][u, band] = -S
        spec["W_gate"][u, L.ONE] = 1.0
        spec["W_gate"][u, L.OP_IS + isa.DIV] = -1.0
        spec["W_gate"][u, L.OP_IS + isa.MOD] = -1.0
        spec["W_down"][band, u] += 1.0 / SILU_S
        u += 1
    return _truncate(spec, u, dim)


def compile_mul_clear(L, dim, only_acc=False) -> Dict[str, torch.Tensor]:
    """ONE SET-clear pass of MUL_ACC (+ MULREM unless ``only_acc``); each unit reads the
    block INPUT.  Chained across several blocks it drives the geometric residue (from the
    ~1-2% RMS-scaling error while a large scalar is present) below 1, so it cannot pollute
    the downstream DIV/MOD residual RMS."""
    global _ONE
    _ONE = L.ONE
    a = L.LOGSINK
    spec = _empty64(dim, 1 if only_acc else 2)
    u = 0
    u = _clear(spec, u, a.MUL_ACC)
    if not only_acc:
        u = _clear(spec, u, a.MULREM)
    return _truncate(spec, u, dim)


def _mul_hi_extract_reduce_block(L, dim, rem_band, c) -> Dict[str, torch.Tensor]:
    """For the TOP overflow nibbles (c=8,9): extract floor(rem/16^c) into a scratch and
    subtract it out of the running rem in ONE block (these nibbles are DISCARDED — the
    implicit mod 2^32 — so no MUL_RES write, no snap).  kmax bounds: MUL_ACC < 2^40 so
    floor(rem/16^8) < 256 (kmax=15 after the c=9 reduce) and floor(rem/16^9) < 16."""
    global _ONE
    _ONE = L.ONE
    a = L.LOGSINK
    m = 16 ** c
    # scratch: reuse MULREM's neighbour — use a dedicated tiny scalar per call would
    # grow the layout; instead compute floor(rem/16^c) and subtract in place via the
    # sharp staircase routed straight to the running rem (- m per threshold crossed).
    kmax = 15 if c == 8 else 15
    spec = _empty64(dim, kmax * 2)
    u = 0
    for k in range(1, kmax + 1):
        u = _step_ge_sharp(spec, u, {rem_band: 1.0}, k * m - 0.5, rem_band, -float(m))
    return _truncate(spec, u, dim)


# ==========================================================================
# 7. qb : QB = q*b via schoolbook nibble products (bounded) + carry + recombine
#    to a scalar.  Also QSC = sum_c Q_c*16^c (the scalar quotient, for the ±1).
#    products q_i*b_j, i+j<9 (higher are 0 for the ±1-correct q).
# ==========================================================================
_QB_PAIRS = [(i, j) for i in range(8) for j in range(8) if i + j < 9]


def compile_qb_products(L, dim) -> Dict[str, torch.Tensor]:
    global _ONE
    _ONE = L.ONE
    a = L.LOGSINK
    spec = _empty64(dim, len(_QB_PAIRS) * 3 + 2)
    u = 0
    for idx, (i, j) in enumerate(_QB_PAIRS):
        u = _clear(spec, u, a.QB_PP + idx)
        u = _mul_gate(spec, u, a.Q + i, L.AX + j, a.QB_PP + idx, 1.0)
    # QSC = sum_c Q_c*16^c (scalar quotient).
    u = _clear(spec, u, a.QSC)
    u = _ident(spec, u, {a.Q + c: float(16 ** c) for c in range(8)}, 0.0, a.QSC, 1.0)
    return _truncate(spec, u, dim)


def compile_qb_split(L, dim) -> Dict[str, torch.Tensor]:
    """Split each product into low/high nibble into columns c=i+j and c+1."""
    global _ONE
    _ONE = L.ONE
    a = L.LOGSINK
    spec = _empty64(dim, 9 + len(_QB_PAIRS) * (1 + 15 * 2 + 15 * 2))
    u = 0
    for c in range(9):
        u = _clear(spec, u, a.QB_COL + c)
    for idx, (i, j) in enumerate(_QB_PAIRS):
        c = i + j
        pp = a.QB_PP + idx
        u = _ident(spec, u, {pp: 1.0}, 0.0, a.QB_COL + c, 1.0)
        u = _floor_div_pow(spec, u, {pp: 1.0}, 0.0, 16, 15, a.QB_COL + c, -16.0)
        if c + 1 < 9:
            u = _floor_div_pow(spec, u, {pp: 1.0}, 0.0, 16, 15, a.QB_COL + c + 1, 1.0)
    return _truncate(spec, u, dim)


def compile_qb_carry(L, dim, src, dst) -> Dict[str, torch.Tensor]:
    global _ONE
    _ONE = L.ONE
    spec = _empty64(dim, 9 * (2 + 15 * 2 + 15 * 2 + 2))
    u = _nibble_carry_round(spec, 0, src, dst, 9)
    return _truncate(spec, u, dim)


def compile_qb_recombine(L, dim, src) -> Dict[str, torch.Tensor]:
    """QB = sum_c col_c*16^c (the q*b scalar, < 2^34).  Runs at K_DIV."""
    global _ONE
    _ONE = L.ONE
    a = L.LOGSINK
    spec = _empty64(dim, 2)
    u = 0
    u = _clear(spec, u, a.QB)
    u = _ident(spec, u, {src + c: float(16 ** c) for c in range(9)}, 0.0, a.QB, 1.0)
    return _truncate(spec, u, dim)


# ==========================================================================
# COMPACT §653 WHOLE-VALUE qb: QSC = sum_c Q_c*16^c, then QB = QSC*b as a SINGLE
# fp64 SiLU multiply.  With the EXACT fp64 reciprocal (host-seeded log-sink), q0 =
# floor(a/b) is within ±1 of the true quotient, so q·b (bounded by ~a+b < 2^33) is
# EXACTLY representable in fp64 and needs NO schoolbook: silu(S·q)·b/S = q·b exact
# (measured 200,000/200,000 vs q*b).  This is the whole-value form the fp64-whole
# cell (examples/clever_fp64_blogspec_alu.DivModCell / nibble_logsink_div) uses —
# it replaces the ~16.3k-nnz schoolbook (products+split+3×carry+recombine) with a
# single ~4-unit block.  Runs at K_DIV (QSC/QB are quotient-scale scalars).
# ==========================================================================
def compile_qsc_from_q(L, dim) -> Dict[str, torch.Tensor]:
    """QSC = sum_c Q_c*16^c (the scalar quotient from the decomposed nibbles)."""
    global _ONE
    _ONE = L.ONE
    a = L.LOGSINK
    spec = _empty64(dim, 2)
    u = 0
    u = _clear(spec, u, a.QSC)
    u = _ident(spec, u, {a.Q + c: float(16 ** c) for c in range(8)}, 0.0, a.QSC, 1.0)
    return _truncate(spec, u, dim)


def compile_qb_scalar(L, dim) -> Dict[str, torch.Tensor]:
    """QB = q·b as ``Σ_c Q_c·(16^c·b)`` via 8 fp64 SiLU multiplies reading the CLEAN
    quotient NIBBLES ``Q_c`` (0..15).  Each unit: silu(S·Q_c)·(16^c·b_form)/S.

    Why nibbles, not the QSC scalar: in the SINGLE-forward model the FFN input is
    RMSNorm-normalised (≈identity only at K_DIV), so a QUOTIENT-SCALE scalar QSC
    (~2^15..2^32) leaks a residual ``QSC·(1-r)`` that, multiplied by b, tips the
    ±1-correction boundary flags (measured: 60000/7 and 65535/2 come out q-1).  The
    nibbles Q_c are SMALL integers, preserved to ~1e-16 under RMSNorm, so
    ``Q_c·(16^c·b)`` — and the exact sum q·b — is fp64-exact through the forward.  b
    is the exact linear form of the AX nibbles on the gate; 16^c·b <= 2^32 (fine in
    fp64).  q0=floor(a/b) is within ±1 of a//b (fp64 recip + 2 Newton, or exact host
    seed) so q·b <= a+b < 2^33 is exactly representable.  Replaces the ~16.3k-nnz
    schoolbook with 8 units; byte-exact in BOTH the token pipeline (host-seeded recip)
    and the single-forward build (real softmax1-sink recip through RMSNorm)."""
    global _ONE
    _ONE = L.ONE
    a = L.LOGSINK
    spec = _empty64(dim, 1 + 8)
    u = 0
    u = _clear(spec, u, a.QB)
    for c in range(8):
        # up = S*Q_c (clean nibble) ; gate = 16^c * b_form ; down = 1/SILU_S
        # -> silu(S*Q_c)/SILU_S * (16^c*b) = Q_c*16^c*b ; summed over c = q*b.
        spec["W_up"][u, a.Q + c] = S
        for j in range(8):
            spec["W_gate"][u, L.AX + j] += float(16 ** (c + j))
        spec["W_down"][a.QB, u] += 1.0 / SILU_S
        u += 1
    return _truncate(spec, u, dim)


# ==========================================================================
# 8. rem : REM = a - QB (scalar), REM_NEG=[rem<0], REM_GEB=[rem>=b].  Runs at K_DIV.
#    a reconstructed from STACK0 nibbles; b from AX nibbles.  All scalars < 2^34.
# ==========================================================================
def compile_rem(L, dim) -> Dict[str, torch.Tensor]:
    global _ONE
    _ONE = L.ONE
    a = L.LOGSINK
    a_form = {L.STACK0 + c: float(16 ** c) for c in range(8)}
    b_form = {L.AX + c: float(16 ** c) for c in range(8)}
    spec = _empty64(dim, 8 + 8 + 8)
    u = 0
    # REM = a - QB
    u = _clear(spec, u, a.REM)
    u = _ident(spec, u, a_form, 0.0, a.REM, 1.0)
    u = _ident(spec, u, {a.QB: 1.0}, 0.0, a.REM, -1.0)
    # REM_NEG = [rem < 0] = 1 - [rem >= 0].  rem is an integer (a-q*b), threshold -0.5.
    # The flags use _step_ge_flag (integer biases + dyadic down weights) so the
    # 0/1 flag is bit-exact under ANY GEMM accumulation order (B=1 GEMV and any
    # batched/fused B>1 execution alike) — the W-FITS L12 batch-order fragility.
    u = _clear(spec, u, a.REM_NEG)
    u = _ident(spec, u, {L.ONE: 1.0}, 0.0, a.REM_NEG, 1.0)
    rem_form = dict(a_form)
    rem_form[a.QB] = -1.0
    u = _step_ge_flag(spec, u, rem_form, a.REM_NEG, -1.0)
    # REM_GEB = [rem >= b] = [rem - b >= 0] (only meaningful when rem>=0).
    u = _clear(spec, u, a.REM_GEB)
    remb = dict(a_form)
    remb[a.QB] = -1.0
    for band, coeff in b_form.items():
        remb[band] = remb.get(band, 0.0) - coeff
    u = _step_ge_flag(spec, u, remb, a.REM_GEB, 1.0)
    return _truncate(spec, u, dim)


# ==========================================================================
# 9. correct : QSC2 = QSC + REM_GEB - REM_NEG ; REM2 = REM + b*REM_NEG - b*REM_GEB.
#    Runs at K_DIV.
# ==========================================================================
def compile_correct(L, dim) -> Dict[str, torch.Tensor]:
    global _ONE
    _ONE = L.ONE
    a = L.LOGSINK
    b_up = {L.AX + c: float(S * 16 ** c) for c in range(8)}    # up = S*b_form
    spec = _empty64(dim, 8 + 12)
    u = 0
    # QSC2 = QSC + REM_GEB - REM_NEG
    u = _clear(spec, u, a.QSC2)
    u = _ident(spec, u, {a.QSC: 1.0}, 0.0, a.QSC2, 1.0)
    u = _ident(spec, u, {a.REM_GEB: 1.0}, 0.0, a.QSC2, 1.0)
    u = _ident(spec, u, {a.REM_NEG: 1.0}, 0.0, a.QSC2, -1.0)
    # REM2 = REM + b*REM_NEG - b*REM_GEB.  b*flag: LARGE b on ``up`` (silu exact),
    # 0/1 flag on the ``gate`` -> hidden = b when flag=1, 0 when flag=0.
    u = _clear(spec, u, a.REM2)
    u = _ident(spec, u, {a.REM: 1.0}, 0.0, a.REM2, 1.0)
    for band, coeff in b_up.items():                          # + b*REM_NEG
        spec["W_up"][u, band] += coeff
    spec["W_gate"][u, a.REM_NEG] += 1.0
    spec["W_down"][a.REM2, u] += 1.0 / SILU_S
    u += 1
    for band, coeff in b_up.items():                          # - b*REM_GEB
        spec["W_up"][u, band] += coeff
    spec["W_gate"][u, a.REM_GEB] += 1.0
    spec["W_down"][a.REM2, u] += -1.0 / SILU_S
    u += 1
    return _truncate(spec, u, dim)


# ==========================================================================
# 9b. refine : QSC = QSC2 + round(REM2 * RECIP2).  The exact quotient correction
#     ``delta = round(rem/b) = round(rem * 1/b)`` absorbs a quotient error LARGER than
#     ±1 (from the in-model ~1e-8 reciprocal on a large quotient), so re-decomposing
#     QSC and re-running the schoolbook + ±1 makes the FULL 32-bit range exact through
#     the forward.  REM2 is SIGNED (rem<0 when q0 too big), so the product uses
#     silu(S*rem)/S - silu(-S*rem)/S = rem, gated by RECIP2.  Runs at K_DIV.
# ==========================================================================
def compile_refine(L, dim) -> Dict[str, torch.Tensor]:
    global _ONE
    _ONE = L.ONE
    a = L.LOGSINK
    spec = _empty64(dim, 8)
    u = 0
    # delta_raw = REM2 * RECIP2 (signed): +silu(S*REM2)*RECIP2/S - silu(-S*REM2)*RECIP2/S.
    u = _clear(spec, u, a.REM)                       # reuse a.REM as delta_raw scratch
    spec["W_up"][u, a.REM2] = S
    spec["W_gate"][u, a.RECIP2] += 1.0
    spec["W_down"][a.REM, u] += 1.0 / SILU_S
    u += 1
    spec["W_up"][u, a.REM2] = -S
    spec["W_gate"][u, a.RECIP2] += 1.0
    spec["W_down"][a.REM, u] += -1.0 / SILU_S
    u += 1
    return _truncate(spec, u, dim)


def compile_refine_add(L, dim) -> Dict[str, torch.Tensor]:
    """QSC = QSC2 + floor(delta_raw)  (delta_raw = REM2*RECIP2 = delta + rem/b in a.REM,
    where the true quotient error ``delta = q - QSC2`` is an integer and ``rem/b`` is the
    fractional part in [0,1)).  FLOOR (not round) recovers ``delta`` exactly:
    floor(delta + rem/b) = delta.  The ramp sits at the INTEGERS (``[x >= k]`` centred
    just below k), symmetric for the signed delta (|delta| < R)."""
    global _ONE
    _ONE = L.ONE
    a = L.LOGSINK
    R = 512                                          # |delta| bound (reciprocal err * a / b)
    spec = _empty64(dim, 2 + 4 * R)
    u = 0
    u = _clear(spec, u, a.QSC)
    u = _ident(spec, u, {a.QSC2: 1.0}, 0.0, a.QSC, 1.0)            # QSC = QSC2
    # floor(x) = sum_{k>=1}[x >= k]  -  sum_{k>=0}[x <= -k-... ] handled symmetrically:
    #   positive part: + sum_{k=1..R}[x >= k]         (ramp just below the integer k)
    #   negative part: - sum_{k=1..R}[x < -(k-1)] = - sum_{k=1..R}[-x > k-1]
    # Using the sharp ramp at k-0.001 (just below integer k) so x = delta+frac (frac in
    # [0,1)) counts exactly ``delta`` integers >=1 for delta>0, and for delta<0
    # (x = delta+frac, frac in [0,1) => x in [delta, delta+1)) the -part counts |delta|.
    eps = 0.001
    for k in range(1, R + 1):
        u = _step_ge_sharp(spec, u, {a.REM: 1.0}, float(k) - eps, a.QSC, 1.0)
        u = _step_ge_sharp(spec, u, {a.REM: -1.0}, float(k) - 1.0 + eps, a.QSC, -1.0)
    return _truncate(spec, u, dim)


# ==========================================================================
# 10. finalize : zero DIV_RES/MOD_RES on b==0 (ISA_SPEC 4.2).  The nibbles were
#     produced by the MSB-decompose blocks; this gates them off when b==0.  Runs
#     at K_DIV (reads BZ which is small; K choice is irrelevant for the gate).
# ==========================================================================
def compile_finalize(L, dim) -> Dict[str, torch.Tensor]:
    global _ONE
    _ONE = L.ONE
    a = L.LOGSINK
    spec = _empty64(dim, 8 * 2 + 8 * 2 + 4)
    u = 0
    for c in range(8):
        u = _guard64(spec, u, a.BZ, {a.DIV_RES + c: -1.0}, a.DIV_RES + c, 1.0, L)
        u = _guard64(spec, u, a.BZ, {a.MOD_RES + c: -1.0}, a.MOD_RES + c, 1.0, L)
    return _truncate(spec, u, dim)


def _guard64(spec, u, gate_band, value_terms, dst, scale, L):
    """dst += scale * value * [gate_band == 1] (single 0/1 window)."""
    _grow(spec, u)
    spec["W_up"][u, gate_band] += S
    spec["b_up"][u] += -S * 0.5
    for band, coeff in value_terms.items():
        spec["W_gate"][u, band] += coeff
    spec["W_down"][dst, u] += scale / SILU_HALF
    return u + 1


# ==========================================================================
# The block list assembler (FFN blocks only; the sink-attn head is baked
# separately by qwen_full_vm._bake_logsink_recip_cam on the recip-attn block).
# ==========================================================================
def compile_logsink_blocks(L, dim, compact=None) -> Tuple[List[Tuple[str, Dict]], List[str]]:
    """Return ``(blocks, kdiv_names)`` — the FFN block (name, spec) list and the
    names of the blocks that must be baked at ``K_DIV`` (they carry a
    quotient-scale scalar).

    ``compact`` (default: env ``C4_DIVMOD_SCHOOLBOOK`` != "1", i.e. ON) selects the
    §653 WHOLE-VALUE q·b (a SINGLE fp64 SiLU multiply) instead of the schoolbook
    nibble product + the FP32-reciprocal REFINE re-decompose.  With the fp64
    softmax1-sink reciprocal + 2 Newton steps, q0 = floor(a·r) is within ±1 of a//b
    (measured 100,000/100,000, worst |err|=0) so q·b <= a+b < 2^33 is EXACTLY
    representable in fp64 — the schoolbook (`ls-qb-*`, ~16.3k nnz) and the whole
    refine re-decompose (`ls-refine`/`ls-r-*`/`ls2-*`) are unnecessary.  This is the
    same whole-value cell the fp64-whole runtime uses
    (examples/clever_fp64_blogspec_alu.DivModCell / nibble_logsink_div.div_logsink).
    ``C4_DIVMOD_SCHOOLBOOK=1`` restores the digit-recurrence schoolbook+refine form."""
    global _ONE
    _ONE = L.ONE
    if compact is None:
        compact = os.environ.get("C4_DIVMOD_SCHOOLBOOK") != "1"
    a = L.LOGSINK
    blocks: List[Tuple[str, Dict]] = []
    kdiv: List[str] = []

    def add(name, spec, is_kdiv=False):
        blocks.append((name, spec))
        if is_kdiv:
            kdiv.append(name)

    add("ls-bm1", compile_bm1(L, dim))
    add("ls-logq", compile_log_query(L, dim))
    add("ls-recip-attn", _recip_attn_ffn(L, dim))         # FFN no-op; attn baked separately
    # TWO Newton iterations (r <- r*(2 - b*r)): the sink reciprocal has a ~5e-7 residual
    # RoPE phase; one step -> ~2.5e-13, two -> fp64.  Two steps keep the largest-quotient
    # DIV (b small, a~2^32) within the ±1 correction band.  Iter 1: RECIP -> RECIP2.
    # Iter 2: RECIP2 -> RECIP2 (in place; the step block reads RECIP2 + BR2 from input).
    add("ls-newton-br1", compile_newton_br(L, dim, a.RECIP))
    add("ls-newton-st1", compile_newton_step(L, dim, a.RECIP, a.RECIP2))
    add("ls-newton-br2", compile_newton_br(L, dim, a.RECIP2))
    add("ls-newton-st2", compile_newton_step(L, dim, a.RECIP2, a.RECIP2))
    add("ls-qf", compile_qf(L, dim), True)
    # decompose floor(QF - 0.5) -> Q nibbles (MSB-first, running rem in QREM).  The
    # -0.5 seed offset centres the (arbitrary) fractional part of ``QF = a/b`` into
    # [-0.5, 0.5), so every ``rem mod 16^c`` stays strictly below the ``k*16^c - 0.5``
    # bucket-boundary threshold -> every nibble floor is CLEAN (no fractional-part
    # cascade).  floor(QF-0.5) is within ±1 of the true quotient (the ±1 correction
    # fixes the off-by-one), and — crucially — it is a CLEAN INTEGER (the schoolbook
    # q·b needs integer nibbles).
    add("ls-q-seed", compile_seed_rem(L, dim, a.QF, a.QREM, offset=-0.5), True)

    def decompose(prefix, rem_band, nib_band):
        # MSB-first: for each nibble extract -> snap (iterated round -> CLEAN integer)
        # -> reduce the running rem by the CLEAN nibble (so no floor residue
        # accumulates x16^c).  EVERY stage runs DECOMPOSE_SNAP_PASSES snap passes:
        # a mid-transition extract (the W-FITS FORK class: frac(QF) ~ 0.99 with
        # 0xF low nibbles) emits a fractional nibble at ANY stage c, one snap pass
        # does not converge it (the snap map is repelling at t* ~ 0.4898), and the
        # leak is amplified 16^c*b/2 by ls-qb.  See DECOMPOSE_SNAP_PASSES.
        for c in range(7, -1, -1):
            add(f"{prefix}-ext{c}", _msb_extract_block(L, dim, rem_band, nib_band, c, round_low=(c == 0)), True)
            for s in range(DECOMPOSE_SNAP_PASSES):
                add(f"{prefix}-snap{c}_{s}", compile_snap_nibbles(L, dim, nib_band + c, 1), True)
            if c > 0:
                add(f"{prefix}-red{c}", _msb_reduce_block(L, dim, rem_band, nib_band, c), True)

    def schoolbook_and_correct(prefix):
        # QSC = sum Q_c*16^c ; QB = q*b (schoolbook) ; REM = a - QB ; flags ; correct.
        add(f"{prefix}-qb-products", compile_qb_products(L, dim), True)
        add(f"{prefix}-qb-split", compile_qb_split(L, dim))
        add(f"{prefix}-qb-carry0", compile_qb_carry(L, dim, a.QB_COL, a.QB_C1))
        add(f"{prefix}-qb-carry1", compile_qb_carry(L, dim, a.QB_C1, a.QB_COL))
        add(f"{prefix}-qb-carry2", compile_qb_carry(L, dim, a.QB_COL, a.QB_C1))
        add(f"{prefix}-qb-recombine", compile_qb_recombine(L, dim, a.QB_C1), True)
        add(f"{prefix}-rem", compile_rem(L, dim), True)
        add(f"{prefix}-correct", compile_correct(L, dim), True)

    def whole_value_correct(prefix):
        # §653 WHOLE-VALUE q·b: QSC = Σ Q_c·16^c ; QB = QSC·b (ONE SiLU multiply,
        # bounded ⇒ fp64-exact) ; REM = a - QB ; flags ; ±1 correct.  Replaces the
        # ~16.3k-nnz schoolbook (products/split/3×carry/recombine) with 2 tiny blocks.
        add(f"{prefix}-qsc", compile_qsc_from_q(L, dim), True)
        add(f"{prefix}-qb", compile_qb_scalar(L, dim), True)
        add(f"{prefix}-rem", compile_rem(L, dim), True)
        add(f"{prefix}-correct", compile_correct(L, dim), True)

    decompose("ls-q", a.QREM, a.Q)
    if compact:
        # WHOLE-VALUE (fp64 recip + 2 Newton ⇒ q0 within ±1; single ±1 correct exact).
        # No schoolbook, no refine re-decompose.
        whole_value_correct("ls")
    else:
        schoolbook_and_correct("ls")
        # REFINE (FP32-reciprocal path only): the in-model softmax reciprocal carries a
        # ~1e-8 residue, so for a large quotient q0 = floor(a*r) can be off by more than
        # ±1.  ``delta = round(REM * RECIP2)`` is the exact quotient correction (REM =
        # a - q0*b, delta ~ REM/b), so QSC2 + delta is within ±1 of the true quotient;
        # re-decompose it and re-run the schoolbook + ±1.
        add("ls-refine", compile_refine(L, dim), True)
        add("ls-refine-add", compile_refine_add(L, dim), True)
        add("ls-r-seed", compile_seed_rem(L, dim, a.QSC, a.QREM, offset=-0.5), True)
        decompose("ls-r", a.QREM, a.Q)
        schoolbook_and_correct("ls2")
    # decompose QSC2 -> DIV_RES, REM2 -> MOD_RES.  QSC2/REM2 are CLEAN integers after
    # the correction, so each nibble needs only ONE snap pass (extract -> snap -> reduce
    # the running rem by the CLEAN nibble) — the snap between extract and reduce is what
    # keeps the ~4e-7 sharp-floor residue from accumulating x16^c into the running rem.
    def decompose_clean(prefix, rem_band, nib_band):
        for c in range(7, -1, -1):
            add(f"{prefix}-ext{c}", _msb_extract_block(L, dim, rem_band, nib_band, c), True)
            add(f"{prefix}-snap{c}", compile_snap_nibbles(L, dim, nib_band + c, 1), True)
            if c > 0:
                add(f"{prefix}-red{c}", _msb_reduce_block(L, dim, rem_band, nib_band, c), True)

    # Result decompose seed offset.  Schoolbook produces CLEAN-integer QSC2/REM2 (from
    # carry-normalised columns) so the −0.5 centres the (zero) fractional part.  The
    # WHOLE-VALUE path forms QSC2/REM2 as large SCALARS through RMSNorm at K_DIV, which
    # leaves a ~1e-9 residue (e.g. 65535/2 → QSC2 = 32766.9999…); the −0.5 seed would
    # then round that DOWN by one.  Seeding at offset 0 with the low-nibble round-to-
    # nearest extract (``[rem ≥ k−0.5]``) snaps N−ε back to N, byte-exact for both the
    # ε-clean whole-value scalars AND the exactly-integer host-seeded token-pipeline
    # scalars (measured: single-forward wide+random and token-pipeline all pass).
    res_off = 0.0 if compact else -0.5
    add("ls-d-seed", compile_seed_rem(L, dim, a.QSC2, a.DREM, offset=res_off), True)
    decompose_clean("ls-d", a.DREM, a.DIV_RES)
    add("ls-m-seed", compile_seed_rem(L, dim, a.REM2, a.MREM, offset=res_off), True)
    decompose_clean("ls-m", a.MREM, a.MOD_RES)
    add("ls-finalize", compile_finalize(L, dim), True)
    return blocks, kdiv


def _recip_attn_ffn(L, dim) -> Dict[str, torch.Tensor]:
    """The recip-attn block's FFN is a no-op passthrough (its work is the baked
    sink attention head).  A single self-clearing zero unit keeps the spec valid."""
    global _ONE
    _ONE = L.ONE
    spec = _empty64(dim, 1)
    spec["W_up"][0, L.ONE] = S
    spec["W_gate"][0, L.ONE] = 0.0
    return _truncate(spec, 1, dim)


# ==========================================================================
# The RECIPROCAL SINK attention head (softmax1 1/b) — baked on the recip-attn
# block's self_attn.  8 PRE-SEEDED reserved-KV log-key rows (one per nibble j of
# (b-1)) score ``LOGQ_j`` against a per-nibble query lane; softmax's implicit BOS
# sink weight is then ``1/(1 + Σ_j 16^j·d_j) = 1/b``.  The log-key rows are seeded
# at model/execution INIT (position-independent), so the FIRST executed DIV works.
#
# Head layout (mirrors _bake_code_cam's slow-RoPE-lane keying):
#   * slow lane (half-1-j) : query = SINK_QGAIN·LOGQ_j ; log-key row j key = 1 there.
#     score_j = (q·k)/sqrt(hd) = SINK_QGAIN·LOGQ_j/sqrt(hd).  Pick SINK_QGAIN so this
#     equals LOGQ_j exactly (so softmax sees exp(LOGQ_j)=16^j·d_j).
#   * gate lane : query +BIG on ONE, -BIG on IS_RECIPQ (the fetch/query row) -> the
#     query self-row scores -BIG^2 and never wins the sink (else it is a 2nd sink@0).
#   * value : the SINK row (a dedicated content-free reserved token, IS_SINK=1)
#     carries value 1 on a value lane; o_proj routes it into RECIP -> RECIP = 1/b.
# ==========================================================================
SINK_QGAIN = None    # set per-build = sqrt(head_dim) so score_j == LOGQ_j


def bake_recip_sink_cam(attn, L, arch, head_idx=1):
    """Bake the reciprocal softmax1 sink head onto ``attn`` head ``head_idx``.

    8 reserved log-key rows (``LS_LOGKEY[j]=1``, ``LS_IS_RECIP_ROW=1``) + 1 sink row
    (``LS_IS_SINK=1``, ``LS_IS_RECIP_ROW=1``) are TOKENS the driver seeds after BOS.
    The div-query row (the last position) carries ``LS_LOGQ_j`` (from the ls-logq FFN)
    on the slow rotary lanes.  Scores (post 1/sqrt(hd) scale):
      * log-key row j : LOGQ_j = log(16^j·d_j)            -> exp = 16^j·d_j
      * sink row      : 0                                  -> exp = 1
      * every OTHER row: -P^2 (a huge penalty, IS_RECIP_ROW=0) -> exp ~ 0
    so the SINK weight = 1/(1 + Σ_j 16^j·d_j) = 1/b, copied into ``LS_RECIP``."""
    a = L.LOGSINK
    hd = arch.head_dim
    half = hd // 2
    base = head_idx * hd
    qw = attn.q_proj.weight
    kw = attn.k_proj.weight
    vw = attn.v_proj.weight
    ow = attn.o_proj.weight
    qgain = math.sqrt(hd)                       # so score_j = LOGQ_j exactly
    for j in range(8):
        lane = half - 1 - j                     # slowest rotary lanes (position-inv)
        qw[base + lane, a.LOGQ + j] = qgain     # query LOGQ_j
        kw[lane, a.LOGKEY + j] = 1.0            # log-key row j (one-hot indicator)
    # EXCLUDE every non-recip row: query +P on ONE ; key -P*(1 - IS_RECIP_ROW) =
    # -P*ONE + P*IS_RECIP_ROW.  Score = P*(-P + P*IS_RECIP_ROW) = -P^2 (non-recip) or
    # 0 (log-key / sink row).  Placed on a slow lane (RoPE ~ identity).
    gate_lane = half - 1 - 8
    P = BIG
    qw[base + gate_lane, L.ONE] = P
    kw[gate_lane, L.ONE] = -P
    kw[gate_lane, a.IS_RECIP_ROW] = P
    # value: the sink row carries value 1 (IS_SINK), routed into RECIP.
    vw[0, a.IS_SINK] = 1.0
    ow[a.RECIP, base + 0] = 1.0
