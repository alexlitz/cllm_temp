#!/usr/bin/env python3
r"""clever_fp64_whole_runtime.py — the WHOLE 39-op min-flop clever-VM runtime in
**fp64 WHOLE-VALUE** (ONE fp64 scalar per 32-bit value), as the head-to-head
counterpart to the deployed fp32 half-limb runtime (``Fp32LimbFullISAVM``).

THE POINT (task #963 PRIORITY 1 — apples-to-apples)
===================================================
The deployed coreutil CPU runtime is the fp32-LIMB ``Fp32LimbFullISAVM`` — every
32-bit value is carried as TWO 16-bit halves, and DIV/MOD is a 32-round half-limb
LONG DIVISION.  The fp64 whole-value machine instead carries each 32-bit value as
ONE fp64 scalar (fp64's 2^53 mantissa holds a 32-bit integer EXACTLY), and does
DIV/MOD with the §653 LOG-SINK (a softmax1 reciprocal sink + Newton/MAGIC floor +
±1 correction, ~11 "blocks" vs 32 long-division rounds).  This module wires that
fp64 whole-value datapath into the SAME deployed coreutil driver so the two are
measured HEAD-TO-HEAD on the identical programs (echo / wc), per-op + byte-exact.

THE DATAPATH (the lean BLOG_SPEC cells, fp64 whole-value)
=========================================================
* REGISTERS  PC/SP/BP/AX are each ONE fp64 scalar (the whole 32-bit value).
* MEMORY     an ADDRESS-SORTED O(log U) latest-write-wins CAM (the #961 read),
             keyed on the WHOLE 32-bit address as one fp64 scalar — NOT the
             O(steps) reverse scan of ``DirectCAMMemory``.  Byte-identical
             semantics (latest active write wins, ZFOD 0).
* ADD/SUB    §591 direct add, whole-value (fp64 exact < 2^53), mask via floor.
* MUL        §593 direct SwiGLU multiply on 16-bit HALVES (each half-product
             < 2^32 < 2^53 fp64-exact), place-value combined — the lean direct
             product, NOT the 8-limb radix-256 schoolbook.
* DIV/MOD    §653 LOG-SINK reciprocal (batched) — NOT the 32-round long division.
* BITWISE    bit-explosion per-bit §593 product (OR/AND/XOR), recombined.
* SHL/SHR    §597 place-value scale.
* CMP        signed 32-bit order (the §574 sign read, whole-value — now in the
             base CleverVM: the two's-complement where-fold at the fixed 2^31
             sign bit; byte-identical under the 8-bit fold).

Everything else (fetch, one-hot decode, the 40-way dispatch commit, the I/O
syscall boundary, the calling convention) is inherited UNCHANGED from
``FullISACleverVM`` — only the ARITHMETIC DATAPATH is swapped (fp64 whole-value +
log-sink div + direct mul + O(log U) CAM).  The coreutil driver installs the SAME
``CompilerABINeuralIO`` bridge and gates reg/mem L-inf==0 + stdout==gcc.

Golden 174ece66 / e50521f3 / 1c04c3fd untouched (NEW example file, off every
model build path).

Run:
    python examples/clever_fp64_whole_runtime.py --verify        # 39-op syscall byte-exact
    python examples/clever_fp64_whole_runtime.py --div-battery   # log-sink DIV/MOD L-inf=0
"""
from __future__ import annotations

import argparse
import bisect
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import torch

F = torch.nn.functional

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from . import isa
from .vm_runtime import SP_INIT, MASK8, ADJ, fp_mask
from .vm_fullisa import FullISACleverVM

_MASK32 = 0xFFFFFFFF
DT = torch.float64
MG = 2.0 ** 52                      # §555 MAGIC-floor constant (fp64 exact integer ceiling)

# --------------------------------------------------------------------------- #
# OPTIMIZER FLAGS (task-optdecomp, analysis/optimizer/optdecomp.py) — the
# decompiler-driven weight optimizer's LANDED passes, DEFAULT ON (all byte-
# exact gates PASS: div battery 20k + adversarial exact-quotient/small-divisor/
# byte-boundary lanes + 39-op syscalls + coreutils echo/wc/seq vs gcc).
# Set <FLAG>=0 to escape-hatch to the original construction (the flag-OFF
# branch IS the original code path, byte-identical):
#   C4_OPT_MAGIC_FOLD  the §555 MAGIC floor is REDUNDANT given the runtime's
#                      ``q.round()`` snap + the ±1 remainder correction (wave-2
#                      edge-patch finding #7): the fold replaces
#                      ``((qf-0.5)+MG)-MG`` + round() with ONE ``qf.round()``.
#                      By-redundancy (the ±1 correction restores every case the
#                      half-even tie of the MAGIC path rounds differently);
#                      gated on the full div battery + adversarial exact-
#                      quotient/small-divisor/byte-boundary batteries.
#   C4_OPT_MUL_LEAN    §593 per-bit product's neg node is dead by construction
#                      on the nonneg bit domain (silu(-SCALE*a) == 0 exactly).
# --------------------------------------------------------------------------- #
import os as _os


def _opt_flag(name: str) -> bool:
    return _os.environ.get(name, "1") != "0"


# =========================================================================== #
# §653 LOG-SINK reciprocal / divmod — BATCHED over the lane axis (one fp64
# scalar per value).  Mirrors c4_min.nibble_logsink_div.reciprocal_logsink (the
# authoritative 56,514/56,514 byte-exact reference) but vectorized so the per-op
# cost reflects the METHOD, not a python per-lane loop.  The reciprocal is the
# genuine softmax1 sink 1/(1+Σ e^{log(16^j d_j)}) = 1/b; the §555 MAGIC floor +
# ±1 correction make the full 32-bit range exact.
# =========================================================================== #
_POW16 = (16.0 ** torch.arange(8, dtype=DT))        # (8,) the log-key radix ladder
_NEG = -1e30


def reciprocal_logsink_batched(b: torch.Tensor) -> torch.Tensor:
    """softmax1 reciprocal sink = 1/b for a (B,) fp64 tensor of 32-bit divisors."""
    m = (b.round().to(torch.int64) - 1) & _MASK32                       # (b-1) & mask
    d = torch.stack([((m >> (4 * j)) & 0xF).to(DT) for j in range(8)], dim=-1)  # (B,8) nibbles
    pw = _POW16.to(b.device)
    logv = torch.where(d > 0, torch.log(pw * d), torch.full_like(d, _NEG))      # log-keys
    mx = torch.clamp(logv.max(dim=-1).values, min=0.0)                          # stable softmax
    denom = torch.exp(-mx) + torch.exp(logv - mx.unsqueeze(-1)).sum(dim=-1)
    return torch.exp(-mx) / denom                                               # = 1/b


def divmod_logsink_batched(a: torch.Tensor, b: torch.Tensor
                           ) -> Tuple[torch.Tensor, torch.Tensor]:
    """(q, r) = (a // b, a % b) for (B,) fp64 tensors, via the §653 log-sink.
    Returns fp64 tensors (the whole-value datapath representation)."""
    recip = reciprocal_logsink_batched(b)
    qf = a * recip
    if not _opt_flag("C4_OPT_MAGIC_FOLD"):
        q = ((qf - 0.5) + MG) - MG                      # §555 MAGIC floor (fp64 exact)
    else:
        # C4_OPT_MAGIC_FOLD=1: fold (§555 MAGIC floor + round snap) -> ONE round().
        # Byte-exact: the ±1 correction below restores the only divergent cases
        # (MAGIC's half-even tie at exact odd integers qf), proven on the battery
        # gate in analysis/optimizer/optdecomp.py (incl. adversarial exact-
        # quotient / small-divisor / byte-boundary lanes).
        q = qf.round()
    # The (x+MG)-MG magic rounds to nearest; for small x it can leave a ±0.5 fp
    # artifact (e.g. qf=0.2 -> q=-0.5).  The reference div_logsink immediately does
    # int(...) (truncation), so snap q to the nearest integer here — the ±1
    # correction below then makes it exact.  (This is the scalar reference's int()
    # applied to the batched tensor.)
    q = q.round()
    # ±1 remainder correction (ONE round) — with a genuine fp64 softmax1 sink the
    # reciprocal is ~48.8 correct bits (max rel-err 2.04e-15), so floor(a·recip) is
    # already within ±1 of the true quotient for the FULL 32-bit range; a SINGLE ±1
    # step then makes it exact.  Measured byte-exact over 2,041,370 cases (all small
    # divisors 1..4096 × max dividends + all byte-boundary divisors + all pow-2 + 2M
    # uniform random): W=0 FAILS (88 off-by-one), W=1 is BYTE-EXACT.  The 2nd round is
    # dead weight the fp64 mantissa makes unnecessary (NO Newton lift needed either —
    # the ~5e-7 residue that forced Newton is an in-model RoPE-phase artifact of the
    # neural-block build, absent in this fp64 sink).  The compare q*b vs a can exceed
    # 2^53, so the correction test is evaluated in int64 (exact) then fed back as fp64.
    ai = a.round().to(torch.int64); bi = b.round().to(torch.int64)
    for _ in range(1):
        qi = q.round().to(torch.int64)
        hi = qi * bi
        q = torch.where(hi > ai, q - 1.0, q)
        q = torch.where(hi + bi <= ai, q + 1.0, q)
    qi = q.round().to(torch.int64)
    r = (ai - qi * bi)
    zb = (b == 0.0)
    q = torch.where(zb, torch.zeros_like(q), q)
    r = torch.where(zb, ai, r)                      # div by 0 -> (0, a) (ISA 4.2)
    return q, (r & _MASK32).to(DT)


_S31, _W32 = 2.0 ** 31, 2.0 ** 32


def sign_magnitude_cell(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """(s, |x|) of a 32-bit word x in [0, 2^32): s = [x >= 2^31] (the §574 sign read),
    |x| = x + s*(2^32 - 2x).  2^31 (INT_MIN) maps to 2^31."""
    s = (x >= _S31).to(x.dtype)
    return s, x + s * (_W32 - 2.0 * x)


def sign_xor_cell(sa: torch.Tensor, sb: torch.Tensor) -> torch.Tensor:
    """sa XOR sb for 0/1 lanes: sa + sb - 2*sa*sb."""
    return sa + sb - 2.0 * sa * sb


def sign_restore_cell(y: torch.Tensor, n: torch.Tensor, mask: int) -> torch.Tensor:
    """(n ? -y : y) mod 2^32 for y in [0, 2^31], n in {0, 1}: y + n*(2^32 - 2y), then
    the value-width floor fold (2^32 -> 0)."""
    return fp_mask(y + n * (_W32 - 2.0 * y), mask)


def signed_divmod_cells(v: torch.Tensor, d: torch.Tensor, mask: int, unsigned_divmod
                        ) -> Dict[int, torch.Tensor]:
    """The signed DIV/MOD cells (see ``Fp64WholeFullISAVM._divmod_candidates``).
    ``unsigned_divmod(a, b) -> (q, r)`` is the unsigned cell on magnitudes."""
    sv, av = sign_magnitude_cell(v)
    sd, ad = sign_magnitude_cell(d)
    q, r = unsigned_divmod(av, ad)
    q = sign_restore_cell(q, sign_xor_cell(sv, sd), mask)
    r = sign_restore_cell(r, sv, mask)
    zero = (d == 0.0)
    q = torch.where(zero, torch.zeros_like(q), q)
    r = torch.where(zero, torch.zeros_like(r), r)
    return {isa.DIV: q, isa.MOD: r}


# =========================================================================== #
# §593 DIRECT MUL on 16-bit halves (lean — one direct product per half-chunk, NOT
# the 8-limb radix-256 schoolbook).  Each half a_i,b_j < 2^16 so a_i*b_j < 2^32 <
# 2^53 is fp64-EXACT; the 4 half-products place-value-combine to the 32-bit low
# product.  (The >2^32 high bits are masked off for a 32-bit MUL.)
# =========================================================================== #
def mul_direct_halves(a: torch.Tensor, b: torch.Tensor, mask: int) -> torch.Tensor:
    """(a*b) & mask via 4 direct 16-bit half-products (§593), fp64-exact low word."""
    H = 65536.0
    ai = a.round().to(torch.int64); bi = b.round().to(torch.int64)
    al = (ai & 0xFFFF).to(DT); ah = ((ai >> 16) & 0xFFFF).to(DT)
    bl = (bi & 0xFFFF).to(DT); bh = ((bi >> 16) & 0xFFFF).to(DT)
    # low 32 bits of the product: ll + (lh+hl)*2^16  (hh contributes only >2^32).
    p_ll = al * bl                         # < 2^32, exact
    p_lh = al * bh                         # < 2^32, exact
    p_hl = ah * bl                         # < 2^32, exact
    low = p_ll + (p_lh + p_hl) * H         # may exceed 2^53 for the carry; fold via int64
    li = low.round().to(torch.int64) & _MASK32
    return fp_mask(li.to(DT), mask)


# =========================================================================== #
# THE ADDRESS-SORTED O(log U) WHOLE-VALUE CAM — the #961 read technique on the
# fp64 whole-value datapath: keys are the WHOLE 32-bit address (one fp64 scalar,
# exact < 2^53), the live set is held sorted per lane, a read is ONE searchsorted
# bisect.  Byte-identical latest-write-wins semantics to DirectCAMMemory, but
# O(log U) per read (not the O(steps) reverse scan).
# =========================================================================== #
class SortedWholeCAMMemory:
    """fp64 whole-value address-sorted latest-write-wins CAM (the #961 read).

    WRITE = O(1) amortized, READ = O(log U) — the #965 O(U^2)->O(U log U) fix.
    ------------------------------------------------------------------------
    The authoritative store per lane is a ``dict`` addr->value (O(1) latest-write-wins
    insert/update, NO list shift).  The #961 ADDRESS-SORTED O(log U) searchsorted read
    is preserved on a LAZILY-REBUILT sorted key index: the index is (re)built from the
    dict only when a read follows new writes (a dirty flag), so a burst of U writes costs
    O(1) each + ONE O(U log U) sort at the next read, instead of the O(U) list ``.insert``
    per write (= O(U^2) per run).  Exact-match reads are byte-IDENTICAL (latest-write-wins
    / ZFOD-0) to the prior sorted-list CAM and to the reverse-scan ``DirectCAMMemory``;
    reads are unchanged semantically."""

    def __init__(self, B: int, device, dtype=DT):
        self.B = B
        self.device = device
        self.dtype = dtype
        self._map: List[Dict[int, int]] = [dict() for _ in range(B)]   # addr32 -> latest val
        self._key: List[List[int]] = [[] for _ in range(B)]            # lazily-sorted addr32
        self._dirty: List[bool] = [False] * B                          # map changed since sort?

    def write(self, addr: torch.Tensor, val: torch.Tensor, active: torch.Tensor):
        a32 = addr.round().to(torch.int64) & _MASK32
        v32 = val.round().to(torch.int64) & _MASK32
        act = active > 0.5
        for b in range(self.B):
            if not bool(act[b]):
                continue
            a = int(a32[b].item()); v = int(v32[b].item())
            m = self._map[b]
            if a not in m:
                self._dirty[b] = True                 # a NEW key invalidates the sorted index
            m[a] = v                                  # latest-write-wins, O(1), no list shift

    def read(self, query_addr: torch.Tensor) -> torch.Tensor:
        # O(log U) per-lane bisect over the (lazily-rebuilt) sorted live addresses;
        # byte-identical latest-write-wins / ZFOD-0 exact-match to the reverse-scan CAM.
        out = torch.zeros(self.B, dtype=self.dtype, device=self.device)
        q32 = query_addr.round().to(torch.int64) & _MASK32
        for b in range(self.B):
            m = self._map[b]
            if not m:
                continue
            if self._dirty[b]:
                self._key[b] = sorted(m.keys())       # ONE O(U log U) rebuild per write-burst
                self._dirty[b] = False
            keys = self._key[b]
            a = int(q32[b].item())
            pos = bisect.bisect_left(keys, a)          # O(log U) searchsorted
            if pos < len(keys) and keys[pos] == a:
                out[b] = float(m[a])
        return out


# =========================================================================== #
# THE fp64 WHOLE-VALUE FULL-ISA RUNTIME — inherits FullISACleverVM's control flow
# (fetch / one-hot decode / 40-way commit / I/O boundary / calling convention)
# and swaps ONLY the arithmetic datapath: O(log U) CAM + §653 log-sink DIV/MOD +
# §593 direct MUL.  Every register/memory value is ONE fp64 scalar.
# =========================================================================== #
class Fp64WholeFullISAVM(FullISACleverVM):
    """The min-flop clever VM's 39-op runtime on the fp64 WHOLE-VALUE datapath."""

    def __init__(self, code, B=1, device="cpu", mask=_MASK32,
                 files=None, stdin_bytes=b"", mem_init=None, neural_stdin=True):
        # force the whole-value fp64 datapath (one fp64 scalar per 32-bit value).
        super().__init__(code, B=B, device=device, mask=mask, files=files,
                         stdin_bytes=stdin_bytes, mem_init=None,
                         neural_stdin=neural_stdin, dtype=DT)
        # swap the O(steps) reverse-scan CAM for the O(log U) address-sorted one,
        # then (re-)seed the data segment into it (mem_init was deferred above).
        self.mem = SortedWholeCAMMemory(B, self.device, dtype=DT)
        if mem_init:
            one = torch.ones(B, dtype=DT, device=self.device)
            for addr, val in mem_init.items():
                a = torch.full((B,), float(addr), dtype=DT, device=self.device)
                vv = torch.full((B,), float(val & _MASK32), dtype=DT, device=self.device)
                self.mem.write(a, vv, one)

    # ---- POINTER-WRAP CELL on the SP/BP candidate channels (fix/fp64-horizon) ----
    #   The reference (abi.ref_trace_compiler_abi, c4.c at 32-bit words) keeps SP
    #   and BP as 32-bit words: every update is ``(...) & 0xFFFFFFFF``.  The
    #   machine used to leave them as unbounded fp64 integers (congruent mod 2^32,
    #   not equal), so an adversarial program (``ADJ -1; JMP 0``) walked SP past
    #   2^53 and lost exactness at step 4,194,305.  This cell folds every SP/BP
    #   candidate into [0, 2^32) with the SAME floor fold as every value channel
    #   (fp_mask, base 2^32 = the shared value-fold constant, no new stored
    #   constant): x - 2^32*floor(x/2^32), exact for |x| <= 2^53.  With SP, BP in
    #   [0, 2^32) before a step, every candidate is in [-2^34-8, 2^32+2^34], so the
    #   fold is exact and SP, BP stay in [0, 2^32) forever: no step horizon.  For
    #   every state whose SP/BP never leave [0, 2^32) (all programs the gates
    #   run) the fold is the identity, so behaviour there is unchanged.  Applied
    #   to the candidates (not after the commit) so every caller of
    #   ``_step_candidates`` -- CleverVM.step, the fused / graphed verify cells,
    #   the Doom lane verifier -- gets the same wrapped next state.
    @staticmethod
    def _wrap_ptr_candidates(cands):
        memo, out = {}, {}
        for k, t in cands.items():
            w = memo.get(id(t))
            if w is None:
                w = memo[id(t)] = fp_mask(t, _MASK32)
            out[k] = w
        return out

    def _step_candidates(self, op_f, imm_f):
        (nPC, nSP, nBP, nAX, wADDR, wVAL, wACT) = super()._step_candidates(op_f, imm_f)
        return (nPC, self._wrap_ptr_candidates(nSP), self._wrap_ptr_candidates(nBP),
                nAX, wADDR, wVAL, wACT)

    # ---- SIGNED §653 LOG-SINK DIV/MOD (version 3) ----
    def _divmod_candidates(self, v, d):
        """Signed (C, truncating) DIV / MOD on the 32-bit words v (popped) and d (AX),
        as three cells around the unchanged unsigned §653 log-sink divider:

          1. sign read + magnitude: s = [x >= 2^31] (the §574 sign fold the ordering
             compares use), |x| = x + s*(2^32 - 2x)  (2^31 maps to itself);
          2. the unsigned log-sink divmod on (|v|, |d|) — the version-2 cell as is;
          3. sign restore: q -> q + n*(2^32 - 2q) with n = s_v XOR s_d, r -> r +
             s_v*(2^32 - 2r), then the value-width floor fold (2^32 -> 0).

        Every intermediate is an integer below 2^33, exact in fp64.  d == 0 gives
        (0, 0) (ISA 4.2, unchanged); INT_MIN / -1 wraps to INT_MIN, INT_MIN % -1 = 0.
        At an 8-bit width every value is below 2^31, so this is the unsigned cell."""
        m = self.mask
        return signed_divmod_cells(fp_mask(v, m), fp_mask(d, m), m, divmod_logsink_batched)

    # ---- §593 DIRECT MUL (replaces the 8-limb radix-256 schoolbook) ----
    def _mul_candidate(self, a, b):
        """MUL = (a*b) & mask via the §593 direct 16-bit half-products (fp64-exact
        per half-chunk), NOT the 8-limb schoolbook."""
        return mul_direct_halves(a, b, self.mask)

    # ---- §593 bit-EXPLOSION BITWISE, VECTORIZED (replaces the 32-iter python
    #      bit-serial loop the parent FullISACleverVM runs every step — it was 74%
    #      of the fp64 per-step CPU cost).  SAME lean §593 bit-explosion mechanism as
    #      the fp64 ALU's BitExplodeBitwiseCell (AND=a·b, OR=a+b−a·b, XOR=a+b−2·a·b
    #      PER BIT via the §593 product, recombined by place-value 2^i), but the 32
    #      bits are EXPLODED + combined in ONE batched tensor op (shape (B,32)) — no
    #      python per-bit loop.  Byte-exact whole-value fp64. ----
    def _bitwise_candidates(self, a, b):
        m = self.mask
        nbits = int(m).bit_length()
        S = 1.0e6
        silu = F.silu
        ai = fp_mask(a, m).round().to(torch.int64)              # (B,)
        bi = fp_mask(b, m).round().to(torch.int64)
        shifts = torch.arange(nbits, device=ai.device)          # (nbits,)
        abits = ((ai.unsqueeze(-1) >> shifts) & 1).to(DT)       # (B,nbits) bit-explosion
        bbits = ((bi.unsqueeze(-1) >> shifts) & 1).to(DT)
        # §593 per-bit product — C4_OPT_MUL_LEAN (default ON) drops the
        # by-construction-dead neg node (silu(-S*bit) == 0 exactly on the nonneg
        # bit domain); =0 escape-hatches to the original 6-weight motif.
        if not _opt_flag("C4_OPT_MUL_LEAN"):
            prod = (silu(S * abits) + silu(-S * abits)) * bbits / S
        else:
            prod = silu(S * abits) * bbits / S
        pw = (2.0 ** shifts.to(DT))                             # place-value ladder
        out = {}
        for op, (ca, cb, cp) in (("OR", (1.0, 1.0, -1.0)),
                                 ("AND", (0.0, 0.0, 1.0)),
                                 ("XOR", (1.0, 1.0, -2.0))):
            rbits = ca * abits + cb * bbits + cp * prod          # per-bit result {0,1}
            out[getattr(isa, op)] = fp_mask((rbits * pw).sum(-1), m)   # §591 recombine
        return out

    # ---- WIDTH-AWARE JSR RETURN ADDRESS + WIDTH-AWARE SIGNED CMP: both now live
    #      in the BASE CleverVM._step_candidates (the W-A6 G3/G4 fixes) — the JSR
    #      return address is masked to the register width (a hard 0xFF byte mask
    #      truncated it for code images >= 256 instructions) and the ordering
    #      compares fold two's-complement at the fixed 2^31 sign bit (the c4/gcc
    #      signed int order; the identity below 2^31 keeps the 8-bit fold's
    #      unchanged unsigned byte order).  The override that used to live here
    #      computed exactly these two and is deleted — the deployed machine
    #      inherits the fixed base unchanged (byte-identical at both widths). ----


# =========================================================================== #
# BYTE-EXACT GATES
# =========================================================================== #
def verify_div_battery(n=20000, seed=963) -> dict:
    """The §653 log-sink DIV/MOD battery, L-inf=0 vs python //,% over the full
    32-bit range incl. powers-of-two + byte-boundary + small divisors."""
    rng = np.random.default_rng(seed)
    a = torch.from_numpy(rng.integers(0, 1 << 32, n, dtype=np.int64)).to(DT)
    b = torch.from_numpy(rng.integers(1, 1 << 32, n, dtype=np.int64)).to(DT)
    b[:32] = torch.tensor([1 << k for k in range(32)], dtype=DT)
    b[40:50] = torch.tensor([1, 2, 3, 7, 10, 100, 1000,
                             0x01000000, 0x01FFFFFF, 0xFFFFFFFF], dtype=DT)
    q, r = divmod_logsink_batched(a, b)
    ai = a.to(torch.int64); bi = b.to(torch.int64)
    dq = int((q.to(torch.int64) - ai // bi).abs().max())
    dr = int((r.to(torch.int64) - ai % bi).abs().max())
    return {"n": n, "div_linf": dq, "mod_linf": dr, "byte_exact": dq == 0 and dr == 0}


def verify_syscalls_fp64(device="cpu", stdin_bytes=b"HELLO", files=None,
                         B=1, max_steps=100000) -> dict:
    """Run the 39-op syscall program on the fp64 whole-value runtime; gate reg/mem/
    stdout/toolcalls L-inf==0 vs the semantic reference oracle."""
    from .vm_fullisa import (
        _build_syscall_program_items, _build_syscall_data, LibSubroutineLinker,
        _items_to_ref_opcodes, ref_state_trace_syscalls)
    if files is None:
        files = {"greet.txt": b"HELWO-from-file"}
    items = _build_syscall_program_items()
    data = _build_syscall_data()
    neural_code = LibSubroutineLinker.link(items)

    vm = Fp64WholeFullISAVM(neural_code, B=B, device=device, mask=_MASK32,
                            files=dict(files), stdin_bytes=stdin_bytes,
                            mem_init=data, neural_stdin=True)
    steps = 0
    while steps < max_steps and not bool(vm.halted[0]):
        vm.step(); steps += 1
    ax = int(vm.AX[0].round().item()) & _MASK32
    sp = int(vm.SP[0].round().item()); bp = int(vm.BP[0].round().item())
    shim = Fp64WholeFullISAVM._CAMemShim(vm)

    ref_code = _items_to_ref_opcodes(items)
    ref_trace, ref_mem, ref_ops, ref_runner = ref_state_trace_syscalls(
        ref_code, max_steps=max_steps, mask=_MASK32,
        files=dict(files), stdin_bytes=stdin_bytes, mem_init=dict(data))
    rf = ref_trace[-1]
    reg_linf = max(abs(ax - (rf["ax"] & _MASK32)), abs(sp - rf["sp"]), abs(bp - rf["bp"]))
    mem_linf = 0
    for addr in sorted(ref_mem.keys()):
        rv = ref_mem[addr] & _MASK32
        gv = shim.load_int(addr, 4)
        if gv != rv:
            mem_linf = max(mem_linf, abs(int(gv) - int(rv)))
    stdout_ok = bytes(vm.io.stdout) == bytes(ref_runner.stdout)
    ok = reg_linf == 0 and mem_linf == 0 and stdout_ok
    return {"steps": steps, "register_linf": reg_linf, "memory_linf": mem_linf,
            "stdout_exact": stdout_ok, "byte_exact": ok,
            "final_ax": ax, "stdout": bytes(vm.io.stdout).decode("latin-1")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--div-battery", action="store_true")
    ap.add_argument("--n", type=int, default=20000)
    args = ap.parse_args()
    if not (args.verify or args.div_battery):
        args.verify = args.div_battery = True

    allok = True
    if args.div_battery:
        print("=" * 88)
        print("§653 LOG-SINK DIV/MOD battery (fp64 whole-value, batched) — L-inf=0 vs //,%")
        print("=" * 88)
        r = verify_div_battery(args.n)
        print(f"  n={r['n']:,}  DIV L-inf={r['div_linf']}  MOD L-inf={r['mod_linf']}  "
              f"-> {'BYTE-EXACT' if r['byte_exact'] else 'FAIL'}")
        allok = allok and r["byte_exact"]
    if args.verify:
        print("\n" + "=" * 88)
        print("39-OP SYSCALL PROGRAM on the fp64 WHOLE-VALUE runtime — byte-exact vs reference")
        print("=" * 88)
        r = verify_syscalls_fp64(device="cpu", B=1)
        print(f"  steps={r['steps']}  register L-inf={r['register_linf']}  "
              f"memory L-inf={r['memory_linf']}  stdout={'exact' if r['stdout_exact'] else 'DIFF'}")
        print(f"  final AX={r['final_ax']}  stdout={r['stdout']!r}  "
              f"-> {'BYTE-EXACT' if r['byte_exact'] else 'FAIL'}")
        allok = allok and r["byte_exact"]
    print("\n" + "=" * 88)
    print(f"VERDICT: fp64 whole-value runtime (§653 log-sink div + §593 direct mul + "
          f"O(log U) CAM) -> {'ALL BYTE-EXACT' if allok else 'FAIL'}")
    print("  golden 174ece66/e50521f3/1c04c3fd untouched (off every model build path).")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())
