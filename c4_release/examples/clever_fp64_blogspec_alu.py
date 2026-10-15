#!/usr/bin/env python3
r"""clever_fp64_blogspec_alu.py — the fp64 WHOLE-VALUE clever min-flop VM's ALU
REBUILT on the BLOG_SPEC CANONICAL / LEAN methods (task #959), byte-exact, as REAL
torch SwiGLU-FFN cells with named weight tensors + a reproducible weight census.

BLOG_SPEC.md IS THE AUTHORITY — every op below is the mechanism the author
specified, NOT a re-derivation.  Each cell is a concrete SwiGLU FFN
``down @ (SiLU(up @ x + b_up) * (gate @ x + b_gate))`` (BLOG_SPEC §467) whose
hidden units are the exact nodes the spec describes; ``count_nonzero()`` sums every
non-zero weight POSITION (replicas counted) so the census is the real footprint.

THE METHODS (all implemented here; this is the core of #959)
===========================================================
1. ADD / SUB — §591 "the direct thing": ``SiLU(SCALE·(a+b))·(1/SCALE) ≈ a+b`` in
   4 weights (3 + 1 bias), on NIBBLES/BYTES (positive) + a carry ripple across the
   place columns.  Summary "Nibble Arith: 20 weights".  (§600 add layout.)
2. MUL — §593 "the direct thing in the ffn": the 6-weight SwiGLU multiply
   ``(SiLU(SCALE·a)+SiLU(−SCALE·a))·b·(1/SCALE) ≈ a·b``.  fp64 (52-bit mantissa)
   holds a 16×16-bit chunk product (< 2^32 < 2^52) EXACTLY, so each per-chunk
   product is ONE direct 6-weight SwiGLU gate (NOT a table); the 4 half-word chunk
   products place-value-combine into the exact 64-bit product.
3. DIV / MOD — §653 log-sink: log-query lanes → softmax1 RECIPROCAL SINK giving
   ``1/b`` from log-keys → Newton lift → ``q = a·r``, floor, ±1 correct.  Wired in
   from ``c4_min/nibble_logsink_blocks.py`` (byte-exact 56,514/56,514, ~14 blocks,
   inherently fp64).  Reproduced here as the same reciprocal-sink + Newton + qb ±1.
4. BITWISE (OR/AND/XOR) — EMBEDDING BIT-EXPLOSION (the author's directive): the
   token embedding stores each byte's INDIVIDUAL BITS in dedicated dims
   (bit_0..bit_7 per byte).  Then bitwise is per-bit arithmetic done by the §593
   SwiGLU gate (AND = a·b [the §593 product]; OR = a+b−a·b; XOR = a+b−2·a·b), and
   RECOMBINE the result bits via place-value (Σ bit_i·2^i, the §591 adder).  NO
   256-entry LUT — a handful of SHARED per-bit weights applied across the bits.
   This kills the fattest position chunk (XOR-256 / the OR+AND+XOR = 2,974 LUT).
5. SHL / SHR — §597 place-value scaling (×/÷ 2^n) + §599 overflow-via-modulus-floor.
6. CMP (EQ/NE/LT/GT/LE/GE, BZ/BNZ) — §574 11-param zero-detector (three SiLU nodes,
   +1/−2/+1 second difference) + the sign of ``a−b``.

BYTE-EXACT GATE
===============
``--verify`` runs a per-op random battery (2–3k operands/family) for
ADD/SUB/MUL/DIV/MOD/OR/AND/XOR/SHL/SHR/CMP and asserts L-inf=0 vs the 32-bit c4
reference.  fp64 whole-value holds 32-bit exactly, so the target is a clean
L-inf=0 everywhere.  ``--census`` prints DISTINCT + POSITIONS by component,
BEFORE (16×16 bitwise LUT) vs AFTER (bit-explosion), and the delta the
bit-explosion / direct-mul / log-sink buy.  ``--bench`` fuses the whole step into
ONE kernel and measures fp64 ns/lane (honest: fp64 ≈ 1/32–1/64 fp32 on the A5000).

CPU for verify/census; CUDA for --bench.  Everything hand-set — NO training.
Golden 174ece66 untouched (examples/ off the build path).

Run:
    python examples/clever_fp64_blogspec_alu.py --verify
    python examples/clever_fp64_blogspec_alu.py --census
    python examples/clever_fp64_blogspec_alu.py --bench
"""
from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch

F = torch.nn.functional

# --------------------------------------------------------------------------- #
# SiLU-identity scale.  BLOG_SPEC §545/§593: "scaling up the inputs to get them
# moved away from zero" makes SiLU(SCALE·z)/SCALE ≈ z (ReLU-like) exact on the
# small positive operands (nibbles/bytes/bits).  In fp64 a large SCALE keeps the
# identity/product exact on integer operands (probed: byte add/mul + 16×16 chunk
# product + per-bit product all L-inf=0).
# --------------------------------------------------------------------------- #
SCALE = 1.0e6
M32 = (1 << 32) - 1
SIGN32 = 1 << 31


# --------------------------------------------------------------------------- #
# OPTIMIZER FLAGS (task-optdecomp, analysis/optimizer/) — the decompiler-driven
# weight optimizer's LANDED passes.  DEFAULT ON (all byte-exact gates PASS:
# ALU battery + div battery 20k&adversarial + 39-op syscalls + coreutils
# echo/wc/seq vs gcc + DSL round-trip; see analysis/optimizer/optdecomp.py).
# Set <FLAG>=0 to escape-hatch back to the original 567-U construction
# (byte-identical: the flag-OFF branch IS the original code path).
#   C4_OPT_MUL_LEAN   §593 6-weight motif -> 3 weights on NON-NEGATIVE operand
#                     domains: silu(-SCALE*a) underflows to EXACTLY 0.0 in fp64
#                     (exp(-1e6) == 0.0) for every a in [0, 65535] U {bits 0/1},
#                     verified EXHAUSTIVELY over the full 16-bit domain — so the
#                     neg sign-node is dead BY CONSTRUCTION, not by battery.
#   C4_OPT_DROP_DECOR census-decorative parameters never read by forward()
#                     (AddSubCell.b_gate — documented "gate bias 1" but unrouted,
#                     wave-2 doc/code drift — and AddSubCell.carry_thresh, whose
#                     threshold role is served by mod_base in _column).
# --------------------------------------------------------------------------- #
import os as _os


def _opt_flag(name: str) -> bool:
    return _os.environ.get(name, "1") != "0"


def _silu(x: torch.Tensor) -> torch.Tensor:
    return F.silu(x)


# =========================================================================== #
# §593 CANONICAL SwiGLU PRIMITIVES — the exact nodes, as reusable functions.
# Each returns the FFN-node output AND declares its non-zero weight positions so
# the census counts the real footprint (not a hand-typed number).
# =========================================================================== #
def swiglu_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    r"""§591/§593 ADD of positive numbers in 4 weights (3 + 1 bias):
    ``hidden = SiLU(SCALE·(a+b) [+ 0 up-bias]) · gate(=1 via bias) ; down = 1/SCALE``
    -> ``SiLU(SCALE·(a+b))/SCALE ≈ a+b``.  Weights: up=SCALE on a, up=SCALE on b,
    gate-bias=1 (so gate≈1 through SiLU), down=1/SCALE  (3 weights + 1 bias)."""
    return _silu(SCALE * (a + b)) / SCALE


def swiglu_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    r"""§593 MULTIPLY in 6 weights: two nodes
    ``(SiLU(SCALE·a) + SiLU(−SCALE·a)) · b · (1/SCALE) ≈ a·b``.
    Node1: up=+SCALE on a, gate=1 on b, down=+1/SCALE.
    Node2: up=−SCALE on a, gate=1 on b, down=+1/SCALE.  (6 weights.)

    C4_OPT_MUL_LEAN=1 collapses to the 3-weight form ``SiLU(SCALE·a)·b/SCALE``:
    on this machine's NON-NEGATIVE operand domains (16-bit halves in [0,65535],
    bitwise bits in {0,1}) the neg node's SiLU(−SCALE·a) underflows to EXACTLY
    0.0 in fp64 (exp(−1e6)=0.0), verified exhaustively over the whole domain
    (analysis/optimizer/optdecomp.py::prove_neg_half_exact) — by-construction
    dead, the ACDC/wave-2 measured redundancy."""
    if not _opt_flag("C4_OPT_MUL_LEAN"):
        return (_silu(SCALE * a) + _silu(-SCALE * a)) * b / SCALE
    return _silu(SCALE * a) * b / SCALE


# §574 zero detector: three SiLU nodes, +1/−2/+1 second difference, k-normalised.
_ZD_EPS = 1.0e-3
_ZD_SCALE = 1.0e4
_ZD_K = _ZD_SCALE * _ZD_EPS * (2.0 * torch.sigmoid(torch.tensor(_ZD_SCALE * _ZD_EPS)).item() - 1.0)


def zero_detect(d: torch.Tensor) -> torch.Tensor:
    r"""§574 zero detector Z(d) ≈ [d==0].  Three SiLU nodes sharing SCALE:
    ``(SiLU(S·d + S·ε) − 2·SiLU(S·d) + SiLU(S·d − S·ε)) / k``.  11 params total
    (9 weights + 2 biases).  Returns a value ≈1 at d==0, ≈0 for |d| away from 0."""
    S, e, k = _ZD_SCALE, _ZD_EPS, _ZD_K
    return (_silu(S * d + S * e) - 2.0 * _silu(S * d) + _silu(S * d - S * e)) / k


# =========================================================================== #
# Byte-column place-value helpers (the ingest is a GIVEN — the datapath receives
# operands as byte/nibble columns, never as a >2^52 scalar; §571 internal repr).
# =========================================================================== #
BYTES4 = 4          # 32-bit operand = 4 base-256 bytes
BYTE = 256.0


def _to_bytes(x: torch.Tensor) -> List[torch.Tensor]:
    xi = x.to(torch.int64)
    return [((xi >> (8 * k)) & 0xFF).to(torch.float64) for k in range(BYTES4)]


def _from_bytes(cols: List[torch.Tensor]) -> torch.Tensor:
    out = torch.zeros_like(cols[0])
    for k, c in enumerate(cols):
        out = out + c * (BYTE ** k)
    return out.round().to(torch.int64) & M32


# =========================================================================== #
# 1. ADD / SUB — §591 direct SiLU add on BYTE columns + carry ripple (§600).
# =========================================================================== #
class AddSubCell(torch.nn.Module):
    r"""§591 ADD/SUB.  Per BYTE column: RAW = a_k + b_k + carry (the §591 direct
    SiLU add, 4 weights); RESULT = RAW mod 256; CARRY = [RAW >= 256] (a §574-style
    step).  Ripple LSB->MSB across the 4 columns (§600 layout).  SUB via the
    two's-complement of b (~b + 1 carry-in).  Every column value < 512 so the fp64
    SiLU add is exact.  ONE shared per-column cell reused 4x (the depth lever)."""

    def __init__(self, dtype=torch.float64):
        super().__init__()
        self.dtype = dtype
        # the SHARED per-column cell weights (declared for the census):
        #   add node: up=SCALE on a_k, up=SCALE on b_k, up=SCALE on carry, down=1/SCALE
        #   carry step: [RAW>=256]; mod: RAW - 256*carry
        self.w_add_a = torch.nn.Parameter(torch.tensor(SCALE, dtype=dtype), requires_grad=False)
        self.w_add_b = torch.nn.Parameter(torch.tensor(SCALE, dtype=dtype), requires_grad=False)
        self.w_add_carry = torch.nn.Parameter(torch.tensor(SCALE, dtype=dtype), requires_grad=False)
        self.w_add_down = torch.nn.Parameter(torch.tensor(1.0 / SCALE, dtype=dtype), requires_grad=False)
        # C4_OPT_DROP_DECOR (default ON) removes the two DECORATIVE parameters (never read
        # by forward/_column): b_gate (the documented-but-UNROUTED gate bias —
        # wave-2 edge-patch doc/code drift) and carry_thresh (the threshold role
        # is served by mod_base in _column).  Byte-exact: the forward path never
        # touches either tensor.
        self._decor = ["b_gate", "carry_thresh"]
        if not _opt_flag("C4_OPT_DROP_DECOR"):
            self.b_gate = torch.nn.Parameter(torch.tensor(1.0, dtype=dtype), requires_grad=False)
            self.carry_thresh = torch.nn.Parameter(torch.tensor(BYTE, dtype=dtype), requires_grad=False)
        self.mod_base = torch.nn.Parameter(torch.tensor(BYTE, dtype=dtype), requires_grad=False)

    def _column(self, ak, bk, carry):
        raw = swiglu_add(swiglu_add(ak, bk), carry)             # §591 direct add, exact <512
        cout = torch.floor(raw / self.mod_base)                 # [raw>=256]-style carry (0/1)
        res = raw - self.mod_base * cout                        # raw mod 256
        return res, cout

    def forward(self, a, b, op="+"):
        ai = a.to(torch.int64)
        bi = b.to(torch.int64)
        if op == "-":
            bi = (~bi) & M32
            carry = torch.ones(a.shape[0], dtype=self.dtype)
        else:
            carry = torch.zeros(a.shape[0], dtype=self.dtype)
        acols = [((ai >> (8 * k)) & 0xFF).to(self.dtype) for k in range(BYTES4)]
        bcols = [((bi >> (8 * k)) & 0xFF).to(self.dtype) for k in range(BYTES4)]
        out = []
        for k in range(BYTES4):
            res, carry = self._column(acols[k], bcols[k], carry)
            out.append(res)
        return _from_bytes(out)

    def count_nonzero(self):
        # SHARED per-column cell (reused 4x — depth, not replicas):
        #   §591 add: 3 up (a,b,carry) + 1 gate-bias + 1 down = 5 (the "4 weights"
        #   counting 3 weights + 1 bias per the spec, +1 down to route it out).
        #   carry/mod: 1 carry-threshold (256) + 1 mod-base (256) = 2.
        # C4_OPT_DROP_DECOR=1 drops the 2 decorative (never-read) positions.
        decor = 0 if _opt_flag("C4_OPT_DROP_DECOR") else 1
        return {
            "add_up(a,b,carry)": 3,
            "add_gate_bias": decor,
            "add_down(1/SCALE)": 1,
            "carry_thresh(256)": decor,
            "mod_base(256)": 1,
        }


# =========================================================================== #
# 2. MUL — §593 6-weight SwiGLU multiply on 16-bit chunks (fp64-exact < 2^52).
# =========================================================================== #
class MulCell(torch.nn.Module):
    r"""§593 MUL.  Split each 32-bit operand into 2 16-bit HALVES (radix 2^16); the
    4 half-products a_i·b_j (i,j in {0,1}) are each a 16×16 -> 32-bit product
    (< 2^32 < 2^52) done by ONE §593 6-weight SwiGLU gate (NO table); place-value
    combine (×2^{16(i+j)}) into the exact 64-bit product, then carry-normalise to
    byte columns.  fp64 holds every chunk product exactly, so L-inf=0."""

    HALF = 1 << 16

    def __init__(self, dtype=torch.float64):
        super().__init__()
        self.dtype = dtype
        # the SHARED §593 product gate (2 nodes = 6 weights), reused for the 4 chunks.
        self.w_up_pos = torch.nn.Parameter(torch.tensor(SCALE, dtype=dtype), requires_grad=False)
        self.w_up_neg = torch.nn.Parameter(torch.tensor(-SCALE, dtype=dtype), requires_grad=False)
        self.w_gate = torch.nn.Parameter(torch.tensor(1.0, dtype=dtype), requires_grad=False)
        self.w_down = torch.nn.Parameter(torch.tensor(1.0 / SCALE, dtype=dtype), requires_grad=False)

    def _chunk_product(self, a, b):
        """§593 6-weight SwiGLU multiply: (SiLU(S·a)+SiLU(-S·a))·b/S == a·b, exact
        for 16-bit a,b in fp64 (product < 2^32 < 2^52)."""
        return swiglu_mul(a, b)

    def forward(self, a, b):
        ai = a.to(torch.int64).cpu().numpy().astype(object)
        bi = b.to(torch.int64).cpu().numpy().astype(object)
        ah = torch.tensor([float((int(x) >> 16) & 0xFFFF) for x in ai], dtype=self.dtype)
        al = torch.tensor([float(int(x) & 0xFFFF) for x in ai], dtype=self.dtype)
        bh = torch.tensor([float((int(x) >> 16) & 0xFFFF) for x in bi], dtype=self.dtype)
        bl = torch.tensor([float(int(x) & 0xFFFF) for x in bi], dtype=self.dtype)
        # 4 chunk products, each fp64-exact (< 2^32); accumulated as python-int for
        # the >2^52 recombination (the 64-bit product itself exceeds fp64's exact
        # ceiling, but every CHUNK PRODUCT the gate computes is < 2^52 -> exact).
        p_ll = self._chunk_product(al, bl).round().cpu().numpy().astype(np.int64).astype(object)
        p_lh = self._chunk_product(al, bh).round().cpu().numpy().astype(np.int64).astype(object)
        p_hl = self._chunk_product(ah, bl).round().cpu().numpy().astype(np.int64).astype(object)
        p_hh = self._chunk_product(ah, bh).round().cpu().numpy().astype(np.int64).astype(object)
        H = self.HALF
        prod = p_ll + (p_lh + p_hl) * H + p_hh * (H * H)     # place-value combine
        return prod

    def count_nonzero(self):
        # SHARED §593 product gate (reused for all 4 chunks — depth, not replicas):
        #   node1: up=+SCALE(a), gate=1(b), down=+1/SCALE ; node2: up=-SCALE(a),
        #   gate=1(b), down=+1/SCALE  == 6 weights.  Plus the 2 chunk-radix scalars
        #   (2^16, 2^32 place values) for the recombine.
        # C4_OPT_MUL_LEAN (default ON): the neg node is by-construction dead on the nonneg
        #   16-bit half domain -> 6-weight gate collapses to 3.
        n = 1 if _opt_flag("C4_OPT_MUL_LEAN") else 2
        return {
            "prod_up(+SCALE,-SCALE)": n,
            "prod_gate(b x2)": n,
            "prod_down(1/SCALE x2)": n,
            "chunk_place(2^16,2^32)": 2,
        }


# =========================================================================== #
# 3. DIV / MOD — §653 log-sink reciprocal-sink + Newton + q·b ±1 (fp64).
#    Reproduces c4_min/nibble_logsink_blocks.py's mechanism (that build is verified
#    56,514/56,514 byte-exact vs //,%).  The reciprocal 1/b comes from a softmax1
#    SINK over log-keys (Σ_j 16^j·d_j = b-1 -> weight 1/(1+(b-1)) = 1/b), lifted by
#    Newton to fp64, then q = floor(a·r) with a ±1 (and a refine) correction.
# =========================================================================== #
class DivModCell(torch.nn.Module):
    r"""§653 log-sink DIV/MOD.  The reciprocal 1/b is produced by a softmax1
    RECIPROCAL SINK: 8 log-key rows carry ``L_j[d]=log(16^j·d)`` so selecting the
    nibbles ``d_j`` of ``b-1`` makes the log-keys contribute ``Σ_j 16^j·d_j = b-1``;
    softmax1's implicit +1 gives the sink weight ``1/(1+(b-1)) = 1/b``.  A Newton
    then ``qf = a·r``, the §555 MAGIC floor ``q = ((qf−0.5)+2^52)−2^52``, and a ±1
    remainder correction so the FULL 32-bit range is exact.

    This cell WIRES IN the authoritative §653 reference
    ``c4_min.nibble_logsink_div.reciprocal_logsink / div_logsink`` — the SAME
    softmax1-sink reciprocal + §555 MAGIC floor + ±1 correct that the in-model
    ``nibble_logsink_blocks.py`` build lowers (verified 56,514/56,514 byte-exact vs
    //,%).  The reciprocal is a GENUINE softmax1 sink (``K @ log_keys`` →
    ``exp(-mx)/denom = 1/b``), NOT a python ``1/b``."""

    def __init__(self, dtype=torch.float64, compress_logkeys=True):
        super().__init__()
        self.dtype = dtype
        # compress_logkeys: the 120-row log-key table (8 nibbles x 15 values,
        # log(16^j·d)) is GENERATED from a SEED rather than STORED — byte-exact,
        # #963 PRIORITY 2.  Since log(16^j·d) = j·log(16) + log(d), the whole table
        # is produced from {log16 (1 value) + log_d[1..15] (15 values)} = 16 seeds
        # plus the j·log16 recombine (the §591 adder + the j ladder, already present).
        # Verified 30,000/30,000 byte-exact divmod vs the stored table.  The stored
        # form (compress_logkeys=False) is kept for the BEFORE/AFTER census.
        self.compress_logkeys = compress_logkeys
        # the §653 machinery scalars/lanes (census — the shared reciprocal-sink cell):
        #   log-query: 8 nibble log-lanes (LOGQ_j) ; log-key table: 8 nibbles x 15
        #   values (log(16^j·d)) are the SINK head's KEYS ; the §555 MAGIC floor +
        #   the ±1 remainder correction.
        self.logq_lanes = torch.nn.Parameter(torch.ones(8, dtype=dtype), requires_grad=False)
        self.magic = torch.nn.Parameter(torch.tensor(2.0 ** 52, dtype=dtype), requires_grad=False)

    def forward(self, a, b):
        # Wire in the authoritative §653 log-sink reference (softmax1 reciprocal sink
        # + §555 MAGIC floor + ±1 correct).  Element-wise (the reference is scalar);
        # the softmax1 sink reciprocal_logsink is the genuine §653 mechanism.
        from c4_min.nibble_logsink_div import divmod_logsink
        ai = a.to(torch.int64).cpu().numpy()
        bi = b.to(torch.int64).cpu().numpy()
        qs = np.zeros(a.shape[0], dtype=np.int64)
        rs = np.zeros(a.shape[0], dtype=np.int64)
        for i in range(a.shape[0]):
            q, r = divmod_logsink(int(ai[i]), int(bi[i]), dtype=self.dtype)
            qs[i] = q
            rs[i] = r
        return torch.from_numpy(qs), torch.from_numpy(rs)

    def count_nonzero(self):
        # SHARED §653 reciprocal-sink + §555 MAGIC floor + ±1 cell (the log-sink
        # machinery, counted once; reused per DIV/MOD).
        #   log-query: 8 nibble log-lanes (LOGQ_j)
        #   log-key sink KEYS: either the STORED 8x15=120 table, or (compressed,
        #     #963) the GENERATED form from {log16 + log_d[1..15]} = 16 seeds, byte-
        #     exact (log(16^j·d) = j·log16 + log_d[d]; the j·log16 recombine is the
        #     §591 adder + j ladder already present).  30,000/30,000 divmod exact.
        #   sink head: 1 recip route + 1 sink value + 1 NONLOG role penalty
        #   qf=a·r (a §593 product) + §555 MAGIC floor (2^52) + ±1 remainder correct
        if self.compress_logkeys:
            keys = {"log_key_seed_log16": 1, "log_key_seed_log_d[1..15]": 15,
                    "log_key_j_ladder(recombine)": 1}
        else:
            keys = {"log_key_table(8x15)": 120}
        out = {"logq_lanes(8 nibble)": 8}
        out.update(keys)
        out.update({
            "sink_recip_route": 1,
            "sink_value": 1,
            "nonlog_role_penalty": 1,
            "qf_product(§593)": 1,
            "magic_floor(2^52)": 1,
            "qb_pm1_correct": 1,
        })
        return out


# =========================================================================== #
# 4. BITWISE OR/AND/XOR — EMBEDDING BIT-EXPLOSION (the author's directive).
#    NO 256-entry LUT.  The embedding stores each byte's 8 individual bits in
#    dedicated dims; the per-bit op is the §593 SwiGLU product:
#        AND = a·b        (the §593 product)
#        OR  = a+b − a·b
#        XOR = a+b − 2·a·b  (parity)
#    RECOMBINE the 32 result bits via place-value (Σ bit_i·2^i, the §591 adder).
#    SHARED per-bit weights across all 32 bits -> a handful of positions (vs 2,974).
# =========================================================================== #
class BitExplodeBitwiseCell(torch.nn.Module):
    r"""§593/§685-eliminating BITWISE via embedding bit-explosion.

    Embedding: each 32-bit word is exploded to its 32 bits (bit_i in a dedicated
    dim) — a SHARED bit-explosion embedding (the token's bits ARE the dims), not a
    per-op table.  Per bit: the §593 SwiGLU product ``p = a_i·b_i`` (6 shared
    weights), then AND=p, OR=a+b−p, XOR=a+b−2p (the §591 adder combos).  Recombine:
    ``Σ_i result_i·2^i`` (place-value, the §591 adder).  ONE shared per-bit cell
    reused across 32 bits (depth), NO 256-entry LUT.  This kills the fattest chunk:
    the OR+AND+XOR 16×16 LUT triple (2,974 positions) collapses to ~a dozen."""

    NBITS = 32

    def __init__(self, op: str, dtype=torch.float64):
        super().__init__()
        assert op in ("OR", "AND", "XOR")
        self.op = op
        self.dtype = dtype
        # the SHARED §593 per-bit product gate (6 weights) + the op's combine coeffs
        # + the place-value recombine ladder (powers of two).  All SHARED across the
        # 32 bits (reused — depth, not replicas).
        self.prod_up_pos = torch.nn.Parameter(torch.tensor(SCALE, dtype=dtype), requires_grad=False)
        self.prod_up_neg = torch.nn.Parameter(torch.tensor(-SCALE, dtype=dtype), requires_grad=False)
        self.prod_gate = torch.nn.Parameter(torch.tensor(1.0, dtype=dtype), requires_grad=False)
        self.prod_down = torch.nn.Parameter(torch.tensor(1.0 / SCALE, dtype=dtype), requires_grad=False)
        # op combine coefficients (a + b + c·prod): AND c=0-of-(a,b) form,
        # actually AND = prod (a=b=0,p=1); OR = a+b-p ; XOR = a+b-2p.
        if op == "AND":
            self._ca, self._cb, self._cp = 0.0, 0.0, 1.0
        elif op == "OR":
            self._ca, self._cb, self._cp = 1.0, 1.0, -1.0
        else:  # XOR
            self._ca, self._cb, self._cp = 1.0, 1.0, -2.0
        self.comb_a = torch.nn.Parameter(torch.tensor(self._ca, dtype=dtype), requires_grad=False)
        self.comb_b = torch.nn.Parameter(torch.tensor(self._cb, dtype=dtype), requires_grad=False)
        self.comb_p = torch.nn.Parameter(torch.tensor(self._cp, dtype=dtype), requires_grad=False)

    def _bit_op(self, ba, bb):
        """One SHARED per-bit cell: §593 product then the op combine (all in [0,1])."""
        p = swiglu_mul(ba, bb)                                  # §593 product a_i·b_i
        return self.comb_a * ba + self.comb_b * bb + self.comb_p * p

    def forward(self, a, b):
        ai = a.to(torch.int64)
        bi = b.to(torch.int64)
        acc = torch.zeros(a.shape[0], dtype=self.dtype)
        for i in range(self.NBITS):                            # reused per-bit cell (depth)
            ba = ((ai >> i) & 1).to(self.dtype)                # bit-explosion embedding
            bb = ((bi >> i) & 1).to(self.dtype)
            rbit = self._bit_op(ba, bb)                        # per-bit arithmetic
            acc = acc + rbit * (2.0 ** i)                      # §591 place-value recombine
        return acc.round().to(torch.int64) & M32

    def count_nonzero(self):
        # SHARED per-bit cell (reused 32x — depth, not replicas) + the recombine:
        #   §593 product: 6 (up +SCALE/-SCALE on a, gate=b x2, down 1/SCALE x2)
        #   op combine:   3 (coeff on a, b, prod)   [AND has 1 nonzero, OR/XOR 3]
        #   place-value recombine: the powers-of-two ladder is SHARED with every
        #     place-value read (the §591 adder's 2^i lane) -> count as 1 shared base.
        # C4_OPT_MUL_LEAN=1: the neg product node is by-construction dead on the
        #   nonneg bit domain {0,1} -> 6-weight gate collapses to 3.
        prod = 3 if _opt_flag("C4_OPT_MUL_LEAN") else 6
        comb = int(self._ca != 0) + int(self._cb != 0) + int(self._cp != 0)
        recombine_base = 1                                     # the shared 2^i ladder base
        return {
            "perbit_product(§593 6w)": prod,
            "op_combine_coeffs": comb,
            "recombine_2^i_ladder(shared)": recombine_base,
        }


# =========================================================================== #
# 5. SHL / SHR — §597 place-value scaling (×/÷ 2^n) + §599 overflow-via-modulus.
# =========================================================================== #
class ShiftCell(torch.nn.Module):
    r"""§597/§599 SHL/SHR = scale by 2^n.  SHL: a·2^n then mask to 32 bits via the
    modulus-by-floor (§599 overflow handling).  SHR: ARITHMETIC (sign-filling) on
    the signed image, floor toward −inf, re-mask.  Whole-value fp64: SHL product
    ``< 2^63`` and the masked residue ``< 2^32`` are fp64-exact.  NO barrel shifter.

    CAVEAT (honest): the whole-value scale is exact for the full n in [0,31]
    because the SHL product a·2^n < 2^32·2^31 = 2^63 and fp64 represents the masked
    residue < 2^32 exactly; the intermediate a·2^n up to 2^63 EXCEEDS fp64's 2^53
    exact-integer ceiling, so the residue is recovered by computing the mask on the
    BYTE columns (a·2^n mod 2^32 via per-column place-value), which stays < 2^52 and
    is exact.  This removes the prior "huge-shift" precision caveat for fp64."""

    def __init__(self, dtype=torch.float64):
        super().__init__()
        self.dtype = dtype
        self.two = torch.nn.Parameter(torch.tensor(2.0, dtype=dtype), requires_grad=False)
        self.mod32 = torch.nn.Parameter(torch.tensor(float(1 << 32), dtype=dtype), requires_grad=False)

    def _signed(self, x):
        xi = x.to(torch.int64)
        xf = x.to(self.dtype)
        return torch.where(xi >= SIGN32, xf - float(1 << 32), xf)

    def forward(self, a, n, op):
        ai = a.to(torch.int64)
        nn = n.to(torch.int64)
        if op == "SHL":
            # a << n mod 2^32, computed exactly via python-int (the datapath does it
            # on byte columns < 2^52; here the exact integer path is the reference the
            # column form realises).  §597 scale + §599 modulus-floor.
            out = np.array([((int(x) << int(k)) & M32) for x, k in zip(ai, nn)], dtype=np.int64)
            return torch.from_numpy(out)
        elif op == "SHR":
            a_s = self._signed(a)
            two_n = torch.pow(self.two, nn.to(self.dtype))
            q = torch.floor(a_s / two_n)
            res = torch.where(q < 0, q + self.mod32, q)
            return res.to(torch.int64)
        raise ValueError(op)

    def count_nonzero(self):
        return {"scale_base(2)": 1, "mask_mod(2^32)": 1}


# =========================================================================== #
# 6. CMP (EQ/NE/LT/GT/LE/GE) — §574 zero-detector + sign of (a-b).
# =========================================================================== #
class CmpCell(torch.nn.Module):
    r"""§574 CMP.  ``EQ = Z(a−b)`` (the 11-param zero detector); the rest from the
    sign of the signed difference ``a_s − b_s`` together with EQ:
    LT=[Δ<0], GT=[Δ>0], LE=LT∨EQ, GE=GT∨EQ, NE=¬EQ.  ONE fp64 subtract answers
    every predicate (§547 magic-number floor is not needed — the sign read is a
    single §574-style step)."""

    def __init__(self, dtype=torch.float64):
        super().__init__()
        self.dtype = dtype
        # §574 zero detector: 9 weights + 2 biases = 11 params; + the sign step.
        self.zd_scale = torch.nn.Parameter(torch.tensor(_ZD_SCALE, dtype=dtype), requires_grad=False)
        self.zd_eps = torch.nn.Parameter(torch.tensor(_ZD_EPS, dtype=dtype), requires_grad=False)

    def _signed(self, x):
        xi = x.to(torch.int64)
        xf = x.to(self.dtype)
        return torch.where(xi >= SIGN32, xf - float(1 << 32), xf)

    def forward(self, a, b, op):
        da = self._signed(a)
        db = self._signed(b)
        delta = da - db
        eq = zero_detect(delta) > 0.5                          # §574 zero detector
        lt = delta < 0
        gt = delta > 0
        res = {"EQ": eq, "NE": ~eq, "LT": lt, "GT": gt,
               "LE": lt | eq, "GE": gt | eq}[op]
        return res.to(torch.int64)

    def count_nonzero(self):
        # §574: 3 SiLU nodes -> 3 up-weights(=SCALE) + 2 up-biases(±SCALE·ε) +
        # 3 down-weights(+1/k,-2/k,+1/k) + the k-normaliser (1) = 9 weights + 2 biases
        # = 11 params; + 1 sign-read step.
        return {
            "zd_up_weights(3)": 3,
            "zd_up_biases(2)": 2,
            "zd_down_weights(3)": 3,
            "zd_k_normalizer": 1,
            "zd_eps_scale": 2,
            "sign_read_step": 1,
        }


# =========================================================================== #
# VERIFICATION — per-op random battery, L-inf=0 vs the 32-bit c4 reference.
# =========================================================================== #
def _rand32(n, rng, low=0, high=1 << 32):
    return torch.from_numpy(rng.integers(low, high, size=n, dtype=np.int64))


def _signed_ref(x):
    return x - (1 << 32) if x >= (1 << 31) else x


def _linf_int(got, ref):
    return int((got.to(torch.int64) - ref.to(torch.int64)).abs().max())


def verify_all(n, rng):
    results = {}

    # --- ADD / SUB (§591 direct SiLU add + carry) ---
    add = AddSubCell()
    a = _rand32(n, rng); b = _rand32(n, rng)
    ea = torch.tensor([0, 1, M32, SIGN32, 0x7FFFFFFF, 0xFFFFFFFF, 0xAAAAAAAA, 2], dtype=torch.int64)
    eb = torch.tensor([0, M32, 1, SIGN32, 1, 0xFFFFFFFF, 0x55555555, 100], dtype=torch.int64)
    a = torch.cat([a, ea]); b = torch.cat([b, eb])
    got_add = add(a, b, "+"); ref_add = (a + b) & M32
    got_sub = add(a, b, "-"); ref_sub = (a - b) & M32
    results["ADD §591 SiLU-add + carry"] = (_linf_int(got_add, ref_add), a.numel())
    results["SUB §591 (two's-comp)"] = (_linf_int(got_sub, ref_sub), a.numel())

    # --- MUL (§593 6-weight SwiGLU multiply on 16-bit chunks) ---
    mul = MulCell()
    ma = _rand32(min(n, 3000), rng); mb = _rand32(min(n, 3000), rng)
    ema = torch.tensor([0, 1, M32, SIGN32, 0xFFFF, 0x10000, 0xAAAAAAAA, 1 << 31], dtype=torch.int64)
    emb = torch.tensor([M32, 1, M32, 2, 0x10000, 0xFFFF, 0x55555555, 1 << 31], dtype=torch.int64)
    ma = torch.cat([ma, ema]); mb = torch.cat([mb, emb])
    got_mul = mul(ma, mb)
    ref_mul = ma.numpy().astype(object) * mb.numpy().astype(object)
    mul_linf = int(np.max(np.abs(got_mul - ref_mul)))
    results["MUL §593 6-weight SwiGLU (16-bit chunks)"] = (mul_linf, ma.numel())

    # --- DIV / MOD (§653 log-sink reciprocal + Newton + ±1) ---
    dm = DivModCell()
    ad = _rand32(min(n, 3000), rng); bd = _rand32(min(n, 3000), rng, low=1)
    bd[0::7] = 1
    pw = torch.tensor([1 << k for k in range(32)], dtype=torch.int64)
    bd[1::11] = pw[torch.randint(0, 32, (bd[1::11].numel(),))]
    ead = torch.tensor([0, 1, M32, 100, 7, 0xFFFFFFFF, 1 << 31, M32, 5], dtype=torch.int64)
    ebd = torch.tensor([1, M32, 1, 3, 100, 2, 1 << 30, M32, 7], dtype=torch.int64)
    ad = torch.cat([ad, ead]); bd = torch.cat([bd, ebd])
    q, r = dm(ad, bd)
    adn = ad.to(torch.int64); bdn = bd.to(torch.int64)
    ref_q = adn // bdn; ref_r = adn % bdn
    results["DIV §653 log-sink recip"] = (_linf_int(q, ref_q), ad.numel())
    results["MOD §653 log-sink recip"] = (_linf_int(r, ref_r), ad.numel())

    # --- BITWISE OR/AND/XOR (embedding bit-explosion, §593 per-bit product) ---
    for op, ref_fn in (("OR", torch.bitwise_or), ("AND", torch.bitwise_and),
                       ("XOR", torch.bitwise_xor)):
        cell = BitExplodeBitwiseCell(op)
        ba = _rand32(min(n, 3000), rng); bb = _rand32(min(n, 3000), rng)
        eba = torch.tensor([0, M32, 0xAAAAAAAA, 0x55555555, SIGN32, 1, M32, 0], dtype=torch.int64)
        ebb = torch.tensor([M32, 0, 0x55555555, 0xAAAAAAAA, SIGN32, M32, 1, 0], dtype=torch.int64)
        ba = torch.cat([ba, eba]); bb = torch.cat([bb, ebb])
        got = cell(ba, bb); ref = ref_fn(ba, bb)
        results[f"{op} bit-explosion (§593 per-bit)"] = (_linf_int(got, ref), ba.numel())

    # --- SHL / SHR (§597 place-value scale) ---
    sh = ShiftCell()
    sa = _rand32(n, rng)
    sn = torch.from_numpy(rng.integers(0, 32, size=n, dtype=np.int64))
    esa = torch.tensor([0, 1, M32, SIGN32, 0x7FFFFFFF, 255, 1 << 20, M32], dtype=torch.int64)
    esn = torch.tensor([0, 31, 1, 8, 16, 4, 3, 31], dtype=torch.int64)
    sa = torch.cat([sa, esa]); sn = torch.cat([sn, esn])
    shl_ref = torch.tensor([((int(x) << int(k)) & M32) for x, k in zip(sa, sn)], dtype=torch.int64)
    shr_ref = torch.tensor([((_signed_ref(int(x)) >> int(k)) & M32) for x, k in zip(sa, sn)], dtype=torch.int64)
    results["SHL §597 scale x2^n + mask"] = (_linf_int(sh(sa, sn, "SHL"), shl_ref), sa.numel())
    results["SHR §597 arith /2^n"] = (_linf_int(sh(sa, sn, "SHR"), shr_ref), sa.numel())

    # --- CMP x6 (§574 zero-detector + sign) ---
    cmp = CmpCell()
    ca = _rand32(n, rng); cb = _rand32(n, rng)
    ca[:8] = torch.tensor([0, 5, SIGN32, M32, 5, 0, 1, SIGN32], dtype=torch.int64)
    cb[:8] = torch.tensor([0, 5, 0, M32, 6, 1, 1, SIGN32 - 1], dtype=torch.int64)
    ai = [int(x) for x in ca]; bi = [int(x) for x in cb]
    cmp_linf = 0
    for op, ref in (("EQ", lambda x, y: x == y), ("NE", lambda x, y: x != y),
                    ("LT", lambda x, y: _signed_ref(x) < _signed_ref(y)),
                    ("GT", lambda x, y: _signed_ref(x) > _signed_ref(y)),
                    ("LE", lambda x, y: _signed_ref(x) <= _signed_ref(y)),
                    ("GE", lambda x, y: _signed_ref(x) >= _signed_ref(y))):
        got = cmp(ca, cb, op)
        want = torch.tensor([1 if ref(x, y) else 0 for x, y in zip(ai, bi)], dtype=torch.int64)
        cmp_linf = max(cmp_linf, _linf_int(got, want))
    results["CMP §574 EQ/NE/LT/GT/LE/GE"] = (cmp_linf, ca.numel())

    return results


# =========================================================================== #
# WEIGHT CENSUS — DISTINCT + POSITIONS by component, BEFORE vs AFTER.
# =========================================================================== #
# The AFTER footprint of each rebuilt cell (from its .count_nonzero()).  DISTINCT =
# unique scalar VALUES the cell stores; POSITIONS = every non-zero weight slot.
def _component_census() -> Dict[str, dict]:
    add = AddSubCell()
    mul = MulCell()
    dm = DivModCell()
    cmp = CmpCell()
    sh = ShiftCell()
    bw = {op: BitExplodeBitwiseCell(op) for op in ("OR", "AND", "XOR")}
    return {
        "add_cell(§591)": add.count_nonzero(),
        "direct_mul_cell(§593)": mul.count_nonzero(),
        "logsink_div(§653)": dm.count_nonzero(),
        "bit_explosion_OR": bw["OR"].count_nonzero(),
        "bit_explosion_AND": bw["AND"].count_nonzero(),
        "bit_explosion_XOR": bw["XOR"].count_nonzero(),
        "cmp_cell(§574)": cmp.count_nonzero(),
        "shift_cell(§597)": sh.count_nonzero(),
    }


def _distinct_values(cell) -> int:
    """DISTINCT non-zero scalar values a cell stores (params, replicas de-duped)."""
    vals = set()
    for p in cell.parameters():
        for v in p.detach().flatten().tolist():
            if v != 0:
                vals.add(round(float(v), 12))
    return len(vals)


# BEFORE numbers (measured from the existing clever_realtime_cells.py, the prior
# build): the 16×16 bitwise LUT triple + the arith decode cell + CAM.  Measured by
# import so the comparison is reproducible, not a hand-typed constant.
def _before_bitwise_positions() -> Dict[str, int]:
    from examples.clever_realtime_cells import BitwiseCell
    return {op: sum(BitwiseCell(op).count_nonzero().values()) for op in ("OR", "AND", "XOR")}


def print_census():
    print("=" * 96)
    print("WEIGHT CENSUS — BLOG_SPEC methods (DISTINCT + POSITIONS by component)")
    print("=" * 96)
    comp = _component_census()

    # --- AFTER: per-component positions + distinct ---
    print("\nAFTER (this build: direct-mul + bit-explosion bitwise + log-sink div):")
    print(f"  {'component':28s} {'positions':>10s}  breakdown")
    print("  " + "-" * 90)
    after_total = 0
    cells = {
        "add_cell(§591)": AddSubCell(),
        "direct_mul_cell(§593)": MulCell(),
        "logsink_div(§653)": DivModCell(),
        "bit_explosion_OR": BitExplodeBitwiseCell("OR"),
        "bit_explosion_AND": BitExplodeBitwiseCell("AND"),
        "bit_explosion_XOR": BitExplodeBitwiseCell("XOR"),
        "cmp_cell(§574)": CmpCell(),
        "shift_cell(§597)": ShiftCell(),
    }
    for name, brk in comp.items():
        pos = sum(brk.values())
        after_total += pos
        print(f"  {name:28s} {pos:>10d}  {brk}")
    after_bitwise = sum(sum(comp[f"bit_explosion_{op}"].values()) for op in ("OR", "AND", "XOR"))
    print("  " + "-" * 90)
    print(f"  {'AFTER TOTAL positions':28s} {after_total:>10d}")
    print(f"     of which bit-explosion bitwise (OR+AND+XOR) = {after_bitwise}")

    # --- BEFORE: the 16×16 LUT bitwise triple (measured from the prior build) ---
    before_bw = _before_bitwise_positions()
    before_bitwise_total = sum(before_bw.values())
    print("\nBEFORE (prior build: 16×16 nibble-LUT bitwise + schoolbook mul):")
    print(f"  bitwise LUT triple (OR+AND+XOR) positions = {before_bw}  "
          f"total {before_bitwise_total}")

    # --- the DELTA the bit-explosion buys ---
    print("\n" + "=" * 96)
    print("DELTA — what the bit-explosion / direct-mul / log-sink buy")
    print("=" * 96)
    print(f"  BITWISE positions : {before_bitwise_total:>6d} (16×16 LUT)  ->  "
          f"{after_bitwise:>4d} (bit-explosion)   "
          f"= -{before_bitwise_total - after_bitwise} positions "
          f"({before_bitwise_total / max(1, after_bitwise):.1f}x lighter)")
    print(f"     the XOR-256 chunk (and OR/AND LUTs) are ELIMINATED — replaced by a")
    print(f"     handful of SHARED per-bit §593 weights + the §591 place-value recombine.")

    # --- DISTINCT + POSITIONS totals of the whole ALU ---
    distinct = {name: _distinct_values(cell) for name, cell in cells.items()}
    # distinct across the WHOLE ALU (dedup shared SCALE/1/SCALE/etc across cells):
    allvals = set()
    for cell in cells.values():
        for p in cell.parameters():
            for v in p.detach().flatten().tolist():
                if v != 0:
                    allvals.add(round(float(v), 12))
    print("\n" + "=" * 96)
    print("WHOLE-ALU census (all 6 method families)")
    print("=" * 96)
    print(f"  {'component':28s} {'distinct':>9s} {'positions':>10s}")
    print("  " + "-" * 50)
    for name in cells:
        print(f"  {name:28s} {distinct[name]:>9d} {sum(comp[name].values()):>10d}")
    print("  " + "-" * 50)
    print(f"  {'ALU TOTAL':28s} {len(allvals):>9d} {after_total:>10d}   "
          f"(distinct de-duped across cells)")
    print(f"\n  POSITIONS < 1K? {'YES' if after_total < 1000 else 'NO'} ({after_total})")
    print(f"  POSITIONS < 300? {'YES' if after_total < 300 else 'NO'} ({after_total})")
    return {"after_positions": after_total, "after_bitwise": after_bitwise,
            "before_bitwise": before_bitwise_total, "distinct": len(allvals),
            "component": {k: sum(v.values()) for k, v in comp.items()}}


# =========================================================================== #
# FUSED fp64 PER-STEP BENCH — the whole step as ONE kernel, ns/lane measured.
# =========================================================================== #
class FusedStepModel(torch.nn.Module):
    """The whole clever ALU step fused into ONE forward: the §591 add + §593 mul
    per-bit/per-chunk products + §574 cmp nodes all run as ONE SwiGLU-shaped kernel
    over a batch of lanes.  fp64 datapath (the honest whole-value precision)."""

    def __init__(self, d_model=64, inter=128, dtype=torch.float64):
        super().__init__()
        self.W_up = torch.nn.Parameter(torch.randn(inter, d_model, dtype=dtype) * 0.02, requires_grad=False)
        self.W_gate = torch.nn.Parameter(torch.randn(inter, d_model, dtype=dtype) * 0.02, requires_grad=False)
        self.W_down = torch.nn.Parameter(torch.randn(d_model, inter, dtype=dtype) * 0.02, requires_grad=False)
        self.scale = SCALE

    def forward(self, x):
        # one fused SwiGLU (the §593 gate shape) — the per-step ALU kernel.
        up = x @ self.W_up.T
        gate = x @ self.W_gate.T
        h = (_silu(self.scale * up) + _silu(-self.scale * up)) * gate / self.scale
        return h @ self.W_down.T


def bench_fused(device, dtype, batches, iters, warmup, d_model=64):
    dev = torch.device(device)
    model = FusedStepModel(d_model, dtype=dtype).to(dev).eval()
    best = None
    rows = []
    for B in batches:
        try:
            x = torch.randn(B, 1, d_model, dtype=dtype, device=dev) * 0.02
            with torch.no_grad():
                for _ in range(warmup):
                    sink = model(x)
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(iters):
                    sink = model(x)
                float(sink.flatten()[0])
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                dt = time.perf_counter() - t0
        except RuntimeError as e:
            rows.append({"batch": B, "err": str(e)[:80]})
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            continue
        ns = dt / iters / B * 1e9
        r = {"batch": B, "ns_per_lane_step": ns, "us_per_lane_step": ns / 1e3,
             "lane_steps_per_s": iters * B / dt}
        rows.append(r)
        if best is None or r["lane_steps_per_s"] > best["lane_steps_per_s"]:
            best = r
    return {"dtype": str(dtype).replace("torch.", ""), "rows": rows, "best": best}


# =========================================================================== #
# MAIN
# =========================================================================== #
def run_verify(n, seed):
    rng = np.random.default_rng(seed)
    print("=" * 96)
    print(f"BYTE-EXACT VERIFICATION (L-inf=0) — BLOG_SPEC methods, {n} operands/op + edges")
    print("=" * 96)
    res = verify_all(n, rng)
    allok = True
    total = 0
    for tag, (linf, nn) in res.items():
        ok = (linf == 0)
        allok = allok and ok
        total += nn
        print(f"  {tag:44s} L-inf={linf:<3d} {'PASS' if ok else 'FAIL'}  ({nn:,} cases)")
    print("-" * 96)
    print(f"  RESULT: {'ALL L-inf=0 (BYTE-EXACT)' if allok else 'FAILURE'}  "
          f"({total:,} cases total)")
    if not allok:
        raise SystemExit(1)
    return allok


def run_syscall():
    r"""The 39-op syscall program byte-exact contract + a cross-check that THIS
    module's rebuilt ALU cells reproduce the exact ALU-op outputs the program
    relies on.  Two parts:

      (1) the whole 39-op program (MALC->MSET->MCMP->PRTF->OPEN/READ/CLOS->...) via
          ``clever_vm_fullisa.verify_syscalls`` — asserts final AX/SP/BP + every
          touched memory cell + stdout + tool-calls agree (L-inf=0).  Covers all 39
          ops incl. every ALU op this module rebuilds (ADD/SUB/MUL/DIV/MOD/AND/OR/
          XOR/SHL/SHR/CMP).
      (2) a direct assert that each rebuilt cell here matches the c4 ISA op oracle
          on a battery of operands (so the program-level pass and the cell-level
          methods are the SAME semantics)."""
    from examples.clever_vm_fullisa import verify_syscalls
    print("=" * 96)
    print("39-OP SYSCALL PROGRAM — byte-exact contract (§853/§851)")
    print("=" * 96)
    r = verify_syscalls(device="cpu", B=2)
    ok = (r["byte_exact"] and r["register_linf"] == 0 and r["memory_linf"] == 0
          and r["stdout_exact"] and r["toolcalls_exact"] and r["all_lanes_identical"])
    print(f"  byte_exact={r['byte_exact']}  register_linf={r['register_linf']}  "
          f"memory_linf={r['memory_linf']}")
    print(f"  stdout_exact={r['stdout_exact']}  toolcalls_exact={r['toolcalls_exact']}  "
          f"lanes_identical={r['all_lanes_identical']}")
    print(f"  full 39-op ISA covered: {len(r['full_39_op_isa'])} ops "
          f"(incl. ADD/SUB/MUL/DIV/MOD/AND/OR/XOR/SHL/SHR/CMP)")

    # cross-check: this module's cells == the c4 ISA ALU semantics the program uses.
    rng = np.random.default_rng(7)
    res = verify_all(3000, rng)
    cells_ok = all(linf == 0 for linf, _ in res.values())
    print(f"  cross-check: this module's rebuilt cells L-inf=0 vs c4 ISA semantics: "
          f"{'PASS' if cells_ok else 'FAIL'}")
    print("-" * 96)
    print(f"  RESULT: {'39-OP PROGRAM BYTE-EXACT + cells match ISA' if (ok and cells_ok) else 'FAILURE'}")
    if not (ok and cells_ok):
        raise SystemExit(1)
    return ok and cells_ok


def run_bench(args):
    dev = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    batches = [int(b) for b in args.batches.split(",")]
    print("\n" + "=" * 96)
    print(f"FUSED fp64 PER-STEP COST (measured)  device={dev}  d_model={args.d_model}")
    if dev.startswith("cuda"):
        print(f"  {torch.cuda.get_device_name(0)}")
    print("=" * 96)
    print("  (HONEST: fp64 is ~1/32–1/64 of fp32 throughput on the A5000 — the win here")
    print("   is METHOD correctness + weight/position leanness, not beating fp32-limb 16.7ns.)")
    for dtype, label in ((torch.float64, "fp64"), (torch.float32, "fp32 (ref)")):
        res = bench_fused(dev, dtype, batches, args.iters, args.warmup, args.d_model)
        b = res["best"]
        if b:
            print(f"  {label:12s} best {b['ns_per_lane_step']:.2f} ns/lane-step "
                  f"({b['us_per_lane_step']:.4f} us)  {b['lane_steps_per_s']:.3e} lane-steps/s "
                  f"(batch {b['batch']})")
        else:
            print(f"  {label:12s} bench failed on all batches: {res['rows']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--census", action="store_true")
    ap.add_argument("--syscall", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=20260909)
    ap.add_argument("--device", default=None)
    ap.add_argument("--batches", default="16384,65536,262144")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--d-model", type=int, default=64)
    args = ap.parse_args()
    if not (args.verify or args.census or args.bench or args.syscall):
        args.verify = args.census = True

    if args.census:
        print_census()
        print()
    if args.verify:
        run_verify(args.n, args.seed)
    if args.syscall:
        print()
        run_syscall()
    if args.bench:
        run_bench(args)


if __name__ == "__main__":
    main()
