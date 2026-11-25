"""v4 radix-16 DIV/MOD unit lists: integer-offset steps (order-free exact accumulators).

Same raw layout (divide_radix16_feasibility.Layout), same stages and same wiring as the
v2 divide (c4_min/autonomous_qwen05b_divmod._wire_divmod); only the step primitive and the
candidate high residue change.  docs/REBUILD_05B_V4_DIVIDE.md has the derivation.

Why.  v2's paired-SiLU step puts its gates at gain*(t - T + 1/2 -+ 1/4).  Every ON unit then
outputs 2w*(t - T + 1/2 -+ 1/4): a ramp on the w/2 grid whose size grows with t.  A down_proj
row sums all ramps of a bank.  For the MOD decoder's floor(limb/256) bank (255 steps) and the
big-divisor borrow bank (k*b_low - u_low against 15 multiples of 65536) that sum reaches
3.98 x 2^24 and 3.75 x 2^24 grid units, so a summation order that adds the positive ramps
first leaves the fp32 grid (`ca-cif-ordercex-divgate-posfirst`).

v4 step ("istep"), for an input t that is an exact integer on every reachable state:

    unit A: gate G*(t - T + 1), down +w/G        unit B: gate G*(t - T), down -w/G

with G = 128.  t <= T-2: both gates <= -128 (silu = -0 in fp32; A5's off regime is <= -104).
t = T-1: A's gate is exactly 0, B's is -128.  t >= T: A's gate is >= 128 (silu(x) = x for
x >= 32), B's is 0 or >= 128.  So A + B = w*[t >= T] and the ramps are w*(t-T+1), w*(t-T):
integers times w, a 2x coarser grid and half the size of v2's -- 4x fewer grid units per row.
The worst rows become 0.996 x 2^24 (decoder floor bank) and 0.94 x 2^24 (borrow bank).

Candidate high residue: v2 wrote NEXT_HIGH_k = 16 e_k + c_k for every candidate k, also
for the invalid ones where e_k = u_h - k b_h - beta_k is as low as -2^20; the linear unit that
forms it then sums terms of 2^24 grid units.  v4 writes NEXT_HIGH_k = 16 max(e_k, 0) + c_k with
one ReLU unit (gate G*e_k, down 16w/G).  Stage 3 reads NEXT_HIGH_k only for valid k (e_k >= 0),
so the selected value is unchanged; the gate sums at most 2^21 grid units.
"""
from __future__ import annotations

from . import divide_radix16_feasibility as R
from . import divide_radix16_divmod as D

L = R.L
S = R.SCALE
F = R.FLAG_SCALE
BASE = R.BASE
RB = D.RB
G = 128          # power of two, >= 104 (A5: silu(x) in [-2^-148, 0] for x <= -104)


class Compiler(R.Compiler):
    """R.Compiler plus the integer-offset step and a ReLU.  No step_units: nothing to rescale."""

    def istep(self, terms, threshold, writes):
        T = int(threshold)
        assert T == threshold
        for offset, sign in ((1, 1.), (0, -1.)):
            gate = {src: G*value for src, value in terms.items()}
            gate[L.ONE] = gate.get(L.ONE, 0.) - G*(T - offset)
            self.unit(gate, {L.ONE: 1.}, {dst: sign*value/G for dst, value in writes.items()})

    def relu(self, terms, writes):
        gate = {src: G*value for src, value in terms.items()}
        self.unit(gate, {L.ONE: 1.}, {dst: value/G for dst, value in writes.items()})

    def step(self, *a, **k):          # the v2 primitive is not used in v4
        raise AssertionError("v4 compilers use istep()")


def stage1():
    c = Compiler()
    for k in range(16):
        for borrow in range(k):        # beta_k = #{borrow : k b_l - u_l >= 65536 borrow + 1}
            c.istep({L.BL: k/S, L.UL: -1/S}, borrow*BASE + 1, {L.BORROW+k: S})
    return c


def stage2(digit):
    c = Compiler()
    for k in range(16):
        e = {L.UH: 1/S, L.BH: -k/S, L.BORROW+k: -1/S}          # e_k, an integer
        if k:
            c.istep(e, 0, {L.VALID+k-1: F})
        c.relu(e, {L.NEXT_HIGH+k: S*(1 if digit == 7 else 16)})
        if digit != 7:
            low = {L.UL: 1/S, L.BL: -k/S, L.BORROW+k: BASE/S}   # low_k in [0, 65535]
            for carry in range(1, 16):
                c.istep(low, carry*4096, {L.NEXT_LOW+k: S, L.NEXT_HIGH+k: S})
    return c


def stage3(digit):
    # Linear and VALID-gated units only (no steps); identical to v2.
    c = Compiler()
    c.units = R.stage3(digit).units
    return c


def small_stage1():
    c = Compiler()
    for k in range(1, 16):
        c.istep({L.UL: 1/S, L.BL: -k/S}, 0, {L.VALID+k-1: F})
    return c


def small_stage2(digit):
    c = Compiler()
    c.units = D.small_stage2(digit).units
    return c


def byte_bits(c, src, dst):
    for k in range(1, 256):
        writes = {dst+b: float(((k >> b) & 1)-(((k-1) >> b) & 1))
                  for b in range(8) if ((k >> b) & 1) != (((k-1) >> b) & 1)}
        c.istep({src: 1/S}, k, writes)


def decoder_small():
    c = Compiler(); byte_bits(c, L.UL, RB); return [c]


def decoder_big():
    high = Compiler(); split = Compiler(); low = Compiler()
    for limb, src in enumerate((L.UL, L.UH)):
        h = L.BORROW+limb; l = L.BORROW+2+limb
        for k in range(1, 256):
            high.istep({src: 1/S}, 256*k, {h: S})
        split.linear({src: 1, h: -256}, {l: 1})
        byte_bits(split, h, RB+16*limb+8)
        byte_bits(low, l, RB+16*limb)
    return [high, split, low]


def byte2_decoder():
    c = Compiler(); byte_bits(c, L.NEXT_LOW, RB); return c


def decoder_big_v4b():
    """v4b MOD decoder: two layers, ARITH_BITS only (no VBIT, no byte-2 scalar copy).

    L21: h_limb = floor(limb / 256) (as v4).  L22: both bytes of both limbs, straight into
    ARITH_BITS: the high byte from h, the low byte from t = limb - 256 h (an exact integer in
    [0, 255] at the L22 input, so it needs no separate split layer).  All 32 remainder bits are
    then present at the L23 input, exactly like the DIV quotient bits, so the base VM's own
    emission path serves MOD: the L23 FFN's ARITH_BITS->VBIT conversion for byte 0 on the AX
    row, and the L23 head-0..3 bit copies (ARITH_BITS -> ARITH_BYTE) for bytes 1..3, byte 2
    included.  The divide writes no lane that a base unit also writes.
    """
    high = Compiler(); both = Compiler()
    for limb, src in enumerate((L.UL, L.UH)):
        h = L.BORROW+limb
        for k in range(1, 256):
            high.istep({src: 1/S}, 256*k, {h: S})
        byte_bits(both, h, RB+16*limb+8)
        for k in range(1, 256):                       # low byte of the limb: t = src - 256 h
            writes = {RB+16*limb+b: float(((k >> b) & 1)-(((k-1) >> b) & 1))
                      for b in range(8) if ((k >> b) & 1) != (((k-1) >> b) & 1)}
            both.istep({src: 1/S, h: -256/S}, k, writes)
    return [high, both]
