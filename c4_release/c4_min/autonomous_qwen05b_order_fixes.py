"""Order-certification fixes for llmvm-qwen2.5-0.5b (opt-in over build(version=4)).

docs/REBUILD_05B_ORDER_GAPS.md.  Each fix rewrites existing FFN unit slots in place (no new
channels, heads or layers; the frame, vocabulary and config are unchanged).

``apply_exact_mul`` -- every MUL accumulator exact in every fp32 summation order.

The base MUL (autonomous_qwen05b_divmod_base._wire_arithmetic_ffn) has three soft stages:
  L8   MUL_EN = soft AND of MSEL[5] and OPB[MUL] (gate 40*(x - 1.5): ON at silu(20), not exact),
  L10  528 bit products, gate 40*(MUL_EN + 2/3 a_l + 2/3 b_r - 2.5): ON at silu(20) again, so
       every product carries the SiLU's rounding and MUL_EN's radius,
  L11..L18 per-column digit/carry banks of paired SiLUs at half-integer offsets (gain 40), whose
       outputs are soft in t and feed the next column: an input radius doubles per column.
The CIF trace of mul_wrap (row 187) shows the operand bits AZB / CMP_STK themselves EXACT
(radius 0); the radius is born in MUL_EN (7e-6) and the L10 products (1e-4) and blows up through
the carries (0.23 at L12 ... inf at L18).

The replacement, all integer-offset / predicate units of the v4 divide (divide_radix16_v4):
  L8   MUL_EN = predicate(OPB[MUL] + MID[AX] - 1.5) at gain P = step_gain: ON gate P/2 >= 32
       exactly, OFF gate <= -P/2.  Inputs are exact one-hots, so MUL_EN is exactly 0 or 1.
  L10  product (l, r), l + r < 32: conjunction predicate on OPB[MUL], MID[AX] (one-hots) and the
       bit literals CMP_STK[l] = +1.5, AZB[r] = +1.5.  Gate = P*(1.5 op + 1.5 mid + a_l + b_r - 5.5):
       ON exactly P/2, every other input <= -P.  Down 2^(deg%4)/128 / (P/2): MUL_COL[c] =
       S_c / 128 exactly, S_c = sum_{deg in 4c..4c+3} 2^(deg%4) #{l + r = deg : a_l b_r}.
  L11+c t = 128 MUL_COL[c] + 128 MUL_CARRY[c-1], an exact integer in [0, max_c].  For each
       threshold n in 1..max_c an istep pair (gain G = 128):
         A: gate G*(t - n + 1) + E*(MUL_EN - 1), down +w/G
         B: gate G*(t - n)     + E*(MUL_EN - 1), down -w/G
       with w = the change of (bits of n mod 16, carry n//16) between n-1 and n.  A + B = w [t >= n]
       exactly; so ARITH_BITS[4c..4c+3] = bits of t mod 16 and MUL_CARRY[c] = (t // 16)/128.
       E = 1024 G: off-row (MUL_EN = 0) gates are <= -E.
Unit slots: the old MUL units' slots are zeroed and reused in order (same counts per layer).
"""
from __future__ import annotations

import torch

G_ISTEP = 128
E_MUL = 1024 * G_ISTEP


def _column_maxima():
    """Same bound as the base: max column value including the carry in."""
    out, previous = [], 0
    for column in range(8):
        raw = sum((deg + 1) * (1 << (deg % 4)) for deg in range(4 * column, 4 * column + 4))
        m = raw + previous // 16
        out.append(m)
        previous = m
    return out


def mul_unit_slots(vm):
    """The base MUL units, found on the built weights: L8 writer of MUL_EN; L10..L18 readers of
    MUL_EN in gate_proj.  Returns {layer: [unit indices]} (sorted)."""
    B = vm.B
    en = B.MUL_EN[0]
    layers = vm.model.model.layers
    slots = {}
    down8 = layers[8].mlp.down_proj.weight
    slots[8] = sorted(torch.nonzero(down8[en] != 0).flatten().tolist())
    for L in range(10, 19):
        g = layers[L].mlp.gate_proj.weight
        slots[L] = sorted(torch.nonzero(g[:, en] != 0).flatten().tolist())
    return slots


@torch.no_grad()
def apply_exact_mul(vm, divmod, step_gain=None):
    from . import divide_radix16_feasibility as R
    B = vm.B
    isa = divmod.isa
    P = step_gain or R.silu_exact_step_gain()
    assert P >= 128 and P & (P - 1) == 0
    one = B.ONE[0]
    op = B.OPB[0] + isa.MUL
    mid = B.MID[0] + divmod.MID_NAMES.index("AX")
    en = B.MUL_EN[0]
    col0, car0, bits0 = B.MUL_COL[0], B.MUL_CARRY[0], B.ARITH_BITS[0]
    azb, stk = B.AZB[0], B.CMP_STK[0]
    layers = vm.model.model.layers
    slots = mul_unit_slots(vm)
    maxima = _column_maxima()
    expect = {8: 1, 10: 528, **{11 + c: 2 * maxima[c] for c in range(8)}}
    for L, n in expect.items():
        assert len(slots[L]) == n, (L, len(slots[L]), n)
    # zero the old units
    for L, idx in slots.items():
        m = layers[L].mlp
        for u in idx:
            m.gate_proj.weight[u].zero_()
            m.up_proj.weight[u].zero_()
            m.down_proj.weight[:, u].zero_()
    free = {L: list(idx) for L, idx in slots.items()}

    def unit(L, gate, up, writes):
        u = free[L].pop(0)
        m = layers[L].mlp
        for c, v in gate.items():
            m.gate_proj.weight[u, c] += v
        for c, v in up.items():
            m.up_proj.weight[u, c] += v
        for c, v in writes.items():
            m.down_proj.weight[c, u] += v
        return u

    def predicate(L, terms, threshold, writes):
        gate = {c: P * v for c, v in terms.items()}
        gate[one] = gate.get(one, 0.) - P * threshold
        unit(L, gate, {one: 1.}, {c: v / (P / 2) for c, v in writes.items()})

    # L8: exact MUL enable
    predicate(8, {op: 1., mid: 1.}, 1.5, {en: 1.})
    # L10: 528 exact bit products (conjunction predicates)
    for left in range(32):
        for right in range(32 - left):
            deg = left + right
            terms = {op: 1.5, mid: 1.5, stk + left: 1., azb + right: 1.}
            predicate(10, terms, 1.5 * 4 - 0.5, {col0 + deg // 4: (1 << (deg % 4)) / 128.})
    # L11..L18: integer-offset digit/carry banks
    G = G_ISTEP
    for c in range(8):
        L = 11 + c
        t = {col0 + c: 128. * G}
        if c:
            t[car0 + c - 1] = 128. * G
        for n in range(1, maxima[c] + 1):
            w = {}
            for bit in range(4):
                ch = ((n >> bit) & 1) - (((n - 1) >> bit) & 1)
                if ch:
                    w[bits0 + 4 * c + bit] = float(ch)
            if n % 16 == 0:
                w[car0 + c] = 1. / 128.
            for offset, sign in ((1, 1.), (0, -1.)):
                gate = dict(t)
                gate[en] = gate.get(en, 0.) + E_MUL
                gate[one] = -G * (n - offset) - E_MUL
                unit(L, gate, {one: 1.}, {d: sign * v / G for d, v in w.items()})
    assert all(not v for v in free.values()), {L: len(v) for L, v in free.items()}
    vm.exact_mul = dict(step_gain=P, istep_gain=G, enable=E_MUL, maxima=maxima,
                        slots={L: (min(v), max(v), len(v)) for L, v in slots.items()})
    return vm.exact_mul
