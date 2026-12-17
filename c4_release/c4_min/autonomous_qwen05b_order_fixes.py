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


# ---------------------------------------------------------------------------------------------
# ``apply_exact_mem_key_phases`` -- the memory-CAM KEY address phases exact (fix 'memkey').
#
# CIF localisation (docs/REBUILD_05B_ORDER_GAPS.md section 3): on a load row the latest-wins
# competition between two same-address store keys is lost by the certifier because the KEY
# address-phase lanes ADRB carry a radius (1e-3 on v4; 1.8e-4 once lemma UNI makes the position
# reciprocal exact), times |q| = G_MEM.  The base-phase part (3.4e-5 at the L8 input) is born in
# soft units whose ON gate is 40 * 0.5 = 20, i.e. in SiLU's transition region (A5: relative error
# 2^-20, and the gate's own input radius passes through):
#     L0  MSEL[6..9], MSEL[30..33]   (row offset within the frame; gate on ROLE + BIDX)
#     L3  G_MEME                    (store-key flag; gate on OPB[op] + MSEL)
#     L6  KCARRY                    (phase-address carries; gate on G_MEME, MSEL, VALB bits)
#     L7  ADRB                      (cos/sin of each address nibble; same literals + KCARRY)
# Each of these units is an AND of literals: 0/1 one-hots (weight 1), +-1.5 bits (weight +-2/3)
# and 0/1 carries (weight +-1), vetoes (the v2 NMNP lane, weight -2), threshold thr = top - 1/2.  The fix keeps every unit, its slot
# and its literals, and re-expresses it as the v4 divide's conjunction predicate at gain P:
#     gate = P * (1.5 * sum_i c_i x_i - T),  T = 1.5 * top - 1/2   (bits: c x = +-1 -> P * (+-1.5))
# ON: exactly P/2 (>= 32: silu is the identity); one violated literal: <= -P (silu = 0).  All gate
# weights are multiples of P/2, so the gate is exact in every order when the inputs are on their
# grids, and an input radius r below the half-gap at P/2 snaps away (lemma SNAP) -- the chain
# MSEL -> G_MEME -> KCARRY -> ADRB re-snaps at every stage.  Down = value / (P/2), value = the
# unit's design value (1 for flags, fl32(cos / sin(2 pi d / 16)) for phases), so the single ON
# unit of each lane writes exactly fl32(value).
# Changes only those units' gate/up/down rows (L0, L3, L6, L7 MLP); no attention weight changes.
# ---------------------------------------------------------------------------------------------
import math as _math

_A_BASE = 40.0


def _snap(x, grid):
    k = round(x / grid)
    assert abs(x - k * grid) < 1e-4 * max(1.0, abs(x)), (x, grid)
    return k * grid


def mem_key_phase_slots(vm, divmod):
    B = vm.B
    layers = vm.model.model.layers
    msel = [B.MSEL[0] + o for o in (6, 7, 8, 9, 30, 31, 32, 33)]
    targets = {0: msel, 3: [B.G_MEME[0]], 6: list(range(B.KCARRY[0], B.KCARRY[0] + B.KCARRY[1])),
               7: list(range(B.ADRB[0], B.ADRB[0] + B.ADRB[1]))}
    slots = {}
    for L, lanes in targets.items():
        d = layers[L].mlp.down_proj.weight
        hit = torch.nonzero(d[lanes].abs().sum(0) != 0).flatten().tolist()
        if L == 7:   # only the KEY phase units (gated on G_MEME); MQB query units live in L8
            g = layers[L].mlp.gate_proj.weight
            hit = [u for u in hit if float(g[u, B.G_MEME[0]]) != 0.0]
        slots[L] = sorted(hit)
    return slots, targets


@torch.no_grad()
def apply_exact_mem_key_phases(vm, divmod, step_gain=None):
    from . import divide_radix16_feasibility as R
    B = vm.B
    P = step_gain or R.silu_exact_step_gain()
    one = B.ONE[0]
    layers = vm.model.model.layers
    fire = divmod.silu(_A_BASE * 0.5)
    slots, targets = mem_key_phase_slots(vm, divmod)
    phase_values = sorted({float(torch.tensor(f(2 * _math.pi * k / 16), dtype=torch.float32))
                           for k in range(16) for f in (_math.cos, _math.sin)})
    bits = set(range(B.VALB[0], B.VALB[0] + B.VALB[1]))
    stats = {}
    for L, idx in slots.items():
        m = layers[L].mlp
        own = set(targets[L])
        for u in idx:
            g = m.gate_proj.weight[u]
            nz = torch.nonzero(g).flatten().tolist()
            up = {c: float(m.up_proj.weight[u, c]) for c in torch.nonzero(m.up_proj.weight[u]).flatten().tolist()}
            assert up == {one: 1.0}, (L, u, up)
            dcol = m.down_proj.weight[:, u]
            writes = {c: float(dcol[c]) for c in torch.nonzero(dcol).flatten().tolist()}
            assert set(writes) <= own, (L, u, writes)
            top = 0.0
            new = {}
            thr = _snap(-float(g[one]) / _A_BASE, 0.5)
            for c in nz:
                if c == one:
                    continue
                coef = float(g[c]) / _A_BASE
                if c in bits:
                    cc = _snap(coef, 2.0 / 3.0)
                    assert abs(cc) == 2.0 / 3.0 or abs(abs(cc) - 2.0 / 3.0) < 1e-12, (L, u, c, coef)
                    new[c] = P * (1.0 if cc > 0 else -1.0)
                else:
                    cc = _snap(coef, 1.0)           # one-hot / carry literal (+-1) or a veto (-2, NMNP)
                    assert cc in (1.0, -1.0, -2.0), (L, u, c, coef)
                    new[c] = 1.5 * P * cc
            top = thr + 0.5                       # sum of c x at the unique ON input
            T = 1.5 * top - 0.5
            assert (2 * T) == int(2 * T)
            new[one] = -P * T
            g.zero_()
            for c, w in new.items():
                g[c] = w
            for c, w in writes.items():
                v = w * fire
                if L == 7:
                    v = min(phase_values, key=lambda p: abs(p - v))
                    assert abs(v - w * fire) < 1e-5, (L, u, c, w * fire)
                else:
                    v = _snap(v, 1.0)
                    assert v == 1.0, (L, u, c, v)
                dcol[c] = v / (P / 2)
            stats[L] = stats.get(L, 0) + 1
    vm.exact_mem_key = dict(step_gain=P, units=stats)
    return vm.exact_mem_key


def cmp_enable_slots(vm):
    """The base comparison-enable units (L8 writers of NFLG, one per CMP op), on the built weights."""
    down8 = vm.model.model.layers[8].mlp.down_proj.weight
    return sorted(torch.nonzero(down8[vm.B.NFLG[0]] != 0).flatten().tolist())


@torch.no_grad()
def apply_exact_cmp_enable(vm, divmod, step_gain=None):
    """Fix 'cmp' (docs/REBUILD_05B_V5_MUL.md §4.5): the comparison enable NFLG exact.

    Base (autonomous_qwen05b_divmod_base, signed comparison): per op in CMP_OPS an L8 unit
    gate 40*(MSEL[5] + OPB[op] - 1.5), i.e. ON at silu(20) (SiLU transition region, A5), writes NFLG.
    The L9 byte detectors read NFLG with gain 40*512 = 20480, so NFLG's CIF radius (7.3e-6) becomes a
    gate radius of ~0.2 there and ~2.3 in the L10 FLr unit: the corpus88 if_lt_1 / rec_factorial
    positions that do not certify.  Replacement, in the same slots (the MUL_EN fix's predicate):
    NFLG += predicate(OPB[op] + MID[AX] - 1.5) at gain P = step_gain (ON gate exactly P/2 >= 32,
    OFF <= -P/2), down 1/(P/2); exact one-hot inputs, so NFLG is exactly 0 or 1."""
    from . import divide_radix16_feasibility as R
    B = vm.B
    P = step_gain or R.silu_exact_step_gain()
    assert P >= 128 and P & (P - 1) == 0
    one = B.ONE[0]
    mid = B.MID[0] + divmod.MID_NAMES.index("AX")
    nflg = B.NFLG[0]
    m = vm.model.model.layers[8].mlp
    slots = cmp_enable_slots(vm)
    ops = sorted(divmod.CMP_OPS)
    assert len(slots) == len(ops), (slots, ops)
    seen = []
    for u in slots:
        g = m.gate_proj.weight[u]
        opc = [c for c in torch.nonzero(g).flatten().tolist() if B.OPB[0] <= c < B.OPB[0] + B.OPB[1]]
        assert len(opc) == 1, (u, opc)
        op = opc[0] - B.OPB[0]
        assert op in ops and op not in seen, (u, op)
        seen.append(op)
        assert torch.count_nonzero(m.down_proj.weight[:, u]) == 1
        m.gate_proj.weight[u].zero_(); m.up_proj.weight[u].zero_(); m.down_proj.weight[:, u].zero_()
        m.gate_proj.weight[u, B.OPB[0] + op] = P
        m.gate_proj.weight[u, mid] = P
        m.gate_proj.weight[u, one] = -1.5 * P
        m.up_proj.weight[u, one] = 1.0
        m.down_proj.weight[nflg, u] = 1.0 / (P / 2)
    assert sorted(seen) == ops
    vm.cmp_enable_fix = dict(slots=slots, P=P)
    return slots
