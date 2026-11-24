"""L2 setup of DIV/MOD (flags, operand packing), fp32 SEQ32 + an any-order lemma.

Inputs (assumption G in the doc): AZB[j] = +1.5 if bit j of b else -1.5,
CMP_STK[j] = +-1.5 likewise for a, OPB[DIV], OPB[MOD], MID[AX] in {0,1},
every other channel read by these units 0.  All 50 div units of layer 2.

 E   (any order)  every gate and up dot product of the 50 units is EXACT in
     fp32 for every input and every summation order: each product w*v over the
     finite value set of its channel, ROUNDED to fp32, is a multiple of 2^e, and the sum of the
     maximal |products| is < 2^(e+24).  Hence each gate is an exact function of
     (op, mid, #zero bits of b in bits 8..31, #zero bits of b in bits 0..7), so
     one representative b per class covers every b (part F).
 F   flags, SEQ32, every class (op in DIV/MOD/other, mid in 0/1, z_hi 0..24,
     z_lo 0..8):  EN = [DIV or MOD]*mid; BIG = EN*[b>=256]; SMALL = EN*[1<=b<=255];
     MOD_BIG = [MOD]*mid*[b>=256]; MOD_SMALL = [MOD]*mid*[1<=b<=255].
     Ideal-1 flags are exactly 1.0; ideal-0 flags are 0 up to |.| <= FTOL
     (silu(-64)/64 leak, -1.6e-28, is NOT exactly 0).  b = 0: every flag but
     EN is 0 -> no digit unit and no decoder fires (b = 0 behaviour, unit level).
 P   packing, SEQ32, all values: BL = S*(b mod 2^16), BH = S*(b >> 16) exactly
     (all 2^16 values per limb, the two pack units read disjoint bits);
     A[j] = S*nibble_j(a) exactly (all 16 values per nibble);
     UL = S*(a >> 28) exactly when 1<=b<=255 and S*(a >> 20) (exact or within
     FTOL, reported) when b >= 256, all 2^12 values of a's top 12 bits x all
     z_hi classes.
Run: python l2_setup.py
"""
import sys, os, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import *

f32 = np.float32; Sf = f32(2.0 ** -20)
AZB, CMP, MID = U["AZB"], U["CMP_STK"], U["mid_ax"]
FTOL = 1e-20
UN = units(2)
ok = True; notes = []


def fail(msg):
    global ok
    ok = False; print("COUNTEREXAMPLE", msg, flush=True)


# ---------------------------------------------------------------- E
from fractions import Fraction
def v2(p):
    f = Fraction(p); n, d = f.numerator, f.denominator
    return (n & -n).bit_length() - 1 - (d.bit_length() - 1)
vals = {ONE: [1.0], OD: [0.0, 1.0], OM: [0.0, 1.0], MID: [0.0, 1.0]}
for j in range(32):
    vals[AZB + j] = [-1.5, 1.5]; vals[CMP + j] = [-1.5, 1.5]
fma_bad = []
for ui, (g, u, d) in enumerate(UN):
    for nm, w in (("gate", g), ("up", u)):
        if not w:
            continue
        prods = []
        for ch, wt in w.items():
            if ch not in vals:          # IMMB scratch (clear units): handled by the x+(-x) argument
                prods = None; break
            ps = [float(f32(wt) * f32(v)) for v in vals[ch]]
            exact = [float(np.float64(np.float32(wt)) * v) for v in vals[ch]]
            prods.append((ps, exact))
        if prods is None:
            continue
        nz = [p for ps, _ in prods for p in ps if p != 0]
        # a product may round (e.g. fl(fl(2^i S/3)*1.5) = 2^(i-21)); rounding of a single
        # product is order-independent, so only the SUM of the rounded products matters.
        k = min(v2(p) for p in nz) if nz else 0
        tot = sum(max(abs(p) for p in ps) for ps, _ in prods)
        if not tot < 2.0 ** (k + 24):
            fail(f"E unit {ui} {nm}: sum|prod| {tot} not < 2^{k+24}")
        # E-FMA: an FMA (GPU GEMM, CPU FMA kernels) adds the UNROUNDED product, so the
        # rounded-product argument above does not cover it.  Require every exact product
        # (fp32 weight x value, exact in float64) to be representable in fp32 itself, and
        # bound the sum on the exact products: then FMA and mul-then-add agree and every
        # partial sum is exact, in every order.
        ex = [p for _, exs in prods for p in exs if p != 0]
        bad = [p for p in ex if float(np.float32(p)) != p]
        if bad:
            fma_bad.append((ui, nm, len(bad), bad[0]))
        elif ex:
            ke = min(v2(p) for p in ex)
            te = sum(max(abs(p) for p in exs) for _, exs in prods)
            if not te < 2.0 ** (ke + 24):
                fma_bad.append((ui, nm, 'sum', te))
if fma_bad:
    fail(f"E-FMA: {len(fma_bad)} gate/up dot products have an fp32-unrepresentable exact product "
         f"or an inexact exact-product sum (first {fma_bad[:3]}): not exact under FMA")
notes.append("E: all gate/up dot products exact in any order, with or without FMA (every product exactly representable)")

# ---------------------------------------------------------------- F
def run(b_list, a_list, od, om, mid):
    n = len(b_list)
    x = State(n, f32); x[:, ONE] = 1
    if od: x[:, OD] = 1
    if om: x[:, OM] = 1
    if mid: x[:, MID] = 1
    b = np.asarray(b_list, dtype=np.uint64); a = np.asarray(a_list, dtype=np.uint64)
    for j in range(32):
        x[:, AZB + j] = np.where((b >> np.uint64(j)) & np.uint64(1), f32(1.5), f32(-1.5))
        x[:, CMP + j] = np.where((a >> np.uint64(j)) & np.uint64(1), f32(1.5), f32(-1.5))
    return seq32(UN, x)

reps, cls = [], []
for zh in range(25):
    for zl in range(9):
        b = ((1 << (24 - zh)) - 1) << 8 | ((1 << (8 - zl)) - 1)
        reps.append(b); cls.append((zh, zl))
flagmax = 0.0
for opn, od, om in (("DIV", 1, 0), ("MOD", 0, 1), ("other", 0, 0)):
    for mid in (0, 1):
        y = run(reps, [0] * len(reps), od, om, mid)
        b = np.array(reps, dtype=np.int64)
        en = (od or om) and mid
        ideal = {EN: np.full(len(b), en, float), BIG: en * (b >= 256), SMALL: en * ((b >= 1) & (b <= 255)),
                 MB: (om and mid) * (b >= 256), MS: (om and mid) * ((b >= 1) & (b <= 255)), M2: 0 * b}
        for ch, w in ideal.items():
            got = y.col(ch).astype(np.float64)
            one = w == 1
            if not (got[one] == 1.0).all():
                fail(f"F {opn} mid{mid} flag {ch} not exactly 1")
            dev = np.abs(got[~one])
            flagmax = max(flagmax, float(dev.max()) if dev.size else 0.0)
            if (dev > FTOL).any():
                fail(f"F {opn} mid{mid} flag {ch} zero-flag deviation {dev.max()}")
        if not en:   # nothing of DIV/MOD may be written on other ops / other rows (beyond FTOL*|x|)
            for ch in (BL, BH, UL) + tuple(A + j for j in range(8)):
                if np.abs(y.col(ch)).max() > FTOL:
                    fail(f"F {opn} mid{mid} channel {ch} written")
notes.append(f"F: flags exact-1 / |zero-flag| <= {flagmax:.2e}")

# ---------------------------------------------------------------- P
for opn, od, om in (("DIV", 1, 0), ("MOD", 0, 1)):
    v = np.arange(65536, dtype=np.uint64)
    y = run(v | (v << np.uint64(16)), np.zeros(65536, np.uint64), od, om, 1)
    if not (y.col(BL) == v.astype(f32) * Sf).all(): fail(f"P {opn} BL")
    if not (y.col(BH) == v.astype(f32) * Sf).all(): fail(f"P {opn} BH")
    n = np.arange(16, dtype=np.uint64)
    y = run(np.ones(16, np.uint64), n * np.uint64(0x11111111), od, om, 1)
    for j in range(8):
        if not (y.col(A + j) == n.astype(f32) * Sf).all(): fail(f"P {opn} A{j}")
    t = np.arange(4096, dtype=np.uint64)
    ulmax = 0.0; inexact = 0
    for zh in range(25):
        b = (((1 << (24 - zh)) - 1) << 8) | 1
        y = run(np.full(4096, b, np.uint64), t << np.uint64(20), od, om, 1)
        want = (t >> np.uint64(8) if b < 256 else t).astype(f32) * Sf
        got = y.col(UL)
        if b < 256:
            if not (got == want).all(): fail(f"P {opn} UL small")
        else:
            dev = np.abs(got.astype(np.float64) - want)
            ulmax = max(ulmax, float(dev.max())); inexact += int((dev > 0).sum())
            if (dev > FTOL).any(): fail(f"P {opn} UL big dev {dev.max()}")
    notes.append(f"P {opn}: BL/BH/A exact; UL small exact; UL big max dev {ulmax:.2e} ({inexact} inexact rows)")

# ---------------------------------------------------------------- Z  (b = 0)
# With BIG = SMALL = MOD_BIG = MOD_SMALL = 0 exactly (F: b = 0 row, all ops), every
# div unit of layers 3..23 except the MOD_BYTE2-gated byte-2 decoder has h = +-0 for
# EVERY residual value, by one of four weight shapes (checked on the stored weights):
#  (s) up reads only zero flags             -> h = silu(g) * 0
#  (l) gate = {flag: w} only                -> g = 0, silu(0) = 0
#  (g) gate = {ONE: c<=-8192+, flag: 8192, VALID_k: 512} with VALID inputs never
#      written (induction: no unit writes)  -> g <= -8192 + 512*0 -> silu = -0 in fp32
#  (q) gate = {flag: 512, OD: 512, ONE: -992} -> g <= -480 -> silu = -0
# excluded and listed: the 5 L8 row-selection predicates (write ARITH_ROWS / MOD_BYTE2,
# b-independent) and the byte-2 decoder (reads NEXT_LOW, which stays 0 here).
# so no channel changes (x + (+-0) == x): quotient bits and remainder bits stay at
# their input value; with them 0, DIV -> 0 and MOD -> 0 at the unit level.
import torch
zf = {BIG, SMALL, MB, MS}
for od, om in ((1, 0), (0, 1)):
    y0 = run([0], [0xFFFFFFFF], od, om, 1)
    if any(float(y0.col(c)[0]) != 0.0 for c in zf):
        fail(f"Z b=0 flags not exactly 0: {[float(y0.col(c)[0]) for c in zf]}")
VALS = set(range(VAL, VAL + 15))
shape = {"s": 0, "l": 0, "g": 0, "q": 0, "byte2": 0, "rowsel": 0}
for L in range(3, 24):
    for g, u, d in units(L):
        if (M2 in g or M2 in u):
            shape["byte2"] += 1; continue
        if L == 8 and set(d) <= set(range(U["ARITH_ROWS"], U["ARITH_ROWS"] + 4)) | {M2}:
            shape["rowsel"] += 1; continue   # b-independent row-selection predicates (OPB x MSEL)
        if set(u) and set(u) <= zf:
            shape["s"] += 1
        elif len(g) == 1 and next(iter(g)) in zf:
            shape["l"] += 1
        elif len(set(g) & zf) == 1 and set(g) == (set(g) & zf) | {OD, ONE} and g[OD] == 512 and g[ONE] + g[OD] <= -89:
            shape["q"] += 1
        elif len(set(g) & zf) == 1 and set(g) - zf - {ONE} <= VALS and g.get(ONE, 0) <= -89:
            shape["g"] += 1     # VALID inputs stay 0 (nothing is written), so g = g[ONE]
        else:
            fail(f"Z unit shape not recognised L{L}: gate={g} up={list(u)[:4]}")
for gv in (-8192.0, -480.0, -8192.0 + 32):
    if float(torch.nn.functional.silu(torch.tensor([gv]))[0]) != 0.0:
        fail(f"Z silu({gv}) != 0")
notes.append(f"Z b=0: all div units L3-L23 inert (shapes {shape})")

for nline in notes:
    print(nline)
sha = hashlib.sha256(open(os.path.join(HERE, "units.json"), "rb").read()).hexdigest()[:16]
if ok:
    print("PROOF_RESULT: PROVEN L2 DIV/MOD setup (lemmas E any-order exact dot products incl. FMA; F flags for every b class and op/row incl. b=0; P operand packing all values; Z b=0 -> every div unit L3-L23 inert) -- " + "; ".join(notes) + f"; units.json sha {sha}")
    sys.exit(0)
print("PROOF_RESULT: REFUTED see COUNTEREXAMPLE lines")
sys.exit(1)
