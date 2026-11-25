"""fp32 (SEQ32 order) exhaustion of the MOD remainder byte decoders.

Every unit of the listed layers is evaluated (nothing pruned).  Margin claim:
each output bit channel is within TOL of its ideal value (ARITH_BITS: 0/1;
VBIT: 0/8).  Bit channels are not bit-exact in fp32 (off step-pairs leak
silu(-32)/64), so the claim is a margin, stated with the measured maximum.

 Flags are the values the real L2 units produce (l2_flags, SEQ32), not idealised.
 D-small  layers 19..23, input UL = S*r, every (b, r) with 1<=b<=255, 0<=r<b.
          MOD: ARITH_BITS[0..7] = bits(r), ARITH_BITS[8..31] = 0.
          DIV: the decoders write nothing to ARITH_BITS / VBIT (|delta| <= TOL).
 D-big    layers 21..23, every distinct L2 flag vector of the b>=256 classes, input UL = S*lo, UH = S*hi,
          all lo, hi in 0..65535.  The two limbs' unit sets read and write
          disjoint channels (asserted below from the weights), and SEQ32
          accumulates each channel only over the units that write it, so the
          joint domain 2^32 factorises: enumerate lo = hi = v, v in 0..65535.
          MOD: ARITH_BITS[0..31] = bits(lo + 65536 hi); VBIT[0..7] = 8*bits(lo & 255).
          DIV: no write to ARITH_BITS / VBIT.
 D-byte2  layer 23 at the later byte-2 row, flags MOD_BYTE2=1 (others 0),
          input NEXT_LOW = S*v (the L23 attention copy of byte 2; assumption
          ATT2 in the doc), all v in 0..255.  VBIT[0..7] = 8*bits(v).
Run: python decoders.py [--smoke]
"""
import sys, os, time, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import *

smoke = "--smoke" in sys.argv
V4B = U.get("divide") == "v4b"
f32 = np.float32; Sf = f32(2.0 ** -20)
TOL = 1e-9
res = {}; ok = True; bad = None


def run(layers, x):
    for L in layers:
        x = seq32(units(L), x)
    return x


def check(name, y, want):
    global ok, bad
    dev = 0.0
    for ch, w in want.items():
        d = np.abs(y.col(ch).astype(np.float64) - w)
        dev = max(dev, float(d.max()))
        if (d > TOL).any() and ok:
            i = int(np.argmax(d)); ok = False
            bad = (name, ch, i, float(y.col(ch)[i]), float(w[i]))
            print("COUNTEREXAMPLE", bad, flush=True)
    res[name] = max(dev, res.get(name, 0.0))
    print(name, "max dev", dev, flush=True)


# ---- D-small: every (b, r) with 1 <= b <= 255, 0 <= r < b; real L2 flags for b
bb = np.concatenate([np.full(b, b) for b in range(1, 256 if not smoke else 12)])
rr = np.concatenate([np.arange(b) for b in range(1, 256 if not smoke else 12)])
for od in (0, 1):
    x = State(len(rr), f32); x[:, ONE] = 1; x[:, OD if od else OM] = 1
    for ch, val in l2_flags(bb, od).items():
        x[:, ch] = val
    x[:, UL] = rr.astype(f32) * Sf
    y = run(range(19, 24), x)
    if od:   # DIV: decoders must not disturb the quotient bits / VBIT
        check("D-small DIV no-write", y, {**{QB + i: np.zeros(len(rr)) for i in range(32)},
                                          **{VBIT + i: np.zeros(len(rr)) for i in range(8)}})
    else:
        check("D-small MOD", y, {QB + i: ((rr >> i) & 1).astype(np.float64) if i < 8 else np.zeros(len(rr)) for i in range(32)})

# ---- D-big: limb independence from the weights
lim = {0: set(), 1: set()}
for L in (21, 22, 23):
    for g, u, d in units(L):
        rd = (set(g) | set(u)) - {ONE, BIG, SMALL, EN, OD, OM, MB, MS, M2}
        chans = rd | set(d)
        tags = {0 if (c in (UL,) or c in (BOR + 0, BOR + 2) or QB <= c < QB + 16 or VBIT <= c < VBIT + 8) else
                1 if (c in (UH,) or c in (BOR + 1, BOR + 3) or QB + 16 <= c < QB + 32) else 9 for c in chans}
        if not chans:
            continue
        if len(tags) != 1:
            # units of the other paths (byte2 decoder reads NEXT_LOW) are inert here (MOD_BYTE2=0): allowed only if gated
            assert NLO in rd or tags == {9} or M2 in g or M2 in u, (L, sorted(chans))
            continue
        t = tags.pop()
        if t in (0, 1):
            lim[t] |= chans
assert lim[0] and lim[1] and not (lim[0] & lim[1]), "limb channel sets overlap"
print("limb channel sets", len(lim[0]), len(lim[1]), "disjoint")
v = np.arange(0, 65536 if not smoke else 600)
# the flag vector for b >= 256 depends only on the class (z_hi, z_lo) (l2_setup lemma E);
# enumerate every DISTINCT flag vector that occurs over all classes.
reps = np.array([((1 << (24 - zh)) - 1) << 8 | ((1 << (8 - zl)) - 1) for zh in range(24) for zl in range(9)], np.uint64)
for od in (0, 1):
    F = l2_flags(reps, od)
    tuples = sorted({tuple(float(F[ch][i]) for ch in FLAGCH) for i in range(len(reps))})
    print("distinct big-class flag vectors", "DIV" if od else "MOD", tuples)
    for tup in tuples:
        x = State(len(v), f32); x[:, ONE] = 1; x[:, OD if od else OM] = 1
        for ch, val in zip(FLAGCH, tup):
            x[:, ch] = f32(val)
        x[:, UL] = v.astype(f32) * Sf; x[:, UH] = v.astype(f32) * Sf
        y = run((21, 22, 23), x)
        if od:
            check("D-big DIV no-write", y, {**{QB + i: np.zeros(len(v)) for i in range(32)},
                                            **{VBIT + i: np.zeros(len(v)) for i in range(8)}})
        else:
            want = {QB + i: ((v >> (i % 16)) & 1).astype(np.float64) for i in range(32)}
            if V4B:   # v4b writes no VBIT: byte 0 is emitted by the base path from ARITH_BITS
                want.update({VBIT + i: np.zeros(len(v)) for i in range(8)})
            else:
                want.update({VBIT + i: 8.0 * ((v >> i) & 1) for i in range(8)})
            check("D-big MOD", y, want)

# ---- D-byte2 (absent in v4b: byte 2 rides the base head-2 copy of ARITH_BITS[16..23])
v = np.arange(0, 256)
if V4B:
    assert not any(M2 in g or M2 in u for g, u, d in units(23)), "v4b must have no MOD_BYTE2 units"
    x = blank(len(v), f32, [M2]); x[:, NLO] = v.astype(f32) * Sf
    y = run((23,), x)
    check("D-byte2 (v4b: none)", y, {VBIT + i: np.zeros(len(v)) for i in range(8)})
if not V4B:
    x = blank(len(v), f32, [M2]); x[:, NLO] = v.astype(f32) * Sf
    y = run((23,), x)
    check("D-byte2", y, {VBIT + i: 8.0 * ((v >> i) & 1) for i in range(8)})

sha = hashlib.sha256(open(UNITS_FILE, "rb").read()).hexdigest()[:16]
if smoke:
    print(f"PROOF_RESULT: INCONCLUSIVE smoke slice; ok={ok} devs={res}")
    sys.exit(2)
if ok:
    print(f"PROOF_RESULT: PROVEN SEQ32 MOD decoders (+ DIV no-write): D-small all (b<=255, r<b), D-big all lo,hi<65536 (limb-factorised), D-byte2 all v<256; every output bit within {max(res.values()):.2e} of ideal (claim <= {TOL}); units.json sha {sha}")
    sys.exit(0)
print(f"PROOF_RESULT: REFUTED {bad}")
sys.exit(1)
