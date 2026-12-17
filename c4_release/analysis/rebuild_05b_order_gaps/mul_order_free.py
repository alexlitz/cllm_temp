"""Order-free exactness and correctness of every MUL accumulator of the 0.5B (fix 'mul'), for ALL
32-bit operands, on the REAL built weights (sparse export; the state-dict sha is printed and must
match the build record NPZ.json).

Domain: the MUL AX-marker row.  Inputs there (assumptions, as for the divide, REBUILD_05B_V4_DIVIDE §3.1):
  G'  the operand bits CMP_STK[0..31] (a, the popped STK) and AZB[0..31] (b, the AX) are exact +-1.5
      (the CIF trace of mul_wrap shows radius 0 on both bands), OPB[MUL] = MID[AX] = ONE = 1 exactly;
  N   RMSNorm is the identity (exact power-of-two anchors);
  NI' no other unit and no attention head writes MUL_EN / MUL_COL / MUL_CARRY / ARITH_BITS on the MUL row
      except by leaks of OFF units (listed below with their count), and those lanes are 0 before the MUL writes.
Checks (A1: any summation tree, FMA or not; A5: silu(x) = x for x >= 32, |silu| <= 2^-148 for x <= -104,
silu(0) within 2^-149):
  (U) unit inventory: the L8 enable, the 528 L10 products, the 2*max_c istep units of each L11+c, each
      with exactly the expected gate/up/down support and values (read from the weights, not retyped);
  (G) every gate/up dot product: all terms multiples of 2^e, sum of max |terms| <= 2^(e+24), on every state;
  (R) every gate on every state is in {<= -104} U {0} U {>= 32};
  (D) every down row (MUL_EN, MUL_COL[c], ARITH_BITS[4c+b], MUL_CARRY[c]): ON terms on the 2^e grid with
      sum of maxima <= 2^(e+24), OFF leaks (A5) far below 2^(e-26) (lemma SNAP);
  (S) semantics, exhaustive: products give MUL_COL[c] = S_c/128 for every bit pattern of the 4c..4c+3 diagonals
      (unit-wise: each unit outputs its value iff both bits are set); every column bank maps every
      t in [0, max_c] to bits(t mod 16) and carry (t // 16)/128 exactly;
  (Z) Z3: for all 32-bit a, b the column recurrence t_c = S_c + floor(t_{c-1}/16) stays <= max_c and
      sum_c 16^c (t_c mod 16) == a*b mod 2^32.
  python mul_order_free.py NPZ
"""
from __future__ import annotations
import json, sys, time
from fractions import Fraction as Fr
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from c4_min import autonomous_qwen05b_divmod_base as BASE  # noqa: E402
from c4_min import isa  # noqa: E402

OFF_MAX, ON_MIN = Fr(-104), Fr(32)
LEAK = 2.0 ** -148
t0 = time.time()
log = lambda m: print(f"[{time.time() - t0:7.1f}s] {m}", flush=True)
npz = Path(sys.argv[1]).expanduser().resolve()
z = np.load(npz)
meta = json.loads(bytes(z["meta"]).decode())
SHA = meta["state_dict_sha256"]
rec = json.loads(Path(str(npz) + ".json").read_text())
assert rec["sha256"] == SHA, (rec["sha256"], SHA)
B = BASE.Bands()
ONE = B.ONE[0]
OP = B.OPB[0] + isa.MUL
MID = B.MID[0] + BASE.MID_NAMES.index("AX")
EN = B.MUL_EN[0]
COL = [B.MUL_COL[0] + c for c in range(8)]
CAR = [B.MUL_CARRY[0] + c for c in range(8)]
BITS = [B.ARITH_BITS[0] + k for k in range(32)]
STK = [B.CMP_STK[0] + k for k in range(32)]
AZB = [B.AZB[0] + k for k in range(32)]
MUL_LANES = set([EN] + COL + CAR + BITS)
fails = []


def tensor(key):
    m = meta["tensors"][key]
    idx, val, shape = z[f"i{m['slot']}"], z[f"v{m['slot']}"], tuple(m["shape"])
    return idx // shape[1], idx % shape[1], val.astype(np.float64), shape


def rows_of(key):
    r, c, v, shape = tensor(key)
    out = {}
    for a, b, w in zip(r.tolist(), c.tolist(), v.tolist()):
        out.setdefault(a, {})[b] = Fr(w)
    return out


def cols_of(key):
    r, c, v, shape = tensor(key)
    out = {}
    for a, b, w in zip(r.tolist(), c.tolist(), v.tolist()):
        out.setdefault(b, {})[a] = Fr(w)
    return out


def v2(x):
    x = Fr(x)
    if x == 0:
        return 10 ** 6
    n, d = x.numerator, x.denominator
    return ((n & -n).bit_length() - 1) - ((d & -d).bit_length() - 1)


def lg2ceil(x):
    x = Fr(x)
    k = 0
    while Fr(2) ** k < x:
        k += 1
    while k > -200 and Fr(2) ** (k - 1) >= x:
        k -= 1
    return k


def grid_ok(terms_by_state):
    """terms_by_state: list of term lists (Fractions) over states. Returns worst ratio sum max|t| / 2^(e+24)
    with e = min lsb over all non-zero terms over all states (a common grid), or None if fine trivially."""
    allterms = [t for ts in terms_by_state for t in ts if t != 0]
    if not allterms:
        return 0.0, None
    e = min(v2(t) for t in allterms)
    n = max(len(ts) for ts in terms_by_state)
    smax = [Fr(0)] * n
    for ts in terms_by_state:
        for i, t in enumerate(ts):
            smax[i] = max(smax[i], abs(t))
    ratio = float(sum(smax) / Fr(2) ** (e + 24))
    return ratio, e


# ---------------------------------------------------------------- inventory (U)
families = {}
for L in [8] + list(range(10, 19)):
    p = f"model.layers.{L}.mlp."
    gate, up, down = rows_of(p + "gate_proj.weight"), rows_of(p + "up_proj.weight"), cols_of(p + "down_proj.weight")
    families[L] = (gate, up, down)
worst = {}
foreign = {}


def note(name, ratio):
    worst[name] = max(worst.get(name, 0.0), ratio)
    if ratio > 1.0:
        fails.append((name, ratio))


def silu_exact(g):
    if g >= ON_MIN:
        return g, 0.0
    if g == 0:
        return Fr(0), 2.0 ** -149
    if g <= OFF_MAX:
        return Fr(0), LEAK
    raise AssertionError(f"gate {g} in the transition region")


# L8 enable
gate, up, down = families[8]
en_units = sorted(u for u, w in down.items() if EN in w)
assert len(en_units) == 1, en_units
u = en_units[0]
assert set(gate[u]) == {OP, MID, ONE} and up[u] == {ONE: Fr(1)} and set(down[u]) == {EN}, (gate[u], up[u], down[u])
Pg = gate[u][OP]
assert gate[u][MID] == Pg and gate[u][ONE] == -Pg * Fr(3, 2)
states = [(o, m) for o in (0, 1) for m in (0, 1)]
note("L8 enable gate", grid_ok([[gate[u][OP] * o, gate[u][MID] * m, gate[u][ONE]] for o, m in states])[0])
for o, m in states:
    g = gate[u][OP] * o + gate[u][MID] * m + gate[u][ONE]
    h, _ = silu_exact(g)
    val = h * down[u][EN]
    assert val == (1 if (o and m) else 0), (o, m, val)
# L8 foreign writers of MUL lanes
for L, (gate, up, down) in families.items():
    pass

log("L8 enable ok")
# L10 products
gate, up, down = families[10]
prod = sorted(u for u, w in down.items() if any(c in w for c in COL))
assert len(prod) == 528, len(prod)
seen = set()
col_terms = {c: [] for c in range(8)}      # (max ON term) per unit
for u in prod:
    g = gate[u]
    assert up[u] == {ONE: Fr(1)}, up[u]
    ls = [k for k in range(32) if STK[k] in g]
    rs = [k for k in range(32) if AZB[k] in g]
    assert len(ls) == 1 and len(rs) == 1 and set(g) == {OP, MID, ONE, STK[ls[0]], AZB[rs[0]]}, g
    l, r = ls[0], rs[0]
    deg = l + r
    assert deg < 32 and (l, r) not in seen
    seen.add((l, r))
    P = g[STK[l]]
    assert g[AZB[r]] == P and g[OP] == Fr(3, 2) * P and g[MID] == Fr(3, 2) * P and g[ONE] == -Fr(11, 2) * P, g
    assert set(down[u]) == {COL[deg // 4]}, down[u]
    states = [(x, y) for x in (Fr(3, 2), Fr(-3, 2)) for y in (Fr(3, 2), Fr(-3, 2))]
    terms = [[g[OP], g[MID], g[STK[l]] * x, g[AZB[r]] * y, g[ONE]] for x, y in states]
    note("L10 product gate", grid_ok(terms)[0])
    for (x, y), ts in zip(states, terms):
        gv = sum(ts)
        h, _ = silu_exact(gv)
        out = h * down[u][COL[deg // 4]]
        want = Fr(1 << (deg % 4), 128) if (x > 0 and y > 0) else 0
        assert out == want, (l, r, x, y, out, want)
    col_terms[deg // 4].append(Fr(1 << (deg % 4), 128))
assert len(seen) == 528
for c in range(8):
    # down row MUL_COL[c]: every ON term is a multiple of 2^-7; maxima sum
    ratio, e = grid_ok([col_terms[c]])
    note("L10 down MUL_COL", ratio)
    n_off = len(col_terms[c])
    # leaks of OFF units below the SNAP threshold of the smallest non-zero value (2^-7) and below 2^(e-26)
    assert n_off * LEAK < 2.0 ** (e - 26)
    note("L10 residual MUL_COL", float(sum(col_terms[c]) / Fr(2) ** (e + 24)))

log("L10 products ok")
# L11..L18 digit banks
maxima = []
prev = 0
for c in range(8):
    raw = sum((d + 1) * (1 << (d % 4)) for d in range(4 * c, 4 * c + 4))
    maxima.append(raw + prev // 16)
    prev = maxima[-1]
bank_out = {}
for c in range(8):
    L = 11 + c
    gate, up, down = families[L]
    us = sorted(u for u, g in gate.items() if EN in g)
    assert len(us) == 2 * maxima[c], (L, len(us), maxima[c])
    tvals = list(range(0, maxima[c] + 1))
    lanes = set()
    per_lane_terms = {}
    exact_out = {t: {} for t in tvals}
    for u in us:
        g = gate[u]
        assert up[u] == {ONE: Fr(1)}, up[u]
        want_support = {COL[c], EN, ONE} | ({CAR[c - 1]} if c else set())
        assert set(g) == want_support, (L, u, g)
        Gc = g[COL[c]] / 128
        if c:
            assert g[CAR[c - 1]] == g[COL[c]]
        E = g[EN]
        for d, w in down[u].items():
            assert d in set(BITS[4 * c:4 * c + 4]) | {CAR[c]}, (L, u, d)
            lanes.add(d)
        # states: t in [0, max_c] on the MUL row (MUL_EN = 1); (G) and (R)
        terms = []
        for t in tvals:
            col = Fr(t, 128)       # any split of t between COL and CARRY gives the same multiples of G
            ts = [g[COL[c]] * col, g[EN] * 1, g[ONE]] + ([g[CAR[c - 1]] * 0] if c else [])
            terms.append(ts)
            gv = sum(ts)
            h, _ = silu_exact(gv)
            for d, w in down[u].items():
                exact_out[t][d] = exact_out[t].get(d, Fr(0)) + h * w
                per_lane_terms.setdefault(d, {}).setdefault(t, []).append(h * w)
        # worst split: t carried entirely in COL or in CARRY: the per-term maxima of both
        if c:
            terms += [[g[COL[c]] * 0, g[EN], g[ONE], g[CAR[c - 1]] * Fr(t, 128)] for t in tvals]
            terms += [[g[COL[c]] * Fr(maxima[c] - maxima[c - 1] // 16, 128), g[EN], g[ONE], g[CAR[c - 1]] * Fr(maxima[c - 1] // 16, 128)]]
        note("L11-18 digit gate", grid_ok(terms)[0])
        # off-row (MUL_EN = 0, any t in range): gate <= -104
        for t in (0, maxima[c]):
            gv = g[COL[c]] * Fr(t, 128) + g[ONE]
            assert gv <= OFF_MAX, (L, u, t, gv)
    for t in tvals:
        o = exact_out[t]
        for b in range(4):
            assert o.get(BITS[4 * c + b], Fr(0)) == ((t % 16) >> b) & 1, (c, t, b, o)
        assert o.get(CAR[c], Fr(0)) == Fr(t // 16, 128), (c, t, o.get(CAR[c]))
    for d, bystate in per_lane_terms.items():
        ratio, e = grid_ok(list(bystate.values()))
        note("L11-18 down " + ("CARRY" if d in CAR else "BITS"), ratio)
        assert 2 * len(us) * LEAK < 2.0 ** (e - 26)
    bank_out[c] = lanes

log("digit banks ok")
# foreign writers of the MUL lanes in L8..L18 (other units that are OFF on the MUL row by NI')
for L, (gate, up, down) in families.items():
    mine = set()
    if L == 8:
        mine = set(en_units)
    elif L == 10:
        mine = set(prod)
    else:
        mine = set(u for u, g in gate.items() if EN in g)
    for u, w in down.items():
        if u in mine:
            continue
        hit = MUL_LANES & set(w)
        if hit:
            foreign.setdefault(L, []).append(u)
    # readers of MUL scratch outside the MUL units
    for u, g in gate.items():
        if u in mine:
            continue
        rd = (set(COL) | set(CAR) | {EN}) & (set(g) | set(up.get(u, {})))
        assert not rd, (L, u, rd)

# attention heads writing the MUL lanes in L8..L18
att_writers = {}
for L in range(8, 19):
    r, c, v, shape = tensor(f"model.layers.{L}.self_attn.o_proj.weight")
    hit = sorted(set(int(x) for x in r if int(x) in MUL_LANES))
    if hit:
        att_writers[L] = hit

# (Z) composition
# From the inventory (U/S): MUL_COL[c] = S_c/128 with S_c = sum over the products of column c of
# 2^(deg%4) a_l b_r, and every (l, r) with l + r < 32 occurs exactly once, so
#   sum_c 16^c S_c = sum_{l+r<32} 2^(l+r) a_l b_r  ==  a*b (mod 2^32)   (the l+r >= 32 terms are 0 mod 2^32).
# The digit banks give d_c = t_c mod 16, carry_c = t_c div 16, t_c = S_c + carry_{c-1} (exhaustive, above).
# Z3 (integer arithmetic, S_c free in [0, raw_c]): t_c <= max_c and sum_c 16^c d_c == (sum_c 16^c S_c) mod 2^32.
# (A bit-vector multiplier-equivalence query is avoided on purpose: it does not finish.)
import z3  # noqa: E402
coef = {}
for (l, r) in seen:
    coef[l + r] = coef.get(l + r, 0) + 1
assert all(coef[d] == d + 1 for d in range(32)), coef
raws = [sum((d + 1) * (1 << (d % 4)) for d in range(4 * c, 4 * c + 4)) for c in range(8)]
Sv = [z3.Int(f"S{c}") for c in range(8)]
s = z3.Solver()
for c in range(8):
    s.add(Sv[c] >= 0, Sv[c] <= raws[c])
carry = z3.IntVal(0)
digits = z3.IntVal(0)
bound_bad = []
for c in range(8):
    t = Sv[c] + carry
    bound_bad.append(t > maxima[c])
    digits = digits + (16 ** c) * (t % 16)
    carry = t / 16
total = sum((16 ** c) * Sv[c] for c in range(8))
s.add(z3.Or(z3.Or(*bound_bad), digits != total % (2 ** 32)))
zres = s.check()
z_ok = zres == z3.unsat
if not z_ok:
    fails.append(("Z3 composition", str(zres)))

summary = dict(sha256=SHA, worst_ratio=worst, foreign_off_writers={L: len(v) for L, v in foreign.items()},
               attention_writers=att_writers, z3=str(zres), maxima=maxima, seconds=round(time.time() - t0, 1))
print(json.dumps(summary, indent=1))
if att_writers:
    fails.append(("attention writes a MUL lane in L8..L18", att_writers))
if fails:
    print(f"PROOF_RESULT: REFUTED MUL order-free on {SHA[:8]}: {fails[:4]}")
    sys.exit(1)
print(f"PROOF_RESULT: PROVEN every MUL accumulator of {SHA[:8]} (L8 enable, 528 L10 products, L11-L18 digit/carry banks: "
      f"gate dot products, silu regimes, ON products, down rows, residual adds) is exact in every fp32 summation order incl. FMA, "
      f"and the column recurrence gives a*b mod 2^32, for all 32-bit a, b (coefficient map read from the weights + Z3 unsat); worst grid ratio "
      f"{max(worst.values()):.4g} of 2^24; cond. G', N, NI' ({sum(len(v) for v in foreign.values())} foreign OFF writers listed)")
