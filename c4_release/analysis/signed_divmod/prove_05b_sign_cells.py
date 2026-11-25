"""Exhaustive proof of the signed-DIV/MOD cells of llmvm-qwen2.5-0.5b
build(version=4, signed_divmod=True), on the REAL built weights (nothing retyped, nothing
sampled).  The unsigned v4b divider between them is unchanged (its order-free / SES / decoder
proofs, docs/REBUILD_05B_V4_DIVIDE.md, cover every a, b in [0, 2^32); |a|, |b| <= 2^31 are
such inputs).

Every new unit is a conjunction predicate (the v2 exact-setup cell): gate = g*(sum of
literal terms - threshold), up = ONE, down = w/(g/2).  Part S checks that structure on
every unit read from the weights: each bit literal has gate weight exactly +-g (inputs
+-1.5: CMP_STK / AZB at L2 and L12) or +-g on a 0/1 input (L23), each one-hot "ones" term
exactly 1.5g (L2/L12) or GUARD*g = 65536g (L23 row one-hot and NEG23), and the bias puts the threshold exactly 1/2 (in input
units) below the all-literals-hold maximum, so the gate is exactly +g/2 when all hold and
<= -g/2 otherwise -- the ON/OFF values of the existing exact-step argument (silu(g/2)
exact; OFF gates exact zeros at this g, A5).  The unit then contributes exactly w*[all
literals hold] to each lane it writes.  Every gate dot product and every new down row is
checked any-order exact (E: all products multiples of 2^e, sum|products| < 2^(e+24)).

With that, the cells are finite sums of indicators, checked EXHAUSTIVELY:

  L2  (per op DIV, MOD; row MID=AX):
      BL == S*(|b| mod 2^16), BH == S*(|b| >> 16)               for all 2^32 b
      A[d] == S*nibble_{7-d}(|a|)                                for all 2^32 a
      UL == S*((|a| >> 20) + SM(b)*((|a| >> 28) - (|a| >> 20)))  : the UL units split by
            their divisor literals into classes {none, hi24-clear, hi24-set,
            hi24-set & low8-clear}; per class the dividend part is exhausted over all 2^32 a,
            and SM(b) = [hi24c]+[hi24s]-[hi24s,lo8c] == [|b| < 256] over all 2^32 b
      flags: BIG == [|b| >= 256], SMALL == [1 <= |b| <= 255], MOD_BIG/MOD_SMALL likewise
            (MOD row only), EN == 1                               for all 2^32 b
  L12 NEG == [DIV](a31 XOR b31) + [MOD] a31                      for all 2x2 signs x ops
  L23 on byte row k (k = 0..3), for all x in [0, 2^(8k+8)) and NEG in {0, 1}:
      sum of the VBIT corrections of bit jj == 8*(m_{8k+jj} - x_{8k+jj}),
      m = NEG ? (2^32 - x) mod 2^32 : x   (the base cell writes 8x-4; the sum is 8m-4)

    python3 prove_05b_sign_cells.py --part l2|l12|l23|struct [--shard i/n]
"""
import argparse
import os
import sys
import time
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, REPO)
for k, v in [("USE_TF", "0"), ("USE_FLAX", "0"), ("OMP_NUM_THREADS", "2")]:
    os.environ.setdefault(k, v)
W32 = 1 << 32
CH = 1 << 24


def build():
    import torch
    from c4_min import autonomous_qwen05b_divmod_endpark as EP
    from c4_min import autonomous_qwen05b_divmod as DM
    vm = EP.build(version=4, signed_divmod=True)
    assert vm.signed_divmod
    return vm, DM, torch


def units_of(vm, layer, writes_any):
    """[(unit index, gate dict, bias, up dict, down dict)] of div units of `layer` that write
    any lane in writes_any (read from the weights)."""
    m = vm.model.model.layers[layer].mlp
    lo, hi = vm.div_unit_ranges[layer]
    one = vm.B.ONE[0]
    G = m.gate_proj.weight[lo:hi].detach().double().numpy()
    U = m.up_proj.weight[lo:hi].detach().double().numpy()
    D = m.down_proj.weight[:, lo:hi].detach().double().numpy()
    out = []
    for r in range(hi - lo):
        dn = {int(c): float(D[c, r]) for c in np.nonzero(D[:, r])[0]}
        if not (set(dn) & set(writes_any)):
            continue
        g = {int(c): float(G[r, c]) for c in np.nonzero(G[r])[0]}
        bias = g.pop(one, 0.0)
        up = {int(c): float(U[r, c]) for c in np.nonzero(U[r])[0]}
        out.append((lo + r, g, bias, up, dn))
    return out


def as_predicate(u, gain, bitch, onech, onew):
    """Check S: return (literals {ch: +1/-1}, ones set, effective writes {lane: w})."""
    idx, g, bias, up, dn = u
    one = None
    lits, ones = {}, set()
    for c, w in g.items():
        if c in onech:
            assert w == onew * gain, (idx, c, w)
            ones.add(c)
        else:
            assert c in bitch and abs(w) == gain, (idx, c, w)
            lits[c] = 1 if w > 0 else -1
    lv = 1.5 if onew == 1.5 else 1.0          # literal input magnitude
    if onew == 1.5:                           # +-1.5 literals: max = 1.5*(n_ones + n_lits)
        top = 1.5 * (len(ones) + len(lits))
    else:                                     # 0/1 inputs: max = #positive literals + #ones
        top = onew * len(ones) + sum(1 for v in lits.values() if v > 0)
    assert bias == -gain * (top - 0.5), (idx, bias, top)
    assert len(up) == 1 and list(up.values())[0] == 1.0, (idx, up)
    eff = {c: w * gain / 2 for c, w in dn.items()}
    # E: gate products are multiples of gain/2 with sum|.| < 2^(e+24)
    tot = sum(abs(w) * (1.5 if c not in onech or onew == 1.5 else 1.0) for c, w in g.items()) + abs(bias)
    e = Fraction(gain / 2)
    assert tot < float(e) * 2 ** 24, (idx, tot)
    return lits, ones, eff


def masks(lits, base):
    p = n = 0
    for c, v in lits.items():
        b = c - base
        assert 0 <= b < 32
        if v > 0:
            p |= 1 << b
        else:
            n |= 1 << b
    return np.uint32(p), np.uint32(n)


def holds(x, pm, nm):
    return ((x & pm) == pm) & ((x & nm) == 0)


def mag(x):
    x = x.astype(np.int64)
    return np.where(x >= (1 << 31), W32 - x, x)


def check_down_exact(effs, lanes):
    """E for the down rows: per lane, all effective terms multiples of 2^e and
    sum|.| < 2^(e+24)."""
    for lane in lanes:
        ws = [abs(e[lane]) for e in effs if lane in e]
        if not ws:
            continue
        k = min(Fraction(w).denominator for w in ws)
        e = min(int(np.floor(np.log2(float(Fraction(w))))) for w in ws)
        # smallest power of two dividing every term
        p = min((Fraction(w).numerator & -Fraction(w).numerator).bit_length() - 1
                - (Fraction(w).denominator.bit_length() - 1) for w in ws)
        assert sum(ws) < 2.0 ** (p + 24), (lane, sum(ws), p)


def part_l2(vm, lo, hi):
    B = vm.B
    gain = vm.step_gain
    L = vm.div_layout
    F = vm.div_flags
    S = 2.0 ** -20
    azb, stk = B.AZB[0], B.CMP_STK[0]
    od = B.OPB[0] + 28
    om = B.OPB[0] + 29
    mid = B.MID[0] + 1   # MID_NAMES index of AX
    from c4_min import autonomous_qwen05b_divmod_base as BASE
    assert BASE.MID_NAMES.index("AX") == 1
    lanes = [L["BL"], L["BH"], L["UL"]] + [L["A"] + d for d in range(8)] + \
        [F["enable"], F["big"], F["small"], F["mod_big"], F["mod_small"]]
    us = units_of(vm, 2, lanes)
    bitch = set(range(azb, azb + 32)) | set(range(stk, stk + 32))
    preds = []
    for u in us:
        if u[1] == {} or set(u[1]) <= {od, om, mid}:      # enable / mod-enable units (no literals)
            idx, g, bias, up, dn = u
            preds.append((u, None))
            continue
        preds.append((u, as_predicate(u, gain, bitch, {od, om, mid}, 1.5)))
    effs = [p[1][2] for p in preds if p[1]]
    check_down_exact(effs, lanes)
    report = []
    for opname, op in (("DIV", od), ("MOD", om)):
        act = [p for u, p in preds if p and op in p[1] and mid in p[1]]
        assert all(p[1] <= {op, mid} for p in act)
        def split(p):
            a = {c: v for c, v in p[0].items() if stk <= c < stk + 32}
            b = {c: v for c, v in p[0].items() if azb <= c < azb + 32}
            return a, b
        # ---- divisor-only lanes: BL, BH, flags, over all b ----
        bl_terms, flag_terms = [], {k: [] for k in ("big", "small", "mod_big", "mod_small")}
        for p in act:
            a, b = split(p)
            for lane, w in p[2].items():
                if lane in (L["BL"], L["BH"]):
                    assert not a
                    bl_terms.append((lane, masks(b, azb), w))
                for k in flag_terms:
                    if lane == F[k]:
                        assert not a
                        flag_terms[k].append((masks(b, azb), w))
        # constant (literal-free) flag writes: the enable units (gate on ones only)
        const = {k: 0.0 for k in flag_terms}
        for u, p in preds:
            if p is None:                      # literal-free units (enable flags): evaluate the gate
                idx, g, bias, up, dn = u
                x = {od: float(op == od), om: float(op == om), mid: 1.0}
                val = sum(w * x[c] for c, w in g.items()) + bias
                assert up == {vm.B.ONE[0]: 1.0}, (idx, up)
                assert val == gain / 2 or val <= -gain / 2, (idx, val)
                if val == gain / 2:
                    for k in const:
                        if F[k] in dn:
                            const[k] += dn[F[k]] * gain / 2
        for start in range(lo, hi, CH):
            b = np.arange(start, min(start + CH, hi), dtype=np.uint64).astype(np.uint32)
            mb = mag(b)
            got = {L["BL"]: np.zeros(len(b)), L["BH"]: np.zeros(len(b))}
            for lane, (pm, nm), w in bl_terms:
                got[lane] += w * holds(b, pm, nm)
            assert np.array_equal(got[L["BL"]], S * (mb % 65536)), (opname, start)
            assert np.array_equal(got[L["BH"]], S * (mb >> 16)), (opname, start)
            fl = {}
            for k, ts in flag_terms.items():
                v = np.full(len(b), const[k])
                for (pm, nm), w in ts:
                    v += w * holds(b, pm, nm)
                fl[k] = v
            if opname == "DIV":
                want_big, want_small = (mb >= 256), (mb >= 1) & (mb <= 255)
                # BIG gets the always-on enable write; MOD flags off on the DIV row
                assert np.array_equal(fl["big"], want_big.astype(float)), (opname, "big", start)
                assert np.array_equal(fl["small"], want_small.astype(float)), (opname, "small", start)
                assert not fl["mod_big"].any() and not fl["mod_small"].any(), (opname, "mod flags", start)
            else:
                assert np.array_equal(fl["mod_big"], (mb >= 256).astype(float)), (opname, "mb", start)
                assert np.array_equal(fl["mod_small"], ((mb >= 1) & (mb <= 255)).astype(float)), (opname, "ms", start)
                assert np.array_equal(fl["big"], (mb >= 256).astype(float)), (opname, "big", start)
                assert np.array_equal(fl["small"], ((mb >= 1) & (mb <= 255)).astype(float)), (opname, "small", start)
        # ---- dividend lanes: A digits (dividend-only), UL by divisor class ----
        HI24C = frozenset((azb + j, -1) for j in range(8, 32))
        HI24S = frozenset((azb + j, 1) for j in range(8, 32))
        LO8C = frozenset((azb + j, -1) for j in range(8))
        classes = {frozenset(): "none", HI24C: "c", HI24S: "s", HI24S | LO8C: "sz"}
        a_terms = {d: [] for d in range(8)}
        ul = {"none": [], "c": [], "s": [], "sz": []}
        for p in act:
            a, b = split(p)
            for lane, w in p[2].items():
                for d in range(8):
                    if lane == L["A"] + d:
                        assert not b
                        a_terms[d].append((masks(a, stk), w))
                if lane == L["UL"]:
                    cls = classes[frozenset(b.items())]
                    ul[cls].append((masks(a, stk), w))
        for start in range(lo, hi, CH):
            a = np.arange(start, min(start + CH, hi), dtype=np.uint64).astype(np.uint32)
            ma = mag(a)
            for d in range(8):
                v = np.zeros(len(a))
                for (pm, nm), w in a_terms[d]:
                    v += w * holds(a, pm, nm)
                assert np.array_equal(v, S * ((ma >> (4 * (7 - d))) & 15)), (opname, d, start)
            fc = {}
            for cls, ts in ul.items():
                v = np.zeros(len(a))
                for (pm, nm), w in ts:
                    v += w * holds(a, pm, nm)
                fc[cls] = v
            assert np.array_equal(fc["none"], S * (ma >> 20)), (opname, "UL", start)
            d_ = S * ((ma >> 28) - (ma >> 20))
            assert np.array_equal(fc["c"], d_) and np.array_equal(fc["s"], d_) and \
                np.array_equal(fc["sz"], -d_), (opname, "UL-small", start)
            b = a                                   # SM over all b: same domain
            mb = mag(b)
            sm = holds(b, *masks(dict(HI24C), azb)).astype(float) + holds(b, *masks(dict(HI24S), azb)) \
                - holds(b, *masks(dict(HI24S | LO8C), azb))
            assert np.array_equal(sm, (mb < 256).astype(float)), (opname, "SM", start)
        report.append(f"{opname}: {len(act)} predicates; BL/BH/A/UL/flags exact")
    return f"L2 signed setup on [{lo:#x},{hi:#x}): " + "; ".join(report) + f"; {len(preds)} units checked"


def part_l12(vm):
    B = vm.B
    import c4_min.autonomous_qwen05b_divmod as DM
    gain = vm.step_gain
    od, om, mid = B.OPB[0] + 28, B.OPB[0] + 29, B.MID[0] + 1
    a31, b31 = B.CMP_STK[0] + 31, B.AZB[0] + 31
    us = units_of(vm, 12, [DM.NEG_CH])
    assert len(us) == 3, len(us)
    preds = [as_predicate(u, gain, {a31, b31}, {od, om, mid}, 1.5) for u in us]
    for opn, op in (("DIV", od), ("MOD", om), ("other", None)):
        for sa in (0, 1):
            for sb in (0, 1):
                val = {a31: 1.5 if sa else -1.5, b31: 1.5 if sb else -1.5}
                tot = 0.0
                for lits, ones, eff in preds:
                    on = all((op in ones and c == op) or c == mid for c in ones) and op is not None \
                        and all((val[c] > 0) == (v > 0) for c, v in lits.items())
                    tot += eff.get(DM.NEG_CH, 0.0) * on
                want = (sa ^ sb) if opn == "DIV" else (sa if opn == "MOD" else 0)
                assert tot == want, (opn, sa, sb, tot)
    return "L12 NEG == [DIV](a31 xor b31) + [MOD]a31 for all signs and ops (3 predicates)"


def part_l23(vm, kmax):
    B = vm.B
    import c4_min.autonomous_qwen05b_divmod as DM
    gain = vm.step_gain
    lowb, ab = B.CMP_STK[0], B.ARITH_BYTE[0]
    vb = [B.VBIT[0] + j for j in range(8)]
    m = vm.model.model.layers[23].mlp
    lo, hi = vm.div_unit_ranges[23]
    us = [u for u in units_of(vm, 23, vb)]
    rows = {B.ARITH_ROWS[0] + k for k in range(4)}
    bitch = set(range(ab, ab + 8)) | set(range(lowb, lowb + 24))
    preds = [as_predicate(u, gain, bitch, rows | {DM.NEG23_CH}, 65536.0) for u in us]
    effs = [p[2] for p in preds]
    out = []
    for k in range(kmax + 1):
        row = B.ARITH_ROWS[0] + k
        mine = [p for p in preds if row in p[1]]
        assert all(DM.NEG23_CH in p[1] for p in mine)
        nb = 8 * k + 8

        def chan_bit(c):
            return (c - ab + 8 * k) if ab <= c < ab + 8 else (c - lowb)
        terms = []
        for lits, ones, eff in mine:
            pm = nm = 0
            for c, v in lits.items():
                bt = chan_bit(c)
                assert 0 <= bt < nb
                if v > 0:
                    pm |= 1 << bt
                else:
                    nm |= 1 << bt
            terms.append((np.uint64(pm), np.uint64(nm), eff))
        for start in range(0, 1 << nb, CH):
            x = np.arange(start, min(start + CH, 1 << nb), dtype=np.uint64)
            for neg in (0, 1):
                mm = ((W32 - x) % W32) if neg else x
                for jj in range(8):
                    v = np.zeros(len(x))
                    if neg:
                        for pm, nm, eff in terms:
                            w = eff.get(vb[jj], 0.0)
                            if w:
                                v += w * (((x & pm) == pm) & ((x & nm) == 0))
                    xb = (x >> np.uint64(8 * k + jj)) & np.uint64(1)
                    mb = (mm >> np.uint64(8 * k + jj)) & np.uint64(1)
                    want = 8.0 * (mb.astype(np.int64) - xb.astype(np.int64))
                    assert np.array_equal(v, want), (k, jj, start, neg)
        out.append(f"byte {k}: {len(mine)} predicates over all 2^{nb} x, NEG in {{0,1}}")
    check_down_exact(effs, vb)
    return "L23 sign restore exact: " + "; ".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["l2", "l12", "l23"], required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--kmax", type=int, default=3)
    a = ap.parse_args()
    t0 = time.time()
    vm, DM, torch = build()
    sys.path.insert(0, os.path.join(REPO, "..", "hf_release", "llmvm-qwen2.5-0.5b"))
    from llmvm_qwen05b import sparse_io
    sha = sparse_io.state_dict_sha256(vm.model)
    i, n = (int(x) for x in a.shard.split("/"))
    lo, hi = (W32 * i) // n, (W32 * (i + 1)) // n
    try:
        if a.part == "l2":
            msg = part_l2(vm, lo, hi)
        elif a.part == "l12":
            msg = part_l12(vm)
        else:
            msg = part_l23(vm, a.kmax)
    except AssertionError as e:
        print(f"PROOF_RESULT: REFUTED {a.part} (build {sha[:16]}): {e!r}")
        return 1
    print(f"PROOF_RESULT: PROVEN 0.5B signed-divmod cells (build v4+signed {sha[:16]}): {msg}; "
          f"{time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
