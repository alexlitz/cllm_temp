"""SES proof (exact arithmetic over the real extracted weights), all inputs.

Lemmas (each a Z3 unsat of the negated spec, or a full enumeration):
  B1  big stage1: BORROW_k = S*beta_k                         (all ul,bl in [0,65535])
  B2  big stage2: VALID_k, NEXT_LOW_k, NEXT_HIGH_k            (all ul,bl,uh,bh)
  B3  big stage3: selection by prefix length q, scratch clear (all q, symbolic scratch)
  BA  limb arithmetic: valid_k <=> u>=k*b ; u-k*b = 65536 e_k + low_k
  S1  small stage1: VALID_k = [u >= k b]
  S2  small stage2: UL' = 16(u-qb)+a, QBIT, VALID cleared
  INV radix-16 long-division invariant (inductive step + init + final)
Run: python analysis/proof_05b_radix16/ses_z3.py
"""
import sys, time, json, os
import z3
from fractions import Fraction as Fr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import *

RES = []
def prove(name, constraints, negated_goal, bad):
    s = z3.Solver(); s.set("timeout", 600000)
    s.add(*constraints)
    s.add(z3.Or(negated_goal, *bad) if bad else negated_goal)
    t = time.time(); r = s.check()
    ok = r == z3.unsat
    RES.append((name, str(r), round(time.time() - t, 2)))
    if not ok:
        print("FAIL", name, r, s.model() if r == z3.sat else "")
    return ok

def ivar(name, lo, hi, cons):
    v = z3.Int(name); cons += [v >= lo, v <= hi]; return v

def flags_env(big=0, small=0, od=1, om=0, mb=0, ms=0, m2=0):
    return {ONE: Lin(1), BIG: Lin(big), SMALL: Lin(small), OD: Lin(od), OM: Lin(om),
            MB: Lin(mb), MS: Lin(ms), M2: Lin(m2), EN: Lin(1)}

def beta_def(k, ul, bl, cons, tag=""):
    b = ivar(f"beta{k}{tag}", 0, 15, cons)
    low = ul - k * bl + 65536 * b
    cons += [low >= 0, low <= 65535]
    return b, low

ALLOWED_BIG = None
ok_all = True
# ------------------------------------------------------------------ big path
for digit in range(2, 8):
    # ---- B1
    L = big_layer(digit, 0)
    cons = []; zv = {"ul": ivar("ul", 0, 65535, cons), "bl": ivar("bl", 0, 65535, cons)}
    env = flags_env(big=1); env[UL] = Lin.var("ul", S); env[BL] = Lin.var("bl", S)
    out, reads = ses_symbolic(units(L), env)
    assert set(out) <= set(range(BOR + 1, BOR + 16)), sorted(out)
    for k in range(1, 16):
        c2 = list(cons); bad = []
        d = k * zv["bl"] - zv["ul"]
        beta = z3.If(d <= 0, 0, (d + 65535) / 65536)
        val = to_z3(out[BOR + k], zv, bad)
        ok_all &= prove(f"B1 L{L} digit{digit} k{k}", c2, val != q(S) * z3.ToReal(beta), bad)
    # ---- B2
    L = big_layer(digit, 1)
    for k in range(16):
        cons = []
        zv = {n: ivar(n, 0, 65535, cons) for n in ("ul", "bl", "uh", "bh")}
        env = flags_env(big=1)
        for n, ch in (("ul", UL), ("bl", BL), ("uh", UH), ("bh", BH)):
            env[ch] = Lin.var(n, S)
        betas = {}
        for kk in range(16):
            b, low = beta_def(kk, zv["ul"], zv["bl"], cons) if kk else (z3.IntVal(0), zv["ul"])
            if kk: zv[f"beta{kk}"] = b
            betas[kk] = (b, low)
            if kk: env[BOR + kk] = Lin.var(f"beta{kk}", S)
        out, reads = ses_symbolic(units(L), env)
        b, low = betas[k]
        e = zv["uh"] - k * zv["bh"] - b
        bad = []
        neg = []
        if k:
            neg.append(to_z3(out.get(VAL + k - 1, []), zv, bad) != z3.If(e >= 0, q(F), 0))
        if U.get("divide", "v2") in ("v4", "v4b"):
            e = z3.If(e >= 0, e, 0)        # v4: candidate high residue clamped at 0 (only valid k are selected)
        if digit == 7:
            neg.append(to_z3(out.get(NHI + k, []), zv, bad) != q(S) * z3.ToReal(e))
            neg.append(z3.BoolVal(NLO + k in out))
        else:
            c = low / 4096
            neg.append(to_z3(out.get(NLO + k, []), zv, bad) != q(S) * z3.ToReal(c))
            neg.append(to_z3(out.get(NHI + k, []), zv, bad) != q(S) * z3.ToReal(16 * e + c))
        # only bad-zone conditions of the channels of THIS k are collected; every
        # unit writes channels of exactly one k, so the union over k covers all units.
        ok_all &= prove(f"B2 L{L} digit{digit} k{k}", cons, z3.Or(*neg), bad)
    written = set(out)
    assert written <= set(range(NLO, NLO + 16)) | set(range(NHI, NHI + 16)) | set(range(VAL, VAL + 15)), sorted(written)
    # ---- B3 (both DIV and MOD opcode)
    L = big_layer(digit, 2)
    for od in (1, 0):
        for qd in range(16):
            cons = []; zv = {}
            env = flags_env(big=1, od=od, om=1 - od, mb=1 - od)
            for n, ch in (("ul", UL), ("bl", BL), ("uh", UH), ("bh", BH)):
                zv[n] = ivar(n, 0, 65535, cons); env[ch] = Lin.var(n, S)
            if digit != 7:
                zv["a"] = ivar("a", 0, 15, cons); env[A + digit + 1] = Lin.var("a", S)
            for kk in range(16):
                for nm, ch in (("bo", BOR), ("nl", NLO), ("nh", NHI)):
                    if nm == "bo" and kk == 0:
                        continue          # BORROW_0 is never written: exactly 0
                    zv[f"{nm}{kk}"] = ivar(f"{nm}{kk}", -(1 << 26), 1 << 26, cons)
                    env[ch + kk] = Lin.var(f"{nm}{kk}", S)
                if kk:
                    env[VAL + kk - 1] = Lin(F if kk <= qd else 0)
            out, reads = ses_symbolic(units(L), env)
            bad = []; neg = []
            bo = zv.get(f"bo{qd}", z3.IntVal(0))
            low = zv["ul"] - qd * zv["bl"] + 65536 * bo
            if digit != 7:
                want_ul = 16 * low - 65536 * zv[f"nl{qd}"] + zv["a"]
            else:
                want_ul = low
            neg.append(z3.ToReal(zv["ul"]) * q(S) + to_z3(out.get(UL, []), zv, bad) != q(S) * z3.ToReal(want_ul))
            neg.append(z3.ToReal(zv["uh"]) * q(S) + to_z3(out.get(UH, []), zv, bad) != q(S) * z3.ToReal(zv[f"nh{qd}"]))
            for bit in range(32):
                want = ((qd >> (bit - 4 * (7 - digit))) & 1) if (od and 4 * (7 - digit) <= bit < 4 * (8 - digit)) else 0
                neg.append(to_z3(out.get(QB + bit, []), zv, bad) != want)
            for ch in SCRATCH:      # scratch after = scratch before + delta == 0
                before = env.get(ch, Lin(0))
                cur = (z3.Q(before.c.numerator, before.c.denominator) +
                       sum((z3.Q(c.numerator, c.denominator) * z3.ToReal(zv[n]) for n, c in before.t.items()), z3.RealVal(0)))
                neg.append(cur + to_z3(out.get(ch, []), zv, bad) != 0)
            extra = set(out) - {UL, UH} - set(SCRATCH) - set(range(QB, QB + 32))
            assert not extra, extra
            ok_all &= prove(f"B3 L{L} digit{digit} od{od} q{qd}", cons, z3.Or(*neg), bad)
    print("big digit", digit, "done", ok_all, flush=True)

# ---- BA limb arithmetic
for k in range(16):
    cons = []
    ul, bl, uh, bh = (ivar(n, 0, 65535, cons) for n in ("ul", "bl", "uh", "bh"))
    u = 65536 * uh + ul; b = 65536 * bh + bl
    beta, low = beta_def(k, ul, bl, cons) if k else (z3.IntVal(0), ul)
    e = uh - k * bh - beta
    ok_all &= prove(f"BA k{k}", cons, z3.Or((e >= 0) != (u >= k * b), u - k * b != 65536 * e + low), [])
# next-state identity: 65536*(16 e + c) + (16 low - 65536 c + a) = 16 (u - q b) + a and limb ranges
cons = []
low = ivar("low", 0, 65535, cons); e = ivar("e", 0, 65535, cons); a = ivar("a", 0, 15, cons)
c = low / 4096
ulp = 16 * low - 65536 * c + a; uhp = 16 * e + c
ok_all &= prove("BA next-state", cons + [65536 * e + low < (1 << 28)],
                z3.Or(65536 * uhp + ulp != 16 * (65536 * e + low) + a, ulp < 0, ulp > 65535, uhp < 0, uhp > 65535), [])

# ------------------------------------------------------------------ small path
for digit in range(8):
    L = small_layer(digit, 0)
    cons = []; zv = {"u": ivar("u", 0, 4095, cons), "b": ivar("b", 0, 255, cons)}
    env = flags_env(small=1); env[UL] = Lin.var("u", S); env[BL] = Lin.var("b", S)
    out, reads = ses_symbolic(units(L), env)
    assert set(out) <= set(range(VAL, VAL + 15)), sorted(out)
    for k in range(1, 16):
        bad = []
        ok_all &= prove(f"S1 L{L} digit{digit} k{k}", cons,
                        to_z3(out[VAL + k - 1], zv, bad) != z3.If(zv["u"] >= k * zv["b"], q(F), 0), bad)
    L = small_layer(digit, 1)
    for od in (1, 0):
        for qd in range(16):
            cons = []; zv = {"u": ivar("u", 0, 4095, cons), "b": ivar("b", 0, 255, cons)}
            env = flags_env(small=1, od=od, om=1 - od, ms=1 - od)
            env[UL] = Lin.var("u", S); env[BL] = Lin.var("b", S)
            if digit != 7:
                zv["a"] = ivar("a", 0, 15, cons); env[A + digit + 1] = Lin.var("a", S)
            for kk in range(1, 16):
                env[VAL + kk - 1] = Lin(F if kk <= qd else 0)
            out, reads = ses_symbolic(units(L), env)
            bad = []; neg = []
            want = (16 * (zv["u"] - qd * zv["b"]) + zv["a"]) if digit != 7 else (zv["u"] - qd * zv["b"])
            neg.append(z3.ToReal(zv["u"]) * q(S) + to_z3(out.get(UL, []), zv, bad) != q(S) * z3.ToReal(want))
            for bit in range(32):
                w = ((qd >> (bit - 4 * (7 - digit))) & 1) if (od and 4 * (7 - digit) <= bit < 4 * (8 - digit)) else 0
                neg.append(to_z3(out.get(QB + bit, []), zv, bad) != w)
            for kk in range(1, 16):
                neg.append(q(F if kk <= qd else 0) + to_z3(out.get(VAL + kk - 1, []), zv, bad) != 0)
            extra = set(out) - {UL} - set(range(VAL, VAL + 15)) - set(range(QB, QB + 32))
            assert not extra, extra
            ok_all &= prove(f"S2 L{L} digit{digit} od{od} q{qd}", cons, z3.Or(*neg), bad)
    print("small digit", digit, "done", ok_all, flush=True)

# ------------------------------------------------------------------ invariant
# One radix-16 step, b>=1: given P = Q*b + r, 0<=r<b, digit a in [0,15], u = 16r+a,
# digit qd with qd*b <= u < (qd+1)*b:   qd in [0,15], r' = u-qd*b in [0,b),
# and 16P+a = (16Q+qd)*b + r'.  (Nonlinear; Z3 NIA.)
P, Q, r, b, a, qd = z3.Ints("P Q r b a qd")
hyp = [b >= 1, r >= 0, r < b, a >= 0, a <= 15, Q >= 0, P == Q * b + r, qd >= 0, qd * b <= 16 * r + a, 16 * r + a < (qd + 1) * b]
ok_all &= prove("INV step", hyp, z3.Or(qd > 15, 16 * r + a - qd * b < 0, 16 * r + a - qd * b >= b,
                                        16 * P + a != (16 * Q + qd) * b + (16 * r + a - qd * b)), [])
# existence/uniqueness of the selected digit given the prefix-valid structure is BA + monotonicity:
k1, k2, u = z3.Ints("k1 k2 u")
ok_all &= prove("INV prefix", [b >= 1, u >= 0, k1 >= 0, k2 >= k1, u >= k2 * b], u < k1 * b, [])
# final uniqueness: a = Q b + r, 0<=r<b  =>  Q = a div b, r = a mod b
aa = z3.Int("aa")
ok_all &= prove("INV final", [b >= 1, aa >= 0, Q >= 0, r >= 0, r < b, aa == Q * b + r], z3.Or(Q != aa / b, r != aa % b), [])
# big-path start: b >= 256, a < 2^32: top two quotient digits are 0 and u_2 = a >> 20 < 16 b, uh = 0
ok_all &= prove("INV big-init", [b >= 256, aa >= 0, aa < (1 << 32)],
                z3.Or((aa / (1 << 24)) / b != 0, (aa / (1 << 20)) >= 16 * b, aa / (1 << 20) > 65535), [])
# prefix bound keeps UH a 16-bit limb: u_i <= prefix of a < 2^32 (r <= P since Q>=0,b>=1)
ok_all &= prove("INV limb-range", [b >= 1, r >= 0, r < b, Q >= 0, P == Q * b + r, a >= 0, a <= 15, 16 * P + a < (1 << 32)],
                16 * r + a >= (1 << 32), [])
json.dump({"all_unsat": bool(ok_all), "lemmas": RES}, open(os.environ.get("RADIX16_SES_OUT", os.path.join(HERE, "ses_z3_result.json")), "w"), indent=0)
print("TOTAL lemmas", len(RES), "all unsat:", ok_all, "max time", max(t for *_, t in RES))
import hashlib
sha = hashlib.sha256(open(UNITS_FILE, "rb").read()).hexdigest()[:16]
if ok_all:
    print(f"PROOF_RESULT: PROVEN SES digit-step lemmas B1/B2/B3/BA (big, digits 2-7), S1/S2 (small, digits 0-7), INV (radix-16 invariant) -- {len(RES)} Z3 unsat queries over the full integer domains, units.json sha {sha}")
else:
    print(f"PROOF_RESULT: REFUTED see FAIL lines above (units.json sha {sha})")
sys.exit(0 if ok_all else 1)
