"""Order-free exactness of every DIV/MOD accumulator of the 0.5B, for ALL 32-bit operands.

Reads the div units of L2..L23 from a units file extracted from the REAL built model
(analysis/proof_05b_radix16/extract.py; RADIX16_UNITS selects the file, the file records the
state-dict sha).  For every reachable state of the DIV/MOD AX row (all a, all b, both opcodes,
both divisor paths, b = 0) and every div unit / written channel it checks, symbolically:

  (G) gate and up dot products:  every product w_i*x_i is a multiple of 2^e and the sum of the
      maximal |products| is <= 2^(e+24).  Then every partial sum of every summation tree is an
      fp32 number, fused (FMA) or not, so the dot product is exact in every order (A1).
  (R) regime: on every state where the unit's up value is not identically 0, the exact gate is
      in {<= -104} U {0} U {>= 32}  (A5: silu(x) = x for x >= 32; |silu| <= 2^-148 for x <= -104;
      silu(0) within 2^-149).  ON products h = g*u are exact (|g u| <= 2^(eg+eu+24)).
  (D) down rows: for every written channel, the ON terms h_j*w_j are multiples of 2^e and the sum
      of their maxima is <= 2^(e+24); the OFF/zero-gate leaks (A5) and the input radii are a
      perturbation below 2^(e-26) (lemma SNAP of PROOF_COMPLETE_ALL, so they round away whenever the
      exact row value is non-zero, and stay below the bound otherwise).
  (A) the residual add x + out is exact (same grid test).

Values are exact rationals over integer variables (operand limbs, nibbles, borrow counts,
candidate carries, validity bits ...).  Per-term maxima come from interval bounds; a unit whose
interval bound is too weak gets a Z3 Optimize bound over the exact defining constraints.  The
state descriptions are the stage outputs proven under exact semantics by ses_z3.py (B1/B2/B3,
S1/S2, INV) -- that is the composition: exact fp32 == exact semantics == the reference.

Prints one line per accumulator family with its worst ratio sum/2^(e+24), then
PROOF_RESULT: PROVEN | REFUTED (rows that are not order-free exact).

  RADIX16_UNITS=~/c4_runs/v4_divide/units_v4.json python order_free.py [--layers 2:24] [--json OUT]
"""
from __future__ import annotations
import argparse, json, math, os, sys, time, hashlib
from fractions import Fraction as Fr
import z3

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "proof_05b_radix16"))
from core import U, UNITS_FILE, units, Lin, LAY, FLG, ONE, OD, OM, S, F, BL, BH, UL, UH, A  # noqa: E402
from core import BOR, NLO, NHI, VAL, QB, BIG, SMALL, EN, MB, MS, M2                       # noqa: E402

DIVIDE = U.get("divide", "v2")
SHA = U.get("state_dict_sha256", "?")
AZB, CMP, MID = U["AZB"], U["CMP_STK"], U["mid_ax"]
IMMB, IMMENT, MSEL, AROWS = U["IMMB"], U["IMM_ENT"], U["MSEL"], U["ARITH_ROWS"]
VBIT = U["VBIT"]
OFF_MAX, ON_MIN = Fr(-104), Fr(32)
LEAK_OFF, LEAK_ZERO = 2.0 ** -148, 2.0 ** -149
ANYM = 2.0 ** 20          # bound assumed for attention-written values that the divide only clears


def v2(fr):
    fr = Fr(fr)
    if fr == 0:
        return 10 ** 6
    n, d = fr.numerator, fr.denominator
    return ((n & -n).bit_length() - 1) - ((d & -d).bit_length() - 1)


class Any_:
    """An attention-written value the divide never interprets (|x| <= ANYM)."""
    def __repr__(self):
        return "ANY"


ANY = Any_()


class Case:
    def __init__(self, name):
        self.name = name; self.env = {}; self.lo = {}; self.hi = {}; self.cons = []; self.zv = {}
        self.radius = 0.0
        self.derived = []

    def var(self, name, lo, hi):
        self.lo[name], self.hi[name] = lo, hi
        v = z3.Int(name); self.zv[name] = v; self.cons += [v >= lo, v <= hi]
        return v

    def derive(self, name, lin, lo, hi):
        """A derived integer quantity d == lin with proven range [lo, hi] (used to tighten bounds)."""
        v = self.var(name, lo, hi)
        self.cons.append(v == self.z(lin) if False else v == self._zlin(lin))
        self.derived.append((name, lin))
        return v

    def _zlin(self, e):
        r = z3.IntVal(0) * 0 + 0
        r = z3.Q(e.c.numerator, e.c.denominator)
        for n, c in e.t.items():
            r = r + z3.Q(c.numerator, c.denominator) * z3.ToReal(self.zv[n])
        return r

    def _box(self, e):
        lo = hi = e.c
        for n, c in e.t.items():
            a, b = c * self.lo[n], c * self.hi[n]
            lo += min(a, b); hi += max(a, b)
        return lo, hi

    def rng(self, e):
        if e is ANY:
            return -ANYM, ANYM
        lo, hi = self._box(e)
        e2 = e
        for name, ld in self.derived:            # rewrite sub-sums by derived quantities
            v0 = next(iter(ld.t))
            if v0 in e2.t:
                al = e2.t[v0] / ld.t[v0]
                cand = e2 - ld * al + Lin.var(name, al)
                if len(cand.t) < len(e2.t) and all(n not in cand.t for n in ld.t):
                    e2 = cand
        if e2 is not e:
            l2, h2 = self._box(e2)
            lo, hi = max(lo, l2), min(hi, h2)
        return lo, hi

    def z(self, e):
        r = z3.Q(e.c.numerator, e.c.denominator)
        for n, c in e.t.items():
            r = r + z3.Q(c.numerator, c.denominator) * z3.ToReal(self.zv[n])
        return r


def grid(e):
    if e is ANY:
        return None
    g = [v2(c) for c in e.t.values()]
    if e.c != 0:
        g.append(v2(e.c))
    return min(g) if g else 10 ** 6


def lattice_dead_free(e, lo, hi):
    """True if c0 + gcd*Z avoids the dead zone (-104,0) U (0,32) inside [lo,hi]."""
    if not e.t:
        c = e.c
        return c <= OFF_MAX or c >= ON_MIN or c == 0
    den = 1
    for c in list(e.t.values()) + [e.c]:
        den = den * c.denominator // math.gcd(den, c.denominator)
    ints = [int(c * den) for c in e.t.values()]
    g = 0
    for i in ints:
        g = math.gcd(g, abs(i))
    c0 = int(e.c * den)
    # candidate values c0 + g*n in (-104*den, 32*den), excluding 0
    lo_n = math.floor((-104 * den - c0) / g); hi_n = math.ceil((32 * den - c0) / g)
    for n in range(lo_n, hi_n + 1):
        v = c0 + g * n
        if -104 * den < v < 32 * den and v != 0 and lo * den <= v <= hi * den:
            return False
    return True


class Checker:
    def __init__(self, verbose=False):
        self.rows = {}          # family -> worst ratio record
        self.fail = []
        self.nq = 0
        self.verbose = verbose
        self.solver_cache = {}
        self.no_refine = False
        self.refine_above = 1.0

    def note(self, fam, ratio, detail):
        r = self.rows.get(fam)
        if r is None or ratio > r[0]:
            self.rows[fam] = (ratio, detail)
        if ratio > 1:
            self.fail.append((fam, ratio, detail))

    # -- z3 helpers ---------------------------------------------------------------------------
    def sat(self, case, extra):
        s = z3.Solver(); s.set("timeout", 120000); s.add(*case.cons); s.add(*extra)
        self.nq += 1
        r = s.check()
        if r == z3.unknown:
            raise RuntimeError("z3 unknown")
        return r == z3.sat

    def zmax_abs(self, case, e, extra=()):
        """Exact max |e| over the case's constraints plus extra (z3 Optimize)."""
        best = Fr(0)
        for sign in (1, -1):
            o = z3.Optimize(); o.set("timeout", 300000); o.add(*case.cons); o.add(*extra)
            h = o.maximize(case.z(e) * sign)
            self.nq += 1
            r = o.check()
            if r == z3.unsat:
                return Fr(0)
            if r != z3.sat:
                raise RuntimeError("optimize unknown")
            v = z3.simplify(o.model().eval(case.z(e) * sign, model_completion=True))
            if z3.is_int_value(v):
                best = max(best, Fr(v.as_long()))
            elif z3.is_rational_value(v):
                best = max(best, Fr(v.numerator_as_long(), v.denominator_as_long()))
            else:
                raise RuntimeError(f"unbounded {v}")
        return best

    # -- one dot product ------------------------------------------------------------------------
    def dot(self, case, w, tag):
        """Returns (Lin|ANY, grid exponent, max|value| bound, radius) and records the exactness ratio."""
        terms = []
        anyterm = []
        e = Lin(0)
        rad = 0.0
        for ch, wv in w.items():
            x = case.env.get(ch)
            if x is None:
                raise KeyError(f"{case.name} {tag}: channel {ch} read but not modelled")
            if x is ANY:
                anyterm.append((ch, wv)); continue
            if x.const() and x.c == 0:
                continue
            terms.append((Fr(wv), x))
            e = e + x * Fr(wv)
        rad = sum(abs(float(wv)) for wv in w.values()) * case.radius
        if anyterm:
            if terms or len(anyterm) > 1:
                return ANY, None, ANYM * sum(abs(float(v)) for _, v in anyterm), "mixed-ANY"
            (ch, wv), = anyterm
            if v2(Fr(wv)) is None or abs(Fr(wv)) != Fr(2) ** v2(Fr(wv)):
                return ANY, None, ANYM * abs(float(wv)), "ANY-nonpow2"
            return ANY, None, ANYM * abs(float(wv)), ("ANYCOPY", ch, Fr(wv))
        if not terms:
            return Lin(0), 10 ** 6, Fr(0), rad
        eg = min(v2(wv) + grid(x) for wv, x in terms)
        tot = Fr(0)
        for wv, x in terms:
            lo, hi = case.rng(x)
            tot += abs(wv) * max(abs(lo), abs(hi))
        ratio = float(tot / (Fr(2) ** (eg + 24)))
        self.note(tag, ratio, f"{case.name} sum={float(tot):.6g} grid=2^{eg}")
        if rad and rad >= 2.0 ** (eg - 26):
            self.fail.append((tag, "radius", f"{case.name} r={rad:.3g} grid 2^{eg}"))
        lo, hi = case.rng(e)
        return e, eg, max(abs(lo), abs(hi)), rad

    # -- one layer ------------------------------------------------------------------------------
    def layer(self, L, case, fam, only=None, nxt=None):
        rows = {}                                   # ch -> list of (kind, bound, grid, leak, info)
        for ui, (gate, up, down) in enumerate(units(L)):
            if only is not None and not only(gate, up, down):
                continue
            ue, eu, umax, urad = self.dot(case, up, f"{fam}:up")
            if ue is not ANY and ue.const() and ue.c == 0:
                continue                             # h = silu(g)*0 = +-0 exactly (g finite)
            ge, eg, gmax, grad = self.dot(case, gate, f"{fam}:gate")
            if ge is ANY:
                self.fail.append((f"{fam}:gate", "ANY gate with live up", f"{case.name} unit {ui}"))
                continue
            glo, ghi = case.rng(ge)
            dead_free = lattice_dead_free(ge, glo, ghi)
            if not dead_free:
                zg = case.z(ge)
                if self.sat(case, [zg > -104, zg < 32, zg != 0]):
                    self.fail.append((f"{fam}:regime", "dead zone", f"{case.name} L{L} unit {ui}"))
                    continue
            can_on = ghi >= ON_MIN          # interval superset: conservative
            can_off = glo <= 0
            if ue is ANY:
                info = urad
                if can_on:
                    if not (ge.const() and abs(ge.c) == Fr(2) ** v2(ge.c) and isinstance(info, tuple)):
                        self.fail.append((f"{fam}:up", "ANY up on a live non-pow2 unit", f"{case.name} L{L} u{ui}"))
                        continue
                    _, src, wsrc = info
                    for ch, wd in down.items():
                        rows.setdefault(ch, []).append(("anycopy", src, wsrc * ge.c * Fr(wd), ui))
                leak = (LEAK_OFF + grad) * ANYM * 8 if can_off else 0.0
                for ch, wd in down.items():
                    if can_off:
                        rows.setdefault(ch, []).append(("leak", leak * abs(float(wd)), ui))
                continue
            if can_on:
                if ge.const():
                    gon_max, gon_grid = ge.c, v2(ge.c)
                    uon = umax
                else:
                    gon_max = ghi; gon_grid = eg       # ON means gate >= 32 > 0
                    uon = umax
                # product exactness
                pg = gon_grid + eu
                prod = gon_max * uon
                self.note(f"{fam}:prod", float(prod / Fr(2) ** (pg + 24)), f"{case.name} L{L} u{ui}")
                for ch, wd in down.items():
                    rows.setdefault(ch, []).append(("on", prod * abs(Fr(wd)), pg + v2(Fr(wd)), ui, ge, ue, Fr(wd)))
            if can_off:
                leak = (LEAK_OFF + grad) * float(umax) * 1.0001 + urad * 1e-30
                for ch, wd in down.items():
                    rows.setdefault(ch, []).append(("leak", leak * abs(float(wd)), ui))
        newrad = 0.0
        for ch, items in rows.items():
            on = [t for t in items if t[0] == "on"]
            anyc = [t for t in items if t[0] == "anycopy"]
            leak = sum(t[1] for t in items if t[0] == "leak")
            x = case.env.get(ch, Lin(0))
            if anyc:
                # exact clear: one live copy -x of the channel itself, nothing else live
                ok = (len(anyc) == 1 and not on and anyc[0][1] == ch and anyc[0][2] == -1 and x is ANY)
                if not ok:
                    self.fail.append((f"{fam}:down", "ANY row", f"{case.name} L{L} ch{ch} {anyc[:2]}"))
                if leak >= 2.0 ** -80:
                    self.fail.append((f"{fam}:down", "leak on clear", f"{case.name} L{L} ch{ch} {leak:.3g}"))
                newrad = max(newrad, leak * 2)
                continue
            if not on:
                newrad = max(newrad, leak * 2)
                continue
            e = min(t[2] for t in on)
            tot = sum(t[1] for t in on)
            ratio = float(tot / Fr(2) ** (e + 24))
            if ratio > self.refine_above and not self.no_refine:
                print(f"  refine {case.name} ch{ch} coarse {ratio:.4f} n={len(on)}", flush=True)
                tot = self.refine(case, on, L, ch)
                ratio = float(tot / Fr(2) ** (e + 24))
            self.note(f"{fam}:down", ratio, f"{case.name} L{L} ch{ch} n={len(on)} sum={float(tot):.6g} grid=2^{e}")
            n = len(items)
            if leak * (1 + 2 ** -20) + 2 * n * 2 ** -149 >= 2.0 ** (e - 26):
                self.fail.append((f"{fam}:down", "leak", f"{case.name} L{L} ch{ch} {leak:.3g} vs 2^{e-26}"))
            # residual add
            if x is ANY:
                self.fail.append((f"{fam}:resid", "ANY residual with live write", f"{case.name} L{L} ch{ch}"))
                continue
            xlo, xhi = case.rng(x)
            ex = grid(x)
            ea = min(e, ex)
            res = max(abs(xlo), abs(xhi)) + tot
            if nxt is not None and ch in nxt.env and nxt.env[ch] is not ANY:
                # the sum x + out is the next state's value, whose range the SES lemmas prove
                nlo, nhi = nxt.rng(nxt.env[ch])
                res = min(res, max(abs(nlo), abs(nhi)))
                if grid(nxt.env[ch]) < ea and not (nxt.env[ch].const() and nxt.env[ch].c == 0):
                    self.fail.append((f"{fam}:resid", "next-state grid finer than row grid", f"{case.name} L{L} ch{ch}"))
            rr = float(res / Fr(2) ** (ea + 24))
            self.note(f"{fam}:resid", rr, f"{case.name} L{L} ch{ch}")
            newrad = max(newrad, leak * 2)
        return newrad

    def refine(self, case, on, L, ch):
        """Tighter row bound: per unit, exact max |g*u*w| over the states where the unit is ON."""
        tot = Fr(0)
        for t in on:
            _, coarse, _, ui, ge, ue, wd = t
            if ge.const():
                m = self.zmax_abs(case, ue) * abs(ge.c) * abs(wd)
            else:
                zg = case.z(ge)
                if ue.const():
                    m = self.zmax_abs(case, ge, [zg >= 32]) * abs(ue.c) * abs(wd)
                else:
                    m = self.zmax_abs(case, ge, [zg >= 32]) * self.zmax_abs(case, ue, [zg >= 32]) * abs(wd)
            tot += min(m, coarse)
        return tot


# ============================================================================== states =====
def base_case(name, od, flags):
    c = Case(name)
    c.env[ONE] = Lin(1)
    for ch, v in flags.items():
        c.env[ch] = Lin(v)
    c.env[OD] = Lin(od); c.env[OM] = Lin(1 - od)
    return c


def add_limbs(c, big):
    if big:
        ul, uh, bl, bh = (c.var(n, 0, 65535) for n in ("ul", "uh", "bl", "bh"))
        c.cons += [65536 * bh + bl >= 256, 65536 * uh + ul < 16 * (65536 * bh + bl)]
    else:                                   # small path: b in [1, 255], u < 16 b, high limbs 0
        ul, uh, bl, bh = c.var("ul", 0, 16 * 255 - 1), c.var("uh", 0, 0), c.var("bl", 1, 255), c.var("bh", 0, 0)
        c.cons += [ul < 16 * bl]
    for n, ch in (("ul", UL), ("uh", UH), ("bl", BL), ("bh", BH)):
        c.env[ch] = Lin.var(n, S)


def add_nibbles(c):
    for j in range(8):
        c.var(f"a{j}", 0, 15); c.env[A + j] = Lin.var(f"a{j}", S)


def add_qbits(c):
    for i in range(32):
        c.var(f"q{i}", 0, 1); c.env[QB + i] = Lin.var(f"q{i}")


def zero(c, chans):
    for ch in chans:
        c.env[ch] = Lin(0)


SCR_BOR = list(range(BOR, BOR + 16)); SCR_NLO = list(range(NLO, NLO + 16))
SCR_NHI = list(range(NHI, NHI + 16)); SCR_VAL = list(range(VAL, VAL + 15))
SCR_ALL = list(range(IMMENT, IMMENT + 32)) + list(range(IMMB, IMMB + 32))


def add_borrows(c):
    z = c.zv
    for k in range(1, 16):
        b = c.var(f"be{k}", 0, k)
        c.cons += [z["ul"] - k * z["bl"] + 65536 * b >= 0, z["ul"] - k * z["bl"] + 65536 * b <= 65535]
        c.env[BOR + k] = Lin.var(f"be{k}", S)
    c.env[BOR] = Lin(0)
    for k in range(16):                        # low_k = u_l - k b_l + 65536 beta_k in [0, 65535]
        lin = Lin.var("ul") + Lin.var("bl", -k) + (Lin.var(f"be{k}", 65536) if k else Lin(0))
        c.derive(f"low{k}", lin, 0, 65535)


def add_stage2_out(c, digit):
    z = c.zv
    for k in range(16):
        be = z[f"be{k}"] if k else 0
        low = z["ul"] - k * z["bl"] + 65536 * be
        e = c.var(f"e{k}", -(15 * 65535 + 15), 65535)
        c.cons += [e == z["uh"] - k * z["bh"] - be]
        if k:
            v = c.var(f"v{k}", 0, 1)
            c.cons += [(v == 1) == (e >= 0)]
            c.env[VAL + k - 1] = Lin.var(f"v{k}", F)
        if digit != 7:
            cc = c.var(f"c{k}", 0, 15)
            c.cons += [low - 4096 * cc >= 0, low - 4096 * cc <= 4095]
            c.env[NLO + k] = Lin.var(f"c{k}", S)
            lin = Lin.var("ul") + Lin.var("bl", -k) + (Lin.var(f"be{k}", 65536) if k else Lin(0)) + Lin.var(f"c{k}", -4096)
            c.derived.insert(0, (f"r{k}", lin)); c.var(f"r{k}", 0, 4095); c.cons.append(c.zv[f"r{k}"] == c._zlin(lin))
        else:
            c.env[NLO + k] = Lin(0)
        mul = 1 if digit == 7 else 16
        if DIVIDE in ("v4", "v4b"):
            nh = c.var(f"nh{k}", 0, mul * 65535 + (0 if digit == 7 else 15))
            c.cons += [nh == mul * z3.If(e >= 0, e, 0) + (0 if digit == 7 else c.zv[f"c{k}"])]
        else:
            nh = c.var(f"nh{k}", mul * -(15 * 65535 + 15), mul * 65535 + (0 if digit == 7 else 15))
            c.cons += [nh == mul * e + (0 if digit == 7 else c.zv[f"c{k}"])]
        c.env[NHI + k] = Lin.var(f"nh{k}", S)
    if digit != 7:
        for k in range(1, 16):   # next-low-limb step between candidates: 16(r_k - r_{k-1}), |.| <= 16*4095
            lin = (Lin.var("bl", -1) + Lin.var(f"be{k}", 65536) + (Lin.var(f"be{k-1}", -65536) if k > 1 else Lin(0))
                   + Lin.var(f"c{k}", -4096) + Lin.var(f"c{k-1}", 4096))
            c.derive(f"dr{k}", lin, -4095, 4095)
    else:
        for k in range(1, 16):   # digit 7: low_k - low_{k-1}
            lin = (Lin.var("bl", -1) + Lin.var(f"be{k}", 65536) + (Lin.var(f"be{k-1}", -65536) if k > 1 else Lin(0)))
            c.derive(f"dl{k}", lin, -65535, 65535)


def common_rest(c, l23_any=False):
    # channels the divide units read that are fixed 0/flags on the AX row (assumption NI / FLAGS)
    for ch in SCR_ALL:
        c.env.setdefault(ch, Lin(0))
    for j in range(4):
        c.env.setdefault(MSEL + 5 + j, Lin(0))
    for j in range(8):
        c.env.setdefault(VBIT + j, Lin(0))
    if l23_any:
        for ch in SCR_NLO:
            c.env[ch] = ANY


def flags_for(path, od):
    f = {EN: 1, BIG: 0, SMALL: 0, MB: 0, MS: 0, M2: 0}
    if path == "big":
        f[BIG] = 1; f[MB] = 1 - od
    elif path == "small":
        f[SMALL] = 1; f[MS] = 1 - od
    return f


def big_case(L, od):
    """State of the big-divisor DIV/MOD AX row at the input of layer L (3..23)."""
    c = base_case(f"big-{'div' if od else 'mod'}-L{L}", od, flags_for("big", od))
    add_nibbles(c); add_qbits(c)
    if L <= 20:
        digit, stage = 2 + (L - 3) // 3, (L - 3) % 3
        add_limbs(c, True)
        if stage >= 1:
            add_borrows(c)
        if stage == 2:
            add_stage2_out(c, digit)
    else:                                          # decoders: remainder limbs r < b
        add_limbs(c, True)
        z = c.zv
        c.cons += [65536 * z["uh"] + z["ul"] < 65536 * z["bh"] + z["bl"]]
        if L >= 22:
            for limb, n in enumerate(("ul", "uh")):
                h = c.var(f"hb{limb}", 0, 255); c.cons += [z[n] - 256 * h >= 0, z[n] - 256 * h <= 255]
                c.env[BOR + limb] = Lin.var(f"hb{limb}", S)
                c.derive(f"rb{limb}", Lin.var(n) + Lin.var(f"hb{limb}", -256), 0, 255)
        if L >= 23 and DIVIDE != "v4b":            # v4b: no split layer, BORROW+2/3 stay 0
            for limb, n in enumerate(("ul", "uh")):
                lb = c.var(f"lb{limb}", 0, 255); c.cons += [lb == z[n] - 256 * z[f"hb{limb}"]]
                c.env[BOR + 2 + limb] = Lin.var(f"lb{limb}", S)
    common_rest(c, l23_any=(L == 23))
    return c


def small_case(L, od):
    c = base_case(f"small-{'div' if od else 'mod'}-L{L}", od, flags_for("small", od))
    add_nibbles(c); add_qbits(c); add_limbs(c, False)
    z = c.zv
    if L <= 18:
        if (L - 3) % 2 == 1:
            for k in range(1, 16):
                v = c.var(f"v{k}", 0, 1)
                c.cons += [(v == 1) == (z["ul"] >= k * z["bl"])]
                c.env[VAL + k - 1] = Lin.var(f"v{k}", F)
    else:
        c.cons += [z["ul"] < z["bl"]]; c.hi["ul"] = 254
    common_rest(c, l23_any=(L == 23))
    return c


def zero_case(L, od):
    """b = 0: every path flag is 0 (EN = 1); UL holds a >> 28 (the 'b < 256' pack)."""
    c = base_case(f"b0-{'div' if od else 'mod'}-L{L}", od, flags_for("none", od))
    add_nibbles(c); add_qbits(c)
    u = c.var("ul", 0, 15)
    c.env[UL] = Lin.var("ul", S); c.env[UH] = Lin(0); c.env[BL] = Lin(0); c.env[BH] = Lin(0)
    common_rest(c, l23_any=(L == 23))
    return c


def l2_case(od, path):
    """L2 input on a DIV/MOD AX row: +-1.5 bit lanes of a and b (assumption G), attention-written
    IMMB/IMM_ENT (ANY: v2/v4 clear IMMB, v4 also IMM_ENT)."""
    c = Case(f"L2-{'div' if od else 'mod'}-{path}")
    c.env[ONE] = Lin(1); c.env[OD] = Lin(od); c.env[OM] = Lin(1 - od); c.env[MID] = Lin(1)
    for j in range(32):
        c.var(f"ab{j}", 0, 1); c.var(f"bb{j}", 0, 1)
        c.env[CMP + j] = Lin(-1.5) + Lin.var(f"ab{j}", 3)
        c.env[AZB + j] = Lin(-1.5) + Lin.var(f"bb{j}", 3)
    hi = sum(c.zv[f"bb{j}"] for j in range(8, 32)); lo = sum(c.zv[f"bb{j}"] for j in range(8))
    if path == "big":
        c.cons += [hi >= 1]
    elif path == "small":
        c.cons += [hi == 0, lo >= 1]
    else:
        c.cons += [hi == 0, lo == 0]
    for ch in range(IMMB, IMMB + 32):
        c.env[ch] = ANY
    for ch in range(IMMENT, IMMENT + 32):
        c.env[ch] = ANY if DIVIDE in ("v4", "v4b") else Lin(0)
    for ch in (UL, UH, BL, BH, EN, BIG, SMALL, MB, MS, M2) + tuple(range(A, A + 8)):
        c.env[ch] = Lin(0)
    return c


def byte2_case():
    """MOD byte-2 row at L23: NEXT_LOW = S*v (v = remainder byte 2, the L23 attention copy, ATT2),
    MOD_BYTE2 = 1.  Only the MOD_BYTE2-gated decoder units are checked (NI covers the rest)."""
    c = Case("byte2-row-L23")
    c.env[ONE] = Lin(1); c.env[M2] = Lin(1)
    c.var("v", 0, 255)
    for k in range(16):
        c.env[NLO + k] = Lin(0)
    c.env[NLO] = Lin.var("v", S)
    for j in range(8):
        c.env[VBIT + j] = Lin(0)
    return c


def l8_extend(c):
    """L8 row predicates read MSEL[5..7] (one-hot row-type lanes, 0 on the AX row) -> flags."""
    for j in range(4):
        c.env[MSEL + 5 + j] = Lin(0)
    for j in range(4):
        c.env.setdefault(AROWS + j, Lin(0))
    return c


# ============================================================================== main =====
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="2:24")
    ap.add_argument("--json")
    ap.add_argument("--cases", default="big,small,b0")
    ap.add_argument("--no-refine", action="store_true", help="interval bounds only (fast; may over-report)")
    ap.add_argument("--refine-above", type=float, default=1.0, help="z3-refine rows whose interval ratio exceeds this")
    a = ap.parse_args()
    lo, hi = map(int, a.layers.split(":"))
    ck = Checker(); ck.no_refine = a.no_refine; ck.refine_above = a.refine_above
    t0 = time.time()
    for L in range(lo, hi):
        if L == 2:
            for od in (1, 0):
                for path in ("big", "small", "zero"):
                    ck.layer(2, l2_case(od, path), f"L2")
            print(f"L2 done {time.time()-t0:.0f}s q={ck.nq}", flush=True)
            continue
        for od in (1, 0):
            for kind in a.cases.split(","):
                mk = {"big": big_case, "small": small_case, "b0": zero_case}[kind]
                c = mk(L, od)
                if L == 8:
                    l8_extend(c)
                nxt = mk(L + 1, od) if L < 23 else None
                fam = f"L{L}"
                ck.layer(L, c, fam, nxt=nxt)
        if L == 23:
            ck.layer(23, byte2_case(), "L23b2", only=lambda g, u, d: set(u) == {M2})
        print(f"L{L} done {time.time()-t0:.0f}s q={ck.nq} fails={len(ck.fail)}", flush=True)
    worst = sorted(ck.rows.items(), key=lambda kv: -kv[1][0])
    for fam, (r, d) in worst:
        print(f"{fam:14s} worst ratio {r:.6f}  {d}")
    sha = hashlib.sha256(open(UNITS_FILE, "rb").read()).hexdigest()[:16]
    out = dict(divide=DIVIDE, state_dict_sha256=SHA, units_sha=sha, layers=[lo, hi],
               rows={k: v for k, v in ck.rows.items()}, fails=[list(map(str, f)) for f in ck.fail],
               z3_queries=ck.nq, seconds=time.time() - t0)
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
    if ck.fail:
        for f in ck.fail[:40]:
            print("FAIL", f)
        print(f"PROOF_RESULT: REFUTED order-free exactness fails on {len(ck.fail)} accumulator checks "
              f"(divide {DIVIDE}, weights {SHA[:8]}, layers {lo}..{hi-1}); first: {ck.fail[0]}")
        sys.exit(1)
    print(f"PROOF_RESULT: PROVEN every DIV/MOD accumulator of layers {lo}..{hi-1} (gate/up dot products, "
          f"silu regimes, ON products, down rows, residual adds) is exact in every fp32 summation order "
          f"incl. FMA, for all 32-bit a and b (big, small, b=0; DIV and MOD), under A1/A5, G, N, NI; "
          f"divide {DIVIDE}, weights {SHA[:8]}, units {sha}; worst row ratio "
          f"{max(r for r, _ in ck.rows.values()):.6f}; {ck.nq} z3 queries")


if __name__ == "__main__":
    main()
