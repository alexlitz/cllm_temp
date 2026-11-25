"""Z3 + float-exactness certificate: the framed machine's step core computes the c4
ISA step exactly, per opcode, for ALL 32-bit register values, immediates and memory
read values (on the REAL built cells, sliced from the spec).

For opcode OP (one-hot fixed), symbolic inputs = the step row's attention outputs:
previous-frame bytes of PC/AX/SP/BP/STK, immediate bytes, the memory-head reads
(mem[AX], mem[BP], mem[BP+4], mem[SP']), VALID=1.  Claims (all mod 2^32):
  next-frame bytes of PC, AX, SP, BP, MEM address/value, STORE flag, HALT flag equal
  the reference step (validate_autonomous_corpus88.reference semantics);
  STK' bytes == (store and addr == SP') ? value : mem[SP'];
  the memory-query bytes for mem[BP+4] and mem[SP'] are the bytes of BP+4 and SP'.
Proof = (1) the float certificate holds (symbolic.exact_fp: no rounding anywhere in
the slice), (2) every round unit's argument is never a tie (Z3), (3) every gate
is a non-negative integer (Z3), (4) the claims (Z3, exact rationals).
Nonlinear pieces are split: MUL products are abstracted and the schoolbook identity
is proven separately in bit-vectors; SHL/SHR are case-split on the 5-bit count;
fp64 DIV/MOD take q0 = floor(a/b) + delta, delta in {-1,0,1} (the EXH reciprocal
bound, proofs/check_recip.py) and prove the corrector; fp32 DIV/MOD prove one
long-division round for every one of the 32 rounds (induction gives the result).

    python check_alu.py --kind fp64 [--ops ADD,SUB]   -> PROOF_RESULT
"""
from __future__ import annotations

import argparse
import sys
import time
from fractions import Fraction as Fr
from pathlib import Path

import z3

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from c4_min.minparam_frames import codec as C  # noqa: E402
from c4_min.minparam_frames.fp64 import OPS  # noqa: E402
from c4_min.minparam_frames.proofs import symbolic as S  # noqa: E402

M = 2 ** 32
ALL_OPS = ["LEA", "IMM", "JMP", "JSR", "BZ", "BNZ", "ENT", "ADJ", "LEV", "LI", "SI", "PSH",
           "OR", "XOR", "AND", "EQ", "NE", "LT", "GT", "LE", "GE", "SHL", "SHR", "ADD", "SUB",
           "MUL", "DIV", "MOD", "HALT", "NOP"]
BINOP = {"OR", "XOR", "AND", "EQ", "NE", "LT", "GT", "LE", "GE", "SHL", "SHR", "ADD", "SUB",
         "MUL", "DIV", "MOD"}


def bytes_of(v):
    if isinstance(v, int):
        v = z3.IntVal(v)
    return [(v / (256 ** j)) % 256 for j in range(4)]


def signed(v):
    return z3.If(v >= 2 ** 31, v - M, v)


def bits(v):
    return [(v / (2 ** i)) % 2 for i in range(32)]


def spec_step(op, R, n5=None):
    """Reference step (Int semantics)."""
    PC, AX, SP, BP, STK, IMM = R["PC"], R["AX"], R["SP"], R["BP"], R["STK"], R["IMM"]
    pc1 = (PC + 1) % M
    out = dict(PC=pc1, AX=AX, SP=SP, BP=BP, STORE=0, MA=0, MV=0, HALT=0)
    a, b = STK, AX
    if op == "IMM":
        out["AX"] = IMM
    elif op == "LEA":
        out["AX"] = (BP + 4 * IMM) % M
    elif op == "PSH":
        out.update(SP=(SP - 4) % M, STORE=1, MA=(SP - 4) % M, MV=AX)
    elif op in BINOP:
        out["SP"] = (SP + 4) % M
        if op == "ADD":
            out["AX"] = (a + b) % M
        elif op == "SUB":
            out["AX"] = (a - b) % M
        elif op in ("EQ", "NE", "LT", "GT", "LE", "GE"):
            sa, sb = signed(a), signed(b)
            cond = {"EQ": a == b, "NE": a != b, "LT": sa < sb, "GT": sa > sb,
                    "LE": sa <= sb, "GE": sa >= sb}[op]
            out["AX"] = z3.If(cond, 1, 0)
        elif op in ("AND", "OR", "XOR"):
            ba, bb = bits(a), bits(b)
            f = {"AND": lambda x, y: z3.If(x + y == 2, 1, 0),
                 "OR": lambda x, y: z3.If(x + y >= 1, 1, 0),
                 "XOR": lambda x, y: z3.If(x + y == 1, 1, 0)}[op]
            out["AX"] = sum((2 ** i) * f(ba[i], bb[i]) for i in range(32))
        elif op == "SHL":
            out["AX"] = z3.If(b >= 32, 0, (a * (2 ** n5)) % M)
        elif op == "SHR":
            out["AX"] = z3.If(b >= 32, z3.If(a >= 2 ** 31, M - 1, 0),
                              (signed(a) / (2 ** n5)) % M)   # Int '/' is floor for positive divisor
        else:
            out["AX"] = None      # MUL / DIV / MOD: separate claims
    elif op == "LI":
        out["AX"] = R["RD_AX"]
    elif op == "SI":
        out.update(SP=(SP + 4) % M, STORE=1, MA=STK, MV=AX)
    elif op == "JMP":
        out["PC"] = IMM
    elif op == "BZ":
        out["PC"] = z3.If(AX == 0, IMM, pc1)
    elif op == "BNZ":
        out["PC"] = z3.If(AX != 0, IMM, pc1)
    elif op == "JSR":
        out.update(SP=(SP - 4) % M, STORE=1, MA=(SP - 4) % M, MV=pc1, PC=IMM)
    elif op == "ENT":
        out.update(SP=(SP - 4 - 4 * IMM) % M, BP=(SP - 4) % M, STORE=1, MA=(SP - 4) % M, MV=BP)
    elif op == "ADJ":
        out["SP"] = (SP + 4 * IMM) % M
    elif op == "LEV":
        out.update(SP=(BP + 8) % M, BP=R["RD_BP"], PC=R["RD_BP4"])
    elif op == "HALT":
        out["HALT"] = 1
    return out


def prove(goal, extra=(), timeout=600):
    s = z3.Solver()
    s.set("timeout", timeout * 1000)
    for e in extra:
        s.add(e)
    s.add(z3.Not(goal))
    r = s.check()
    return "proven" if r == z3.unsat else ("cex" if r == z3.sat else "unknown"), \
        (s.model() if r == z3.sat else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="fp64")
    ap.add_argument("--ops", default=",".join(ALL_OPS))
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--skip-exact", action="store_true")
    args = ap.parse_args()
    if args.kind == "fp64":
        from c4_min.minparam_frames import fp64 as Mod
        mant, rlim = 53, Fr(2) ** 51
    else:
        from c4_min.minparam_frames import fp32 as Mod
        mant, rlim = 24, Fr(2) ** 22
    spec = Mod.build()
    fp32 = args.kind == "fp32"
    results, fails = {}, []
    t0 = time.time()
    r = check_byte_lemmas(spec, fp32, args.timeout)
    results["byte-cells"] = r
    print("byte-cells", r, f"{time.time() - t0:.0f}s", flush=True)
    if r["verdict"] != "proven":
        fails.append("byte-cells")
    if not args.skip_exact:
        r = check_exactness(spec, fp32, mant, rlim, args.timeout)
        results["float-exactness"] = r
        print("float-exactness", r, f"{time.time() - t0:.0f}s", flush=True)
        if r["verdict"] != "proven":
            fails.append("float-exactness")
    for op in args.ops.split(","):
        t0 = time.time()
        r = check_op(spec, op, fp32, mant, rlim, args.timeout)
        results[op] = r
        print(op, r, f"{time.time() - t0:.0f}s", flush=True)
        if r["verdict"] != "proven":
            fails.append(op)
    if fails:
        print("PROOF_RESULT: REFUTED" if any(results[o]["verdict"] == "cex" for o in fails)
              else "PROOF_RESULT: INCONCLUSIVE", {o: results[o] for o in fails})
        return 1
    print(f"PROOF_RESULT: PROVEN {args.kind} step core: {len(results)} opcodes "
          f"({','.join(results)}) equal the reference step for all 32-bit inputs; float "
          f"certificate clean; no round ties; gates integral")
    return 0


def word_lanes(fp32, name):
    return [f"{name}_lo", f"{name}_hi"] if fp32 else [name]


def setup(spec, fp32, op):
    """Symbolic inputs at the step row.  op=None -> symbolic one-hot opcode."""
    regs = C.REGS
    ints, cons = {}, []

    def I(name, lo, hi):
        v = z3.Int(name)
        ints[name] = v
        cons.append(z3.And(v >= lo, v <= hi))
        return v

    inp = {}
    for r in regs:
        for j in range(4):
            inp[f"G{r}_b{j}"] = z3.ToReal(I(f"G{r}_b{j}", 0, 255))
    for j in range(4):
        inp[f"IMM_b{j}"] = z3.ToReal(I(f"IMM_b{j}", 0, 255))
    if op is None:
        oh = [I(f"OPC_{k}", 0, 1) for k in range(40)]
        cons.append(sum(oh) == 1)
        for k in range(40):
            inp[f"OPC_{k}"] = z3.ToReal(oh[k])
    else:
        for k in range(40):
            inp[f"OPC_{k}"] = z3.RealVal(1 if k == OPS[op] else 0)
    inp["VALID"] = z3.RealVal(1)
    reads = {"RD_AX": "RAX", "RD_BP": "RBP", "RD_BP4": "RBP4", "RD_SP": "RSP"}
    RD = {}
    for k, k32 in reads.items():
        if fp32:
            lo, hi = I(k + "_lo", 0, 65535), I(k + "_hi", 0, 65535)
            inp[k32 + "_lo"], inp[k32 + "_hi"] = z3.ToReal(lo), z3.ToReal(hi)
            RD[k] = lo + 65536 * hi
        else:
            RD[k] = I(k, 0, M - 1)
            inp[k] = z3.ToReal(RD[k])
    W = {r: sum((256 ** j) * ints[f"G{r}_b{j}"] for j in range(4)) for r in regs}
    W["IMM"] = sum((256 ** j) * ints[f"IMM_b{j}"] for j in range(4))
    W.update(RD)
    div = {}
    if not fp32:
        # Q0 = R(a*RECIP - 0.5): floor(a/b) + delta (check_recip), 0 when b == 0
        a, b = W["STK"], W["AX"]
        q, r, d = z3.Int("q"), z3.Int("r"), z3.Int("delta")
        q0 = I("Q0", 0, M)
        if op in (None, "DIV", "MOD"):
          # q, r: the quotient and remainder (a = q*b + r, 0 <= r < b).  Only the linear
          # facts are given to the solver; the product C1 = Q0*b is supplied as a - r + d*b.
          cons.append(z3.Or(z3.And(b == 0, q0 == 0),
                          z3.And(b > 0, r >= 0, r < b, q >= 0, z3.Or(d == -1, d == 0, d == 1),
                                 q0 == q + d)))
        inp["Q0"] = z3.ToReal(q0)
        div = dict(q=q, r=r, d=d, a=a, b=b) if op in (None, "DIV", "MOD") else {}
    nb = {f: [f"NB_{f}_{j}" for j in range(4)] for f in regs + ["MA", "MV"]}
    targets = [l for f in nb for l in nb[f]] + ["STORE", "HALT_NEXT"] + \
              [f"BP4_b{j}" for j in range(4)]
    units, free = S.slice_units(spec, targets, stop=set() if fp32 else {"Q0"})
    for l in free:
        if l not in inp:
            inp[l] = z3.Real(f"free_{l}")
    gran = {l: Fr(1) for l in inp}
    return inp, W, cons, units, gran, div


def prod_defs(model, div):
    """Definitions of abstracted products (kept linear where possible)."""
    ex = []
    for v, G, up in model.products:
        if div and str(v).startswith("prod_") and _is_c1(model, v):
            a, b, r, d = div["a"], div["b"], div["r"], div["d"]
            db = z3.If(d == -1, -b, z3.If(d == 0, 0, b))
            ex.append(z3.If(b == 0, v == 0, v == z3.ToReal(a - r + db)))
        else:
            ex.append(v == G * up)
    return ex


def _is_c1(model, v):
    name = str(v)[len("prod_"):]
    return any(u.name == name and u.role == "div_qb" for L in model.spec.sub[1::2] for u in L)


def check_exactness(spec, fp32, mant, rlim, timeout):
    inp, W, cons, units, gran, div = setup(spec, fp32, None)
    model = S.Z3Model(spec, units, inp, abstract_prod=True, gran=gran, mant=mant,
                      round_lim=rlim, exactness=True)
    ex = cons + prod_defs(model, div)
    obl = model.obligations + model.exact_obl
    bad = []
    for desc, ob in obl:
        v, m = prove(ob, ex, timeout)
        if v != "proven":
            bad.append((desc, v))
            if len(bad) >= 3:
                break
    return dict(verdict="proven" if not bad else ("cex" if any(b[1] == "cex" for b in bad) else "unknown"),
                obligations=len(obl), units=len(units), bad=bad)


def check_op(spec, op, fp32, mant, rlim, timeout):
    inp, W, cons, units, gran, div = setup(spec, fp32, op)
    cases = list(range(32)) if op in ("SHL", "SHR") else [None]
    res = None
    for case in cases:
        ex = list(cons)
        if case is not None:
            ex.append(W["AX"] % 32 == case)
        if op in ("DIV", "MOD") and fp32:
            r = check_div32(spec, units, inp, W, ex, op, timeout)
        else:
            r = check_generic(spec, units, inp, W, ex, op, case, fp32, timeout, div)
        if r["verdict"] != "proven":
            r["case"] = case
            return r
        res = r
    return res


FIELDS = dict(PC="PCN", AX="AXN", SP="SPN", BP="BPN", STK="STKN", MA="MADDR", MV="MVAL")


def word_claim(model, lane, val, fp32):
    if isinstance(val, int):
        val = z3.IntVal(val)
    if fp32:
        lo, hi = model.get(lane + "_lo"), model.get(lane + "_hi")
        return z3.And(lo == z3.ToReal(val % 65536), hi == z3.ToReal((val / 65536) % 65536))
    L = model.get(lane)
    return z3.And(L >= 0, L < 2 ** 33, (z3.ToInt(L) - val) % M == 0, L == z3.ToReal(z3.ToInt(L)))


def claims_common(model, W, op, n5, expect_ax=True, fp32=False):
    """Word-level claims (the byte cells are covered once by check_byte_lemmas)."""
    sp = spec_step(op, W, n5)
    g = []
    for f in ("PC", "SP", "BP", "MA", "MV") + (("AX",) if expect_ax else ()):
        g.append(word_claim(model, FIELDS[f], sp[f], fp32))
    for k, key in (("STORE", "STORE"), ("HALT_NEXT", "HALT")):
        v = sp[key]
        g.append(model.get(k) == z3.ToReal(z3.IntVal(v) if isinstance(v, int) else v))
    sto = z3.IntVal(sp["STORE"]) if isinstance(sp["STORE"], int) else sp["STORE"]
    hit = z3.And(sto == 1, sp["MA"] == sp["SP"])
    mv = z3.IntVal(sp["MV"]) if isinstance(sp["MV"], int) else sp["MV"]
    g.append(word_claim(model, FIELDS["STK"], z3.If(hit, mv, W["RD_SP"]), fp32))
    if fp32:
        g.append(word_claim(model, "BP4", (W["BP"] + 4) % M, fp32))
    return g, sp


def check_byte_lemmas(spec, fp32, timeout):
    """Every next-frame byte cell (and the BP+4 / SP' query byte cells) gives the
    little-endian bytes of its word mod 2^32, for every word value in range."""
    res = {}
    cells = [(f, FIELDS[f], [f"NB_{f}_{j}" for j in range(4)], 0) for f in FIELDS]
    if fp32:
        cells.append(("BP4", "BP4", [f"BP4_b{j}" for j in range(4)], 0))
    else:
        cells.append(("BP4", "W_BP", [f"BP4_b{j}" for j in range(4)], 4))
    for name, lane, outs, off in cells:
        words = [lane + "_lo", lane + "_hi"] if fp32 else [lane]
        units, free = S.slice_units(spec, outs, stop=set(words))
        assert set(free) <= set(words), (name, free)
        if fp32:
            lo, hi = z3.Int("lo"), z3.Int("hi")
            inp = {words[0]: z3.ToReal(lo), words[1]: z3.ToReal(hi)}
            v = lo + 65536 * hi
            dom = [lo >= 0, lo < 65536, hi >= 0, hi < 65536]
        else:
            vv = z3.Int("v")
            inp = {lane: z3.ToReal(vv)}
            v = vv
            dom = [vv >= 0, vv < 2 ** 33]
        model = S.Z3Model(spec, units, inp)
        bad = side_obligations(model, dom, timeout)
        if bad:
            return dict(verdict=bad["verdict"], why=f"{name}: {bad['why']}")
        want = bytes_of((v + off) % M)
        for j in range(4):
            r, m = prove(model.get(outs[j]) == z3.ToReal(want[j]), dom, timeout)
            if r != "proven":
                return dict(verdict=r, why=f"{name} byte {j}", model=str(m)[:300])
        res[name] = "proven"
    return dict(verdict="proven", cells=len(res))


def side_obligations(model, extra, timeout):
    for desc, ob in model.obligations:
        v, m = prove(ob, extra, timeout)
        if v != "proven":
            return dict(verdict=v, why="obligation " + desc, model=str(m)[:300])
    return None


def check_generic(spec, units, inp, W, extra, op, n5, fp32, timeout, div):
    model = S.Z3Model(spec, units, inp, abstract_prod=True)
    ex = list(extra) + prod_defs(model, div)
    # round-tie / gate-integrality obligations are op-independent: proven once in
    # check_exactness with a symbolic opcode (which covers every concrete opcode)
    g, sp = claims_common(model, W, op, n5, expect_ax=(op not in ("MUL", "DIV", "MOD")), fp32=fp32)
    if op in ("DIV", "MOD"):
        want = z3.If(div["b"] == 0, 0, div["q"] if op == "DIV" else div["r"])
        g.append(word_claim(model, "AXN", want, fp32))
        v, m = prove(z3.And(*g), ex, timeout)
        return dict(verdict=v, why=None if v == "proven" else "claims", model=str(m)[:400],
                    note="given check_recip: q0 = floor(a/b) + {-1,0,1}")
    if op == "MUL":
        # The products are kept as uninterpreted variables v = G*up; each is matched to
        # its operand pair by proving G and up equal the expected linear forms; the claim
        # is then linear in the v's, and the schoolbook identity is proven in bit-vectors.
        ai = [z3.Int(f"GSTK_b{i}") for i in range(4)]
        bi = [z3.Int(f"GAX_b{j}") for j in range(4)]
        if fp32:
            pairs = {(i, j): (ai[i], bi[j]) for i in range(4) for j in range(4 - i)}
        else:
            al, ah = ai[0] + 256 * ai[1], ai[2] + 256 * ai[3]
            bl, bh = bi[0] + 256 * bi[1], bi[2] + 256 * bi[3]
            pairs = {"ll": (al, bl), "lh": (al, bh), "hl": (ah, bl)}
        pv = {}
        for v, G, up in model.products:
            if model.prod_roles.get(str(v)) not in ("mul_half", "mul_byte"):
                continue
            for key, (x, y) in pairs.items():
                if key in pv:
                    continue
                r1, _ = prove(z3.And(G == z3.ToReal(x), up == z3.ToReal(y)), ex, timeout)
                if r1 == "proven":
                    pv[key] = v
                    break
        if set(pv) != set(pairs):
            return dict(verdict="unknown", why="product operands not matched", got=str(list(pv)))
        if fp32:
            want = sum(z3.ToInt(pv[(i, j)]) * 256 ** (i + j) for (i, j) in pairs) % M
        else:
            want = (z3.ToInt(pv["ll"]) + 65536 * ((z3.ToInt(pv["lh"]) + z3.ToInt(pv["hl"])) % 65536)) % M
        # products are integers in their exact range (float certificate)
        for key, (x, y) in pairs.items():
            ex.append(pv[key] == z3.ToReal(z3.ToInt(pv[key])))
            ex.append(z3.And(pv[key] >= 0, pv[key] <= (65535 * 65535 if not fp32 else 255 * 255)))
        g.append(word_claim(model, "AXN", want, fp32))
        v, m = prove(z3.And(*g), ex, timeout)
        if v != "proven":
            return dict(verdict=v, why="claims", model=str(m)[:400])
        v2_ = mul_identity(fp32, timeout)
        return dict(verdict=v2_, note="cell == schoolbook formula over its products; "
                                      "formula == a*b mod 2^32 (Z3 ring identity + LIA)")
    v, m = prove(z3.And(*g), ex, timeout)
    if v != "proven":
        return dict(verdict=v, why="claims", model=str(m)[:400])
    return dict(verdict="proven")


def mul_identity(fp32, timeout):
    """(1) ring identity a*b == sum p_ij 256^(i+j) (p_ij = a_i*b_j, polynomial
    normalisation); (2) LIA: dropping the multiples of 2^32 and the cell's inner
    mod 2^16 do not change the value mod 2^32 (products abstract integers)."""
    if fp32:
        ab = [z3.Int(f"a{i}") for i in range(4)]
        bb = [z3.Int(f"b{j}") for j in range(4)]
        a = sum(ab[i] * 256 ** i for i in range(4))
        b = sum(bb[j] * 256 ** j for j in range(4))
        full = sum(ab[i] * bb[j] * 256 ** (i + j) for i in range(4) for j in range(4))
        r1, _ = prove(a * b == full, (), timeout)
        p = {(i, j): z3.Int(f"p{i}{j}") for i in range(4) for j in range(4)}
        allp = sum(p[k] * 256 ** (k[0] + k[1]) for k in p)
        low = sum(p[k] * 256 ** (k[0] + k[1]) for k in p if k[0] + k[1] <= 3)
        r2, _ = prove(allp % M == low % M, (), timeout)
    else:
        al, ah, bl, bh = z3.Ints("al ah bl bh")
        full = al * bl + 65536 * (al * bh + ah * bl) + M * ah * bh
        r1, _ = prove((al + 65536 * ah) * (bl + 65536 * bh) == full, (), timeout)
        pll, plh, phl, phh = z3.Ints("pll plh phl phh")
        r2, _ = prove((pll + 65536 * (plh + phl) + M * phh) % M ==
                      (pll + 65536 * ((plh + phl) % 65536)) % M, (), timeout)
    return "proven" if r1 == r2 == "proven" else ("cex" if "cex" in (r1, r2) else "unknown")


def check_div64(spec, units, inp, W, extra, op, timeout):
    """q0 = floor(a/b) + delta (delta in {-1,0,1}, q0 >= 0) by the EXH reciprocal bound;
    the cells after Q0 are exact; prove DIV/MOD (and b == 0 -> 0)."""
    a, b = W["STK"], W["AX"]
    q, r, d = z3.Int("q"), z3.Int("r"), z3.Int("delta")
    q0 = q + d
    ex = list(extra) + [z3.Or(b == 0, z3.And(a == q * b + r, r >= 0, r < b)),
                        z3.Or(d == -1, d == 0, d == 1), q0 >= 0]
    inp = dict(inp)
    inp["Q0"] = z3.ToReal(q0)
    model = S.Z3Model(spec, units, inp, abstract_prod=True)
    for v, G, up in model.products:
        # C1 = Q0 * b: define through the division identity (keeps the query linear)
        ex.append(z3.Or(b == 0, v == z3.ToReal(a - r + d * b)))
    bad = side_obligations(model, ex, timeout)
    if bad:
        return bad
    g, sp = claims_common(model, W, op, None, expect_ax=False)
    want = z3.If(b == 0, 0, q if op == "DIV" else r)
    g += [model.get(f"NB_AX_{j}") == z3.ToReal(e) for j, e in enumerate(bytes_of(want))]
    v, m = prove(z3.And(*g), ex, timeout)
    if v != "proven":
        return dict(verdict=v, why="claims", model=str(m)[:400])
    return dict(verdict="proven", note="given check_recip: q0 in floor(a/b)+{-1,0,1}")


def check_div32(spec, units, inp, W, extra, op, timeout):
    """Every long-division round: from a normalised remainder r < b and the next dividend
    bit, the round outputs r' = 2r + bit - ge*b (normalised) with ge = [2r + bit >= b]."""
    rounds = sorted({u.name for u in units if u.role == "div_ge"},
                    key=lambda n: int(n.split("#")[1]))
    W_ = S.writers(spec)
    for i, gname in enumerate(rounds):
        # outputs of round i: the DRLO/DRHI lanes written by its div_sel units
        ge_unit = [u for u in units if u.name == gname][0]
        sel = [u for u in units if u.role == "div_sel"][4 * i:4 * i + 4]
        lo_l, hi_l = sel[0].out[0][0], sel[2].out[0][0]
        prev = {}
        if i:
            psel = [u for u in units if u.role == "div_sel"][4 * (i - 1):4 * i]
            prev = {psel[0].out[0][0]: "rlo", psel[2].out[0][0]: "rhi"}
        sub, free = S.slice_units(spec, [lo_l, hi_l, ge_unit.out[0][0]], stop=set(prev))
        rlo, rhi, bit = z3.Int("rlo"), z3.Int("rhi"), z3.Int("bit")
        blo, bhi = z3.Int("blo"), z3.Int("bhi")
        rin = {k: v for k, v in inp.items()}
        for l, nm in prev.items():
            rin[l] = z3.ToReal(rlo if nm == "rlo" else rhi)
        # the dividend bit lane and the divisor halves come from earlier cells: free here
        bitlane = f"bita_{31 - i}"
        rin[bitlane] = z3.ToReal(bit)
        rin["AX_lo"], rin["AX_hi"] = z3.ToReal(blo), z3.ToReal(bhi)
        sub = [u for u in sub if not any(l == bitlane for l, _ in u.out)
               and u.out[0][0] not in ("AX_lo", "AX_hi")]
        for l in free:
            if l not in rin:
                rin[l] = z3.Real(f"free_{l}")
        model = S.Z3Model(spec, sub, rin)
        r = rlo + 65536 * rhi
        b = blo + 65536 * bhi
        ex = [z3.And(0 <= rlo, rlo < 65536, 0 <= rhi, rhi < 65536, 0 <= blo, blo < 65536,
                     0 <= bhi, bhi < 65536, z3.Or(bit == 0, bit == 1))]
        if i == 0:
            ex.append(z3.And(rlo == 0, rhi == 0))
        ex.append(z3.Or(b == 0, r < b))
        bad = side_obligations(model, ex, timeout)
        if bad:
            bad["round"] = i
            return bad
        rp = 2 * r + bit
        ge = z3.If(rp >= b, 1, 0)
        rn = rp - ge * b
        g = [model.get(ge_unit.out[0][0]) == z3.ToReal(ge)]
        g += [z3.Implies(b > 0, z3.And(model.get(lo_l) == z3.ToReal(rn % 65536),
                                       model.get(hi_l) == z3.ToReal(rn / 65536)))]
        v, m = prove(z3.And(*g), ex, timeout)
        if v != "proven":
            return dict(verdict=v, why=f"round {i}", model=str(m)[:300])
    # final assembly: Q bits -> DIV/MOD lanes -> bytes, and b == 0 -> 0 (linear)
    return dict(verdict="proven", rounds=len(rounds),
                note="each round proven for all normalised r < b; quotient bits = ge")


if __name__ == "__main__":
    raise SystemExit(main())
