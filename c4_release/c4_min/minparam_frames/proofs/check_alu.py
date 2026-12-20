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
from pathlib import Path
import time
from fractions import Fraction as Fr
from pathlib import Path

import z3

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from c4_min.minparam_frames import codec as C  # noqa: E402
from c4_min.minparam_frames.fp64 import OPS  # noqa: E402
from c4_min.minparam_frames.proofs import symbolic as S  # noqa: E402

M = 2 ** 32
IO_MODE = [None]
DIV_PARTS = [{"rounds", "assembly", "dispatch"}]   # fp32 DIV/MOD sub-proofs (--div-parts)
SIGNED = [False]
# signed DIV/MOD on the non-div32 path (mixed / fp64): restrict to operand-sign cases (--div-signs) and
# prove the AX' claim per sub-domain b==0 | q==0 | q>=1 and per half (--claim-split).  Opt-in; default off.
DIV_SIGNS = [None]
CLAIM_SPLIT = [False]
EXT = [False]             # --doom: ext_io opcodes (LSEEK FSTAT GETCHAR requests, PUTCHAR output)
OPLIST = [list(range(40))]
EXT_OPS = ["LSEEK", "FSTAT", "GETCHAR", "PUTCHAR"]          # --signed: the signed-DIV/MOD build (docs/SIGNED_DIVMOD.md)
IO_OPS = ["LC", "SC", "PRTF", "READ", "OPEN", "CLOS"]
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
    out = dict(PC=pc1, AX=AX, SP=SP, BP=BP, STORE=0, MA=0, MV=0, HALT=0, PRT=0, REQ=0)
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
            # a&b = sum 2^i max(0, a_i + b_i - 1) on bits; a|b = a + b - a&b;
            # a^b = a + b - 2 a&b  (identities proven in bitwise_identities())
            ba, bb = bits(a), bits(b)
            andv = sum((2 ** i) * z3.If(ba[i] + bb[i] - 1 > 0, ba[i] + bb[i] - 1, 0)
                       for i in range(32))
            out["AX"] = {"AND": andv, "OR": a + b - andv, "XOR": a + b - 2 * andv}[op]
        elif op == "SHL":
            out["AX"] = z3.If(b >= 32, 0, (a * (2 ** n5)) % M)
        elif op == "SHR":
            out["AX"] = z3.If(b >= 32, z3.If(a >= 2 ** 31, M - 1, 0),
                              (signed(a) / (2 ** n5)) % M)   # Int '/' is floor for positive divisor
        else:
            out["AX"] = None      # MUL / DIV / MOD: separate claims
    elif op == "LI":
        out["AX"] = R["RD_AX"]
    elif op == "LC":
        b0 = R["RB_AX_0"]
        out["AX"] = z3.If(b0 >= 128, b0 + M - 256, b0)
    elif op == "SC":
        out.update(SP=(SP + 4) % M, STORE=1, MA=STK, MV=AX % 256)
    elif op in ("LSEEK", "FSTAT", "GETCHAR"):
        assert EXT[0] and IO_MODE[0] == "tool"
        out["REQ"] = 1                     # registers as NOP, frame ends in TOOL_CALL
    elif op == "PUTCHAR":
        assert EXT[0] and IO_MODE[0] == "tool"
        out.update(AX=STK, MA=STK % 256, PRT=1)    # output byte mem[SP] & 255; AX <- mem[SP]
    elif op in ("PRTF", "READ", "OPEN", "CLOS"):
        mode = IO_MODE[0]
        if op == "PRTF" and mode == "neural":
            out.update(MA=AX % 256, PRT=1)
        if op == "READ" or (mode == "tool" and op in ("OPEN", "CLOS", "PRTF")):
            out["REQ"] = 1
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


def _consts(e, out):
    stack, seen = [e], set()
    while stack:
        x = stack.pop()
        if x.get_id() in seen:
            continue
        seen.add(x.get_id())
        if z3.is_const(x) and x.decl().kind() == z3.Z3_OP_UNINTERPRETED:
            out.add(str(x))
        stack.extend(x.children())
    return out


_CONST_CACHE = {}


def relevant(goal, extra):
    """Keep only the side constraints whose symbols reach the goal (transitively);
    unrelated product definitions only slow the solver down."""
    info = []
    for e in extra:
        k = (e.get_id(), id(e.ctx))
        if k not in _CONST_CACHE:
            _CONST_CACHE[k] = (e, _consts(e, set()))
        info.append(_CONST_CACHE[k])
    need = _consts(goal, set())
    keep, changed = set(), True
    while changed:
        changed = False
        for i, (e, cs) in enumerate(info):
            if i not in keep and cs & need:
                keep.add(i)
                need |= cs
                changed = True
    return [info[i][0] for i in sorted(keep)]


def prove(goal, extra=(), timeout=600):
    s = z3.Solver()
    s.set("timeout", timeout * 1000)
    for e in relevant(goal, list(extra)):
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
    ap.add_argument("--io", default=None, choices=[None, "neural", "tool"])
    ap.add_argument("--signed", action="store_true",
                    help="the signed-DIV/MOD build: DIV/MOD claims are c4.c's signed division")
    ap.add_argument("--claims", choices=["auto", "signed", "unsigned"], default="auto",
                    help="negative control: state the other DIV/MOD semantics than the build's")
    ap.add_argument("--negative", action="store_true",
                    help="negative controls: wrong specifications must be refuted")
    ap.add_argument("--unbounded", action="store_true",
                    help="the unbounded build (periodic position lane, capped memory distance)")
    ap.add_argument("--doom", action="store_true",
                    help="the Doom variant (docs/FRAMES_DOOM.md): io=tool, signed DIV/MOD, unbounded, "
                         "fetch24, ext_io; adds the LSEEK FSTAT GETCHAR PUTCHAR claims")
    ap.add_argument("--no-plan", action="store_true",
                    help="mixed: check every unit at fp64 (ignore the per-sublayer dtype plan)")
    ap.add_argument("--div-parts", default="rounds,assembly,dispatch",
                    help="fp32 DIV/MOD: which sub-proofs to run (a subset never prints PROVEN)")
    ap.add_argument("--div-signs", default=None,
                    help="signed DIV/MOD (non-div32 path): only these operand-sign cases, e.g. TF,TT "
                         "(T = a<0 / b<0); PROVEN then covers only inputs with those signs")
    ap.add_argument("--claim-split", action="store_true",
                    help="signed DIV/MOD (non-div32 path): prove the AX' claim per sub-domain "
                         "(b == 0 | magnitude == 0 | magnitude >= 1, coverage proven) and per word half")
    ap.add_argument("--moe", action="store_true",
                    help="with --doom: the MoE organisation of the build (moe.moe_spec; same cells, expert "
                         "cells rescheduled after OPC); the step core of its all-cells evaluation "
                         "(routed == all-cells: proofs/check_moe.py)")
    ap.add_argument("--in-wrap", action="store_true",
                    help="with --io --unbounded: the opt-in input-row index wrap (in_wrap=True)")
    args = ap.parse_args()
    DIV_PARTS[0] = set(args.div_parts.split(","))
    if args.div_signs:
        DIV_SIGNS[0] = {(c[0] == "T", c[1] == "T") for c in args.div_signs.split(",")}
        assert all(len(c) == 2 and set(c) <= {"T", "F"} for c in args.div_signs.split(","))
    CLAIM_SPLIT[0] = args.claim_split
    if args.kind == "fp64":
        from c4_min.minparam_frames import fp64 as Mod
        mant, rlim = 53, Fr(2) ** 51
    elif args.kind == "mixed":
        # llmvm-mixed (docs/LLMVM_MIXED.md): halves lanes as fp32 (lane names, bit explosion,
        # shifter, claims), fp64 arithmetic in the MUL and DIV/MOD islands; reference dtype fp64
        from c4_min.minparam_frames import mixed as Mod
        mant, rlim = 53, Fr(2) ** 51
        MIXED[0] = True
    else:
        from c4_min.minparam_frames import fp32 as Mod
        mant, rlim = 24, Fr(2) ** 22
    if args.doom:
        args.io, args.signed, args.unbounded = "tool", True, True
    IO_MODE[0] = args.io
    EXT[0] = args.doom
    SIGNED[0] = args.signed if args.claims == "auto" else args.claims == "signed"
    if args.doom:
        spec = Mod.build(io="tool", signed_divmod=True, unbounded=True, fetch24=True, ext_io=True)
        if args.moe:
            from c4_min.minparam_frames.moe import moe_spec
            spec = moe_spec(spec)
    else:
        assert not args.moe, "--moe needs --doom"
        spec = Mod.build(io=args.io, signed_divmod=args.signed, unbounded=args.unbounded,
                         in_wrap=True if args.in_wrap else None)
    OPLIST[0] = list(getattr(spec, "oplist", range(40)))
    if MIXED[0] and not args.no_plan:
        # dtype plan: units of fp32 sublayers are checked at mant 24 / round range 2^22
        UP = Mod.unit_precision(spec)
        MANT_OF[0] = lambda u: UP.get(u.name)
        plan = Mod.dtype_plan(spec)
        print(f"dtype plan: {sum(v == 'fp32' for v in plan.values())} fp32 / "
              f"{sum(v == 'fp64' for v in plan.values())} fp64 sublayers", flush=True)
    print(f"build {args.kind} io={args.io} signed_divmod={args.signed} unbounded={args.unbounded} "
          f"doom={args.doom} in_wrap={args.in_wrap} "
          f"fingerprint {spec.fingerprint()}", flush=True)
    fp32 = args.kind in ("fp32", "mixed")      # (mixed: the halves layout; MIXED[0] marks its fp64 islands)
    if args.io and args.ops == ",".join(ALL_OPS):
        args.ops = ",".join(ALL_OPS + IO_OPS + (EXT_OPS if args.doom else []))
    results, fails = {}, []
    t0 = time.time()
    if args.io:
        r = check_key_cells(spec, fp32, args.timeout)
        results["key-cells"] = r
        print("key-cells", r, f"{time.time() - t0:.0f}s", flush=True)
        if r["verdict"] != "proven":
            fails.append("key-cells")
    r = check_byte_lemmas(spec, fp32, args.timeout)
    results["byte-cells"] = r
    print("byte-cells", r, f"{time.time() - t0:.0f}s", flush=True)
    if r["verdict"] != "proven":
        fails.append("byte-cells")
    CHECK_EXACT[0] = not args.skip_exact
    for op in args.ops.split(","):
        t0 = time.time()
        r = check_op(spec, op, fp32, mant, rlim, args.timeout)
        results[op] = r
        print(op, r, f"{time.time() - t0:.0f}s", flush=True)
        if r["verdict"] != "proven":
            fails.append(op)
    if args.negative:
        neg = negative_controls(spec, fp32, mant, rlim, args.timeout)
        results["negative-controls"] = neg
        print("negative-controls", neg, flush=True)
        if not all(v == "cex" for v in neg.values()):
            fails.append("negative-controls")
    if fails:
        print("PROOF_RESULT: REFUTED" if any(results[o]["verdict"] == "cex" for o in fails)
              else "PROOF_RESULT: INCONCLUSIVE", {o: results[o] for o in fails})
        return 1
    ops = [k for k in results if k not in ("byte-cells", "negative-controls", "key-cells")]
    if DIV_PARTS[0] != {"rounds", "assembly", "dispatch"} and fp32 and {"DIV", "MOD"} & set(ops):
        print(f"PROOF_RESULT: INCONCLUSIVE partial DIV/MOD run (--div-parts {args.div_parts}): "
              f"sub-proofs passed, not the whole claim")
        return 1
    part = ""
    if DIV_SIGNS[0] is not None and {"DIV", "MOD"} & set(ops):
        part = (f"PART: DIV/MOD restricted to operand-sign cases {args.div_signs} (T = negative); "
                f"{'claim split per sub-domain; ' if CLAIM_SPLIT[0] else ''}")
    print(f"PROOF_RESULT: PROVEN {part}{args.kind}{' in_wrap build ' + spec.fingerprint()[:8] if args.in_wrap else ''}{' signed-DIV/MOD build' if args.signed else ''}{(' Doom variant (fetch24+ext_io, tool, unbounded)' + (' MoE' if args.moe else '') + ' ' + spec.fingerprint()[:8]) if args.doom else ''} step core: {len(ops)} opcodes ({','.join(ops)}) "
          f"equal the reference step for all 32-bit inputs; next-frame byte cells exact; float "
          f"evaluation exact on live cells (no round ties, gates integral)"
          + ("; under the mixed dtype plan (mixed.cell_plan: fp32 cells exact at mant 24, any "
             "summation order; round range 2^22; fp64 islands/attention at mant 53)" if MANT_OF[0] else "")
          + ("; negative controls refuted: " + ",".join(results["negative-controls"])
             if "negative-controls" in results else ""))
    return 0


def negative_controls(spec, fp32, mant, rlim, timeout):
    """Each mutated specification must yield a counterexample (the checker can fail)."""
    global spec_step
    real = spec_step
    muts = {
        "ADD-as-SUB": ("ADD", lambda op, R, n5=None: {**real("SUB", R, n5)}),
        "PSH-no-store": ("PSH", lambda op, R, n5=None: {**real(op, R, n5), "STORE": 0, "MA": 0, "MV": 0}),
        "LT-unsigned": ("LT", lambda op, R, n5=None: {**real(op, R, n5),
                                                    "AX": z3.If(R["STK"] < R["AX"], 1, 0)}),
        "JSR-ret-pc": ("JSR", lambda op, R, n5=None: {**real(op, R, n5), "MV": R["PC"]}),
    }
    out = {}
    for name, (op, fn) in muts.items():
        spec_step = fn
        try:
            r = check_op(spec, op, fp32, mant, rlim, timeout)
        finally:
            spec_step = real
        out[name] = r["verdict"]
    return out


MIXED = [False]
MANT_OF = [None]     # mixed: per-unit (mant, round_lim) from mixed.unit_precision (dtype plan)


def a64(fp32):
    """fp64 MUL / DIV arithmetic (the fp64 build, and the mixed build's islands)"""
    return (not fp32) or MIXED[0]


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
        oh = [I(f"OPC_{k}", 0, 1) for k in OPLIST[0]]
        cons.append(sum(oh) == 1)
        for i_, k in enumerate(OPLIST[0]):
            inp[f"OPC_{k}"] = z3.ToReal(oh[i_])
    else:
        for k in OPLIST[0]:
            inp[f"OPC_{k}"] = z3.RealVal(1 if k == OPS[op] else 0)
    inp["VALID"] = z3.RealVal(1)
    reads = {"RD_AX": "RAX", "RD_BP": "RBP", "RD_BP4": "RBP4", "RD_SP": "RSP"}
    RD = {}
    if IO_MODE[0]:
        # byte memory: the step reads 16 bytes (word reads at AX, BP, BP+4, SP'), each an
        # attention output (proven exact by check_heads); free bytes here
        for tag in ("AX", "BP", "BP4", "SP"):
            rb = [I(f"RB_{tag}_{k}", 0, 255) for k in range(4)]
            for k in range(4):
                inp[f"RB_{tag}_{k}"] = z3.ToReal(rb[k])
                RD[f"RB_{tag}_{k}"] = rb[k]
            RD["RD_" + tag] = sum((256 ** k) * rb[k] for k in range(4))
        reads = {}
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
    if a64(fp32):
        # Q0 = R(a*RECIP - 0.5): floor(a/b) + delta (check_recip), 0 when b == 0
        a, b = W["STK"], W["AX"]
        if SIGNED[0]:
            # the divider runs on the magnitudes (2^31 -> 2^31)
            a, b = z3.If(a >= 2 ** 31, M - a, a), z3.If(b >= 2 ** 31, M - b, b)
        q, r, d = z3.Int("q"), z3.Int("r"), z3.Int("delta")
        q0 = I("Q0", 0, M)
        if op in (None, "DIV", "MOD"):
          # q, r: the quotient and remainder (a = q*b + r, 0 <= r < b).  Only the linear
          # facts are given to the solver; the product C1 = Q0*b is supplied as a - r + d*b.
          cons.append(z3.Or(z3.And(b == 0, q0 == 0),
                          z3.And(b > 0, r >= 0, r < b, q >= 0, z3.Or(d == -1, d == 0, d == 1),
                                 q0 == q + d)))
          if MIXED[0]:
              # q <= a: implied by a = q*b + r with b >= 1, r >= 0 (linear consequence of the
              # quotient's definition).  The mixed build splits the word quotient into 16-bit
              # halves, so the out-of-range q = 2^32 (which the byte wrap of the fp64 build
              # absorbs) must be excluded explicitly.
              cons.append(z3.Or(b == 0, q <= a))
        inp["Q0"] = z3.ToReal(q0)
        div = dict(q=q, r=r, d=d, a=a, b=b) if op in (None, "DIV", "MOD") else {}
    nb = {f: [f"NB_{f}_{j}" for j in range(4)] for f in regs + ["MA", "MV"]}
    targets = [l for f in nb for l in nb[f]] + ["STORE", "HALT_NEXT"] + \
              [f"BP4_b{j}" for j in range(4)] + (["PRT", "REQ"] if IO_MODE[0] else [])
    targets += [l for l in EXTRA_EXACT[0] if l not in targets]
    stop = {"Q0"} if a64(fp32) else set()
    if fp32 and DIV_CUT[0]:
        # exactness pass for fp32 DIV/MOD: the division rounds and assembly are checked in
        # check_div32 (which proves DIV/MOD lanes are 16-bit halves); cut the slice there
        stop |= {"DIV_lo", "DIV_hi", "MOD_lo", "MOD_hi"}
        for l in stop:
            inp[l] = z3.ToReal(I(l, 0, 65535))
    units, free = S.slice_units(spec, targets, stop=stop)
    for l in free:
        if l not in inp:
            inp[l] = z3.Real(f"free_{l}")
    gran = {l: Fr(1) for l in inp}
    return inp, W, cons, units, gran, div


BOOL_GATES = {"pw_step", "shr_sign", "shift_big", "div_fix", "div_zero", "barrel", "div_sel",
              "dispatch", "div_sign"}


def prod_defs(model, div, base=(), defs_all=False):
    """Definitions of abstracted products (kept linear where possible)."""
    ex = []
    for v, G, up in model.products:
        if div and model.prod_roles.get(str(v)) == "div_qb":
            a, b, r, d = div["a"], div["b"], div["r"], div["d"]
            db = z3.If(d == -1, -b, z3.If(d == 0, 0, b))
            ex.append(z3.If(b == 0, v == 0, v == z3.ToReal(a - r + db)))
        elif model.prod_roles.get(str(v)) in ("mul_half", "mul_byte", "square") and not defs_all:
            # kept abstract: the MUL claim is linear in these products; each product is
            # matched to its operand pair separately (check_generic) and the schoolbook
            # identity is proven over abstract products (mul_identity)
            continue
        elif model.prod_roles.get(str(v)) in BOOL_GATES:
            # gate is 0/1 (proven once in check_exactness): the product is a case split
            ex.append(v == z3.If(G == 0, 0, up))
        else:
            ex.append(v == G * up)
    return ex


def _is_c1(model, v):
    name = str(v)[len("prod_"):]
    return any(u.name == name and u.role == "div_qb" for L in model.spec.sub[1::2] for u in L)


def check_exactness(spec, fp32, mant, rlim, timeout):
    inp, W, cons, units, gran, div = setup(spec, fp32, None)
    model = S.Z3Model(spec, units, inp, abstract_prod=True, gran=gran, mant=mant,
                      round_lim=rlim, exactness=True, mant_of=MANT_OF[0])
    ex = cons + prod_defs(model, div, cons)
    obl = model.obligations + model.exact_obl
    for v, G, up in model.products:
        if model.prod_roles.get(str(v)) in BOOL_GATES:
            obl.append((f"{v}: gate in {{0,1}}", z3.Or(G == 0, G == 1)))
    bad = []
    t0 = time.time()
    print(f"  exactness: {len(obl)} obligations over {len(units)} cells", flush=True)
    for k, (desc, ob) in enumerate(obl):
        if k % 100 == 0:
            print(f"  ... {k}/{len(obl)} {time.time() - t0:.0f}s", flush=True)
        v, m = prove(ob, ex, timeout)
        if v != "proven":
            bad.append((desc, v))
            if len(bad) >= 3:
                break
    return dict(verdict="proven" if not bad else ("cex" if any(b[1] == "cex" for b in bad) else "unknown"),
                obligations=len(obl), units=len(units), bad=bad)


CHECK_EXACT = [True]
DIV_CUT = [False]
# opt-in (proofs/check_mixed_outside.py): extra step-row lanes whose slices join the per-opcode
# float-exactness certificate (check_op_exactness).  Default empty: every existing run unchanged.
EXTRA_EXACT = [[]]


def satisfiable(cons, timeout=60):
    sv = z3.Solver()
    sv.set("timeout", timeout * 1000)
    for c in cons:
        sv.add(c)
    return sv.check() == z3.sat


def unit_of(desc):
    return desc.split(":")[0].split(" ")[0].split(".")[0]


def keep_obligation(desc, live, dead, units):
    """Obligations of live cells (accumulations: of lanes a live cell writes); a
    zero-gated cell keeps only its gate obligations."""
    if desc.startswith("accumulate "):
        lane = desc.split(" ", 1)[1]
        return any(u.name in live and any(l == lane for l, _ in u.out) for u in units)
    u = unit_of(desc)
    return u in live and (u not in dead or desc.startswith(u + ".gate"))


def check_op_exactness(spec, fp32, op, mant, rlim, timeout, case=None):
    """Float exactness + round no-tie + gate integrality, for the cells that are live
    for this opcode (concrete one-hot; zero-gated value paths excluded)."""
    inp, W, cons, units, gran, div = setup(spec, fp32, op)
    if case is not None:
        cons = cons + [W["AX"] % 32 == case]
    model = S.Z3Model(spec, units, inp, abstract_prod=True, gran=gran, mant=mant,
                      round_lim=rlim, exactness=True, mant_of=MANT_OF[0])
    ex = cons + prod_defs(model, div, cons, defs_all=True)
    targets = [l for f in FIELDS.values() for l in ([f + "_lo", f + "_hi"] if fp32 else [f])]
    targets += ["STORE", "HALT_NEXT"] + [f"NB_{f}_{j}" for f in list(FIELDS) for j in range(4)]
    targets += [f"BP4_b{j}" for j in range(4)]
    targets += [l for l in EXTRA_EXACT[0] if l not in targets]
    live, dead = S.live_units(model, targets)
    # bound facts for the integer products (each proven by itself, then assumed)
    PB = {"mul_half": 65535 * 65535, "mul_byte": 255 * 255, "square": 255 * 255}
    for v_, G, up in model.products:
        bnd = PB.get(model.prod_roles.get(str(v_)))
        if bnd is not None:
            f_ = z3.And(v_ >= 0, v_ <= bnd)
            r_, _ = prove(f_, ex, timeout)
            if r_ != "proven":
                return dict(verdict=r_, why=f"product bound {v_}")
            ex = ex + [f_]
    # a zero-gated unit's value side may be anything finite: keep only its gate obligations
    obl = [(d, o) for d, o in model.obligations + model.exact_obl
           if keep_obligation(d, live, dead, model.units)]
    for v_, G, up in model.products:
        if model.prod_roles.get(str(v_)) in BOOL_GATES and str(v_)[len("prod_"):].split(")")[0] in live:
            obl.append((f"{v_}: gate in {{0,1}}", z3.Or(G == 0, G == 1)))
    # Bits: prove every live bit lane is 0 or 1 (model A).  Cells downstream of the bit
    # lanes are then checked on model B, where the bit lanes are free 0/1 variables
    # (sound: B's obligations hold for every 0/1 assignment, the actual one included).
    bitlanes = [f"bit{t}_{i}" for t in "ab" for i in range(32)]
    written = {l for u in model.units if u.name in live for l, _ in u.out}
    live_bits = [l for l in bitlanes if l in written]
    for lane in live_bits:
        v, m = prove(z3.Or(model.get(lane) == 0, model.get(lane) == 1), ex, timeout)
        if v != "proven":
            return dict(verdict=v, why=f"exactness fact {lane} in {{0,1}}")
    # signed DIV/MOD: the sign bits are bit 31 of the operands (proven on model A), and model B
    # keeps that relation (the magnitudes the divider sees are then the operands' magnitudes)
    sign_facts = {}
    if SIGNED[0] and op in ("DIV", "MOD"):
        for lane, word in (("bita_31", W["STK"]), ("bitb_31", W["AX"])):
            if lane in live_bits:
                sign_facts[lane] = (word / 2 ** 31) % 2
                v, m = prove(model.get(lane) == z3.ToReal(sign_facts[lane]), ex, timeout)
                if v != "proven":
                    return dict(verdict=v, why=f"exactness fact {lane} == sign bit")
    downstream = set()
    if live_bits:
        d_units, _ = S.slice_units(spec, targets, stop=set(live_bits) | ({"Q0"} if a64(fp32) else set()))
        downstream = {u.name for u in d_units} & live
    def owner_down(d):
        if d.startswith("accumulate "):
            lane = d.split(" ", 1)[1]
            ws = [u.name for u in model.units if u.name in live and any(l == lane for l, _ in u.out)]
            return bool(ws) and all(w in downstream for w in ws)
        return unit_of(d) in downstream
    upstream_obl = [(d, o) for d, o in obl if not owner_down(d)]
    for desc, ob in upstream_obl:
        v, m = prove(ob, ex, timeout)
        if v != "proven":
            return dict(verdict=v, why="exactness " + desc, model=str(m)[:300])
    n_down = 0
    if downstream:
        xb = {l: z3.Int("x_" + l) for l in live_bits}
        inpB = dict(inp)
        inpB.update({l: z3.ToReal(x) for l, x in xb.items()})
        if case is not None:
            # count bits are fixed by the case (lemma: bitb_i == bit i of AX, AX % 32 == case)
            for i in range(5):
                if f"bitb_{i}" in inpB:
                    inpB[f"bitb_{i}"] = z3.RealVal((case >> i) & 1)
                    xb.pop(f"bitb_{i}", None)
        granB = dict(gran)
        granB.update({l: Fr(1) for l in live_bits})
        uB, _ = S.slice_units(spec, targets, stop=set(live_bits) | ({"Q0"} if a64(fp32) else set()))
        mB = S.Z3Model(spec, uB, inpB, abstract_prod=True, gran=granB, mant=mant, round_lim=rlim,
                       exactness=True, mant_of=MANT_OF[0])
        exB = cons + [z3.Or(x == 0, x == 1) for x in xb.values()] + \
            [xb[l] == f for l, f in sign_facts.items() if l in xb] + \
            prod_defs(mB, div, cons, defs_all=True)
        liveB, deadB = S.live_units(mB, targets)
        # magnitude/granularity: interval certificate first (bits are [0,1] inputs here, so
        # intervals are tight); cells it cannot certify fall back to Z3 obligations
        ivs = {}
        for l, e in inpB.items():
            e_ = z3.simplify(e)
            if z3.is_rational_value(e_):
                v_ = Fr(str(e_.as_fraction()))
                ivs[l] = S.Interval(v_, v_, 1)
            elif l in live_bits:
                ivs[l] = S.Interval(0, 1, 1)
            elif l.startswith("RD_") or (l.startswith("R") and l[-3:] in ("_lo", "_hi")):
                ivs[l] = S.Interval(0, (M - 1) if not fp32 else 65535, 1)
            elif l == "Q0":
                ivs[l] = S.Interval(0, M, 1)
            else:
                ivs[l] = S.Interval(0, 255, 1)
        special = {"C1": S.Interval(0, 2 * M, 1)} if a64(fp32) else {}
        # only live cells and zero-gated cells matter (the latter contribute exactly 0)
        uB_live = [u for u in uB if u.name in liveB or u.name in deadB]
        viol, _ = S.exact_fp(spec, uB_live, ivs, mant, rlim, special=special, zero_units=deadB, mant_of=MANT_OF[0])
        need_z3 = {v[0] for v in viol}
        oblB = []
        for d, o in mB.obligations + mB.exact_obl:
            if not keep_obligation(d, liveB, deadB, mB.units):
                continue
            magnitude = d not in [x for x, _ in mB.obligations]
            if magnitude and unit_of(d) not in need_z3 and not (
                    d.startswith("accumulate ") and d in need_z3):
                continue
            oblB.append((d, o))
        for v_, G, up in mB.products:
            if mB.prod_roles.get(str(v_)) in BOOL_GATES and str(v_)[len("prod_"):] in liveB:
                oblB.append((f"{v_}: gate in {{0,1}}", z3.Or(G == 0, G == 1)))
        for desc, ob in oblB:
            v, m = prove(ob, exB, timeout)
            if v != "proven":
                return dict(verdict=v, why="exactness(B) " + desc, model=str(m)[:300])
        n_down = len(oblB)
    return dict(verdict="proven", obligations=len(upstream_obl) + n_down, live_cells=len(live),
                static_no_tie=model.static_ties)


def check_op(spec, op, fp32, mant, rlim, timeout):
    inp, W, cons, units, gran, div = setup(spec, fp32, op)
    if not satisfiable(cons):
        return dict(verdict="unknown", why="assumptions not satisfiable (vacuous)")
    if CHECK_EXACT[0]:
        cases = list(range(32)) if op in ("SHL", "SHR") else [None]
        for case in cases:
            DIV_CUT[0] = op in ("DIV", "MOD") and fp32 and not MIXED[0]
            try:
                r = check_op_exactness(spec, fp32, op, mant, rlim, timeout, case)
            finally:
                DIV_CUT[0] = False
            if r["verdict"] != "proven":
                r["case"] = case
                return r
    cases = list(range(32)) if op in ("SHL", "SHR") else [None]
    res = None
    for case in cases:
        ex = list(cons)
        if case is not None:
            ex.append(W["AX"] % 32 == case)
        if op in ("DIV", "MOD") and fp32 and not MIXED[0]:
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


def claim_split(model, fp32, mag, b0, neg, ex, timeout):
    """AX' == c4.c signed DIV/MOD result within one operand-sign case, as separate goals:
    coverage (b == 0 or mag == 0 or mag >= 1), then on each sub-domain each conjunct of the word claim
    (the halves on the halves layout).  Sound: the sub-domains cover the case (proven first), and within
    each the wanted word is the original If(b==0, 0, If(neg, (M-mag)%M, mag)) with its conditions
    resolved by the sub-domain (neg is a constant per sign case)."""
    full = word_claim(model, "AXN", z3.If(b0, 0, z3.If(neg, (M - mag) % M, mag)), fp32)
    v, m = prove(full, ex, min(timeout, 1800))       # the unsplit claim first (often fastest)
    print(f"    claim-split unsplit: {v}", flush=True)
    if v in ("proven", "cex"):
        return v, ("unsplit", m)
    v, m = prove(z3.Or(b0, mag == 0, mag >= 1), ex, timeout)
    if v != "proven":
        return v, ("coverage", m)
    for name, dom, want in (("b==0", [b0], z3.IntVal(0)),
                            ("mag==0", [z3.Not(b0), mag == 0], z3.IntVal(0)),
                            ("mag>=1", [z3.Not(b0), mag >= 1], ((M - mag) % M) if neg else mag)):
        c = word_claim(model, "AXN", want, fp32)
        v, m = prove(c, ex + dom, timeout)           # whole word claim on the sub-domain first
        print(f"    claim-split {name}: {v}", flush=True)
        if v == "cex":
            return v, (name, m)
        if v != "proven":                             # then each conjunct (halves / range parts)
            for k, part in enumerate(c.children() if z3.is_and(c) else [c]):
                v, m = prove(part, ex + dom, timeout)
                print(f"    claim-split {name} conjunct {k}: {v}", flush=True)
                if v != "proven":
                    return v, (f"{name}/{k}", m)
    return "proven", None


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
    mv = z3.IntVal(sp["MV"]) if isinstance(sp["MV"], int) else sp["MV"]
    if IO_MODE[0]:
        # byte memory: STK' byte k = byte j of this step's store if it covers SP'+k, else memory.
        # Stated with d0 = (SP' - addr) mod 2^32: cover(k, j) <=> d0 == (j - k) mod 2^32
        # (cover_identity() proves the equivalence); the model side is the STK cells with
        # their D0 / value-byte lanes substituted by proven lemmas (stk_lemmas()).
        width = 1 if op == "SC" else 4
        d0 = (sp["SP"] - sp["MA"]) % M
        for k in range(4):
            val = W[f"RB_SP_{k}"]
            for j in reversed(range(width)):
                cover = z3.And(sto == 1, d0 == (j - k) % M)
                val = z3.If(cover, (mv / (256 ** j)) % 256, val)
            g.append(("STK", k, val))
        for k_ in ("PRT", "REQ"):
            g.append(model.get(k_) == sp[k_])
        if fp32:
            g.append(word_claim(model, "BP4", (W["BP"] + 4) % M, fp32))
        return g, sp
    hit = z3.And(sto == 1, sp["MA"] == sp["SP"])
    g.append(word_claim(model, FIELDS["STK"], z3.If(hit, mv, W["RD_SP"]), fp32))
    if fp32:
        g.append(word_claim(model, "BP4", (W["BP"] + 4) % M, fp32))
    return g, sp


def check_key_cells(spec, fp32, timeout):
    """I/O builds: on frame rows (not input rows) the byte-memory key flag is
    [role (MEM,5)] * store + sum_{j>=1} [role (MEM,5+j)] * store * (1 - byte_store), and when it
    is 1 the key address bytes are the bytes of (frame address + j) mod 2^32; every cell exact
    in floating point (same obligations as the step core).  Input rows: check_embed_unembed E5."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from c4_min.minparam_frames import frame as F
    targets = [f"MK_b{j}" for j in range(4)] + ["MKFLAG"]
    roles = [F.role("MEM", 5 + j) for j in range(4)]
    stop = {"P", "PIN", "INROW", "KB_IB", "KB_IS", "KB_F", "STORE_PREV", "BYTEF_E"} | \
        {f"GA_b{j}" for j in range(4)} | {F.role("MEM", d) for d in range(9)}
    units, free = S.slice_units(spec, targets, stop=stop)
    ga = [z3.Int(f"ga{j}") for j in range(4)]
    rl = [z3.Int(f"r{j}") for j in range(4)]
    stv, byv = z3.Int("store"), z3.Int("bytef")
    inp = {l: z3.RealVal(0) for l in stop}
    inp.update({f"GA_b{j}": z3.ToReal(ga[j]) for j in range(4)})
    inp.update({roles[j]: z3.ToReal(rl[j]) for j in range(4)})
    inp["STORE_PREV"], inp["BYTEF_E"] = z3.ToReal(stv), z3.ToReal(byv)
    inp["P"], inp["PIN"] = z3.RealVal(0), z3.RealVal(0)
    gran = {l: Fr(1) for l in inp}
    model = S.Z3Model(spec, units, inp, abstract_prod=True, gran=gran, mant=24 if (fp32 and not MIXED[0]) else 53,
                      round_lim=Fr(2) ** (22 if (fp32 and not MIXED[0]) else 51), exactness=True, mant_of=MANT_OF[0])
    dom = [z3.And(0 <= g, g <= 255) for g in ga] + [z3.Or(x == 0, x == 1) for x in rl + [stv, byv]] + \
          [sum(rl) <= 1]
    for v, G, up in model.products:
        if model.prod_roles.get(str(v)) in BOOL_GATES or model.prod_roles.get(str(v)) == "keyword":
            dom.append(v == z3.If(G == 0, 0, up))
            model.obligations.append((f"{v}: gate in {{0,1}}", z3.Or(G == 0, G == 1)))
        else:
            dom.append(v == G * up)
    bad = side_obligations(model, dom, timeout)
    if bad:
        return bad
    for d, o in model.exact_obl:
        r_, m = prove(o, dom, timeout)
        if r_ != "proven":
            return dict(verdict=r_, why="exactness " + d)
    flag = rl[0] * stv + sum(rl[j] * stv * (1 - byv) for j in range(1, 4))
    w = sum((256 ** j) * ga[j] for j in range(4)) + sum(j * rl[j] for j in range(4))
    # (1) flag and key word; (2) the byte cell on the key word (separately, word free)
    if fp32:
        goals = [model.get("MKFLAG") == z3.ToReal(flag),
                 model.get("MKW_lo") == z3.ToReal(z3.If(flag == 1, (w % M) % 65536, 0)),
                 model.get("MKW_hi") == z3.ToReal(z3.If(flag == 1, (w % M) / 65536, 0))]
    else:
        goals = [model.get("MKFLAG") == z3.ToReal(flag),
                 model.get("MKW") == z3.ToReal(z3.If(flag == 1, w, 0))]
    for g_ in goals:
        r_, m = prove(g_, dom, timeout)
        if r_ != "proven":
            return dict(verdict=r_, why="key claim", model=str(m)[:300])
    words = ["MKW_lo", "MKW_hi"] if fp32 else ["MKW"]
    u2, free = S.slice_units(spec, [f"MK_b{j}" for j in range(4)], stop=set(words))
    assert set(free) <= set(words), free
    if fp32:
        lo, hi = z3.Int("lo"), z3.Int("hi")
        inp2 = {"MKW_lo": z3.ToReal(lo), "MKW_hi": z3.ToReal(hi)}
        v, dom2 = lo + 65536 * hi, [lo >= 0, lo < 65536, hi >= 0, hi < 65536]
    else:
        v = z3.Int("v")
        inp2, dom2 = {"MKW": z3.ToReal(v)}, [v >= 0, v < M + 4]
    m2 = S.Z3Model(spec, u2, inp2, gran={l: Fr(1) for l in inp2}, mant=24 if (fp32 and not MIXED[0]) else 53,
                   round_lim=Fr(2) ** (22 if (fp32 and not MIXED[0]) else 51), exactness=True, mant_of=MANT_OF[0])
    bad = side_obligations(m2, dom2, timeout)
    if bad:
        return bad
    for d, o in m2.exact_obl:
        r_, m = prove(o, dom2, timeout)
        if r_ != "proven":
            return dict(verdict=r_, why="exactness " + d)
    for j, e in enumerate(bytes_of(v % M)):
        r_, m = prove(m2.get(f"MK_b{j}") == z3.ToReal(e), dom2, timeout)
        if r_ != "proven":
            return dict(verdict=r_, why=f"key byte {j}", model=str(m)[:300])
    return dict(verdict="proven")


def check_byte_lemmas(spec, fp32, timeout):
    """Every next-frame byte cell (and the BP+4 / SP' query byte cells) gives the
    little-endian bytes of its word mod 2^32, for every word value in range."""
    res = {}
    cells = [(f, FIELDS[f], [f"NB_{f}_{j}" for j in range(4)], 0) for f in FIELDS
             if not (IO_MODE[0] and f == "STK")]
    if fp32:
        cells.append(("BP4", "BP4", [f"BP4_b{j}" for j in range(4)], 0))
    else:
        cells.append(("BP4", "W_BP", [f"BP4_b{j}" for j in range(4)], 4))
    if IO_MODE[0]:
        # the query bytes of the 16 byte reads: bytes of (word + offset)
        wl = (lambda w: w) if fp32 else (lambda w: {"AX": "W_AX", "BP": "W_BP", "SPN": "SPN"}[w])
        for tag, word, base in (("AX", "AX", 0), ("BP", "BP", 0), ("BP4", "BP", 4), ("SP", "SPN", 0)):
            for k in range(1, 4):
                cells.append((f"Q{tag}{k}", wl(word), [f"Q{tag}{k}_b{j}" for j in range(4)], base + k))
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


def bit_lemmas(model, W, fp32, which=("a", "b"), upto=32):
    """bit lanes == the operand's bits (fp64: of the word; fp32: of its bytes)."""
    goals = []
    src = {"a": "STK", "b": "AX"}
    for t in which:
        for i in range(upto):
            want = (W[src[t]] / (2 ** i)) % 2
            goals.append((f"bit{t}_{i}", model.get(f"bit{t}_{i}") == z3.ToReal(want)))
    return goals


def prove_chain(goals, ex, timeout):
    """Prove goals in order, each with the earlier ones as assumptions."""
    ex = list(ex)
    for name, g in goals:
        v, m = prove(g, ex, timeout)
        if v != "proven":
            return v, name, m
        ex.append(g)
    return "proven", None, ex


def cover_identity(timeout):
    """(addr + j) == (sp + k) (mod 2^32)  <=>  (sp - addr) mod 2^32 == (j - k) mod 2^32."""
    a, b = z3.Ints("addr spv")
    dom = [a >= 0, a < M, b >= 0, b < M]
    for k in range(4):
        for j in range(4):
            r, _ = prove(((a + j) % M == (b + k) % M) == ((b - a) % M == (j - k) % M), dom, timeout)
            if r != "proven":
                return r
    return "proven"


def stk_claims(spec, model, inp, W, ex, sp, stk, fp32, timeout, extra, div):
    """I/O builds: STK' bytes.  Lemmas on this op's cells: D0 = (SP' - addr) mod 2^32 and the
    value bytes; then the STK cells with those lanes substituted."""
    d0 = (sp["SP"] - sp["MA"]) % M
    mv = z3.IntVal(sp["MV"]) if isinstance(sp["MV"], int) else sp["MV"]
    lem = {}
    if fp32:
        lem["D0_lo"], lem["D0_hi"] = d0 % 65536, d0 / 65536
    else:
        lem["D0"] = d0
    for j, e in enumerate(bytes_of(mv)):
        lem[f"NB_MV_{j}"] = e
    for lane, want in lem.items():
        r, m = prove(model.get(lane) == z3.ToReal(want), ex, timeout)
        if r != "proven":
            return dict(verdict=r, why=f"STK lemma {lane}", model=str(m)[:300])
    outs = [f"NB_STK_{k}" for k in range(4)]
    u2, free = S.slice_units(spec, outs, stop=set(lem) | {f"RB_SP_{k}" for k in range(4)})
    inp2 = dict(inp)
    inp2.update({lane: z3.ToReal(want) for lane, want in lem.items()})
    m2 = S.Z3Model(spec, u2, inp2, abstract_prod=True)
    ex2 = list(extra) + prod_defs(m2, div, extra)
    for _, k, val in stk:
        r, m = prove(m2.get(f"NB_STK_{k}") == z3.ToReal(val), ex2, timeout)
        if r != "proven":
            return dict(verdict=r, why=f"STK byte {k}", model=str(m)[:300])
    r = cover_identity(timeout)
    return dict(verdict=r)


def check_generic(spec, units, inp, W, extra, op, n5, fp32, timeout, div):
    model = S.Z3Model(spec, units, inp, abstract_prod=True)
    ex = list(extra) + prod_defs(model, div, extra)
    if op.startswith("DIVDISPATCH_"):
        base = op.split("_", 1)[1]
        g, sp = claims_common(model, W, base, None, expect_ax=False, fp32=fp32)
        stk = [x for x in g if isinstance(x, tuple)]
        g = [x for x in g if not isinstance(x, tuple)]
        if stk:
            r = stk_claims(spec, model, inp, W, ex, sp, stk, fp32, timeout, extra, div)
            if r["verdict"] != "proven":
                return r
        g += [model.get(f"AXN_{h}") == model.get(f"{base}_{h}") for h in ("lo", "hi")]
        for c in g:
            v, m = prove(c, ex, timeout)
            if v != "proven":
                return dict(verdict=v, why="dispatch claims", model=str(m)[:300])
        return dict(verdict="proven")
    # round-tie / gate-integrality obligations are op-independent: proven once in
    # check_exactness with a symbolic opcode (which covers every concrete opcode)
    # Two-level proof: (1) intermediate lanes (operand bits; fp64 shifts: 2^n, 2^-n)
    # equal their specification, each proven separately on the real cells; (2) the
    # claims are proven on the slice cut at those lanes, with the specification
    # substituted (sound: by (1) the cut lanes carry exactly those values).
    lv1, lv2 = {}, {}
    if op in ("AND", "OR", "XOR", "LT", "GT", "LE", "GE", "EQ", "NE", "SHL", "SHR") or (
            SIGNED[0] and op in ("DIV", "MOD")):
        nb = 32 if (op in ("AND", "OR", "XOR") or (fp32 and op in ("SHL", "SHR"))) else 0
        for i in range(nb):
            lv1[f"bita_{i}"] = (W["STK"] / 2 ** i) % 2
            if op in ("AND", "OR", "XOR"):
                lv1[f"bitb_{i}"] = (W["AX"] / 2 ** i) % 2
        lv1["bita_31"] = (W["STK"] / 2 ** 31) % 2
        lv1["bitb_31"] = (W["AX"] / 2 ** 31) % 2
        if op in ("SHL", "SHR"):
            for i in range(5):
                lv1[f"bitb_{i}"] = (W["AX"] / 2 ** i) % 2
            if not fp32:
                lv2["PW_5"] = z3.RealVal(2 ** n5)
                lv2["PI_5"] = z3.RealVal(str(Fr(1, 2 ** n5)))
    if fp32:
        # fp32 explodes bits per byte: state each lemma on the byte (bit i of the word is
        # bit i%8 of byte i//8 -- a bit-vector tautology, bytes_bits_identity())
        for lane in list(lv1):
            t, i = lane[3], int(lane.split("_")[1])
            src = "GSTK" if t == "a" else "GAX"
            lv1[lane] = (z3.Int(f"{src}_b{i // 8}") / 2 ** (i % 8)) % 2
    for lane, want in lv1.items():
        v, m = prove(model.get(lane) == z3.ToReal(want), ex, timeout)
        if v != "proven":
            return dict(verdict=v, why=f"lemma {lane}", model=str(m)[:300])
    absbits = op in ("AND", "OR", "XOR") or (fp32 and op in ("SHL", "SHR"))
    xa = [z3.Int(f"xa{i}") for i in range(32)]
    xb = [z3.Int(f"xb{i}") for i in range(32)]
    if lv1:
        inp1 = dict(inp)
        for lane, want in lv1.items():
            inp1[lane] = z3.ToReal(want)
        if absbits:
            # bits as fresh 0/1 variables (each lane == its bit by the lemmas above); the
            # bit-form specification below is then related to the word ISA by BV identities
            for lane in lv1:
                t, i = lane[3], int(lane.split("_")[1])
                inp1[lane] = z3.ToReal((xa if t == "a" else xb)[i])
            if op in ("SHL", "SHR"):
                for i in range(5):
                    inp1[f"bitb_{i}"] = z3.RealVal((n5 >> i) & 1)
            extra = list(extra) + [z3.Or(x == 0, x == 1) for x in xa + xb]
        targets = [l for f in FIELDS.values() for l in ([f + "_lo", f + "_hi"] if fp32 else [f])]
        targets += ["STORE", "HALT_NEXT"] + (["BP4_lo", "BP4_hi"] if fp32 else [])
        if IO_MODE[0]:
            targets += ["PRT", "REQ"] + [f"NB_STK_{k}" for k in range(4)]
        targets = [l for l in targets if l in spec.lanes]
        u1, _ = S.slice_units(spec, targets, stop=set(lv1) | ({"Q0"} if a64(fp32) else set()))
        model = S.Z3Model(spec, u1, inp1, abstract_prod=True)
        ex = list(extra) + prod_defs(model, div, extra)
        for lane, want in lv2.items():
            v, m = prove(model.get(lane) == want, ex, timeout)
            if v != "proven":
                return dict(verdict=v, why=f"lemma {lane}", model=str(m)[:300])
        if lv2:
            inp2 = dict(inp1)
            inp2.update(lv2)
            u2, _ = S.slice_units(spec, targets, stop=set(lv1) | set(lv2) | {"Q0"})
            model = S.Z3Model(spec, u2, inp2, abstract_prod=True)
            ex = list(extra) + prod_defs(model, div, extra)
            if op == "SHR" and not fp32:
                # level 3: the floor cell, then substitute it
                a31 = (W["STK"] / 2 ** 31) % 2
                lv3 = {"SHRF": z3.ToReal(W["STK"] / 2 ** n5 - a31 * 2 ** (32 - n5))}
                for lane, want in lv3.items():
                    v, m = prove(model.get(lane) == want, ex, timeout)
                    if v != "proven":
                        return dict(verdict=v, why=f"lemma {lane}", model=str(m)[:300])
                inp3 = dict(inp2)
                inp3.update(lv3)
                u3, _ = S.slice_units(spec, targets, stop=set(lv1) | set(lv2) | set(lv3) | {"Q0"})
                model = S.Z3Model(spec, u3, inp3, abstract_prod=True)
                ex = list(extra) + prod_defs(model, div, extra)
    g, sp = claims_common(model, W, op, n5, expect_ax=(op not in ("MUL", "DIV", "MOD") and not absbits),
                          fp32=fp32)
    stk = [x for x in g if isinstance(x, tuple)]
    g = [x for x in g if not isinstance(x, tuple)]
    if stk:
        r = stk_claims(spec, model, inp, W, ex, sp, stk, fp32, timeout, extra, div)
        if r["verdict"] != "proven":
            return r
    if op in ("DIV", "MOD"):
        want = z3.If(div["b"] == 0, 0, div["q"] if op == "DIV" else div["r"])
        if SIGNED[0]:
            # c4.c signed division on the words: q, r are of the magnitudes (setup), the
            # quotient is negated when exactly one operand is negative, the remainder takes
            # the dividend's sign (signed_identity() ties this to SMT-LIB bvsdiv / bvsrem)
            sa, sb = W["STK"] >= 2 ** 31, W["AX"] >= 2 ** 31
            neg = z3.Xor(sa, sb) if op == "DIV" else sa
            mag = div["q"] if op == "DIV" else div["r"]
            want = z3.If(div["b"] == 0, 0, z3.If(neg, (M - mag) % M, mag))
            for c in g:                       # common claims (PC, SP, BP, memory row, STK')
                v, m = prove(c, ex, timeout)
                if v != "proven":
                    return dict(verdict=v, why="claims", model=str(m)[:400 if not MIXED[0] else 4000])
            # level 2: the unsigned corrector's outputs are the magnitude quotient/remainder
            # (b != 0) and bounded integers (b == 0, where the result is gated to 0); then the
            # sign-restore + wrap cells are checked on the slice cut at QV / RV
            zq, zr = z3.Int("zq_b0"), z3.Int("zr_b0")
            b0 = div["b"] == 0
            lane, want_l, z_ = ("QV", div["q"], zq) if op == "DIV" else ("RV", div["r"], zr)
            other = "RV" if op == "DIV" else "QV"
            tq = [l for f in FIELDS.values() for l in ([f + "_lo", f + "_hi"] if fp32 else [f])]
            tq = [l for l in tq + ["STORE", "HALT_NEXT"] + (["PRT", "REQ"] + [f"NB_STK_{k}" for k in range(4)]
                                                         if IO_MODE[0] else []) if l in spec.lanes]
            for va in (False, True):
                for vb in (False, True):
                    if DIV_SIGNS[0] is not None and (va, vb) not in DIV_SIGNS[0]:
                        continue
                    # per sign case the sign-bit lanes are constants (= bit 31 of the words,
                    # lemma lv1 above, which in this case is the constant va / vb)
                    inpc = dict(inp)
                    inpc.update({"bita_31": z3.RealVal(int(va)), "bitb_31": z3.RealVal(int(vb))})
                    uc, _ = S.slice_units(spec, [lane], stop={"bita_31", "bitb_31", "Q0"})
                    mc = S.Z3Model(spec, uc, inpc, abstract_prod=True)
                    exc = list(extra) + prod_defs(mc, div, extra) + [sa == va, sb == vb]
                    L_ = mc.get(lane)
                    for goal in (z3.Implies(z3.Not(b0), L_ == z3.ToReal(want_l)),
                                 z3.Implies(b0, z3.And(L_ == z3.ToReal(z3.ToInt(L_)), L_ >= 0,
                                                       L_ <= M))):
                        v, m = prove(goal, exc, timeout)
                        if v != "proven":
                            return dict(verdict=v, why=f"lemma {lane} (a<0={va}, b<0={vb})",
                                        model=str(m)[:300])
            # the other op's lane reaches AX' only through its dispatch gate, whose opcode
            # lane is the constant 0 here: any value (a free real) contributes 0
            lvq = {lane: z3.ToReal(z3.If(b0, z_, want_l)), other: z3.Real("free_" + other)}
            inpq = dict(inp)
            inpq.update({l: z3.ToReal(w_) for l, w_ in lv1.items()})
            inpq.update(lvq)
            uq, _ = S.slice_units(spec, tq, stop=set(lv1) | set(lvq) | {"Q0"})
            model = S.Z3Model(spec, uq, inpq, abstract_prod=True)
            ex = list(extra) + prod_defs(model, div, extra) + [0 <= zq, zq <= M, 0 <= zr, zr <= M]
            for va in (False, True):          # AX' claim per sign case (4 cases)
                for vb in (False, True):
                    if DIV_SIGNS[0] is not None and (va, vb) not in DIV_SIGNS[0]:
                        continue
                    case = [sa == va, sb == vb]
                    if CLAIM_SPLIT[0]:
                        negc = (va != vb) if op == "DIV" else va
                        v, m = claim_split(model, fp32, mag, b0, negc, ex + case, timeout)
                        if v != "proven":
                            return dict(verdict=v, why=f"claims split {m[0]} (signs a<0={va}, b<0={vb})",
                                        model=str(m[1])[:400])
                        continue
                    v, m = prove(word_claim(model, "AXN", want, fp32), ex + case, timeout)
                    if v != "proven":
                        return dict(verdict=v, why=f"claims (signs a<0={va}, b<0={vb})",
                                    model=str(m)[:400])
            return dict(verdict="proven", note="given check_recip on the magnitudes: q0 = "
                        "floor(|a|/|b|) + {-1,0,1}; claims per sign case")
        g.append(word_claim(model, "AXN", want, fp32))
        v, m = prove(z3.And(*g), ex, timeout)
        return dict(verdict=v, why=None if v == "proven" else "claims", model=str(m)[:400],
                    note="given check_recip: q0 = floor(a/b) + {-1,0,1}")
    if absbits:
        g = [c for c in g]                    # common claims (AX handled below)
        R = lambda e: z3.ToReal(e)
        if op in ("AND", "OR", "XOR"):
            rel = [z3.If(R(xa[i]) + R(xb[i]) - 1 > 0, R(xa[i]) + R(xb[i]) - 1, 0) for i in range(32)]
            def half(v, h):
                return sum((2 ** (i - 16 * h)) * v[i] for i in range(16 * h, 16 * h + 16))
            if fp32:
                for h, nm in ((0, "lo"), (1, "hi")):
                    A_, B_ = model.get(f"STK_{nm}"), model.get(f"AX_{nm}")
                    andh = half(rel, h)
                    want = {"AND": andh, "OR": A_ + B_ - andh, "XOR": A_ + B_ - 2 * andh}[op]
                    g.append(model.get(f"AXN_{nm}") == want)
            else:
                andv = sum((2 ** i) * rel[i] for i in range(32))
                A_, B_ = model.get("W_STK"), model.get("W_AX")
                want = {"AND": andv, "OR": A_ + B_ - andv, "XOR": A_ + B_ - 2 * andv}[op]
                g.append(model.get("AXN") == want)
            ident = bitwise_identities(timeout)
        else:                                  # fp32 SHL / SHR on abstract bits, count n5
            if op == "SHL":
                r = [R(xa[i - n5]) if i >= n5 else z3.RealVal(0) for i in range(32)]
            else:
                r = [R(xa[i + n5]) if i + n5 <= 31 else R(xa[31]) for i in range(32)]
            big = model.get("BIG32")
            for h, nm in ((0, "lo"), (1, "hi")):
                v = sum((2 ** (i - 16 * h)) * r[i] for i in range(16 * h, 16 * h + 16))
                bigv = 0 if op == "SHL" else R(xa[31]) * 65535
                g.append(model.get(f"AXN_{nm}") == z3.If(big == 1, bigv, v))
            g.append(big == z3.ToReal(z3.If(W["AX"] >= 32, 1, 0)))
            ident = shift_identity(op, n5, timeout)
        for c in g:
            v, m = prove(c, ex, timeout)
            if v != "proven":
                return dict(verdict=v, why="claims", model=str(m)[:400 if not MIXED[0] else 4000])
        if fp32 and ident == "proven":
            ident = bytes_bits_identity(timeout)
        return dict(verdict=ident, note="lanes == operand bits (lemmas); cell == bit-form "
                    "spec on abstract bits; bit-form == ISA (BV identities)")
    if op in ("AND", "OR", "XOR"):
        for c in g:
            v, m = prove(c, ex, timeout)
            if v != "proven":
                return dict(verdict=v, why="claims", model=str(m)[:400 if not MIXED[0] else 4000])
        return dict(verdict=bitwise_identities(timeout),
                    note="cell == relu-bit form; relu-bit form == a&b; OR/XOR identities (BV)")
    if op == "MUL":
        # The products are kept as uninterpreted variables v = G*up; each is matched to
        # its operand pair by proving G and up equal the expected linear forms; the claim
        # is then linear in the v's, and the schoolbook identity is proven in bit-vectors.
        ai = [z3.Int(f"GSTK_b{i}") for i in range(4)]
        bi = [z3.Int(f"GAX_b{j}") for j in range(4)]
        if not a64(fp32):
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
        if not a64(fp32):
            want = sum(z3.ToInt(pv[(i, j)]) * 256 ** (i + j) for (i, j) in pairs) % M
        else:
            want = (z3.ToInt(pv["ll"]) + 65536 * ((z3.ToInt(pv["lh"]) + z3.ToInt(pv["hl"])) % 65536)) % M
        # products are integers in their exact range (float certificate)
        for key, (x, y) in pairs.items():
            ex.append(pv[key] == z3.ToReal(z3.ToInt(pv[key])))
            ex.append(z3.And(pv[key] >= 0, pv[key] <= (65535 * 65535 if a64(fp32) else 255 * 255)))
        if not a64(fp32):
            col = [sum(z3.ToInt(pv[(i, j)]) for (i, j) in pairs if i + j == k) for k in range(4)]
            chain = []
            for k in range(4):
                Sk = sum(col[i] * 256 ** i for i in range(k + 1))
                chain.append((f"MR_{k}", model.get(f"MR_{k}") == z3.ToReal((Sk / 256 ** k) % 256)))
            vv, name, mm = prove_chain(chain, ex, timeout)
            if vv != "proven":
                return dict(verdict=vv, why=f"lemma {name}", model=str(mm)[:300])
            ex = mm
        g.append(word_claim(model, "AXN", want, fp32))
        v, m = prove(z3.And(*g), ex, timeout)
        if v != "proven":
            return dict(verdict=v, why="claims", model=str(m)[:400 if not MIXED[0] else 4000])
        v2_ = mul_identity(not a64(fp32), timeout)
        return dict(verdict=v2_, note="cell == schoolbook formula over its products; "
                                      "formula == a*b mod 2^32 (Z3 ring identity + LIA)")
    for c in g:
        v, m = prove(c, ex, timeout)
        if v != "proven":
            return dict(verdict=v, why="claims", model=str(m)[:400 if not MIXED[0] else 4000])
    return dict(verdict="proven")


def bitwise_identities(timeout):
    """BV: for 32-bit a, b: sum_i 2^i max(0, a_i + b_i - 1) == a & b, and the OR/XOR
    identities (in 34-bit arithmetic, no wrap)."""
    a, b = z3.BitVec("a", 34), z3.BitVec("b", 34)
    dom = [z3.Extract(33, 32, a) == 0, z3.Extract(33, 32, b) == 0]
    bitsum = sum(z3.If(z3.ZeroExt(1, z3.Extract(i, i, a)) + z3.ZeroExt(1, z3.Extract(i, i, b)) == 2,
                       z3.BitVecVal(2 ** i, 34), z3.BitVecVal(0, 34)) for i in range(32))
    r = [prove(bitsum == (a & b), dom, timeout)[0],
         prove((a | b) == a + b - (a & b), dom, timeout)[0],
         prove((a ^ b) == a + b - 2 * (a & b), dom, timeout)[0]]
    return "proven" if all(x == "proven" for x in r) else "unknown"


def bytes_bits_identity(timeout):
    a = z3.BitVec("a", 32)
    goals = [z3.Extract(i, i, a) == z3.Extract(i % 8, i % 8, z3.Extract(8 * (i // 8) + 7, 8 * (i // 8), a))
             for i in range(32)]
    return prove(z3.And(*goals), (), timeout)[0]


def shift_identity(op, n, timeout):
    """BV: the bit-form shift (bits moved by n, sign fill for SHR) equals the ISA shift
    for count n (0 <= n < 32)."""
    a = z3.BitVec("a", 32)
    bit = lambda i: z3.ZeroExt(31, z3.Extract(i, i, a))
    if op == "SHL":
        form = sum((bit(i - n) << i) for i in range(n, 32)) if n < 32 else z3.BitVecVal(0, 32)
        isa_ = a << n
    else:
        form = sum((bit(min(i + n, 31)) << i) for i in range(32))
        isa_ = a >> n                      # arithmetic shift in Z3 BV
    return prove(form == isa_, (), timeout)[0]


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
        return dict(verdict=v, why="claims", model=str(m)[:400 if not MIXED[0] else 4000])
    return dict(verdict="proven", note="given check_recip: q0 in floor(a/b)+{-1,0,1}")


def check_signed_magnitudes32(spec, timeout):
    """Signed fp32 build: the divider's inputs are the operands' magnitudes.  On the real
    cells, every fp op exact (obligations of each slice), per sign case (the sign-bit lanes
    bita_31 / bitb_31 are bit 31 of the operand words -- the bit-explosion lemma of the base
    build -- so they are the constant s in the case x >= 2^31 <=> s = 1):
      (1) DB_lo + 2^16 DB_hi == |AX| and DA_lo + 2^16 DA_hi == |STK|, all halves in [0, 2^16)
          (|x| = x if x < 2^31 else 2^32 - x);
      (2) dbit_i == bit i of DA_lo + 2^16 DA_hi for every pair of halves in [0, 2^16).
    (1) + (2): dbit_i == bit i of |STK|."""
    lo, hi = z3.Int("m_lo"), z3.Int("m_hi")
    rng = [0 <= lo, lo < 65536, 0 <= hi, hi < 65536]
    x = lo + 65536 * hi
    for src, sbit, tag in (("STK", "bita_31", "DA"), ("AX", "bitb_31", "DB")):
        for sv in (0, 1):
            rin = {f"{src}_lo": z3.ToReal(lo), f"{src}_hi": z3.ToReal(hi), sbit: z3.RealVal(sv)}
            sub, free = S.slice_units(spec, [f"{tag}_lo", f"{tag}_hi"], stop=set(rin))
            if set(free) - set(rin):
                return dict(verdict="unknown", why=f"{tag} inputs {sorted(set(free) - set(rin))[:4]}")
            model = S.Z3Model(spec, sub, rin, gran={l: Fr(1) for l in rin}, mant=24,
                              round_lim=Fr(2) ** 22, exactness=True)
            model.obligations += [(d, o) for d, o in model.exact_obl]
            case = rng + [x >= 2 ** 31] if sv else rng + [x < 2 ** 31]
            bad = side_obligations(model, case, timeout)
            if bad:
                bad["why"] = f"magnitudes {tag} s={sv}: " + bad["why"]
                return bad
            mag = (M - x) if sv else x
            for h, want in (("lo", mag % 65536), ("hi", mag / 65536)):
                v, m = prove(model.get(f"{tag}_{h}") == z3.ToReal(want), case, timeout)
                if v != "proven":
                    return dict(verdict=v, why=f"magnitude lemma {tag}_{h} s={sv}", model=str(m)[:300])
    rin = {"DA_lo": z3.ToReal(lo), "DA_hi": z3.ToReal(hi)}
    targets = [f"dbit_{i}" for i in range(32)]
    sub, free = S.slice_units(spec, targets, stop=set(rin))
    if set(free) - set(rin):
        return dict(verdict="unknown", why=f"dbit inputs {sorted(set(free) - set(rin))[:4]}")
    model = S.Z3Model(spec, sub, rin, gran={l: Fr(1) for l in rin}, mant=24,
                      round_lim=Fr(2) ** 22, exactness=True)
    model.obligations += [(d, o) for d, o in model.exact_obl]
    bad = side_obligations(model, rng, timeout)
    if bad:
        bad["why"] = "dbits: " + bad["why"]
        return bad
    for i in range(32):
        want = (lo / 2 ** i) % 2 if i < 16 else (hi / 2 ** (i - 16)) % 2
        v, m = prove(model.get(f"dbit_{i}") == z3.ToReal(want), rng, timeout)
        if v != "proven":
            return dict(verdict=v, why=f"magnitude bit lemma dbit_{i}", model=str(m)[:300])
    return dict(verdict="proven")


def neg_halves(lo, hi):
    """16-bit halves of (2^32 - (lo + 2^16 hi)) mod 2^32, linear in (lo, hi) by cases."""
    nlo = z3.If(lo == 0, 0, 65536 - lo)
    nhi = z3.If(lo == 0, z3.If(hi == 0, 0, 65536 - hi), 65535 - hi)
    return nlo, nhi


def neg_halves_identity(timeout):
    """neg_halves == the div/mod statement of the signed claim, for all halves."""
    lo, hi = z3.Int("nh_lo"), z3.Int("nh_hi")
    dom = [0 <= lo, lo < 65536, 0 <= hi, hi < 65536]
    s = (M - (lo + 65536 * hi)) % M
    nlo, nhi = neg_halves(lo, hi)
    return prove(z3.And(nlo == s % 65536, nhi == s / 65536), dom, timeout)[0]


def check_div32(spec, units, inp, W, extra, op, timeout):
    """fp32 DIV/MOD = 32 restoring long-division rounds.
    Per round i (all 32 checked on the real cells): from a normalised remainder r < b
    (halves) and dividend bit a_{31-i}, the round's cells give ge = [2r + bit >= b] and
    the normalised r' = 2r + bit - ge*b (so again r' < b).  Induction over the rounds
    gives q = sum_i ge_i 2^(31-i), r = r_32 (restoring division).  The assembly cells
    are then proven: DIV = (b == 0 ? 0 : q) and MOD = (b == 0 ? 0 : r_32) in halves."""
    sgn = SIGNED[0]
    if sgn and "rounds" in DIV_PARTS[0]:
        r = check_signed_magnitudes32(spec, timeout)
        if r["verdict"] != "proven":
            return r
    dbit = "dbit_{}" if sgn else "bita_{}"
    dlo_l, dhi_l = ("DB_lo", "DB_hi") if sgn else ("AX_lo", "AX_hi")
    sel_all = sorted([u for L in spec.sub[1::2] for u in L if u.role == "div_sel"],
                     key=lambda u: int(u.name.split("#")[1]))
    assert len(sel_all) == 4 * 32, len(sel_all)
    rounds = [sel_all[4 * i:4 * i + 4] for i in range(32)]
    rlo, rhi, bit = z3.Int("rlo"), z3.Int("rhi"), z3.Int("bit")
    blo, bhi = z3.Int("blo"), z3.Int("bhi")
    b = blo + 65536 * bhi
    r = rlo + 65536 * rhi
    base = [0 <= rlo, rlo < 65536, 0 <= rhi, rhi < 65536, 0 <= blo, blo < 65536,
            0 <= bhi, bhi < 65536, z3.Or(bit == 0, bit == 1)]
    ge_lanes, prev = [], None
    for i, sel in enumerate(rounds):
        ge_l = sel[0].gw[0][0]
        lo_l, hi_l = sel[0].out[0][0], sel[2].out[0][0]
        assert sel[1].out[0][0] == lo_l and sel[3].out[0][0] == hi_l
        bitlane = dbit.format(31 - i)
        if "rounds" not in DIV_PARTS[0]:
            # smoke/debug only (--div-parts): main() refuses PROVEN unless all parts ran
            ge_lanes.append(ge_l)
            prev = (lo_l, hi_l)
            continue
        stop = {bitlane, dlo_l, dhi_l} | (set(prev) if prev else set())
        sub, free = S.slice_units(spec, [lo_l, hi_l, ge_l], stop=stop)
        rin = {bitlane: z3.ToReal(bit), dlo_l: z3.ToReal(blo), dhi_l: z3.ToReal(bhi)}
        if prev:
            rin[prev[0]], rin[prev[1]] = z3.ToReal(rlo), z3.ToReal(rhi)
        unknown = set(free) - set(rin)
        if unknown:
            return dict(verdict="unknown", why=f"round {i}: unexpected inputs {sorted(unknown)[:4]}")
        model = S.Z3Model(spec, sub, rin, gran={l: Fr(1) for l in rin}, mant=24,
                          round_lim=Fr(2) ** 22, exactness=True)
        ex = list(base) + ([z3.And(rlo == 0, rhi == 0)] if i == 0 else []) + [z3.Or(b == 0, r < b)]
        # b == 0 is excluded from the remainder hypothesis; there r' = 2r + bit stays
        # below 2^32 (it is a prefix of a), so the exactness obligations also hold
        model.obligations += [(d, o) for d, o in model.exact_obl]
        bad = side_obligations(model, ex, timeout)
        if bad:
            bad["round"] = i
            return bad
        rp = 2 * r + bit
        # two-level: the round's two floor cells are floors (lemmas, stated as the floor
        # inequalities), then the selection cells are checked with those lanes replaced by
        # integers satisfying them; goals avoid div/mod: lo + 2^16 hi == r', 0 <= lo < 2^16
        tpl = [u for u in sub if u.role == "div_tp"]
        ttl = [u for u in sub if u.role == "div_tt"]
        assert len(tpl) == 1 and len(ttl) == 1, (len(tpl), len(ttl))
        tp_l, tt_l = tpl[0].out[0][0], ttl[0].out[0][0]
        tpv, ttv = z3.Int(f"tp{i}"), z3.Int(f"tt{i}")
        xs = {tp_l: (tpv, 2 * rlo + bit), tt_l: (ttv, 2 * rlo + bit - blo)}
        for lane, (var, xval) in xs.items():
            lane_e = model.get(lane)
            fl = z3.And(65536 * lane_e <= z3.ToReal(xval), z3.ToReal(xval) < 65536 * lane_e + 65536,
                        lane_e == z3.ToReal(z3.ToInt(lane_e)))
            v, m = prove(fl, ex, timeout)
            if v != "proven":
                return dict(verdict=v, why=f"round {i} floor lemma", model=str(m)[:300])
        rin2 = dict(rin)
        rin2.update({lane: z3.ToReal(var) for lane, (var, _) in xs.items()})
        sub2, _ = S.slice_units(spec, [lo_l, hi_l, ge_l], stop=stop | set(xs))
        model = S.Z3Model(spec, sub2, rin2)
        ex = ex + [z3.And(65536 * var <= xval, xval < 65536 * var + 65536) for var, xval in xs.values()]
        for cond, gev in ((rp >= b, 1), (rp < b, 0)):
            rn = rp - gev * b
            lo_e, hi_e = model.get(lo_l), model.get(hi_l)
            goals = [model.get(ge_l) == gev,
                     z3.Implies(b > 0, z3.And(lo_e + 65536 * hi_e == z3.ToReal(rn),
                                              lo_e >= 0, lo_e < 65536))]
            for g_ in goals:
                v, m = prove(g_, ex + [cond], timeout)
                if v != "proven":
                    return dict(verdict=v, why=f"round {i} (ge={gev})", model=str(m)[:300])
        ge_lanes.append(ge_l)
        prev = (lo_l, hi_l)
    # assembly: quotient bits -> halves; final remainder; b == 0 -> 0
    # (signed build: per sign case, the sign-bit lanes are the constants sa, sb)
    gs = [z3.Int(f"ge{i}") for i in range(32)]
    flo0, fhi0 = z3.Int("flo"), z3.Int("fhi")
    stop = set(ge_lanes) | set(prev) | {"AX_lo", "AX_hi"} | ({"bita_31", "bitb_31"} if sgn else set())
    outs = ["DIV_lo", "DIV_hi", "MOD_lo", "MOD_hi"]
    sub, free = S.slice_units(spec, outs, stop=stop)
    cases = ((0, 0), (0, 1), (1, 0), (1, 1)) if sgn else ((0, 0),)
    for sa_, sb_ in cases if "assembly" in DIV_PARTS[0] else ():
        flo, fhi = flo0, fhi0
        rin = {l: z3.ToReal(gs[i]) for i, l in enumerate(ge_lanes)}
        rin.update({prev[0]: z3.ToReal(flo), prev[1]: z3.ToReal(fhi),
                    "AX_lo": z3.ToReal(blo), "AX_hi": z3.ToReal(bhi)})
        if sgn:
            rin.update({"bita_31": z3.RealVal(sa_), "bitb_31": z3.RealVal(sb_)})
        if set(free) - set(rin):
            return dict(verdict="unknown", why=f"assembly inputs {sorted(set(free) - set(rin))[:4]}")
        model = S.Z3Model(spec, sub, rin, gran={l: Fr(1) for l in rin}, mant=24,
                          round_lim=Fr(2) ** 22, exactness=True)
        model.obligations += [(d, o) for d, o in model.exact_obl]
        ex = [z3.Or(g_ == 0, g_ == 1) for g_ in gs] + [0 <= blo, blo < 65536, 0 <= bhi, bhi < 65536,
                                                      0 <= flo, flo < 65536, 0 <= fhi, fhi < 65536]
        bad = side_obligations(model, ex, timeout)
        if bad:
            bad["why"] = f"assembly (signs {sa_},{sb_}) " + bad["why"]
            return bad
        qlo = sum(gs[i] * 2 ** (31 - i) for i in range(32) if 31 - i < 16)
        qhi = sum(gs[i] * 2 ** (31 - i - 16) for i in range(32) if 31 - i >= 16)
        z = (blo + bhi == 0)
        # The goals are stated in linear arithmetic (no div/mod on the 32-term quotient sum:
        # the previous (M - qv) % M, sq % 65536, sq / 65536 form timed out at 900 s per goal
        # on the signed builds).  The halves of the two's-complement negation, neg_halves,
        # are proven equal to that div/mod form once, for all halves (neg_halves_identity).
        # Each goal is proven per b-case (b == 0 / b != 0) so the div_zero gate is constant.
        if sgn:
            # signed: q, r here are of the magnitudes (rounds read |a| bits and |b| halves:
            # check_signed_magnitudes32); q negated when exactly one operand is negative, r
            # takes the dividend's sign; b == 0 (AX halves 0) -> 0
            if sa_ + sb_ == 1:
                # negative control: the un-negated quotient must be refuted in this case
                v, _ = prove(model.get("DIV_lo") == z3.ToReal(qlo), ex + [z3.Not(z)], timeout)
                if v != "cex":
                    return dict(verdict="unknown",
                                why=f"assembly negative control (signs {sa_},{sb_}) gave {v}")
                qlo, qhi = neg_halves(qlo, qhi)
            if sa_ == 1:
                flo, fhi = neg_halves(flo, fhi)
        want = {"DIV_lo": qlo, "DIV_hi": qhi, "MOD_lo": flo, "MOD_hi": fhi}
        for zc in (z, z3.Not(z)):
            for lane, w_ in want.items():
                g_ = model.get(lane) == z3.ToReal(z3.If(z, 0, w_))
                v, m = prove(g_, ex + [zc], timeout)
                if v != "proven":
                    return dict(verdict=v, why=f"assembly (signs {sa_},{sb_}) {lane} b0={zc}",
                                model=str(m)[:300])
    if sgn and "assembly" in DIV_PARTS[0]:
        v = neg_halves_identity(timeout)
        if v != "proven":
            return dict(verdict=v, why="negation-halves identity")
    if "dispatch" not in DIV_PARTS[0]:
        return dict(verdict="proven", partial=sorted(DIV_PARTS[0]))
    # dispatch of DIV/MOD into AX' and the rest of the frame (generic claims)
    r = check_generic(spec, units, inp, W, extra, "DIVDISPATCH_" + op, None, True, timeout, {})
    if r["verdict"] != "proven":
        return r
    return dict(verdict="proven", rounds=32,
                note="32 rounds each proven for every normalised r < b; assembly proven; "
                     "q, r by induction over the rounds (restoring division)")


if __name__ == "__main__":
    raise SystemExit(main())
