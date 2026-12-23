"""TEST (sampled, not a proof): the reference VM of the composition theorem
(analysis/composition/FrameCompose.lean: `ref`, `refFrame`, `refHalt`, built from an abstract
`core`) instantiated with `core` := check_alu.spec_step (the specification the Z3 step-core
proofs are stated against) reproduces validate_autonomous_corpus88.reference frame for frame.
*[draft -- AI-written, pending review]*  docs/COMPOSITION_THEOREM.md (trust item T-REF).

The Lean model is transcribed here literally:
  vmOut   o  = core ins pc ax sp bp mem[sp] mem[ax] mem[bp] mem[bp + 4]
  vmNext     = registers of o; mem' = mem[ma := mv] if o.store
  frameOf    = (pc', ax', sp', bp', stk = mem'[sp'], store, ma, mv)
and `core` evaluates check_alu.spec_step on concrete integers (z3.simplify), with the MUL / DIV /
MOD results the step-core claims use (a*b mod 2^32; unsigned floor quotient / remainder, 0 for a
zero divisor).  Programs: every binary opcode on every pair of the battery's edge operands, the
battery's memory / call / branch programs, random operand pairs.

Prints PROOF_RESULT: PROVEN (reported as PASS: method TEST) | REFUTED <first difference>.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import z3

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from c4_min import isa  # noqa: E402
from c4_min import validate_autonomous_corpus88 as V  # noqa: E402
from c4_min.minparam_frames import battery as B  # noqa: E402
from c4_min.minparam_frames import codec as C  # noqa: E402
from c4_min.minparam_frames.fp64 import OPS  # noqa: E402
from c4_min.minparam_frames.proofs import check_alu as CA  # noqa: E402

M = 2 ** 32
NAME = {v: k for k, v in OPS.items()}


def conc(e):
    if e is None or isinstance(e, int):
        return e
    v = z3.simplify(e)
    assert z3.is_int_value(v), v
    return v.as_long()


def core(op, imm, pc, ax, sp, bp, stk, rd_ax, rd_bp, rd_bp4):
    name = NAME[op]
    R = {k: z3.IntVal(v) for k, v in dict(PC=pc, AX=ax, SP=sp, BP=bp, STK=stk, IMM=imm % M,
                                          RD_AX=rd_ax, RD_BP=rd_bp, RD_BP4=rd_bp4).items()}
    out = CA.spec_step(name, R, n5=ax % 32)
    o = {k: conc(v) for k, v in out.items()}
    if name == "MUL":
        o["AX"] = (stk * ax) % M
    elif name == "DIV":
        o["AX"] = stk // ax if ax else 0
    elif name == "MOD":
        o["AX"] = stk % ax if ax else 0
    return o


def lean_ref(code, max_steps):
    """FrameCompose.ref / refFrame / refHalt, literally"""
    pc = ax = 0
    sp = bp = C.SP_INIT
    mem = {}
    rd = lambda a: mem.get(a % M, 0)
    frames = []
    for _ in range(max_steps):
        ins = code[pc]
        o = core(int(ins.op), int(ins.imm), pc, ax, sp, bp, rd(sp), rd(ax), rd(bp), rd((bp + 4) % M))
        if o["STORE"]:
            mem[o["MA"]] = o["MV"]
        pc, ax, sp, bp = o["PC"], o["AX"], o["SP"], o["BP"]
        frames.append(dict(pc=pc, ax=ax, sp=sp, bp=bp, stk=rd(sp),
                           mrow=(o["MA"], o["MV"]) if o["STORE"] else None, halt=o["HALT"]))
        if o["HALT"]:
            break
    return frames


def main():
    rng = random.Random(11)
    progs = []
    for op in B.BINOPS:
        for a in B.EDGE:
            for b in B.EDGE:
                progs.append((f"{op}({a:#x},{b:#x})", B.binprog(op, a, b)))
        for _ in range(60):
            a, b = rng.getrandbits(32), rng.getrandbits(rng.choice([3, 6, 16, 32]))
            progs.append((f"{op}({a:#x},{b:#x})", B.binprog(op, a, b)))
    progs += list(B.micro().items())
    progs.append(("nop", [B.I("NOP"), B.I("IMM", 4), B.I("NOP"), B.I("HALT")]))
    steps = 0
    seen = set()
    for name, code in progs:
        ref = V.reference(code, 400, C.SP_INIT, signed_divmod=False)
        assert ref["status"] == "halted", (name, ref["status"])
        mine = lean_ref(code, 400)
        if len(mine) != len(ref["trace"]):
            print("PROOF_RESULT: REFUTED", name, "length", len(mine), len(ref["trace"]))
            return 1
        for k, (a, b) in enumerate(zip(mine, ref["trace"])):
            for f in ("pc", "ax", "sp", "bp", "stk", "mrow", "halt"):
                if a[f] != b[f]:
                    print("PROOF_RESULT: REFUTED", name, "step", k, f, a[f], b[f])
                    return 1
            seen.add(int(b["op"]))
            steps += 1
    wired = {OPS[o] for o in CA.ALL_OPS}
    missing = sorted(NAME[o] for o in wired - seen)
    print(f"PROOF_RESULT: PROVEN TEST (sampled): FrameCompose reference model with core = "
          f"check_alu.spec_step equals validate_autonomous_corpus88.reference on {len(progs)} programs, "
          f"{steps} steps, every frame field (pc, ax, sp, bp, stk, store row, halt); opcodes exercised "
          f"{len(seen & wired)}/30" + (f" (not exercised: {','.join(missing)})" if missing else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
