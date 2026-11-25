"""Premise P_SP of the optional live-set rule R_SP, checked exhaustively on a reference run.

P_SP: no step reads a stack byte b (min SP seen <= b < stack_hi) that has been below SP at
some moment since b was last written.  Reads are every byte a frame's tokens depend on:
LI/LC at AX, binary ops and SI/SC at the old SP, LEV at the old BP (+8), and the STK
register (the word at the new SP) that EVERY frame emits.

    python3 check_psp.py --src oneliner [--src loop ...]
"""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from c4_min import isa                                     # noqa: E402
from c4_min import selfhost_05b as SH                      # noqa: E402
from c4_min.run_selfhost_05b import SRCS                   # noqa: E402

BIN = {isa.ADD, isa.SUB, isa.MUL, isa.DIV, isa.MOD, isa.SHL, isa.SHR, isa.OR, isa.XOR, isa.AND,
       isa.EQ, isa.NE, isa.LT, isa.GT, isa.LE, isa.GE, isa.SI, isa.SC}


def check(code, stack_hi=0x400008, max_steps=10**8):
    ax = 0; sp = bp = SH.SEED_SP; min_sp = 0xFFFFFFFF   # over emitted frames (driver's rule)
    popped = {}                       # byte -> True if below SP since last write
    viol = []
    n = 0
    for st in SH.ref_stream(code, max_steps):
        n += 1
        op = st["op"]
        reads = []
        if op == isa.LI:
            reads = range(ax, ax + 4)
        elif op == isa.LC:
            reads = [ax]
        elif op in BIN:
            reads = range(sp, sp + 4)
        elif op == isa.LEV:
            reads = range(bp, bp + 8)
        new_sp = st["sp"]
        lo = min(min_sp, new_sp)

        def bad(bs, when):
            for b in bs:
                b &= 0xFFFFFFFF
                if b < stack_hi and popped.get(b):          # only written bytes have entries
                    viol.append(dict(step=n, op=isa.NAMES.get(op, op), byte=b, read=when))
        bad(reads, "operand")                                # data reads precede the store
        if st["mrow"] is not None:
            for j in range(st["width"]):
                b = (st["mrow"][0] + j) & 0xFFFFFFFF
                popped[b] = lo <= b < new_sp
        if new_sp > sp:
            for b in range(max(sp, lo), new_sp):
                if b in popped:
                    popped[b] = True
        if op != isa.ENT or code[st["ipc"]].imm != 0:        # ENT 0 emits STK = old BP
            bad(range(new_sp, new_sp + 4), "STK")
        if len(viol) >= 20:
            return n, viol
        min_sp = min(min_sp, new_sp)
        ax, sp, bp = st["ax"], new_sp, st["bp"]
    return n, viol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="*", default=list(SRCS))
    a = ap.parse_args()
    ok = True
    for name in a.src:
        code, _m, _i = SH.compiler_image(SRCS[name][0])
        n, v = check(code)
        ok &= not v
        print(json.dumps(dict(src=name, steps=n, violations=len(v), first=v[:5])))
    print("PROOF_RESULT:", "PROVEN P_SP holds on every step" if ok else "REFUTED P_SP violated")


if __name__ == "__main__":
    main()
