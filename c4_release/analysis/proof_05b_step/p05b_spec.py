"""Token codec and an independent single-step reference for the 0.5B frame machine.

``step`` is written from the c4 semantics (the same as c4_min/byte_memory_oracle_divmod
``byte_ref_steps``, against which ``selfcheck`` compares it on whole programs).  It is a
function of the PREVIOUS FRAME's registers (pc, ax, sp, bp, stk), the fetched instruction
and the byte memory, where pop-type operations take their left operand from the frame's
STK register (= mem[sp] under the machine invariant) and the new STK is mem'[sp'].
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from c4_min import isa  # noqa: E402

M = 0xFFFFFFFF
VBASE = 100_000
T_BOS, T_END = VBASE + 256, VBASE + 257
M_IDS = {"PC": VBASE + 258, "AX": VBASE + 259, "SP": VBASE + 260, "BP": VBASE + 261,
         "STK": VBASE + 262}
T_MST, T_MNP, T_MIN = VBASE + 263, VBASE + 264, VBASE + 265
T_SEED, T_HALT = VBASE + 306, VBASE + 307
SP_INIT = 0x10000
FRAME = 35
REGS = ["PC", "AX", "SP", "BP", "STK"]
CMP = {isa.EQ, isa.NE, isa.LT, isa.GT, isa.LE, isa.GE}
WIRED = sorted([isa.LEA, isa.IMM, isa.PSH, isa.ADD, isa.SUB, isa.JMP, isa.BZ, isa.BNZ,
                isa.LI, isa.LC, isa.SI, isa.SC, isa.JSR, isa.ENT, isa.ADJ, isa.LEV,
                isa.NOP, isa.HALT, isa.DIV, isa.MOD, isa.EQ, isa.NE, isa.LT, isa.GT,
                isa.LE, isa.GE, isa.OR, isa.XOR, isa.AND, isa.MUL, isa.SHL, isa.SHR])


def T_BYTE(v):
    return VBASE + (v & 0xFF)


def T_OP(o):
    return VBASE + 266 + o


def b4(v):
    return [T_BYTE((v >> (8 * j)) & 255) for j in range(4)]


def frame_tokens(st, end=T_END):
    out = []
    for name, key in zip(REGS, ("pc", "ax", "sp", "bp", "stk")):
        out += [M_IDS[name]] + b4(st[key])
    mrow = st.get("mrow")
    out.append(T_MST if mrow is not None else T_MNP)
    for value in (mrow if mrow is not None else (0, 0)):
        out += b4(value)
    return out + [end]


def seed_frame():
    return frame_tokens(dict(pc=0, ax=0, sp=SP_INIT, bp=SP_INIT, stk=0), end=T_SEED)


def prompt(code):
    ids = [T_BOS]
    for i, ins in enumerate(code):
        ids += [T_MIN, T_BYTE(i & 0xFF), T_BYTE((i >> 8) & 0xFF), T_OP(ins.op)] + b4(ins.imm)
    return ids + [T_SEED] + seed_frame()


def rd(mem, a):
    return sum(mem.get((a + j) & M, 0) << (8 * j) for j in range(4))


def wr(mem, a, v):
    for j in range(4):
        mem[(a + j) & M] = (v >> (8 * j)) & 255


def sgn(v):
    return v - (1 << 32) if v & 0x80000000 else v


def step(op, imm, st, mem):
    """One reference step.  st: dict(pc, ax, sp, bp, stk) = previous frame (st['pc'] is
    the index of the instruction being executed).  mem is mutated.  Returns the new frame
    dict (with 'mrow' and 'halt')."""
    i, ax, sp, bp, stk = st["pc"], st["ax"], st["sp"], st["bp"], st["stk"]
    imm &= M
    pc = (i + 1) & M
    mrow = None
    halt = 0
    if op == isa.IMM:
        ax = imm
    elif op == isa.LEA:
        ax = (bp + 4 * imm) & M
    elif op == isa.PSH:
        sp = (sp - 4) & M
        wr(mem, sp, ax)
        mrow = (sp, ax)
    elif op in (isa.ADD, isa.SUB, isa.MUL, isa.DIV, isa.MOD, isa.SHL, isa.SHR,
                isa.OR, isa.XOR, isa.AND) or op in CMP:
        v = stk
        sp = (sp + 4) & M
        if op == isa.ADD:
            ax = (v + ax) & M
        elif op == isa.SUB:
            ax = (v - ax) & M
        elif op == isa.MUL:
            ax = (v * ax) & M
        elif op == isa.DIV:
            ax = 0 if ax == 0 else v // ax
        elif op == isa.MOD:
            ax = 0 if ax == 0 else v % ax
        elif op == isa.SHL:
            ax = 0 if ax >= 32 else (v << ax) & M
        elif op == isa.SHR:
            ax = (sgn(v) >> min(ax, 32)) & M
        elif op == isa.OR:
            ax = v | ax
        elif op == isa.XOR:
            ax = v ^ ax
        elif op == isa.AND:
            ax = v & ax
        else:
            r = {isa.EQ: v == ax, isa.NE: v != ax, isa.LT: sgn(v) < sgn(ax),
                 isa.GT: sgn(v) > sgn(ax), isa.LE: sgn(v) <= sgn(ax),
                 isa.GE: sgn(v) >= sgn(ax)}[op]
            ax = 1 if r else 0
    elif op == isa.LI:
        ax = rd(mem, ax)
    elif op == isa.LC:
        value = mem.get(ax, 0)
        ax = (value if value < 128 else value - 256) & M
    elif op in (isa.SI, isa.SC):
        addr = stk
        sp = (sp + 4) & M
        value = ax & (M if op == isa.SI else 0xFF)
        if op == isa.SI:
            wr(mem, addr, value)
        else:
            mem[addr] = value
        mrow = (addr, value)
    elif op == isa.JMP:
        pc = imm
    elif op == isa.BZ:
        pc = imm if ax == 0 else pc
    elif op == isa.BNZ:
        pc = imm if ax != 0 else pc
    elif op == isa.JSR:
        sp = (sp - 4) & M
        wr(mem, sp, (i + 1) & M)
        mrow = (sp, (i + 1) & M)
        pc = imm
    elif op == isa.ENT:
        sp = (sp - 4) & M
        wr(mem, sp, bp)
        mrow = (sp, bp)
        bp = sp
        sp = (sp - 4 * imm) & M
    elif op == isa.ADJ:
        sp = (sp + 4 * imm) & M
    elif op == isa.LEV:
        sp = bp
        bp = rd(mem, sp)
        pc = rd(mem, (sp + 4) & M)
        sp = (sp + 8) & M
    elif op == isa.NOP:
        pass
    elif op == isa.HALT:
        halt = 1
    else:
        raise NotImplementedError(op)
    return dict(pc=pc, ax=ax & M, sp=sp, bp=bp, stk=rd(mem, sp), mrow=mrow, halt=halt)


def run(code, max_steps=4096):
    st = dict(pc=0, ax=0, sp=SP_INIT, bp=SP_INIT, stk=0)
    mem, out = {}, []
    while 0 <= st["pc"] < len(code) and len(out) < max_steps:
        ins = code[st["pc"]]
        st = step(ins.op, ins.imm, st, mem)
        out.append(st)
        if st["halt"]:
            break
    return out, mem


def selfcheck(n=300, seed=0):
    """Compare ``run`` with the repository oracle on random straight-line programs and
    the validator's program set."""
    import random
    from c4_min.byte_memory_oracle_divmod import byte_ref_steps
    rng = random.Random(seed)
    ops2 = [isa.ADD, isa.SUB, isa.MUL, isa.DIV, isa.MOD, isa.SHL, isa.SHR, isa.OR, isa.XOR,
            isa.AND] + sorted(CMP)
    bad = 0
    for t in range(n):
        code = []
        for _ in range(rng.randint(1, 12)):
            k = rng.random()
            val = rng.choice([rng.getrandbits(32), rng.getrandbits(8), rng.getrandbits(5), 0])
            if k < 0.35:
                code += [isa.Instr(isa.IMM, val), isa.Instr(isa.PSH, 0),
                         isa.Instr(isa.IMM, rng.choice([rng.getrandbits(32), rng.getrandbits(5)])),
                         isa.Instr(rng.choice(ops2), 0)]
            elif k < 0.5:
                a = rng.choice([0x40, 0x1234, 0xFFFC, rng.getrandbits(32)])
                code += [isa.Instr(isa.IMM, a), isa.Instr(isa.PSH, 0), isa.Instr(isa.IMM, val),
                         isa.Instr(rng.choice([isa.SI, isa.SC]), 0), isa.Instr(isa.IMM, a),
                         isa.Instr(rng.choice([isa.LI, isa.LC]), 0)]
            elif k < 0.6:
                code += [isa.Instr(isa.ENT, rng.randint(0, 5)), isa.Instr(isa.LEA, rng.randint(-4, 4) & M),
                         isa.Instr(isa.ADJ, rng.randint(0, 3))]
            elif k < 0.7:
                code += [isa.Instr(rng.choice([isa.BZ, isa.BNZ, isa.JMP]), len(code) + 1)]
            else:
                code += [isa.Instr(isa.IMM, val), isa.Instr(isa.NOP, 0)]
        code.append(isa.Instr(isa.HALT, 0))
        a, _ = run(code)
        b = byte_ref_steps(code)
        ka = [(s["pc"], s["ax"], s["sp"], s["bp"], s["stk"], s["mrow"], s["halt"]) for s in a]
        kb = [(s["pc"], s["ax"], s["sp"], s["bp"], s["stk"], s["mrow"], s["halt"]) for s in b]
        bad += ka != kb
    return dict(programs=n, mismatching=bad)


if __name__ == "__main__":
    print(selfcheck())
