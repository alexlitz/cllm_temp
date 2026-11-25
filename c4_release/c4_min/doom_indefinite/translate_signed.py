"""translate_signed.py — the ABI translation of ``doom_minparam/translate.py``
plus a SIGNED DIV/MOD bridge.

Why.  The shipped min-param machines implement DIV and MOD as UNSIGNED 32-bit
operations (their own reference: ``v // ax`` on masked values).  The Doom port's
source ABI (``c4vm32``) divides SIGNED, truncating toward zero.  The title-frame
bytecode never divides a negative number, so the earlier title runs did not
see this; the looping E1M1 image does at its 886th instruction (measured:
machine AX 0x3fffc000, c4vm32 semantics 0xffffc000).

The bridge is part of the driver-side instruction-stream translation, like the
PSH/JSR/LEV rewrites.  It changes no weight and no machine datapath:

  DIV  ->  PSH ; JSR __sdiv ; ADJ +3
  MOD  ->  PSH ; JSR __smod ; ADJ +3

``__sdiv`` / ``__smod`` are two small routines appended to the stream, written
in the machine's own ISA (4-byte slots).  They take magnitudes, call the
machine's unsigned DIV / MOD once, and restore the sign with SUB:

  q = (|x| DIVu |y|), negated if exactly one of x, y is negative
  r = (|x| MODu |y|), negated if x is negative
  y == 0 gives 0 in both (the machine's unsigned ops return 0; c4vm32 returns 0)

Negation is ``0 - v`` mod 2^32, so x = -2^31 works (its magnitude 2^31 is a
valid unsigned operand).  A signed divide costs tens of machine steps instead
of 2 (counted by gate_signed_div.py).

``translate_doom_signed`` returns (instrs, src_of) like ``translate_doom``;
helper instructions have src None.  The lockstep reference for this stream must
execute DIV/MOD UNSIGNED (``common.make_reference_class`` does); that the whole
arrangement still computes the Doom program is gated end to end by frame hashes
against the committed native-c4vm32 reference, and operand-wise by
``gate_signed_div.py``.
"""
from typing import List, Optional, Tuple

LEA, IMM, JMP, JSR, BZ, BNZ, ENT, ADJ, LEV = 0, 1, 2, 3, 4, 5, 6, 7, 8
LI, LC, SI, SC, PSH = 9, 10, 11, 12, 13
LT, SUB, DIV, MOD = 19, 26, 28, 29
OPEN, READ, CLOS, PRTF, MALC, EXIT = 30, 31, 32, 33, 34, 38
LSEEK, FSTAT, GETCHAR, PUTCHAR = 40, 41, 64, 65
POP_OPS = set(range(14, 30)) | {SI, SC}
SYSCALL_OPS = {OPEN, READ, CLOS, PRTF, LSEEK, FSTAT, GETCHAR, PUTCHAR}

# frame of a helper: [bp-8] saved result, [bp-4] sign flag n, [bp] old bp,
# [bp+4] return pc, [bp+8] y (pushed by the bridge), [bp+12] x (doom slot base)
X, Y, N, Q = 3, 2, -1, -2


def helper(op, base):
    """Machine-ISA routine for signed ``op`` (DIV or MOD), placed at ``base``."""
    L = []                                   # (op, imm) with label names as imm

    def e(o, i=0):
        L.append((o, i))

    def neg_slot(slot):                      # mem[slot] = 0 - mem[slot]
        e(LEA, slot); e(PSH); e(IMM, 0); e(PSH); e(LEA, slot); e(LI); e(SUB); e(SI)

    e(ENT, 1)
    e(LEA, N); e(PSH); e(IMM, 0); e(SI)                       # n = 0
    e(LEA, X); e(LI); e(PSH); e(IMM, 0); e(LT); e(BZ, "L1")   # if (x < 0)
    neg_slot(X)                                                #   x = -x
    e(LEA, N); e(PSH); e(IMM, 1); e(SI)                       #   n = 1
    labels = {"L1": len(L)}
    e(LEA, Y); e(LI); e(PSH); e(IMM, 0); e(LT); e(BZ, "L2")   # if (y < 0)
    neg_slot(Y)                                                #   y = -y
    if op == DIV:                                              #   n = 1 - n
        e(LEA, N); e(PSH); e(IMM, 1); e(PSH); e(LEA, N); e(LI); e(SUB); e(SI)
    labels["L2"] = len(L)
    e(LEA, X); e(LI); e(PSH); e(LEA, Y); e(LI); e(op)         # AX = x OPu y
    e(PSH)                                                     # save at bp-8
    e(LEA, N); e(LI); e(BZ, "L3")
    e(IMM, 0); e(PSH); e(LEA, Q); e(LI); e(SUB); e(LEV)       # return 0 - q
    labels["L3"] = len(L)
    e(LEA, Q); e(LI); e(LEV)                                   # return q
    return [(o, base + labels[i] if isinstance(i, str) else i) for o, i in L]


def translate_doom_signed(code: List[Tuple[int, int]], argc_at: dict, bridge: bool = True
                          ) -> Tuple[List[Tuple[int, int]], List[Optional[int]]]:
    """bridge=False: for a machine whose own DIV/MOD are signed (llmvm-fp64 version 3 /
    llmvm-fp32 version 2, docs/SIGNED_DIVMOD.md): DIV/MOD stay machine DIV/MOD (translated
    like every other pop op) and no helper routines are appended."""
    n = len(code)

    def tlen(i):
        op = code[i][0]
        if op == PSH:
            return 2
        if op == JSR:
            return 4
        if bridge and op in (DIV, MOD):
            return 3
        if op in POP_OPS:
            return 2
        return 1

    start = [0] * (n + 1)
    for i in range(n):
        start[i + 1] = start[i] + tlen(i)
    sdiv_at = start[n]
    sdiv = helper(DIV, sdiv_at) if bridge else []
    smod_at = sdiv_at + len(sdiv)
    smod = helper(MOD, smod_at) if bridge else []

    out: List[Tuple[int, int]] = []
    src: List[Optional[int]] = []

    def emit(op, imm, s):
        out.append((op, imm))
        src.append(s)

    for i, (op, imm) in enumerate(code):
        s = i
        if op == PSH:
            emit(PSH, 0, None)
            emit(PSH, 0, s)
        elif op == JSR:
            emit(PSH, 0, None)
            emit(PSH, 0, None)
            emit(JSR, start[imm], s)
            emit(ADJ, +2, None)
        elif op in (LEA, ENT, ADJ):
            assert imm % 4 == 0
            emit(op, imm // 4, s)
        elif bridge and op in (DIV, MOD):
            emit(PSH, 0, None)                       # y under the return address
            emit(JSR, sdiv_at if op == DIV else smod_at, s)
            emit(ADJ, +3, None)                      # pop y (4) and x's slot (8)
        elif op in POP_OPS:
            emit(op, imm, s)
            emit(ADJ, +1, None)
        elif op == LEV:
            emit(LEV, 0, s)
        elif op in (JMP, BZ, BNZ):
            emit(op, start[imm], s)
        elif op in SYSCALL_OPS:
            emit(op, argc_at.get(i, 0), s)
        elif op == MALC:
            emit(EXIT, imm, s)
        else:
            emit(op, imm, s)
    assert len(out) == sdiv_at
    for ins in sdiv + smod:
        emit(ins[0], ins[1], None)
    return out, src
