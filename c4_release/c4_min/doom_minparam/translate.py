"""translate.py — mechanical ABI translation: doom bytecode (c4vm32 ABI) -> the
shipped machines' 4-byte-slot ISA.

Why: the id_port Doom compiler emits code for c4vm32's ABI — 8-byte stack slots,
4-byte values at slot bases, ret at bp+8, LEA/ENT/ADJ offsets in 8-byte units.
The shipped min-param machines run the c4_min contract — 4-byte slots
(``LEA/ENT/ADJ`` execute as ``4*imm``), PSH pushes one 4-byte slot, LEV reads
the return address at bp+4.  No scaling of immediates alone can reconcile a
2:1 slot economy, so we translate the INSTRUCTION STREAM:

  PSH          ->  PSH ; PSH         (double push: -8 total, AX lands at the
                                       doom slot base; the upper half of the
                                       8-byte slot receives a garbage copy of AX
                                       — padding doom never reads.  A literal
                                       ADJ -1 is NOT usable: the datapath
                                       commits SP unmasked, and the CodeCAM
                                       stores imms as unsigned 32-bit, so a
                                       negative ADJ immediate explodes SP)
  JSR t        ->  PSH ; PSH ; JSR t' ; ADJ +2   (same -8 pre-drop, so the
                                       return address lands at callee-bp+4 where
                                       the machine's LEV reads it; the trailing
                                       ADJ +2 is the RETURN LANDING PAD — LEV is
                                       a branch, so the caller's +8 restore must
                                       live at the address JSR returns to)
  ENT n        ->  ENT n/4               (byte offsets ÷ 4; the -2/-1 pair above
                                           positions the frame exactly as doom's)
  ADJ n        ->  ADJ n/4
  LEA n        ->  LEA n/4
  binary ALU / SI / SC (pop one operand) ->  op ; ADJ +1
  LEV          ->  LEV ; ADJ +2
  JMP/BZ/BNZ t ->  same op, target remapped to the translation of t
  syscalls     ->  imm := argc (folded from the following ADJ, per ``argc_at``);
                   the following ADJ still translates to n/4 = 2*argc
  MALC (34)    ->  EXIT (38): the source ABI halts on 34 (doom's ``exit()``);
                   the machine's 34 is a non-halting library alias
  IMM/LI/LC/EXIT/NOP -> unchanged

The result has the SAME stack byte-economy and the SAME effective addresses as
the doom program; every translated step that corresponds to a doom step must
produce the same AX (the inserted ADJs cannot change AX).  ``translate_doom``
returns (instrs, src_of) where src_of[translated_idx] = doom index or None for
inserted ADJs — the trace-equivalence gate maps machine steps back to doom
steps with it.  All doom LEA/ENT/ADJ imms are 8-aligned (scanned: 0 exceptions),
so every division is exact.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

LEA, IMM, JMP, JSR, BZ, BNZ, ENT, ADJ, LEV = 0, 1, 2, 3, 4, 5, 6, 7, 8
LI, LC, SI, SC, PSH = 9, 10, 11, 12, 13
OPEN, READ, CLOS, PRTF, MALC, EXIT = 30, 31, 32, 33, 34, 38
NOP = 39
LSEEK, FSTAT = 40, 41
GETCHAR, PUTCHAR = 64, 65

POP_OPS = set(range(14, 30)) | {SI, SC}      # OR..MOD pop one operand; SI/SC pop addr
SYSCALL_OPS = {OPEN, READ, CLOS, PRTF, LSEEK, FSTAT, GETCHAR, PUTCHAR}


def translate_doom(code: List[Tuple[int, int]],
                   argc_at: dict) -> Tuple[List[Tuple[int, int]], List[Optional[int]]]:
    """(doom (op,imm) list, argc table) -> (machine (op,imm) list, src map)."""
    n = len(code)

    # pass 1: translated length of each doom instruction (for branch targets)
    def tlen(i):
        op, imm = code[i]
        if op == PSH:
            return 2
        if op == JSR:
            return 4
        if op in (LEA, ENT, ADJ):
            return 1
        if op in POP_OPS:
            return 2
        return 1

    start = [0] * (n + 1)
    for i in range(n):
        start[i + 1] = start[i] + tlen(i)

    out: List[Tuple[int, int]] = []
    src: List[Optional[int]] = []

    def emit(op, imm, s):
        out.append((op, imm))
        src.append(s)

    for i, (op, imm) in enumerate(code):
        s = i
        if op == PSH:
            emit(PSH, 0, None)                   # garbage into slot padding
            emit(PSH, 0, s)                      # AX at the doom slot base
        elif op == JSR:
            emit(PSH, 0, None)
            emit(PSH, 0, None)
            emit(JSR, start[imm], s)
            emit(ADJ, +2, None)                  # return landing pad
        elif op == LEA:
            emit(LEA, imm // 4, s)
        elif op == ENT:
            emit(ENT, imm // 4, s)
        elif op == ADJ:
            emit(ADJ, imm // 4, s)
        elif op in POP_OPS:
            emit(op, imm, s)
            emit(ADJ, +1, None)
        elif op == LEV:
            emit(LEV, 0, s)
        elif op in (JMP, BZ, BNZ):
            emit(op, start[imm], s)
        elif op in SYSCALL_OPS:
            emit(op, argc_at.get(i, 0), s)      # imm := argc
        elif op == MALC:
            # c4vm32 (the source ABI) HALTS on opcode 34 exactly as on EXIT
            # (``elif op == EXIT or op == MALC``): the doom compiler emits 34
            # for ``exit()``.  In the machine's ISA 34 is the MALC library
            # alias and does not halt, so the ABI bridge maps it to HALT (38).
            emit(EXIT, imm, s)
        else:                                    # IMM/LI/LC/EXIT/NOP...
            emit(op, imm, s)
    return out, src
