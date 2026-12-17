"""The 35-byte-token frame codec, identical to llmvm-qwen2.5-0.5b's.

Token ids are the 0.5B's ids (VBASE + local id).  The framed min-param machines
have a 308-entry vocabulary: local id = token id - VBASE.  `check_codec_matches_05b`
asserts every constant and the prompt builder against the 0.5B module itself.
"""
from __future__ import annotations

from typing import Dict, List

VBASE = 100_000
VOCAB = 308
FRAME = 35
SP_INIT = 0x10000

# local ids (token id - VBASE)
L_BOS, L_END = 256, 257
L_REG = {"PC": 258, "AX": 259, "SP": 260, "BP": 261, "STK": 262}
L_MST, L_MNP, L_MIN = 263, 264, 265
L_OP0 = 266                  # opcode o -> 266 + o, o < 40
L_SEED, L_HALT = 306, 307
REGS = ["PC", "AX", "SP", "BP", "STK"]

# I/O protocol of the 0.5B I/O build (docs/IO_05B.md); local ids = token id - VBASE
VOCAB_IO = 856
L_IB0, L_IE, L_IEOF = 320, 576, 577
L_THEND, L_THSTART, L_TOOL = 578, 579, 580
L_IS0 = 600
IN_BASE, STDIN_BASE, FLAG_BASE = 0x10000, 0x00C00000, 0x00E00000
# ext_io builds (docs/FRAMES_DOOM.md, opt-in, NOT in the 0.5B codec): opcode tokens for
# LSEEK (40), FSTAT (41), GETCHAR (64), PUTCHAR (65) at local ids the 0.5B I/O vocabulary leaves free
L_OPX = {40: 581, 41: 582, 64: 583, 65: 584}


def check_io_codec_matches_05b():
    import importlib
    IO = importlib.import_module("c4_min.autonomous_qwen05b_io")
    assert IO.T_IB0 == T(L_IB0) and IO.T_IS0 == T(L_IS0) and IO.T_IE == T(L_IE)
    assert IO.T_IEOF == T(L_IEOF) and IO.T_THINK_END == T(L_THEND)
    assert IO.T_THINK_START == T(L_THSTART) and IO.T_TOOL_CALL == T(L_TOOL)
    assert (IO.IN_BASE, IO.STDIN_BASE, IO.FLAG_BASE) == (IN_BASE, STDIN_BASE, FLAG_BASE)
    assert IO.FLAG_IE == 1 and IO.FLAG_EOF == 2
    assert max(IO.NEW_IDS) < T(VOCAB_IO)
    return True


def T(local: int) -> int:
    return VBASE + local


def op_local(op: int) -> int:
    return L_OP0 + op if op < 40 else L_OPX[op]


def program_ids(code, fetch24: bool = False) -> List[int]:
    """BOS + one entry per instruction: [MIN, idx bytes (2, or 3 with fetch24), OP, imm b0..b3]."""
    nb = 3 if fetch24 else 2
    if len(code) > 1 << (8 * nb):
        raise ValueError(f"The prompt encodes only {8 * nb} instruction-index bits")
    ids = [T(L_BOS)]
    for i, ins in enumerate(code):
        ids += [T(L_MIN)] + [T((i >> (8 * j)) & 0xFF) for j in range(nb)] + [T(op_local(int(ins.op)))]
        ids += [T((int(ins.imm) >> (8 * j)) & 0xFF) for j in range(4)]
    return ids


def build_prompt(code, fetch24: bool = False) -> List[int]:
    """Program and seed frame as prompt token ids (0.5B format; fetch24: 3 index bytes)."""
    if not fetch24 and len(code) > 65536:
        raise ValueError("The prompt encodes only 16 instruction-index bits")
    return program_ids(code, fetch24) + [T(L_SEED)] + seed_frame_ids()


def seed_frame_ids(sp: int = SP_INIT) -> List[int]:
    regv = {"PC": 0, "AX": 0, "SP": sp, "BP": sp, "STK": 0}
    ids: List[int] = []
    for r in REGS:
        ids.append(T(L_REG[r]))
        ids += [T((regv[r] >> (8 * j)) & 0xFF) for j in range(4)]
    ids += [T(L_MNP)] + [T(0)] * 8 + [T(L_SEED)]
    assert len(ids) == FRAME
    return ids


def frame_tokens(state: Dict) -> List[int]:
    """Reference frame encoder (same as validate_autonomous_corpus88.frame_tokens)."""
    out: List[int] = []
    for name, key in [("PC", "pc"), ("AX", "ax"), ("SP", "sp"), ("BP", "bp"), ("STK", "stk")]:
        out += [T(L_REG[name])] + [T((state[key] >> (8 * j)) & 255) for j in range(4)]
    mem = state["mrow"]
    out.append(T(L_MST) if mem is not None else T(L_MNP))
    for value in mem if mem is not None else (0, 0):
        out += [T((value >> (8 * j)) & 255) for j in range(4)]
    return out + [T(L_END)]


def decode_frame(f: List[int]) -> Dict[str, int]:
    assert len(f) == FRAME
    out = {}
    for i, r in enumerate(REGS):
        out[r] = sum((f[5 * i + 1 + j] - VBASE) << (8 * j) for j in range(4))
    out["MEM"] = 1 if f[25] == T(L_MST) else 0
    out["MADDR"] = sum((f[26 + j] - VBASE) << (8 * j) for j in range(4))
    out["MVAL"] = sum((f[30 + j] - VBASE) << (8 * j) for j in range(4))
    return out


def check_codec_matches_05b():
    """Assert this codec equals the canonical 0.5B module's (imports it)."""
    import importlib
    A = importlib.import_module("c4_min.autonomous_qwen05b_divmod_endpark")
    assert A.VBASE == VBASE and A.FRAME == FRAME and A.SP_INIT == SP_INIT
    assert A.T_BOS == T(L_BOS) and A.T_END == T(L_END) and A.T_MST == T(L_MST)
    assert A.T_MNP == T(L_MNP) and A.T_MIN == T(L_MIN) and A.T_SEED == T(L_SEED)
    assert A.T_HALT == T(L_HALT) and all(A.M_IDS[r] == T(L_REG[r]) for r in REGS)
    assert all(A.T_OP(o) == T(L_OP0 + o) for o in range(40))
    from c4_min import isa
    prog = [isa.Instr(isa.IMM, 0x12345678), isa.Instr(isa.PSH, 0), isa.Instr(isa.HALT, 0)]
    assert A.build_prompt(prog) == build_prompt(prog)
    assert A.seed_frame_ids() == seed_frame_ids()
    from c4_min import validate_autonomous_corpus88 as V
    st = dict(pc=1, ax=0xDEADBEEF, sp=0xFFF0, bp=0x10000, stk=7, mrow=(0xFFF0, 9))
    assert V.frame_tokens(A, st) == frame_tokens(st)
    st["mrow"] = None
    assert V.frame_tokens(A, st) == frame_tokens(st)
    return True
