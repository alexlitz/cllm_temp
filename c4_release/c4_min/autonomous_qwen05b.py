"""Autonomous short-program C4 VM in stock Qwen2ForCausalLM.

The unchanged Qwen2.5-0.5B config has hidden 896, 24 layers, 14q/2kv heads,
head 64, FFN 4864, vocab 151936, rope_theta 1e6 and tied embeddings (494,032,768
parameters). Execution uses only input_ids and the default causal KV cache:
prefill the program/seed tokens, then one forward and argmax per emitted token.
Each instruction emits a 35-token frame, followed by a stop token on HALT.

The experimental byte-memory path uses all 32 address and value bits. Eight
nibble phase pairs encode addresses; slow RoPE and recency select emitted
stores, with a BOS zero sink for absent words. This has a finite positional
horizon, not unrestricted 32-bit memory conformance. Instruction fetch still
matches 16 index bits; finite RoPE reach still limits program/history length.
Measured program gates and limitations are in
analysis/autonomous_qwen05b/cam32_word_gate.json and
docs/AUTONOMOUS_QWEN05B_RESUME.md. LC/SC byte-coherent memory, comparisons,
bitwise, remaining ISA and divide composition are not certified by those gates.

RMSNorm uses a 3000 compensator and gamma=3000/sqrt(896), a near identity.
Distance copies use RoPE pairs 0..3; memory address phases use 24..31, with
sink 22 and recency 23. The standalone validator checks every emitted token,
including zero memory fields, markers and HALT, against an independent oracle.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("PYTHONHASHSEED", "0")

import torch

from . import isa
from .nibble_pure_forward_complete import ref_interpret, SP_INIT

# ---------------------------------------------------------------- vocab ----
VBASE = 100_000


def T_BYTE(v: int) -> int:
    return VBASE + (v & 0xFF)


T_BOS = VBASE + 256
T_END = VBASE + 257
M_IDS = {"PC": VBASE + 258, "AX": VBASE + 259, "SP": VBASE + 260,
         "BP": VBASE + 261, "STK": VBASE + 262}
T_MST = VBASE + 263
T_MNP = VBASE + 264
T_MIN = VBASE + 265


def T_OP(o: int) -> int:
    return VBASE + 266 + o


T_SEED = VBASE + 306
T_HALT = VBASE + 307

MID_NAMES = ["PC", "AX", "SP", "BP", "STK", "MST", "MNP", "END", "MIN", "SEED",
             "BOS", "OP", "HALT"]
ROLE_NAMES = ["PC", "AX", "SP", "BP", "STK", "MADDR", "MVAL"]

FRAME = 35
REGS = ["PC", "AX", "SP", "BP", "STK"]
OFF = {r: 5 * i for i, r in enumerate(REGS)}
O_MEMM, O_A0, O_V0, O_END = 25, 26, 30, 34

# row offsets: the row AT offset o computes/emits the token at o+1.
# rowoff(role, r) = offset of the row that COMPUTES byte r of that section
# (r=0 is the section's marker row for register/MADDR sections; MVAL's byte 0
# is computed at the MADDR b3 row, off 29).
def rowoff(role: str, r: int) -> int:
    if role in REGS:
        return OFF[role] + r
    if role == "MADDR":
        return O_MEMM + r
    if role == "MVAL":
        return 29 + r          # r=0..4 -> rows 29..33 (r=4 emits END)
    raise KeyError(role)


def tokoff(role: str, j: int) -> int:
    if role in REGS:
        return OFF[role] + 1 + j
    if role == "MADDR":
        return O_A0 + j
    if role == "MVAL":
        return O_V0 + j
    raise KeyError(role)


def dprev(my_role: str, my_r: int, src_role: str, src_j: int) -> int:
    """distance from my row to byte j of src register/section in the PREVIOUS frame"""
    return 35 + rowoff(my_role, my_r) - tokoff(src_role, src_j)


def dsame(my_role: str, my_r: int, src_role: str, src_j: int) -> int:
    return rowoff(my_role, my_r) - tokoff(src_role, src_j)


# ------------------------------------------------------------- band layout --
class Bands:
    def __init__(self):
        self._off = 0
        self.ONE = self._a("ONE", 1)
        self.COMP = self._a("COMP", 1)
        self.BITB = self._a("BITB", 8)
        # Two unit-circle coordinates per nibble, computed once in the byte
        # embeddings. Eight nibble pairs identify every bit of a 32-bit address.
        self.PHASE = self._a("PHASE", 4)
        # VBIT (the computed emission value) IS the BITB pattern band: the
        # byte tokens' embedding rows carry their +/-1.5 pattern there, so the
        # tied lm_head reads the computed byte directly; the computed +/-4
        # dominates the input's +/-1.5.
        self.VBIT = self.BITB
        self.OPB = self._a("OPB", 40)
        self.OPB2 = self._a("OPB2", 40)
        self.IMMB = self._a("IMMB", 32)
        self.IMM_ENT = self._a("IMM_ENT", 32)
        self.PCB = self._a("PCB", 16)
        self.PCB2 = self._a("PCB2", 8)       # byte0 only (fetch2 parked)
        self.MQB = self._a("MQB", 16)
        self.IDXB = self._a("IDXB", 16)
        self.ADRB = self._a("ADRB", 16)
        self.VALB = self._a("VALB", 32)
        self.MID = self._a("MID", len(MID_NAMES))
        self.ROLE = self._a("ROLE", 7)
        self.BIDX = self._a("BIDX", 4)
        self.MSEL = self._a("MSEL", 36)     # one-hot row offset 0..34 (+1 END id)
        # Offset35 is not a frame row. Reuse its spare lane for a non-store
        # memory-end flag, preserving the model's fixed residual width.
        self.G_MNPE = (self.MSEL[0] + 35, 1)
        self.CARRY = self._a("CARRY", 1)
        self.CIN = self._a("CIN", 1)            # 0/1 carry flag (constant writes only)
        self.CARRY_LO = self._a("CARRY_LO", 1)
        self.AZB = self._a("AZB", 32)
        self.ZAX = self._a("ZAX", 1)
        self.LST = self._a("LST", 1)
        self.LMQ = self._a("LMQ", 1)
        self.LMV = self._a("LMV", 32)  # preserve downstream residual offsets
        self.MBYTE = (self.LMV[0] + 8, 8)  # actual emitted key/sink byte
        self.KCARRY = (self.LMV[0] + 16, 7)
        self.QOFF = (self.LMV[0] + 24, 8)
        self.LMV = (self.LMV[0], 8)
        self.A_BITS = self._a("A_BITS", 8)
        self.B_BITS = self._a("B_BITS", 8)
        self.ANIB = self._a("ANIB", 32)    # 16 lo + 16 hi nibble slots
        self.BNIB = self._a("BNIB", 32)
        self.PREVB = self._a("PREVB", 8)
        self.STKB = self._a("STKB", 8)
        self.AXB2 = self._a("AXB2", 8)
        self.QAXB = self._a("QAXB", 32)     # phases of all four previous AX bytes
        self.QBPB = self._a("QBPB", 32)     # previous BP, full-width bit pattern
        self.QSPB = self.QAXB     # phases of all four emitted SP bytes
        self.CPAXB = self._a("CPAXB", 8)    # this-frame AX' byte (per-row)
        self.CPSPB = self._a("CPSPB", 8)    # this-frame SP' byte (per-row)
        self.CPSTKB = self._a("CPSTKB", 8)   # prev-frame STK register byte
        self.CPBPPB = self._a("CPBPPB", 8)   # prev-frame BP register byte
        self.PCPB2 = self._a("PCPB2", 8)    # prev-frame PC register byte
        self.SPPB2 = self._a("SPPB2", 8)    # prev-frame SP register byte
        self.BCONST = self._a("BCONST", 8)
        self.IMM2 = self._a("IMM2", 32)     # imm << 2
        self.IMM2P = self._a("IMM2P", 32)   # (imm + 1) << 2
        self.IMM1 = self._a("IMM1", 32)     # imm + 1
        self.TB = self._a("TB", 32)         # trailing-ones of imm
        # The direct ENT immediate circuit no longer uses these two bands.
        # Reuse their storage without changing any residual offsets/geometry.
        self.CMP_STK = self.IMM1
        self.CMP_LT = (self.TB[0], 4)
        self.CMP_GT = (self.TB[0] + 4, 4)
        self.ARITH_ROWS = (self.TB[0] + 8, 4)
        self.MUL_EN = (self.TB[0] + 12, 1)
        self.SHIFT_SMALL = (self.TB[0] + 13, 1)
        self.MUL_COL = (self.TB[0] + 16, 8)
        self.MUL_CARRY = (self.TB[0] + 24, 8)
        # Next-op comparison lookahead was removed; retain its shared K wiring
        # but reclaim the now-unwritten OPB2 result storage. CPAXB is free on AX.
        self.ARITH_BITS = (self.OPB2[0], 32)
        self.ARITH_BYTE = self.CPAXB
        self.FZERO = self._a("FZERO", 1)    # cmp lookahead flags (on late rows)
        self.FLT = self._a("FLT", 1)
        self.NFLG = self._a("NFLG", 1)
        self.BSIGN = self._a("BSIGN", 1)
        self.ZB = self._a("ZB", 1)
        self.ZR = self._a("ZR", 3)
        self.FZr = self._a("FZr", 1)        # flags copied to AX rows
        self.FLr = self._a("FLr", 1)
        # wraparound-CIN bands (Update 25/26): A2B/B2B = prev byte's operand
        # bits (copied from the row above), A2/B2 nibble one-hots, TLO/THI =
        # (A_j+B_j) mod-256 nibble one-hots, TCARRY/CA its carries, EQ/MATCH =
        # emitted-token compare, BYTEPOS = byte-row (not marker) flag.
        self.A2B = self._a("A2B", 8)
        self.B2B = self._a("B2B", 8)
        self.A2 = self._a("A2", 32)
        self.B2 = self._a("B2", 32)
        self.TLO = self._a("TLO", 16)
        self.TCARRY = self._a("TCARRY", 1)
        self.THI = self._a("THI", 16)
        self.CA = self._a("CA", 1)
        self.EQ = self._a("EQ", 1)
        self.BYTEPOS = self._a("BYTEPOS", 1)
        self.NADD = self._a("NADD", 1)          # suppress adder on non-adder rows
        self.LMATCH = self._a("LMATCH", 1)    # memcam hit a real G_MEME key
        self.MQB4 = self._a("MQB4", 8)         # nibble carries for full-width bp+4
        self.G_MEME = self._a("G_MEME", 1)
        self.G_IDX5 = self._a("G_IDX5", 1)
        self.G_IDX6 = self._a("G_IDX6", 1)
        self.G_MIN7 = self._a("G_MIN7", 1)
        self.G_INSTRE = self._a("G_INSTRE", 1)
        self.ISBYTE = self._a("ISBYTE", 1)
        self.ISMARK = self._a("ISMARK", 1)
        self.EMITSB = self._a("EMITSB", 1)
        self.ENT_ZERO = self._a("ENT_ZERO", 1)
        self.D = self._off

    def _a(self, name: str, n: int) -> Tuple[int, int]:
        b = self._off
        self._off += n
        return (b, n)

    def at(self, band, i: int = 0) -> int:
        return band[0] + i


# K must satisfy BOTH: (a) K^2 >> sum of other lanes^2 so the norm is a
# stable near-identity (wobble ~1e-4 relative -- unit thresholds are 0.5), and
# (b) the lm_head baseline K*K must leave fp32 room for the emission signals:
# ulp(K^2) << signal margins (~12 logits).  K=3000: ulp(9e6)=0.5, margins 12.
NORM_K = 3000.0
STORE_OPS = {isa.PSH, isa.SI, isa.SC, isa.JSR, isa.ENT}
ALU2_OPS = {isa.ADD, isa.SUB}
CMP_OPS = {isa.EQ, isa.NE, isa.LT, isa.GT, isa.LE, isa.GE}
BW_OPS = {isa.OR, isa.XOR, isa.AND}
ARITH_OPS = {isa.MUL, isa.SHL, isa.SHR}
OPS_WIRED = sorted([isa.LEA, isa.IMM, isa.PSH, isa.ADD, isa.SUB, isa.JMP, isa.BZ, isa.BNZ,
<<<<<<< HEAD
                    isa.LI, isa.SI, isa.SC, isa.JSR, isa.ENT, isa.ADJ, isa.LEV,
                    isa.NOP, isa.HALT] + list(CMP_OPS) + list(BW_OPS) + list(ARITH_OPS))
=======
                    isa.LI, isa.LC, isa.SI, isa.SC, isa.JSR, isa.ENT, isa.ADJ, isa.LEV,
                    isa.NOP, isa.HALT] + list(CMP_OPS) + list(BW_OPS))
>>>>>>> b94d76e2 (Implement byte-memory candidate; freeze 15-of-16 gate and overlap failure)
EVAL_SCALE = 8.0     # emission one-hot write magnitude

# ----------------------------------------------------------- frame codec ----
def seed_frame_ids() -> List[int]:
    regv = {"PC": 0, "AX": 0, "SP": SP_INIT, "BP": SP_INIT, "STK": 0}
    ids: List[int] = []
    for r in REGS:
        ids.append(M_IDS[r])
        ids += [T_BYTE((regv[r] >> (8 * j)) & 0xFF) for j in range(4)]
    # There is no previous executed frame yet. An ordinary END would fetch
    # its previous PC from program data and can spuriously emit HALT.
    ids += [T_MNP] + [T_BYTE(0)] * 8 + [T_SEED]
    assert len(ids) == FRAME
    return ids


def build_prompt(code: List[isa.Instr]) -> List[int]:
    if len(code) > 65536:
        raise ValueError("The prompt encodes only 16 instruction-index bits")
    ids = [T_BOS]
    for i, ins in enumerate(code):
        ids += [T_MIN, T_BYTE(i & 0xFF), T_BYTE((i >> 8) & 0xFF), T_OP(ins.op)]
        ids += [T_BYTE((ins.imm >> (8 * j)) & 0xFF) for j in range(4)]
    ids += [T_SEED] + seed_frame_ids()
    return ids


def decode_frame_ids(f: List[int]) -> Dict[str, int]:
    assert len(f) == FRAME
    out: Dict[str, int] = {}
    for r in REGS:
        out[r] = sum((f[OFF[r] + 1 + j] - VBASE) << (8 * j) for j in range(4))
    out["MEM"] = 1 if f[O_MEMM] == T_MST else 0
    out["MADDR"] = sum((f[O_A0 + j] - VBASE) << (8 * j) for j in range(4))
    out["MVAL"] = sum((f[O_V0 + j] - VBASE) << (8 * j) for j in range(4))
    return out


# ------------------------------------------------- per-step reference -------
def ref_steps(code: List[isa.Instr], max_steps: int = 4096) -> List[dict]:
<<<<<<< HEAD
    """Independent 32-bit word-state oracle, evaluated after model execution.

    LI/SI load/store full words; the older nibble interpreter's byte truncation
    is not the full-width ISA. Partial-byte memory operations remain separate.
    """
    M = 0xFFFFFFFF
    mem: Dict[int, int] = {}
    sp = bp = SP_INIT
    ax = pc = 0
    steps: List[dict] = []
    n = 0
    while 0 <= pc < len(code) and n < max_steps:
        n += 1
        ins = code[pc]
        op, imm, i = ins.op, ins.imm, pc
        pc = i + 1
        mrow = None
        if op == isa.IMM:
            ax = imm & M
        elif op == isa.LEA:
            ax = (bp + 4 * imm) & M
        elif op == isa.PSH:
            sp = (sp - 4) & M
            mem[sp] = ax & M
            mrow = (sp, ax & M)
        elif op in (isa.ADD, isa.SUB):
            v = mem.get(sp, 0) & M
            sp = (sp + 4) & M
            ax = (v + ax) & M if op == isa.ADD else (v - ax) & M
        elif op in ARITH_OPS:
            v = mem.get(sp, 0) & M
            sp = (sp + 4) & M
            count = ax & M
            if op == isa.MUL:
                ax = (v * ax) & M
            elif op == isa.SHL:
                ax = 0 if count >= 32 else (v << count) & M
            else:
                signed = v - (1 << 32) if v & 0x80000000 else v
                ax = (signed >> min(count, 32)) & M
        elif op in (isa.OR, isa.XOR, isa.AND):
            v = mem.get(sp, 0) & M
            sp = (sp + 4) & M
            ax = {isa.OR: v | ax, isa.XOR: v ^ ax, isa.AND: v & ax}[op] & M
        elif op in CMP_OPS:
            v = mem.get(sp, 0) & M
            sp = (sp + 4) & M
            av = ax & M
            sv = v - (1 << 32) if v & 0x80000000 else v
            sax = av - (1 << 32) if av & 0x80000000 else av
            r = {isa.EQ: v == av, isa.NE: v != av, isa.LT: sv < sax,
                 isa.GT: sv > sax, isa.LE: sv <= sax, isa.GE: sv >= sax}[op]
            ax = 1 if r else 0
        elif op == isa.LI:
            ax = mem.get(ax, 0) & M
        elif op in (isa.SI, isa.SC):
            addr = mem.get(sp, 0) & M
            sp = (sp + 4) & M
            value = ax & (M if op == isa.SI else 0xFF)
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
            mem[sp] = (i + 1) & M
            pc = imm
            mrow = (sp, (i + 1) & M)
        elif op == isa.ENT:
            sp = (sp - 4) & M
            mem[sp] = bp & M
            mrow = (sp, bp & M)
            bp = sp
            sp = (sp - 4 * imm) & M
        elif op == isa.ADJ:
            sp = (sp + 4 * imm) & M
        elif op == isa.LEV:
            sp = bp
            bp = mem.get(sp, 0) & M
            pc = mem.get((sp + 4) & M, 0) & M
            sp = (sp + 8) & M
        elif op == isa.NOP:
            pass
        elif op == isa.HALT:
            steps.append(dict(pc=pc & M, ax=ax & M, sp=sp & M, bp=bp & M,
                              stk=mem.get(sp, 0) & M, mrow=mrow, op=op, halt=1))
            return steps
        else:
            raise NotImplementedError(f"op {isa.NAMES.get(op, op)} not wired")
        steps.append(dict(pc=pc & M, ax=ax & M, sp=sp & M, bp=bp & M,
                          stk=mem.get(sp, 0) & M, mrow=mrow, op=op, halt=0))
    return steps
=======
    """Independent byte-memory reference; never supplied to the model."""
    from .byte_memory_oracle import byte_ref_steps
    return byte_ref_steps(code, max_steps)
>>>>>>> b94d76e2 (Implement byte-memory candidate; freeze 15-of-16 gate and overlap failure)


# ============================================================== attention ===
HD = 64
HALFH = HD // 2


def rope_theta_j(j: int) -> float:
    return 1e6 ** (-j / 32.0)


# margin analysis: worst sidelobe 0.838x peak; the class gates add +/-G_GATE^2
# dominance so the top-vs-competitor gap stays >= ~64 pre-scale (8 nats after
# the 1/sqrt(64) scale) -- contamination ~3e-4 against 0.5 unit thresholds.
# Lane policy (RoPE phases): selectors on FAST pairs 0..3 (targets are always
# within Delta <= 70).  ALL content/gate lanes live on SLOW pairs 23..31
# (theta <= 4.9e-5: phase <= 0.11 rad at Delta <= 2240 = the 64-frame load
# window; <= 0.15 at Delta <= 3000 = the fetch horizon).  Documented capacity
# limits that follow: 16-bit fetch indices (not a 65,536-instruction capacity
# guarantee), memory
# addresses encoded by all eight nibbles. The current BOS sink loses its
# mismatch margin near 1,044 total positions in a nominal score scan; only
# the shorter measured traces are certified.  Role-matching gates are dropped: fixed-distance
# selectors uniquely identify their key within frame rows, and generated frames
# never reach back into the instruction area.
SEL_PAIRS = (0, 1, 2, 3)
GATE_PAIR, GATE2_PAIR, REC_PAIR = 22, 23, 23
REGROLE_PAIR = 5            # pcb-head k-side register-ROLE gate lanes
MATCH_PAIR0 = 24        # pairs 24..31: 8 content-CAM lanes

# G_SEL=100: the peak-vs-sidelobe gap (0.162x of peak) must dominate the
# class-gate swing (2*G_GATE^2) so a marker at a sidelobe can never beat the
# correct byte key: 0.162*1e4 = 1620 > 968.
G_SEL, G_GATE, G_MATCH = 100.0, 22.0, 30.0
ROLE_SELECTOR_GAIN = 4.0
# One adjacent-nibble mismatch costs (1-cos(pi/8))*G_MEM^2 at zero phase.
# BOS and stores share the same recency baseline; positional drift still limits
# the window. See the measured report and finite-horizon discussion.
G_MEM, R_REC = 2200.0, 800.0


def _selbank_margin() -> float:
    """worst sidelobe fraction of the selector bank over Delta-d in [-96, 96]"""
    worst = 0.0
    for dd in range(-96, 97):
        if dd == 0:
            continue
        s = sum(math.cos(rope_theta_j(j) * dd) for j in SEL_PAIRS)
        worst = max(worst, s)
    return worst / len(SEL_PAIRS)


def role_selector_margin(window: int = 32768, query_gain: float = ROLE_SELECTOR_GAIN):
    """Nominal L0 positional margin against a wrongly typed distant marker.

    Four role heads share the key bank and signed marker gate. This calculation
    isolates their RoPE geometry; it is not a capacity proof for the whole VM.
    """
    peak, displacement = max(
        (sum(math.cos(rope_theta_j(j) * delta) for j in SEL_PAIRS), delta)
        for delta in range(1, window + 1))
    positional_gap = query_gain * G_SEL * (4 * G_SEL) * (len(SEL_PAIRS) - peak)
    marker_bonus = 2 * 4 * G_GATE ** 2
    return positional_gap - marker_bonus, displacement


SIDEBLOBE = _selbank_margin()
assert SIDEBLOBE < 0.90, f"selector bank sidelobe too high: {SIDEBLOBE:.3f}"


def _sel_on_dim(wq: torch.Tensor, dim: int, d: float, gain: float = G_SEL):
    """per-row selector: rows with one-hot `dim` set get the d-selector phase on
    the shared selector bank; rows without it emit no phase (head goes dead).
    ``dim=0`` (the ONE lane) makes an always-on fixed-distance selector."""
    for j in SEL_PAIRS:
        th = rope_theta_j(j)
        wq[j, dim] += gain * math.cos(th * d)
        wq[j + HALFH, dim] += -gain * math.sin(th * d)


def _sel_k(wk: torch.Tensor, gain: float = G_SEL):
    for j in SEL_PAIRS:
        wk[j, 0] += gain


def _kflag(wk: torch.Tensor, pair: int, dim: Optional[int], g: float):
    """k-side signed flag lane: +g if flag dim set, -g if not (B.ONE supplies 1)"""
    if dim is not None:
        wk[pair, dim] += 2 * g
    wk[pair, 0] += -g          # ONE dim


def _qconst(wq: torch.Tensor, pair: int, g: float):
    wq[pair, 0] += g


def _qon(wq: torch.Tensor, pair: int, dim: int, g: float):
    wq[pair, dim] += g


def _vbits(vw: torch.Tensor, B: Bands, lane0: int):
    for j in range(8):
        vw[lane0 + j, B.BITB[0] + j] = 1.0


def _vone(vw: torch.Tensor, B: Bands, lane: int):
    vw[lane, 0] = 1.0


def _vmid(vw: torch.Tensor, B: Bands, lane0: int):
    for m in range(len(MID_NAMES)):
        vw[lane0 + m, B.MID[0] + m] = 1.0


# ================================================================ build =====
@dataclass
class AqVM:
    model: object
    B: Bands
    ffn_units: Dict[int, int] = field(default_factory=dict)
    heads: Dict[str, Tuple[int, int]] = field(default_factory=dict)


class FFN:
    def __init__(self, model, B: Bands):
        self.layers = model.model.layers
        self.B = B
        self.next = [0] * len(self.layers)
        self.count = [0] * len(self.layers)

    def unit(self, L: int, gate_conds: List[Tuple[int, float]],
             up_terms: List[Tuple[int, float]], writes: List[Tuple[int, float]],
             thr: Optional[float] = None, A: float = 40.0):
        """SwiGLU unit.  gate = A*(sum c_i x_i - thr); thr defaults to AND of the
        positive conditions.  output = silu(gate) * (sum up_terms) added via
        `writes` (down column = write value; up carries the value expression)."""
        mlp = self.layers[L].mlp
        u = self.next[L]
        if u >= mlp.gate_proj.weight.shape[0]:
            raise RuntimeError(f"FFN overflow layer {L}")
        self.next[L] = u + 1
        self.count[L] += 1
        if thr is None:
            thr = sum(1.0 for _, c in gate_conds if c > 0) - 0.5
        for d, c in gate_conds:
            mlp.gate_proj.weight[u, d] += A * c
        mlp.gate_proj.weight[u, 0] += -A * thr
        for d, c in up_terms:
            mlp.up_proj.weight[u, d] += c
        fire = silu(A * 0.5)
        for d, v in writes:
            mlp.down_proj.weight[d, u] += v / fire
        return u


def silu(z: float) -> float:
    return z / (1.0 + math.exp(-z)) if z > -700 else 0.0


def build(device: Optional[str] = None, verbose: bool = False) -> AqVM:
    from transformers.models.qwen2 import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen2Config.from_pretrained("Qwen/Qwen2.5-0.5B")
    if os.environ.get("AQ_EAGER"):
        cfg._attn_implementation = "eager"     # probe path; same math
    model = Qwen2ForCausalLM(cfg).to(torch.float32).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        B = Bands()
        assert B.D <= cfg.hidden_size, (B.D, cfg.hidden_size)
        _embed(model, B)
        gamma = torch.full((cfg.hidden_size,), NORM_K / math.sqrt(cfg.hidden_size))
        model.model.norm.weight.copy_(gamma)
        for L in model.model.layers:
            L.input_layernorm.weight.copy_(gamma)
            L.post_attention_layernorm.weight.copy_(gamma)
        ffn = FFN(model, B)
        _wire(model, B, ffn)
    # Wire on CPU: thousands of scalar parameter assignments otherwise each
    # launch a CUDA kernel. This changes placement only, not the stock forward.
    if device:
        model = model.to(device)
    return AqVM(model=model, B=B, ffn_units={i: n for i, n in enumerate(ffn.count) if n})


def _embed(model, B: Bands):
    E = model.model.embed_tokens.weight
    E.zero_()
    E[:, B.ONE[0]] = 1.0
    for v in range(256):
        for j in range(8):
            if (v >> j) & 1:
                E[T_BYTE(v), B.BITB[0] + j] = 1.5
            else:
                E[T_BYTE(v), B.BITB[0] + j] = -1.5
        E[T_BYTE(v), B.ISBYTE[0]] = 1.0
        for nib in range(2):
            angle = 2 * math.pi * ((v >> (4 * nib)) & 15) / 16
            E[T_BYTE(v), B.PHASE[0] + 2 * nib] = math.cos(angle)
            E[T_BYTE(v), B.PHASE[0] + 2 * nib + 1] = math.sin(angle)
    for r, t in M_IDS.items():
        E[t, B.MID[0] + MID_NAMES.index(r)] = 1.0
        E[t, B.ISMARK[0]] = 1.0
    E[T_BOS, B.MID[0] + MID_NAMES.index("BOS")] = 1.0
    for nm, t in (("MST", T_MST), ("MNP", T_MNP), ("MIN", T_MIN),
                  ("SEED", T_SEED), ("HALT", T_HALT)):
        E[t, B.MID[0] + MID_NAMES.index(nm)] = 1.0
        E[t, B.ISMARK[0]] = 1.0
    E[T_END, B.MID[0] + MID_NAMES.index("END")] = 1.0
    E[T_END, B.ISMARK[0]] = 1.0
    for o in range(40):
        E[T_OP(o), B.OPB[0] + o] = 1.0
        E[T_OP(o), B.MID[0] + MID_NAMES.index("OP")] = 1.0
        E[T_OP(o), B.ISMARK[0]] = 1.0
    E[:, B.COMP[0]] = NORM_K


# ------------------------------------------------------------- head spec ---
# A Head wires q/k/v/o for one q-head index on a layer.  kv group = h//7.
# v lane maps per (layer, kv group) are registered in VLANE and shared by all
# heads of that group/layer.
VL_BB, VL_MID, VL_ONE, VL_OPB, VL_CARRY, VL_FLAG = 0, 8, 21, 22, 62, 63


class Head:
    def __init__(self, ffn: FFN, layer: int, h: int, note: str):
        self.ffn = ffn
        self.L = layer
        self.h = h
        A = ffn.layers[layer].self_attn
        self.A = A
        self.qw, self.kw = A.q_proj.weight, A.k_proj.weight
        self.vw, self.ow = A.v_proj.weight, A.o_proj.weight
        self.qb = h * HD
        self.kb = (h // 7) * HD
        self.Q = self.qw[self.qb:self.qb + HD]      # [64, hidden] row block
        self.K = self.kw[self.kb:self.kb + HD]
        self.note = note

    def sel(self, d: float):
        """always-on fixed-distance selector (phase rides the ONE lane)"""
        _sel_on_dim(self.Q, 0, d)
        _sel_k(self.K)
        return self

    def sel_dim(self, B: Bands, dim: int, d: float):
        _sel_on_dim(self.Q, dim, d)
        return self

    def sel_k(self):
        _sel_k(self.K)
        return self

    def kflag(self, B: Bands, pair: int, dim: Optional[int], g: float = G_GATE):
        _kflag(self.K, pair, dim, g)
        return self

    def qconst(self, pair: int, g: float = G_GATE):
        self.Q[pair, 0] += g
        return self

    def qon(self, B: Bands, pair: int, dim: int, g: float = G_GATE):
        self.Q[pair, dim] += g
        return self

    # gates
    def k_isbyte(self, B):
        return self.kflag(B, GATE_PAIR, B.ISBYTE[0])

    # v/o
    def v_bits(self, B):
        _vbits(self.vw, B, VL_BB)
        return self

    def v_mid(self, B):
        _vmid(self.vw, B, VL_MID)
        return self

    def v_one(self, B):
        _vone(self.vw, B, VL_ONE)
        return self

    def v_carry(self, B):
        self.vw[VL_CARRY, B.CARRY[0]] = 1.0
        return self

    def o_bits(self, B, dst0: int, n: int = 8):
        for j in range(n):
            self.ow[dst0 + j, self.qb + VL_BB + j] = 1.0
        return self

    def o_carry(self, B):
        self.ow[B.CIN[0], self.qb + VL_CARRY] = 1.0
        return self

    def o_mid_role(self, B):
        base = self.qb
        for m, nm in enumerate(MID_NAMES):
            if nm in ("PC", "AX", "SP", "BP", "STK"):
                self.ow[B.ROLE[0] + ROLE_NAMES.index(nm), base + VL_MID + m] = 1.0
            elif nm in ("MST", "MNP"):
                self.ow[B.ROLE[0] + ROLE_NAMES.index("MADDR"), base + VL_MID + m] = 1.0
        return self

    def o_bidx(self, B, j: int):
        self.ow[B.BIDX[0] + j - 1, self.qb + 60] = 1.0
        return self


# ====================================================================== wiring
def _wire_arithmetic_ffn(B: Bands, unit):
    """Low-word MUL and full-count SHL/arithmetic SHR, with bounded scratch.

    The helper is shared with a CPU gate over the actual FFN compiler. Inputs
    are full STK/AX patterns at the AX marker; only residual bands carry state.
    """
    one = B.ONE[0]
    root = B.ARITH_ROWS[0]
    for op in sorted(ARITH_OPS):
        for byte in range(4):
            unit(8, [(B.MSEL[0] + 5 + byte, 1.0), (B.OPB[0] + op, 1.0)],
                 [(one, 1.0)], [(root + byte, 1.0)], 1.5)
    unit(8, [(B.MSEL[0] + 5, 1.0), (B.OPB[0] + isa.MUL, 1.0)],
         [(one, 1.0)], [(B.MUL_EN[0], 1.0)], 1.5)
    for op in (isa.SHL, isa.SHR):
        unit(9, [(root, 1.0), (B.OPB[0] + op, 1.0)] +
             [(B.AZB[0] + bit, -2.0 / 3.0) for bit in range(5, 32)],
             [(one, 1.0)], [(B.SHIFT_SMALL[0], 1.0)], 28.5)

    # 528 products contribute only to the low 32 bits. Scale the columns and
    # carries by 1/128: even the worst column remains below four, preserving
    # the near-identity RMSNorm assumption of the surrounding construction.
    for left in range(32):
        for right in range(32 - left):
            degree = left + right
            unit(10, [(B.MUL_EN[0], 1.0),
                      (B.CMP_STK[0] + left, 2.0 / 3.0),
                      (B.AZB[0] + right, 2.0 / 3.0)], [(one, 1.0)],
                 [(B.MUL_COL[0] + degree // 4, (1 << (degree % 4)) / 128.0)], 2.5)
    previous_max = 0
    for column in range(8):
        raw_max = sum((degree + 1) * (1 << (degree % 4))
                      for degree in range(4 * column, 4 * column + 4))
        maximum = raw_max + previous_max // 16
        previous_max = maximum
        conditions = [(B.MUL_EN[0], 4.0), (B.MUL_COL[0] + column, 128.0)]
        if column:
            conditions.append((B.MUL_CARRY[0] + column - 1, 128.0))
        # H(s>=n) uses a saturated difference of two SiLUs. Its threshold lies
        # halfway between integers. Sharing each transition gives both digit
        # bits and carry, without storing a large unscaled partial product.
        for n in range(1, maximum + 1):
            writes = []
            for bit in range(4):
                change = ((n >> bit) & 1) - (((n - 1) >> bit) & 1)
                if change:
                    writes.append((B.ARITH_BITS[0] + 4 * column + bit, float(change)))
            if n % 16 == 0:
                writes.append((B.MUL_CARRY[0] + column, 1.0 / 128.0))
            unit(11 + column, conditions, [(one, 1.0)], writes, 4 + n - 0.75)
            unit(11 + column, conditions, [(one, 1.0)],
                 [(dim, -value) for dim, value in writes], 4 + n - 0.25)

    # The count is the complete unsigned AX word; it is NOT masked to five
    # bits. SHR sign-fills, matching the canonical fp32/fp64 runtimes.
    for op in (isa.SHL, isa.SHR):
        for count in range(32):
            conditions = [(root, 1.0), (B.OPB[0] + op, 1.0),
                          (B.SHIFT_SMALL[0], 1.0)] + [
                (B.AZB[0] + bit, (2.0 / 3.0) * (1 if count & (1 << bit) else -1))
                for bit in range(5)]
            for bit in range(32):
                source = bit - count if op == isa.SHL else min(bit + count, 31)
                if source >= 0:
                    unit(11, conditions, [(B.CMP_STK[0] + source, 1.0 / 3.0),
                                         (one, 0.5)],
                         [(B.ARITH_BITS[0] + bit, 1.0)], 7.5)
    unit(11, [(root, 1.0), (B.OPB[0] + isa.SHR, 1.0),
              (B.SHIFT_SMALL[0], -1.0)],
         [(B.CMP_STK[0] + 31, 1.0 / 3.0), (one, 0.5)],
         [(B.ARITH_BITS[0] + bit, 1.0) for bit in range(32)], 1.5)


def _wire(model, B: Bands, ffn: FFN):
    layers = model.model.layers
    heads: Dict[str, Tuple[int, int]] = {}

    def H(L: int, h: int, note: str) -> Head:
        hd = Head(ffn, L, h, note)
        heads[note] = (L, h)
        return hd

    def op_dim(o: int) -> int:
        return B.OPB[0] + o

    def op2_dim(o: int) -> int:
        return B.OPB2[0] + o

    def msel(o: int) -> int:
        return B.MSEL[0] + o

    def unit(L, gc, ut, wr, thr=None):
        return ffn.unit(L, gc, ut, wr, thr)

    def bos_park(h: Head, en_dim: int):
        """dead queries (enable dim 0) park on BOS whose v lanes are 0, so the
        head writes NOTHING instead of the uniform-average junk pattern."""
        h.Q[21, 0] += G_GATE
        h.Q[21, en_dim] -= G_GATE
        h.K[21, B.MID[0] + MID_NAMES.index("BOS")] += G_GATE

    iPC, iAX, iSP, iBP, iSTK = range(5)

    def vmap(L: int, group: int, what: str):
        vw = layers[L].self_attn.v_proj.weight[group * HD:(group + 1) * HD]
        if what == "mid":
            _vmid(vw, B, VL_MID)
            _vone(vw, B, VL_ONE)
            for nm in ("PC", "AX", "SP", "BP", "STK", "MST", "MNP"):
                vw[60, B.MID[0] + MID_NAMES.index(nm)] = 1.0
            if group == 1:      # g1's BIDX lane: MEM markers only (MVAL use)
                for nm in ("PC", "AX", "SP", "BP", "STK"):
                    vw[60, B.MID[0] + MID_NAMES.index(nm)] = 0.0
        elif what == "bits":
            _vbits(vw, B, VL_BB)
        elif what == "bits+iz":
            _vbits(vw, B, VL_BB)
        elif what == "bits+opb":
            _vbits(vw, B, VL_BB)
            _vone(vw, B, VL_ONE)
            for o in range(40):
                vw[VL_OPB + o, B.OPB[0] + o] = 1.0
        elif what == "imment":
            for j in range(32):
                vw[j, B.IMM_ENT[0] + j] = 1.0
        elif what == "bits+carry":
            _vbits(vw, B, VL_BB)
            vw[VL_CARRY, B.CARRY[0]] = 1.0
        elif what == "flags":
            vw[62, B.FZERO[0]] = 1.0
            vw[63, B.FLT[0]] = 1.0
        elif what == "valb":
            for j in range(32):
                vw[j, B.VALB[0] + j] = 1.0

    # ------------------------------------------------------------------ L0
    vmap(0, 0, "mid")
    vmap(0, 1, "mid")
    for j in range(1, 5):                       # role resolvers Delta=1..4
        h = H(0, j - 1, f"role{j}")
        h.sel(float(j)).qconst(GATE_PAIR).kflag(B, GATE_PAIR, B.ISMARK[0]).v_mid(B)
        # At displacement2042 the four-frequency sidelobe is0.97795 of its
        # peak, so the old marker bonus beat the exact nearby byte. Strengthen
        # only these positional queries; shared keys and class gates stay fixed.
        for pair in SEL_PAIRS:
            h.Q[pair, 0] *= ROLE_SELECTOR_GAIN
            h.Q[pair + HALFH, 0] *= ROLE_SELECTOR_GAIN
        h.o_mid_role(B).o_bidx(B, j)
    for d, nm2 in ((5, "gidx5"), (6, "gidx6")):  # entry conjuncts: idx BYTES
        h = H(0, 12 if d == 5 else 13, nm2)
        h.sel(float(d)).qconst(GATE_PAIR).kflag(B, GATE_PAIR, B.ISBYTE[0])
        h.vw[h.kb + 58, B.ISBYTE[0]] = 1.0
        h.ow[(B.G_IDX5 if d == 5 else B.G_IDX6)[0], h.qb + 58] = 1.0
    h = H(0, 11, "min7")                        # entry-row detect: Delta=7 is T_MIN
    h.sel(7.0).qconst(GATE_PAIR).kflag(B, GATE_PAIR, B.ISMARK[0])
    h.vw[h.kb + 59, B.MID[0] + MID_NAMES.index("MIN")] = 1.0
    h.ow[B.G_MIN7[0], h.qb + 59] = 1.0
    for j in range(5, 9):                       # MVAL rows: Delta=5..8, gated
        h = H(0, 7 + (j - 5), f"mval{j}")        # to MEM rows (a register row
        h.sel(float(j)).sel_k()                  # also has a marker at Delta=5)
        h.Q[GATE_PAIR, B.ISBYTE[0]] += G_GATE   # byte rows only
        # keys must be the MEM markers (MST/MNP): a register byte row also
        # sees its own section marker at Delta=5..8, which would straddle
        # BIDX.  Signed MEM-marker lane (no ROLE read: no deadlock).
        for nm2 in ("MST", "MNP"):
            h.K[GATE_PAIR, B.MID[0] + MID_NAMES.index(nm2)] += 2 * G_GATE
        h.K[GATE_PAIR, 0] -= 2 * G_GATE
        h.v_mid(B)
        for nm2 in ("PC", "AX", "SP", "BP", "STK", "MST", "MNP"):
            h.Q[21, B.MID[0] + MID_NAMES.index(nm2)] += 5000.0  # marker rows
        h.K[21, B.MID[0] + MID_NAMES.index("BOS")] += 5000.0     # park on BOS
        for m, nm in enumerate(MID_NAMES):
            if nm in ("MST", "MNP"):
                h.ow[B.ROLE[0] + ROLE_NAMES.index("MVAL"), h.qb + VL_MID + m] = 1.0
        h.o_bidx(B, j - 4)
    # L0 FFN
    for r in REGS:
        unit(0, [(B.MID[0] + MID_NAMES.index(r), 1.0)],
             [(0, 1.0)], [(B.ROLE[0] + ROLE_NAMES.index(r), 1.0)])
    for nm in ("MST", "MNP"):
        unit(0, [(B.MID[0] + MID_NAMES.index(nm), 1.0)],
             [(0, 1.0)], [(B.ROLE[0] + ROLE_NAMES.index("MADDR"), 1.0)])
    for s, rn in enumerate(REGS):
        unit(0, [(B.MID[0] + MID_NAMES.index(rn), 1.0)], [(0, 1.0)],
             [(msel(5 * s), 1.0)])
        for r in range(1, 5):
            unit(0, [(B.ROLE[0] + s, 1.0), (B.BIDX[0] + r - 1, 1.0)],
                 [(0, 1.0)], [(msel(5 * s + r), 1.0)])
    for nm in ("MST", "MNP"):
        unit(0, [(B.MID[0] + MID_NAMES.index(nm), 1.0)], [(0, 1.0)], [(msel(25), 1.0)])
    for r in range(1, 5):
        unit(0, [(B.ROLE[0] + ROLE_NAMES.index("MADDR"), 1.0),
                 (B.BIDX[0] + r - 1, 1.0)], [(0, 1.0)], [(msel(25 + r), 1.0)])
        unit(0, [(B.ROLE[0] + ROLE_NAMES.index("MVAL"), 1.0),
                 (B.BIDX[0] + r - 1, 1.0)], [(0, 1.0)], [(msel(29 + r), 1.0)])
    unit(0, [(B.MID[0] + MID_NAMES.index("END"), 1.0)], [(0, 1.0)], [(msel(34), 1.0)])
    EMIT_BYTE_OFFS = [o for o in range(35)
                      if (o < 25 and o % 5 <= 3) or 25 <= o <= 29 or 30 <= o <= 32]
    for o in EMIT_BYTE_OFFS:                  # L1: reads MSEL (written L0 FFN)
        unit(1, [(msel(o), 1.0)], [(0, 1.0)], [(B.EMITSB[0], 1.0)])
    unit(0, [(B.G_MIN7[0], 1.0), (B.G_IDX6[0], 1.0), (B.G_IDX5[0], 1.0),
             (B.ISBYTE[0], 1.0)], [(0, 1.0)], [(B.G_INSTRE[0], 1.0)], 3.5)

    # ------------------------------------------------------------------ L1
    vmap(1, 0, "bits+iz")
    vmap(1, 1, "bits+opb")

    def bytecopy(L, hnum, note, targets, role_idx, dst0, nbits=8, gate_dim=None):
        """distance-gated byte-value copy.  targets maps msel offset -> distance;
        keys gated ISBYTE + the given ROLE.  Returns the head."""
        h = H(L, hnum, note)
        for o, d in targets.items():
            if d >= 1:
                h.sel_dim(B, msel(o), float(d))
        h.sel_k()
        h.qconst(GATE_PAIR)
        h.kflag(B, GATE_PAIR, B.ISBYTE[0])
        h.Q[21, 0] += 100.0           # rows NOT in targets park on BOS --
        for o in targets:             # the park lane must DOMINATE the
            h.Q[21, msel(o)] -= 100.0  # ISBYTE gate (else non-target heads
        h.K[21, B.MID[0] + MID_NAMES.index("BOS")] += 100.0  # tie w/ byte keys)
        h.v_bits(B)
        h.o_bits(B, dst0, nbits)
        return h

    def phasecopy(L, hnum, note, targets, role_idx, dst0):
        # Retain bytecopy's distance selection and BOS parking, but copy the
        # embedding's two nibble phases instead of its eight binary lanes.
        h = bytecopy(L, hnum, note, targets, role_idx, dst0, nbits=0)
        for j in range(4):
            h.vw[h.kb + 8 + j, B.PHASE[0] + j] = 1.0
            h.ow[dst0 + j, h.qb + 8 + j] = 1.0
        return h

    for j in range(2):                          # PCB: prev PC bytes 0,1
        h = H(1, j, f"pcb{j}")                   # k-side REGISTER-role gate:
        for o in range(35):                      # program idx/imm tokens are
            h.sel_dim(B, msel(o), float(35 + o - (1 + j)))  # ISBYTE and a
        h.sel_k()                                # small-Delta sidelobe can
        h.qconst(GATE_PAIR)                      # read them (idx of instr 1 is
        h.kflag(B, GATE_PAIR, B.ISBYTE[0])       # B(1)!) -- structural kill
        h.Q[REGROLE_PAIR, 0] += G_GATE           # via register-ROLE lanes
        for r in range(5):
            h.K[REGROLE_PAIR + r, B.ROLE[0] + r] += 2 * G_GATE
            h.K[REGROLE_PAIR + r, 0] += -G_GATE
        h.v_bits(B)
        h.o_bits(B, B.PCB[0] + 8 * j)
    for j in range(4):                          # AZ: prev AX byte j == 0?
        h = H(1, 2 + j, f"az{j}")
        for o in range(35):
            d = 35 + o - (6 + j)
            if d >= 1:
                h.sel_dim(B, msel(o), float(d))
        h.sel_k()
        h.qconst(GATE_PAIR).kflag(B, GATE_PAIR, B.ISBYTE[0])
        h.v_bits(B)
        h.o_bits(B, B.AZB[0] + 8 * j)
    for j, d in ((0, 6), (1, 5)):                # instruction idx bytes
        h = H(1, 7 + j, f"idx{j}")
        h.sel_dim(B, B.G_INSTRE[0], float(d)).sel_k()
        h.Q[GATE_PAIR, B.G_INSTRE[0]] += G_GATE
        bos_park(h, B.G_INSTRE[0])
        h.kflag(B, GATE_PAIR, B.ISBYTE[0]).v_bits(B)
        h.o_bits(B, B.IDXB[0] + 8 * j)
    h = H(1, 9, "iop")                          # OP token at Delta=4
    h.sel_dim(B, B.G_INSTRE[0], 4.0).sel_k()
    h.Q[GATE_PAIR, B.G_INSTRE[0]] += G_GATE
    bos_park(h, B.G_INSTRE[0])
    h.kflag(B, GATE_PAIR, B.ISMARK[0])
    for o in range(40):
        h.vw[h.kb + VL_OPB + o, B.OPB[0] + o] = 1.0
        h.ow[B.OPB[0] + o, h.qb + VL_OPB + o] = 1.0
    for j in range(4):                          # imm bytes at Delta=3..0
        h = H(1, 10 + j, f"imm{j}")
        h.sel_dim(B, B.G_INSTRE[0], float(3 - j)).sel_k()
        h.Q[GATE_PAIR, B.G_INSTRE[0]] += G_GATE
        bos_park(h, B.G_INSTRE[0])
        h.kflag(B, GATE_PAIR, B.ISBYTE[0]).v_bits(B)
        h.o_bits(B, B.IMM_ENT[0] + 8 * j)

    # ------------------------------------------------------------------ L2
    vmap(2, 0, "bits+opb")
    vmap(2, 1, "imment")
    n_pc = 16
    Gf = G_MATCH

    def cam_qk(h: Head, qband, kband, n: int, kflag_dim):
        # symmetric +-pattern match: q = G*PCB, k = G*IDXB (both +-1.5 domains)
        for b in range(n):
            # Use both coordinates of each slow RoPE pair. The old eight
            # real coordinates discarded PC/index byte1 and aliased 0/256.
            p = MATCH_PAIR0 + (b % 8) + HALFH * (b // 8)
            h.Q[p, qband + b] += Gf
            h.K[p, kband + b] += Gf
        h.Q[GATE2_PAIR, 0] += G_GATE
        h.K[GATE2_PAIR, kflag_dim] += 2 * G_GATE
        h.K[GATE2_PAIR, 0] += -G_GATE

    h = H(2, 0, "fetch_op")
    cam_qk(h, B.PCB[0], B.IDXB[0], n_pc, B.G_INSTRE[0])
    for o in range(40):
        h.vw[h.kb + VL_OPB + o, B.OPB[0] + o] = 1.0
        h.ow[B.OPB[0] + o, h.qb + VL_OPB + o] = 1.0
    h = H(2, 7, "fetch_imm")
    cam_qk(h, B.PCB[0], B.IDXB[0], n_pc, B.G_INSTRE[0])
    for j in range(32):
        h.vw[h.kb + j, B.IMM_ENT[0] + j] = 1.0
        h.ow[B.IMMB[0] + j, h.qb + j] = 1.0
    for j in range(1):                          # PCB2: own-frame PC' byte0
        bytecopy(2, 1 + j, f"pcb2_{j}",
                 {o: o - (1 + j) for o in range(35) if o - (1 + j) >= 1},
                 iPC, B.PCB2[0] + 8 * j)
    h = H(2, 3, "fetch2_op")                     # early fetch of the NEXT op
    cam_qk(h, B.PCB2[0], B.IDXB[0], n_pc, B.G_INSTRE[0])
    for o in range(40):
        h.vw[h.kb + VL_OPB + o, B.OPB[0] + o] = 1.0
        # No output: OPB2 is arithmetic scratch; shared fetch Q/K/V stay intact.
    for o in sorted(STORE_OPS):                 # L2 FFN: LST, ZAX
        unit(2, [(op_dim(o), 1.0)], [(0, 1.0)], [(B.LST[0], 1.0)])
    # AZB is +-1.5 pattern: coef 2/3 normalizes to +-1 (all-clear sums to 32)
    unit(1, [(B.AZB[0] + j, -2.0 / 3.0) for j in range(32)], [(0, 1.0)],
         [(B.ZAX[0], 1.0)], 31.5)   # L1: AZB lands at L1-attn; ZAX at L2
    # was read same-layer by the BZ/BNZ BCONST units (dead read)
    for j in range(3):                     # wraparound: byte-row (not marker)
        unit(2, [(B.BIDX[0] + j, 1.0)], [(0, 1.0)], [(B.BYTEPOS[0], 1.0)])

    # ------------------------------------------------------------------ L3
    vmap(3, 0, "bits+carry")
    vmap(3, 1, "bits")
    h = H(3, 0, "prevb")                        # prev-frame same byte
    h.sel(34.0).qconst(GATE_PAIR).kflag(B, GATE_PAIR, B.ISBYTE[0])
    h.v_bits(B)
    h.o_bits(B, B.PREVB[0])
    bytecopy(3, 1, "stkb",
             {o: 19 for o in range(5, 9)},
             iSTK, B.STKB[0])
    bytecopy(3, 2, "axb2",
             {o: 34 for o in range(5, 9)},
             iAX, B.AXB2[0])
    # (cin head deleted: replaced by wraparound CIN below)
    # wraparound piece d: c_out = CA OR (MATCH AND t==255), all at L20-FFN
    # from THIS row's inputs: TLO/THI (L8/L9), CA (L9), and the input token's
    # BITB pattern (= emitted_{j-1}, in the row's own embedding at L0).
    for v in range(256):                   # EQ: token pattern == t
        lo, hi = v & 15, v >> 4
        cs = [(B.TLO[0] + lo, 1.0), (B.THI[0] + hi, 1.0),
              (B.BYTEPOS[0], 1.0)]
        for j in range(8):
            cs.append((B.BITB[0] + j, 2.0 / 3.0 if (v >> j) & 1 else -2.0 / 3.0))
        unit(20, cs, [(0, 1.0)], [(B.EQ[0], 1.0)], 10.5)
    # NADD: rows whose VBIT comes from a non-adder source (LMV/cmp/bitwise)
    for o in tuple(CMP_OPS) + tuple(BW_OPS) + tuple(ARITH_OPS) + (isa.LI, isa.LC):
        for m in range(5, 9):
            unit(20, [(msel(m), 1.0), (op_dim(o), 1.0)], [(0, 1.0)],
                 [(B.NADD[0], 1.0)], 1.5)
    for m in range(20, 24):                # STK default = not PSH/JSR
        unit(20, [(msel(m), 1.0), (op_dim(isa.PSH), -1.0),
                 (op_dim(isa.JSR), -1.0)], [(0, 1.0)], [(B.NADD[0], 1.0)], 0.5)
    for m in list(range(0, 5)) + list(range(15, 20)):   # PC/BP LEV = LMV
        unit(20, [(msel(m), 1.0), (op_dim(isa.LEV), 1.0)], [(0, 1.0)],
             [(B.NADD[0], 1.0)], 1.5)
    # CIN units at L21 (EQ is written at L20-FFN: same-layer reads are dead).
    # c_out = CA OR (NOT EQ AND t==255): the negation folds into the threshold
    # (BYTEPOS+TLO15+THI15 = 3 with EQ contributing -1 -> fires only when EQ=0).
    unit(21, [(B.BYTEPOS[0], 1.0), (B.CA[0], 1.0)], [(0, 1.0)],
         [(B.CIN[0], 1.0)], 1.5)           # c_out |= CA
    unit(21, [(B.BYTEPOS[0], 1.0), (B.TLO[0] + 15, 1.0), (B.THI[0] + 15, 1.0),
              (B.EQ[0], -1.0)], [(0, 1.0)], [(B.CIN[0], 1.0)], 2.5)
    for j in range(4):
        bytecopy(3, (4, 5, 6, 13)[j], f"qaxb{j}",
                  {o: 35 + o - (6 + j) for o in range(5, 9)}, iAX, B.QAXB[0] + 8 * j)
    for j in range(3):
        bytecopy(3, 7 + j, f"qspb{j}",
                 {20 + r: (20 + r) - (11 + j) for r in range(4)}, iSP,
                 B.QSPB[0] + 8 * j)
    bytecopy(6, 4, "qspb3", {20 + r: 20 + r - 14 for r in range(4)},
              iSP, B.QSPB[0] + 24)
    for j in range(4):
        bytecopy(3, (10, 11, 12, 3)[j], f"qbpb{j}",
                 {**{15 + r: 35 + (15 + r) - (16 + j) for r in range(4)},
                  **{10 + r: 35 + (10 + r) - (16 + j) for r in range(4)},
                  **{5 + r: 35 + (5 + r) - (16 + j) for r in range(4)},
                  **{r: 35 + r - (16 + j) for r in range(5)}},
                 iBP,                          # SP rows too: LEV's sp' = bp+8
                 B.QBPB[0] + 8 * j)
    # Byte keys: four real emitted MEM values, and early SI/SC AX values.
    # The early keys forward the current store to STK before MEM emits.
    for o in sorted(STORE_OPS):
        for offset in ((30,) if o == isa.SC else range(30, 34)):
            unit(3, [(op_dim(o), 1.0), (msel(offset), 1.0)], [(0, 1.0)],
                 [(B.G_MEME[0], 1.0)], 1.5)
    for o in (isa.SI, isa.SC):
        for offset in ((6,) if o == isa.SC else range(6, 10)):
            unit(3, [(op_dim(o), 1.0), (msel(offset), 1.0)], [(0, 1.0)],
                 [(B.G_MEME[0], 1.0)], 1.5)
    unit(3, [(msel(33), 1.0), (B.LST[0], -1.0)], [(0, 1.0)],
         [(B.G_MNPE[0], 1.0)], 0.5)
    # Preserve the actual token's value before marker-emission echo clearing.
    # An MNP sink gets its emitted zero byte, never an address-content phase.
    for bit in range(8):
        unit(4, [(B.G_MEME[0], 1.0), (B.G_MNPE[0], 1.0)],
             [(B.BITB[0] + bit, 1.0)], [(B.MBYTE[0] + bit, 1.0)], 0.5)

    # ------------------------------------------------------------------ L4
    vmap(4, 0, "bits")
    vmap(4, 1, "bits")
    for j in range(4):                          # CPAXB: own AX' byte j
        bytecopy(4, j, f"cpaxb{j}",
                 {20 + j: (20 + j) - (6 + j), 29 + j: 23}, iAX, B.CPAXB[0])
    for j in range(4):                          # CPSPB: own SP' byte j
        bytecopy(4, 4 + j, f"cpspb{j}",
                 {15 + j: (15 + j) - (11 + j), 25 + j: (25 + j) - (11 + j)},
                 iSP, B.CPSPB[0])
    for j in range(4):                          # CPSTKB: prev STK byte j
        bytecopy(4, 8 + j, f"cpstkb{j}",
                 {25 + j: 35 + (25 + j) - (21 + j)}, iSTK, B.CPSTKB[0])
    for j in range(2):                          # CPBPPB: prev BP bytes
        bytecopy(4, 12 + j, f"cpbppb{j}",
                 {29 + j: 35 + (29 + j) - (16 + j), 20 + j: 39}, iBP, B.CPBPPB[0])

    # ------------------------------------------------------------------ L5
    vmap(5, 0, "bits")
    vmap(5, 1, "bits")
    for j in range(2, 4):
        bytecopy(5, j - 2, f"cpbppb{j}",
                 {29 + j: 35 + (29 + j) - (16 + j), 20 + j: 39}, iBP, B.CPBPPB[0])
    for j in range(4):                          # PCPB2: prev PC byte j
        bytecopy(5, 2 + j, f"pcpb2_{j}",
                 {20 + j: 35 + (20 + j) - (1 + j), 29 + j: 35 + (29 + j) - (1 + j)},
                 iPC, B.PCPB2[0])
    for j in range(4):                          # SPPB2: prev SP byte j
        bytecopy(5, 6 + j, f"sppb2_{j}",
                 {25 + j: 35 + (25 + j) - (11 + j)}, iSP, B.SPPB2[0])
    for j in range(4):  # raw base address of each emitted/forwarded byte key
        targets = {30 + k: 30 + k - (26 + j) for k in range(4)}
        targets.update({6 + k: 35 + 6 + k - (21 + j) for k in range(4)})
        bytecopy(5, 10 + j, f"madrb{j}", targets, iSTK, B.VALB[0] + 8*j)

    # ------------------------------------------------------------------ L9
    Gm = G_MEM
    h = H(22, 7, "memcam")
    for nib in range(8):
        p = MATCH_PAIR0 + nib
        for component in range(2):
            h.Q[p + component * HALFH, B.MQB[0] + 2 * nib + component] += Gm
            h.K[p + component * HALFH, B.ADRB[0] + 2 * nib + component] += Gm
    # The BOS key has zero value and a score between an exact match (8)
    # and a one-nibble mismatch (7 + cos(pi/8)). Thus absent words read zero.
    # RoPE gives a finite history horizon; this is measured, not an unbounded
    # address/history claim. Address identity itself includes all 32 bits.
    sink_gain = math.sqrt(7.96) * Gm
    h.Q[GATE_PAIR, 0] += sink_gain
    h.K[GATE_PAIR, B.MID[0] + MID_NAMES.index("BOS")] += sink_gain
    h.K[GATE_PAIR, B.G_MNPE[0]] += sink_gain
    # recency lane doubles as the load-enable gate: -R^2 keeps every store key
    # below the sink on non-load rows; +R^2 cos(theta Delta) breaks ties toward
    # the latest store among exact matches (theta_23 monotone over ~64k tokens).
    h.Q[REC_PAIR, B.LMQ[0]] += 2 * R_REC
    h.Q[REC_PAIR, 0] += -R_REC
    h.K[REC_PAIR, B.G_MEME[0]] += 2 * R_REC
    h.K[REC_PAIR, 0] += -R_REC
    # Give BOS the same recency baseline as store keys. Otherwise the 2R^2
    # store bonus can overwhelm a one-nibble mismatch and break zero-fill.
    h.K[REC_PAIR, B.MID[0] + MID_NAMES.index("BOS")] += 2 * R_REC
    h.K[REC_PAIR, B.G_MNPE[0]] += 2 * R_REC
    h.vw[h.kb + 63, B.G_MEME[0]] = 1.0     # winner's key-ness: 1 for a
    h.ow[B.LMATCH[0], h.qb + 63] = 1.0     # real store, 0 for the BOS sink
    for j in range(8):
        h.vw[h.kb + j, B.MBYTE[0] + j] = 1.0
        h.vw[h.kb + j, B.MID[0] + MID_NAMES.index("BOS")] = -1.5
        h.ow[B.LMV[0] + j, h.qb + j] = 1.0

    # ================= FFN tables ============================================
    ONE = B.ONE[0]

    def rcond(role_idx, extra, r):
        """conditions for 'this row computes byte r of section role_idx'.
        Thresholds are DYNAMIC over positive conds (#pos - 0.5): the old
        hardcoded 1.5/2.5 did not count extra conditions like ZAX, so a
        BZ route fired on BOTH ZAX values (thr 2.0 vs sums 2 or 3)."""
        cs = [(B.ROLE[0] + role_idx, 1.0)] + list(extra)
        npos = sum(1.0 for _, c in cs if c > 0)
        if r == 0:
            return cs + [(B.BIDX[0] + j, -1.0) for j in range(4)], npos - 0.5
        # npos counts cs positives BEFORE BIDX: fire-sum = npos+1 (BIDX set)
        # vs thr npos+0.5 -> margin 0.5; wrong-row sum npos < thr -> dead.
        return cs + [(B.BIDX[0] + r - 1, 1.0)], npos + 0.5

    def route8(L, conds, thr, src0, dst0, mode="plain"):
        """8 units writing dst_j from src_j.  modes: plain (identity, 0/1);
        pat (pattern +/-1.5 -> 0/1); inv01 (1 - b); negpat (-pattern -> 0/1);
        emit01 (0/1 -> +/-4 emission scale)"""
        for j in range(8):
            if src0 is None:
                ut = [] if mode in ("plain", "pat") else [(ONE, 1.0)]
                val = 1.0
            elif mode == "plain":
                ut, val = [(src0 + j, 1.0)], 1.0
            elif mode == "pat":
                ut, val = [(src0 + j, 1.0 / 3.0), (ONE, 0.5)], 1.0
            elif mode == "inv01":
                ut, val = [(ONE, 1.0), (src0 + j, -1.0)], 1.0
            elif mode == "negpat":
                ut, val = [(ONE, 0.5), (src0 + j, -1.0 / 3.0)], 1.0
            elif mode == "emit01":
                ut, val = [(src0 + j, 4.0), (ONE, -2.0)], 4.0
            else:
                raise ValueError(mode)
            unit(L, conds, ut, [(dst0 + j, val)], thr)

    def copy_units(L, conds, thr, src0, dst0, n=8, mode="plain"):
        for k in range(n):
            if src0 is None:
                ut = []
            elif mode == "plain":
                ut = [(src0 + k, 1.0)]
            elif mode == "pat":
                ut = [(src0 + k, 1.0 / 3.0), (ONE, 0.5)]
            elif mode == "emit01":
                ut = [(src0 + k, 4.0), (ONE, -2.0)]
            elif mode == "pat3":            # 0/1 -> +-1.5
                ut = [(src0 + k, 3.0), (ONE, -1.5)]
            elif mode == "patx4":           # +-1.5 -> +-8 (dominates the
                ut = [(src0 + k, 8.0 / 3.0)]  # marker MID=8 at VBIT=0 ZFOD)
            else:
                raise ValueError(mode)
            unit(L, conds, ut, [(dst0 + k, 1.0 if mode != "emit01" else 1.5)], thr)

    # ---- A/B operand routing (L3 FFN) --------------------------------------
    PC_DEF = [isa.IMM, isa.PSH, isa.ADD, isa.SUB, isa.LI, isa.LC, isa.SI, isa.SC,
              isa.ENT, isa.ADJ, isa.NOP, isa.HALT] + list(CMP_OPS) + list(BW_OPS) + list(ARITH_OPS) + [isa.LEA]
    for oi, o in enumerate(PC_DEF):        # PC: A=PREVB, B=+1 (split L3/L4)
        Lr = 3 if oi < 8 else 4
        for r in range(4):
            cs, t = rcond(0, [(op_dim(o), 1.0)], r)
            route8(Lr, cs, t, B.PREVB[0], B.A_BITS[0], "pat")
        cs, t = rcond(0, [(op_dim(o), 1.0)], 0)
        unit(2, cs, [(ONE, 1.0)], [(B.BCONST[0], 1.0)], t)
        route8(Lr, cs, t, B.BCONST[0], B.B_BITS[0], "plain")  # const byte 0 only
    for o in (isa.JMP, isa.JSR):           # PC branch: A=IMMB, B=0  (L2 FFN)
        for r in range(4):
            cs, t = rcond(0, [(op_dim(o), 1.0)], r)
            route8(3, cs, t, B.IMMB[0] + 8 * r, B.A_BITS[0], "pat")
    for o, zc in ((isa.BZ, 1.0), (isa.BNZ, -1.0)):   # taken -> imm (BZ
    # branches on AX==0 i.e. ZAX=1; the polarities were swapped).  Dynamic
    # rcond thresholds already land fire-sums at +0.5: no extra margin (the
    # old +0.5 put boundary sums exactly AT threshold -> silu(0) = 0).
        for r in range(4):
            cs, t = rcond(0, [(op_dim(o), 1.0), (B.ZAX[0], zc)], r)
            route8(3, cs, t, B.IMMB[0] + 8 * r, B.A_BITS[0], "pat")
    for o, zc in ((isa.BZ, -1.0), (isa.BNZ, 1.0)):   # not taken -> pc+1
        for r in range(4):
            cs, t = rcond(0, [(op_dim(o), 1.0), (B.ZAX[0], zc)], r)
            route8(3, cs, t, B.PREVB[0], B.A_BITS[0], "pat")
        cs, t = rcond(0, [(op_dim(o), 1.0), (B.ZAX[0], zc)], 0)
        unit(2, cs, [(ONE, 1.0)], [(B.BCONST[0], 1.0)], t)
        route8(3, cs, t, B.BCONST[0], B.B_BITS[0])
    for r in range(4):                     # PC LEV: A=QBPB, B=+4 (bp+4 query)
        cs, t = rcond(0, [(op_dim(isa.LEV), 1.0)], r)
        route8(3, cs, t, B.QBPB[0] + 8 * r, B.A_BITS[0], "pat")
        unit(3, cs, [(ONE, 1.0)], [(B.BCONST[0] + 2, 1.0)], t)
        route8(3, cs, t, B.BCONST[0], B.B_BITS[0], "plain")
    AX_COPY = [isa.PSH, isa.JMP, isa.JSR, isa.BZ, isa.BNZ, isa.LI, isa.LC, isa.SI,
               isa.SC, isa.ENT, isa.ADJ, isa.LEV, isa.NOP, isa.HALT] \
              + list(CMP_OPS) + list(BW_OPS)
    for o in AX_COPY:                      # AX default: A=PREVB  (L2 FFN)
        for r in range(4):
            cs, t = rcond(1, [(op_dim(o), 1.0)], r)
            route8(3, cs, t, B.PREVB[0], B.A_BITS[0], "pat")
    for r in range(4):                     # AX IMM: A=IMMB  (L2 FFN)
        cs, t = rcond(1, [(op_dim(isa.IMM), 1.0)], r)
        route8(3, cs, t, B.IMMB[0] + 8 * r, B.A_BITS[0], "pat")
    for r in range(4):                     # AX LEA = previous BP + (imm << 2)
        cs, t = rcond(1, [(op_dim(isa.LEA), 1.0)], r)
        route8(3, cs, t, B.QBPB[0] + 8 * r, B.A_BITS[0], "pat")
        route8(3, cs, t, B.IMM2[0] + 8 * r, B.B_BITS[0], "plain")
    for o, inv in ((isa.ADD, False), (isa.SUB, True)):   # AX ALU: A=STKB, B=AXB2
        for r in range(4):
            cs, t = rcond(1, [(op_dim(o), 1.0)], r)
            route8(3, cs, t, B.STKB[0], B.A_BITS[0], "pat")
            route8(3, cs, t, B.AXB2[0], B.B_BITS[0], "negpat" if inv else "pat")
        if inv:
            cs0, t0 = rcond(1, [(op_dim(o), 1.0)], 0)
            unit(3, cs0, [(ONE, 1.0)], [(B.CIN[0], 1.0)], t0)
    SP_POP = [isa.ADD, isa.SUB, isa.SI, isa.SC] + list(CMP_OPS) + list(BW_OPS) + list(ARITH_OPS)
    for o in SP_POP:                       # SP pops: A=PREVB, B=+4
        for r in range(4):
            cs, t = rcond(2, [(op_dim(o), 1.0)], r)
            route8(3, cs, t, B.PREVB[0], B.A_BITS[0], "pat")
        cs, t = rcond(2, [(op_dim(o), 1.0)], 0)
        unit(2, cs, [(ONE, 1.0)], [(B.BCONST[0] + 2, 1.0)], t)
        route8(3, cs, t, B.BCONST[0], B.B_BITS[0], "plain")
    SP_COPY = [isa.IMM, isa.LI, isa.LC, isa.JMP, isa.BZ, isa.BNZ, isa.NOP,
               isa.HALT, isa.LEA]
    for o in SP_COPY:                      # SP unchanged: A=PREVB, B=0
        for r in range(4):
            cs, t = rcond(2, [(op_dim(o), 1.0)], r)
            route8(3, cs, t, B.PREVB[0], B.A_BITS[0], "pat")
    for o in (isa.PSH, isa.JSR):           # SP: A=PREVB, B=-4
        cs, t = rcond(2, [(op_dim(o), 1.0)], 0)
        route8(3, cs, t, B.PREVB[0], B.A_BITS[0], "pat")
        unit(2, cs, [(ONE, 1.0)], [(B.BCONST[0] + 2, 1.0)], t)
        route8(3, cs, t, B.BCONST[0], B.B_BITS[0], "inv01")
        for r in range(1, 4):            # high bytes: ~0 = all ones
            cs, t = rcond(2, [(op_dim(o), 1.0)], r)
            route8(3, cs, t, B.PREVB[0], B.A_BITS[0], "pat")
            unit(3, cs, [(ONE, 1.0)], [(B.B_BITS[0] + j, 1.0) for j in range(8)], t)
    cs0, t0 = rcond(2, [(op_dim(isa.PSH), 1.0)], 0)   # dedented: was inside
    unit(3, cs0, [(ONE, 1.0)], [(B.CIN[0], 1.0)], t0)  # the PSH/JSR loop ->
    cs0, t0 = rcond(2, [(op_dim(isa.JSR), 1.0)], 0)    # fired TWICE (CIN=2)
    unit(3, cs0, [(ONE, 1.0)], [(B.CIN[0], 1.0)], t0)
    for r in range(4):                     # SP ADJ: B=+IMM2 ; ENT: B=-IMM2P
        cs, t = rcond(2, [(op_dim(isa.ADJ), 1.0)], r)
        route8(3, cs, t, B.PREVB[0], B.A_BITS[0], "pat")
        route8(3, cs, t, B.IMM2[0] + 8 * r, B.B_BITS[0], "plain")
        cs, t = rcond(2, [(op_dim(isa.ENT), 1.0)], r)
        route8(3, cs, t, B.PREVB[0], B.A_BITS[0], "pat")
        route8(3, cs, t, B.IMM2P[0] + 8 * r, B.B_BITS[0], "inv01")
    cs0, t0 = rcond(2, [(op_dim(isa.ENT), 1.0)], 0)
    unit(3, cs0, [(ONE, 1.0)], [(B.CIN[0], 1.0)], t0)
    for r in range(4):                     # SP LEV: A=QBPB, B=+8
        cs, t = rcond(2, [(op_dim(isa.LEV), 1.0)], r)
        route8(3, cs, t, B.QBPB[0] + 8 * r, B.A_BITS[0], "pat")
    cs, t = rcond(2, [(op_dim(isa.LEV), 1.0)], 0)
    unit(2, cs, [(ONE, 1.0)], [(B.BCONST[0] + 3, 1.0)], t)
    route8(3, cs, t, B.BCONST[0], B.B_BITS[0], "plain")
    BP_DEF = [isa.IMM, isa.PSH, isa.ADD, isa.SUB, isa.LI, isa.LC, isa.SI, isa.SC,
              isa.JMP, isa.JSR, isa.BZ, isa.BNZ, isa.ADJ, isa.NOP,
              isa.HALT, isa.LEA] + list(CMP_OPS) + list(BW_OPS) + list(ARITH_OPS)
    for o in BP_DEF:                       # BP default: A=PREVB
        for r in range(4):
            cs, t = rcond(3, [(op_dim(o), 1.0)], r)
            route8(3, cs, t, B.PREVB[0], B.A_BITS[0], "pat")
    for r in range(4):                     # BP ENT: A=CPSPB (L4: CPSPB is L4-attn)
        cs, t = rcond(3, [(op_dim(isa.ENT), 1.0)], r)
        route8(4, cs, t, B.CPSPB[0], B.A_BITS[0], "pat")
        route8(4, cs, t, B.IMM2[0] + 8 * r, B.B_BITS[0], "plain")
    for r in range(4):                     # STK PSH: A=CPAXB (L4: CPAXB is an
        cs, t = rcond(4, [(op_dim(isa.PSH), 1.0)], r)      # L4-attn band)
        route8(4, cs, t, B.CPAXB[0], B.A_BITS[0], "pat")
        cs, t = rcond(4, [(op_dim(isa.JSR), 1.0)], r)      # JSR: A=PCPB2 (L5)
        route8(5, cs, t, B.PCPB2[0], B.A_BITS[0], "pat")
    cs, t = rcond(4, [(op_dim(isa.JSR), 1.0)], 0)
    unit(2, cs, [(ONE, 1.0)], [(B.BCONST[0], 1.0)], t)
    route8(3, cs, t, B.BCONST[0], B.B_BITS[0], "plain")
    for o in (isa.PSH, isa.JSR):           # MADDR: A=CPSPB (L4: after copies)
        for r in range(4):
            cs, t = rcond(5, [(op_dim(o), 1.0)], r)
            route8(4, cs, t, B.CPSPB[0], B.A_BITS[0], "pat")
    for o in (isa.SI, isa.SC):             # MADDR SI/SC: A=CPSTKB
        for r in range(4):
            cs, t = rcond(5, [(op_dim(o), 1.0)], r)
            route8(4, cs, t, B.CPSTKB[0], B.A_BITS[0], "pat")
    cs, t = rcond(5, [(op_dim(isa.ENT), 1.0)], 0)
    route8(5, cs, t, B.SPPB2[0], B.A_BITS[0], "pat")
    unit(2, cs, [(ONE, 1.0)], [(B.BCONST[0] + 2, 1.0)], t)
    route8(3, cs, t, B.BCONST[0], B.B_BITS[0], "inv01")
    for r in range(1, 4):                 # MADDR ENT high bytes: ~0 = ones
        cs, t = rcond(5, [(op_dim(isa.ENT), 1.0)], r)
        route8(5, cs, t, B.SPPB2[0], B.A_BITS[0], "pat")
        unit(3, cs, [(ONE, 1.0)], [(B.B_BITS[0] + j, 1.0) for j in range(8)], t)
    cs0, t0 = rcond(5, [(op_dim(isa.ENT), 1.0)], 0)
    unit(3, cs0, [(ONE, 1.0)], [(B.CIN[0], 1.0)], t0)
    for o in (isa.PSH,):                   # MVAL: A=CPAXB (L4)
        for r in range(4):
            cs, t = (rcond(5, [(op_dim(o), 1.0)], 4) if r == 0 else
                     rcond(6, [(op_dim(o), 1.0)], r))   # MVAL b0 lives on
            route8(4, cs, t, B.CPAXB[0], B.A_BITS[0], "pat")  # row 29 = MADDR b4
    for o in (isa.SI, isa.SC):             # MVAL b0: AX (L4)
        cs, t = rcond(5, [(op_dim(o), 1.0)], 4)
        route8(4, cs, t, B.CPAXB[0], B.A_BITS[0], "pat")
    for r in range(1, 4):                 # SI stores all four value bytes.
        cs, t = rcond(6, [(op_dim(isa.SI), 1.0)], r)
        route8(4, cs, t, B.CPAXB[0], B.A_BITS[0], "pat")
    for r in range(4):                     # MVAL JSR: A=PCPB2,+1 ; ENT: CPBPPB (L5)
        cs, t = (rcond(5, [(op_dim(isa.JSR), 1.0)], 4) if r == 0 else
                 rcond(6, [(op_dim(isa.JSR), 1.0)], r))
        route8(5, cs, t, B.PCPB2[0], B.A_BITS[0], "pat")
    cs, t = rcond(5, [(op_dim(isa.JSR), 1.0)], 4)
    unit(4, cs, [(ONE, 1.0)], [(B.BCONST[0], 1.0)], t)
    route8(5, cs, t, B.BCONST[0], B.B_BITS[0], "plain")
    for r in range(4):
        cs, t = (rcond(5, [(op_dim(isa.ENT), 1.0)], 4) if r == 0 else
                 rcond(6, [(op_dim(isa.ENT), 1.0)], r))
        route8(5, cs, t, B.CPBPPB[0], B.A_BITS[0], "pat")
    # IMM2 = imm<<2 ; IMM1 = imm+1 ; IMM2P = (imm+1)<<2   (L3 FFN)
    # IMMB is pattern (+-1.5); IMM2/IMM1/TB are 0/1.
    for j in range(2, 32):
        unit(2, [], [(B.IMMB[0] + j - 2, 1.0 / 3.0), (ONE, 0.5)],
             [(B.IMM2[0] + j, 1.0)], -0.5)
    # Compute (imm+1)<<2 directly from input bits. The previous three-stage
    # chain wrote TB/IMM1/IMM2P in one FFN, so every dependent read saw zero.
    for j in range(2, 32):
        bit = j - 2
        dst = B.IMM2P[0] + j
        if bit == 0:
            unit(2, [], [(ONE, 0.5), (B.IMMB[0], -1.0 / 3.0)], [(dst, 1.0)], -0.5)
            continue
        unit(2, [], [(ONE, 0.5), (B.IMMB[0] + bit, 1.0 / 3.0)], [(dst, 1.0)], -0.5)
        lower = [(B.IMMB[0] + k, 2.0 / 3.0) for k in range(bit)]
        for sign in (-1, 1):
            unit(2, lower + [(B.IMMB[0] + bit, sign * 2.0 / 3.0)],
                 [(ONE, 1.0)], [(dst, -sign)], bit + 0.5)
    unit(2, [(op_dim(isa.ENT), 1.0)] + [(B.IMMB[0] + j, -2.0 / 3.0) for j in range(30)],
         [(ONE, 1.0)], [(B.ENT_ZERO[0], 1.0)], 30.5)

    # marker rows (byte 0): clear the stale carry read from the previous
    # section's byte-3 row; SUB/complement units then set CIN=1 (byte 0 only).
    for r in range(7):
        unit(3, [(B.ROLE[0] + r, 1.0)] + [(B.BIDX[0] + j, -1.0) for j in range(4)],
             [(B.CIN[0], -1.0)], [(B.CIN[0], 1.0)], 0.5)

    # ---- nibble decode (L4 FFN) --------------------------------------------
    def nib_decode(L, src0, dst0):
        for x in range(16):          # nibble VALUES 0..15 (dst slots 0..15)
            bits = [(src0 + k, 1.0 if (x >> k) & 1 else -1.0) for k in range(4)]
            unit(L, bits, [(0, 1.0)], [(dst0 + x, 1.0)])
    # wraparound pieces b-c: prev-row operand copy + t-LUT (inert until d)
    h = H(6, 11, "wacopy")            # g1 h11 (g0 h0-3 = mvalb absorb)
    # The previous operand row can be a section marker (byte0's computation)
    # or a byte. A byte-only key bonus lets a distant byte beat that legitimate
    # marker at selector sidelobes. Select by position without a type gate.
    h.sel_dim(B, B.BYTEPOS[0], 1.0).sel_k()
    h.Q[21, 0] += 100.0                    # non-BYTEPOS rows park on BOS
    h.Q[21, B.BYTEPOS[0]] -= 100.0
    h.K[21, B.MID[0] + MID_NAMES.index("BOS")] += 100.0
    for j in range(8):                     # v = row-above's A_BITS/B_BITS
        h.vw[h.kb + j, B.A_BITS[0] + j] = 1.0
        h.vw[h.kb + 8 + j, B.B_BITS[0] + j] = 1.0
        h.ow[B.A2B[0] + j, h.qb + j] = 1.0
        h.ow[B.B2B[0] + j, h.qb + 8 + j] = 1.0
    # decode2 at L7: A2B/B2B bits -> A2/B2 nibble one-hots
    nib_decode(7, B.A2B[0], B.A2[0])
    nib_decode(7, B.A2B[0] + 4, B.A2[0] + 16)
    nib_decode(7, B.B2B[0], B.B2[0])
    nib_decode(7, B.B2B[0] + 4, B.B2[0] + 16)
    # t-lo LUT at L8: t_lo = a_lo+b_lo (no carry-in), TCARRY
    for x in range(16):
        for y in range(16):
            v = (x + y) % 16
            wr = [(B.TLO[0] + v, 1.0)]
            if x + y >= 16:
                wr.append((B.TCARRY[0], 1.0))
            unit(8, [(B.A2[0] + x, 1.0), (B.B2[0] + y, 1.0)],
                 [(0, 1.0)], wr)
    # t-hi LUT at L9: t_hi = a_hi+b_hi+TCARRY, CA
    for x in range(16):
        for y in range(16):
            for c in (0, 1):
                v = (x + y + c) % 16
                wr = [(B.THI[0] + v, 1.0)]
                if x + y + c >= 16:
                    wr.append((B.CA[0], 1.0))
                unit(9, [(B.A2[0] + 16 + x, 1.0), (B.B2[0] + 16 + y, 1.0),
                         (B.TCARRY[0], 1.0 if c else -1.0)], [(0, 1.0)], wr)

    nib_decode(21, B.A_BITS[0], B.ANIB[0])
    nib_decode(21, B.A_BITS[0] + 4, B.ANIB[0] + 16)
    nib_decode(21, B.B_BITS[0], B.BNIB[0])
    nib_decode(21, B.B_BITS[0] + 4, B.BNIB[0] + 16)

    # ---- nibble adder LUTs (L5 lo, L6 hi) ----------------------------------
    for x in range(16):                  # LO nibble LUT (slots 0..15)
        for y in range(16):
            for c in (0, 1):
                cs = [(B.ANIB[0] + x, 1.0), (B.BNIB[0] + y, 1.0),
                      (B.CIN[0], 1.0 if c else -1.0), (B.EMITSB[0], 1.0),
                      (B.NADD[0], -1.0)]
                v = (x + y + c) % 16
                wr = []
                if x + y + c >= 16:
                    wr.append((B.CARRY_LO[0], 1.0))
                for j in range(4):          # emit lo-nibble bits directly
                    wr.append((B.VBIT[0] + j, 4.0 if (v >> j) & 1 else -4.0))
                unit(22, cs, [(0, 1.0)], wr)
    for x in range(16):                  # HI nibble LUT (slots 16..31)
        for y in range(16):
            for c in (0, 1):
                cs = [(B.ANIB[0] + 16 + x, 1.0), (B.BNIB[0] + 16 + y, 1.0),
                      (B.CARRY_LO[0], 1.0 if c else -1.0), (B.EMITSB[0], 1.0),
                      (B.NADD[0], -1.0)]
                v = (x + y + c) % 16
                wr = []
                if x + y + c >= 16:
                    wr.append((B.CARRY[0], 1.0))
                for j in range(4):          # emit hi-nibble bits directly
                    wr.append((B.VBIT[0] + 4 + j, 4.0 if (v >> j) & 1 else -4.0))
                unit(23, cs, [(0, 1.0)], wr)

    # (SUMBITS OR units + ZB removed: bands reclaimed; cmp/LEV rewire when gated)

    # ---- Byte-address queries and keys, modulo 2**32 ---------------------
    # QAXB/QSPB share raw32 storage on disjoint AX/STK rows. LEV uses that
    # same storage on PC/BP rows. QOFF marks +0..7; each byte queries separately.
    for m in range(5, 9):
        for op, offset in ((isa.LI, m-5), (isa.LC, 0)):
            unit(4, [(msel(m), 1.0), (op_dim(op), 1.0)], [(ONE, 1.0)],
                 [(B.QOFF[0]+offset, 1.0), (B.LMQ[0], 1.0)], 1.5)
    for m in range(20, 24):
        unit(4, [(msel(m), 1.0), (op_dim(isa.PSH), -1.0),
                 (op_dim(isa.JSR), -1.0)], [(ONE, 1.0)],
             [(B.QOFF[0]+m-20, 1.0), (B.LMQ[0], 1.0)], 0.5)
    for m, offset in [(m, m+4) for m in range(4)] + [(m, m-15) for m in range(15,19)]:
        cs = [(msel(m), 1.0), (op_dim(isa.LEV), 1.0)]
        copy_units(4, cs, 1.5, B.QBPB[0], B.QAXB[0], n=32)
        unit(4, cs, [(ONE, 1.0)],
             [(B.QOFF[0]+offset, 1.0), (B.LMQ[0], 1.0)], 1.5)

    def phase_address(raw, destination, carries, offset, conditions, threshold,
                      carry_layer, phase_layer):
        # +offset<8: a carry into nibble n requires upper low bits all one
        # and the low three-bit value >=8-offset. Each pattern is disjoint.
        if offset:
            for nib in range(1, 8):
                for low in range(8-offset, 8):
                    cs = conditions + [(raw+bit, 2.0/3.0) for bit in range(3,4*nib)]
                    cs += [(raw+bit, (2*((low>>bit)&1)-1)*2.0/3.0) for bit in range(3)]
                    unit(carry_layer, cs, [(ONE,1.0)],
                         [(carries+nib-1,1.0)], threshold+4*nib)
        for nib in range(8):
            for value in range(16):
                base = conditions + [(raw+4*nib+bit,
                         (2*((value>>bit)&1)-1)*2.0/3.0) for bit in range(4)]
                for carry in ((0,1) if nib and offset else (0,)):
                    cs = list(base)
                    thr = threshold+4
                    if nib and offset:
                        cs.append((carries+nib-1, 1.0 if carry else -1.0))
                        thr += carry
                    digit = (value + (offset if nib==0 else carry)) & 15
                    angle = 2*math.pi*digit/16
                    # A single ramp lets tiny RMS/operand-amplitude drift
                    # change equal-address key norms enough to beat recency.
                    # Two ramps produce a saturated unit phase for every
                    # selected nibble, with no division or host normalization.
                    writes = [(destination+2*nib,math.cos(angle)),
                              (destination+2*nib+1,math.sin(angle))]
                    ffn.unit(phase_layer, cs, [(ONE,1.0)], writes, thr-0.25, A=80.0)
                    ffn.unit(phase_layer, cs, [(ONE,1.0)],
                             [(dim,-value) for dim,value in writes], thr+0.25, A=80.0)

    for offset in range(4):
        # Only G_MEME rows can acquire address phases. No sink does.
        cs = [(B.G_MEME[0],1.0),(msel(30+offset),1.0),(msel(6+offset),1.0)]
        phase_address(B.VALB[0], B.ADRB[0], B.KCARRY[0], offset,
                      cs, 1.5, 6, 7)
    for offset in range(8):
        phase_address(B.QAXB[0], B.MQB[0], B.MQB4[0], offset,
                      [(B.QOFF[0]+offset,1.0)], 0.5, 7, 8)

    # ---- signed comparison, entirely inside the AX-byte0 forward ----------
    # AZB already holds all four previous AX bytes. Gather previous STK while
    # byte3's embedding is still visible (L10 cancels marker-row byte echoes).
    # This replaces the legacy next-op subtraction scratch in MNP value rows.
    # Non-store MEM address/value tokens remain zero throughout execution.
    for j in range(4):
        bytecopy(9, j, f"cmp_stk{j}", {5: 19 - j}, iSTK,
                 B.CMP_STK[0] + 8 * j)
    for op in CMP_OPS:
        unit(8, [(msel(5), 1.0), (op_dim(op), 1.0)], [(ONE, 1.0)],
             [(B.NFLG[0], 1.0)], 1.5)
    for byte in range(4):
        difference = []
        for bit in range(8):
            weight = (-128 if byte == 3 and bit == 7 else 1 << bit) / 3.0
            difference += [(B.CMP_STK[0] + 8 * byte + bit, weight),
                           (B.AZB[0] + 8 * byte + bit, -weight)]
        for sign, destination in ((-1, B.CMP_LT), (1, B.CMP_GT)):
            # Saturated positive detector: [silu(40*d)-silu(40*(d-.5))]/20.
            # A lone unit would encode |d|, breaking lexicographic predicates.
            # The 512 enable margin dominates every possible byte difference.
            conditions = [(B.NFLG[0], 512.0)] + [(dim, sign * w) for dim, w in difference]
            unit(9, conditions, [(ONE, 1.0)], [(destination[0] + byte, 1.0)], 512.0)
            unit(9, conditions, [(ONE, 1.0)], [(destination[0] + byte, -1.0)], 512.5)
    different = [(band[0] + byte, -1.0)
                 for band in (B.CMP_LT, B.CMP_GT) for byte in range(4)]
    unit(10, [(B.NFLG[0], 1.0)] + different, [(ONE, 1.0)],
         [(B.FZr[0], 1.0)], 0.5)
    for byte in range(4):
        # Signed high byte, then unsigned lower bytes, most significant first.
        higher = [(band[0] + j, -1.0) for band in (B.CMP_LT, B.CMP_GT)
                  for j in range(byte + 1, 4)]
        unit(10, [(B.NFLG[0], 1.0), (B.CMP_LT[0] + byte, 1.0)] + higher,
             [(ONE, 1.0)], [(B.FLr[0], 1.0)], 1.5)

    _wire_arithmetic_ffn(B, unit)
    # All result bits exist at L18. The source is the AX marker itself, so
    # allow marker keys and explicitly support distance zero for the low byte.
    for byte in range(4):
        h = H(20, byte, f"arith_byte{byte}")
        enable = B.ARITH_ROWS[0] + byte
        h.sel_dim(B, enable, float(byte)).sel_k()
        h.Q[21, ONE] += 100.0
        h.Q[21, enable] -= 100.0
        h.K[21, B.MID[0] + MID_NAMES.index("BOS")] += 100.0
        for bit in range(32):
            h.vw[h.kb + bit, B.ARITH_BITS[0] + bit] = 1.0
        for bit in range(8):
            h.ow[B.ARITH_BYTE[0] + bit, h.qb + 8 * byte + bit] = 1.0
    for byte in range(4):
        for bit in range(8):
            unit(23, [(B.ARITH_ROWS[0] + byte, 1.0)],
                 [(B.ARITH_BYTE[0] + bit, 8.0), (ONE, -4.0)],
                 [(B.VBIT[0] + bit, 1.0)], 0.5)

    # ---- VBIT routing (L8 FFN: SUMBITS; L9 FFN: LMV/sign/flags/bitwise) -----
    # (VBIT=SUMBITS emit01 route removed: LUTs write VBIT directly)
    for m in range(0, 4):                   # PC LEV: VBIT = LMV
        copy_units(23, [(msel(m), 1.0), (op_dim(isa.LEV), 1.0)], 1.5,
                   B.LMV[0], B.VBIT[0], mode="patx4")
    for m in range(15, 19):                 # BP LEV: VBIT = LMV
        copy_units(23, [(msel(m), 1.0), (op_dim(isa.LEV), 1.0)], 1.5,
                   B.LMV[0], B.VBIT[0], mode="patx4")
    for m in range(20, 24):                 # STK default: VBIT = LMV
        cs = [(msel(m), 1.0), (op_dim(isa.PSH), -1.0), (op_dim(isa.JSR), -1.0),
              (B.ENT_ZERO[0], -1.0)]
        copy_units(23, cs, 0.5, B.LMV[0], B.VBIT[0], mode="patx4")
        copy_units(23, [(msel(m), 1.0), (B.ENT_ZERO[0], 1.0)], 1.5,
                   B.CPBPPB[0], B.VBIT[0], mode="patx4")
    for o in (isa.LI, isa.LC):              # AX LI/LC byte0: VBIT = LMV b0
        copy_units(23, [(msel(5), 1.0), (op_dim(o), 1.0)], 1.5,
                   B.LMV[0], B.VBIT[0], mode="patx4")
    for m in range(6, 9):
        copy_units(23, [(msel(m), 1.0), (op_dim(isa.LI), 1.0)], 1.5,
                   B.LMV[0], B.VBIT[0], mode="patx4")
    for m in range(6, 9):  # LC sign-fill from the same addressed byte
        unit(23, [(msel(m),1.0),(op_dim(isa.LC),1.0)],
             [(B.LMV[0]+7,8.0/3.0)],
             [(B.VBIT[0]+bit,1.0) for bit in range(8)], 1.5)
    # Boolean result: zero all four bytes, then set bit0 when the relation holds.
    for op in CMP_OPS:
        for m in range(5, 9):
            unit(23, [(msel(m), 1.0), (op_dim(op), 1.0)], [(ONE, 1.0)],
                 [(B.VBIT[0] + bit, -4.0) for bit in range(8)], 1.5)
    for o, cs, t in (
            (isa.EQ, [(B.FZr[0], 1.0)], 2.5),
            (isa.NE, [(B.FZr[0], -1.0)], 1.5),
            (isa.LT, [(B.FLr[0], 1.0)], 2.5),
            (isa.GE, [(B.FLr[0], -1.0)], 1.5)):
        unit(23, [(msel(5), 1.0), (op_dim(o), 1.0)] + cs, [(0, 1.0)],
             [(B.VBIT[0], 8.0)], t)
    unit(23, [(msel(5), 1.0), (op_dim(isa.GT), 1.0), (B.FLr[0], -1.0),
             (B.FZr[0], -1.0)], [(0, 1.0)], [(B.VBIT[0], 8.0)], 1.5)
    for cs in ([(B.FLr[0], 1.0)], [(B.FZr[0], 1.0)]):
        unit(23, [(msel(5), 1.0), (op_dim(isa.LE), 1.0)] + cs, [(0, 1.0)],
             [(B.VBIT[0], 8.0)], 2.5)
    # The advanced fork's bipolar truth-table approach avoids input echo on
    # clear bits. Require EMITSB as well as AX role: AX byte3's input row emits
    # the SP marker and must not receive any bitwise byte-output pattern.
    for op in BW_OPS:
        for bit in range(8):
            for a in (0, 1):
                for b in (0, 1):
                    value = {isa.OR: a | b, isa.AND: a & b, isa.XOR: a ^ b}[op]
                    conditions = [(B.ROLE[0] + 1, 1.0), (op_dim(op), 1.0),
                                  (B.EMITSB[0], 1.0),
                                  (B.STKB[0] + bit, (2 * a - 1) * 2.0 / 3.0),
                                  (B.AXB2[0] + bit, (2 * b - 1) * 2.0 / 3.0)]
                    unit(23, conditions, [(ONE, 1.0)],
                         [(B.VBIT[0] + bit, 4.0 if value else -4.0)], 4.5)

    # cancel the input byte's own pattern echo on rows that emit a MARKER
    for j in range(8):
        unit(10, [(B.EMITSB[0], -1.0)], [(B.BITB[0] + j, -1.0)],
             [(B.BITB[0] + j, 1.0)], -0.5)

    # ---- emission (L10 FFN): marker writers (byte logits read VBIT) ------
    unit(23, [(B.MID[0] + MID_NAMES.index("SEED"), 1.0)], [(0, 1.0)],
         [(B.MID[0] + MID_NAMES.index("PC"), EVAL_SCALE)], 0.5)
    for mo, mid in ((4, "AX"), (9, "SP"), (14, "BP"), (19, "STK")):
        unit(23, [(msel(mo), 1.0)], [(0, 1.0)],
             [(B.MID[0] + MID_NAMES.index(mid), EVAL_SCALE)])
    unit(23, [(msel(24), 1.0), (B.LST[0], 1.0)], [(0, 1.0)],
         [(B.MID[0] + MID_NAMES.index("MST"), EVAL_SCALE)], 1.5)
    unit(23, [(msel(24), 1.0), (B.LST[0], -1.0)], [(0, 1.0)],
         [(B.MID[0] + MID_NAMES.index("MNP"), EVAL_SCALE)], 0.5)
    unit(23, [(msel(33), 1.0)], [(0, 1.0)],
         [(B.MID[0] + MID_NAMES.index("END"), EVAL_SCALE)])
    unit(23, [(msel(34), 1.0), (op_dim(isa.HALT), -1.0)], [(0, 1.0)],
         [(B.MID[0] + MID_NAMES.index("PC"), EVAL_SCALE)], 0.5)
    unit(23, [(msel(34), 1.0), (op_dim(isa.HALT), 1.0)], [(0, 1.0)],
         [(B.MID[0] + MID_NAMES.index("HALT"), EVAL_SCALE)], 1.5)
    unit(23, [(B.MID[0] + MID_NAMES.index("HALT"), 1.0)], [(0, 1.0)],
         [(B.MID[0] + MID_NAMES.index("HALT"), EVAL_SCALE)])
    return heads




# ================================================================ driver ====
@torch.no_grad()
def run_ar(model, prompt_ids: List[int], max_new_tokens: int,
           stop_at_halt: bool = True) -> Tuple[List[int], int]:
    """The LITERAL greedy generate() inner loop: prefill once, then one
    model(input_ids=<last emitted token>, past_key_values=cache) per step +
    argmax.  input_ids only; no inputs_embeds, no attention_mask."""
    from transformers import DynamicCache
    cache = DynamicCache()
    dev = next(model.parameters()).device
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
    out = model(input_ids=ids, past_key_values=cache, use_cache=True)
    nxt = int(out.logits[0, -1].argmax().item())
    emitted = [nxt]
    steps = 1
    while steps < max_new_tokens:
        out = model(input_ids=torch.tensor([[nxt]], dtype=torch.long, device=dev),
                    past_key_values=cache, use_cache=True)
        nxt = int(out.logits[0, -1].argmax().item())
        emitted.append(nxt)
        steps += 1
        if stop_at_halt and nxt == T_HALT:
            break
    return emitted, steps


def run_program(vm: AqVM, code: List[isa.Instr], max_steps: int = 64,
                verbose: bool = False):
    """Run `code` through the genuine AR loop; decode the emitted frames.
    Returns (frames, emitted_ids, n_forwards, halted)."""
    prompt = build_prompt(code)
    emitted, ntok = run_ar(vm.model, prompt, FRAME * (max_steps + 2))
    frames = []
    halted = T_HALT in emitted
    for i in range(0, len(emitted) - FRAME + 1, FRAME):   # stride!
        if emitted[i] == T_HALT:
            break
        frames.append(emitted[i:i + FRAME])
    return frames, emitted, ntok, halted


def check_program(vm: AqVM, code: List[isa.Instr], max_steps: int = 64,
                  verbose: bool = False):
    """Byte-exact frame-by-frame comparison vs ref_steps.  Returns
    (ok, n_ok_steps, first_bad, detail)."""
    ref = ref_steps(code, max_steps=max_steps)
    frames, emitted, ntok, halted = run_program(vm, code, max_steps=max_steps)
    bad = None
    n_ok = 0
    for k, fr in enumerate(frames[:len(ref)]):
        if k >= len(ref):
            break
        want = ref[k]
        got = decode_frame_ids(fr)
        exp_mst = 1 if want["mrow"] else 0
        ok = (got["PC"] == want["pc"] and got["AX"] == want["ax"]
              and got["SP"] == want["sp"] and got["BP"] == want["bp"]
              and got["STK"] == want["stk"] and got["MEM"] == exp_mst
              and (not want["mrow"] or (got["MADDR"] == (want["mrow"][0] & 0xFFFFFFFF)
                                        and got["MVAL"] == (want["mrow"][1] & 0xFFFFFFFF))))
        if not ok:
            bad = dict(step=k, got=got, want=dict(pc=want["pc"], ax=want["ax"],
                                                  sp=want["sp"], bp=want["bp"],
                                                  stk=want["stk"], mrow=want["mrow"]))
            break
        n_ok += 1
    halted_ok = halted if ref and ref[-1].get("halt") else True
    return (bad is None and n_ok == len(ref) and halted_ok
            if ref else bad is None), n_ok, bad, dict(frames=len(frames),
                                                      ref=len(ref), halted=halted)


# ================================================================ verify ====
def _programs():
    P = isa.assemble
    prog = {
        "imm": P([("IMM", 5), ("IMM", 7), ("IMM", 0x12345678), ("HALT", 0)]),
        "imm_halt": P([("IMM", 42), ("HALT", 0)]),
        "psh_add": P([("IMM", 5), ("PSH", 0), ("IMM", 7), ("ADD", 0),
                      ("HALT", 0)]),
        "add32": P([("IMM", 0x7FFFFFFF), ("PSH", 0), ("IMM", 1), ("ADD", 0),
                    ("HALT", 0)]),
        "sub32": P([("IMM", 3), ("PSH", 0), ("IMM", 10), ("SUB", 0),
                    ("HALT", 0)]),
        "jmp": P([("IMM", 1), ("JMP", 3), ("IMM", 0), ("HALT", 0),
                  ("IMM", 9), ("HALT", 0)]),
        "bz_taken": P([("IMM", 0), ("BZ", 3), ("IMM", 0), ("HALT", 0),
                       ("IMM", 9), ("HALT", 0)]),
        "bz_not": P([("IMM", 5), ("BZ", 4), ("IMM", 6), ("HALT", 0),
                     ("IMM", 9), ("HALT", 0)]),
        "si_li": P([("IMM", 0x30), ("PSH", 0), ("IMM", 0x41), ("SI", 0),
                    ("IMM", 0x30), ("LI", 0), ("HALT", 0)]),
        "func": P([("JSR", 4), ("HALT", 0), ("IMM", 77), ("HALT", 0),
                   ("ENT", 0), ("LEV", 0)]),
        "loop": P([("IMM", 0), ("PSH", 0),                # i at mem[sp]
                   ("IMM", 5), ("PSH", 0),                # n
                   ("JMP", 8),
                   ("IMM", 0), ("HALT", 0),               # 6,7 exit
                   ("IMM", 0x20), ("LI", 0),              # 8: t=mem[0x20]
                   ("IMM", 1), ("ADD", 0), ("SI", 0),     # hmm placeholder
                   ("HALT", 0)]),
    }
    return prog


def verify(device: Optional[str] = None, only: Optional[List[str]] = None,
           verbose: bool = True):
    vm = build(device=device)
    results = {}
    for name, code in _programs().items():
        if only and name not in only:
            continue
        ok, n_ok, bad, info = check_program(vm, code, max_steps=48)
        results[name] = dict(ok=ok, steps_ok=n_ok, **info, first_bad=bad)
        if verbose:
            print(f"  {name:10s} {'PASS' if ok else 'FAIL'} "
                  f"steps {n_ok}/{info['ref']} frames {info['frames']} "
                  f"halted={info['halted']}")
            if bad:
                print(f"    first bad: step {bad['step']}")
                print(f"      got  {bad['got']}")
                print(f"      want {bad['want']}")
    n_pass = sum(1 for r in results.values() if r["ok"])
    print(f"verify: {n_pass}/{len(results)} programs byte-exact")
    return vm, results


if __name__ == "__main__":
    import sys
    only = sys.argv[1:] or None
    dev = os.environ.get("AQ_DEVICE")
    verify(device=dev, only=only)
