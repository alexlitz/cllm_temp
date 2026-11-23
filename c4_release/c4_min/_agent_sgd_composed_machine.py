"""E2(2): the #910 bounded-LUT read-out COMPOSED into a stepping machine, attractor-gated
on real corpus programs.

What is composed
----------------
A 32-bit c4 stepping machine (PC / AX / SP / BP registers + word/byte memory, the
compiler-ABI semantics of ``c4vm_minflop.abi.ref_trace_compiler_abi``) in which EVERY
byte of EVERY next-state register, and every memory-write address/value byte, is produced
each step by the SAME bounded primitive as #910:

    key    = <W_key[op, role], lanes>                 (trainable, [40 ops, 6 roles, 37 lanes])
    RESULT = softmax(T * -(key - v)^2) . v * gain      (bounded O(1) softmax-LUT, T fixed)
    byte   = argmax_v (2 v RESULT - v^2)               (the c4_min head)

and the decoded bytes ARE the next state (autoregressive: a wrong byte at step t corrupts
every later step).  Memory reads are a bounded softmax CAM over the stored (addr, value)
slots with a zero sink (same primitive family, fixed temperature, no trainable weights).

What is FIXED plumbing (stated so the claim's scope is exact — same split as #910, whose
QUOT/CMP/GMEM lanes were fixed plumbing): instruction fetch (code-table lookup at PC),
the candidate lanes themselves (operand bytes, carry/borrow booleans, the exact
MUL/DIV/MOD/bitwise/shift candidate words, signed-compare booleans, address adders
pc+1 / sp+-4 / bp+4*imm / ..., branch-resolved targets), and the latest-write-wins store.
The trainable read-out must ROUTE and DECODE: pick the right lanes per (op, role) with
the right coefficients (ADD/SUB are genuinely linear multi-lane keys with a -256/+256
carry coefficient; NE/LE/GE are linear boolean combinations) and reproduce every byte.

Byte-exactness on real programs
-------------------------------
Programs: tests/test_suite_1000.py::generate_test_programs (the 1096 corpus), compiled by
the fp64 package compiler.  A program is BYTE-EXACT iff the machine's autoregressive run
reproduces the reference trace at every step — all four registers, every store — and
halts with AX == the corpus expected value.

Because the machine's only state is what it decoded, "AR run byte-exact" is EQUIVALENT to
"every teacher-forced step sample of that program decodes correctly" (induction on the
step index).  The sweeps use the batched teacher-forced evaluator; the equivalence is not
assumed — it is CHECKED by running the genuine AR machine at W0 and under perturbed
weights and comparing the per-program verdicts.

Protocol (the #910 protocol, on the composed machine, x-of-50 programs):
  (a) PRESERVED under GD from W0;  (b) static basin (perturb, no GD);
  (c) ATTRACTOR recovery (perturb, then GD on the 50 programs' step samples; also scored
      on a disjoint held-out 50);  arms: shared lanes vs private lanes (E2(1)).

Run:  cd c4_release && PYTHONHASHSEED=0 python c4_min/_agent_sgd_composed_machine.py
      (SGD_QUICK=1 for a smoke run)
"""
from __future__ import annotations

import functools
import json
import os
import random
import resource
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

print = functools.partial(print, flush=True)

HERE = os.path.dirname(os.path.abspath(__file__))
C4_RELEASE = os.path.dirname(HERE)
REPO = os.path.dirname(C4_RELEASE)
sys.path.insert(0, C4_RELEASE)
sys.path.insert(0, os.path.join(REPO, "hf_release", "c4-vm-minflop"))

from c4vm_minflop import isa  # noqa: E402
from c4vm_minflop.abi import STACK_TOP, ref_trace_compiler_abi  # noqa: E402
from c4vm_minflop.api import compile_c  # noqa: E402

MASK = 0xFFFFFFFF
MARGIN_M = 0.5
TEMP = 30.0
CAM_TEMP = 200.0
N_OPS = 40
ROLES = ["PC", "AX", "SP", "BP", "MA", "MV"]
RID = {r: i for i, r in enumerate(ROLES)}
N_ROLES = len(ROLES)

LANES = ["ONE", "J0", "PC", "AX", "SP", "BP", "IMM", "TOS", "MAX", "MBP", "MBP4",
         "CIN", "COUT", "BIN", "BOUT",
         "FMUL", "FDIV", "FMOD", "FAND", "FOR", "FXOR", "FSHL", "FSHR",
         "CLT", "CEQ", "CGT",
         "FLEA", "PCINC", "BRZ", "BRNZ", "SPM4", "SPP4", "SPADJ", "SPENT", "SPLEV",
         "AXLO", "LCX"]
LID = {n: i for i, n in enumerate(LANES)}
IN_DIM = len(LANES)

O = {n: int(getattr(isa, n)) for n in
     ["LEA", "IMM", "JMP", "JSR", "BZ", "BNZ", "ENT", "ADJ", "LEV", "LI", "LC", "SI", "SC",
      "PSH", "OR", "XOR", "AND", "EQ", "NE", "LT", "GT", "LE", "GE", "SHL", "SHR", "ADD",
      "SUB", "MUL", "DIV", "MOD", "NOP", "HALT"]}
OPNAME = {v: k for k, v in O.items()}
CORE31 = [n for n in O if n != "HALT"]
BINOPS = ["ADD", "SUB", "MUL", "DIV", "MOD", "AND", "OR", "XOR", "SHL", "SHR",
          "EQ", "NE", "LT", "GT", "LE", "GE"]
STORE_OPS = {O["PSH"], O["JSR"], O["ENT"], O["SI"], O["SC"]}
CMP_OPS = {O[n] for n in ["EQ", "NE", "LT", "GT", "LE", "GE"]}

FAMILIES = {
    "linear": ["IMM", "LEA", "ADD", "SUB", "ADJ"],
    "nonlinear-value": ["MUL", "DIV", "MOD", "OR", "XOR", "AND", "SHL", "SHR"],
    "decision": ["EQ", "NE", "LT", "GT", "LE", "GE"],
    "memory-state": ["LI", "LC", "SI", "SC", "PSH", "JMP", "BZ", "BNZ", "JSR", "ENT",
                     "LEV", "NOP", "HALT"],
}
FAM_OF = {O[op]: fam for fam, ops in FAMILIES.items() for op in ops}


def rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def s32(x: int) -> int:
    x &= MASK
    return x - (1 << 32) if x & 0x80000000 else x


def b4(x: int) -> List[int]:
    x &= MASK
    return [x & 0xFF, (x >> 8) & 0xFF, (x >> 16) & 0xFF, (x >> 24) & 0xFF]


def w4(bs) -> int:
    return int(bs[0]) | (int(bs[1]) << 8) | (int(bs[2]) << 16) | (int(bs[3]) << 24)


# --------------------------------------------------------------------------- #
#  REFERENCE STEP — mirrors ref_trace_compiler_abi for the 31 core ops + HALT   #
# --------------------------------------------------------------------------- #
def ref_step(pc, ax, sp, bp, op, imm, tos, mx, mbp, mbp4):
    """Exact next state.  Returns (pc, ax, sp, bp, store) with store = None or
    (addr, value, is_byte).  ``tos``=mem[sp], ``mx``=mem[ax], ``mbp``=mem[bp],
    ``mbp4``=mem[bp+4] are the (word) memory reads the step may consume."""
    npc = (pc + 1) & MASK
    store = None
    if op == O["IMM"]:
        ax = imm & MASK
    elif op == O["LEA"]:
        ax = (bp + 4 * imm) & MASK
    elif op == O["PSH"]:
        sp = (sp - 4) & MASK
        store = (sp, ax & MASK, False)
    elif op in (O["ADD"], O["SUB"], O["MUL"], O["DIV"], O["MOD"], O["AND"], O["OR"],
                O["XOR"], O["SHL"], O["SHR"]) or op in CMP_OPS:
        v = tos & MASK
        sp = (sp + 4) & MASK
        if op == O["ADD"]:
            ax = (v + ax) & MASK
        elif op == O["SUB"]:
            ax = (v - ax) & MASK
        elif op == O["MUL"]:
            ax = (v * ax) & MASK
        elif op == O["DIV"]:
            ax = (v // ax if ax else 0) & MASK
        elif op == O["MOD"]:
            ax = (v % ax if ax else 0) & MASK
        elif op == O["AND"]:
            ax = v & ax
        elif op == O["OR"]:
            ax = v | ax
        elif op == O["XOR"]:
            ax = v ^ ax
        elif op == O["SHL"]:
            ax = (v << ax) & MASK if ax < 32 else 0
        elif op == O["SHR"]:
            vs = s32(v)
            ax = (vs >> ax) & MASK if ax < 32 else (MASK if vs < 0 else 0)
        else:
            a, b = s32(v), s32(ax)
            r = {O["EQ"]: a == b, O["NE"]: a != b, O["LT"]: a < b, O["GT"]: a > b,
                 O["LE"]: a <= b, O["GE"]: a >= b}[op]
            ax = 1 if r else 0
    elif op == O["LI"]:
        ax = mx & MASK
    elif op == O["LC"]:
        b = mx & 0xFF
        ax = (b - 0x100 if b & 0x80 else b) & MASK
    elif op == O["SI"]:
        store = (tos & MASK, ax & MASK, False)
        sp = (sp + 4) & MASK
    elif op == O["SC"]:
        store = (tos & MASK, ax & 0xFF, True)
        sp = (sp + 4) & MASK
    elif op == O["JMP"]:
        npc = imm & MASK
    elif op == O["BZ"]:
        npc = (imm & MASK) if ax == 0 else npc
    elif op == O["BNZ"]:
        npc = (imm & MASK) if ax != 0 else npc
    elif op == O["JSR"]:
        sp = (sp - 4) & MASK
        store = (sp, npc, False)
        npc = imm & MASK
    elif op == O["ENT"]:
        store = ((sp - 4) & MASK, bp & MASK, False)
        sp = (sp - 4) & MASK
        bp = sp
        sp = (sp - 4 * imm) & MASK
    elif op == O["ADJ"]:
        sp = (sp + 4 * imm) & MASK
    elif op == O["LEV"]:
        sp = (bp + 8) & MASK
        npc = mbp4 & MASK
        bp = mbp & MASK
    elif op in (O["NOP"], O["HALT"]):
        pass
    else:
        raise NotImplementedError(f"op {isa.NAMES.get(op, op)}")
    return npc, ax & MASK, sp & MASK, bp & MASK, store


def ref_trace(code, mem_init, max_steps=200_000):
    """Reference run; returns the list of per-step records the TF sampler consumes."""
    mem = dict(mem_init or {})
    pc = ax = 0
    sp = bp = STACK_TOP
    rec = []
    halted = False
    while 0 <= pc < len(code) and len(rec) < max_steps:
        ins = code[pc]
        op, imm = int(ins.op), int(ins.imm)
        rd = lambda a: mem.get(a & MASK, 0) & MASK          # noqa: E731
        tos, mx, mbp, mbp4 = rd(sp), rd(ax), rd(bp), rd(bp + 4)
        npc, nax, nsp, nbp, store = ref_step(pc, ax, sp, bp, op, imm, tos, mx, mbp, mbp4)
        rec.append((pc, ax, sp, bp, op, imm, tos, mx, mbp, mbp4, npc, nax, nsp, nbp, store))
        if store is not None:
            mem[store[0]] = store[1]
        pc, ax, sp, bp = npc, nax, nsp, nbp
        if op == O["HALT"]:
            halted = True
            break
    return rec, dict(pc=pc, ax=ax, sp=sp, bp=bp, halted=halted)


# --------------------------------------------------------------------------- #
#  FIXED PLUMBING — the candidate lanes for one step                           #
# --------------------------------------------------------------------------- #
def plumb(pc, ax, sp, bp, op, imm, tos, mx, mbp, mbp4) -> np.ndarray:
    """[4 bytes, IN_DIM] integer lanes.  Every lane is populated on EVERY step
    regardless of op (the read-out row must select; nothing leaks the op)."""
    Fm = np.zeros((4, IN_DIM), dtype=np.int64)
    Fm[:, LID["ONE"]] = 1
    Fm[0, LID["J0"]] = 1

    def put(name, word):
        Fm[:, LID[name]] = b4(word)

    put("PC", pc); put("AX", ax); put("SP", sp); put("BP", bp); put("IMM", imm)
    put("TOS", tos); put("MAX", mx); put("MBP", mbp); put("MBP4", mbp4)
    tb, ab = b4(tos), b4(ax)
    c = 0
    for j in range(4):
        Fm[j, LID["CIN"]] = c
        c = (tb[j] + ab[j] + c) >> 8
        Fm[j, LID["COUT"]] = c
    b = 0
    for j in range(4):
        Fm[j, LID["BIN"]] = b
        b = 1 if (tb[j] - ab[j] - b) < 0 else 0
        Fm[j, LID["BOUT"]] = b
    put("FMUL", tos * ax)
    put("FDIV", tos // ax if ax else 0)
    put("FMOD", tos % ax if ax else 0)
    put("FAND", tos & ax); put("FOR", tos | ax); put("FXOR", tos ^ ax)
    put("FSHL", (tos << ax) & MASK if ax < 32 else 0)
    vs = s32(tos)
    put("FSHR", (vs >> ax) & MASK if ax < 32 else (MASK if vs < 0 else 0))
    a, bb = s32(tos), s32(ax)
    Fm[0, LID["CLT"]] = int(a < bb)
    Fm[0, LID["CEQ"]] = int(a == bb)
    Fm[0, LID["CGT"]] = int(a > bb)
    put("FLEA", bp + 4 * imm)
    put("PCINC", pc + 1)
    put("BRZ", imm if ax == 0 else pc + 1)
    put("BRNZ", imm if ax != 0 else pc + 1)
    put("SPM4", sp - 4); put("SPP4", sp + 4); put("SPADJ", sp + 4 * imm)
    put("SPENT", sp - 4 - 4 * imm); put("SPLEV", bp + 8)
    Fm[0, LID["AXLO"]] = ax & 0xFF
    lb = mx & 0xFF
    put("LCX", lb - 0x100 if lb & 0x80 else lb)
    return Fm


def keyspec() -> Dict[Tuple[int, int], List[Tuple[str, float]]]:
    """(op, role) -> [(lane, coef)]: the byte-exact construction.  Unlisted (op, role)
    pairs take the role default (register copy / pc+1)."""
    default = {"PC": [("PCINC", 1.0)], "AX": [("AX", 1.0)], "SP": [("SP", 1.0)],
               "BP": [("BP", 1.0)]}
    spec: Dict[Tuple[int, int], List[Tuple[str, float]]] = {}
    for name, op in O.items():
        for role in ("PC", "AX", "SP", "BP"):
            spec[(op, RID[role])] = list(default[role])

    def S(opn, role, lanes):
        spec[(O[opn], RID[role])] = lanes

    S("IMM", "AX", [("IMM", 1.0)])
    S("LEA", "AX", [("FLEA", 1.0)])
    S("ADD", "AX", [("TOS", 1.0), ("AX", 1.0), ("CIN", 1.0), ("COUT", -256.0)])
    S("SUB", "AX", [("TOS", 1.0), ("AX", -1.0), ("BIN", -1.0), ("BOUT", 256.0)])
    for opn, lane in [("MUL", "FMUL"), ("DIV", "FDIV"), ("MOD", "FMOD"), ("AND", "FAND"),
                      ("OR", "FOR"), ("XOR", "FXOR"), ("SHL", "FSHL"), ("SHR", "FSHR")]:
        S(opn, "AX", [(lane, 1.0)])
    S("EQ", "AX", [("CEQ", 1.0)])
    S("NE", "AX", [("J0", 1.0), ("CEQ", -1.0)])
    S("LT", "AX", [("CLT", 1.0)])
    S("GT", "AX", [("CGT", 1.0)])
    S("LE", "AX", [("CLT", 1.0), ("CEQ", 1.0)])
    S("GE", "AX", [("CGT", 1.0), ("CEQ", 1.0)])
    S("LI", "AX", [("MAX", 1.0)])
    S("LC", "AX", [("LCX", 1.0)])
    for opn in BINOPS + ["SI", "SC"]:
        S(opn, "SP", [("SPP4", 1.0)])
    S("PSH", "SP", [("SPM4", 1.0)]); S("PSH", "MA", [("SPM4", 1.0)])
    S("PSH", "MV", [("AX", 1.0)])
    S("SI", "MA", [("TOS", 1.0)]); S("SI", "MV", [("AX", 1.0)])
    S("SC", "MA", [("TOS", 1.0)]); S("SC", "MV", [("AXLO", 1.0)])
    S("JMP", "PC", [("IMM", 1.0)])
    S("BZ", "PC", [("BRZ", 1.0)]); S("BNZ", "PC", [("BRNZ", 1.0)])
    S("JSR", "PC", [("IMM", 1.0)]); S("JSR", "SP", [("SPM4", 1.0)])
    S("JSR", "MA", [("SPM4", 1.0)]); S("JSR", "MV", [("PCINC", 1.0)])
    S("ENT", "BP", [("SPM4", 1.0)]); S("ENT", "SP", [("SPENT", 1.0)])
    S("ENT", "MA", [("SPM4", 1.0)]); S("ENT", "MV", [("BP", 1.0)])
    S("ADJ", "SP", [("SPADJ", 1.0)])
    S("LEV", "SP", [("SPLEV", 1.0)]); S("LEV", "BP", [("MBP", 1.0)])
    S("LEV", "PC", [("MBP4", 1.0)])
    return spec


def live_roles(op: int) -> List[int]:
    return [0, 1, 2, 3] + ([4, 5] if op in STORE_OPS else [])


# --------------------------------------------------------------------------- #
#  THE TRAINABLE READ-OUT (the #910 BoundedALU, indexed by (op, role))         #
# --------------------------------------------------------------------------- #
class ComposedALU(nn.Module):
    def __init__(self, temp: float = TEMP, straight_through: bool = True):
        super().__init__()
        self.temp = float(temp)                                 # FIXED
        self.use_st = bool(straight_through)
        self.register_buffer("grid", torch.arange(256, dtype=torch.float32))
        self.register_buffer("lane_mask", torch.ones(N_OPS, N_ROLES, IN_DIM))
        self.W_key = nn.Parameter(torch.zeros(N_OPS, N_ROLES, IN_DIM))
        self.out_gain = nn.Parameter(torch.zeros(1))            # gain = 1 + tanh(.)

    def result(self, feats, op, role):
        Wsel = (self.W_key * self.lane_mask)[op, role]          # [N, IN_DIM]
        key = (feats * Wsel).sum(-1, keepdim=True)
        w = torch.softmax(self.temp * -(key - self.grid) ** 2, dim=-1)
        if self.use_st:
            # #918 straight-through-on-key for the DECISION read-outs (cmp -> AX).
            st = torch.zeros_like(op, dtype=torch.bool)
            for c in CMP_OPS:
                st |= (op == c)
            st &= (role == RID["AX"])
            if bool(st.any()):
                hard = torch.zeros_like(w)
                hard.scatter_(-1, w.argmax(-1, keepdim=True), 1.0)
                w = torch.where(st.unsqueeze(-1), (hard - w.detach()) + w, w)
        return (w * self.grid).sum(-1) * (1.0 + torch.tanh(self.out_gain))

    def logits(self, feats, op, role):
        r = self.result(feats, op, role)
        return 2.0 * r.unsqueeze(-1) * self.grid - self.grid ** 2

    @torch.no_grad()
    def decode(self, feats, op, role):
        return self.logits(feats, op, role).double().argmax(-1)


def construct(model: ComposedALU, private: bool):
    spec = keyspec()
    with torch.no_grad():
        model.W_key.zero_()
        model.out_gain.zero_()
        for (op, role), lanes in spec.items():
            for lane, coef in lanes:
                model.W_key[op, role, LID[lane]] = coef
        if private:
            model.lane_mask.copy_((model.W_key != 0).float())
        else:
            model.lane_mask.fill_(1.0)
    return int(model.lane_mask[[k[0] for k in spec], [k[1] for k in spec]].sum().item())


def weight_vec(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def set_weight_vec(model, v):
    i = 0
    for p in model.parameters():
        n = p.numel()
        p.data.copy_(v[i:i + n].view_as(p))
        i += n


# --------------------------------------------------------------------------- #
#  BOUNDED SOFTMAX CAM MEMORY (fixed temperature, zero sink; no trainable part) #
# --------------------------------------------------------------------------- #
class SoftCAM:
    """read(a) = sum_i softmax_i(-Tm (a - k_i)^2 ; sink=-Tm/4) * v_i  (per value byte).
    Exact-address slot scores 0, the zero sink scores -Tm/4, any other slot <= -Tm:
    with Tm=200 the read is crisp to < 1e-20 — the same bounded primitive as the LUT,
    and absent addresses read 0 (zero-fill-on-demand) through the sink."""

    def __init__(self, mem_init: Dict[int, int]):
        n = max(64, 2 * len(mem_init) + 64)
        self.keys = np.zeros(n, dtype=np.float64)
        self.vals = np.zeros((n, 4), dtype=np.float64)
        self.idx: Dict[int, int] = {}
        self.n = 0
        for a, v in (mem_init or {}).items():
            self.write(a, v)

    def write(self, addr: int, val: int):
        addr &= MASK
        i = self.idx.get(addr)
        if i is None:
            if self.n == len(self.keys):
                self.keys = np.concatenate([self.keys, np.zeros_like(self.keys)])
                self.vals = np.concatenate([self.vals, np.zeros_like(self.vals)])
            i = self.n
            self.n += 1
            self.idx[addr] = i
            self.keys[i] = float(addr)
        self.vals[i] = b4(val)

    def read(self, addr: int) -> int:
        addr &= MASK
        if self.n == 0:
            return 0
        d = self.keys[:self.n] - float(addr)
        sc = -CAM_TEMP * d * d
        sink = -CAM_TEMP * 0.25
        m = max(float(sc.max()), sink)
        w = np.exp(sc - m)
        z = float(w.sum()) + float(np.exp(sink - m))
        vb = (w[:, None] * self.vals[:self.n]).sum(0) / z
        rb = np.rint(vb)
        assert float(np.abs(vb - rb).max()) < 1e-6, "CAM read not crisp"
        return w4(rb.astype(np.int64))


# --------------------------------------------------------------------------- #
#  THE GENUINE AUTOREGRESSIVE MACHINE                                           #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def run_ar(model: ComposedALU, code, mem_init, ref=None, max_steps=200_000):
    """Step the composed machine.  Its ONLY state is what its read-out decoded.  If
    ``ref`` (a ref_trace record list) is given, stop at the first mismatching step.
    Returns dict(ok, steps, first_divergence, ax, halted)."""
    cam = SoftCAM(mem_init)
    pc = ax = 0
    sp = bp = STACK_TOP
    steps = 0
    halted = False
    while 0 <= pc < len(code) and steps < max_steps:
        ins = code[pc]
        op, imm = int(ins.op), int(ins.imm)
        tos, mx = cam.read(sp), cam.read(ax)
        mbp, mbp4 = cam.read(bp), cam.read(bp + 4)
        Fm = plumb(pc, ax, sp, bp, op, imm, tos, mx, mbp, mbp4)
        roles = live_roles(op)
        feats = torch.from_numpy(np.tile(Fm, (len(roles), 1))).float()
        role_t = torch.tensor([r for r in roles for _ in range(4)])
        op_t = torch.full((4 * len(roles),), op, dtype=torch.long)
        by = model.decode(feats, op_t, role_t).view(len(roles), 4).tolist()
        out = {r: w4(by[i]) for i, r in enumerate(roles)}
        npc, nax, nsp, nbp = out[0], out[1], out[2], out[3]
        store = None
        if op in STORE_OPS:
            is_byte = (op == O["SC"])
            store = (out[4], out[5] & (0xFF if is_byte else MASK), is_byte)
        if ref is not None:
            if steps >= len(ref):
                return dict(ok=False, steps=steps, first_divergence=steps, ax=ax,
                            halted=False)
            r = ref[steps]
            if (npc, nax, nsp, nbp) != (r[10], r[11], r[12], r[13]) or store != r[14]:
                return dict(ok=False, steps=steps + 1, first_divergence=steps, ax=nax,
                            halted=False)
        if store is not None:
            cam.write(store[0], store[1])
        pc, ax, sp, bp = npc, nax, nsp, nbp
        steps += 1
        if op == O["HALT"]:
            halted = True
            break
    ok = halted and (ref is None or steps == len(ref))
    return dict(ok=ok, steps=steps, first_divergence=None, ax=ax, halted=halted)


# --------------------------------------------------------------------------- #
#  TEACHER-FORCED STEP SAMPLES (deduplicated)                                   #
# --------------------------------------------------------------------------- #
class StepSet:
    """Every (step, live role, byte) read-out of a list of programs, as unique rows.
    rows[u] = (op, role, target, lanes...);  inv maps each raw sample to its unique row;
    prog[k] is the raw sample's program index."""

    def __init__(self, traces: List[list]):
        raw = []
        prog = []
        for pi, rec in enumerate(traces):
            for (pc, ax, sp, bp, op, imm, tos, mx, mbp, mbp4, npc, nax, nsp, nbp,
                 store) in rec:
                Fm = plumb(pc, ax, sp, bp, op, imm, tos, mx, mbp, mbp4)
                tg = {0: b4(npc), 1: b4(nax), 2: b4(nsp), 3: b4(nbp)}
                if store is not None:
                    tg[4] = b4(store[0])
                    tg[5] = b4(store[1])
                for role, bs in tg.items():
                    blk = np.empty((4, 3 + IN_DIM), dtype=np.int16)
                    blk[:, 0] = op
                    blk[:, 1] = role
                    blk[:, 2] = bs
                    blk[:, 3:] = Fm
                    raw.append(blk)
                    prog.extend([pi] * 4)
        raw = np.concatenate(raw, 0)
        self.n_raw = len(raw)
        self.prog = np.asarray(prog, dtype=np.int64)
        self.n_prog = len(traces)
        uniq, inv = np.unique(raw, axis=0, return_inverse=True)
        self.inv = inv.reshape(-1)
        self.op = torch.from_numpy(uniq[:, 0].astype(np.int64))
        self.role = torch.from_numpy(uniq[:, 1].astype(np.int64))
        self.tgt = torch.from_numpy(uniq[:, 2].astype(np.int64))
        self.feats = torch.from_numpy(uniq[:, 3:].astype(np.float32))
        self.n = len(uniq)
        self.fam = np.array([FAM_OF[int(o)] for o in uniq[:, 0]])

    @torch.no_grad()
    def correct(self, model, chunk=32768) -> np.ndarray:
        out = np.zeros(self.n, dtype=bool)
        for i in range(0, self.n, chunk):
            sl = slice(i, i + chunk)
            lg = model.logits(self.feats[sl], self.op[sl], self.role[sl]).double()
            ok = (lg.argmax(-1) == self.tgt[sl]) & torch.isfinite(lg).all(-1)
            out[sl] = ok.numpy()
        return out

    def prog_pass(self, corr_u: np.ndarray) -> np.ndarray:
        bad = np.zeros(self.n_prog, dtype=np.int64)
        np.add.at(bad, self.prog, (~corr_u[self.inv]).astype(np.int64))
        return bad == 0

    def fam_acc(self, corr_u: np.ndarray) -> Dict[str, float]:
        return {f: float(corr_u[self.fam == f].mean()) for f in FAMILIES
                if (self.fam == f).any()}

    def margins(self, model, chunk=32768) -> float:
        mn = float("inf")
        with torch.no_grad():
            for i in range(0, self.n, chunk):
                sl = slice(i, i + chunk)
                lg = model.logits(self.feats[sl], self.op[sl], self.role[sl])
                cor = lg.gather(1, self.tgt[sl].view(-1, 1)).squeeze(1)
                lg.scatter_(1, self.tgt[sl].view(-1, 1), float("-inf"))
                mn = min(mn, float((cor - lg.max(1).values).min()))
        return mn


def margin_loss(model, feats, op, role, tgt, m=MARGIN_M):
    lg = model.logits(feats, op, role)
    cor = lg.gather(1, tgt.view(-1, 1)).squeeze(1)
    lm = lg.clone()
    lm.scatter_(1, tgt.view(-1, 1), float("-inf"))
    return torch.clamp(m - (cor - lm.max(1).values), min=0.0).mean()


def full_grad_norm(model, S: StepSet, chunk=32768) -> float:
    model.zero_grad(set_to_none=True)
    for i in range(0, S.n, chunk):
        sl = slice(i, i + chunk)
        n = S.feats[sl].shape[0]
        (margin_loss(model, S.feats[sl], S.op[sl], S.role[sl], S.tgt[sl])
         * (n / S.n)).backward()
    g = torch.cat([p.grad.reshape(-1) for p in model.parameters()])
    model.zero_grad(set_to_none=True)
    return float(g.norm())


def gd(model, S: StepSet, *, opt_name, lr, n_steps, wd=1e-4, batch=4096, seed=0,
       stop_when_exact=False, eval_every=50):
    """Minibatch GD with the margin loss on the unique step rows.  Returns
    (first step at which all rows are exact or None, NaN flag)."""
    params = list(model.parameters())
    opt = (torch.optim.AdamW(params, lr=lr, weight_decay=wd) if opt_name == "adamw"
           else torch.optim.SGD(params, lr=lr, weight_decay=wd))
    g = torch.Generator().manual_seed(seed)
    exact_at = None
    for step in range(n_steps):
        idx = torch.randint(0, S.n, (min(batch, S.n),), generator=g)
        opt.zero_grad(set_to_none=True)
        loss = margin_loss(model, S.feats[idx], S.op[idx], S.role[idx], S.tgt[idx])
        if not torch.isfinite(loss):
            return exact_at, True
        loss.backward()
        opt.step()
        if stop_when_exact and (step % eval_every == eval_every - 1):
            if bool(S.correct(model).all()):
                exact_at = step + 1
                break
    return exact_at, False


# --------------------------------------------------------------------------- #
#  PROGRAMS                                                                     #
# --------------------------------------------------------------------------- #
def stratified_samples(n_each=50, seed=0):
    """Two DISJOINT stratified samples (train-gate / held-out) of the 1096 corpus,
    proportional over the 16 description-prefix categories (largest remainder, >=1)."""
    from tests.test_suite_1000 import generate_test_programs
    P = generate_test_programs()
    cats: Dict[str, List[int]] = {}
    for i, (_, _, d) in enumerate(P):
        cats.setdefault(d.split("_")[0], []).append(i)
    names = sorted(cats)
    quota = {c: max(1, int(n_each * len(cats[c]) / len(P))) for c in names}
    rem = sorted(names, key=lambda c: -(n_each * len(cats[c]) / len(P) % 1))
    k = 0
    while sum(quota.values()) < n_each:
        quota[rem[k % len(rem)]] += 1
        k += 1
    while sum(quota.values()) > n_each:
        c = max(quota, key=quota.get)
        quota[c] -= 1
    rng = random.Random(seed)
    a, b = [], []
    for c in names:
        pick = rng.sample(cats[c], min(len(cats[c]), 2 * quota[c]))
        a += pick[:quota[c]]
        b += pick[quota[c]:2 * quota[c]]
    return P, sorted(a), sorted(b), quota


def supplementary_programs():
    """Hand-assembled programs for the core ops the corpus never emits (OR XOR AND SHL
    SHR GE BNZ LC SC) or never
    executes (NOP) so all 31 ops have executed runs."""
    I = isa.Instr
    progs = []
    rng = random.Random(7)

    def binop(opn, a, b):
        return [I(O["IMM"], a & MASK), I(O["PSH"], 0), I(O["IMM"], b & MASK),
                I(O[opn], 0), I(O["HALT"], 0)]

    for opn in ("OR", "XOR", "AND"):
        for _ in range(3):
            progs.append((f"sup_{opn}", binop(opn, rng.getrandbits(32), rng.getrandbits(32))))
    for k in (0, 1, 7, 31, 32, 40):
        progs.append(("sup_SHL", binop("SHL", rng.getrandbits(32), k)))
        progs.append(("sup_SHR_pos", binop("SHR", rng.getrandbits(31), k)))
        progs.append(("sup_SHR_neg", binop("SHR", rng.getrandbits(31) | 0x80000000, k)))
    for a, b in ((5, 5), (5, 6), (6, 5), (-3, 2), (2, -3), (-7, -7)):
        progs.append(("sup_GE", binop("GE", a, b)))
    for v in (0, 3, -1):
        progs.append(("sup_BNZ", [I(O["IMM"], v & MASK), I(O["BNZ"], 3), I(O["IMM"], 99),
                                  I(O["PSH"], 0), I(O["IMM"], 7), I(O["ADD"], 0),
                                  I(O["HALT"], 0)]))
    for a, b in ((5, 6), (0x7FFFFFFF, 1)):
        progs.append(("sup_NOP", [I(O["IMM"], a), I(O["NOP"], 0), I(O["PSH"], 0),
                                  I(O["NOP"], 0), I(O["IMM"], b), I(O["NOP"], 0),
                                  I(O["ADD"], 0), I(O["HALT"], 0)]))
    for v in (0x1F5, 0x7F, 0x80, 0x12345678):
        progs.append(("sup_SC_LC", [I(O["IMM"], 0x20000), I(O["PSH"], 0),
                                    I(O["IMM"], v), I(O["SC"], 0),
                                    I(O["IMM"], 0x20000), I(O["LC"], 0),
                                    I(O["PSH"], 0), I(O["IMM"], 0x20000), I(O["LI"], 0),
                                    I(O["ADD"], 0), I(O["HALT"], 0)]))
    return progs


def load_programs(P, idxs):
    out = []
    for i in idxs:
        src, exp, desc = P[i]
        code, mem = compile_c(src)
        rec, fin = ref_trace(code, mem)
        pk, _, _ = ref_trace_compiler_abi(code, 2_000_000, b"", mem, sp_init=STACK_TOP)
        assert fin["halted"], desc
        assert (fin["ax"], fin["sp"], fin["bp"], fin["pc"]) == (
            pk["ax"], pk["sp"], pk["bp"], pk["pc"]), f"ref mismatch vs package: {desc}"
        assert fin["ax"] == (exp & MASK), f"expected mismatch: {desc}"
        out.append(dict(desc=desc, code=code, mem=mem, rec=rec, expected=exp & MASK))
    return out


def load_supplementary():
    out = []
    for desc, code in supplementary_programs():
        rec, fin = ref_trace(code, {})
        pk, _, _ = ref_trace_compiler_abi(code, 100_000, b"", {}, sp_init=STACK_TOP)
        assert fin["halted"], desc
        assert (fin["ax"], fin["sp"], fin["bp"], fin["pc"]) == (
            pk["ax"], pk["sp"], pk["bp"], pk["pc"]), f"ref mismatch vs package: {desc}"
        out.append(dict(desc=desc, code=code, mem={}, rec=rec, expected=fin["ax"]))
    return out


def ar_battery(model, progs):
    res = []
    for p in progs:
        r = run_ar(model, p["code"], p["mem"], ref=p["rec"])
        res.append(bool(r["ok"] and r["ax"] == p["expected"]))
    return np.array(res)


# --------------------------------------------------------------------------- #
#  MAIN                                                                         #
# --------------------------------------------------------------------------- #
SIGMAS = [1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 3e-4, 5e-4, 1e-3, 2e-3, 3e-3]
REC_SIGMAS = [3e-4, 1e-3, 3e-3]


def main():
    t0 = time.time()
    quick = os.environ.get("SGD_QUICK", "0") == "1"
    torch.manual_seed(0)
    torch.set_num_threads(int(os.environ.get("SGD_THREADS", "4")))
    res: Dict = dict(sigmas=SIGMAS, temp=TEMP, cam_temp=CAM_TEMP, in_dim=IN_DIM,
                     n_roles=N_ROLES, margin_m=MARGIN_M)

    # ---- programs --------------------------------------------------------- #
    P, idx_a, idx_b, quota = stratified_samples(50, seed=0)
    progs = load_programs(P, idx_a)
    held = load_programs(P, idx_b)
    sup = load_supplementary()
    steps_a = [len(p["rec"]) for p in progs]
    ops_run = sorted({OPNAME[r[4]] for p in progs + held + sup for r in p["rec"]})
    ops_corpus = sorted({OPNAME[r[4]] for p in progs for r in p["rec"]})
    print(f"corpus 1096; stratified quota {quota}")
    print(f"gate sample: 50 programs, {sum(steps_a)} VM steps "
          f"(min {min(steps_a)}, median {int(np.median(steps_a))}, max {max(steps_a)}); "
          f"held-out 50: {sum(len(p['rec']) for p in held)} steps; "
          f"supplementary: {len(sup)} programs")
    print(f"ops executed by the gate sample ({len(ops_corpus)}): {ops_corpus}")
    missing = sorted(set(CORE31) - set(ops_run))
    print(f"ops executed incl. held-out + supplementary: {len(ops_run)}; "
          f"core-31 ops never executed: {missing}")
    res["programs"] = dict(quota=quota, gate=[p["desc"] for p in progs],
                           held=[p["desc"] for p in held], gate_steps=int(sum(steps_a)),
                           held_steps=int(sum(len(p["rec"]) for p in held)),
                           n_sup=len(sup), ops_gate=ops_corpus, ops_all=ops_run,
                           core31_never_executed=missing)

    S = StepSet([p["rec"] for p in progs])
    SH = StepSet([p["rec"] for p in held])
    SS = StepSet([p["rec"] for p in sup])
    print(f"teacher-forced read-outs: gate {S.n_raw} raw -> {S.n} unique rows; "
          f"held-out {SH.n_raw} -> {SH.n}; supplementary {SS.n_raw} -> {SS.n}  "
          f"RSS={rss_gb():.2f} GB")
    res["stepset"] = dict(gate_raw=S.n_raw, gate_unique=S.n, held_raw=SH.n_raw,
                          held_unique=SH.n, sup_raw=SS.n_raw, sup_unique=SS.n)

    # the WHOLE 1096 corpus (reference-validated against the package interpreter and the
    # corpus expected values inside load_programs) — scored by the same verdict
    full = None if quick else load_programs(P, list(range(len(P))))
    SF = None if quick else StepSet([p["rec"] for p in full])
    if SF is not None:
        print(f"full corpus: 1096 programs, {sum(len(p['rec']) for p in full)} VM steps, "
              f"{SF.n_raw} read-outs -> {SF.n} unique rows  RSS={rss_gb():.2f} GB")
        res["stepset"].update(full_raw=SF.n_raw, full_unique=SF.n,
                              full_steps=int(sum(len(p["rec"]) for p in full)))

    res["arms"] = {}
    for arm in ("shared", "private"):
        A: Dict = {}
        model = ComposedALU()
        n_eff = construct(model, private=(arm == "private"))
        W0 = weight_vec(model)
        print(f"\n################ ARM {arm}: {n_eff} effective key entries over "
              f"{len(keyspec())} live (op, role) rows; {W0.numel()} raw params ########")

        # ---- W0: genuine AR runs ------------------------------------------ #
        ta = time.time()
        ar_g = ar_battery(model, progs)
        ar_h = ar_battery(model, held)
        ar_s = ar_battery(model, sup)
        tf_g = S.prog_pass(S.correct(model))
        tf_h = SH.prog_pass(SH.correct(model))
        tf_s = SS.prog_pass(SS.correct(model))
        ar_time = time.time() - ta
        steps_total = sum(len(p["rec"]) for p in progs + held + sup)
        print(f"  W0 AUTOREGRESSIVE byte-exact: gate {int(ar_g.sum())}/50  "
              f"held-out {int(ar_h.sum())}/50  supplementary {int(ar_s.sum())}/{len(sup)}"
              f"   ({steps_total} AR steps, {steps_total/ar_time:.0f} steps/s)")
        print(f"  W0 teacher-forced verdicts:   gate {int(tf_g.sum())}/50  "
              f"held-out {int(tf_h.sum())}/50  supplementary {int(tf_s.sum())}/{len(sup)}"
              f"   min margin {S.margins(model):.4f}")
        A["w0"] = dict(ar_gate=int(ar_g.sum()), ar_held=int(ar_h.sum()),
                       ar_sup=int(ar_s.sum()), n_sup=len(sup), tf_gate=int(tf_g.sum()),
                       tf_held=int(tf_h.sum()), tf_sup=int(tf_s.sum()),
                       min_margin=S.margins(model), ar_steps_per_s=steps_total / ar_time)

        if full is not None:
            ta = time.time()
            ar_f = ar_battery(model, full)
            tf_f = SF.prog_pass(SF.correct(model))
            print(f"  W0 FULL CORPUS autoregressive byte-exact: {int(ar_f.sum())}/1096 "
                  f"(teacher-forced verdict {int(tf_f.sum())}/1096; "
                  f"{time.time()-ta:.0f}s)")
            A["w0"].update(ar_full=int(ar_f.sum()), tf_full=int(tf_f.sum()))

        # ---- AR == TF equivalence under perturbation (checked, not assumed) -- #
        eq = []
        for sigma in ([2e-4, 1e-3] if quick else [5e-5, 2e-4, 5e-4, 1e-3, 3e-3]):
            for t in range(1 if quick else 2):
                torch.manual_seed(900 + t)
                set_weight_vec(model, W0 + sigma * torch.randn_like(W0))
                a = ar_battery(model, progs)
                b = S.prog_pass(S.correct(model))
                eq.append(dict(sigma=sigma, trial=t, ar_pass=int(a.sum()),
                               tf_pass=int(b.sum()), identical=bool((a == b).all())))
        set_weight_vec(model, W0)
        print("  AR-vs-TF per-program verdict equivalence under perturbation: "
              + "  ".join(f"s={e['sigma']:g}:{e['ar_pass']}/{e['tf_pass']}"
                          f"{'=' if e['identical'] else '!='}" for e in eq))
        A["ar_tf_equivalence"] = eq
        assert all(e["identical"] for e in eq), "AR/TF verdicts differ"

        # ---- (a) PRESERVED ------------------------------------------------- #
        gn0 = full_grad_norm(model, S)
        A["grad_norm_w0"] = gn0
        A["preserved"] = []
        cfgs = ([("adamw", 1e-3, 100)] if quick else
                [("adamw", 1e-3, 400), ("adamw", 1e-4, 400), ("sgd", 1e-3, 400),
                 ("sgd", 1e-4, 400), ("adamw", 1e-3, 12000)])
        for opt_name, lr, n in cfgs:
            set_weight_vec(model, W0)
            _, nan = gd(model, S, opt_name=opt_name, lr=lr, n_steps=n)
            cu = S.correct(model)
            pg = int(S.prog_pass(cu).sum())
            ph = int(SH.prog_pass(SH.correct(model)).sum())
            mm = S.margins(model)
            A["preserved"].append(dict(opt=opt_name, lr=lr, steps=n, nan=nan,
                                       gate_pass=pg, held_pass=ph, row_acc=float(cu.mean()),
                                       min_margin=mm))
            print(f"  (a) PRESERVED {opt_name}/lr{lr:g}/{n} steps: grad_norm0={gn0:.3e}  "
                  f"gate {pg}/50  held-out {ph}/50  rows {cu.mean()*100:.3f}%  "
                  f"min_margin {mm:.3f}  nan={nan}")
        # AR confirmation of the longest GD run's final weights
        ar_after = int(ar_battery(model, progs).sum())
        A["preserved_ar_confirm"] = ar_after
        print(f"      AR confirmation after the last GD run: gate {ar_after}/50")
        set_weight_vec(model, W0)

        # ---- (b) STATIC BASIN ---------------------------------------------- #
        A["static"] = {}
        trials = 4 if quick else 20
        width = 0.0
        open_ = True
        for sigma in SIGMAS:
            pg, ph, ra, fam, pfull = [], [], [], [], []
            for t in range(trials):
                torch.manual_seed(t)
                set_weight_vec(model, W0 + sigma * torch.randn_like(W0))
                cu = S.correct(model)
                pg.append(int(S.prog_pass(cu).sum()))
                ph.append(int(SH.prog_pass(SH.correct(model)).sum()))
                ra.append(float(cu.mean()))
                fam.append(S.fam_acc(cu))
                if SF is not None and t < 5:
                    pfull.append(int(SF.prog_pass(SF.correct(model)).sum()))
            fam_stay = {f: float(np.mean([x[f] == 1.0 for x in fam])) for f in fam[0]}
            A["static"][sigma] = dict(
                gate_pass_mean=float(np.mean(pg)), gate_pass_min=int(min(pg)),
                all50_frac=float(np.mean([p == 50 for p in pg])),
                held_pass_mean=float(np.mean(ph)), row_acc=float(np.mean(ra)),
                full_pass_mean=(float(np.mean(pfull)) if pfull else None),
                full_all_frac=(float(np.mean([p == 1096 for p in pfull]))
                               if pfull else None),
                fam_stay_frac=fam_stay)
            if open_ and all(p == 50 for p in pg):
                width = sigma
            else:
                open_ = False
            print(f"  (b) static sigma={sigma:<6g}: gate programs exact mean "
                  f"{np.mean(pg):5.1f}/50 (min {min(pg)}), 50/50 in "
                  f"{np.mean([p == 50 for p in pg])*100:5.1f}% of trials; held-out mean "
                  f"{np.mean(ph):5.1f}/50; full corpus mean "
                  f"{(np.mean(pfull) if pfull else float('nan')):.1f}/1096; fam stay: "
                  + " ".join(f"{k[:3]}={v*100:.0f}%" for k, v in fam_stay.items()))
        A["static_width"] = width
        print(f"  -> STATIC BASIN WIDTH (50/50 in every trial) = {width:g}")
        set_weight_vec(model, W0)

        # ---- (c) ATTRACTOR recovery ---------------------------------------- #
        A["recovery"] = {}
        # Adam's per-parameter step is ~lr: lr 1e-3 is itself a kick larger than a
        # 1e-4..5e-4 basin, so recovery is measured at three step sizes.
        budgets = [("adamw", 1e-3, 200)] if quick else [("adamw", 1e-3, 300),
                                                        ("adamw", 1e-4, 1500),
                                                        ("adamw", 1e-5, 4000)]
        rtrials = 2 if quick else 5
        for sigma in REC_SIGMAS:
            for opt_name, lr, n in budgets:
                rr = []
                for t in range(rtrials):
                    torch.manual_seed(100 + t)
                    set_weight_vec(model, W0 + sigma * torch.randn_like(W0))
                    p0 = int(S.prog_pass(S.correct(model)).sum())
                    at, nan = gd(model, S, opt_name=opt_name, lr=lr, n_steps=n, seed=t,
                                 stop_when_exact=True)
                    cu = S.correct(model)
                    pg = int(S.prog_pass(cu).sum())
                    ph = int(SH.prog_pass(SH.correct(model)).sum())
                    ps = int(SS.prog_pass(SS.correct(model)).sum())
                    arc = int(ar_battery(model, progs).sum()) if t == 0 else None
                    pf = (int(SF.prog_pass(SF.correct(model)).sum())
                          if SF is not None else None)
                    rr.append(dict(gate_after_pert=p0, gate_final=pg, held_final=ph,
                                   sup_final=ps, full_final=pf, exact_at=at, nan=nan,
                                   ar_confirm_gate=arc, fam=S.fam_acc(cu)))
                key = f"{sigma:g}@{opt_name}/lr{lr:g}x{n}"
                A["recovery"][key] = dict(
                    sigma=sigma, opt=opt_name, lr=lr, steps=n, trials=rtrials,
                    recovery_rate=float(np.mean([r["gate_final"] == 50 for r in rr])),
                    gate_after_pert_mean=float(np.mean([r["gate_after_pert"] for r in rr])),
                    gate_final_mean=float(np.mean([r["gate_final"] for r in rr])),
                    held_final_mean=float(np.mean([r["held_final"] for r in rr])),
                    sup_final_mean=float(np.mean([r["sup_final"] for r in rr])),
                    full_final_mean=(float(np.mean([r["full_final"] for r in rr]))
                                     if SF is not None else None),
                    per_trial=rr)
                a = A["recovery"][key]
                print(f"  (c) recovery sigma={sigma:g} {opt_name}/lr{lr:g}/<={n}: "
                      f"after-pert {a['gate_after_pert_mean']:.1f}/50 -> final "
                      f"{a['gate_final_mean']:.1f}/50 (50/50 in "
                      f"{a['recovery_rate']*100:.0f}% of trials); held-out "
                      f"{a['held_final_mean']:.1f}/50; sup {a['sup_final_mean']:.1f}/"
                      f"{len(sup)}; full corpus {a['full_final_mean']}/1096; "
                      f"AR-confirm trial0 gate {rr[0]['ar_confirm_gate']}/50")
        set_weight_vec(model, W0)
        res["arms"][arm] = A

    res["elapsed_s"] = time.time() - t0
    res["peak_rss_gb"] = rss_gb()
    try:
        res["git_head"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE,
                                                  text=True).strip()
    except Exception:
        pass
    out = os.path.join(HERE, "_agent_sgd_composed_machine_results.json")
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    print(f"\nWrote {out}  (elapsed {res['elapsed_s']:.0f}s, peak RSS {rss_gb():.2f} GB)")


def long_equilibrium():
    """Supplement to (a): run AdamW (lr 1e-3, wd 1e-4) far past the point where weight
    decay alone has shrunk the unit coefficients by more than the LUT's snap tolerance,
    so the margin loss MUST engage; log whether byte-exactness holds at the resulting
    wd-vs-margin equilibrium.  Per step decay is (1 - lr*wd) = 1 - 1e-7; a 255-valued
    lane's key crosses the 0.5 snap boundary at a coefficient of 1 - 0.5/255, i.e. after
    ~19.6k decay-only steps."""
    torch.manual_seed(0)
    torch.set_num_threads(int(os.environ.get("SGD_THREADS", "1")))
    P, idx_a, idx_b, _ = stratified_samples(50, seed=0)
    progs = load_programs(P, idx_a)
    held = load_programs(P, idx_b)
    S = StepSet([p["rec"] for p in progs])
    SH = StepSet([p["rec"] for p in held])
    out = {}
    n_total = int(os.environ.get("SGD_LONG_STEPS", "60000"))
    lr = float(os.environ.get("SGD_LONG_LR", "1e-3"))
    wd = float(os.environ.get("SGD_LONG_WD", "1e-4"))
    opt_name = os.environ.get("SGD_LONG_OPT", "adamw")
    tag = os.environ.get("SGD_LONG_TAG", "")
    print(f"long equilibrium: {opt_name} lr={lr:g} wd={wd:g} steps={n_total} "
          f"(decay/step = {lr*wd:g})")
    out["config"] = dict(opt=opt_name, lr=lr, wd=wd, steps=n_total)
    for arm in os.environ.get("SGD_LONG_ARMS", "private,shared").split(","):
        model = ComposedALU()
        construct(model, private=(arm == "private"))
        sup = (model.W_key.detach() == 1.0) & (model.lane_mask > 0)
        log = []
        opt = (torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
               if opt_name == "adamw" else
               torch.optim.SGD(model.parameters(), lr=lr, weight_decay=wd))
        g = torch.Generator().manual_seed(0)
        for step in range(n_total + 1):
            if step % 5000 == 0:
                cu = S.correct(model)
                log.append(dict(step=step, gate=int(S.prog_pass(cu).sum()),
                                held=int(SH.prog_pass(SH.correct(model)).sum()),
                                rows=float(cu.mean()), min_margin=S.margins(model),
                                unit_coef_mean=float(model.W_key.detach()[sup].mean()),
                                unit_coef_min=float(model.W_key.detach()[sup].min())))
                e = log[-1]
                print(f"  [{arm}] step {step:6d}: gate {e['gate']}/50 held {e['held']}/50 "
                      f"rows {e['rows']*100:.3f}% min_margin {e['min_margin']:.3f} "
                      f"unit coef mean {e['unit_coef_mean']:.5f} min {e['unit_coef_min']:.5f}")
            if step == n_total:
                break
            idx = torch.randint(0, S.n, (4096,), generator=g)
            opt.zero_grad(set_to_none=True)
            loss = margin_loss(model, S.feats[idx], S.op[idx], S.role[idx], S.tgt[idx])
            loss.backward()
            opt.step()
        ar = int(ar_battery(model, progs).sum())
        print(f"  [{arm}] AR confirmation at step {n_total}: gate {ar}/50")
        out[arm] = dict(log=log, ar_confirm_gate=ar)
    path = os.path.join(HERE, f"_agent_sgd_composed_machine_long{tag}_results.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"Wrote {path}")


if __name__ == "__main__":
    if os.environ.get("SGD_LONG", "0") == "1":
        long_equilibrium()
    else:
        main()
