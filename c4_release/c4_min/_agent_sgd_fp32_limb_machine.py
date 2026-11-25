"""The SGD-stable construction of _agent_sgd_composed_machine.py (E2(2): bounded softmax-LUT
read-out, margin loss, private key lanes, wd = 0) applied to the fp32 LIMB machine
(llmvm-fp32 = hf_release/c4-vm-minflop-fp32, ``Fp32LimbFullISAVM``).

*[draft — AI-written, pending review]*

What changes against the fp64 composed machine
----------------------------------------------
1. **Plumbing = the fp32 limb machine's own datapath.**  Every candidate lane (address
   adders, branch targets, MUL / DIV / MOD / OR / XOR / AND / SHL / SHR words, the signed
   compare booleans, the LI / LC / LEV loads) is taken from the shipped package's
   ``Fp32LimbFullISAVM._candidates`` (its half-limb fp32 code, called on a batch of states),
   not recomputed in Python integers.  Only the operand bytes and the per-byte
   carry / borrow chain of ADD / SUB are formed here, in fp32 on bytes (< 2^9, exact).
   Every lane is checked equal to the exact-integer lane of the fp64 script on every
   row of every program it is used on (``fp32_plumbing_rows_checked``).
2. **Registers are 16-bit halves** (hi, lo) between steps, as in the limb machine; the
   decoded bytes are packed into halves (b0 + 256 b1, b2 + 256 b3), never into a 32-bit
   scalar.
3. **Memory = a half-keyed bounded softmax CAM in fp32**: score = -Tm((qhi-khi)^2 +
   (qlo-klo)^2), zero sink at -Tm/4, value bytes in fp32.  No >2^17 key is formed.
4. **The read-out** is the same ``ComposedALU`` (float32 parameters, T = 30, `2v x - v^2`
   head), same key spec, same private lane mask; argmax taken on the fp32 logits.
5. **wd = 0** in every GD run (E2 found weight decay is what eventually breaks exactness).

Programs, gates and protocol are those of the fp64 composed script: 50-program stratified
gate, disjoint held-out 50, 42 supplementary, the full 1096 corpus; compiled with the
fp32 package's compiler, reference-checked against the fp32 package's interpreter.

Run:  cd c4_release && PYTHONHASHSEED=0 python c4_min/_agent_sgd_fp32_limb_machine.py
      (SGD_QUICK=1 smoke; SGD_LONG=1 long wd=0 stationarity run)
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import random
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

print = functools.partial(print, flush=True)

HERE = os.path.dirname(os.path.abspath(__file__))
C4_RELEASE = os.path.dirname(HERE)
WT = os.path.dirname(C4_RELEASE)
sys.path.insert(0, HERE)
_common = subprocess.check_output(["git", "-C", WT, "rev-parse", "--git-common-dir"],
                                  text=True).strip()
REPO_ROOT = (Path(WT) / _common).resolve().parent
PKG32 = Path(os.environ.get("LLMVM_FP32_PACKAGE", str(Path(WT) / "hf_release/c4-vm-minflop-fp32")))
if not PKG32.is_dir():
    PKG32 = REPO_ROOT / ".claude/worktrees/pkg-fp32/hf_release/c4-vm-minflop-fp32"
sys.path.insert(0, str(PKG32))

import _agent_sgd_composed_machine as CM  # noqa: E402  (protocol, read-out, reference step)
from c4vm_minflop_fp32 import isa as I32  # noqa: E402
from c4vm_minflop_fp32 import fp32_limb as FL  # noqa: E402
from c4vm_minflop_fp32.abi import STACK_TOP as STACK_TOP32, ref_trace_compiler_abi as REF32  # noqa: E402
from c4vm_minflop_fp32.api import compile_c as compile_c32  # noqa: E402

FP = FL.FP
MASK = CM.MASK
O, LID, IN_DIM, STORE_OPS = CM.O, CM.LID, CM.IN_DIM, CM.STORE_OPS
STACK_TOP = CM.STACK_TOP
assert STACK_TOP == STACK_TOP32, (STACK_TOP, STACK_TOP32)
# the ISA numbering must agree for the read-out's op index to mean the same op
for _n, _v in O.items():
    assert int(getattr(I32, _n)) == _v, _n
CAM_TEMP = CM.CAM_TEMP


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


# --------------------------------------------------------------------------- #
#  FP32 PLUMBING — the limb machine's own _candidates on a batch of states      #
# --------------------------------------------------------------------------- #
class _ReplayReads:
    """``mem`` for one _candidates call: returns the given (hi, lo) read results in the
    order _candidates issues them (mem[SP], mem[AX], mem[BP], mem[BP+4]); asserts the
    query addresses are the ones the reads were taken at."""

    def __init__(self, reads, addrs):
        self.reads, self.addrs, self.i = reads, addrs, 0

    def read(self, qhi, qlo):
        ah, al = self.addrs[self.i]
        assert torch.equal(qhi, ah) and torch.equal(qlo, al), f"read {self.i} address"
        r = self.reads[self.i]
        self.i += 1
        return r


def halves(v):
    v = torch.as_tensor(np.asarray(v, dtype=np.int64) & MASK)
    return ((v >> 16) & 0xFFFF).to(FP), (v & 0xFFFF).to(FP)


def bytes_of_halves(h, l):
    """[N, 4] fp32 bytes of a half pair (fp32 floor ops on values < 2^16)."""
    l0 = l - 256.0 * torch.floor(l / 256.0)
    l1 = torch.floor(l / 256.0)
    h0 = h - 256.0 * torch.floor(h / 256.0)
    h1 = torch.floor(h / 256.0)
    return torch.stack([l0, l1, h0, h1], -1)


_VM = None


def _bare_vm(N):
    global _VM
    if _VM is None:
        _VM = FL.Fp32LimbFullISAVM.__new__(FL.Fp32LimbFullISAVM)
        _VM.device = torch.device("cpu")
        _VM.mask = MASK
        _VM.dtype = FP
        _VM.bitwise = FL.BitSerialBitwise(32, FP)
    _VM.B = N
    return _VM


def plumb_fp32(pc, ax, sp, bp, imm, tos_h, mx_h, mbp_h, mbp4_h):
    """Batched fp32 lanes [N, 4, IN_DIM] (float32 tensor).  Register / imm arguments are
    (hi, lo) fp32 half tensors; the four memory reads are (hi, lo) half tensors."""
    N = pc[0].shape[0]
    vm = _bare_vm(N)
    vm.PChi, vm.PClo = pc
    vm.AXhi, vm.AXlo = ax
    vm.SPhi, vm.SPlo = sp
    vm.BPhi, vm.BPlo = bp
    bp4 = FL._addimm32_halves(bp[0], bp[1], 4.0)
    vm.mem = _ReplayReads([tos_h, mx_h, mbp_h, mbp4_h], [sp, ax, bp, bp4])
    C = FL.Fp32LimbFullISAVM._candidates(vm, imm[0], imm[1])
    assert vm.mem.i == 4
    F = torch.zeros(N, 4, IN_DIM, dtype=FP)
    F[:, :, LID["ONE"]] = 1.0
    F[:, 0, LID["J0"]] = 1.0

    def put(name, hl):
        F[:, :, LID[name]] = bytes_of_halves(*hl)

    def cand(op, ch):
        return (C[op][ch + "_hi"], C[op][ch + "_lo"])

    put("PC", pc); put("AX", ax); put("SP", sp); put("BP", bp); put("IMM", imm)
    put("TOS", cand(O["SI"], "wa"))                       # the machine's mem[SP] (SI address)
    put("MAX", cand(O["LI"], "ax")); put("MBP", cand(O["LEV"], "bp"))
    put("MBP4", cand(O["LEV"], "pc"))
    tb = bytes_of_halves(*cand(O["SI"], "wa"))
    ab = bytes_of_halves(*ax)
    c = torch.zeros(N, dtype=FP)
    b = torch.zeros(N, dtype=FP)
    for j in range(4):                                     # byte carry / borrow chain
        F[:, j, LID["CIN"]] = c
        c = torch.floor((tb[:, j] + ab[:, j] + c) / 256.0)
        F[:, j, LID["COUT"]] = c
        F[:, j, LID["BIN"]] = b
        b = ((tb[:, j] - ab[:, j] - b) < 0).to(FP)
        F[:, j, LID["BOUT"]] = b
    for lane, opn in (("FMUL", "MUL"), ("FDIV", "DIV"), ("FMOD", "MOD"), ("FAND", "AND"),
                      ("FOR", "OR"), ("FXOR", "XOR"), ("FSHL", "SHL"), ("FSHR", "SHR"),
                      ("FLEA", "LEA"), ("LCX", "LC")):
        put(lane, cand(O[opn], "ax"))
    for lane, opn in (("CLT", "LT"), ("CEQ", "EQ"), ("CGT", "GT")):
        F[:, 0, LID[lane]] = C[O[opn]]["ax_lo"]
    put("PCINC", cand(O["NOP"], "pc")); put("BRZ", cand(O["BZ"], "pc"))
    put("BRNZ", cand(O["BNZ"], "pc")); put("SPM4", cand(O["PSH"], "sp"))
    put("SPP4", cand(O["ADD"], "sp")); put("SPADJ", cand(O["ADJ"], "sp"))
    put("SPENT", cand(O["ENT"], "sp")); put("SPLEV", cand(O["LEV"], "sp"))
    F[:, 0, LID["AXLO"]] = bytes_of_halves(*cand(O["SC"], "wv"))[:, 0]
    return F


def lanes_for_records(rec, check=True, chunk=4096):
    """fp32 lanes for a list of reference records; with ``check`` every lane is asserted
    equal to the exact-integer lane (CM.plumb) of the same record."""
    out = []
    for s in range(0, len(rec), chunk):
        R = rec[s:s + chunk]
        col = lambda k: [r[k] for r in R]               # noqa: E731
        F = plumb_fp32(halves(col(0)), halves(col(1)), halves(col(2)), halves(col(3)),
                       halves(col(5)), halves(col(6)), halves(col(7)), halves(col(8)),
                       halves(col(9)))
        Fi = F.numpy()
        assert np.all(Fi == np.round(Fi)), "non-integral fp32 lane"
        Fi = Fi.astype(np.int64)
        if check:
            for k, r in enumerate(R):
                want = CM.plumb(*r[:10])
                if not np.array_equal(Fi[k], want):
                    bad = np.argwhere(Fi[k] != want)[0]
                    raise AssertionError(f"fp32 lane {CM.LANES[bad[1]]} byte {bad[0]}: "
                                         f"{Fi[k][tuple(bad)]} != {want[tuple(bad)]} at {r[:10]}")
        out.append(Fi)
    return np.concatenate(out, 0) if out else np.zeros((0, 4, IN_DIM), np.int64)


# --------------------------------------------------------------------------- #
#  HALF-KEYED BOUNDED SOFTMAX CAM (fp32)                                         #
# --------------------------------------------------------------------------- #
class HalfSoftCAM:
    """read(qhi, qlo) = sum_i softmax_i(-Tm((qhi-khi)^2 + (qlo-klo)^2); sink -Tm/4) * v_i,
    everything float32 (numpy float32 arrays: the same arithmetic as fp32 tensors,
    lower per-call overhead).  Exact match scores 0, the sink -Tm/4, any other slot
    <= -Tm, so with Tm = 200 a non-match weight is exp(-150) relative -> 0 in fp32."""
    f32 = np.float32

    def __init__(self, mem_init):
        n = max(64, 2 * len(mem_init or {}) + 64)
        self.kh = np.zeros(n, np.float32)
        self.kl = np.zeros(n, np.float32)
        self.v = np.zeros((n, 4), np.float32)
        self.n = 0
        self.idx = {}
        for a, val in (mem_init or {}).items():
            a &= MASK
            self.write(a >> 16, a & 0xFFFF, CM.b4(val))

    def write(self, hi, lo, val_bytes):
        a = (int(hi) << 16) | int(lo)
        i = self.idx.get(a)
        if i is None:
            if self.n == len(self.kh):
                self.kh = np.concatenate([self.kh, np.zeros_like(self.kh)])
                self.kl = np.concatenate([self.kl, np.zeros_like(self.kl)])
                self.v = np.concatenate([self.v, np.zeros_like(self.v)])
            i = self.idx[a] = self.n
            self.n += 1
            self.kh[i] = hi
            self.kl[i] = lo
        self.v[i] = np.asarray(val_bytes, np.float32)

    def read(self, qhi, qlo):
        """qhi, qlo: python numbers.  Returns (hi, lo) fp32 [1] tensors."""
        f = self.f32
        if self.n == 0:
            z = torch.zeros(1, dtype=FP)
            return z, z.clone()
        dh = self.kh[:self.n] - f(qhi)
        dl = self.kl[:self.n] - f(qlo)
        sc = f(-CAM_TEMP) * (dh * dh + dl * dl)
        sink = f(-CAM_TEMP * 0.25)
        m = max(f(sc.max()), sink)
        w = np.exp(sc - m)
        z = w.sum(dtype=np.float32) + np.exp(sink - m)
        vb = (w[:, None] * self.v[:self.n]).sum(0, dtype=np.float32) / z
        rb = np.round(vb)
        assert float(np.abs(vb - rb).max()) < 1e-6, "CAM read not crisp"
        assert vb.dtype == np.float32
        return (torch.tensor([rb[2] + f(256.0) * rb[3]], dtype=FP),
                torch.tensor([rb[0] + f(256.0) * rb[1]], dtype=FP))


# --------------------------------------------------------------------------- #
#  THE AUTOREGRESSIVE fp32 LIMB MACHINE                                          #
# --------------------------------------------------------------------------- #
def _h(v):
    return (torch.tensor([float((v >> 16) & 0xFFFF)], dtype=FP),
            torch.tensor([float(v & 0xFFFF)], dtype=FP))


@torch.no_grad()
def run_ar(model, code, mem_init, ref=None, max_steps=200_000):
    """Step the composed fp32 limb machine.  State = (hi, lo) halves of PC/AX/SP/BP, all
    produced by the read-out's decoded bytes; memory = the half-keyed fp32 CAM."""
    cam = HalfSoftCAM(mem_init)
    z = torch.zeros(1, dtype=FP)
    pc, ax = (z, z.clone()), (z.clone(), z.clone())
    sp, bp = _h(STACK_TOP), _h(STACK_TOP)
    steps, halted = 0, False
    n = len(code)

    def word(hl):
        return (int(hl[0].item()) << 16) | int(hl[1].item())
    while steps < max_steps:
        ipc = word(pc)
        if not (0 <= ipc < n):
            break
        ins = code[ipc]
        op, imm = int(ins.op), int(ins.imm) & MASK
        bp4 = FL._addimm32_halves(bp[0], bp[1], 4.0)
        tos = cam.read(sp[0].item(), sp[1].item())
        mx = cam.read(ax[0].item(), ax[1].item())
        mbp = cam.read(bp[0].item(), bp[1].item())
        mbp4 = cam.read(bp4[0].item(), bp4[1].item())
        F = plumb_fp32(pc, ax, sp, bp, _h(imm), tos, mx, mbp, mbp4)[0]
        roles = CM.live_roles(op)
        feats = F.repeat(len(roles), 1)
        role_t = torch.tensor([r for r in roles for _ in range(4)])
        op_t = torch.full((4 * len(roles),), op, dtype=torch.long)
        by = model.logits(feats, op_t, role_t).argmax(-1).view(len(roles), 4).to(FP)
        hl = {r: (by[i, 2:3] + 256.0 * by[i, 3:4], by[i, 0:1] + 256.0 * by[i, 1:2])
              for i, r in enumerate(roles)}
        store = None
        if op in STORE_OPS:
            is_byte = (op == O["SC"])
            vb = by[roles.index(5)].tolist()
            if is_byte:
                vb = [vb[0], 0.0, 0.0, 0.0]
            store = (hl[4], vb, is_byte)
        npc, nax, nsp, nbp = hl[0], hl[1], hl[2], hl[3]
        if ref is not None:
            if steps >= len(ref):
                return dict(ok=False, steps=steps, first_divergence=steps, ax=word(ax),
                            halted=False)
            r = ref[steps]
            got = (word(npc), word(nax), word(nsp), word(nbp))
            gst = None
            if store is not None:
                gst = (word(store[0]), CM.w4([int(x) for x in store[1]]), store[2])
            if got != (r[10], r[11], r[12], r[13]) or gst != r[14]:
                return dict(ok=False, steps=steps + 1, first_divergence=steps,
                            ax=word(nax), halted=False)
        if store is not None:
            cam.write(int(store[0][0].item()), int(store[0][1].item()), store[1])
        pc, ax, sp, bp = npc, nax, nsp, nbp
        steps += 1
        if op == O["HALT"]:
            halted = True
            break
    ok = halted and (ref is None or steps == len(ref))
    return dict(ok=ok, steps=steps, first_divergence=None, ax=word(ax), halted=halted)


def ar_battery_serial(model, progs):
    return np.array([bool((r := run_ar(model, p["code"], p["mem"], ref=p["rec"]))["ok"]
                          and r["ax"] == p["expected"]) for p in progs])


@torch.no_grad()
def ar_battery(model, progs, max_steps=200_000):
    """The same autoregressive machine as ``run_ar``, all programs stepped together: one
    batched fp32 plumbing call and one batched read-out per machine step (each program
    keeps its own registers and its own CAM).  Verdict per program as in run_ar: every
    step's 4 registers + store equal the reference, halts at the reference length, AX ==
    expected."""
    N = len(progs)
    cams = [HalfSoftCAM(p["mem"]) for p in progs]
    st = np.zeros((N, 4), dtype=np.int64)
    st[:, 2] = STACK_TOP
    st[:, 3] = STACK_TOP
    alive = np.ones(N, dtype=bool)
    ok = np.zeros(N, dtype=bool)
    steps = np.zeros(N, dtype=np.int64)
    roles = list(range(6))
    while alive.any():
        idx = np.flatnonzero(alive)
        ops, imms = [], []
        for i in idx:
            pc = int(st[i, 0])
            code = progs[i]["code"]
            if not (0 <= pc < len(code)) or steps[i] >= max_steps:
                alive[i] = False
                continue
            ops.append(int(code[pc].op))
            imms.append(int(code[pc].imm) & MASK)
        idx = np.flatnonzero(alive)
        if len(idx) == 0:
            break
        S = st[idx]
        pc, ax, sp, bp = (halves(S[:, k]) for k in range(4))
        bp4 = FL._addimm32_halves(bp[0], bp[1], 4.0)
        bp4i = (bp4[0].to(torch.int64) << 16) | bp4[1].to(torch.int64)
        rd = [[], [], [], []]
        for j, i in enumerate(idx):
            for k, (h, l) in enumerate(((sp[0][j], sp[1][j]), (ax[0][j], ax[1][j]),
                                        (bp[0][j], bp[1][j]), (bp4[0][j], bp4[1][j]))):
                rd[k].append(cams[i].read(float(h), float(l)))
        rdh = [(torch.cat([x[0] for x in r]), torch.cat([x[1] for x in r])) for r in rd]
        F = plumb_fp32(pc, ax, sp, bp, halves(imms), *rdh)            # [n, 4, IN_DIM]
        n = len(idx)
        feats = F.unsqueeze(1).expand(n, 6, 4, IN_DIM).reshape(n * 24, IN_DIM)
        op_t = torch.tensor(ops).repeat_interleave(24)
        role_t = torch.arange(6).repeat_interleave(4).repeat(n)
        by = model.logits(feats, op_t, role_t).argmax(-1).view(n, 6, 4).to(FP)
        hi = by[:, :, 2] + 256.0 * by[:, :, 3]                         # fp32 halves
        lo = by[:, :, 0] + 256.0 * by[:, :, 1]
        word = (hi.to(torch.int64) << 16) | lo.to(torch.int64)          # read back only
        for j, i in enumerate(idx):
            op = ops[j]
            store = None
            if op in STORE_OPS:
                is_byte = (op == O["SC"])
                vb = by[j, 5].tolist()
                if is_byte:
                    vb = [vb[0], 0.0, 0.0, 0.0]
                store = (int(word[j, 4]), CM.w4([int(x) for x in vb]), is_byte, vb,
                         float(hi[j, 4]), float(lo[j, 4]))
            rec = progs[i]["rec"]
            t = int(steps[i])
            nxt = tuple(int(word[j, k]) for k in range(4))
            if t >= len(rec):
                alive[i] = False
                continue
            r = rec[t]
            gst = None if store is None else store[:3]
            if nxt != (r[10], r[11], r[12], r[13]) or gst != r[14]:
                alive[i] = False
                continue
            if store is not None:
                cams[i].write(int(store[4]), int(store[5]), store[3])
            st[i] = nxt
            steps[i] += 1
            if op == O["HALT"]:
                alive[i] = False
                ok[i] = (steps[i] == len(rec)) and (nxt[1] == progs[i]["expected"])
    return ok


# --------------------------------------------------------------------------- #
#  TEACHER-FORCED STEP SET on the fp32 lanes                                     #
# --------------------------------------------------------------------------- #
class StepSet32(CM.StepSet):
    checked_rows = 0

    def __init__(self, traces, check=True):
        raw, prog = [], []
        for pi, rec in enumerate(traces):
            if not rec:
                continue
            L = lanes_for_records(rec, check=check)
            if check:
                StepSet32.checked_rows += len(rec)
            for k, (pc, ax, sp, bp, op, imm, tos, mx, mbp, mbp4, npc, nax, nsp, nbp,
                    store) in enumerate(rec):
                tg = {0: CM.b4(npc), 1: CM.b4(nax), 2: CM.b4(nsp), 3: CM.b4(nbp)}
                if store is not None:
                    tg[4] = CM.b4(store[0])
                    tg[5] = CM.b4(store[1])
                for role, bs in tg.items():
                    blk = np.empty((4, 3 + IN_DIM), dtype=np.int16)
                    blk[:, 0] = op
                    blk[:, 1] = role
                    blk[:, 2] = bs
                    blk[:, 3:] = L[k]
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
        self.fam = np.array([CM.FAM_OF[int(o)] for o in uniq[:, 0]])

    @torch.no_grad()
    def correct(self, model, chunk=32768):
        out = np.zeros(self.n, dtype=bool)
        for i in range(0, self.n, chunk):
            sl = slice(i, i + chunk)
            lg = model.logits(self.feats[sl], self.op[sl], self.role[sl])   # fp32 argmax
            ok = (lg.argmax(-1) == self.tgt[sl]) & torch.isfinite(lg).all(-1)
            out[sl] = ok.numpy()
        return out


# --------------------------------------------------------------------------- #
#  PROGRAMS (fp32 package compiler + interpreter)                                #
# --------------------------------------------------------------------------- #

def load_programs(P, idxs):
    out = []
    for i in idxs:
        src, exp, desc = P[i]
        code, mem = compile_c32(src)
        rec, fin = CM.ref_trace(code, mem)
        pk, _, _ = REF32(code, 2_000_000, b"", mem, sp_init=STACK_TOP)
        assert fin["halted"], desc
        assert (fin["ax"], fin["sp"], fin["bp"], fin["pc"]) == (
            pk["ax"], pk["sp"], pk["bp"], pk["pc"]), f"ref mismatch vs fp32 package: {desc}"
        assert fin["ax"] == (exp & MASK), f"expected mismatch: {desc}"
        out.append(dict(desc=desc, code=code, mem=mem, rec=rec, expected=exp & MASK))
    return out


def load_supplementary():
    out = []
    for desc, code in CM.supplementary_programs():
        rec, fin = CM.ref_trace(code, {})
        pk, _, _ = REF32(code, 100_000, b"", {}, sp_init=STACK_TOP)
        assert fin["halted"], desc
        assert (fin["ax"], fin["sp"], fin["bp"], fin["pc"]) == (
            pk["ax"], pk["sp"], pk["bp"], pk["pc"]), f"ref mismatch vs fp32 package: {desc}"
        out.append(dict(desc=desc, code=code, mem={}, rec=rec, expected=fin["ax"]))
    return out


def shipped_machine_check(progs, limit_steps=4000):
    """The shipped fp32 machine (Fp32LimbFullISAVM.step) on the same programs, B=1:
    its per-step (PC, AX, SP, BP) must equal the reference records the read-out is
    trained / gated on (ties the composed machine's targets to the limb machine)."""
    ok, steps = 0, 0
    for p in progs:
        vm = FL.Fp32LimbFullISAVM(p["code"], B=1, device="cpu", mask=MASK, files={},
                                  stdin_bytes=b"", mem_init=p["mem"], neural_stdin=True)
        vm.SPhi, vm.SPlo = FL._split32(STACK_TOP, 1, vm.device)
        vm.BPhi, vm.BPlo = FL._split32(STACK_TOP, 1, vm.device)
        good = True
        for r in p["rec"][:limit_steps]:
            vm.step()
            st = (FL._join32_int(vm.PChi, vm.PClo), FL._join32_int(vm.AXhi, vm.AXlo),
                  FL._join32_int(vm.SPhi, vm.SPlo), FL._join32_int(vm.BPhi, vm.BPlo))
            steps += 1
            if st != (r[10], r[11], r[12], r[13]):
                good = False
                break
        ok += good
    return ok, steps


# --------------------------------------------------------------------------- #
#  MAIN — the E2(2) protocol, wd = 0                                             #
# --------------------------------------------------------------------------- #
SIGMAS = CM.SIGMAS
REC_SIGMAS = CM.REC_SIGMAS
WD = 0.0


def main():
    t0 = time.time()
    quick = os.environ.get("SGD_QUICK", "0") == "1"
    torch.manual_seed(0)
    torch.set_num_threads(int(os.environ.get("SGD_THREADS", "4")))
    arms = os.environ.get("SGD_ARMS", "private,shared").split(",")
    res: Dict = dict(machine="fp32 limb (llmvm-fp32 Fp32LimbFullISAVM datapath)",
                     package=str(PKG32), sigmas=SIGMAS, temp=CM.TEMP, cam_temp=CAM_TEMP,
                     in_dim=IN_DIM, margin_m=CM.MARGIN_M, wd=WD)
    try:
        res["package_commit"] = subprocess.check_output(
            ["git", "-C", str(PKG32), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        pass
    res["package_fp32_limb_sha256_16"] = hashlib.sha256(
        open(PKG32 / "c4vm_minflop_fp32" / "fp32_limb.py", "rb").read()).hexdigest()[:16]

    P, idx_a, idx_b, quota = CM.stratified_samples(50, seed=0)
    progs = load_programs(P, idx_a)
    held = load_programs(P, idx_b)
    sup = load_supplementary()
    print(f"gate 50: {sum(len(p['rec']) for p in progs)} steps; held-out 50: "
          f"{sum(len(p['rec']) for p in held)}; supplementary {len(sup)}")
    res["programs"] = dict(gate=[p["desc"] for p in progs], held=[p["desc"] for p in held],
                           gate_steps=int(sum(len(p["rec"]) for p in progs)),
                           held_steps=int(sum(len(p["rec"]) for p in held)), n_sup=len(sup))
    ta = time.time()
    sm_ok, sm_steps = shipped_machine_check(progs[:10] if quick else progs)
    print(f"shipped fp32 machine == reference records: {sm_ok}/{10 if quick else 50} "
          f"programs, {sm_steps} steps ({time.time()-ta:.0f}s)")
    res["shipped_machine_equals_reference"] = dict(programs_ok=sm_ok, steps=sm_steps)

    S = StepSet32([p["rec"] for p in progs])
    SH = StepSet32([p["rec"] for p in held])
    SS = StepSet32([p["rec"] for p in sup])
    full = None if quick else load_programs(P, list(range(len(P))))
    SF = None if quick else StepSet32([p["rec"] for p in full])
    res["fp32_plumbing_rows_checked"] = StepSet32.checked_rows
    print(f"fp32 plumbing == exact-integer lanes on {StepSet32.checked_rows} step records; "
          f"gate {S.n_raw} raw -> {S.n} unique rows  RSS={rss_gb():.2f} GB")
    res["stepset"] = dict(gate_raw=S.n_raw, gate_unique=S.n, held_unique=SH.n,
                          sup_unique=SS.n, full_unique=(SF.n if SF else None),
                          full_steps=(int(sum(len(p["rec"]) for p in full)) if full else None))

    res["arms"] = {}
    for arm in arms:
        A: Dict = {}
        model = CM.ComposedALU()
        n_eff = CM.construct(model, private=(arm == "private"))
        W0 = CM.weight_vec(model)
        print(f"\n######## ARM {arm}: {n_eff} effective key entries; {W0.numel()} params")
        ta = time.time()
        ar_g, ar_h, ar_s = ar_battery(model, progs), ar_battery(model, held), ar_battery(model, sup)
        tf_g = S.prog_pass(S.correct(model))
        if arm == arms[0]:
            ser = ar_battery_serial(model, progs[:10])
            A["batched_equals_serial_ar_first10"] = bool((ser == ar_g[:10]).all())
            print(f"  batched AR == serial AR on the first 10 gate programs: "
                  f"{A['batched_equals_serial_ar_first10']}")
        nst = sum(len(p["rec"]) for p in progs + held + sup)
        A["w0"] = dict(ar_gate=int(ar_g.sum()), ar_held=int(ar_h.sum()), ar_sup=int(ar_s.sum()),
                       n_sup=len(sup), tf_gate=int(tf_g.sum()), min_margin=S.margins(model),
                       ar_steps_per_s=nst / (time.time() - ta))
        print(f"  W0 AR: gate {A['w0']['ar_gate']}/50 held {A['w0']['ar_held']}/50 sup "
              f"{A['w0']['ar_sup']}/{len(sup)}; TF gate {A['w0']['tf_gate']}/50; min margin "
              f"{A['w0']['min_margin']:.4f}; {A['w0']['ar_steps_per_s']:.0f} AR steps/s")
        if full is not None and arm == arms[0] and os.environ.get("SGD_FULL_AR", "1") == "1":
            ta = time.time()
            ar_f = ar_battery(model, full)
            tf_f = SF.prog_pass(SF.correct(model))
            A["w0"].update(ar_full=int(ar_f.sum()), tf_full=int(tf_f.sum()),
                           ar_full_s=time.time() - ta)
            print(f"  W0 FULL CORPUS AR: {int(ar_f.sum())}/1096 (TF {int(tf_f.sum())}/1096; "
                  f"{time.time()-ta:.0f}s)")
        elif full is not None:
            A["w0"].update(tf_full=int(SF.prog_pass(SF.correct(model)).sum()))
        # AR == TF verdicts under perturbation
        eq = []
        for sigma in ([2e-4, 1e-3] if quick else [5e-5, 2e-4, 5e-4, 1e-3, 3e-3]):
            for t in range(1 if quick else 2):
                torch.manual_seed(900 + t)
                CM.set_weight_vec(model, W0 + sigma * torch.randn_like(W0))
                a = ar_battery(model, progs)
                b = S.prog_pass(S.correct(model))
                eq.append(dict(sigma=sigma, trial=t, ar_pass=int(a.sum()), tf_pass=int(b.sum()),
                               identical=bool((a == b).all())))
        CM.set_weight_vec(model, W0)
        A["ar_tf_equivalence"] = eq
        print("  AR-vs-TF: " + "  ".join(f"s={e['sigma']:g}:{e['ar_pass']}/{e['tf_pass']}"
                                         f"{'=' if e['identical'] else '!='}" for e in eq))
        assert all(e["identical"] for e in eq), "AR/TF verdicts differ"
        # (a) PRESERVED, wd = 0
        A["grad_norm_w0"] = CM.full_grad_norm(model, S)
        A["preserved"] = []
        cfgs = ([("adamw", 1e-3, 100)] if quick else
                [("adamw", 1e-3, 400), ("adamw", 1e-4, 400), ("sgd", 1e-3, 400),
                 ("sgd", 1e-4, 400), ("adamw", 1e-3, 12000)])
        for opt_name, lr, n in cfgs:
            CM.set_weight_vec(model, W0)
            _, nan = CM.gd(model, S, opt_name=opt_name, lr=lr, n_steps=n, wd=WD)
            cu = S.correct(model)
            row = dict(opt=opt_name, lr=lr, steps=n, nan=nan,
                       gate_pass=int(S.prog_pass(cu).sum()),
                       held_pass=int(SH.prog_pass(SH.correct(model)).sum()),
                       row_acc=float(cu.mean()), min_margin=S.margins(model),
                       max_abs_weight_change=float((CM.weight_vec(model) - W0).abs().max()))
            A["preserved"].append(row)
            print(f"  (a) PRESERVED {opt_name}/lr{lr:g}/{n}: gate {row['gate_pass']}/50 held "
                  f"{row['held_pass']}/50 rows {row['row_acc']*100:.3f}% max|dW| "
                  f"{row['max_abs_weight_change']:.2e}")
        A["preserved_ar_confirm"] = int(ar_battery(model, progs).sum())
        CM.set_weight_vec(model, W0)
        # (b) STATIC BASIN
        A["static"] = {}
        trials = 4 if quick else 20
        width, open_ = 0.0, True
        for sigma in SIGMAS:
            pg, ph, ra, fam, pfull = [], [], [], [], []
            for t in range(trials):
                torch.manual_seed(t)
                CM.set_weight_vec(model, W0 + sigma * torch.randn_like(W0))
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
                full_all_frac=(float(np.mean([p == 1096 for p in pfull])) if pfull else None),
                fam_stay_frac=fam_stay)
            if open_ and all(p == 50 for p in pg):
                width = sigma
            else:
                open_ = False
            print(f"  (b) sigma={sigma:<6g}: gate mean {np.mean(pg):5.1f}/50 (min {min(pg)}), "
                  f"50/50 in {np.mean([p == 50 for p in pg])*100:5.1f}%; full "
                  f"{(np.mean(pfull) if pfull else float('nan')):.1f}/1096")
        A["static_width"] = width
        print(f"  -> STATIC BASIN WIDTH = {width:g}")
        CM.set_weight_vec(model, W0)
        # (c) RECOVERY, wd = 0
        A["recovery"] = {}
        budgets = [("adamw", 1e-3, 200)] if quick else [("adamw", 1e-3, 300),
                                                        ("adamw", 1e-4, 1500),
                                                        ("adamw", 1e-5, 4000)]
        rtrials = 2 if quick else 5
        for sigma in REC_SIGMAS:
            for opt_name, lr, n in budgets:
                rr = []
                for t in range(rtrials):
                    torch.manual_seed(100 + t)
                    CM.set_weight_vec(model, W0 + sigma * torch.randn_like(W0))
                    p0 = int(S.prog_pass(S.correct(model)).sum())
                    at, nan = CM.gd(model, S, opt_name=opt_name, lr=lr, n_steps=n, seed=t,
                                    stop_when_exact=True, wd=WD)
                    cu = S.correct(model)
                    rr.append(dict(
                        gate_after_pert=p0, gate_final=int(S.prog_pass(cu).sum()),
                        held_final=int(SH.prog_pass(SH.correct(model)).sum()),
                        sup_final=int(SS.prog_pass(SS.correct(model)).sum()),
                        full_final=(int(SF.prog_pass(SF.correct(model)).sum())
                                    if SF is not None else None),
                        exact_at=at, nan=nan,
                        ar_confirm_gate=(int(ar_battery(model, progs).sum()) if t == 0 else None),
                        fam=S.fam_acc(cu)))
                key = f"{sigma:g}@{opt_name}/lr{lr:g}x{n}"
                a = A["recovery"][key] = dict(
                    sigma=sigma, opt=opt_name, lr=lr, steps=n, trials=rtrials,
                    recovery_rate=float(np.mean([r["gate_final"] == 50 for r in rr])),
                    gate_after_pert_mean=float(np.mean([r["gate_after_pert"] for r in rr])),
                    gate_final_mean=float(np.mean([r["gate_final"] for r in rr])),
                    held_final_mean=float(np.mean([r["held_final"] for r in rr])),
                    sup_final_mean=float(np.mean([r["sup_final"] for r in rr])),
                    full_final_mean=(float(np.mean([r["full_final"] for r in rr]))
                                     if SF is not None else None),
                    per_trial=rr)
                print(f"  (c) sigma={sigma:g} {opt_name}/lr{lr:g}/<={n}: after-pert "
                      f"{a['gate_after_pert_mean']:.1f} -> {a['gate_final_mean']:.1f}/50 "
                      f"(50/50 in {a['recovery_rate']*100:.0f}%); held {a['held_final_mean']:.1f}; "
                      f"sup {a['sup_final_mean']:.1f}; full {a['full_final_mean']}; "
                      f"AR trial0 {rr[0]['ar_confirm_gate']}/50")
        CM.set_weight_vec(model, W0)
        res["arms"][arm] = A
        json.dump(res, open(_out_path(quick), "w"), indent=1, default=str)

    res["elapsed_s"] = time.time() - t0
    res["peak_rss_gb"] = rss_gb()
    try:
        res["git_head"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE,
                                                  text=True).strip()
    except Exception:
        pass
    json.dump(res, open(_out_path(quick), "w"), indent=1, default=str)
    print(f"\nWrote {_out_path(quick)} (elapsed {res['elapsed_s']:.0f}s, RSS {rss_gb():.2f} GB)")


def _out_path(quick):
    arms = os.environ.get("SGD_ARMS", "private,shared").replace(",", "_")
    return os.path.join(HERE, "_agent_sgd_fp32_limb_machine" + ("_quick" if quick else "")
                        + f"_{arms}_results.json")


def long_wd0():
    """wd = 0 stationarity far past E2's ~16k-step weight-decay horizon (AdamW lr 1e-3)."""
    torch.manual_seed(0)
    torch.set_num_threads(int(os.environ.get("SGD_THREADS", "2")))
    P, idx_a, idx_b, _ = CM.stratified_samples(50, seed=0)
    progs, held = load_programs(P, idx_a), load_programs(P, idx_b)
    S, SH = StepSet32([p["rec"] for p in progs]), StepSet32([p["rec"] for p in held])
    n_total = int(os.environ.get("SGD_LONG_STEPS", "40000"))
    out = dict(config=dict(opt="adamw", lr=1e-3, wd=0.0, steps=n_total))
    for arm in ("private",):
        model = CM.ComposedALU()
        CM.construct(model, private=True)
        W0 = CM.weight_vec(model)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
        g = torch.Generator().manual_seed(0)
        log = []
        for step in range(n_total + 1):
            if step % 5000 == 0:
                cu = S.correct(model)
                log.append(dict(step=step, gate=int(S.prog_pass(cu).sum()),
                                held=int(SH.prog_pass(SH.correct(model)).sum()),
                                rows=float(cu.mean()), min_margin=S.margins(model),
                                max_abs_dW=float((CM.weight_vec(model) - W0).abs().max())))
                print(f"  [{arm}] {log[-1]}")
            if step == n_total:
                break
            idx = torch.randint(0, S.n, (4096,), generator=g)
            opt.zero_grad(set_to_none=True)
            CM.margin_loss(model, S.feats[idx], S.op[idx], S.role[idx], S.tgt[idx]).backward()
            opt.step()
        out[arm] = dict(log=log, ar_confirm_gate=int(ar_battery(model, progs).sum()))
    p = os.path.join(HERE, "_agent_sgd_fp32_limb_machine_long_wd0_results.json")
    json.dump(out, open(p, "w"), indent=1)
    print(f"Wrote {p}")


if __name__ == "__main__":
    if os.environ.get("SGD_LONG", "0") == "1":
        long_wd0()
    else:
        main()
