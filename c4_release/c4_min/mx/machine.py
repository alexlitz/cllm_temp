#!/usr/bin/env python3
"""llmvm-fp64-mx (opt-in, NOT a shipped package): the llmvm-fp64 machine
(hf_release/c4-vm-minflop Fp64WholeFullISAVM) plus the "mx" macro instructions of
docs/DOOM_REALTIME_2.md §B.  *[draft -- AI-written, pending review]*

Every mx step is still ONE step = one frame: new PC, AX, SP, BP and at most ONE memory write.
The only new datapath piece is one more memory read, mem[BP + 4*imm] (address from the fetched
imm), and an operand mux in front of the unchanged ALU cells.

Changed meaning when imm != 0 (every existing program has imm == 0 there, so nothing changes
for them; the peephole translator refuses a non-zero imm):
  PSH  imm : SP' = SP - 4 - 4 imm; mem[SP'] = AX
  OR..MOD, SI, SC  imm : SP' = SP + 4 + 4 imm
  LEV  imm : SP' = BP + 8 + 4 imm
New opcodes (40..81; 64/65 stay I/O):
  42 JSRP t : SP' = SP - 12; mem[SP'] = PC + 1; PC' = t
  43 LDL  k : AX' = mem[BP + 4k]
  45 LDLP k : AX' = mem[BP + 4k]; SP' = SP - 8; mem[SP'] = AX'
  62 LEAP k : AX' = BP + 4k;      SP' = SP - 8; mem[SP'] = AX'
  46+(o-14) OPI o k : mem[SP - 8] = AX; AX' = AX o k             (o in OR..MOD)
  66+(o-14) OPL o k : mem[SP - 8] = AX; AX' = AX o mem[BP + 4k]
(44 STL is reserved: measured to break this Doom port, which reads stale stack -- not wired.)
The ALU of OPI/OPL is the package's own candidate producers with the operand pair (AX, x)
in place of (mem[SP], AX).
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
FP64_PKG = os.environ.get("C4_FP64_PKG", os.path.join(REPO, "hf_release", "c4-vm-minflop"))
if FP64_PKG not in sys.path:
    sys.path.insert(0, FP64_PKG)

from c4vm_minflop import isa  # noqa: E402
from c4vm_minflop.fp64_whole import Fp64WholeFullISAVM  # noqa: E402
from c4vm_minflop.vm_fullisa import FullISACleverVM, IO_SYSCALL_OPS  # noqa: E402
from c4vm_minflop.vm_runtime import fp_mask, one_hot_opcode, commit_onehot  # noqa: E402

NUM_OPS_MX = 82
JSRP, LDL, STL, LDLP, LEAP = 42, 43, 44, 45, 62
OPI0, OPL0 = 46, 66
ALU_OPS = list(range(14, 30))
POP_OPS = ALU_OPS + [isa.SI, isa.SC]


class MxFp64VM(Fp64WholeFullISAVM):
    """llmvm-fp64 + the mx macro instructions (82-way one-hot dispatch)."""

    def _alu(self, v, x):
        """every ALU op's candidate for the operand pair (v, x) = (left, right), with the
        package's producers and formulas (CleverVM / FullISACleverVM._step_candidates)"""
        m = self.mask
        out = {}
        out[isa.ADD] = fp_mask(v + x, m)
        out[isa.SUB] = fp_mask(v - x, m)
        sign = 2147483648.0
        vs = torch.where(v >= sign, v - 2.0 * sign, v)
        xs = torch.where(x >= sign, x - 2.0 * sign, x)
        DT = self.dtype
        out[isa.EQ] = (v == x).to(DT)
        out[isa.NE] = (v != x).to(DT)
        out[isa.LT] = (vs < xs).to(DT)
        out[isa.GT] = (vs > xs).to(DT)
        out[isa.LE] = (vs <= xs).to(DT)
        out[isa.GE] = (vs >= xs).to(DT)
        vm_ = fp_mask(v, m)
        xm = fp_mask(x, m)
        for d in (self._bitwise_candidates(vm_, xm), self._shift_candidates(vm_, x),
                  self._divmod_candidates(vm_, xm)):
            out.update(d)
        out[isa.MUL] = self._mul_candidate(vm_, xm)
        return out

    def _step_candidates(self, op_f, imm_f):
        nPC, nSP, nBP, nAX, wADDR, wVAL, wACT = super()._step_candidates(op_f, imm_f)
        PC, SP, BP, AX = self.PC, self.SP, self.BP, self.AX
        B, DT, m = self.B, self.dtype, self.mask
        z = torch.zeros(B, dtype=DT, device=self.device)
        one = torch.ones(B, dtype=DT, device=self.device)
        pc_next = PC + 1.0
        for k in range(40, NUM_OPS_MX):
            nPC[k] = pc_next; nSP[k] = SP; nBP[k] = BP; nAX[k] = AX
            wADDR[k] = z; wVAL[k] = z; wACT[k] = z
        # imm-generalised pushes / pops / LEV (== the base ops when imm == 0)
        nSP[isa.PSH] = SP - 4.0 - 4.0 * imm_f
        wADDR[isa.PSH] = SP - 4.0 - 4.0 * imm_f
        for k in POP_OPS:
            nSP[k] = SP + 4.0 + 4.0 * imm_f
        nSP[isa.LEV] = BP + 8.0 + 4.0 * imm_f
        # the one new read: the frame-local word mem[BP + 4 imm]
        loc = self.mem.read(BP + 4.0 * imm_f)
        locm = fp_mask(loc, m)
        # JSRP
        nSP[JSRP] = SP - 12.0; nPC[JSRP] = imm_f
        wADDR[JSRP] = SP - 12.0; wVAL[JSRP] = fp_mask(PC + 1.0, m); wACT[JSRP] = one
        # LDL / LDLP / LEAP
        nAX[LDL] = locm
        nAX[LDLP] = locm; nSP[LDLP] = SP - 8.0
        wADDR[LDLP] = SP - 8.0; wVAL[LDLP] = locm; wACT[LDLP] = one
        lea = fp_mask(BP + 4.0 * imm_f, m)
        nAX[LEAP] = lea; nSP[LEAP] = SP - 8.0
        wADDR[LEAP] = SP - 8.0; wVAL[LEAP] = lea; wACT[LEAP] = one
        # OPI / OPL: the ALU on (AX, imm) / (AX, loc); the shadow push of AX at SP - 8
        ai = self._alu(AX, fp_mask(imm_f, m))
        al = self._alu(AX, locm)
        for o in ALU_OPS:
            for k, cand in ((OPI0 + o - 14, ai[o]), (OPL0 + o - 14, al[o])):
                nAX[k] = cand
                wADDR[k] = SP - 8.0; wVAL[k] = fp_mask(AX, m); wACT[k] = one
        return nPC, nSP, nBP, nAX, wADDR, wVAL, wACT

    def _neural_step_mx(self):
        """CleverVM.step with the 82-way dispatch"""
        op_f, imm_f, in_range = self.code.fetch(self.PC)
        onehot = one_hot_opcode(op_f, NUM_OPS_MX)
        nPC, nSP, nBP, nAX, wADDR, wVAL, wACT = self._step_candidates(op_f, imm_f)

        def stack(d):
            return torch.stack([d[k] for k in range(NUM_OPS_MX)], dim=-1)
        pc_c = commit_onehot(onehot, stack(nPC)); sp_c = commit_onehot(onehot, stack(nSP))
        bp_c = commit_onehot(onehot, stack(nBP)); ax_c = commit_onehot(onehot, stack(nAX))
        waddr = commit_onehot(onehot, stack(wADDR)); wval = commit_onehot(onehot, stack(wVAL))
        wact = commit_onehot(onehot, stack(wACT))
        is_halt = onehot[:, isa.HALT] > 0.5
        newly_halted = is_halt & (~self.halted)
        alive = (~self.halted) & (in_range > 0.5)
        af = alive.to(self.dtype)
        self.PC = torch.where(alive, pc_c, self.PC)
        self.SP = torch.where(alive, sp_c, self.SP)
        self.BP = torch.where(alive, bp_c, self.BP)
        self.AX = torch.where(alive, ax_c, self.AX)
        self.mem.write(waddr, wval, wact * af)
        self.halted = self.halted | newly_halted | (in_range <= 0.5)

    def step(self):
        op_f, imm_f, in_range = self.code.fetch(self.PC)
        op_i = int(op_f[0].round().item())
        if (in_range[0] > 0.5) and not bool(self.halted[0]) and (op_i in IO_SYSCALL_OPS):
            return FullISACleverVM.step(self)        # the I/O boundary, unchanged
        return self._neural_step_mx()
