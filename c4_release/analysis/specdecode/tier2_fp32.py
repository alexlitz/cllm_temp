#!/usr/bin/env python3
"""Tier-2 adapter for the SHIPPED fp32 half-limb machine (llmvm-fp32).

The machine's own ``_candidates`` datapath (every value a 16-bit half in fp32) is
driven unchanged; only the host-side pieces are replaced, exactly as for fp64:
static in-place register buffers, a device-resident bounded write-log memory keyed
on the exact int64 address ((hi<<16)|lo — an integer op, as in the machine's own
HalfLimbCAMMemory) with fp32 half VALUE tables, and on-device state accumulation.
No fp64 tensor is created on the datapath.
"""
import sys

import numpy as np
import torch

import tier2_core as T

FP = torch.float32


class HalfDeviceLog:
    def __init__(self, B, K, M_base, device):
        self.K, self.B, self.M = K, B, max(1, M_base)
        self.addr = torch.full((K, B), -1, dtype=torch.int64, device=device)
        self.ahi = torch.zeros(K, B, dtype=FP, device=device)      # raw address halves (C6)
        self.alo = torch.zeros(K, B, dtype=FP, device=device)
        self.vhi = torch.zeros(K, B, dtype=FP, device=device)
        self.vlo = torch.zeros(K, B, dtype=FP, device=device)
        self.act = torch.zeros(K, B, dtype=torch.bool, device=device)
        self.wcount = torch.zeros((), dtype=torch.int64, device=device)
        self.baddr = torch.full((self.M, B), -2, dtype=torch.int64, device=device)
        self.bvhi = torch.zeros(self.M, B, dtype=FP, device=device)
        self.bvlo = torch.zeros(self.M, B, dtype=FP, device=device)
        self.rows_k = torch.arange(K, device=device, dtype=torch.int64).unsqueeze(1)
        self._memo = {}

    def begin_step(self):
        self._memo = {}

    def reset(self, baddr, bvhi, bvlo):
        with torch.no_grad():
            self.addr.fill_(-1)
            self.act.zero_()
            self.wcount.zero_()
            self.baddr.copy_(baddr)
            self.bvhi.copy_(bvhi)
            self.bvlo.copy_(bvlo)

    @staticmethod
    def _key(hi, lo):
        return (hi.round().to(torch.int64) << 16) | (lo.round().to(torch.int64) & 0xFFFF)

    def write(self, ahi, alo, vhi, vlo, active):
        sel = (self.rows_k == self.wcount)
        a = self._key(ahi, alo)
        self.addr.copy_(torch.where(sel, a.unsqueeze(0), self.addr))
        self.ahi.copy_(torch.where(sel, ahi.unsqueeze(0), self.ahi))
        self.alo.copy_(torch.where(sel, alo.unsqueeze(0), self.alo))
        self.vhi.copy_(torch.where(sel, vhi.unsqueeze(0), self.vhi))
        self.vlo.copy_(torch.where(sel, vlo.unsqueeze(0), self.vlo))
        self.act.copy_(torch.where(sel, (active > 0.5).unsqueeze(0), self.act))
        self.wcount += 1

    @staticmethod
    def _latest(tab_addr, q, act):
        match = (tab_addr == q.unsqueeze(0))
        if act is not None:
            match = match & act
        any_ = match.any(dim=0)
        Tn = tab_addr.shape[0]
        latest = ((Tn - 1) - match.flip(0).to(torch.uint8).argmax(0)).unsqueeze(0)
        return latest, any_

    def read(self, qhi, qlo):
        key = (id(qhi), id(qlo))
        hit = self._memo.get(key)
        if hit is not None:
            return hit
        q = self._key(qhi, qlo)
        li, ml = self._latest(self.addr, q, self.act)
        bi, mb = self._latest(self.baddr, q, None)
        z = torch.zeros(self.B, dtype=FP, device=q.device)
        hi = torch.where(ml, self.vhi.gather(0, li).squeeze(0),
                         torch.where(mb, self.bvhi.gather(0, bi).squeeze(0), z))
        lo = torch.where(ml, self.vlo.gather(0, li).squeeze(0),
                         torch.where(mb, self.bvlo.gather(0, bi).squeeze(0), z))
        self._memo[key] = (hi, lo)
        return hi, lo


class Fp32Adapter:
    name = "fp32"
    REGS = ("PChi", "PClo", "AXhi", "AXlo", "SPhi", "SPlo", "BPhi", "BPlo")

    def __init__(self, instrs, B, K, M_base, device):
        if T.PKG32 not in sys.path:
            sys.path.insert(0, T.PKG32)
        from c4vm_minflop_fp32 import isa
        from c4vm_minflop_fp32.fp32_limb import Fp32LimbFullISAVM, _MASK32
        assert (isa.OPEN, isa.READ, isa.CLOS, isa.PRTF) == T.IO_OPS and isa.HALT == T.HALT_OP
        self.isa = isa
        self.vm = vm = Fp32LimbFullISAVM(instrs, B=B, device=device, mask=_MASK32,
                                         files={})
        self.B, self.K, self.dev = B, K, torch.device(device)
        for r in self.REGS:
            setattr(vm, r, torch.zeros(B, dtype=FP, device=self.dev))
        vm.halted = torch.zeros(B, dtype=torch.bool, device=self.dev)
        self.mem = HalfDeviceLog(B, K, M_base, self.dev)
        vm.mem = self.mem
        self.cur = torch.zeros(8, B, dtype=FP, device=self.dev)

    def seed_np(self, regs, baddr, bval):
        dev, vm = self.dev, self.vm
        r = regs.astype(np.int64)                                   # (B,4) pc ax sp bp
        halves = np.empty((8, r.shape[0]), dtype=np.float32)
        for j in range(4):
            halves[2 * j] = ((r[:, j] >> 16) & 0xFFFF).astype(np.float32)
            halves[2 * j + 1] = (r[:, j] & 0xFFFF).astype(np.float32)
        ht = torch.from_numpy(halves).to(dev)
        ba = baddr.astype(np.int64)
        bv = bval.astype(np.int64)
        with torch.no_grad():
            for j, name in enumerate(self.REGS):
                getattr(vm, name).copy_(ht[j])
            vm.halted.zero_()
            self.mem.reset(
                torch.from_numpy(ba).to(dev).t().contiguous(),
                torch.from_numpy(((bv >> 16) & 0xFFFF).astype(np.float32)).to(dev).t().contiguous(),
                torch.from_numpy((bv & 0xFFFF).astype(np.float32)).to(dev).t().contiguous())

    def step_body(self):
        vm, isa = self.vm, self.isa
        self.mem.begin_step()
        op, imm_hi, imm_lo, in_range = vm._fetch()
        onehot = vm._one_hot(op, vm.NUM_OPS)
        cands = vm._candidates(imm_hi, imm_lo)

        def commit(name):
            stk = torch.stack([cands[k][name] for k in range(vm.NUM_OPS)], dim=-1)
            return (onehot * stk).sum(-1)

        new = {n: commit(n) for n in ("pc_hi", "pc_lo", "ax_hi", "ax_lo", "sp_hi",
                                      "sp_lo", "bp_hi", "bp_lo")}
        wa_hi, wa_lo = commit("wa_hi"), commit("wa_lo")
        wv_hi, wv_lo = commit("wv_hi"), commit("wv_lo")
        wact = commit("wact")
        is_halt = onehot[:, isa.HALT] > 0.5
        newly = is_halt & (~vm.halted)
        alive = (~vm.halted) & (in_range > 0.5)
        for reg, key in zip(self.REGS, ("pc_hi", "pc_lo", "ax_hi", "ax_lo", "sp_hi",
                                        "sp_lo", "bp_hi", "bp_lo")):
            buf = getattr(vm, reg)
            buf.copy_(torch.where(alive, new[key], buf))
        self.mem.write(wa_hi, wa_lo, wv_hi, wv_lo, wact * alive.to(FP))
        vm.halted.copy_(vm.halted | newly | (in_range <= 0.5))
        self.cur.copy_(torch.stack([getattr(vm, r) for r in self.REGS]))

    def regs_int(self, out):
        """(K,8,B) raw fp32 halves -> ((K,4,B) int64 [pc, ax, sp, bp], (K,B) canonical):
        every half an integer in [0, 65535] (so the half pair IS the 32-bit value the
        shipped machine's own key/fetch arithmetic sees), SP and BP <= 2^32 - 8 (C6)."""
        r = out.round()
        ok = ((r == out) & (out >= 0) & (out <= 65535)).all(dim=1)
        ri = r.to(torch.int64)
        vals = ri[:, 0::2] * 65536 + ri[:, 1::2]
        ok = ok & (vals[:, 2:] <= T.MASK - 8).all(dim=1)
        return vals, ok

    def log_int(self):
        """The lane write-log as int64 (addr, val, act) + per-row canonical flag (C6):
        address and value halves of every active write integral in [0, 65535]."""
        m = self.mem
        canon = lambda x: (x.round() == x) & (x >= 0) & (x <= 65535)  # noqa: E731
        ok = ~m.act | (canon(m.ahi) & canon(m.alo) & canon(m.vhi) & canon(m.vlo))
        v = m.vhi.round().to(torch.int64) * 65536 + m.vlo.round().to(torch.int64)
        return m.addr, v, m.act, ok

    def dump_log(self):
        m = self.mem
        v = ((m.vhi.round().to(torch.int64) & 0xFFFF) << 16) | (m.vlo.round().to(torch.int64) & 0xFFFF)
        return m.addr.cpu().numpy(), v.cpu().numpy(), m.act.cpu().numpy()

    @staticmethod
    def decode(out):
        """(K,8,B) fp32 halves -> (K,4,B) int64 [pc, ax, sp, bp]."""
        o = out.round().to(torch.int64) & 0xFFFF
        return (o[:, 0::2] << 16) | o[:, 1::2]
