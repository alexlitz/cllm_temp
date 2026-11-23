#!/usr/bin/env python3
"""A SOUND acceptance rule for the tier-2 checkpoint spec-decode core.

``analysis/specdecode/tier2_core.verify_pack`` accepts a step when the lane's
(pc, AX, SP, BP) equals the draft's.  That rule alone is NOT sound against an
arbitrary draft (see docs/PROOF_FASTPATH_SOUNDNESS.md, holes H1-H6): everything
the lanes are *seeded* with comes from the draft and is never tied back to what
the previous lane computed.  ``sound_verify`` adds exactly the missing checks and
reports an accepted PREFIX (steps before the first failed check), which is the
quantity Theorem S says equals the serial machine's prefix.

Checks (C1 is the existing rule; the rest are new):
  C0  boot      cps[0] == (pc0, 0, sp0, sp0, mem0)
  C1  step      lane (pc,AX,SP,BP) == draft at every step of the segment
  C2  seam-reg  cps[i+1].regs == draft state at the last step of segment i
  C3  seam-mem  lane memory after segment i (seed + its write log) == cps[i+1].mem
  C4  ops       the opcode fetched at every step is one the lane datapath executes
                itself (not an I/O boundary op, PC inside the image)
  C5  halt      a draft that claims HALT must have HALT fetched at its last step
  C6  canon     lane SP, BP stay integers in [0, 2^32-8) and every write address in
                [0, 2^32): the range on which the device write-log memory provably
                equals the shipped CAM (which masks addresses mod 2^32)
  C7  shape     every segment but the last has exactly K steps, states are contiguous

This module does not modify the tier-2 core; it drives the same adapters.
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "specdecode"))
import tier2_core as T  # noqa: E402

MASK = 0xFFFFFFFF
HALT = 38
IO_OPS = (30, 31, 32, 33)          # OPEN READ CLOS PRTF (isa ids; asserted by caller)
LANE_OPS = set(range(0, 30)) | {34, 35, 36, 37, 38, 39}


def _raw_regs(adapter, out):
    """(K,4,B) float64 UNMASKED [pc, ax, sp, bp] as the lane holds them."""
    if adapter.name == "fp64":
        return out.to(torch.float64).cpu().numpy()
    o = out.to(torch.float64).cpu().numpy()            # fp32: halves must be canonical
    bad = (o < 0) | (o > 65535) | (o != np.round(o))
    j = o[:, 0::2] * 65536.0 + o[:, 1::2]
    j[bad[:, 0::2] | bad[:, 1::2]] = -1.0
    return j


def sound_verify(code, mem0, dr, lanes, K, pc0=0, sp0=None, lane_ops=LANE_OPS):
    """code: list[(op, imm)] image (PC-indexed); dr: a DraftResult (UNTRUSTED);
    lanes: T.Tier2Lanes with lanes.K == K.  Returns dict(accepted_prefix, ok,
    failures=[(segment, check, detail)], halted_verified)."""
    a = lanes.a
    B = lanes.B
    fails = []
    n = int(dr.states.shape[0])
    states = np.asarray(dr.states, dtype=np.int64).reshape(-1, 4)
    cps = dr.cps
    S = (n + K - 1) // K
    canon = lambda m: all(isinstance(k, (int, np.integer)) and 0 <= k <= MASK
                          for k in m)
    # C0 boot
    if not cps or tuple(int(v) for v in cps[0][:4]) != (pc0, 0, sp0, sp0) or \
            {k: v & MASK for k, v in cps[0][4].items() if v & MASK} != \
            {k: v & MASK for k, v in (mem0 or {}).items() if v & MASK}:
        fails.append((0, "C0", "first checkpoint is not the boot state"))
    # C7 shape
    if len(cps) < S:
        fails.append((len(cps), "C7", "missing checkpoints"))
        S = len(cps)
    first_bad = None                         # global step index of the first failure
    halt_ok = True

    def bad(seg, step_in_seg, check, detail):
        nonlocal first_bad
        fails.append((seg, check, detail))
        g = seg * K + step_in_seg
        first_bad = g if first_bad is None else min(first_bad, g)

    if fails:
        first_bad = 0
    M = max(1, max((len(c[4]) for c in cps[:S]), default=1))
    if a.mem.M < M:
        raise ValueError(f"adapter base table M={a.mem.M} < needed {M}")
    M = a.mem.M
    for lo in range(0, S, B):
        hi = min(S, lo + B)
        regs = np.zeros((B, 4))
        ba = np.full((B, M), -2.0)
        bv = np.zeros((B, M))
        for l, s in enumerate(range(lo, hi)):
            pc, ax, sp, bp, mem = cps[s]
            regs[l] = [pc & MASK, ax & MASK, sp & MASK, bp & MASK]
            if not canon(mem) or not (0 <= sp <= MASK - 8 and 0 <= bp <= MASK - 8
                                      and 0 <= ax <= MASK and 0 <= pc <= MASK):
                bad(s, 0, "C6", "checkpoint not canonical")
            for j, (k, v) in enumerate(mem.items()):
                ba[l, j] = float(int(k) & MASK)
                bv[l, j] = float(int(v) & MASK)
        a.seed_np(regs, ba, bv)
        out = lanes.run()
        raw = _raw_regs(a, out)                                   # (K,4,B)
        la, lv, lact = a.dump_log()
        for l, s in enumerate(range(lo, hi)):
            want = states[s * K:(s + 1) * K]
            ln = want.shape[0]
            if ln < K and s != S - 1:
                bad(s, ln, "C7", "short interior segment")
            got = raw[:ln, :, l].astype(np.float64)
            # C1 (masked compare, the existing rule)
            gm = (np.round(got).astype(np.int64)) & MASK
            neq = np.nonzero((gm != want).any(axis=1))[0]
            if neq.size:
                bad(s, int(neq[0]), "C1", f"register mismatch at step {s * K + int(neq[0])}")
            # C6 raw canonical SP/BP (cols 2,3) and integrality
            c6 = np.nonzero((got[:, 2:] < 0).any(axis=1) | (got[:, 2:] > MASK - 8).any(axis=1)
                            | (got != np.round(got)).any(axis=1))[0]
            if c6.size:
                bad(s, int(c6[0]), "C6", "lane SP/BP left the canonical range")
            wbad = [t for t in range(ln) if lact[t, l] and not (0 <= int(la[t, l]) <= MASK)]
            if wbad:
                bad(s, wbad[0], "C6", "non-canonical write address")
            # C4 supported ops, from the pre-state PC of every step
            pre_pc = [int(cps[s][0]) & MASK] + [int(v) for v in want[:-1, 0]]
            for t, p in enumerate(pre_pc):
                if not (0 <= p < len(code)) or code[p][0] not in lane_ops:
                    bad(s, t, "C4", f"op at pc={p} is outside the lane datapath")
                    break
            # C3 seam memory + C2 seam registers
            m = {int(k) & MASK: int(v) & MASK for k, v in cps[s][4].items()}
            for t in range(ln):
                if lact[t, l]:
                    m[int(la[t, l])] = int(lv[t, l])
            if s + 1 < S:
                nxt = cps[s + 1]
                if tuple(int(v) & MASK for v in nxt[:4]) != tuple(int(v) for v in want[-1]):
                    bad(s, ln, "C2", "next checkpoint registers != last verified state")
                wm = {int(k) & MASK: int(v) & MASK for k, v in nxt[4].items()}
                if {k: v for k, v in m.items() if v} != {k: v for k, v in wm.items() if v} \
                        or not canon(nxt[4]):
                    bad(s, ln, "C3", "next checkpoint memory != lane memory")
            elif dr.halted:
                # C5 the halt claim
                if not (0 <= pre_pc[ln - 1] < len(code)) or code[pre_pc[ln - 1]][0] != HALT:
                    fails.append((s, "C5", "draft claims HALT; fetched op is not HALT"))
                    halt_ok = False
    prefix = n if first_bad is None else min(n, first_bad)
    return dict(accepted_prefix=prefix, steps=n, ok=(first_bad is None and halt_ok),
                halted_verified=bool(dr.halted and first_bad is None and halt_ok),
                failures=fails[:8])
