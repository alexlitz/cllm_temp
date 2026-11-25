#!/usr/bin/env python3
r"""teacher.py — single-step teacher data from the SHIPPED fp64 machine, the
automatic derivation of the hand-built routing mask, and a wiring self-check.

*[draft — AI-written, pending review]*

``teacher_batch(n, rng)`` draws random machine states (registers within the
fp64 invariant, random memory at every address the step can read), runs ONE
``Fp64WholeFullISAVM.step()`` of the shipped package per state (fetch patched to
return the drawn (op, imm)), and returns states + next states + the write.  The
shipped step is proven equal to the reference interpreter (queue
``minparam-step-fp64``), so it is the teacher.

``reference_design_theta()`` is a DEBUG-ONLY dyadic theta (written here from the
census cell docstrings, NOT used to initialise or guide training) used for
(a) the wiring self-check of twin.py and (b) computing lane values when the
routing mask of the MASKED arm is derived from the shipped step.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import twin as T  # noqa: E402

from c4vm_minflop import isa  # noqa: E402
from c4vm_minflop.fp64_whole import Fp64WholeFullISAVM, DT  # noqa: E402

NON_IO_OPS = [k for k in range(T.NUM_OPS) if k not in T.IO_OPS]


def _rand_u32(rng, n):
    kind = rng.integers(0, 4, n)
    big = rng.integers(0, 1 << 32, n)
    small = rng.integers(0, 256, n)
    mid = rng.integers(0, 1 << 16, n)
    neg = (1 << 32) - rng.integers(1, 256, n)
    return np.choose(kind, [big, small, mid, neg]).astype(np.int64)


def random_states(n, rng, ops=None):
    ops = NON_IO_OPS if ops is None else ops
    op = rng.choice(ops, n)
    imm = np.where(rng.random(n) < 0.5, rng.integers(0, 64, n), _rand_u32(rng, n))
    # branch immediates are code addresses (>= 0, small)
    br = np.isin(op, [isa.JMP, isa.JSR, isa.BZ, isa.BNZ])
    imm = np.where(br, rng.integers(0, 1 << 20, n), imm)
    pc = rng.integers(0, 1 << 20, n)
    sp = 0x400000 - 4 * rng.integers(0, 1 << 16, n)
    bp = sp + 4 * rng.integers(0, 64, n)
    ax = _rand_u32(rng, n)
    # ax sometimes a stack address (LI/LC read through it), sometimes zero
    ax = np.where(rng.random(n) < 0.15, sp + 4 * rng.integers(0, 8, n), ax)
    ax = np.where(rng.random(n) < 0.1, 0, ax)
    # shift counts: AX small for SHL/SHR half the time
    sh = np.isin(op, [isa.SHL, isa.SHR]) & (rng.random(n) < 0.7)
    ax = np.where(sh, rng.integers(0, 40, n), ax)
    # divisors: zero sometimes
    dv = np.isin(op, [isa.DIV, isa.MOD]) & (rng.random(n) < 0.05)
    ax = np.where(dv, 0, ax)
    mem = []
    for i in range(n):
        m = {}
        for a in (sp[i], ax[i], bp[i], bp[i] + 4):
            if rng.random() < 0.9:
                v = int(_rand_u32(rng, 1)[0])
                if rng.random() < 0.2:
                    v = int(ax[i])          # EQ / zero-diff cases
                m[int(a) & 0xFFFFFFFF] = v
        mem.append(m)
    return dict(op=op, imm=imm, pc=pc, sp=sp, bp=bp, ax=ax, mem=mem)


class _FixedFetch:
    def __init__(self, op, imm):
        self.op = torch.tensor(op, dtype=DT)
        self.imm = torch.tensor(imm & 0xFFFFFFFF, dtype=DT)
        self.n = 1 << 31

    def fetch(self, pc):
        return self.op.clone(), self.imm.clone(), torch.ones_like(self.op)


def load_vm(VM, S):
    n = len(S["op"])
    vm = VM([isa.Instr(isa.NOP, 0)], B=n, device="cpu", mask=0xFFFFFFFF, files={},
            mem_init=None, neural_stdin=True)
    vm.code = _FixedFetch(S["op"], S["imm"])
    z = lambda a: torch.tensor(np.asarray(a, dtype=np.float64), dtype=DT)  # noqa: E731
    vm.PC, vm.SP, vm.BP, vm.AX = z(S["pc"]), z(S["sp"]), z(S["bp"]), z(S["ax"])
    for i, m in enumerate(S["mem"]):
        vm.mem._map[i] = dict(m)
        vm.mem._dirty[i] = True
    # capture writes
    writes = []
    orig = vm.mem.write

    def w(addr, val, active):
        writes.append((addr.clone(), val.clone(), active.clone()))
        return orig(addr, val, active)
    vm.mem.write = w
    return vm, writes


def run_one(VM, S):
    vm, writes = load_vm(VM, S)
    vm.step()
    wa, wv, act = writes[-1] if writes else (None, None, None)
    act = act > 0.5
    return dict(pc=vm.PC.numpy().copy(), sp=vm.SP.numpy().copy(), bp=vm.BP.numpy().copy(),
                ax=vm.AX.numpy().copy(),
                wact=act.numpy().copy(),
                wa=np.where(act.numpy(), np.mod(wa.numpy(), 2 ** 32), 0),
                wv=np.where(act.numpy(), wv.numpy(), 0), halted=vm.halted.numpy().copy())


def teacher(S):
    return run_one(Fp64WholeFullISAVM, S)


def compare(out, ref, mod_sp=True):
    """per-state exact equality (SP/BP mod 2^32, as the step theorem's alpha)."""
    m = 2.0 ** 32
    ok = (out["pc"] == ref["pc"]) & (out["ax"] == ref["ax"])
    ok &= (np.mod(out["sp"], m) == np.mod(ref["sp"], m))
    ok &= (np.mod(out["bp"], m) == np.mod(ref["bp"], m))
    ok &= (out["wact"] == ref["wact"])
    ok &= (out["wa"] == ref["wa"]) & (out["wv"] == ref["wv"])
    return ok


# --------------------------------------------------------------------------- #
def reference_design_theta():
    """DEBUG ONLY (wiring self-check + mask derivation lane values)."""
    th = {k: np.zeros(s) for k, s in T.SPEC.items()}
    th["dec.c"] = np.arange(40.0)
    for k in ("wa", "wb", "wc"):
        th[f"add.{k}"] = 64.0
    th["add.wd"] = 1 / 64; th["add.mb"] = 256.0; th["add.rad"] = 256.0
    th["mul.wu"] = 64.0; th["mul.wg"] = 1.0; th["mul.wd"] = 1 / 64; th["mul.wH"] = 65536.0
    th["bit.wu"] = 64.0; th["bit.wd"] = 1 / 64
    th["bit.comb"] = np.array([[1, 1, -1], [0, 0, 1], [1, 1, -2]], dtype=float)
    th["bit.w2"] = 2.0
    th["cmp.s"] = np.array([8.0, 8.0, 8.0]); th["cmp.b"] = np.array([4.0, -4.0])
    th["cmp.d"] = np.array([1.0, -2.0, 1.0]); th["cmp.teq"] = 0.5
    th["cmp.lt"] = np.array([-1.0, -0.5]); th["cmp.gt"] = np.array([1.0, -0.5])
    th["cmp.combo"] = np.array([[1, 0, 0, 0], [-1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0],
                                [1, 1, 0, 0], [1, 0, 1, 0]], dtype=float)
    th["fold.sign"] = 2.0 ** 31; th["fold.fold"] = 2.0 ** 32
    th["shift.w2"] = 2.0
    th["div.L16"] = math.log(16.0); th["div.Ld"] = np.log(np.arange(1, 16.0))
    th["div.wq"] = np.ones(8); th["div.route"] = 1.0; th["div.sinkv"] = 1.0
    th["cam.wm"] = np.ones(8); th["cam.tc"] = 7.5; th["cam.wv"] = 1.0
    th["frame.pc_inc"] = 1.0; th["frame.stride"] = 4.0; th["frame.lev"] = 8.0
    th["frame.jsr_inc"] = 1.0; th["frame.b256"] = 256.0; th["frame.b128"] = 128.0
    return th


def lanes_for(th, S):
    """lane values (theta th) on states S, using the states' memory dicts."""
    n = len(S["op"])
    z = lambda a: torch.tensor(np.asarray(a, dtype=np.float64), dtype=DT)  # noqa: E731
    mems = S["mem"]

    def rd(addr):
        a = (addr.round().to(torch.int64) & 0xFFFFFFFF).tolist()
        return torch.tensor([float(mems[i].get(a[i], 0)) for i in range(n)], dtype=DT) * \
            float(np.asarray(th["cam.wv"]))
    thf = T.theta_as_floats(th) if not isinstance(next(iter(th.values())), torch.Tensor) else th
    return T.step_lanes(thf, z(S["pc"]), z(S["sp"]), z(S["bp"]), z(S["ax"]),
                        z(S["imm"] & 0xFFFFFFFF), rd)


def derive_mask(n=6000, seed=1):
    """the hand-built routing sparsity: for each (channel, op) the lane(s) whose
    value equals the SHIPPED step's committed value on every sampled state."""
    rng = np.random.default_rng(seed)
    S = random_states(n, rng)
    ref = teacher(S)
    L = lanes_for(reference_design_theta(), S)
    tgt = {"pc": ref["pc"], "sp": ref["sp"], "bp": ref["bp"], "ax": ref["ax"],
           "wa": ref["wa"], "wv": ref["wv"], "wact": ref["wact"].astype(float)}
    mask = {}
    for c in T.CHANNELS:
        Lc = torch.stack(L[c], -1).numpy()
        M = np.zeros((T.NUM_OPS, Lc.shape[1]))
        for k in range(T.NUM_OPS):
            sel = S["op"] == k
            if not sel.any() or k in T.IO_OPS:
                continue
            t = tgt[c][sel]
            if c in ("wa", "wv", "wact") and not ref["wact"][sel].any():
                continue                              # no write: empty row
            if c in ("sp", "bp"):
                hits = [l for l in range(Lc.shape[1])
                        if np.all(np.mod(Lc[sel, l], 2 ** 32) == np.mod(t, 2 ** 32))]
            elif c == "wa":
                hits = [l for l in range(Lc.shape[1])
                        if np.all(np.mod(Lc[sel, l], 2 ** 32) == t)]
            else:
                hits = [l for l in range(Lc.shape[1]) if np.all(Lc[sel, l] == t)]
            if not hits:
                raise RuntimeError(f"no lane matches channel {c} op {isa.NAMES.get(k, k)}")
            M[k, hits[0]] = 1.0
        mask[f"route.{c}"] = M
    return mask


if __name__ == "__main__":
    import json
    import time
    t0 = time.time()
    mask = derive_mask()
    th = reference_design_theta()
    for k, v in mask.items():
        th[k] = v
    print("mask nonzeros:", {k: int(v.sum()) for k, v in mask.items()},
          "total", int(sum(v.sum() for v in mask.values())))
    VM = T.make_trained_vm_class(th, mask)
    print("CAM cell ok:", VM.CAM_CELL_OK)
    rng = np.random.default_rng(7)
    S = random_states(4000, rng)
    ok = compare(run_one(VM, S), teacher(S))
    print(f"wiring self-check (design theta): {ok.sum()}/{len(ok)} states exact "
          f"({time.time()-t0:.1f}s)")
    bad = np.where(~ok)[0][:10]
    for i in bad:
        print("  BAD", isa.NAMES.get(int(S["op"][i])), {k: S[k][i] for k in ("imm", "pc", "sp", "bp", "ax")})
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump({k: v.tolist() for k, v in mask.items()},
              open(os.path.join(HERE, "results", "route_mask.json"), "w"))
