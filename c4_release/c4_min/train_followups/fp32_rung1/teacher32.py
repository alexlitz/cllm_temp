#!/usr/bin/env python3
r"""teacher32.py — single-step teacher data from the SHIPPED fp32 limb machine
(``Fp32LimbFullISAVM``), the automatic derivation of its routing mask, and the
wiring self-check of twin32.py.  Counterpart of train_from_random/teacher.py.

*[draft — AI-written, pending review]*

``reference_design_theta()`` is DEBUG-ONLY (written from the shipped fp32 code's
literals; never used to initialise or guide training): it serves the wiring
self-check and the lane values when the routing mask is derived from the shipped
step.  The mask itself comes from the SHIPPED step's committed values.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import twin32 as T  # noqa: E402

from c4vm_minflop_fp32 import isa  # noqa: E402
from c4vm_minflop_fp32.fp32_limb import Fp32LimbFullISAVM, FP  # noqa: E402

NON_IO_OPS = [k for k in range(T.NUM_OPS) if k not in T.IO_OPS]
M32 = 0xFFFFFFFF


def _rand_u32(rng, n):
    kind = rng.integers(0, 4, n)
    big = rng.integers(0, 1 << 32, n)
    small = rng.integers(0, 256, n)
    mid = rng.integers(0, 1 << 16, n)
    neg = (1 << 32) - rng.integers(1, 256, n)
    return np.choose(kind, [big, small, mid, neg]).astype(np.int64)


def random_states(n, rng, ops=None):
    """same state distribution as the fp64 teacher (registers, memory at every
    address the step can read)."""
    ops = NON_IO_OPS if ops is None else ops
    op = rng.choice(ops, n)
    imm = np.where(rng.random(n) < 0.5, rng.integers(0, 64, n), _rand_u32(rng, n))
    br = np.isin(op, [isa.JMP, isa.JSR, isa.BZ, isa.BNZ])
    imm = np.where(br, rng.integers(0, 1 << 20, n), imm)
    pc = rng.integers(0, 1 << 20, n)
    sp = 0x400000 - 4 * rng.integers(0, 1 << 16, n)
    bp = sp + 4 * rng.integers(0, 64, n)
    ax = _rand_u32(rng, n)
    ax = np.where(rng.random(n) < 0.15, sp + 4 * rng.integers(0, 8, n), ax)
    ax = np.where(rng.random(n) < 0.1, 0, ax)
    sh = np.isin(op, [isa.SHL, isa.SHR]) & (rng.random(n) < 0.7)
    ax = np.where(sh, rng.integers(0, 40, n), ax)
    dv = np.isin(op, [isa.DIV, isa.MOD]) & (rng.random(n) < 0.05)
    ax = np.where(dv, 0, ax)
    mem = []
    for i in range(n):
        m = {}
        for a in (sp[i], ax[i], bp[i], bp[i] + 4):
            if rng.random() < 0.9:
                v = int(_rand_u32(rng, 1)[0])
                if rng.random() < 0.2:
                    v = int(ax[i])
                m[int(a) & M32] = v
        mem.append(m)
    return dict(op=op, imm=imm & M32, pc=pc, sp=sp, bp=bp, ax=ax, mem=mem)


def halves(a, dtype=FP):
    a = np.asarray(a, dtype=np.int64) & M32
    return (torch.tensor((a >> 16) & 0xFFFF, dtype=dtype), torch.tensor(a & 0xFFFF, dtype=dtype))


def load_vm(VM, S):
    n = len(S["op"])
    vm = VM([isa.Instr(isa.NOP, 0)], B=n, device="cpu", mask=M32, files={},
            mem_init=None, neural_stdin=True)
    op = torch.tensor(S["op"], dtype=FP)
    ih, il = halves(S["imm"])
    vm._fetch = lambda: (op.clone(), ih.clone(), il.clone(), torch.ones_like(op))
    vm.PChi, vm.PClo = halves(S["pc"])
    vm.SPhi, vm.SPlo = halves(S["sp"])
    vm.BPhi, vm.BPlo = halves(S["bp"])
    vm.AXhi, vm.AXlo = halves(S["ax"])
    items = [list(m.items()) for m in S["mem"]]
    for j in range(max(len(x) for x in items)):
        a = np.array([x[j][0] if j < len(x) else 0 for x in items])
        v = np.array([x[j][1] if j < len(x) else 0 for x in items])
        act = torch.tensor([1.0 if j < len(x) else 0.0 for x in items], dtype=FP)
        vm.mem.write(*halves(a), *halves(v), act)
    writes = []
    orig = vm.mem.write

    def w(ahi, alo, vhi, vlo, active):
        writes.append((ahi.clone(), alo.clone(), vhi.clone(), vlo.clone(), active.clone()))
        return orig(ahi, alo, vhi, vlo, active)
    vm.mem.write = w
    return vm, writes


def _pair(h, l):
    return np.stack([h.numpy(), l.numpy()], -1).astype(np.float64)


def run_one(VM, S):
    vm, writes = load_vm(VM, S)
    vm.step()
    ah, al, vh, vl, act = writes[-1]
    act = (act > 0.5).numpy()
    wa, wv = _pair(ah, al), _pair(vh, vl)
    return dict(pc=_pair(vm.PChi, vm.PClo), sp=_pair(vm.SPhi, vm.SPlo),
                bp=_pair(vm.BPhi, vm.BPlo), ax=_pair(vm.AXhi, vm.AXlo), wact=act,
                wa=np.where(act[:, None], wa, 0), wv=np.where(act[:, None], wv, 0),
                halted=vm.halted.numpy().copy())


def teacher(S):
    return run_one(Fp32LimbFullISAVM, S)


def compare(out, ref):
    ok = np.ones(len(ref["wact"]), dtype=bool)
    for c in ("pc", "sp", "bp", "ax", "wa", "wv"):
        ok &= (out[c] == ref[c]).all(-1)
    ok &= out["wact"] == ref["wact"]
    return ok


def reference_design_theta():
    """DEBUG ONLY: the shipped fp32 literals (wiring self-check, mask lanes)."""
    th = {k: np.zeros(s) for k, s in T.SPEC.items()}
    th["dec.c"] = np.arange(40.0)
    for k in ("wa", "wb", "wc"):
        th[f"add.{k}"] = 64.0
    th["add.wd"] = 1 / 64; th["add.mb"] = 256.0; th["add.rad"] = 256.0
    th["half.H"] = 65536.0
    th["mul.wu"] = 4096.0; th["mul.wn"] = -4096.0; th["mul.wg"] = 1.0
    th["mul.wd"] = 1 / 4096; th["mul.r"] = 256.0
    th["bit.wu"] = 4096.0; th["bit.wn"] = -4096.0; th["bit.wd"] = 1 / 4096
    th["bit.comb"] = np.array([[1, 1, -1], [0, 0, 1], [1, 1, -2]], dtype=float)
    th["bit.w2"] = 2.0
    th["cmp.s"] = np.array([8.0, 8.0, 8.0]); th["cmp.b"] = np.array([4.0, -4.0])
    th["cmp.d"] = np.array([1.0, -2.0, 1.0]); th["cmp.teq"] = 0.5
    th["cmp.lt"] = np.array([-1.0, -0.5]); th["cmp.gt"] = np.array([1.0, -0.5])
    th["cmp.combo"] = np.array([[1, 0, 0, 0], [-1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0],
                                [1, 1, 0, 0], [1, 0, 1, 0]], dtype=float)
    th["fold.sign"] = 32768.0
    th["shift.w2"] = 2.0
    th["div.dbl"] = 2.0; th["div.qinc"] = 1.0
    th["cam.wm"] = np.ones(8); th["cam.tc"] = 7.5; th["cam.wv"] = 1.0
    th["frame.pc_inc"] = 1.0; th["frame.stride"] = 4.0; th["frame.lev"] = 8.0
    th["frame.jsr_inc"] = 1.0; th["frame.b256"] = 256.0; th["frame.b128"] = 128.0
    return th


def lanes_for(th, S, dtype=FP, cache=None):
    """stacked lane values {c: (B, nl, 2)} with theta th on states S."""
    n = len(S["op"])
    mems = S["mem"]
    thf = {k: (v.to(dtype) if isinstance(v, torch.Tensor)
               else torch.tensor(np.asarray(v, dtype=np.float64), dtype=dtype))
           for k, v in th.items()}
    wv = thf["cam.wv"]

    def rd(hi, lo):
        a = ((hi.detach().round().to(torch.int64) & 0xFFFF) << 16 |
             (lo.detach().round().to(torch.int64) & 0xFFFF)).tolist()
        vals = np.array([mems[i].get(a[i], 0) for i in range(n)], dtype=np.int64)
        h, l = halves(vals, dtype)
        return h * wv, l * wv
    L = T.step_lanes(thf, halves(S["pc"], dtype), halves(S["sp"], dtype),
                     halves(S["bp"], dtype), halves(S["ax"], dtype),
                     halves(S["imm"], dtype), rd, cache=cache)
    return T.stack_lanes(L)


def derive_mask(n=6000, seed=1):
    rng = np.random.default_rng(seed)
    S = random_states(n, rng)
    ref = teacher(S)
    L = lanes_for(reference_design_theta(), S)
    tgt = dict(pc=ref["pc"], sp=ref["sp"], bp=ref["bp"], ax=ref["ax"], wa=ref["wa"],
               wv=ref["wv"], wact=np.stack([np.zeros(n), ref["wact"].astype(float)], -1))
    mask = {}
    for c in T.CHANNELS:
        Lc = L[c].numpy().astype(np.float64)
        M = np.zeros((T.NUM_OPS, Lc.shape[1]))
        for k in range(T.NUM_OPS):
            sel = S["op"] == k
            if not sel.any() or k in T.IO_OPS:
                continue
            if c in ("wa", "wv", "wact") and not ref["wact"][sel].any():
                continue
            t = tgt[c][sel]
            hits = [l for l in range(Lc.shape[1]) if np.all(Lc[sel, l] == t)]
            if not hits:
                raise RuntimeError(f"no lane matches channel {c} op {isa.NAMES.get(k, k)}")
            M[k, hits[0]] = 1.0
        mask[f"route.{c}"] = M
    return mask


def mutated(th, kind):
    th = {k: np.array(v, dtype=np.float64) for k, v in th.items()}
    if kind == "stride8":
        th["frame.stride"] = np.array(8.0)
    elif kind == "add_to_sub":
        r = th["route.ax"]; a, s = T.LANES["ax"].index("add"), T.LANES["ax"].index("sub")
        r[isa.ADD, a], r[isa.ADD, s] = 0.0, 1.0
    elif kind == "pcinc_2m8":
        th["frame.pc_inc"] = np.array(1.0 + 2.0 ** -8)
    elif kind == "dbl_ulp":
        th["div.dbl"] = np.array(float(np.nextafter(np.float32(2.0), np.float32(3.0))))
    return th


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    t0 = time.time()
    mask = derive_mask()
    th = reference_design_theta()
    for k, v in mask.items():
        th[k] = v
    print("mask nonzeros:", {k: int(v.sum()) for k, v in mask.items()},
          "total", int(sum(v.sum() for v in mask.values())), flush=True)
    VM = T.make_trained_vm_class(th, mask)
    print("CAM cell ok:", VM.CAM_CELL_OK, "non-fp32 theta:", VM.NOT_FP32)
    S = random_states(4000, np.random.default_rng(7))
    ref = teacher(S)
    ok = compare(run_one(VM, S), ref)
    print(f"wiring self-check (design theta): {ok.sum()}/{len(ok)} states exact "
          f"({time.time()-t0:.1f}s)", flush=True)
    for i in np.where(~ok)[0][:10]:
        print("  BAD", isa.NAMES.get(int(S["op"][i])), {k: S[k][i] for k in ("imm", "pc", "sp", "bp", "ax")})
    res = dict(mask_nonzeros=int(sum(v.sum() for v in mask.values())),
               design_self_check=f"{int(ok.sum())}/{len(ok)}")
    for kind in ("stride8", "add_to_sub", "pcinc_2m8", "dbl_ulp"):
        VMm = T.make_trained_vm_class(mutated(th, kind), mask)
        okm = compare(run_one(VMm, S), ref)
        res[f"negative_control_{kind}"] = f"{int(okm.sum())}/{len(okm)}"
        print(f"negative control {kind}: {okm.sum()}/{len(okm)} exact (must be < all)", flush=True)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump({k: v.tolist() for k, v in mask.items()},
              open(os.path.join(HERE, "results", "route_mask32.json"), "w"))
    json.dump(res, open(os.path.join(HERE, "results", "wiring_selfcheck.json"), "w"), indent=1)
