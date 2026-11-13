#!/usr/bin/env python3
"""proof_fused_cells.py — W-F task 1: fused-kernel FAITHFULNESS of the two
optimized (GPU-fused) subclasses of the proven deployed runtimes.

Subjects (both replace execution with fused/batched GPU kernels and were NOT
covered by INTERP_DEPLOYED_PROOF (W-A5) / INTERP_FP32LIMB_PROOF (W-A6)):

  * ``Fp64FusedVerifyCell``      — examples/coreutils_fp64_gpu_fused.py
      (parent: ``Fp64WholeFullISAVM``, examples/clever_fp64_whole_runtime.py)
  * ``FusedVerifyCell``          — examples/coreutils_minflop_gpu_fused.py
      (parent: ``Fp32LimbFullISAVM``, examples/clever_minflop_fp32_runtime.py)

What each fusion replaces (the composition map, verified statically in F0):
  1. the per-step SERIAL python loop -> ONE K-batched fused forward
     (``verify_batch``: fetch -> one-hot decode -> the parent's candidate
     datapath -> the parent's own one-hot commit formula);
  2. the live CAM READS -> INJECTED draft values (a positional read shim:
     the parent's fixed read order is probed in F1a/F2a and must match);
  3. (fp64 cell only) three CAPTURE-SAFE CLONES of the parent's candidate
     producers (``_shift_candidates`` / ``_divmod_candidates`` /
     ``_bitwise_candidates``) that swap per-call host allocations for
     device-resident constants — claimed "byte-identical arithmetic";
     the fp64 clone additionally ALWAYS uses the §555 magic floor (the
     parent's default C4_OPT_MAGIC_FOLD=1 path folds it to one round()) and
     runs TWO ±1 corrector rounds (the parent's deployed batched form runs
     ONE);
  4. the CUDA-graph / precomputed-schedule dispatch (``PrecomputedVerifyGraph``
     / ``PrecomputedFp64VerifyGraph``) — claimed a pure dispatch optimization.

METHOD (the docs/INTERP_PROOF.md template; the parents' proven lemmas give the
domains — W2a/W2b/W2c/W2d/W2e/W2f/W3/W4/W5 for the fp64 parent; L0-L14 for the
fp32-limb parent):
  F0  static composition map (which parent components each fusion replaces).
  F1a/F2a the injected-read alignment lemma: a recording CAM proves the
      parent issues exactly the fixed read order the positional shim assumes
      (fp64: 7 reads [SP,AX,BP,BP+4,SP,AX,SP]; limb: 4 reads [SP,AX,BP,BP+4])
      and that every read's ADDRESS is the corresponding slot's address.
  F1b cloned-producer differentials on CPU, BITWISE, over the parents'
      component domains (shift/mask, divmod adversarial+random, bitwise).
  F1c/F2b whole-step differentials on CPU, BITWISE: fused verify_batch vs the
      parent machine step-composed with a LIVE CAM over adversarial register
      states x every opcode.
  F1d/F2c GPU numerics: where the fused path runs on CUDA, characterize the
      divergence empirically over enumerable domains (silu/pow libdevice
      axioms; §653 reciprocal epsilon_r over the FULL 2^32-1 divisor domain
      through the cell's own expression; divmod exactness vs int64 on
      adversarial + random pairs; whole-batch GPU-vs-CPU bitwise) and state
      the decode margin (magic-floor band + corrector repair).
  F1e/F2d end-to-end: the example's own byte-exact gates re-run on the idle
      GPU (eager + CUDA-graphed + graph==per-batch cross-check + gcc).

Analysis-only: examples/ is IMPORTED, never modified; optimizer flags toggled
via env only.  No model build.  RSS-bounded (chunked sweeps).

Run:
    PYTHONHASHSEED=0 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=   python analysis/interp_fused/proof_fused_cells.py [--quick]
    PYTHONHASHSEED=0 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=1 python analysis/interp_fused/proof_fused_cells.py --device cuda:0 [--full]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch

from c4_min import isa

RESULTS = {}
_failures = []


def record(section, payload):
    RESULTS.setdefault(section, {}).update(payload)
    print(json.dumps(payload, default=str), flush=True)


def fail(section, msg):
    _failures.append(f"[{section}] {msg}")
    print(f"  !! FAILURE [{section}]: {msg}", flush=True)


# shared domain generators ---------------------------------------------------- #
def boundary_u32():
    b = [0, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, 255, 256, 511,
         0x7FF, 0x800, 0xFFF, 0x1000, 0x7FFF, 0x8000, 0xFFFF, 0x10000, 0x7FFFFFFF,
         0x80000000, 0x80000001, 0xFFFF0000, 0xFFFFFFFE, 0xFFFFFFFF,
         0xAAAAAAAA, 0x55555555, 0x12345678, 0x0F0F0F0F, 0xF0F0F0F0]
    return b


def rand_u32(n, seed=965, device="cpu"):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(0, 1 << 32, (n,), dtype=torch.int64, generator=g)


def _outer_pairs(va, vb):
    """All (a, b) elementwise pairs of two 1-D tensors as equal-length tensors."""
    A = va.repeat(vb.numel())
    B = vb.repeat_interleave(va.numel())
    return A, B


# =========================================================================== #
# F0 — static composition map
# =========================================================================== #
def f0_composition_map():
    from examples.coreutils_fp64_gpu_fused import Fp64FusedVerifyCell, _Fp64InjectedCAM
    from examples.coreutils_minflop_gpu_fused import FusedVerifyCell, _InjectedCAM
    from examples.clever_fp64_whole_runtime import Fp64WholeFullISAVM
    from examples.clever_minflop_fp32_runtime import Fp32LimbFullISAVM

    def overrides(cls, parent):
        out = []
        for k, v in cls.__dict__.items():
            if k.startswith("__") and k != "__init__":
                continue
            if hasattr(parent, k):
                out.append(k)
        return sorted(out)

    m = {
        "fp64_fused": {
            "cell": "Fp64FusedVerifyCell", "parent": "Fp64WholeFullISAVM",
            "overrides_vs_parent": overrides(Fp64FusedVerifyCell, Fp64WholeFullISAVM),
            "replaces": [
                "serial per-step loop -> K-batched verify_batch (fetch/one-hot/parent "
                "_step_candidates/parent commit formula)",
                "live SortedWholeCAMMemory reads -> _Fp64InjectedCAM positional shim "
                "(7 reads/step, READ_SLOT_MAP (0,1,2,3,0,1,0))",
                "parent _shift_candidates/_divmod_candidates/_bitwise_candidates -> "
                "capture-safe clones (device-resident constants); divmod clone: "
                "always-§555-magic-floor + TWO ±1 corrector rounds (parent default "
                "C4_OPT_MAGIC_FOLD=1: fold to one round() + ONE round); bitwise "
                "clone: always 6-weight §593 gate (parent default C4_OPT_MUL_LEAN=1: "
                "3-weight lean)",
                "dispatch -> PrecomputedFp64VerifyGraph CUDA graph (claimed "
                "dispatch-only)",
            ],
        },
        "limb_fused": {
            "cell": "FusedVerifyCell", "parent": "Fp32LimbFullISAVM",
            "overrides_vs_parent": overrides(FusedVerifyCell, Fp32LimbFullISAVM),
            "replaces": [
                "serial per-step loop -> K-batched verify_batch (parent "
                "_fetch/_one_hot/_candidates + the parent's own commit formula)",
                "live HalfLimbCAMMemory reads -> _InjectedCAM positional shim "
                "(4 reads/step: SP,AX,BP,BP+4)",
                "no alive/halted gating + no mem.write inside verify_batch (the "
                "driver checks the committed values against the draft instead)",
                "dispatch -> PrecomputedVerifyGraph CUDA graph (claimed "
                "dispatch-only)",
            ],
        },
    }
    record("f0_composition_map", m)
    return m


# =========================================================================== #
# F1 — the fp64 whole-value fused cell
# =========================================================================== #
def _recording_cam_cls():
    from examples.clever_fp64_whole_runtime import SortedWholeCAMMemory

    class RecordingCAM(SortedWholeCAMMemory):
        def __init__(self, B, device, dtype):
            super().__init__(B, device, dtype=dtype)
            self.log = []

        def read(self, query_addr):
            self.log.append(query_addr.clone())
            return super().read(query_addr)

    return RecordingCAM


def _make_ops_code():
    """A code image whose instr at index k is op k (imm k*7919+3) for k<40,
    then a few adversarial-immediate instrs."""
    code = [isa.Instr(k, (k * 7919 + 3) & 0xFFFFFFFF) for k in range(40)]
    return code


def _pack_mem(mem_dicts, B, device, dtype, addrs_per_lane):
    """Seed a per-lane CAM from per-lane address->value dicts."""
    from examples.clever_fp64_whole_runtime import SortedWholeCAMMemory
    cam = SortedWholeCAMMemory(B, device, dtype=dtype)
    allk = sorted({a for d in mem_dicts for a in d})
    for a in allk:
        at = torch.tensor([float(a)] * B, dtype=dtype, device=device)
        vt = torch.tensor([float(int(d.get(a, 0)) & 0xFFFFFFFF) for d in mem_dicts],
                          dtype=dtype, device=device)
        act = torch.tensor([1.0 if a in d else 0.0 for d in mem_dicts],
                           dtype=dtype, device=device)
        cam.write(at, vt, act)
    return cam


def f1a_read_order(K=64):
    """The injected-read alignment lemma for the fp64 cell: the parent issues
    exactly 6 reads per _step_candidates in the order [SP,AX,BP,BP+4,SP,AX] (post-G4: the deleted deployed override's extra SP re-read for its signed-CMP recompute is gone; base computes signed CMP inline)
    with each read's address the corresponding slot address."""
    from examples.clever_fp64_whole_runtime import Fp64WholeFullISAVM, DT, _MASK32
    from examples.coreutils_fp64_gpu_fused import READ_SLOT_MAP

    code = _make_ops_code()
    vm = Fp64WholeFullISAVM(code, B=K, device="cpu", mask=_MASK32, mem_init=None)
    RC = _recording_cam_cls()
    g = torch.Generator().manual_seed(11)
    sp = torch.randint(0, 1 << 32, (K,), dtype=torch.int64, generator=g).to(DT)
    ax = torch.randint(0, 1 << 32, (K,), dtype=torch.int64, generator=g).to(DT)
    bp = torch.randint(0, 1 << 32, (K,), dtype=torch.int64, generator=g).to(DT)
    vm.SP, vm.AX, vm.BP = sp, ax, bp
    vm.PC = torch.randint(0, 40, (K,), dtype=torch.int64, generator=g).to(DT)
    mem_dicts = [{int(sp[i]): 0x11111111 + i, int(ax[i]): 0x22222222 + i,
                  int(bp[i]): 0x33333333 + i, (int(bp[i]) + 4) & 0xFFFFFFFF: 0x44444444 + i}
                 for i in range(K)]
    vm.mem = _pack_mem(mem_dicts, K, "cpu", DT, None)

    cam = RC(K, "cpu", DT)
    cam._map = [dict(m) for m in vm.mem._map]
    vm.mem = cam
    op_f, imm_f, _ = vm.code.fetch(vm.PC)
    cam.log = []
    vm._step_candidates(op_f, imm_f)
    n_reads = len(cam.log)
    # expected addresses per slot, in the parent's fixed order
    bp4 = torch.tensor([float((int(bp[i]) + 4) & 0xFFFFFFFF) for i in range(K)], dtype=DT)
    expect = [sp, ax, bp, bp4, sp, ax]
    ok = n_reads == len(READ_SLOT_MAP)
    detail = {"reads_issued": n_reads, "read_slot_map": list(READ_SLOT_MAP),
              "order_matches": True, "addr_mismatch": None}
    if ok:
        for i, (got, want) in enumerate(zip(cam.log, expect)):
            if not bool(torch.equal(got.round().to(torch.int64), want.round().to(torch.int64))):
                ok = False
                detail["addr_mismatch"] = {"read_index": i,
                                           "got": got[:4].tolist(), "want": want[:4].tolist()}
                break
    detail["ok"] = ok
    if not ok:
        fail("f1a", f"fp64 read order probe: {detail}")
    record("f1a_read_order_fp64", detail)
    return ok


def f1b_producer_differentials(n_rand=1 << 18, quick=False):
    """CPU BITWISE differentials of the three capture-safe clones vs the parent
    implementations, over the parents' component domains (W2b/W2e/W2f/W3)."""
    from examples.clever_fp64_whole_runtime import (Fp64WholeFullISAVM, DT,
                                                    _MASK32)
    from examples.coreutils_fp64_gpu_fused import Fp64FusedVerifyCell
    from examples.clever_vm_fullisa import FullISACleverVM

    code = _make_ops_code()
    fused = Fp64FusedVerifyCell(code, 8, "cpu")
    parent = Fp64WholeFullISAVM(code, B=8, device="cpu", mask=_MASK32, mem_init=None)
    out = {}

    v_b = torch.tensor([float(x) for x in boundary_u32()], dtype=DT)
    v_r = rand_u32(n_rand).to(DT)

    # ---- shift clone vs FullISACleverVM._shift_candidates ----
    ns = torch.tensor([0., 1., 2., 15., 16., 30., 31., 32., 33., 40., 63., 64.,
                       255., 65535., 65536., float(0x7FFFFFFF), float(0x80000000),
                       float(0xFFFFFFFE), float(0xFFFFFFFF)] +
                      [float(x) for x in rand_u32(4096, seed=7).tolist()], dtype=DT)
    bad = 0
    first = None
    for v in (v_b, v_r):
        for n in ns.tolist():
            vf, nf = v, torch.full_like(v, n)
            f = fused._shift_candidates(vf, nf)
            p = FullISACleverVM._shift_candidates(parent, vf, nf)
            for op in (isa.SHL, isa.SHR):
                if not torch.equal(f[op], p[op]):
                    idx = int((f[op] != p[op]).nonzero()[0].item())
                    bad += 1
                    if first is None:
                        first = {"v": hex(int(v[idx])), "n": n, "op": isa.NAMES[op],
                                 "fused": float(f[op][idx]), "parent": float(p[op][idx])}
                    break
    out["shift_clone_bitwise_mismatches"] = bad
    out["shift_first_witness"] = first
    out["shift_domain"] = f"{len(v_b)+len(v_r)} values x {len(ns)} counts"

    # ---- bitwise clone vs parent (both C4_OPT_MUL_LEAN flag states) ----
    bad = 0
    first = None
    v_r2 = rand_u32(n_rand, seed=19).to(DT)
    pair_sets = [_outer_pairs(v_b, v_b), _outer_pairs(v_b, v_r[:8192]), (v_r, v_r2)]
    n_pairs = sum(A.numel() for A, _ in pair_sets)
    for flag in ("1", "0"):
        old = os.environ.get("C4_OPT_MUL_LEAN")
        os.environ["C4_OPT_MUL_LEAN"] = flag
        try:
            for A, Bp in pair_sets:
                f = fused._bitwise_candidates(A, Bp)
                p = parent._bitwise_candidates(A, Bp)
                for op in (isa.OR, isa.AND, isa.XOR):
                    if not torch.equal(f[op], p[op]):
                        d = (f[op] != p[op]).nonzero()
                        bad += int(d.numel())
                        if first is None:
                            idx = int(d[0].item())
                            first = {"flag": flag, "a": hex(int(A[idx])),
                                     "b": hex(int(Bp[idx])), "op": isa.NAMES[op],
                                     "fused": float(f[op][idx]), "parent": float(p[op][idx])}
        finally:
            if old is None:
                os.environ.pop("C4_OPT_MUL_LEAN")
            else:
                os.environ["C4_OPT_MUL_LEAN"] = old
    out["bitwise_clone_bitwise_mismatches"] = bad
    out["bitwise_first_witness"] = first
    out["bitwise_domain"] = f"{n_pairs} pairs x 3 ops, both flag states"

    # ---- divmod clone vs parent (both C4_OPT_MAGIC_FOLD states) ----
    # domains: W2e adversarial (exact quotients, ±1 lanes, powers of two, byte
    # boundaries, small divisors, b=0) + random
    adv_a, adv_b = [], []
    for b in [1, 2, 3, 7, 10, 100, 1000, 255, 256, 0x10000, 0x01000000,
              0x01FFFFFF, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFE, 0xFFFFFFFF] + \
             [1 << k for k in range(32)]:
        qmax = (0xFFFFFFFF) // b
        for q in {0, 1, 2, qmax, qmax - 1 if qmax > 0 else 0}:
            for a in {q * b, q * b - 1 if q * b > 0 else 0, q * b + 1,
                      0xFFFFFFFF, 0x80000000}:
                adv_a.append(a & 0xFFFFFFFF)
                adv_b.append(b)
    adv_a.extend([0, 1, 0xFFFFFFFF]); adv_b.extend([0, 0, 0])      # b=0 lanes
    ra, rb = rand_u32(n_rand, seed=13), rand_u32(n_rand, seed=17)
    rb[(rb == 0).nonzero()] = 1
    adv_a.extend(ra.tolist()); adv_b.extend(rb.tolist())
    A = torch.tensor([float(x) for x in adv_a], dtype=DT)
    Bv = torch.tensor([float(x) for x in adv_b], dtype=DT)
    out["divmod_domain_pairs"] = len(adv_a)
    bad = 0
    first = None
    for flag in ("1", "0"):
        old = os.environ.get("C4_OPT_MAGIC_FOLD")
        os.environ["C4_OPT_MAGIC_FOLD"] = flag
        try:
            for lo in range(0, A.numel(), 1 << 16):
                f = fused._divmod_candidates(A[lo:lo + (1 << 16)], Bv[lo:lo + (1 << 16)])
                p = parent._divmod_candidates(A[lo:lo + (1 << 16)], Bv[lo:lo + (1 << 16)])
                for op in (isa.DIV, isa.MOD):
                    if not torch.equal(f[op], p[op]):
                        d = (f[op] != p[op]).nonzero()
                        bad += int(d.numel())
                        if first is None:
                            i = int(d[0].item())
                            first = {"flag": flag, "a": hex(adv_a[lo + i]),
                                     "b": hex(adv_b[lo + i]), "op": isa.NAMES[op],
                                     "fused": float(f[op][i]), "parent": float(p[op][i])}
        finally:
            if old is None:
                os.environ.pop("C4_OPT_MAGIC_FOLD")
            else:
                os.environ["C4_OPT_MAGIC_FOLD"] = old
    # plus the exact-int oracle on the same domain (both must equal a//b, a%b)
    ai = A.to(torch.int64)
    bi = Bv.to(torch.int64).clone()
    bi[bi == 0] = 1
    qe = torch.where(Bv == 0, torch.zeros_like(ai), ai // bi)
    re = torch.where(Bv == 0, torch.zeros_like(ai), ai % bi)
    fd = fused._divmod_candidates(A, Bv)
    ex_bad = int((fd[isa.DIV].to(torch.int64) != qe).sum() + (fd[isa.MOD].to(torch.int64) != re).sum())
    out["divmod_clone_vs_parent_mismatches"] = bad
    out["divmod_first_witness"] = first
    out["divmod_vs_exact_int_mismatches"] = ex_bad
    ok = (bad == 0 and ex_bad == 0 and out["shift_clone_bitwise_mismatches"] == 0
          and out["bitwise_clone_bitwise_mismatches"] == 0)
    if not ok:
        fail("f1b", f"fp64 producer differentials: {out}")
    record("f1b_producer_diff_fp64", out)
    return ok


def _fp64_states(K, seed, ops=None):
    """Adversarial+random packed pre-states: per-lane (op, PC, SP, BP, AX) and a
    per-lane memory dict containing the 4 read addresses."""
    from examples.clever_fp64_whole_runtime import DT
    g = torch.Generator().manual_seed(seed)
    bnd = boundary_u32()
    pcs, sps, bps, axs = [], [], [], []
    for i in range(K):
        op = (ops[i % len(ops)] if ops else int(torch.randint(0, 40, (1,), generator=g).item()))
        pcs.append(float(op))
        if i % 2 == 0:      # boundary-flavored
            sps.append(bnd[int(torch.randint(0, len(bnd), (1,), generator=g).item())])
            axs.append(bnd[int(torch.randint(0, len(bnd), (1,), generator=g).item())])
            bps.append(bnd[int(torch.randint(0, len(bnd), (1,), generator=g).item())])
        else:
            sps.append(int(torch.randint(0, 1 << 32, (1,), generator=g).item()))
            axs.append(int(torch.randint(0, 1 << 32, (1,), generator=g).item()))
            bps.append(int(torch.randint(0, 1 << 32, (1,), generator=g).item()))
    mem_dicts = []
    for i in range(K):
        d = {sps[i]: (sps[i] * 2654435761) & 0xFFFFFFFF,
             axs[i]: (axs[i] * 40503 + 7) & 0xFFFFFFFF,
             bps[i]: (bps[i] ^ 0xDEADBEEF) & 0xFFFFFFFF,
             (bps[i] + 4) & 0xFFFFFFFF: (bps[i] + 1) & 0xFFFFFFFF,
             (sps[i] + 4) & 0xFFFFFFFF: 0xCAFEBABE}     # decoy at SP+4
        mem_dicts.append(d)
    return pcs, sps, bps, axs, mem_dicts


def f1c_whole_step_diff(n_batches=6, K=512):
    """CPU BITWISE whole-step differential: fused verify_batch vs the parent
    machine composed with a LIVE CAM, adversarial states x every opcode."""
    from examples.clever_fp64_whole_runtime import Fp64WholeFullISAVM, DT, _MASK32
    from examples.clever_vm_runtime import one_hot_opcode, commit_onehot, NUM_OPS
    from examples.coreutils_fp64_gpu_fused import Fp64FusedVerifyCell, _Fp64InjectedCAM

    code = _make_ops_code()
    parent = Fp64WholeFullISAVM(code, B=K, device="cpu", mask=_MASK32, mem_init=None)
    fused = Fp64FusedVerifyCell(code, K, "cpu")
    bad = 0
    first = None
    lanes_checked = 0
    for bi in range(n_batches):
        pcs, sps, bps, axs, mem_dicts = _fp64_states(K, seed=100 + bi)
        PC = torch.tensor(pcs, dtype=DT)
        SP = torch.tensor([float(x) for x in sps], dtype=DT)
        BP = torch.tensor([float(x) for x in bps], dtype=DT)
        AX = torch.tensor([float(x) for x in axs], dtype=DT)
        # parent with live CAM
        parent.PC, parent.SP, parent.BP, parent.AX = PC.clone(), SP.clone(), BP.clone(), AX.clone()
        parent.mem = _pack_mem(mem_dicts, K, "cpu", DT, None)
        op_f, imm_f, _ = parent.code.fetch(parent.PC)
        onehot = one_hot_opcode(op_f, NUM_OPS)
        (nPC, nSP, nBP, nAX, wADDR, wVAL, wACT) = parent._step_candidates(op_f, imm_f)
        def cmt(d):
            return commit_onehot(onehot, torch.stack([d[k] for k in range(NUM_OPS)], dim=-1))
        ref = {"pc": cmt(nPC), "sp": cmt(nSP), "bp": cmt(nBP), "ax": cmt(nAX),
               "wa": cmt(wADDR), "wv": cmt(wVAL), "wact": cmt(wACT)}
        # fused with injected reads (slot s of lane i is mem at address
        # [SP, AX, BP, BP+4][s] of lane i)
        fused.PC, fused.SP, fused.BP, fused.AX = PC.clone(), SP.clone(), BP.clone(), AX.clone()
        slot_addr = lambda i, s: [sps[i], axs[i], bps[i],
                                  (bps[i] + 4) & 0xFFFFFFFF][s]
        rh = [torch.tensor([float(int(mem_dicts[i][slot_addr(i, s)]) & 0xFFFFFFFF)
                            for i in range(K)], dtype=DT)
              for s in range(4)]
        fused.mem = _Fp64InjectedCAM(rh)
        got = fused.verify_batch()
        lanes_checked += K
        for name in ("pc", "sp", "bp", "ax", "wa", "wv", "wact"):
            if not torch.equal(got[name], ref[name]):
                d = (got[name] != ref[name]).nonzero()
                bad += int(d.numel())
                if first is None:
                    i = int(d[0].item())
                    first = {"batch": bi, "lane": i, "op": isa.NAMES.get(int(pcs[i]), int(pcs[i])),
                             "field": name, "fused": float(got[name][i]), "parent": float(ref[name][i]),
                             "sp": hex(sps[i]), "ax": hex(axs[i])}
    ok = bad == 0
    detail = {"batches": n_batches, "lanes_checked": lanes_checked,
              "mismatches": bad, "first_witness": first}
    if not ok:
        fail("f1c", f"fp64 whole-step differential: {first}")
    record("f1c_whole_step_fp64", detail)
    return ok


def f1d_gpu_numerics(device, full=False, quick=False):
    """GPU-numerics characterization of the fp64 fused cell on CUDA."""
    from examples.clever_fp64_whole_runtime import DT, _MASK32, _NEG
    from examples.coreutils_fp64_gpu_fused import Fp64FusedVerifyCell

    out = {}
    dev = torch.device(device)
    code = _make_ops_code()
    cpu_cell = Fp64FusedVerifyCell(code, 8, "cpu")
    gpu_cell = Fp64FusedVerifyCell(code, 8, device)
    import torch.nn.functional as F

    # ---- (a) libdevice axioms: silu saturation + pow ladders ----
    bits = torch.tensor([0.0, 1.0], dtype=DT, device=dev)
    S = 1.0e6
    silu_pos = F.silu(S * bits)
    silu_neg = F.silu(-S * bits)
    neg_bits = silu_neg.cpu().view(torch.int64)
    out["silu_pm1e6_saturation_gpu"] = bool(
        torch.equal(silu_pos.cpu(), (S * bits).cpu())
        and ((neg_bits == 0) | (neg_bits == -(2 ** 63))).all().item())
    # torch.pow(2.0, k) on CUDA fp64: enumerate the exact/inexact k
    two_dev = torch.tensor(2.0, dtype=DT, device=dev)
    two_cpu = torch.tensor(2.0, dtype=DT)
    bad_pow_k = []
    for k in range(0, 40):
        c = torch.pow(two_cpu, torch.tensor(float(k), dtype=DT))
        g = torch.pow(two_dev, torch.tensor(float(k), dtype=DT, device=dev)).cpu()
        if not torch.equal(c, g):
            bad_pow_k.append({"k": k, "cpu": c.item(), "gpu": g.item()})
    ladder = (2.0 ** torch.arange(33, dtype=DT, device=dev)).cpu()
    ladder_bad_k = [k for k in range(33)
                    if not torch.equal(ladder[k], torch.tensor(2.0 ** k, dtype=DT))]
    out["pow2_scalar_bad_k_gpu"] = bad_pow_k
    out["pow2_ladder_bad_k_gpu"] = ladder_bad_k
    pow_exact = not bad_pow_k and not ladder_bad_k
    pow16 = gpu_cell._pow16.cpu()
    pow16_exact = bool(torch.equal(pow16, torch.tensor([float(16 ** j) for j in range(8)], dtype=DT)))
    shifts_ok = bool(torch.equal(gpu_cell._shifts.cpu(), torch.arange(32)))
    out["pow16_ladder_exact_gpu"] = pow16_exact
    out["shift_ladder_gpu"] = shifts_ok
    out["pow16_ladder_exact_gpu"] = pow16_exact
    out["shift_ladder_gpu"] = shifts_ok

    # ---- (b) the §653 reciprocal through the cell's own expression ----
    def recip(cell, b):
        mm = (b.round().to(torch.int64) - 1) & _MASK32
        nib = torch.stack([((mm >> (4 * j)) & 0xF).to(DT) for j in range(8)], dim=-1)
        logv = torch.where(nib > 0.0, torch.log(cell._pow16 * nib),
                           torch.full_like(nib, _NEG))
        mx = torch.clamp(logv.max(dim=-1).values, min=0.0)
        denom = torch.exp(-mx) + torch.exp(logv - mx.unsqueeze(-1)).sum(dim=-1)
        return torch.exp(-mx) / denom

    # bit-compare GPU vs CPU reciprocal over sample + full epsilon_r on GPU
    n_sample = 1 << 20
    bs = rand_u32(n_sample, seed=31).to(DT)
    r_cpu = recip(cpu_cell, bs)
    r_gpu = recip(gpu_cell, bs.to(dev)).cpu()
    bit_diff = (r_cpu.view(torch.int64) != r_gpu.view(torch.int64))
    n_bitdiff = int(bit_diff.sum())
    bi64 = bs.to(torch.int64).to(dev)
    eps_gpu = ((recip(gpu_cell, bs.to(dev)) * bi64 - 1.0).abs().max().item())
    out["recip_bit_diff_sample"] = {"n": n_sample, "n_bit_diff": n_bitdiff}
    out["eps_r_sample_gpu"] = eps_gpu

    # FULL divisor sweep on GPU (chunked): epsilon_r over all 2^32-1 divisors
    t0 = time.time()
    eps_max = 0.0
    eps_argmax = 0
    CHUNK = 1 << 22
    n_chunks = (1 << 32) // CHUNK if full else 256
    for c in range(n_chunks):
        lo = c * CHUNK + 1
        hi = min(lo + CHUNK, 1 << 32)
        b = torch.arange(lo, hi, dtype=torch.int64, device=dev).to(DT)
        r = recip(gpu_cell, b)
        bi = torch.arange(lo, hi, dtype=torch.int64, device=dev)
        eps = (r * bi.to(DT) - 1.0).abs()
        m = float(eps.max().item())
        if m > eps_max:
            eps_max = m
            eps_argmax = int(bi[int(eps.argmax().item())].item())
        del b, r, bi, eps
    out["eps_r_full_gpu"] = {"domain": f"[1, 2^32) all {((1<<32)-1) if full else n_chunks*CHUNK:,} divisors"
                             if full else f"first {n_chunks*CHUNK:,} divisors",
                             "eps_r_max": eps_max, "eps_argmax_b": eps_argmax,
                             "wall_s": round(time.time() - t0, 1)}
    # margin arithmetic (L10 style): |qf - a/b| <= (2^32-1) * eps_r + fp dust
    margin = (1 << 32) * eps_max
    out["div_margin_bound"] = {"bound": margin, "magic_floor_band": 1.0,
                               "holds": margin < 0.5}

    # ---- (c) divmod OUTPUT exactness on GPU through the fused clone ----
    adv_a, adv_b = [], []
    for b in [1, 2, 3, 7, 10, 100, 1000, 255, 256, 0x10000, 0x01000000,
              0x01FFFFFF, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFE, 0xFFFFFFFF] + \
             [1 << k for k in range(32)]:
        qmax = (0xFFFFFFFF) // b
        for q in {0, 1, 2, qmax, (qmax - 1) if qmax > 0 else 0}:
            for a in {q * b, (q * b - 1) if q * b > 0 else 0, q * b + 1,
                      0xFFFFFFFF, 0x80000000, 0x7FFFFFFF}:
                adv_a.append(a & 0xFFFFFFFF)
                adv_b.append(b)
    adv_a.extend([0, 1, 0xFFFFFFFF, 0x80000000]); adv_b.extend([0, 0, 0, 0])
    ra, rb = rand_u32(1 << 20, seed=41), rand_u32(1 << 20, seed=43)
    rb[(rb == 0).nonzero()] = 1
    adv_a.extend(ra.tolist()); adv_b.extend(rb.tolist())
    A = torch.tensor([float(x) for x in adv_a], dtype=DT, device=dev)
    Bv = torch.tensor([float(x) for x in adv_b], dtype=DT, device=dev)
    bad = 0
    first = None
    for lo in range(0, A.numel(), 1 << 16):
        f = gpu_cell._divmod_candidates(A[lo:lo + (1 << 16)], Bv[lo:lo + (1 << 16)])
        ai = A[lo:lo + (1 << 16)].to(torch.int64)
        bi = Bv[lo:lo + (1 << 16)].to(torch.int64).clone()
        bi[bi == 0] = 1
        qe = torch.where(Bv[lo:lo + (1 << 16)] == 0, torch.zeros_like(ai), ai // bi)
        re = torch.where(Bv[lo:lo + (1 << 16)] == 0, torch.zeros_like(ai), ai % bi)
        dq = f[isa.DIV].to(torch.int64) != qe
        dr = f[isa.MOD].to(torch.int64) != re
        if bool(dq.any()):
            bad += int(dq.sum())
            i = int(dq.nonzero()[0].item())
            if first is None:
                first = {"a": hex(adv_a[lo + i]), "b": hex(adv_b[lo + i]), "field": "DIV",
                         "got": int(f[isa.DIV][i].item()), "want": int(qe[i].item())}
        if bool(dr.any()):
            bad += int(dr.sum())
            i = int(dr.nonzero()[0].item())
            if first is None:
                first = {"a": hex(adv_a[lo + i]), "b": hex(adv_b[lo + i]), "field": "MOD",
                         "got": int(f[isa.MOD][i].item()), "want": int(re[i].item())}
    out["divmod_gpu_vs_exact_int"] = {"pairs": len(adv_a), "mismatches": bad,
                                      "first_witness": first}

    # ---- (d) pow-ladder-dependent components on GPU: CHARACTERIZED, not gated.
    # torch.pow(2.0, k) CUDA-fp64 is 1-2 ulp off exact for some k (the (a)
    # enumeration); the §597 shift scale and the §593 bitwise place-value ladder
    # multiply by these, so the GPU cell can produce masked-integer outputs +-1
    # off the CPU/exact value.  Metric: vs the EXACT integer semantics (the
    # decode-level truth), with rate + worst dust + worst post-mask delta.
    v_b = torch.tensor([float(x) for x in boundary_u32()], dtype=DT)
    v_r = rand_u32(1 << 18, seed=47).to(DT)
    ns_test = list(range(0, 33)) + [40, 63, 64, 1000., float(0xFFFFFFFF)]
    shl_bad = shr_bad = 0
    shl_worst_dust = 0.0
    shl_first = None
    Ai = v_r.to(torch.int64)
    for n in ns_test:
        nn = torch.full_like(v_r, n)
        f = gpu_cell._shift_candidates(v_r.to(dev), nn.to(dev))
        shl = f[isa.SHL].cpu().to(torch.int64)
        shr = f[isa.SHR].cpu().to(torch.int64)
        ni = min(int(n), 32)
        want_shl = (Ai << ni) & 0xFFFFFFFF if ni <= 32 else 0
        sv = torch.where(v_r >= 2 ** 31, v_r - float(0xFFFFFFFF + 1), v_r).to(torch.int64)
        want_shr = (sv >> ni) & 0xFFFFFFFF if ni <= 32 else (sv >> 63) & 0xFFFFFFFF
        d1 = int((shl != want_shl).sum())
        d2 = int((shr != want_shr).sum())
        shl_bad += d1
        shr_bad += d2
        if d1 and shl_first is None:
            i = int((shl != want_shl).nonzero()[0].item())
            shl_first = {"n": n, "v": hex(int(v_r[i])), "gpu": int(shl[i]),
                         "exact": int(want_shl[i])}
    out["shift_gpu_vs_exact_int"] = {
        "values": v_r.numel(), "counts": len(ns_test),
        "shl_mismatches": shl_bad, "shr_mismatches": shr_bad,
        "first_witness": shl_first,
        "note": "pow(2,k) CUDA 1-ulp lanes; see pow2_scalar_bad_k_gpu"}
    wbad = 0
    wfirst = None
    w_total = 0
    worst_delta = 0
    gpu_pair_sets = [_outer_pairs(v_b, v_b), _outer_pairs(v_b, v_r[:8192]),
                     (v_r, rand_u32(v_r.numel(), seed=53).to(DT))]
    for A, Bp in gpu_pair_sets:
        Ai64 = A.to(torch.int64)
        Bi64 = Bp.to(torch.int64)
        f = gpu_cell._bitwise_candidates(A.to(dev), Bp.to(dev))
        for op, exact_of in (("OR", lambda x, y: x | y),
                             ("AND", lambda x, y: x & y),
                             ("XOR", lambda x, y: x ^ y)):
            got = f[getattr(isa, op)].cpu().to(torch.int64)
            want = exact_of(Ai64, Bi64) & 0xFFFFFFFF
            d = got != want
            w_total += got.numel()
            if bool(d.any()):
                wbad += int(d.sum())
                worst_delta = max(worst_delta, int((got - want).abs().max()))
                if wfirst is None:
                    i = int(d.nonzero()[0].item())
                    wfirst = {"a": hex(int(A[i])), "b": hex(int(Bp[i])), "op": op,
                              "gpu": int(got[i]), "exact": int(want[i])}
    out["bitwise_gpu_vs_exact_int"] = {
        "lanes": w_total, "mismatches": wbad, "worst_abs_delta": worst_delta,
        "first_witness": wfirst,
        "note": "place-value ladder 2**k with CUDA pow(2,k) 1-ulp lanes"}

    # ---- (d2) MUL on GPU (no pow/silu on this path: pure half-products) ----
    mbad = 0
    mfirst = None
    for A, Bp in gpu_pair_sets:
        got = gpu_cell._mul_candidate(A.to(dev), Bp.to(dev)).cpu().to(torch.int64)
        want = (A.to(torch.int64) * Bp.to(torch.int64)) & 0xFFFFFFFF
        d = got != want
        if bool(d.any()):
            mbad += int(d.sum())
            if mfirst is None:
                i = int(d.nonzero()[0].item())
                mfirst = {"a": hex(int(A[i])), "b": hex(int(Bp[i])),
                          "gpu": int(got[i]), "exact": int(want[i])}
    out["mul_gpu_vs_exact_int"] = {"lanes": w_total, "mismatches": mbad,
                                   "first_witness": mfirst}

    # ---- (e) whole verify_batch GPU vs CPU, bitwise, adversarial states ----
    from examples.coreutils_fp64_gpu_fused import _Fp64InjectedCAM
    bad = 0
    first = None
    for bi in range(4):
        K = 512
        pcs, sps, bps, axs, mem_dicts = _fp64_states(K, seed=200 + bi)
        PC = torch.tensor(pcs, dtype=DT)
        SP = torch.tensor([float(x) for x in sps], dtype=DT)
        BP = torch.tensor([float(x) for x in bps], dtype=DT)
        AX = torch.tensor([float(x) for x in axs], dtype=DT)
        slot_addr = lambda i, s: [sps[i], axs[i], bps[i],
                                  (bps[i] + 4) & 0xFFFFFFFF][s]
        rh = [torch.tensor([float(int(mem_dicts[i][slot_addr(i, s)]) & 0xFFFFFFFF)
                            for i in range(K)], dtype=DT)
              for s in range(4)]
        cpu_cell2 = Fp64FusedVerifyCell(code, K, "cpu")
        cpu_cell2.PC, cpu_cell2.SP, cpu_cell2.BP, cpu_cell2.AX = PC, SP, BP, AX
        cpu_cell2.mem = _Fp64InjectedCAM(rh)
        g = cpu_cell2.verify_batch()
        gpu_cell2 = Fp64FusedVerifyCell(code, K, device)
        gpu_cell2.PC = PC.to(dev); gpu_cell2.SP = SP.to(dev)
        gpu_cell2.BP = BP.to(dev); gpu_cell2.AX = AX.to(dev)
        gpu_cell2.mem = _Fp64InjectedCAM([t.to(dev) for t in rh])
        h = gpu_cell2.verify_batch()
        for name in ("pc", "sp", "bp", "ax", "wa", "wv", "wact"):
            if not torch.equal(h[name].cpu(), g[name]):
                d = (h[name].cpu() != g[name]).nonzero()
                bad += int(d.numel())
                if first is None:
                    i = int(d[0].item())
                    first = {"batch": bi, "lane": i, "op": isa.NAMES.get(int(pcs[i]), int(pcs[i])),
                             "field": name, "gpu": float(h[name][i]), "cpu": float(g[name][i])}
    out["verify_batch_gpu_vs_cpu"] = {"batches": 4, "lanes": 2048, "mismatches": bad,
                                      "first_witness": first,
                                      "note": "the same pow-ladder divergence at the "
                                              "committed-cell level (fail-closed under "
                                              "the driver's all_matched check)"}

    # Gate the axioms that MUST hold (silu saturation, 16^j ladder, divmod
    # exactness + margin, MUL exactness).  The pow(2,k)-ladder shift/bitwise
    # divergence is a FINDING recorded verbatim above (GPU!=CPU!=exact on the
    # affected k), never weakened to pass.
    ok = (out["silu_pm1e6_saturation_gpu"] and pow16_exact and shifts_ok
          and out["divmod_gpu_vs_exact_int"]["mismatches"] == 0
          and out["mul_gpu_vs_exact_int"]["mismatches"] == 0
          and out["div_margin_bound"]["holds"])
    out["gates_passed"] = ok
    out["divergence_findings"] = {
        "pow2_scalar_bad_k": [b["k"] for b in bad_pow_k],
        "shift_shl_lanes_off_exact": shl_bad,
        "bitwise_lanes_off_exact": wbad,
        "verify_batch_lanes_gpu_ne_cpu": bad,
    }
    if not ok:
        fail("f1d", f"fp64 GPU numerics gates: {json.dumps(out, default=str)[:600]}")
    record("f1d_gpu_numerics_fp64", out)
    return ok


def f1e_end_to_end(device, quick=False):
    """The example's own byte-exact gates on the GPU: eager + CUDA-graphed +
    graph==per-batch cross-check + gcc (+ CPU cell where cheap)."""
    import examples.coreutils_fp64_gpu_fused as FG
    out = {}
    utils = ["echo"] if quick else ["echo", "wc", "seq"]
    for key in utils:
        r = FG.run_one(key, K=1024, device=device, max_steps=2000000,
                       do_cpu=(key == "echo"), graphed=True, cross_check=True)
        g = r["gpu"]
        out[key] = {
            "overall_ok": r["overall_ok"], "all_matched": g["all_matched"],
            "register_linf": g["register_linf"], "write_linf": g["write_linf"],
            "n_steps": g["n_steps"], "n_verified_steps": g["n_verified_steps"],
            "gate_gpu_eq_gcc": r["gate_gpu_eq_gcc"],
            "gate_gpu_eq_cpu": r["gate_gpu_eq_cpu"],
            "gate_graph_eq_perbatch": r["gate_graph_eq_perbatch"],
            "genuine_cell": r["genuine_cell"],
            "warm_us_per_step": g.get("warm_us_per_step"),
        }
        if not r["overall_ok"]:
            fail("f1e", f"fp64 end-to-end {key}: {out[key]} first={g.get('first_mismatch')}")
    record("f1e_end_to_end_fp64", out)
    return all(v["overall_ok"] for v in out.values())


# =========================================================================== #
# F2 — the fp32-limb fused cell
# =========================================================================== #
def f2a_read_order(K=64):
    from examples.clever_minflop_fp32_runtime import Fp32LimbFullISAVM, FP, _MASK32
    from examples.clever_minflop_fp32_runtime import _split32

    code = _make_ops_code()
    vm = Fp32LimbFullISAVM(code, B=K, device="cpu", mask=_MASK32, mem_init=None)

    class RecCAM(vm.mem.__class__):
        def __init__(self, B, device):
            super().__init__(B, device)
            self.log = []

        def read(self, qhi, qlo):
            self.log.append((qhi.clone(), qlo.clone()))
            return super().read(qhi, qlo)

    g = torch.Generator().manual_seed(12)
    sp = torch.randint(0, 1 << 32, (K,), dtype=torch.int64, generator=g)
    ax = torch.randint(0, 1 << 32, (K,), dtype=torch.int64, generator=g)
    bp = torch.randint(0, 1 << 32, (K,), dtype=torch.int64, generator=g)
    vm.SPhi, vm.SPlo = _split32(0, K, "cpu")
    for i in range(K):
        vm.SPhi[i] = float((int(sp[i]) >> 16) & 0xFFFF); vm.SPlo[i] = float(sp[i] & 0xFFFF)
        vm.AXhi[i] = float((int(ax[i]) >> 16) & 0xFFFF); vm.AXlo[i] = float(ax[i] & 0xFFFF)
        vm.BPhi[i] = float((int(bp[i]) >> 16) & 0xFFFF); vm.BPlo[i] = float(bp[i] & 0xFFFF)
    vm.PChi, vm.PClo = _split32(0, K, "cpu")
    pcs = torch.randint(0, 40, (K,), dtype=torch.int64, generator=g)
    for i in range(K):
        vm.PChi[i] = float((int(pcs[i]) >> 16) & 0xFFFF); vm.PClo[i] = float(pcs[i] & 0xFFFF)
    cam = RecCAM(K, "cpu")
    vm.mem = cam
    op, imm_hi, imm_lo, _ = vm._fetch()
    cam.log = []
    vm._candidates(imm_hi, imm_lo)
    n_reads = len(cam.log)
    bp4 = (bp + 4) & 0xFFFFFFFF
    expect = [sp, ax, bp, bp4]
    ok = n_reads == 4
    detail = {"reads_issued": n_reads, "expected": 4}
    if ok:
        for i, (ghi, glo) in enumerate(cam.log):
            want = expect[i]
            wh = ((want >> 16) & 0xFFFF).to(torch.float64)
            wl = (want & 0xFFFF).to(torch.float64)
            if not (torch.equal(ghi.to(torch.float64), wh) and
                    torch.equal(glo.to(torch.float64), wl)):
                ok = False
                detail["addr_mismatch"] = {"read_index": i}
                break
    detail["ok"] = ok
    if not ok:
        fail("f2a", f"limb read order probe: {detail}")
    record("f2a_read_order_limb", detail)
    return ok


def _limb_states(K, seed):
    from examples.clever_minflop_fp32_runtime import FP
    g = torch.Generator().manual_seed(seed)
    bnd = boundary_u32()
    pcs, sps, bps, axs, mem_dicts = [], [], [], [], []
    for i in range(K):
        pcs.append(int(torch.randint(0, 40, (1,), generator=g).item()))
        if i % 2 == 0:
            sps.append(bnd[int(torch.randint(0, len(bnd), (1,), generator=g).item())])
            axs.append(bnd[int(torch.randint(0, len(bnd), (1,), generator=g).item())])
            bps.append(bnd[int(torch.randint(0, len(bnd), (1,), generator=g).item())])
        else:
            sps.append(int(torch.randint(0, 1 << 32, (1,), generator=g).item()))
            axs.append(int(torch.randint(0, 1 << 32, (1,), generator=g).item()))
            bps.append(int(torch.randint(0, 1 << 32, (1,), generator=g).item()))
        d = {sps[i]: (sps[i] * 2654435761) & 0xFFFFFFFF,
             axs[i]: (axs[i] * 40503 + 7) & 0xFFFFFFFF,
             bps[i]: (bps[i] ^ 0xDEADBEEF) & 0xFFFFFFFF,
             (bps[i] + 4) & 0xFFFFFFFF: (bps[i] + 1) & 0xFFFFFFFF,
             (sps[i] + 4) & 0xFFFFFFFF: 0xCAFEBABE}
        mem_dicts.append(d)
    return pcs, sps, bps, axs, mem_dicts


def _pack_mem_limb(mem_dicts, B, device):
    from examples.clever_minflop_fp32_runtime import HalfLimbCAMMemory, FP, _MASK16
    cam = HalfLimbCAMMemory(B, device)
    allk = sorted({a for d in mem_dicts for a in d})
    for a in allk:
        ah = torch.tensor([float((a >> 16) & _MASK16)] * B, dtype=FP, device=device)
        al = torch.tensor([float(a & _MASK16)] * B, dtype=FP, device=device)
        vh = torch.tensor([float((d.get(a, 0) >> 16) & _MASK16) for d in mem_dicts],
                          dtype=FP, device=device)
        vl = torch.tensor([float(d.get(a, 0) & _MASK16) for d in mem_dicts],
                          dtype=FP, device=device)
        act = torch.tensor([1.0 if a in d else 0.0 for d in mem_dicts],
                           dtype=FP, device=device)
        cam.write(ah, al, vh, vl, act)
    return cam


def f2b_whole_step_diff(n_batches=6, K=512):
    """CPU BITWISE whole-step differential: fused verify_batch vs the parent's
    own candidate+commit compose with a LIVE HalfLimbCAMMemory."""
    from examples.clever_minflop_fp32_runtime import Fp32LimbFullISAVM, FP, _MASK32, _MASK16
    from examples.coreutils_minflop_gpu_fused import FusedVerifyCell, _InjectedCAM

    code = _make_ops_code()
    CH = ("pc_hi", "pc_lo", "sp_hi", "sp_lo", "bp_hi", "bp_lo", "ax_hi", "ax_lo",
          "wa_hi", "wa_lo", "wv_hi", "wv_lo", "wact")
    bad = 0
    first = None
    for bi in range(n_batches):
        pcs, sps, bps, axs, mem_dicts = _limb_states(K, seed=300 + bi)

        def halves(vals):
            hi = torch.tensor([float((v >> 16) & _MASK16) for v in vals], dtype=FP)
            lo = torch.tensor([float(v & _MASK16) for v in vals], dtype=FP)
            return hi, lo
        parent = Fp32LimbFullISAVM(code, B=K, device="cpu", mask=_MASK32, mem_init=None)
        parent.PChi, parent.PClo = halves(pcs)
        parent.SPhi, parent.SPlo = halves(sps)
        parent.BPhi, parent.BPlo = halves(bps)
        parent.AXhi, parent.AXlo = halves(axs)
        parent.mem = _pack_mem_limb(mem_dicts, K, "cpu")
        op, imm_hi, imm_lo, in_range = parent._fetch()
        onehot = parent._one_hot(op, parent.NUM_OPS)
        cands = parent._candidates(imm_hi, imm_lo)
        def cmt(name):
            stk = torch.stack([cands[k][name] for k in range(parent.NUM_OPS)], dim=-1)
            return (onehot * stk).sum(-1)
        ref = {n: cmt(n) for n in CH}

        rh, rl = [], []
        for s in range(4):
            vals = [d[[sps[i], axs[i], bps[i], (bps[i] + 4) & 0xFFFFFFFF][s]] for i, d in enumerate(mem_dicts)]
            rh.append(halves(vals)[0]); rl.append(halves(vals)[1])
        fused = FusedVerifyCell(code, K, "cpu", rh, rl)
        fused.PChi, fused.PClo = halves(pcs)
        fused.SPhi, fused.SPlo = halves(sps)
        fused.BPhi, fused.BPlo = halves(bps)
        fused.AXhi, fused.AXlo = halves(axs)
        got = fused.verify_batch()
        for n in CH:
            if not torch.equal(got[n], ref[n]):
                d = (got[n] != ref[n]).nonzero()
                bad += int(d.numel())
                if first is None:
                    i = int(d[0].item())
                    first = {"batch": bi, "lane": i, "op": isa.NAMES.get(pcs[i], pcs[i]),
                             "field": n, "fused": float(got[n][i]), "parent": float(ref[n][i])}
    ok = bad == 0
    detail = {"batches": n_batches, "lanes": n_batches * K, "mismatches": bad,
              "first_witness": first}
    if not ok:
        fail("f2b", f"limb whole-step differential: {first}")
    record("f2b_whole_step_limb", detail)
    return ok


def f2c_gpu_numerics(device):
    """GPU numerics of the fp32-limb fused cell: silu/pow libdevice axioms
    (the G6 boundary, machine-checked on CUDA for the first time), the §593
    byte gate all 65,536 pairs, and whole-batch GPU-vs-CPU bitwise."""
    from examples.clever_minflop_fp32_runtime import Fp32LimbFullISAVM, FP, _MASK32, _MASK16
    from examples.clever_fp32_fullops import swiglu_mul593
    from examples.coreutils_minflop_gpu_fused import FusedVerifyCell
    import torch.nn.functional as F

    dev = torch.device(device)
    out = {}
    S = 4096.0
    a = torch.arange(0, 256, dtype=FP, device=dev)
    pos = F.silu(S * a)
    neg = F.silu(-S * a)
    out["silu_pos_4096a_exact_gpu"] = bool(torch.equal(pos.cpu(), (S * a).cpu()))
    neg_bits = neg.cpu().view(torch.int32)
    out["silu_neg_4096a_zero_gpu"] = bool(((neg_bits == 0) |
                                           (neg_bits == -2147483648)).all().item())
    # the §593 byte gate, all 65,536 byte pairs, GPU vs CPU vs exact int
    aa = torch.arange(0, 256, dtype=FP, device=dev).repeat_interleave(256)
    bb = torch.arange(0, 256, dtype=FP, device=dev).repeat(256)
    gate_gpu = swiglu_mul593(aa, bb)
    gate_cpu = swiglu_mul593(aa.cpu(), bb.cpu())
    exact = (aa.cpu().to(torch.int64) * bb.cpu().to(torch.int64)).to(FP)
    out["byte_gate_65536_gpu_vs_cpu_bitwise"] = bool(torch.equal(gate_gpu.cpu(), gate_cpu))
    out["byte_gate_65536_gpu_vs_exact"] = bool(torch.equal(gate_gpu.cpu(), exact))
    # pow2 halves for k in [0,64) through the parent's own helper
    code = _make_ops_code()
    parent_gpu = Fp32LimbFullISAVM(code, B=8, device=dev, mask=_MASK32, mem_init=None)
    parent_cpu = Fp32LimbFullISAVM(code, B=8, device="cpu", mask=_MASK32, mem_init=None)
    ks = torch.arange(0, 64, dtype=FP)
    gh, gl = parent_gpu._pow2_halves(ks.to(dev))
    ch, cl = parent_cpu._pow2_halves(ks)
    pow_ok = torch.equal(gh.cpu(), ch) and torch.equal(gl.cpu(), cl)
    pow_exact = all((int(ch[k]) * 65536 + int(cl[k])) == ((1 << int(k)) if k <= 31 else 0)
                    for k in range(64))
    out["pow2_halves_gpu_vs_cpu_bitwise"] = bool(pow_ok)
    out["pow2_halves_exact"] = bool(pow_exact)

    # whole-batch GPU vs CPU bitwise
    CH = ("pc_hi", "pc_lo", "sp_hi", "sp_lo", "bp_hi", "bp_lo", "ax_hi", "ax_lo",
          "wa_hi", "wa_lo", "wv_hi", "wv_lo", "wact")
    bad = 0
    first = None
    for bi in range(4):
        K = 512
        pcs, sps, bps, axs, mem_dicts = _limb_states(K, seed=400 + bi)

        def halves(vals, to_dev=False):
            hi = torch.tensor([float((v >> 16) & _MASK16) for v in vals], dtype=FP)
            lo = torch.tensor([float(v & _MASK16) for v in vals], dtype=FP)
            if to_dev:
                return hi.to(dev), lo.to(dev)
            return hi, lo
        rh = []; rl = []
        for s in range(4):
            vals = [d[[sps[i], axs[i], bps[i], (bps[i] + 4) & 0xFFFFFFFF][s]]
                    for i, d in enumerate(mem_dicts)]
            h, l = halves(vals); rh.append(h); rl.append(l)
        cpu_cell = FusedVerifyCell(code, K, "cpu", rh, rl)
        cpu_cell.PChi, cpu_cell.PClo = halves(pcs)
        cpu_cell.SPhi, cpu_cell.SPlo = halves(sps)
        cpu_cell.BPhi, cpu_cell.BPlo = halves(bps)
        cpu_cell.AXhi, cpu_cell.AXlo = halves(axs)
        g = cpu_cell.verify_batch()
        gpu_cell = FusedVerifyCell(code, K, device, [t.to(dev) for t in rh],
                                   [t.to(dev) for t in rl])
        gpu_cell.PChi, gpu_cell.PClo = halves(pcs, True)
        gpu_cell.SPhi, gpu_cell.SPlo = halves(sps, True)
        gpu_cell.BPhi, gpu_cell.BPlo = halves(bps, True)
        gpu_cell.AXhi, gpu_cell.AXlo = halves(axs, True)
        h = gpu_cell.verify_batch()
        for n in CH:
            if not torch.equal(h[n].cpu(), g[n]):
                d = (h[n].cpu() != g[n]).nonzero()
                bad += int(d.numel())
                if first is None:
                    i = int(d[0].item())
                    first = {"batch": bi, "lane": i, "op": isa.NAMES.get(pcs[i], pcs[i]),
                             "field": n, "gpu": float(h[n][i]), "cpu": float(g[n][i])}
    out["verify_batch_gpu_vs_cpu"] = {"batches": 4, "lanes": 2048, "mismatches": bad,
                                      "first_witness": first}
    ok = (out["silu_pos_4096a_exact_gpu"] and out["silu_neg_4096a_zero_gpu"]
          and out["byte_gate_65536_gpu_vs_cpu_bitwise"]
          and out["byte_gate_65536_gpu_vs_exact"] and pow_ok and pow_exact
          and bad == 0)
    if not ok:
        fail("f2c", f"limb GPU numerics: {json.dumps(out, default=str)[:600]}")
    record("f2c_gpu_numerics_limb", out)
    return ok


def f2d_end_to_end(device, quick=False):
    import examples.coreutils_minflop_gpu_fused as MF
    out = {}
    utils = ["echo"] if quick else ["echo", "wc", "seq"]
    for key in utils:
        r = MF.run_one(key, K=512, device=device, max_steps=2000000,
                       do_cpu=(key == "echo"), graphed=True, cross_check=True)
        g = r["gpu"]
        out[key] = {
            "overall_ok": r["overall_ok"], "all_matched": g["all_matched"],
            "register_linf": g["register_linf"], "write_linf": g["write_linf"],
            "n_steps": g["n_steps"], "n_verified_steps": g["n_verified_steps"],
            "gate_gpu_eq_gcc": r["gate_gpu_eq_gcc"],
            "gate_gpu_eq_cpu": r["gate_gpu_eq_cpu"],
            "gate_graph_eq_perbatch": r["gate_graph_eq_perbatch"],
            "genuine_cell": r["genuine_cell"],
        }
        if not r["overall_ok"]:
            fail("f2d", f"limb end-to-end {key}: {out[key]} first={g.get('first_mismatch')}")
    record("f2d_end_to_end_limb", out)
    return all(v["overall_ok"] for v in out.values())


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--full", action="store_true",
                    help="full 2^32-1 divisor epsilon_r sweep on GPU")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                   "results", "proof_fused_cells.json"))
    a = ap.parse_args()
    t0 = time.time()

    f0_composition_map()
    ok = True
    ok &= f1a_read_order()
    ok &= f1b_producer_differentials(n_rand=(1 << 14) if a.quick else (1 << 18))
    ok &= f1c_whole_step_diff(n_batches=2 if a.quick else 6)
    ok &= f2a_read_order()
    ok &= f2b_whole_step_diff(n_batches=2 if a.quick else 6)
    if a.device.startswith("cuda"):
        ok &= f1d_gpu_numerics(a.device, full=a.full, quick=a.quick)
        ok &= f2c_gpu_numerics(a.device)
        ok &= f1e_end_to_end(a.device, quick=a.quick)
        ok &= f2d_end_to_end(a.device, quick=a.quick)
    else:
        print("(GPU sections skipped: --device cpu)")

    summary = {"all_ok": bool(ok), "failures": _failures,
               "wall_s": round(time.time() - t0, 1), "device": a.device}
    record("summary", summary)
    os.makedirs(os.path.dirname(a.json), exist_ok=True)
    with open(a.json, "w") as f:
        json.dump(RESULTS, f, indent=1, default=str)
    print(f"\nwrote {a.json}  ({summary['wall_s']}s)", flush=True)
    print(f"SUMMARY all_ok={ok} failures={len(_failures)}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
