# collect.py — build the SAE corpora.
#
#   MACHINE A (main dive): the composed min-flop layer machine
#     (minflop_machine.MinFlopLayerMachine) over controlled (op, a, b, imm)
#     token distributions + a real-VM mixed-run stratum.  Sites: x0 (resid
#     pre), xa (resid post-attn), h (MLP hidden out), x1 (resid post-MLP).
#     Ground truth: per-unit series = hidden columns (MLP units), attn lane
#     columns, down-projection contribution series, layer-2 node series.
#
#   MACHINE B (cross-check): per-step state vectors + per-op AX-candidate
#     unit series recorded from REAL runs of Fp64WholeFullISAVM and
#     Fp32LimbFullISAVM (the two deployed runtimes), 64-d state each.
#
# Output: /dev/shm/sae_corpus.pt  (fp32 activation matrices + fp64 unit series)
from __future__ import annotations

import os
import sys

import numpy as np
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from analysis.interp_sae.minflop_machine import (D, D_MODEL, OPS, OP_IDX,
                                                 MinFlopLayerMachine)

OUT = "/dev/shm/sae_corpus.pt"


# ------------------------------------------------------------------ #
# MACHINE A
# ------------------------------------------------------------------ #
def sample_tokens(n: int, rng: np.random.Generator, vm_mixed=None):
    """Stratified (op, a, b, imm) token sampler — the 'controlled executions'."""
    ops = np.array([OP_IDX[o] for o in OPS])
    op = np.zeros(n, dtype=np.int64)
    a = np.zeros(n, dtype=np.int64)
    b = np.ones(n, dtype=np.int64)
    imm = np.zeros(n, dtype=np.int64)
    i = 0

    def take(k):
        nonlocal i
        j = min(i + k, n)
        sl = slice(i, j)
        m = j - i
        i = j
        return sl, m

    k = int(n * 0.35); sl, m = take(k)          # uniform ops x uniform operands
    op[sl] = rng.choice(ops, m)
    a[sl] = rng.integers(0, 1 << 32, m, dtype=np.int64)
    b[sl] = rng.integers(1, 1 << 32, m, dtype=np.int64)
    imm[sl] = rng.integers(0, 32, m, dtype=np.int64)

    k = int(n * 0.15); sl, m = take(k)          # small operands (bytes)
    op[sl] = rng.choice(ops, m)
    a[sl] = rng.integers(0, 256, m, dtype=np.int64)
    b[sl] = rng.integers(1, 256, m, dtype=np.int64)
    imm[sl] = rng.integers(0, 8, m, dtype=np.int64)

    k = int(n * 0.08); sl, m = take(k)          # equal operands (zd/EQ fires)
    op[sl] = rng.choice([OP_IDX["EQ"], OP_IDX["LT"], OP_IDX["SUB"], OP_IDX["XOR"]], m)
    a[sl] = rng.integers(0, 1 << 32, m, dtype=np.int64)
    b[sl] = a[sl]

    k = int(n * 0.10); sl, m = take(k)          # pow2 / tiny divisors
    op[sl] = rng.choice([OP_IDX["DIV"], OP_IDX["MOD"], OP_IDX["SHL"], OP_IDX["SHR"]], m)
    a[sl] = rng.integers(0, 1 << 32, m, dtype=np.int64)
    b[sl] = 1 << rng.integers(0, 32, m, dtype=np.int64)
    imm[sl] = b[sl] % 32

    k = int(n * 0.10); sl, m = take(k)          # exact-division correlated
    op[sl] = rng.choice([OP_IDX["DIV"], OP_IDX["MOD"], OP_IDX["MUL"]], m)
    b[sl] = rng.integers(1, 1 << 16, m, dtype=np.int64)
    q = rng.integers(0, 1 << 16, m, dtype=np.int64)
    a[sl] = q * b[sl]
    imm[sl] = rng.integers(0, 32, m, dtype=np.int64)

    k = int(n * 0.07); sl, m = take(k)          # LARGE divisors -> tiny recip
    op[sl] = rng.choice([OP_IDX["DIV"], OP_IDX["MOD"]], m)
    a[sl] = rng.integers(0, 1 << 32, m, dtype=np.int64)
    b[sl] = rng.integers(1 << 30, 1 << 32, m, dtype=np.int64)

    while i < n:                                # remainder: uniform fill
        sl, m = take(n - i)
        op[sl] = rng.choice(ops, m)
        a[sl] = rng.integers(0, 1 << 32, m, dtype=np.int64)
        b[sl] = rng.integers(1, 1 << 32, m, dtype=np.int64)
        imm[sl] = rng.integers(0, 32, m, dtype=np.int64)

    # optional real-VM mixed-run stratum: replay recorded ALU steps whose ISA op
    # maps into our 12-op slice (ADD/MUL/DIV/MOD/AND/OR/XOR/SHL/SHR/EQ/LT).
    if vm_mixed is not None and len(vm_mixed[0]):
        from c4_min import isa
        isa_map = {getattr(isa, o): OP_IDX[o] for o in OP_IDX if hasattr(isa, o)}
        mop = np.array([isa_map.get(int(o), -1) for o in vm_mixed[0]])
        keep = np.nonzero(mop >= 0)[0]
        if len(keep):
            m = min(len(keep), n // 5)
            idx = rng.choice(keep, m, replace=False)
            op[:m] = mop[idx]
            a[:m] = vm_mixed[1][idx]
            b[:m] = np.clip(vm_mixed[2][idx], 1, None)
            imm[:m] = vm_mixed[3][idx]
    return (torch.from_numpy(op), torch.from_numpy(a),
            torch.from_numpy(b), torch.from_numpy(imm))


def collect_machine_A(n_train=60000, n_eval=15000, seed=0, vm_mixed=None):
    m = MinFlopLayerMachine()
    rng = np.random.default_rng(seed)
    tr = sample_tokens(n_train, rng, vm_mixed)
    ev = sample_tokens(n_eval, rng, None)
    out = {}
    for split, (op, a, b, imm) in (("train", tr), ("eval", ev)):
        f = m(op, a, b, imm)
        out[split] = dict(
            x0=f["x0"].float(), xa=f["xa"].float(), h=f["h"].float(),
            x1=f["x1"].float(), op=op,
            # ---- ground-truth unit series (fp64 kept for magnitude honesty) ----
            unit_h={nm: f["h"][:, j] for j, nm in enumerate(m.unit_names)},
            unit_attn={f"sink_w{j}": f["attn"][:, D["sink"] + j] for j in range(8)}
            | {"sinkval_1/b": f["attn"][:, D["sinkval"]],
               "qf_a_times_recip": f["attn"][:, D["qf"]]},
            unit_contrib={f"contrib_{nm}_dim{dim}":
                          (f["h"][:, i] * w) for i, dim, w in m.down_spec
                          for nm in [m.unit_names[i]]},
            unit_l2={"carry_out": f["l2"]["carry_out"],
                     "q0_magic_floor": f["l2"]["q0"],
                     "sign_read": f["l2"]["sign"]},
            out_true=f["out"], a=a, b=b, imm=imm,
        )
    out["unit_names_mlp"] = m.unit_names
    return out


# ------------------------------------------------------------------ #
# MACHINE B — real VM step traces (fp64 whole + fp32 limb)
# ------------------------------------------------------------------ #
def record_vm_trace_fp64(max_steps=20000):
    """Run the deployed 39-op syscall program on Fp64WholeFullISAVM and record
    per step: op, imm, AX, SP, PC, stack-top (the operands the ALU sees)."""
    from examples.clever_fp64_whole_runtime import Fp64WholeFullISAVM
    from examples.clever_vm_fullisa import (_build_syscall_data,
                                            _build_syscall_program_items,
                                            LibSubroutineLinker)
    from c4_min import isa
    items = _build_syscall_program_items()
    data = _build_syscall_data()
    vm = Fp64WholeFullISAVM(LibSubroutineLinker.link(items), B=1, device="cpu",
                            files={"greet.txt": b"HELWO-from-file"},
                            stdin_bytes=b"HELLO", mem_init=data, neural_stdin=True)
    by_name = dict(isa.BY_NAME)
    nops = isa.NUM_OPS
    rec = dict(op=[], imm=[], ax=[], sp=[], pc=[], stk=[], cand=[])
    steps = 0
    while steps < max_steps and not bool(vm.halted[0]):
        op_f, imm_f, inr = vm.code.fetch(vm.PC)
        if bool(inr[0] > 0.5):
            op_i, imm = int(op_f[0].round().item()), int(imm_f[0].round().item())
        else:
            op_i, imm = 39, 0
        ax = int(vm.AX[0].round().item())
        sp = int(vm.SP[0].round().item())
        stk = int(vm.mem.read(vm.SP)[0].round().item()) & 0xFFFFFFFF
        # per-op candidate AX values = the designed unit outputs for this step
        cand_ax = {}
        try:
            from examples.clever_vm_runtime import one_hot_opcode
            op_f = torch.tensor([float(op_i)], dtype=torch.float64)
            imm_f = torch.tensor([float(imm & 0xFFFFFFFF)], dtype=torch.float64)
            (nPC, nSP, nBP, nAX, wADDR, wVAL, wACT) = vm._step_candidates(op_f, imm_f)
            cand_ax = {k: float(nAX[k][0]) for k in nAX}
        except Exception:
            pass
        rec["op"].append(op_i); rec["imm"].append(imm & 0xFF)
        rec["ax"].append(ax & 0xFFFFFFFF); rec["sp"].append(sp & 0xFFFF)
        rec["pc"].append(int(vm.PC[0].round().item()) & 0xFFFF); rec["stk"].append(stk)
        rec["cand"].append(cand_ax)
        vm.step(); steps += 1
    return rec, steps, nops


def machine_B_state(rec, nops):
    """64-d step-state vector: op one-hot + imm/256 + AX/2^32 + SP/2^16 +
    PC/2^16 + stack-top/2^32 (+ zero pad).  Units: per-op AX candidate series."""
    n = len(rec["op"])
    x = torch.zeros(n, D_MODEL, dtype=torch.float64)
    x[torch.arange(n), torch.tensor(rec["op"], dtype=torch.long)] = 1.0
    x[:, 40] = torch.tensor(rec["imm"]) / 256.0
    x[:, 41] = torch.tensor(rec["ax"]) / 2 ** 32
    x[:, 42] = torch.tensor(rec["sp"]) / 2 ** 16
    x[:, 43] = torch.tensor(rec["pc"]) / 2 ** 16
    x[:, 44] = torch.tensor(rec["stk"]) / 2 ** 32
    units = {}
    keys = sorted({k for c in rec["cand"] for k in c})
    from c4_min import isa
    name_of = {v: k for k, v in isa.BY_NAME.items()}
    for k in keys:
        series = torch.tensor([c.get(k, 0.0) for c in rec["cand"]])
        units[f"cand_{name_of.get(k, k)}"] = series / 2 ** 32
    return x, units


def record_vm_trace_fp32_limb(max_steps=20000):
    """Same recording on the DEPLOYED fp32-limb runtime (Fp32LimbFullISAVM):
    per-step op/imm/AX/SP/PC/stack-top + per-op AX candidate series."""
    from examples.clever_minflop_fp32_runtime import (Fp32LimbFullISAVM,
            _join32_int)
    from examples.clever_vm_fullisa import (_build_syscall_data,
                                            _build_syscall_program_items,
                                            LibSubroutineLinker)
    from c4_min import isa
    vm = Fp32LimbFullISAVM(LibSubroutineLinker.link(_build_syscall_program_items()),
                            B=1, device="cpu",
                            files={"greet.txt": b"HELWO-from-file"},
                            stdin_bytes=b"HELLO",
                            mem_init=_build_syscall_data(), neural_stdin=True)
    rec = dict(op=[], imm=[], ax=[], sp=[], pc=[], stk=[], cand=[])
    steps = 0
    while steps < max_steps and not bool(vm.halted[0]):
        op_f, imm_hi, imm_lo, inr = vm._fetch()
        op_i = int(op_f[0].round().item())
        imm = int((int(imm_hi[0].round().item()) << 16) | (int(imm_lo[0].round().item()) & 0xFFFF))
        ax = _join32_int(vm.AXhi, vm.AXlo) & 0xFFFFFFFF
        sp = _join32_int(vm.SPhi, vm.SPlo) & 0xFFFF
        pc = _join32_int(vm.PChi, vm.PClo) & 0xFFFF
        stk_hi, stk_lo = vm.mem.read(vm.SPhi, vm.SPlo)
        stk = _join32_int(stk_hi, stk_lo) & 0xFFFFFFFF
        cand_ax = {}
        try:
            cands = vm._candidates(imm_hi, imm_lo)
            cand_ax = {k: float(cands[k]["ax_hi"][0] * 65536.0 + cands[k]["ax_lo"][0])
                       for k in range(vm.NUM_OPS)}
        except Exception:
            pass
        rec["op"].append(op_i); rec["imm"].append(imm & 0xFF)
        rec["ax"].append(ax); rec["sp"].append(sp); rec["pc"].append(pc)
        rec["stk"].append(stk); rec["cand"].append(cand_ax)
        vm.step(); steps += 1
    return rec, steps, isa.NUM_OPS


def main():
    print("machine B: recording real fp64 whole-VM trace ...")
    rec, steps, nops = record_vm_trace_fp64()
    print(f"  {steps} steps, {len(rec['op'])} recorded, nops={nops}")
    vm_mixed = (np.array(rec["op"]), np.array(rec["ax"], dtype=np.int64),
                np.array(rec["stk"], dtype=np.int64).clip(min=1) | 1,
                np.array(rec["imm"], dtype=np.int64) % 32)
    xb, units_b = machine_B_state(rec, nops)

    print("machine B2: recording real fp32-limb VM trace ...")
    rec2, steps2, nops2 = record_vm_trace_fp32_limb()
    print(f"  {steps2} steps recorded")
    xb2, units_b2 = machine_B_state(rec2, nops2)

    print("machine A: collecting composed-machine corpus (60k/15k) ...")
    corpus = collect_machine_A(vm_mixed=vm_mixed)
    corpus["machineB"] = dict(x=xb.float(), units={k: v for k, v in units_b.items()},
                              n_steps=len(rec["op"]))
    corpus["machineB_fp32limb"] = dict(x=xb2.float(),
                                       units={k: v for k, v in units_b2.items()},
                                       n_steps=len(rec2["op"]))
    torch.save(corpus, OUT)
    h = corpus["train"]["h"]
    print(f"  h shape {tuple(h.shape)}; sites: x0/xa/h/x1 "
          f"{tuple(corpus['train']['x1'].shape)}")
    print(f"  machine B units: {len(units_b)}")
    # quick sanity: exactness on train split
    import analysis.interp_sae.minflop_machine as MM
    m = MinFlopLayerMachine()
    a = corpus["train"]["a"]; b = corpus["train"]["b"]; imm = corpus["train"]["imm"]
    sa = torch.where(a >= 2 ** 31, a - 2 ** 32, a); sb = torch.where(b >= 2 ** 31, b - 2 ** 32, b)
    refs = {"ADD": (a + b) & 0xFFFFFFFF, "SUB": (a - b) & 0xFFFFFFFF,
            "MUL": (a * b) & 0xFFFFFFFF, "DIV": a // b, "MOD": a % b,
            "AND": a & b, "OR": a | b, "XOR": a ^ b,
            "SHL": (a << imm) & 0xFFFFFFFF,
            "SHR": torch.where(sa < 0, (sa >> imm) + 2 ** 32, a >> imm),
            "EQ": (a == b).long(), "LT": (sa < sb).long()}
    op = corpus["train"]["op"]
    got = corpus["train"]["out_true"].round().to(torch.int64)
    linf = 0
    for o, nm in enumerate(OPS):
        sel = op == o
        linf = max(linf, int((got[sel] - refs[nm][sel]).abs().max()))
    print(f"  exactness L-inf over all 12 ops on train split: {linf}")
    print(f"saved -> {OUT}  ({os.path.getsize(OUT)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
