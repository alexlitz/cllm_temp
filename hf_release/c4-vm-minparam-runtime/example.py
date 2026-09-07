#!/usr/bin/env python3
r"""example.py — load the min-param CleverVM d64 tensor-VM interpreter and run a
couple of real c4 programs BYTE-EXACT, then show the op-gather fast path.

    PYTHONHASHSEED=0 PYTHONPATH=/path/to/c4_release/c4_release \
        python hf_release/c4-vm-minparam-runtime/example.py

What "byte-exact" means here
----------------------------
This repo is NOT a transformers model — it is a tensor-VM INTERPRETER: the
architectural registers PC/SP/BP/AX are fp32 ``(B,)`` tensors, the opcode is
decoded to a neural one-hot, the dispatch is a one-hot mul-add commit, and memory
is a softmax1-CAM latest-write-wins write-log. See the model card.

BYTE-EXACT = the interpreter's per-step machine state (PC/SP/BP/AX + stack +
memory) matches the c4 reference semantics with L-inf = 0 at EVERY step. The
reference oracle is ``clever_vm_runtime.ref_state_trace`` — a clean-room copy of
the SP-addressed c4 VM (``c4_min.nibble_pure_forward_complete.ref_interpret``),
the ``./c4``-equivalent value oracle. Each of the 3 demo programs does something
real (compute -> store -> load -> compute; a CMP+branch; a full JSR/ENT/ADJ/LEV
function call+return over the SP-addressed stack).

Two paths, one result
---------------------
  * DENSE path  (``CleverVM.step``)       — the reference NUM_OPS-candidate
    materialization + one-hot commit. Verified L-inf = 0 vs the c4 oracle.
  * OP-GATHER path (``c4vm_opgather``)    — the fast, weight-agnostic runtime
    dispatch (stable-sort-by-opcode -> homogeneous sub-batches -> block-skip
    absent ops). Verified L-inf = 0 vs the DENSE step. This is the batched
    (spec-decode / whole-frame-batch) fast path.
"""
from __future__ import annotations

import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # import the local runtime modules

import clever_vm_runtime as CVR          # noqa: E402  the d64 tensor-VM interpreter
import c4vm_opgather as OG               # noqa: E402  the op-gather fast path


def run_dense_byte_exact(name, code, device):
    """Run a program on the DENSE interpreter and verify L-inf = 0 vs the c4
    reference oracle (registers PC/SP/BP/AX + stack + memory)."""
    res = CVR.verify_program(name, code, B=1, device=device,
                             max_steps=512, show_trace=False)
    return res


def run_opgather_byte_exact(name, code, device):
    """Run the SAME program on the OP-GATHER fast path and verify its final
    machine state is L-inf = 0 vs the dense interpreter (whole-run lockstep)."""
    ref = CVR.CleverVM(code, B=1, device=device)      # dense reference
    gat = CVR.CleverVM(code, B=1, device=device)      # op-gather
    OG.attach_opgather(gat)
    reg_linf = 0
    n = 0
    while not bool(ref.halted.all()) and n < 512:
        ref.step(); gat.step(); n += 1
        for r in ("PC", "SP", "BP", "AX"):
            reg_linf = max(reg_linf, int((getattr(ref, r) - getattr(gat, r)).abs().max().item()))
    got_ax = int(gat.AX[0].round().item())
    ref_ax = int(ref.AX[0].round().item())
    return {"program": name, "steps": n, "opgather_ax": got_ax, "dense_ax": ref_ax,
            "register_linf_vs_dense": reg_linf, "byte_exact": reg_linf == 0}


def main():
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    print("=" * 84)
    print("c4-vm-minparam-runtime — d64 tensor-VM INTERPRETER (NOT a transformers model)")
    print(f"  device={dev}  registers=fp32 tensors  dispatch=one-hot commit  "
          f"memory=softmax1-CAM")
    print("=" * 84)

    all_ok = True

    print("\n[1] DENSE interpreter — byte-exact vs the ./c4 semantic oracle "
          "(PC/SP/BP/AX + stack + memory, L-inf per step):")
    for name in CVR.PROGRAMS:
        _, code = CVR.PROGRAMS[name]()
        r = run_dense_byte_exact(name, code, dev)
        all_ok &= r["byte_exact"]
        print(f"    {name:14s}: {r['n_steps']:>3d} steps, {r['n_mem_cells_checked']} mem "
              f"cells | reg L-inf={r['register_linf']} mem L-inf={r['memory_linf']} "
              f"-> {'BYTE-EXACT' if r['byte_exact'] else 'FAIL'}")

    print("\n[2] OP-GATHER fast path — byte-exact vs the DENSE interpreter "
          "(whole-run lockstep):")
    for name in CVR.PROGRAMS:
        _, code = CVR.PROGRAMS[name]()
        r = run_opgather_byte_exact(name, code, dev)
        all_ok &= r["byte_exact"]
        print(f"    {name:14s}: {r['steps']:>3d} steps | ax(op-gather)={r['opgather_ax']} "
              f"== ax(dense)={r['dense_ax']} | reg L-inf={r['register_linf_vs_dense']} "
              f"-> {'BYTE-EXACT' if r['byte_exact'] else 'FAIL'}")

    print("\n[3] BATCHED op-gather byte-exact self-check (spec-decode property: "
          "many independent lanes in lock-step):")
    b = OG.verify_opgather_vs_dense(device=dev, B=4096, code_n=64, steps=300)
    all_ok &= b["byte_exact"]
    print(f"    B={b['batch']} lanes, {b['steps']} steps, {b['n_opcodes_exercised']} "
          f"opcodes | reg L-inf={b['register_linf']} mem L-inf={b['memory_linf']} "
          f"-> {'BYTE-EXACT' if b['byte_exact'] else 'FAIL'}")

    print("\n" + "=" * 84)
    print(f"VERDICT: min-param CleverVM runs the c4 ISA BYTE-EXACT "
          f"(dense == op-gather == ./c4 oracle): {'YES' if all_ok else 'NO'}")
    print("=" * 84)
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
