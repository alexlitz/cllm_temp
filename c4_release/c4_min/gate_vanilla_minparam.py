"""Gates for the vanilla min-param Qwen2 carrier (c4_min.vanilla_minparam).

All run-measured:
  1. FORWARD GUARD — wrap Qwen2Model.forward and assert the literal AR loop
     never passes inputs_embeds and never a non-trivial attention_mask.
  2. PROGRAM BATTERY — byte-exact per-step vs the engine's 32-bit reference
     (PC/AX/SP/BP/STK + MEM row).
  3. MACHINE LOCKSTEP — run the SHIPPED runtime machines step-by-step on the
     same instruction lists and compare PC/AX/SP/BP per step with the carrier's
     decoded frames:  fp64 = Fp64WholeFullISAVM (llmvm-fp64 package),
     fp32 = Fp32LimbFullISAVM (llmvm-fp32 package, half-limb registers).
     (The machines have no STK register / MEM row; gate 2 covers those.)

    PYTHONHASHSEED=0 python -m c4_min.gate_vanilla_minparam [names...]
    env: VMP_DEVICE=cuda:0   VMP_MACHINES=fp64,fp32
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("PYTHONHASHSEED", "0")
import torch  # noqa: E402

from . import isa  # noqa: E402
from . import vanilla_minparam as M  # noqa: E402
from .nibble_pure_forward_complete import SP_INIT as ENGINE_SP  # noqa: E402

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_FP64_PKG = os.path.join(_ROOT, "hf_release", "c4-vm-minflop")
# the fp32 package lives on branch release/llmvm-fp32 (worktree pkg-fp32)
_FP32_PKG = os.environ.get(
    "VMP_FP32_PKG",
    os.path.abspath(os.path.join(_ROOT, "..", "pkg-fp32", "hf_release",
                                 "c4-vm-minflop-fp32")))
M32 = 0xFFFFFFFF


def battery():
    P = isa.assemble
    return {
        "imm": P([("IMM", 5), ("IMM", 7), ("IMM", 0x12345678), ("HALT", 0)]),
        "imm_halt": P([("IMM", 42), ("HALT", 0)]),
        "psh_add": P([("IMM", 5), ("PSH", 0), ("IMM", 7), ("ADD", 0), ("HALT", 0)]),
        "add32": P([("IMM", 0x7FFFFFFF), ("PSH", 0), ("IMM", 1), ("ADD", 0), ("HALT", 0)]),
        "sub32": P([("IMM", 3), ("PSH", 0), ("IMM", 10), ("SUB", 0), ("HALT", 0)]),
        "jmp": P([("IMM", 1), ("JMP", 3), ("IMM", 0), ("HALT", 0), ("IMM", 9), ("HALT", 0)]),
        "bz_taken": P([("IMM", 0), ("BZ", 3), ("IMM", 0), ("HALT", 0), ("IMM", 9), ("HALT", 0)]),
        "bz_not": P([("IMM", 5), ("BZ", 4), ("IMM", 6), ("HALT", 0), ("IMM", 9), ("HALT", 0)]),
        "si_li": P([("IMM", 0x30), ("PSH", 0), ("IMM", 0x41), ("SI", 0),
                    ("IMM", 0x30), ("LI", 0), ("HALT", 0)]),
        "func": P([("JSR", 4), ("HALT", 0), ("IMM", 77), ("HALT", 0), ("ENT", 0), ("LEV", 0)]),
        "eq": P([("IMM", 5), ("PSH", 0), ("IMM", 5), ("EQ", 0), ("HALT", 0)]),
        "ne": P([("IMM", 5), ("PSH", 0), ("IMM", 6), ("NE", 0), ("HALT", 0)]),
        "lt": P([("IMM", 3), ("PSH", 0), ("IMM", 10), ("LT", 0), ("HALT", 0)]),
        "gt": P([("IMM", 10), ("PSH", 0), ("IMM", 3), ("GT", 0), ("HALT", 0)]),
        "le": P([("IMM", 3), ("PSH", 0), ("IMM", 3), ("LE", 0), ("HALT", 0)]),
        "ge_neg": P([("IMM", 0xFFFFFFF6), ("PSH", 0), ("IMM", 3), ("GE", 0), ("HALT", 0)]),
        "lt_f": P([("IMM", 10), ("PSH", 0), ("IMM", 3), ("LT", 0), ("HALT", 0)]),
        # full-ISA additions (v3): locals via ENT/LEA, MUL, DIV, MOD
        "ent_lea": P([("JSR", 2), ("HALT", 0), ("ENT", 1), ("LEA", -1), ("PSH", 0),
                      ("IMM", 990), ("SI", 0), ("LEA", -1), ("LI", 0), ("LEV", 0)]),
        "mul": P([("IMM", 12345), ("PSH", 0), ("IMM", 6789), ("MUL", 0), ("HALT", 0)]),
        "div": P([("IMM", 1162), ("PSH", 0), ("IMM", 37), ("DIV", 0), ("HALT", 0)]),
        "mod": P([("IMM", 390), ("PSH", 0), ("IMM", 19), ("MOD", 0), ("HALT", 0)]),
    }


# ------------------------------------------------------------------ gate 1
def forward_guard(vm) -> None:
    from transformers.models.qwen2 import modeling_qwen2 as MQ
    orig = MQ.Qwen2Model.forward
    bad = []

    def spy(self, *a, **k):
        if k.get("inputs_embeds") is not None:
            bad.append("inputs_embeds")
        am = k.get("attention_mask")
        if am is not None and bool((am != 1).any()):
            bad.append("attention_mask")
        return orig(self, *a, **k)

    MQ.Qwen2Model.forward = spy
    try:
        code = isa.assemble([("IMM", 5), ("HALT", 0)])
        ok, n, _bad, info = M.check_program(vm, code, max_steps=8)
    finally:
        MQ.Qwen2Model.forward = orig
    assert not bad, f"forward guard tripped: {bad}"
    assert ok, "guard-run program itself failed"
    print(f"  forward-guard: PASS (no inputs_embeds, no custom mask; "
          f"imm_halt {n}/{info['ref']} under the spy)", flush=True)


# ------------------------------------------------------------------ gate 3
def _pkg(path):
    if path not in sys.path:
        sys.path.insert(0, path)


def machine_trace_fp64(code, max_steps=64):
    _pkg(_FP64_PKG)
    from c4vm_minflop.fp64_whole import Fp64WholeFullISAVM
    from c4vm_minflop.api import _install_compiler_abi
    z = lambda v: torch.full((1,), float(v), dtype=torch.float64)  # noqa: E731
    vm = Fp64WholeFullISAVM(list(code), B=1, device="cpu", mask=M32, files={},
                            stdin_bytes=b"", mem_init={}, neural_stdin=True)
    _install_compiler_abi(vm)
    vm.PC = z(0); vm.SP = z(ENGINE_SP); vm.BP = z(ENGINE_SP); vm.AX = z(0)
    rd = lambda t: int(t[0].round().item()) & M32  # noqa: E731
    trace, steps = [], 0
    while steps < max_steps and not bool(vm.halted[0]):
        vm.io._cur_sp = rd(vm.SP)
        vm.step()
        trace.append((rd(vm.PC), rd(vm.AX), rd(vm.SP), rd(vm.BP)))
        steps += 1
    return trace


def machine_trace_fp32(code, max_steps=64):
    _pkg(_FP32_PKG)
    from c4vm_minflop_fp32.fp32_limb import Fp32LimbFullISAVM
    from c4vm_minflop_fp32.api import _install_compiler_abi, _halves
    vm = Fp32LimbFullISAVM(list(code), B=1, device="cpu", mask=M32, files={},
                           stdin_bytes=b"", mem_init={}, neural_stdin=True)
    _install_compiler_abi(vm)
    vm.PChi, vm.PClo = _halves(0, vm)
    vm.SPhi, vm.SPlo = _halves(ENGINE_SP, vm)
    vm.BPhi, vm.BPlo = _halves(ENGINE_SP, vm)
    vm.AXhi, vm.AXlo = _halves(0, vm)

    def join(hi, lo):
        return (int(lo[0].round().item()) | (int(hi[0].round().item()) << 16)) & M32

    trace, steps = [], 0
    while steps < max_steps and not bool(vm.halted[0]):
        vm.io._cur_sp = join(vm.SPhi, vm.SPlo)
        vm.step()
        trace.append((join(vm.PChi, vm.PClo), join(vm.AXhi, vm.AXlo),
                      join(vm.SPhi, vm.SPlo), join(vm.BPhi, vm.BPlo)))
        steps += 1
    return trace


MACHINES = {"fp64": machine_trace_fp64, "fp32": machine_trace_fp32}


def lockstep(frames, trace):
    """Compare decoded carrier frames with a machine trace (PC/AX/SP/BP)."""
    n_ok, bad = 0, None
    for k, fr in enumerate(frames[:len(trace)]):
        got = M.decode_frame_ids(fr)
        g = (got["PC"], got["AX"], got["SP"], got["BP"])
        if g != trace[k]:
            bad = dict(step=k, got=g, machine=trace[k])
            break
        n_ok += 1
    return (bad is None and n_ok == len(trace)), n_ok, bad


def main(only=None):
    dev = os.environ.get("VMP_DEVICE") or None
    machines = [m for m in os.environ.get("VMP_MACHINES", "fp64,fp32").split(",") if m]
    vm = M.build(device=dev)
    print("gate 1 — forward guard", flush=True)
    forward_guard(vm)
    print(f"gate 2+3 — battery vs 32-bit ref; lockstep vs {machines}", flush=True)
    progs = battery()
    if only:
        progs = {k: v for k, v in progs.items() if k in only}
    tally = {"ref": 0, **{m: 0 for m in machines}}
    for name, code in progs.items():
        ok, n_ok, bad, info = M.check_program(vm, code, max_steps=48)
        frames, _ids, _n, _h = M.run_program(vm, code, max_steps=48)
        tally["ref"] += ok
        line = f"  {name:9s} ref {'PASS' if ok else 'FAIL'} {n_ok}/{info['ref']}"
        notes = []
        if bad:
            notes.append(f"    ref first-bad step {bad['step']}: got {bad['got']} want {bad['want']}")
        for m in machines:
            tr = MACHINES[m](code, max_steps=48)
            m_ok, m_n, m_bad = lockstep(frames, tr)
            tally[m] += m_ok
            line += f" | {m} {'PASS' if m_ok else 'FAIL'} {m_n}/{len(tr)}"
            if m_bad:
                notes.append(f"    {m} first-bad step {m_bad['step']}: got {m_bad['got']} machine {m_bad['machine']}")
        print(line, flush=True)
        for n in notes:
            print(n, flush=True)
    print("verify: " + "; ".join(f"{k} {v}/{len(progs)}" for k, v in tally.items()), flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    sys.argv = sys.argv[:1]
    main(args or None)
