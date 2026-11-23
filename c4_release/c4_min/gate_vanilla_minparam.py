"""Gates for the vanilla min-param Qwen2 build (c4_min.vanilla_minparam).

Three gates, all run-measured:
  1. FORWARD GUARD — wrap Qwen2Model.forward and assert the literal AR loop
     never passes inputs_embeds and never passes a non-trivial attention_mask.
  2. PROGRAM SET — the engine's byte-exact per-step gate vs the 32-bit
     reference, over the built-in program battery.
  3. MACHINE LOCKSTEP — run the shipped fp64 runtime machine
     (Fp64WholeFullISAVM, the llmvm-fp64 package) step-by-step on the SAME
     instruction lists and compare PC/AX/SP/BP per step against the vanilla
     build's decoded frames.  (STACK0/MEM rows are gated by gate 2 only —
     the machine's stack top is not exposed as a register.)

    PYTHONHASHSEED=0 python -m c4_min.gate_vanilla_minparam [names...]
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("PYTHONHASHSEED", "0")
import torch  # noqa: E402

from . import isa  # noqa: E402
from .vanilla_minparam import (  # noqa: E402
    AqVM, build, check_program, decode_frame_ids, run_program, _programs)

_FP64_PKG = os.path.join(os.path.dirname(__file__), "..", "..",
                         "hf_release", "c4-vm-minflop")
sys.path.insert(0, os.path.abspath(_FP64_PKG))


# ------------------------------------------------------------------ gate 1
def forward_guard(vm: AqVM) -> None:
    """Assert the AR loop uses input ids only (no inputs_embeds, no mask)."""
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
        ok, n, bad_step, info = check_program(vm, code, max_steps=8)
    finally:
        MQ.Qwen2Model.forward = orig
    assert not bad, f"forward guard tripped: {bad}"
    assert ok, "guard-run program itself failed"
    print(f"  forward-guard: PASS (no inputs_embeds, no custom mask; "
          f"imm_halt {n}/{info['ref']} under the spy)")


# ------------------------------------------------------------------ gate 3
def machine_trace(code, max_steps: int = 64):
    """Per-step (PC, AX, SP, BP) from the shipped fp64 runtime machine."""
    from c4vm_minflop.fp64_whole import Fp64WholeFullISAVM
    from c4vm_minflop.api import _install_compiler_abi
    z = lambda v: torch.full((1,), float(v), dtype=torch.float64)  # noqa: E731
    vm = Fp64WholeFullISAVM(list(code), B=1, device="cpu", mask=0xFFFFFFFF,
                            files={}, stdin_bytes=b"", mem_init={},
                            neural_stdin=True)
    _install_compiler_abi(vm)
    from .nibble_pure_forward_complete import SP_INIT as ENGINE_SP
    vm.PC = z(0); vm.SP = z(ENGINE_SP); vm.BP = z(ENGINE_SP); vm.AX = z(0)
    trace = []
    steps = 0
    while steps < max_steps and not bool(vm.halted[0]):
        vm.io._cur_sp = int(vm.SP[0].round().item())
        vm.step()
        trace.append((int(vm.PC[0].round().item()) & 0xFFFFFFFF,
                      int(vm.AX[0].round().item()) & 0xFFFFFFFF,
                      int(vm.SP[0].round().item()) & 0xFFFFFFFF,
                      int(vm.BP[0].round().item()) & 0xFFFFFFFF))
        steps += 1
    return trace


def check_vs_machine(vm: AqVM, code, max_steps: int = 48):
    """Byte-exact lockstep vs the fp64 runtime machine (PC/AX/SP/BP)."""
    ref = machine_trace(code, max_steps=max_steps)
    frames, _ids, _n, halted = run_program(vm, code, max_steps=max_steps)
    bad = None
    n_ok = 0
    for k, fr in enumerate(frames[:len(ref)]):
        got = decode_frame_ids(fr)
        want = ref[k]
        if (got["PC"], got["AX"], got["SP"], got["BP"]) != want:
            bad = dict(step=k, got=(got["PC"], got["AX"], got["SP"], got["BP"]),
                       machine=want)
            break
        n_ok += 1
    return (bad is None and n_ok == len(ref)), n_ok, bad, len(ref)


def main(only=None):
    vm = build()
    print("gate 1 — forward guard")
    forward_guard(vm)
    print("gate 2+3 — program set (vs 32-bit ref) and machine lockstep")
    progs = _programs()
    if only:
        progs = {k: v for k, v in progs.items() if k in only}
    n_pass = n_mach = 0
    for name, code in progs.items():
        ok, n_ok, bad, info = check_program(vm, code, max_steps=48)
        m_ok, m_n, m_bad, m_len = check_vs_machine(vm, code, max_steps=48)
        n_pass += ok
        n_mach += m_ok
        print(f"  {name:10s} ref {'PASS' if ok else 'FAIL'} "
              f"{n_ok}/{info['ref']} | machine {'PASS' if m_ok else 'FAIL'} "
              f"{m_n}/{m_len}")
        if bad:
            print(f"    ref first-bad step {bad['step']}: got {bad['got']} "
                  f"want {bad['want']}")
        elif m_bad:
            print(f"    machine first-bad step {m_bad['step']}: got "
                  f"{m_bad['got']} machine {m_bad['machine']}")
    print(f"verify: {n_pass}/{len(progs)} vs ref; {n_mach}/{len(progs)} "
          f"vs the fp64 machine (PC/AX/SP/BP lockstep)")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
