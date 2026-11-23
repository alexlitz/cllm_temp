#!/usr/bin/env python3
"""Adversarial drafts against the tier-2 acceptance rule, run on CPU against the
REAL tier-2 core (analysis/specdecode/tier2_core.py, shipped fp64 or fp32 datapath) and
the STOCK shipped machine (step(), its own CAM, B=1) as the serial ground truth.

Each case builds a draft that is WRONG about the serial machine.  Three rules are run
on it:
  * ``verify_pack(..., unsafe_register_only=True)`` -- the pre-2026-11-23 rule (C1
    only); it accepts the six wrong drafts (the S1 refutation, kept as a record);
  * ``verify_pack(...)`` -- the DEFAULT rule since 2026-11-23 (C0-C7, in tier2_core);
  * ``tier2_sound.sound_verify`` -- the proof agent's reference implementation.
The regression gate is on the DEFAULT rule: it must not accept any wrong draft in
full, its accepted prefix must be a prefix of the stock serial trace, and the honest
draft must be accepted in full.

    OMP_NUM_THREADS=2 PYTHONHASHSEED=0 python analysis/proof_fastpath/spec_adversarial.py [--machine fp32]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tier2_sound as TS  # noqa: E402
T = TS.T
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "specdecode"))
import run_tier2 as RT  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--machine", default="fp64", choices=["fp64", "fp32"])
ARGS, _ = ap.parse_known_args()
MACHINE = ARGS.machine
api = RT.pkg(MACHINE)
if MACHINE == "fp64":
    from c4vm_minflop import isa  # noqa: E402
    from c4vm_minflop.fp64_whole import Fp64WholeFullISAVM, _MASK32, DT  # noqa: E402
else:
    from c4vm_minflop_fp32 import isa  # noqa: E402
    from c4vm_minflop_fp32.fp32_limb import (Fp32LimbFullISAVM, _MASK32,  # noqa: E402
                                             _split32, _join32_int)

M = 0xFFFFFFFF
assert (isa.OPEN, isa.READ, isa.CLOS, isa.PRTF) == TS.IO_OPS and isa.HALT == TS.HALT
assert TS.IO_OPS == T.IO_OPS and TS.HALT == T.HALT_OP


def sx(v):
    return v - (1 << 32) if v & 0x80000000 else v


def sim(code, mem0, K, sp0, pre=None, io_as_nop=False, stop_at=None, max_steps=100000):
    """A draft with hooks.  With no hooks it is the honest draft (asserted equal to
    tier2_core.machine_draft by the caller).  ``pre(t, st, mem)`` may tamper with the
    draft's own state before step t (a 'buggy speculator')."""
    I = isa
    mem = dict(mem0 or {})
    st = dict(pc=0, ax=0, sp=sp0, bp=sp0)
    states, cps = [], []
    halted = False
    t = 0
    while 0 <= st["pc"] < len(code) and t < max_steps:
        if stop_at is not None and t >= stop_at:
            halted = True
            break
        if pre:
            pre(t, st, mem)
        if t % K == 0:
            cps.append((st["pc"], st["ax"], st["sp"], st["bp"], dict(mem)))
        pc, ax, sp, bp = st["pc"], st["ax"], st["sp"], st["bp"]
        op, imm = code[pc]
        g = lambda a: mem.get(a, 0)
        npc = pc + 1
        binop = {I.ADD: lambda v: (v + ax) & M, I.SUB: lambda v: (v - ax) & M,
                 I.MUL: lambda v: (v * ax) & M, I.AND: lambda v: v & ax,
                 I.OR: lambda v: v | ax, I.XOR: lambda v: v ^ ax,
                 I.EQ: lambda v: int(v == ax), I.NE: lambda v: int(v != ax),
                 I.LT: lambda v: int(sx(v) < sx(ax)), I.GT: lambda v: int(sx(v) > sx(ax)),
                 I.LE: lambda v: int(sx(v) <= sx(ax)), I.GE: lambda v: int(sx(v) >= sx(ax)),
                 I.DIV: lambda v: (v // ax) & M if ax else 0,
                 I.MOD: lambda v: (v % ax) & M if ax else 0,
                 I.SHL: lambda v: (v << min(ax, 32)) & M,
                 I.SHR: lambda v: (sx(v) >> min(ax, 32)) & M}
        if op == I.IMM: ax = imm & M
        elif op == I.LEA: ax = (bp + 4 * imm) & M
        elif op == I.PSH: sp -= 4; mem[sp] = ax
        elif op == I.LI: ax = g(ax) & M
        elif op == I.LC:
            b = g(ax) & 0xFF; ax = (b - 256 if b & 0x80 else b) & M
        elif op == I.SI: a = g(sp); sp += 4; mem[a] = ax & M
        elif op == I.SC: a = g(sp); sp += 4; mem[a] = ax & 0xFF
        elif op in binop: ax = binop[op](g(sp)); sp += 4
        elif op == I.BZ: npc = imm if ax == 0 else npc
        elif op == I.BNZ: npc = imm if ax != 0 else npc
        elif op == I.JMP: npc = imm
        elif op == I.JSR: sp -= 4; mem[sp] = (pc + 1) & M; npc = imm
        elif op == I.ENT: mem[sp - 4] = bp & M; bp = sp - 4; sp = bp - 4 * imm
        elif op == I.ADJ: sp += 4 * imm
        elif op == I.LEV: nbp = g(bp); npc = g(bp + 4); sp = bp + 8; bp = nbp
        elif op == I.HALT: halted = True
        elif op == I.NOP or io_as_nop: pass
        else: raise RuntimeError(f"op {op}")
        st.update(pc=npc, ax=ax, sp=sp, bp=bp)
        states.append((npc & M, ax & M, sp & M, bp & M))
        t += 1
        if halted:
            break
    r = T.DraftResult()
    r.states = np.array(states, dtype=np.int64).reshape(-1, 4)
    r.cps, r.halted, r.io, r.ax, r.nsteps, r.final_mem = cps, halted, False, st["ax"] & M, t, mem
    return r


def stock_trace(instrs, mem, nsteps):
    """The serial ground truth: the SHIPPED step() with its own CAM, B=1, from boot."""
    if MACHINE == "fp64":
        vm = Fp64WholeFullISAVM(instrs, B=1, device="cpu", mask=_MASK32, files={},
                                mem_init=mem, neural_stdin=True)
        api._install_compiler_abi(vm)
        z = lambda v: torch.full((1,), float(v), dtype=DT)
        vm.PC = z(0); vm.SP = z(api.STACK_TOP); vm.BP = z(api.STACK_TOP); vm.AX = z(0)
        get = lambda: tuple(int(getattr(vm, r)[0].round().item()) & M
                            for r in ("PC", "AX", "SP", "BP"))
        cur_sp = lambda: int(vm.SP[0].round().item())
    else:
        vm = Fp32LimbFullISAVM(instrs, B=1, device="cpu", mask=_MASK32, files={},
                               mem_init=mem, neural_stdin=True)
        api._install_compiler_abi(vm)
        vm.PChi, vm.PClo = _split32(0, 1, vm.device)
        vm.SPhi, vm.SPlo = _split32(api.STACK_TOP, 1, vm.device)
        vm.BPhi, vm.BPlo = _split32(api.STACK_TOP, 1, vm.device)
        vm.AXhi, vm.AXlo = _split32(0, 1, vm.device)
        get = lambda: tuple(_join32_int(getattr(vm, r + "hi"), getattr(vm, r + "lo")) & M
                            for r in ("PC", "AX", "SP", "BP"))
        cur_sp = lambda: _join32_int(vm.SPhi, vm.SPlo)
    out = []
    for _ in range(nsteps):
        vm.io._cur_sp = cur_sp()
        vm.step()
        out.append(get())
    return out, bool(vm.halted[0])


def run_case(name, instrs, code, mem, dr, K, B=4, note=""):
    pack = T.SegmentPack(K)
    pack.add_program(dr, 0, boot=(0, api.STACK_TOP, dict(mem or {})), code=code)
    pack.finalize()
    Mb = max(pack.M, max((len(c[4]) for c in dr.cps), default=1))
    lanes = T.Tier2Lanes(RT.adapter_for(MACHINE, instrs, B, K, Mb, "cpu"), mode="eager")
    mc = {}
    acc, div, seg_ok, _ = T.verify_pack(pack, lanes, memcheck=mc, unsafe_register_only=True)
    rep = {}
    d_acc, d_rej, _, _ = T.verify_pack(pack, lanes, report=rep)
    dp = rep["programs"][0]
    serial, serial_halted = stock_trace(instrs, mem, dr.nsteps)
    draft = [tuple(int(v) for v in s) for s in dr.states]
    first_wrong = next((i for i, (a, b) in enumerate(zip(serial, draft)) if a != b), None)
    snd = TS.sound_verify(code, mem, dr, lanes, K, pc0=0, sp0=api.STACK_TOP)
    rec = dict(case=name, machine=MACHINE, note=note, K=K, steps=dr.nsteps,
               tier2_accepted=acc, tier2_divergences=div,
               tier2_all_segments_ok=bool(seg_ok.all()),
               tier2_memcheck_bad_segments=mc.get("bad_segments", []),
               draft_equals_serial=(first_wrong is None),
               first_step_where_draft_differs_from_serial=first_wrong,
               serial_at_that_step=(None if first_wrong is None else serial[first_wrong]),
               draft_at_that_step=(None if first_wrong is None else draft[first_wrong]),
               draft_claims_halted=bool(dr.halted), serial_halted_after_same_steps=serial_halted,
               serial_final_ax=serial[-1][1], draft_final_ax=draft[-1][1],
               default_accepted_prefix=dp["accepted_prefix"],
               default_complete=dp["complete_and_halted"],
               default_first_failed_check=dp["first_failed_check"],
               sound_accepted_prefix=snd["accepted_prefix"], sound_ok=snd["ok"],
               sound_failures=[list(map(str, f)) for f in snd["failures"]])
    wrong = first_wrong is not None or (dr.halted and not serial_halted)
    lim = first_wrong if first_wrong is not None else dr.nsteps

    def prefix_ok(p, complete):
        return bool(draft[:p] == serial[:p] and p <= lim
                    and not (complete and dr.halted and not serial_halted))
    # the properties each row is about
    rec["UNSOUND_ACCEPT"] = bool(div == 0 and seg_ok.all() and acc == dr.nsteps and wrong)
    rec["DEFAULT_ACCEPTS_WRONG_DRAFT"] = bool(wrong and dp["complete_and_halted"])
    rec["default_prefix_is_serial_prefix"] = prefix_ok(dp["accepted_prefix"],
                                                       dp["complete_and_halted"])
    rec["sound_prefix_is_serial_prefix"] = prefix_ok(snd["accepted_prefix"],
                                                     snd["halted_verified"])
    rec["honest_accepted_in_full"] = bool((not wrong) and dp["complete_and_halted"]
                                          and dp["accepted_prefix"] == dr.nsteps)
    print(json.dumps(rec, indent=1), flush=True)
    return rec


def main():
    torch.set_num_threads(2)
    res = []
    K = 16
    SRC = ("int g; int main() { int i; g = 5; i = 0; while (i < 20) { i = i + 1; } "
           "return g; }")
    instrs, mem = api.compile_c(SRC)
    mem = dict(mem or {})
    code = [(int(i.op), int(i.imm)) for i in instrs]
    honest = sim(code, mem, K, api.STACK_TOP)
    ref = T.machine_draft(code, mem, K=K, sp0=api.STACK_TOP)
    assert np.array_equal(honest.states, ref.states) and honest.halted and ref.halted
    assert [c[:4] for c in honest.cps] == [c[:4] for c in ref.cps]
    res.append(run_case("A0_honest", instrs, code, mem, honest, K,
                        note="control: honest draft, both rules accept all"))

    # ---- A1 (H1): a draft whose STORE is wrong.  SI leaves the registers untouched,
    # so the lane that executes the SI agrees; the wrong cell reaches a later lane
    # only through the draft's own checkpoint memory.
    si_steps = [t for t in range(honest.nsteps)
                if code[(honest.cps[0][0] if t == 0 else int(honest.states[t - 1][0]))][0] == isa.SI]
    t_si = si_steps[0]                       # the 'g = 5' store

    def corrupt_store(t, st, mem_):
        if t == t_si + 1:                    # right after the SI, mid-segment
            a = [k for k in mem_ if mem_[k] == 5 and k < 0x100000]
            for k in a:
                mem_[k] = 6
    dr = sim(code, mem, K, api.STACK_TOP, pre=corrupt_store)
    res.append(run_case("A1_wrong_store_across_seam", instrs, code, mem, dr, K,
                        note="H1: SI value wrong in the draft; load is in a later segment"))
    # same bug, but the load is in the SAME segment: the lane reads its own memory
    dr = sim(code, mem, 4096, api.STACK_TOP, pre=corrupt_store)
    res.append(run_case("A1b_wrong_store_same_segment", instrs, code, mem, dr, 4096, B=1,
                        note="control: in-segment reads are model-computed, so this IS caught"))

    # ---- A2 (H2): registers jump at a seam.
    def jump_regs(t, st, mem_):
        if t == 2 * K:
            st["ax"] = (st["ax"] + 0x100) & M
    SRC2 = "int main() { int a; int b; a = 3; b = 4; return a * 1000 + b * 7 + a * b + a + b + a * a; }"
    i2, m2 = api.compile_c(SRC2)
    c2 = [(int(i.op), int(i.imm)) for i in i2]
    # choose a seam at which AX is live (the tamper must change the final answer)
    K2 = None
    for k in range(3, 12):
        d = sim(c2, dict(m2 or {}), k, api.STACK_TOP,
                pre=lambda t, st, mem_, k=k: st.__setitem__("ax", (st["ax"] + 0x100) & M)
                if t == 2 * k else None)
        h = sim(c2, dict(m2 or {}), k, api.STACK_TOP)
        if d.ax != h.ax and d.nsteps == h.nsteps:
            K2 = k
            break
    assert K2 is not None
    res.append(run_case("A2_register_jump_at_seam", i2, c2, dict(m2 or {}), d, K2,
                        note="H2: checkpoint registers are not tied to the previous segment"))

    # ---- A3 (H3): the first checkpoint is not the boot state.
    def bad_boot(t, st, mem_):
        if t == 0:
            st["sp"] = st["bp"] = st["sp"] - 64     # a wrong boot stack
    dr = sim(code, mem, K, api.STACK_TOP, pre=bad_boot)
    res.append(run_case("A3_wrong_boot_checkpoint", instrs, code, mem, dr, K,
                        note="H3: cps[0] is never compared with the boot state"))

    # ---- A4 (H4): the halt claim.
    dr = sim(code, mem, K, api.STACK_TOP, stop_at=2 * K)
    res.append(run_case("A4_false_halt_claim", instrs, code, mem, dr, K,
                        note="H4: draft claims the program halted after 2K steps"))

    # ---- A5 (H5): non-canonical stack pointer.  ADJ -1 makes the shipped SP
    # 2^34 + (S-4); the shipped CAM masks addresses mod 2^32, the tier-2 write log
    # compares raw floats.  The HONEST draft is rejected (false alarm) and a draft
    # that mimics the lane is accepted although the serial machine disagrees.
    asm = [isa.Instr(isa.IMM, 7), isa.Instr(isa.ADJ, -1), isa.Instr(isa.PSH, 0),
           isa.Instr(isa.LEA, -2), isa.Instr(isa.LI, 0), isa.Instr(isa.HALT, 0)]
    c5 = [(int(i.op), int(i.imm)) for i in asm]
    hon = sim(c5, {}, 8, api.STACK_TOP)
    res.append(run_case("A5a_noncanonical_sp_honest_draft", asm, c5, {}, hon, 8, B=1,
                        note="H5 completeness side: honest draft == serial, tier-2 lane disagrees"))

    def zfod(t, st, mem_):
        if t == 4:
            mem_.clear()
    dr = sim(c5, {}, 8, api.STACK_TOP, pre=zfod)
    res.append(run_case("A5b_noncanonical_sp_lane_mimic", asm, c5, {}, dr, 8, B=1,
                        note="H5 soundness side: draft reproduces the lane's wrong read"))

    # ---- A6 (H6): an I/O boundary op executed by the lane as a no-op.
    SRC6 = 'int main() { int n; n = printf("AB"); return n + 40; }'
    i6, m6 = api.compile_c(SRC6)
    c6 = [(int(i.op), int(i.imm)) for i in i6]
    if any(op in TS.IO_OPS for op, _ in c6):
        dr = sim(c6, dict(m6 or {}), 8, api.STACK_TOP, io_as_nop=True)
        res.append(run_case("A6_io_op_as_nop", i6, c6, dict(m6 or {}), dr, 8,
                            note="H6: the lane datapath has no I/O intercept"))
    out = "results_spec_adversarial.json" if MACHINE == "fp64" else \
        "results_spec_adversarial_fp32.json"
    json.dump(res, open(os.path.join(HERE, out), "w"), indent=1)
    print("\nSUMMARY (" + MACHINE + ")")
    gate = True
    for r in res:
        wrong = not r["draft_equals_serial"] or (r["draft_claims_halted"] and
                                                  not r["serial_halted_after_same_steps"])
        good = (r["default_prefix_is_serial_prefix"] and not r["DEFAULT_ACCEPTS_WRONG_DRAFT"]
                and (wrong or r["case"].startswith(("A1b", "A5a")) or r["honest_accepted_in_full"]))
        gate &= good
        print(f"  {r['case']:36s} wrong={wrong!s:5s} | UNSAFE rule accepts "
              f"{r['tier2_accepted']}/{r['steps']} (UNSOUND_ACCEPT={r['UNSOUND_ACCEPT']}) | "
              f"DEFAULT prefix {r['default_accepted_prefix']} complete={r['default_complete']} "
              f"check={r['default_first_failed_check']} serial-prefix="
              f"{r['default_prefix_is_serial_prefix']} | tier2_sound prefix "
              f"{r['sound_accepted_prefix']} {'' if good else '<-- GATE FAIL'}")
    adv = [r for r in res if not r["draft_equals_serial"] or
           (r["draft_claims_halted"] and not r["serial_halted_after_same_steps"])]
    adv6 = [r["case"] for r in adv if not r["case"].startswith(("A1b", "A5a"))]
    unsafe_acc = [r["case"] for r in res if r["UNSOUND_ACCEPT"]]
    honest = [r for r in res if r["case"].startswith("A0")]
    if gate and honest and honest[0]["honest_accepted_in_full"]:
        print(f"PROOF_RESULT: PROVEN [{MACHINE}] default tier-2 acceptance (verify_pack, C0-C7) "
              f"rejects all {len(adv6)} adversarial drafts {adv6} (accepted prefix == stock serial "
              f"prefix in every case; first failed checks "
              f"{[r['default_first_failed_check'] for r in res]}) and accepts the honest draft "
              f"({honest[0]['steps']} steps) in full; the UNSAFE register-only rule still "
              f"accepts {unsafe_acc}")
        return 0
    print(f"PROOF_RESULT: REFUTED [{MACHINE}] default rule gate failed: "
          f"{[r['case'] for r in res if not (r['default_prefix_is_serial_prefix'] and not r['DEFAULT_ACCEPTS_WRONG_DRAFT'])]}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
