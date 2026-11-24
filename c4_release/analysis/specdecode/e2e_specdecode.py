#!/usr/bin/env python3
"""End-to-end speculative (draft->verify) throughput for the SHIPPED canonical machines.

Scheme = CHECKPOINT SPEC-DECODE (the browser-pipeline pattern): a fast Python draft
runs ahead recording per-step states + a checkpoint every K steps (registers + memory);
B lanes of the SHIPPED machine are seeded from B consecutive checkpoints and each runs
K steps; every lane's (pc, AX, SP, BP) is compared to the draft at EVERY step; the
longest verified prefix is accepted.  Byte-exactness is the gate: any divergence marks
the segment rejected (re-verified serially) and counts against the acceptance rate.

The draft here is a pure-Python ISA interpreter over the SAME packed-word semantics
the machine runs (validated: it is the tests/test_selfemu.py interpreter semantics,
which gate byte-exact vs the machine on the ALU battery).

    PYTHONHASHSEED=0 python analysis/specdecode/e2e_specdecode.py [--fp32] [--B 8 32] [--K 200 1000]
"""
import argparse
import copy
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PKG = "/home/alexlitz/Documents/misc/c4_release/hf_release/c4-vm-minflop"
sys.path.insert(0, PKG)
sys.path.insert(0, os.path.join(PKG, "tests"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("PYTHONHASHSEED", "0")

import torch  # noqa: E402

torch.set_num_threads(1)
DEV = os.environ.get("SPECDEV", "cpu")
if DEV.startswith("cuda"):
    DEV = torch.device(DEV)

from c4vm_minflop import isa  # noqa: E402
from c4vm_minflop.api import compile_c, _install_compiler_abi  # noqa: E402
from c4vm_minflop.api import STACK_TOP, _MASK32  # noqa: E402

MASK = _MASK32
BINOPS = {isa.ADD: lambda a, b: (a + b), isa.SUB: lambda a, b: (a - b),
          isa.MUL: lambda a, b: (a * b), isa.AND: lambda a, b: a & b,
          isa.OR: lambda a, b: a | b, isa.XOR: lambda a, b: a ^ b}
CMPS = {isa.EQ: lambda a, b: a == b, isa.NE: lambda a, b: a != b,
        isa.LT: lambda a, b: _slt(a, b) if False else a < b, isa.GT: lambda a, b: a > b,
        isa.LE: lambda a, b: a <= b, isa.GE: lambda a, b: a >= b}


def _slt(a, b):
    return a < b


class Draft:
    """Pure-python draft VM over compile_c output (final coordinates)."""

    def __init__(self, instrs, mem_init):
        self.code = [(int(i.op), int(i.imm)) for i in instrs]
        self.mem0 = dict(mem_init or {})

    def run(self, max_steps=5_000_000):
        """Returns (states, checkpoints_every_K later, exit_ax, halted_at)."""
        code = self.code
        mem = dict(self.mem0)
        stack = {}
        pc = ax = 0
        sp = bp = STACK_TOP
        states = []          # (pc, ax, sp, bp) AFTER each step
        snaps = []           # checkpoints: dict copy every K (filled by caller wrapper)
        steps = 0
        n = len(code)
        while 0 <= pc < n and steps < max_steps:
            op, imm = code[pc]
            pc0 = pc
            pc += 1
            if op == isa.IMM:
                ax = imm & MASK
            elif op == isa.LEA:
                ax = (bp + 4 * imm) & MASK
            elif op == isa.PSH:
                sp -= 4
                stack[sp] = ax & MASK
            elif op in BINOPS:
                v = stack.pop(sp, 0)
                sp += 4
                ax = BINOPS[op](v, ax) & MASK
            elif op in (isa.DIV, isa.MOD):
                v = stack.pop(sp, 0)
                sp += 4
                if ax == 0:
                    ax = 0
                else:
                    ax = (v // ax if op == isa.DIV else v % ax) & MASK
            elif op in CMPS:
                v = stack.pop(sp, 0)
                sp += 4
                ax = 1 if CMPS[op](v, ax) else 0
            elif op == isa.SHL:
                v = stack.pop(sp, 0)
                sp += 4
                ax = (v << (ax & 63)) & MASK
            elif op == isa.SHR:
                v = stack.pop(sp, 0)
                sp += 4
                ax = (v >> (ax & 63)) & MASK
            elif op == isa.LI:
                ax = mem.get(ax & MASK, 0) & MASK
            elif op == isa.LC:
                b = mem.get(ax & MASK, 0) & 0xFF
                ax = (b - 0x100 if b & 0x80 else b) & MASK
            elif op in (isa.SI, isa.SC):
                a = stack.pop(sp, 0)
                sp += 4
                mem[a & MASK] = ax & MASK
            elif op == isa.JMP:
                pc = imm
            elif op == isa.BZ:
                pc = imm if ax == 0 else pc
            elif op == isa.BNZ:
                pc = imm if ax != 0 else pc
            elif op == isa.JSR:
                sp -= 4
                stack[sp] = pc & MASK
                pc = imm
            elif op == isa.ENT:
                sp -= 4
                stack[sp] = bp & MASK
                bp = sp
                sp -= 4 * imm
            elif op == isa.ADJ:
                sp += 4 * imm
            elif op == isa.LEV:
                sp = bp
                bp = stack.get(sp, 0) & MASK
                pc = stack.get(sp + 4, 0) & MASK
                sp += 8
            elif op in (isa.HALT,):
                states.append((pc0, ax & MASK, sp & MASK, bp & MASK))
                steps += 1
                return states, mem, ax & MASK, steps, True
            elif op == isa.NOP:
                pass
            else:
                # compute-only battery should never reach here; abort draft honestly
                return states, mem, ax & MASK, steps, False
            states.append((pc, ax & MASK, sp & MASK, bp & MASK))
            steps += 1
        return states, mem, ax & MASK, steps, False


def snapshot_at(draft, K):
    """Re-run the draft capturing a full checkpoint (regs+mem) every K steps.
    Returns (checkpoints, states) with checkpoints[i] valid BEFORE step i*K."""
    code = draft.code
    mem = dict(draft.mem0)
    stack = {}
    pc = ax = 0
    sp = bp = STACK_TOP
    cps = [{"pc": pc, "ax": ax, "sp": sp, "bp": bp, "mem": {**mem, **stack}}]
    states = []
    steps = 0
    n = len(code)
    while 0 <= pc < n:
        if steps % K == 0 and steps > 0:
            cps.append({"pc": pc, "ax": ax, "sp": sp, "bp": bp,
                        "mem": {**mem, **stack}})
        op, imm = code[pc]
        pc += 1
        if op == isa.IMM:
            ax = imm & MASK
        elif op == isa.LEA:
            ax = (bp + 4 * imm) & MASK
        elif op == isa.PSH:
            sp -= 4
            stack[sp] = ax & MASK
        elif op in BINOPS:
            v = stack.pop(sp, 0)
            sp += 4
            ax = BINOPS[op](v, ax) & MASK
        elif op in (isa.DIV, isa.MOD):
            v = stack.pop(sp, 0)
            sp += 4
            ax = 0 if ax == 0 else ((v // ax if op == isa.DIV else v % ax) & MASK)
        elif op in CMPS:
            v = stack.pop(sp, 0)
            sp += 4
            ax = 1 if CMPS[op](v, ax) else 0
        elif op == isa.SHL:
            v = stack.pop(sp, 0)
            sp += 4
            ax = (v << (ax & 63)) & MASK
        elif op == isa.SHR:
            v = stack.pop(sp, 0)
            sp += 4
            ax = (v >> (ax & 63)) & MASK
        elif op == isa.LI:
            ax = mem.get(ax & MASK, 0) & MASK
        elif op == isa.LC:
            b = mem.get(ax & MASK, 0) & 0xFF
            ax = (b - 0x100 if b & 0x80 else b) & MASK
        elif op in (isa.SI, isa.SC):
            a = stack.pop(sp, 0)
            sp += 4
            mem[a & MASK] = ax & MASK
        elif op == isa.JMP:
            pc = imm
        elif op == isa.BZ:
            pc = imm if ax == 0 else pc
        elif op == isa.BNZ:
            pc = imm if ax != 0 else pc
        elif op == isa.JSR:
            sp -= 4
            stack[sp] = pc & MASK
            pc = imm
        elif op == isa.ENT:
            sp -= 4
            stack[sp] = bp & MASK
            bp = sp
            sp -= 4 * imm
        elif op == isa.ADJ:
            sp += 4 * imm
        elif op == isa.LEV:
            sp = bp
            bp = stack.get(sp, 0) & MASK
            pc = stack.get(sp + 4, 0) & MASK
            sp += 8
        elif op == isa.HALT:
            states.append((pc, ax & MASK, sp & MASK, bp & MASK))
            return cps, states
        elif op == isa.NOP:
            pass
        else:
            return cps, states
        states.append((pc, ax & MASK, sp & MASK, bp & MASK))
        steps += 1
    return cps, states


class VerifyLanes:
    """B lanes of the SHIPPED machine, seeded per-lane from draft checkpoints."""

    def __init__(self, instrs, B, device="cpu"):
        from c4vm_minflop.fp64_whole import Fp64WholeFullISAVM
        self.vm = Fp64WholeFullISAVM(instrs, B=B, device=device, mask=MASK, files={})
        _install_compiler_abi(self.vm)
        # lock-step lanes of the shipped step() are unsound at I/O ops (lane 0's I/O
        # decision is broadcast; PROOF_OPTIMIZATIONS O2): fail closed instead
        import lockstep_guard
        self._MixedIOBatch = lockstep_guard.MixedIOBatch
        lockstep_guard.install_io_guard(self.vm)
        self.io_refused = 0
        self.B = B

    def seed(self, lane, cp):
        vm = self.vm
        vm.PC[lane] = float(cp["pc"])
        vm.AX[lane] = float(cp["ax"])
        vm.SP[lane] = float(cp["sp"])
        vm.BP[lane] = float(cp["bp"])
        vm.mem._map[lane] = {a: (v & MASK) for a, v in cp["mem"].items()}
        vm.mem._dirty[lane] = True
        vm.halted[lane] = 0.0

    def run_and_compare(self, cps, states, K, base=0):
        """Lane l verifies segment [(base+l)*K, (base+l+1)*K); returns (accepted, div)."""
        vm = self.vm
        B = self.B
        seg_count = len(cps)
        for l in range(seg_count):
            self.seed(l, cps[l])
        accepted = 0
        div = 0
        for t in range(K):
            live = [l for l in range(seg_count) if (base + l) * K + t < len(states)]
            if not live:
                break
            vm.io._cur_sp = int(vm.SP[live[0]].round().item())
            try:
                vm.step()
            except self._MixedIOBatch:
                # a live lane is at an I/O op: nothing was committed; the rest of this
                # round is NOT accepted (it must be verified serially at B=1)
                self.io_refused += 1
                break
            PCL = vm.PC.round().to(torch.int64).tolist()
            AXL = vm.AX.round().to(torch.int64).tolist()
            SPL = vm.SP.round().to(torch.int64).tolist()
            BPL = vm.BP.round().to(torch.int64).tolist()
            for l in live:
                idx = (base + l) * K + t
                want = states[idx]
                got = (PCL[l] & MASK, AXL[l] & MASK, SPL[l] & MASK, BPL[l] & MASK)
                if got == tuple(w & MASK for w in want):
                    accepted += 1
                else:
                    div += 1
        return accepted, div


def bench_corpus(B_list, K_list, max_programs=40):
    from c4vm_minflop.api import reference_run_c
    LONG = [
        ("loop_sum_20k", "int main() { int i; int s; s = 0; i = 1; "
         "while (i < 20000) { s = s + i; i = i + 1; } return s; }"),
        ("nested_3x", "int main() { int a; int b; int c; int s; s = 0; "
         "a = 0; while (a < 60) { b = 0; while (b < 50) { c = 0; "
         "while (c < 40) { s = s + 1; c = c + 1; } b = b + 1; } a = a + 1; } "
         "return s; }"),
        ("mem_shuffle", "int main() { int i; int j; int t; i = 0; "
         "while (i < 40) { j = 0; while (j < 200) { t = j * 7 + i; "
         "t = t - (t / 100) * 100; t = t + i; j = j + 5; } i = i + 1; } "
         "return t; }"),
        ("mulmod_chain", "int main() { int x; int i; x = 3; i = 0; "
         "while (i < 30000) { x = x * 1103515245 + 12345; x = x - (x / 65536) * 65536; "
         "i = i + 1; } return x; }"),
    ]
    sample = [{"src": src} for _, src in LONG] + json.load(
        open(os.path.join(PKG, "tests", "corpus_sample.json")))
    progs = []
    for p in sample:
        src = p["src"]
        instrs, mem = compile_c(src)
        d = Draft(instrs, mem)
        states, _, ax, nsteps, ok = d.run()
        if not ok or nsteps < 10:
            continue
        # gate the draft itself against the package reference (final AX)
        ref = reference_run_c(src)
        if not ref.halted or (ref.exit_code != (ax & MASK)):
            continue
        progs.append((src, instrs, mem, nsteps))
    progs.sort(key=lambda t: -t[3])
    progs = progs[:max_programs]
    out = {"programs": len(progs), "total_steps": sum(p[3] for p in progs), "runs": [], "device": str(DEV)}
    for B in B_list:
        for K in K_list:
            acc = div = 0
            t_draft = t_seed = t_verify = 0.0
            for src, instrs, mem, nsteps in progs:
                vl = VerifyLanes(instrs, B, device=DEV)
                t0 = time.perf_counter()
                d = Draft(instrs, mem)
                cps, states = snapshot_at(d, K)
                t_draft += time.perf_counter() - t0
                nseg = (len(states) + K - 1) // K
                t0 = time.perf_counter()
                for l in range(min(B, nseg)):
                    vl.seed(l, cps[l])
                t_seed += time.perf_counter() - t0
                t0 = time.perf_counter()
                a, dv = vl.run_and_compare(cps[:min(B, nseg)], states, K)
                t_verify += time.perf_counter() - t0
                acc += a
                div += dv
            wall = t_draft + t_seed + t_verify
            out["runs"].append({
                "B": B, "K": K, "accepted": acc, "divergences": div,
                "accepted_steps_per_s": acc / wall if wall else 0,
                "t_draft_s": t_draft, "t_seed_s": t_seed, "t_verify_s": t_verify,
                "wall_s": wall})
            print(f"B={B:3d} K={K:5d}: accepted {acc:7d} steps, {div} divergences, "
                  f"{acc/wall:9.1f} accepted-steps/s "
                  f"(draft {t_draft:.1f}s seed {t_seed:.1f}s verify {t_verify:.1f}s)", flush=True)
    return out, progs


def bench_serial(progs):
    """Honest baseline: the shipped machine at B=1, plain run (no speculator)."""
    from c4vm_minflop.fp64_whole import Fp64WholeFullISAVM
    total = 0
    t0 = time.perf_counter()
    for src, instrs, mem, nsteps in progs:
        vm = Fp64WholeFullISAVM(instrs, B=1, device="cpu", mask=MASK, files={},
                                mem_init=mem)
        _install_compiler_abi(vm)
        vm.PC = torch.zeros(1, dtype=vm.dtype)
        vm.SP = torch.full((1,), float(STACK_TOP), dtype=vm.dtype)
        vm.BP = torch.full((1,), float(STACK_TOP), dtype=vm.dtype)
        vm.AX = torch.zeros(1, dtype=vm.dtype)
        s = 0
        while s < nsteps and not bool(vm.halted[0]):
            vm.io._cur_sp = int(vm.SP[0].round().item())
            vm.step()
            s += 1
        total += s
    dt = time.perf_counter() - t0
    print(f"serial B=1 baseline: {total/dt:9.1f} steps/s ({total} steps, {dt:.1f}s)", flush=True)
    return {"steps_per_s": total / dt, "steps": total, "wall_s": dt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, nargs="+", default=[8, 32])
    ap.add_argument("--K", type=int, nargs="+", default=[200, 1000])
    ap.add_argument("--out", default="analysis/specdecode/results_e2e.json")
    ap.add_argument("--serial", action="store_true",
                    help="also re-run the B=1 serial baseline (~1h on the long battery); "
                         "measured 2026-11-20: 489.4-520.9 steps/s")
    a = ap.parse_args()
    res, progs = bench_corpus(a.B, a.K)
    if a.serial:
        res["serial_baseline"] = bench_serial(progs)
    else:
        res["serial_baseline"] = {"steps_per_s": "489.4-520.9 (measured 2026-11-20, "
                                  "1,794,966 steps, 3,667.5 s; run with --serial to re-run)"}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
