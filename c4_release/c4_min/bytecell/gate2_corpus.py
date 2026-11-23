#!/usr/bin/env python3
"""gate2_corpus.py — the full 1,096-program corpus on the BYTE-CELL machine.

Every program of ``tests/test_suite_1000.py::generate_test_programs`` is compiled
with the shipped package's compiler and run on TWO machines in lockstep:

  shipped   ``Fp64WholeFullISAVM`` (value-per-slot CAM), the released machine;
  bytecell  ``bytecell.ByteAddrFp64VM`` (byte rows; no shim).

Per-step criterion: (PC, AX, SP, BP, halted) equal after EVERY step.  Per-program
criterion: both halt, exit code == the corpus' expected value, stdout equal.

``--audit`` additionally evaluates every word read and store decomposition of the
byte-cell machine through the designed cell (``ByteMemoryCAMCell``) and requires
it to equal the runtime shortcut.

    PYTHONHASHSEED=0 python gate2_corpus.py --json results/gate2_corpus.json
    PYTHONHASHSEED=0 python gate2_corpus.py --audit --json results/gate2_corpus_audit.json
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bytecell  # noqa: E402

import torch  # noqa: E402
from c4vm_minflop import api  # noqa: E402
from c4vm_minflop.abi import (_install_compiler_abi, _argv_data, STACK_TOP,  # noqa: E402
                              WORD)
from c4vm_minflop.fp64_whole import Fp64WholeFullISAVM, DT  # noqa: E402

MASK = 0xFFFFFFFF
sys.path.insert(0, os.path.join(bytecell.C4R, "tests"))


def _seed(vm):
    z = lambda v: torch.full((1,), float(v), dtype=DT)  # noqa: E731
    vm.PC = z(0); vm.SP = z(STACK_TOP); vm.BP = z(STACK_TOP); vm.AX = z(0)


def boot_shipped(instrs, mem):
    vm = Fp64WholeFullISAVM(instrs, B=1, device="cpu", mask=MASK, files={},
                            mem_init=mem, neural_stdin=True)
    _install_compiler_abi(vm)
    _seed(vm)
    return vm


def boot_bytecell(VM, instrs, mem, audit):
    vm = VM(instrs, B=1, device="cpu", mask=MASK, files={}, neural_stdin=True,
            audit=audit)
    _install_compiler_abi(vm)
    # initial memory with explicit widths: the argv pointer array is words,
    # everything else (data segment, argv strings) is bytes
    _m, arr, argc = _argv_data([b"a.out"])
    words = {arr + i * WORD for i in range(argc)}
    for a in sorted(mem):
        if a in words:
            vm.mem.io_write_word(a, mem[a])
        else:
            assert 0 <= mem[a] <= 0xFF, (hex(a), mem[a])
            vm.mem.io_write_bytes(a, bytes([mem[a]]))
    _seed(vm)
    return vm


def state(vm):
    return (int(vm.PC[0].round().item()), int(vm.AX[0].round().item()) & MASK,
            int(vm.SP[0].round().item()) & MASK, int(vm.BP[0].round().item()) & MASK,
            bool(vm.halted[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--json", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=400_000)
    args = ap.parse_args()
    torch.set_num_threads(1)
    from test_suite_1000 import generate_test_programs
    progs = generate_test_programs()
    if args.limit:
        progs = progs[:args.limit]
    VM = bytecell.make_vm_class()
    t0 = time.time()
    tot = dict(programs=len(progs), ok=0, steps=0, steps_exact=0, word_stores=0,
               byte_stores=0, byte_rows=0, word_reads=0, audited_reads=0,
               audited_stores=0)
    fails = []
    for pi, (src, expected, desc) in enumerate(progs):
        instrs, mem = api.compile_c(src)
        a = boot_shipped(instrs, mem)
        b = boot_bytecell(VM, instrs, mem, args.audit)
        n = 0
        div = None
        while n < args.max_steps and not (bool(a.halted[0]) and bool(b.halted[0])):
            a.io._cur_sp = int(a.SP[0].round().item())
            b.io._cur_sp = int(b.SP[0].round().item())
            a.step()
            b.step()
            n += 1
            sa, sb = state(a), state(b)
            if sa != sb:
                div = dict(step=n - 1, shipped=sa, bytecell=sb)
                break
            tot["steps_exact"] += 1
        tot["steps"] += n
        lane = b.mem.core[0]
        for k, attr in (("word_stores", "n_word_stores"), ("byte_stores", "n_byte_stores"),
                        ("byte_rows", "n_rows"), ("word_reads", "n_word_reads"),
                        ("audited_reads", "n_audited_reads"),
                        ("audited_stores", "n_audited_stores")):
            tot[k] += getattr(lane, attr)
        exit_b = int(b.AX[0].round().item()) & MASK
        good = (div is None and bool(a.halted[0]) and bool(b.halted[0])
                and exit_b == (int(expected) & MASK)
                and bytes(a.io.stdout) == bytes(b.io.stdout))
        if good:
            tot["ok"] += 1
        else:
            fails.append(dict(idx=pi, desc=desc, divergence=div, exit=exit_b,
                              expected=int(expected) & MASK,
                              halted=[bool(a.halted[0]), bool(b.halted[0])]))
        if (pi + 1) % 100 == 0:
            print(f"{pi + 1}/{len(progs)}: ok={tot['ok']} bad={len(fails)} "
                  f"steps={tot['steps']} ({time.time() - t0:.0f}s)", flush=True)
    tot.update(wall_s=round(time.time() - t0, 1), audit=bool(args.audit),
               fails=fails[:20], n_fails=len(fails),
               byte_head_reads=4 * tot["word_reads"],
               PASS=bool(tot["ok"] == len(progs) and tot["steps_exact"] == tot["steps"]
                         and (not args.audit or tot["audited_reads"] == tot["word_reads"])))
    print(json.dumps(tot, indent=1))
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        json.dump(tot, open(args.json, "w"), indent=1)
    print(f"FINAL: {tot['ok']}/{len(progs)} programs, {tot['steps_exact']}/{tot['steps']} "
          f"steps exact; {'PASS' if tot['PASS'] else 'FAIL'}")
    sys.exit(0 if tot["PASS"] else 1)


if __name__ == "__main__":
    main()
