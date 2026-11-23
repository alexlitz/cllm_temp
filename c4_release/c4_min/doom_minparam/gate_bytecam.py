#!/usr/bin/env python3
"""gate_bytecam.py — the small-program gate for the byte-coherent CAM view shim.

A C program that does exactly what the value-per-slot memory cannot: read BYTES
from a file and load them back as WORDS (aligned and unaligned), patch single
bytes inside words, store unaligned words over existing bytes, re-read a file
range over existing words, and read fstat's word.  It is compiled with the same
compiler/ABI as the Doom bytecode (c4vm32, 8-byte stack slots), then:

  1. NATIVE ORACLE: ``c4vm32.C4VM32`` runs the compiled program -> stdout, exit
     code, and its memory bytes.
  2. SHIMMED MACHINE: the program is ABI-translated (translate.py) and run on
     the shipped machine (--machine fp64|fp32) with the shim, in lockstep with the independent
     plain-bytes reference (PC/AX/SP/BP/halt every step).  PASS requires:
     no lockstep divergence, stdout == oracle stdout, exit == oracle exit, and
     every heap+data byte == the oracle's.
  3. NEGATIVE CONTROL: the same translated program on the UNSHIMMED package
     machine.  Its stdout must DIFFER from the oracle's (otherwise this gate
     would not be testing the hazard).

Run anywhere (writes its probe file into a temp dir):
    PYTHONHASHSEED=0 python gate_bytecam.py --json gate.json
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
C4R = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, C4R)
sys.path.insert(0, os.path.join(C4R, "c4_min", "doom_nameeq_work"))

import run_machine_bc as BC  # noqa: E402
import bytecam  # noqa: E402
from translate import translate_doom  # noqa: E402

_argv = sys.argv
sys.argv = [_argv[0]]
import profile_title as PT  # noqa: E402  (DoomCompiler, decode, compute_argc)
sys.argv = _argv
O = PT.c4vm

PROBE = bytes([0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18,
               0x99, 0xA0, 0xB1, 0xC2, 0xD3, 0xE4, 0xF5, 0x06,
               0x21, 0x43, 0x65, 0x87, 0xA9, 0xCB, 0xED, 0x0F])

PROGRAM = r'''
int main() {
    char *buf; int *p; char *q; int fd; int n; int s; int i; int *st;
    buf = malloc(64);
    fd = open("probe.bin", 0);
    n = read(fd, buf, 16);
    p = buf;      printf("n=%d w0=%x\n", n, *p);
    p = buf + 4;  printf("w1=%x\n", *p);
    p = buf + 8;  printf("w2=%x w2d=%d\n", *p, *p);
    p = buf + 1;  printf("u1=%x\n", *p);
    p = buf + 2;  printf("u2=%x\n", *p);
    p = buf + 3;  printf("u3=%x\n", *p);
    q = buf + 9;  *q = 171;
    p = buf + 8;  printf("patched w2=%x\n", *p);
    q = buf + 9;  printf("c9=%d\n", *q);
    p = buf + 6;  *p = 287454020;
    p = buf + 4;  printf("after SI@6 w1=%x\n", *p);
    p = buf + 8;  printf("after SI@6 w2=%x\n", *p);
    q = buf + 7;  printf("c7=%d\n", *q);
    q = buf + 6;  printf("c6=%d\n", *q);
    lseek(fd, 2, 0);
    n = read(fd, buf + 3, 5);
    p = buf;      printf("reread n=%d w0=%x\n", n, *p);
    p = buf + 4;  printf("reread w1=%x\n", *p);
    n = read(fd, buf + 16, 17);
    p = buf + 16; printf("tail n=%d w4=%x\n", n, *p);
    p = buf + 20; printf("w5=%x\n", *p);
    p = buf + 24; printf("w6=%x\n", *p);
    p = buf + 28; printf("w7=%x\n", *p);
    st = malloc(64);
    fstat(fd, st);
    printf("size=%d\n", *st);
    close(fd);
    s = 0; i = 0;
    while (i < 29) {
        p = buf + i;
        s = s * 31 + *p;
        i = i + 1;
    }
    printf("sum=%x\n", s);
    i = 0;
    while (i < 8) {
        q = buf + 32 + i;
        *q = 200 + i * 7;
        i = i + 1;
    }
    p = buf + 32; printf("built lo=%x\n", *p);
    p = buf + 36; printf("built hi=%x\n", *p);
    p = buf + 33; *p = *p + 1;
    q = buf + 32; printf("c32=%d\n", *q);
    q = buf + 33; printf("c33=%d\n", *q);
    q = buf + 37; printf("c37=%d\n", *q);
    return s;
}
'''


def compile_program():
    stdlib = open(os.path.join(C4R, "src", "stdlib", "memory.c4")).read()
    bc, data = PT.DoomCompiler().compile(PROGRAM + "\n" + stdlib)
    code = PT.decode(bc)
    return code, bytes(data), PT.compute_argc(code)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    ap.add_argument("--machine", choices=("fp64", "fp32"), default="fp64")
    args = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    adapter = BC.use_machine(args.machine)

    work = tempfile.mkdtemp(prefix="bytecam_gate_")
    os.chdir(work)
    open("probe.bin", "wb").write(PROBE)

    code, data, argc_at = compile_program()
    ops = sorted({op for op, _ in code})

    # 1. native oracle
    m = O.C4VM32(list(code), data)
    m.run(max_cycles=2_000_000, syscall_argc=argc_at)
    assert m.halted, "oracle did not halt"
    o_out, o_exit = bytes(m.stdout), m.exit_code & 0xFFFFFFFF
    print("NATIVE ORACLE stdout:\n" + o_out.decode("latin-1"))

    # 2. shimmed machine, lockstep vs the plain-bytes reference
    tcode, src = translate_doom(code, argc_at)
    vm, ref = BC.build(tcode, data, mem="shim")
    res = BC.lockstep(vm, ref, tcode, src, mem="shim", max_steps=2_000_000,
                      max_wall=0, mem_check_every=500, log_every=0,
                      json_path=None, meta={})
    s_out = bytes(vm.io.stdout)
    s_exit = adapter.regs(vm)[1] & 0xFFFFFFFF
    # heap+data bytes vs the NATIVE oracle (stack excluded: different ABI)
    pages = vm.mem.core[0].pages
    mism = 0
    lim = 0x0F000000 >> bytecam.PAGE_BITS
    for k in range(lim):
        base = k << bytecam.PAGE_BITS
        ob = bytes(m.mem[base:base + bytecam.PAGE])
        mb = bytes(pages[k]) if k in pages else bytes(bytecam.PAGE)
        if ob != mb:
            mism += sum(1 for x, y in zip(ob, mb) if x != y)
    shim_pass = (res["ok"] and res["halted"] == [True, True]
                 and s_out == o_out and s_exit == o_exit and mism == 0)

    # 3. negative control: the unshimmed package machine
    vm0, ref0 = BC.build(tcode, data, mem="slot")
    steps0 = 0
    while not bool(vm0.halted[0]) and steps0 < 2_000_000:
        vm0.io._cur_sp = adapter.regs(vm0)[2]
        vm0.step()
        steps0 += 1
    n_out = bytes(vm0.io.stdout)
    n_exit = adapter.regs(vm0)[1] & 0xFFFFFFFF
    o_lines = o_out.split(b"\n")
    n_lines = n_out.split(b"\n")
    differing = sum(1 for a, b in zip(o_lines, n_lines) if a != b) \
        + abs(len(o_lines) - len(n_lines))
    control_discriminates = n_out != o_out
    print("UNSHIMMED machine stdout (negative control):\n"
          + n_out.decode("latin-1"))

    out = dict(
        machine=adapter.name,
        package_root=getattr(adapter, "package_root", None),
        shim_wall_s=res.get("wall_s"), shim_steps_per_s=res.get("verified_steps_per_s"),
        program_instructions=len(code), translated_instructions=len(tcode),
        opcodes_used=ops, oracle_steps=m.cycle,
        oracle_stdout_sha256=hashlib.sha256(o_out).hexdigest()[:16],
        oracle_stdout_lines=len(o_lines) - 1, oracle_exit=o_exit,
        shim=dict(
            lockstep_translated_steps=res["translated_steps_verified"],
            lockstep_divergence=res["divergence"],
            compared_each_step="PC, AX, SP, BP, halt",
            mem_checks_equal=f"{res['mem_checks_equal']}/{res['mem_checks']}",
            final_memory_equal_reference=res["final_memory_equal"],
            reads=len(res["reads"]), halted=res["halted"],
            stdout_equal_oracle=s_out == o_out, exit_equal_oracle=s_exit == o_exit,
            exit=s_exit, heap_data_byte_mismatches_vs_oracle=mism,
            cells=res.get("cells"), cell_invariant=res.get("cell_invariant"),
            word_stores=res.get("shim_word_stores"),
            byte_stores=res.get("shim_byte_stores"),
            cell_refreshes=res.get("shim_cell_refreshes"),
            PASS=bool(shim_pass)),
        negative_control_unshimmed=dict(
            steps=steps0, halted=bool(vm0.halted[0]),
            stdout_equal_oracle=n_out == o_out,
            stdout_lines_differing=differing, exit=n_exit,
            exit_equal_oracle=n_exit == o_exit,
            discriminates=bool(control_discriminates)),
        GATE_PASS=bool(shim_pass and control_discriminates))
    print(json.dumps(out, indent=1))
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1)
    print("GATE " + ("PASS" if out["GATE_PASS"] else "FAIL"))
    sys.exit(0 if out["GATE_PASS"] else 1)


if __name__ == "__main__":
    main()
