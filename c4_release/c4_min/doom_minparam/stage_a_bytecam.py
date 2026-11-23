#!/usr/bin/env python3
"""stage_a_bytecam.py — memory-model stage A, rerun WITH the byte-coherent shim
model on a window that actually contains file READs.

Lockstep, one doom instruction at a time:
  M1 = the native c4vm32 oracle (flat bytearray memory);
  M2 = bytecam.ShimModelM2 — the same doom-ABI interpreter as m2_probe, but
       every memory read returns ONE cell of the shim's cell model
       (bytecam.ByteCells: byte ground truth + composed overlapping cells),
       i.e. exactly what the shimmed machine's CAM read returns.
Compared every step: (instruction index, AX).  At the end: stdout bytes, the
syscall census of the window, the cell invariant, and byte-equality of all
memory below the stack against the oracle's bytearray (the stack is excluded:
the oracle stores return addresses as byte offsets, the replica as indices).

Run from a directory containing doom1.wad:
    PYTHONHASHSEED=0 python stage_a_bytecam.py --steps 11000000 --json out.json
"""
import argparse
import collections
import hashlib
import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m2_probe  # noqa: E402
import bytecam  # noqa: E402

O = m2_probe.O
NAMES = {30: "OPEN", 31: "READ", 32: "CLOS", 33: "PRTF", 40: "LSEEK",
         41: "FSTAT", 64: "GETCHAR", 65: "PUTCHAR"}
STACK_LO = 0x0F000000          # everything below is data + heap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=11_000_000)
    ap.add_argument("--pkl", default="/home/alexlitz/Documents/misc/c4_release/"
                    "c4_release/c4_min/doom_nameeq_work/_doom_bytecode.pkl")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    d = pickle.load(open(args.pkl, "rb"))
    code, data, argc_at = d["code"], d["data"], d["argc_at"]
    ShimModelM2, _FlatM2, _FlatM3 = bytecam.make_replicas()

    m1 = O.C4VM32(list(code), bytes(data))
    m2 = ShimModelM2(list(code), bytes(data))

    census = collections.Counter()
    read_bytes = [0]
    events = []
    orig = m2.syscall

    def counting(op, argv):
        r = orig(op, argv)
        census[NAMES.get(op, op)] += 1
        if op == 31:
            read_bytes[0] += r if r != m2_probe.MASK else 0
            events.append({"doom_step": m2.cycle, "op": "READ",
                           "buf": argv[1], "n": argv[2], "ret": r})
        return r
    m2.syscall = counting

    t0 = time.time()
    result = {"steps_requested": args.steps, "ok": False}
    step = 0
    for step in range(args.steps):
        if m1.halted or m2.halted:
            print(f"halted at step {step}: oracle={m1.halted} model={m2.halted}")
            break
        i1 = m1.pc >> 3
        m1.run(max_cycles=m1.cycle + 1, syscall_argc=argc_at)
        a1 = m1.ax
        i2, a2 = m2.step(argc_at)
        if (i1, a1) != (i2, a2):
            print(f"DIVERGENCE at step {step}: oracle (idx {i1}, ax {a1:#x}) "
                  f"vs shim-model (idx {i2}, ax {a2:#x})")
            for j in range(max(0, i2 - 3), i2 + 3):
                op, imm = code[j]
                print(f"   [{j}] op={op} imm={imm}")
            result.update(divergence_step=step, oracle=[i1, a1], model=[i2, a2])
            if args.json:
                json.dump(result, open(args.json, "w"), indent=1)
            sys.exit(1)
        if step % 500000 == 0:
            print(f"  step {step}: idx {i2} ax {a2:#x} reads {census['READ']} "
                  f"({read_bytes[0]} B) {time.time() - t0:.0f}s", flush=True)
    else:
        step = args.steps
    n = step
    dt = time.time() - t0

    so1, so2 = bytes(m1.stdout), bytes(m2.stdout)
    # memory: every byte below the stack, model ground truth vs oracle bytearray
    mism = 0
    checked = 0
    pages = m2.bc.pages
    lim_page = STACK_LO >> bytecam.PAGE_BITS
    for k in range(lim_page):
        base = k << bytecam.PAGE_BITS
        ob = bytes(m1.mem[base:base + bytecam.PAGE])
        mb = bytes(pages[k]) if k in pages else bytes(bytecam.PAGE)
        checked += bytecam.PAGE
        if ob != mb:
            mism += sum(1 for x, y in zip(ob, mb) if x != y)
    ncells = m2.bc.check_invariant()
    result.update(
        ok=(so1 == so2 and mism == 0), steps_verified=n, wall_s=round(dt, 1),
        compared_each_step="(instruction index, AX)",
        syscall_census=dict(census), read_bytes_total=read_bytes[0],
        read_events=events[:12],
        stdout_bytes=[len(so1), len(so2)], stdout_equal=so1 == so2,
        stdout_sha256=hashlib.sha256(so1).hexdigest()[:16],
        heap_data_bytes_compared=checked, heap_data_byte_mismatches=mism,
        cells=ncells, cell_invariant="holds",
        word_stores=m2.bc.n_word_stores, byte_stores=m2.bc.n_byte_stores,
        cell_refreshes=m2.bc.n_cell_refreshes)
    print(json.dumps(result, indent=1))
    if args.json:
        json.dump(result, open(args.json, "w"), indent=1)
    print(("OK" if result["ok"] else "FAIL")
          + f": {n} steps, (idx,AX) identical every step; stdout equal="
          f"{so1 == so2}; heap+data byte mismatches={mism}")
    sys.exit(0 if result["ok"] else 1)


if __name__ == "__main__":
    main()
