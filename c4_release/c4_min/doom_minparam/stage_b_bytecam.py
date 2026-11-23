#!/usr/bin/env python3
"""stage_b_bytecam.py — tie the machine's lockstep reference to the oracle-gated
shim model over the WHOLE program.

  M2 = bytecam.ShimModelM2  (doom ABI; gated step-for-step against the native
       c4vm32 oracle by stage_a_bytecam.py)
  M3 = bytecam.FlatM3       (machine ABI on the TRANSLATED stream, plain bytes;
       the reference run_machine_bc.py locks the real machine to)

Lockstep at every doom source instruction: (doom index, AX, BP) must be equal
(inserted translation ops are drained between source steps; SP is not compared
because inside a call the translated frame holds the return address one 4-byte
slot lower than the doom ABI until the return landing pad runs).  At the end:
halt state, exit code, stdout bytes, and every heap+data byte (below the
stack) equal; total translated-step count reported.

Run from a directory containing doom1.wad:
    PYTHONHASHSEED=0 python stage_b_bytecam.py --json out.json
"""
import argparse
import hashlib
import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bytecam  # noqa: E402
from translate import translate_doom  # noqa: E402

STACK_LO = 0x0F000000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200_000_000)
    ap.add_argument("--pkl", default="/home/alexlitz/Documents/misc/c4_release/"
                    "c4_release/c4_min/doom_nameeq_work/_doom_bytecode.pkl")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    d = pickle.load(open(args.pkl, "rb"))
    code, data, argc_at = d["code"], d["data"], d["argc_at"]
    tcode, src = translate_doom(code, argc_at)
    ShimModelM2, _F2, FlatM3 = bytecam.make_replicas()
    m2 = ShimModelM2(list(code), bytes(data))
    m3 = FlatM3(tcode, bytes(data), stack_top=m2.sp)

    t0 = time.time()
    n = 0
    tsteps = 0
    ntc = len(tcode)
    res = {"ok": False}
    while n < args.steps and not (m2.halted or m3.halted):
        i2, a2 = m2.step(argc_at)
        while True:
            i3, a3 = m3.step(None)
            tsteps += 1
            s = src[i3]
            if s is not None:
                while not m3.halted and m3.pc < ntc and src[m3.pc] is None:
                    m3.step(None)
                    tsteps += 1
                break
        if (s, a3) != (i2, a2) or m2.bp != m3.bp:
            print(f"DIVERGENCE at doom step {n}: model idx {i2} ax {a2:#x} "
                  f"sp {m2.sp:#x} bp {m2.bp:#x} | translated src {s} ax {a3:#x} "
                  f"sp {m3.sp:#x} bp {m3.bp:#x}")
            res.update(divergence_doom_step=n)
            if args.json:
                json.dump(res, open(args.json, "w"), indent=1)
            sys.exit(1)
        n += 1
        if n % 5_000_000 == 0:
            print(f"  doom step {n} (translated {tsteps}) {time.time() - t0:.0f}s",
                  flush=True)
    so2, so3 = bytes(m2.stdout), bytes(m3.stdout)
    p2 = {k: v for k, v in m2.bc.snapshot_nonzero().items()
          if k < (STACK_LO >> bytecam.PAGE_BITS)}
    p3 = {k: v for k, v in m3.flat.snapshot_nonzero().items()
          if k < (STACK_LO >> bytecam.PAGE_BITS)}
    fb = None
    for ln in so3.split(b"\n"):
        if len(ln) >= 100000:
            fb = hashlib.sha256(ln + b"\n").hexdigest()[:8]
    res.update(
        ok=(so2 == so3 and p2 == p3 and m2.halted == m3.halted
            and m2.exit_code == m3.exit_code),
        doom_steps=n, translated_steps=tsteps,
        translated_per_doom=round(tsteps / max(1, n), 4),
        compared_each_doom_step="(doom index, AX, BP)",
        halted=[m2.halted, m3.halted], exit_code=[m2.exit_code, m3.exit_code],
        stdout_bytes=[len(so2), len(so3)], stdout_equal=so2 == so3,
        stdout_sha256=hashlib.sha256(so3).hexdigest()[:16],
        framebuffer_line_sha256_with_newline=fb,
        heap_data_pages_equal=p2 == p3, heap_data_nonzero_pages=len(p3),
        wall_s=round(time.time() - t0, 1))
    print(json.dumps(res, indent=1))
    if args.json:
        json.dump(res, open(args.json, "w"), indent=1)
    print("OK" if res["ok"] else "FAIL")
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
