#!/usr/bin/env python3
"""Regression: LiteHost.after_output vs the serial common.Host.after_output on
frame-shaped lines that are not valid hex (proof job ca-verify-e1m1-fromhex-cex, branch
proof/complete-all-verify, analysis/proof_ca_verify/e1m1/fromhex_cex.py).

Hole: Host hashes a frame line with bytes.fromhex(line.decode("ascii")) and RAISES on a
line that is >= 100000 bytes with a lowercase-hex 64-byte prefix but is not valid hex
(the serial run aborts); LiteHost counted a frame and went on.  Fix (e1m1_verify.py):
LiteHost tracks the incremental fromhex state hx of the current line (part of the seam
state) and raises the same ValueError; doom_verify.verify_round turns an exception of a
lane's I/O dispatch into a failed check C4_io_abort at that step (that step and the
rest of the lane are never accepted).

Checks (real classes, real constants):
  H1 on each line below, Host and LiteHost both raise, or both count the same frames:
     the fromhex_cex cases (non-hex tail, odd length, valid control) + whitespace-separated
     valid hex, uppercase hex, a non-ASCII byte, a space inside a pair; fed whole and in
     two pieces with a SEAM (LiteHost rebuilt from its state) between them.
  H2 end to end on fp64 lanes (E1LaneVerifier.verify_round): program IMM 10; PSH;
     PUTCHAR; HALT, seeded with a host seam state whose current line is frame-shaped
     (100000 bytes, prefix '0'*64): the newline the lane prints completes it.
       invalid line (hx=2)  -> rejected at step 2 with C4_io_abort (prefix 2)
       valid line (hx=0)    -> accepted 4/4 with frames 0 -> 1 in the end ext
PROOF_RESULT: PROVEN iff H1 and H2 hold (TEST).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CR = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
REPO = os.path.dirname(CR)
DOOM = os.path.join(CR, "analysis", "speculation_all", "doom")
DI = os.path.join(CR, "c4_min", "doom_indefinite")
sys.path.insert(0, os.path.join(REPO, "hf_release", "c4-vm-minflop"))
for p in (DOOM, os.path.join(DOOM, "vendor"), DI):
    sys.path.insert(0, p)
os.environ.setdefault("OMP_NUM_THREADS", "1")

import common as C          # noqa: E402
import e1m1_verify as E     # noqa: E402

MASK = 0xFFFFFFFF


def host_run(line):
    buf = bytearray()
    h = C.Host(buf)
    buf.extend(line)
    try:
        h.after_output()
        return ("ok", h.frames)
    except ValueError:
        return ("raised", None)


def lite_run(line, split=None):
    lt = E.LiteHost()
    buf = bytearray()
    try:
        if split is None:
            buf.extend(line)
            lt.after_output(buf)
        else:
            buf.extend(line[:split])
            lt.after_output(buf)
            lt = E.LiteHost(lt.state(buf))           # SEAM: next lane from the state
            buf = bytearray(line[split:])
            lt.after_output(buf)
        return ("ok", lt.frames)
    except ValueError:
        return ("raised", None)


def h1():
    cases = {"non-hex tail": b"0" * 64 + b"g" * 99936 + b"\n",
             "odd length": b"0" * 100001 + b"\n",
             "valid frame": b"0" * 100000 + b"\n",
             "valid, whitespace between pairs": b"0" * 64 + b" 00" * 40000 + b"\n",
             "valid, uppercase digits": b"0" * 64 + b"AF" * 50000 + b"\n",
             "non-ASCII byte": b"0" * 64 + b"\xff" + b"0" * 99999 + b"\n",
             "space inside a pair": b"0" * 64 + b"0 0" + b"0" * 99999 + b"\n",
             "short non-hex line (not a frame)": b"0" * 64 + b"g\n"}
    ok, rows = True, []
    for k, line in cases.items():
        want = host_run(line)
        got = [lite_run(line)] + [lite_run(line, s) for s in (1, 64, 65, 50001, len(line) - 1)]
        good = all(g == want for g in got)
        ok &= good
        rows.append((k, want, got[0], good))
    return ok, rows


def h2():
    import numpy as np
    import torch
    torch.set_num_threads(1)
    import run_machine_bc as RB
    from c4vm_minflop import isa
    tcode = [(isa.IMM, 10), (isa.PSH, 0), (E.PUTCHAR, 1), (isa.HALT, 0)]
    RB.use_machine("fp64")
    vm, _ref = RB.build(tcode, b"\0", mem="shim")
    pages0 = {k: bytes(v) for k, v in vm.mem.core[0].snapshot_nonzero().items()}
    regs0 = tuple(int(x) for x in RB.ADAPTER.regs(vm))
    ser = []
    for _ in range(4):
        vm.io._cur_sp = RB.ADAPTER.regs(vm)[2]
        vm.step()
        ser.append(tuple(int(x) & MASK for x in RB.ADAPTER.regs(vm)))
    assert bytes(vm.io.stdout) == b"\n", vm.io.stdout
    states = np.array(ser, dtype=np.int64)
    base = E.LiteHost().state(b"")
    out = {}
    for name, hx in (("invalid", 2), ("valid", 0)):
        hs = base[:4] + (100000, b"0" * 64, b"", hx)
        ext0 = ((), 3, hs)
        lv = E.E1LaneVerifier(tcode, 2, 8)
        probe = [dict(delta={}, ext=ext0, out=b"\n")]
        lv.verify_round({k: bytearray(v) for k, v in pages0.items()}, regs0, ext0, states,
                        probe, ext0)
        delta = dict(lv.mem.own[0])                   # the lane's own PSH store
        if hx == 0:
            lt = E.LiteHost(hs)
            b = bytearray(b"\n")
            lt.after_output(b)
            end = ((), 3, lt.state(b))
        else:
            end = ext0
        lv2 = E.E1LaneVerifier(tcode, 2, 8)
        r = lv2.verify_round({k: bytearray(v) for k, v in pages0.items()}, regs0, ext0, states,
                             [dict(delta=delta, ext=ext0, out=b"\n")], end)
        out[name] = dict(prefix=r["prefix"], n=r["n"], why=r["why"],
                         frames_end=end[2][2])
    ok = (out["invalid"]["prefix"] == 2 and out["invalid"]["why"]
          and out["invalid"]["why"]["check"] == "C4_io_abort"
          and out["valid"]["prefix"] == 4 and out["valid"]["why"] is None
          and out["valid"]["frames_end"] == 1)
    return ok, out


def main():
    ok1, rows = h1()
    for r in rows:
        print("H1", r)
    ok2, out = h2()
    print("H2", out)
    if ok1 and ok2:
        print("PROOF_RESULT: PROVEN LiteHost == Host on 8 frame-shaped/control lines (raise or "
              "same frame count, whole and across seams); lanes reject a newline completing a "
              "non-hex frame line with C4_io_abort at that step, accept the valid one "
              "(frames 0 -> 1)")
        return 0
    print(f"PROOF_RESULT: REFUTED H1={ok1} H2={ok2} {out}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
