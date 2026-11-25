#!/usr/bin/env python3
"""EXPECTED REFUTED.  Claim under test: LiteHost.after_output (e1m1_verify.py) and the
serial common.Host.after_output agree on EVERY output stream.

They do not on a "frame-shaped" line (>= 100000 bytes, first 64 bytes lowercase hex)
that is not decodable hex: the serial Host hashes the frame with bytes.fromhex and
raises ValueError (the serial run aborts), LiteHost counts a frame and goes on
(frames += 1, owed += next batch).  Real classes, real constants.  The recorded E1M1
runs are outside this case: e1m1_verify.frame_hashes applies the same bytes.fromhex to
every frame line of the VERIFIED stream, and it completed for all 12 frames
(results/e1m1_boot_12frames_w7.json); the claim of host_equiv.py excludes it.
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
import common as C          # noqa: E402
import e1m1_verify as E     # noqa: E402


def run(line):
    buf = bytearray()
    h = C.Host(buf)
    buf.extend(line)
    try:
        h.after_output()
        hs = ("ok", h.frames)
    except ValueError as e:
        hs = ("raised", str(e)[:60])
    lb = bytearray(line)
    lt = E.LiteHost()
    lt.after_output(lb)
    return hs, lt.frames


def main():
    cases = {"non-hex tail": b"0" * 64 + b"g" * 99936 + b"\n",
             "odd length": b"0" * 100001 + b"\n",
             "control (valid frame)": b"0" * 100000 + b"\n"}
    res = {k: run(v) for k, v in cases.items()}
    for k, v in res.items():
        print(k, v)
    bad = [k for k, (hs, lf) in res.items() if hs[0] == "raised" and lf == 1]
    ctrl = res["control (valid frame)"] == (("ok", 1), 1)
    if bad and ctrl:
        print(f"PROOF_RESULT: REFUTED Host.after_output raises ValueError (serial run aborts) "
              f"where LiteHost counts a frame, on: {bad}; valid-frame control agrees")
        return 1
    print(f"PROOF_RESULT: INCONCLUSIVE {res}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
