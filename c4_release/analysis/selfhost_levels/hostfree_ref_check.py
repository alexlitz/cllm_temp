#!/usr/bin/env python3
"""Reference-VM check of the host-link-free frame compiler (c4_min/minparam_frames/selfhost_hostfree.py).
*[draft — AI-written, pending review]*

On io05b_oracle (the frame networks' reference, neural mode): the seed C0 (compiler32's compile of
selfhost_hostfree.c, loaded by the c4 loader only) compiles the three L1 programs; listing == compiler32
(code and data); the computed DLEN equals the data length; no immediate outside signed 24 bits.

    python analysis/selfhost_levels/hostfree_ref_check.py
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT.parent / "hf_release/c4-vm-minflop"))

from c4_min.minparam_frames import selfhost_hostfree as H  # noqa: E402
from c4_min.minparam_frames.selfhost_io import SRCS  # noqa: E402
from c4_min import io05b_oracle as O, io05b_link as LK, isa  # noqa: E402
from c4vm_minflop import compiler32 as C32, api as PKG  # noqa: E402


def run_compiler(code, dtok, src_bytes, max_steps=10 ** 9):
    m = O.Machine(code, "neural", dtok + LK.stdin_tokens(src_bytes, eof=True))
    n = 0
    while n < max_steps:
        st = m.step()
        n += 1
        if st["halt"] or (st["event"] and st["event"][0] == "request"):
            break
    nums = [int(x) for x in bytes(m.stdout).split()]
    nc = nums[0] if nums else 0
    return dict(steps=n, halt=bool(st["halt"]), event=st["event"], words=nums[1:1 + nc], data=nums[2 + nc:])


def main():
    assert H.SOURCE.read_text() == H.source(), "selfhost_hostfree.c is stale: rerun selfhost_hostfree.py"
    w, d = H.seed()
    code, dtok = H.load_listing(w, d)
    s32 = lambda v: v - (1 << 32) if v >= 1 << 31 else v  # noqa: E731
    big = [i for i, x in enumerate(code) if x.op == isa.IMM and not (-(1 << 23) <= s32(x.imm) < (1 << 23))]
    comp = C32.Compiler32()
    comp.compile(H.source())
    dend = comp.symbols["__data_end"].value
    rep = dict(seed_words=len(w), seed_data=len(d), imm_outside_s24=big,
               io_ops=[(i, isa.NAMES.get(x.op), x.imm) for i, x in enumerate(code) if x.op in (isa.READ, isa.PRTF)],
               data_end_addr=dend, dlen_computed=((dend - 65536) >> 2) + 4, programs={})
    ok = not big and rep["dlen_computed"] == len(d)
    for name, (src, ex) in SRCS.items():
        t = time.time()
        r = run_compiler(code, dtok, PKG.link_stdlib(src).encode())
        hw, hd = C32.compile_c(PKG.link_stdlib(src), link_stdlib=False)
        eq = r["words"] == [x & 0xFFFFFFFF for x in hw] and r["data"] == [x & 255 for x in (hd or [])]
        c2, d2 = H.load_listing(r["words"], r["data"])
        run2 = O.run(c2, "neural", d2, None, max_steps=1_000_000)
        rep["programs"][name] = dict(steps=r["steps"], halt=r["halt"], listing_eq=eq, exit=run2["exit"],
                                     expected=ex, s=round(time.time() - t, 1))
        ok = ok and r["halt"] and eq and run2["exit"] == ex
    rep["pass"] = ok
    (HERE / "results" / "hostfree_ref_check.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    print(("PROOF_RESULT: PROVEN" if ok else "PROOF_RESULT: REFUTED") + " host-free frame compiler on the reference VM")


if __name__ == "__main__":
    main()
