#!/usr/bin/env python3
"""Disassemble one function of an image with its per-instruction step counts (per frame).
*[draft — AI-written, pending review]*

    python analysis/doom_steps_opt/disasm.py --img X.c4img --prof P --fn R_DrawSpan [--compact]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from analyze import nm  # noqa: E402
from c4_min.minparam_frames import e1m1_faithful as EF  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True)
    ap.add_argument("--prof", default=None)
    ap.add_argument("--fn", required=True)
    ap.add_argument("--compact", action="store_true")
    a = ap.parse_args()
    side = json.loads(Path(a.img + ".json").read_text())
    starts = sorted(side["funcs"].values())
    s = side["funcs"][a.fn]
    e = starts[starts.index(s) + 1]
    prog = EF.load_program(a.img, None, a.compact)
    src = prog["src"]
    cnt = None
    nfr = 1
    if a.prof:
        meta = json.loads(Path(a.prof + ".json").read_text())
        nfr = meta["counted_to"] - meta["counted_from"]
        c = np.load(a.prof + ".npz")["counts"]
        cnt = {src[i]: int(c[i]) for i in range(len(src)) if src[i] is not None}
    from build_interactive_image import decode  # noqa
    from c4_min.minparam_frames import doom_e1m1 as E
    code, _d, _a, _h = E.load_c4img(Path(a.img))
    tot = 0
    for i in range(s, e):
        op, imm = code[i]
        k = cnt.get(i, 0) / nfr if cnt else 0
        tot += k
        print(f"{i:7d} {k:10.0f}  {nm(op):5s} {imm if op in (0, 1, 2, 3, 4, 5, 6, 7) else ''}")
    print(f"total {tot:,.0f} steps/frame")


if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parents[1] / "analysis" / "browser_doom"))
    main()
