#!/usr/bin/env python3
"""Call sites of a function with their executions per frame (from a prof.py profile).
*[draft — AI-written, pending review]*
    python analysis/doom_steps_opt/callers.py --img X.c4img --prof P --fn c4_memcpy --compact
"""
import argparse
import bisect
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[1] / "analysis" / "browser_doom"))
from c4_min.minparam_frames import doom_e1m1 as E  # noqa: E402
from c4_min.minparam_frames import e1m1_faithful as EF  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True)
    ap.add_argument("--prof", required=True)
    ap.add_argument("--fn", required=True)
    ap.add_argument("--compact", action="store_true")
    a = ap.parse_args()
    side = json.loads(Path(a.img + ".json").read_text())
    funcs = sorted((v, k) for k, v in side["funcs"].items())
    starts = [v for v, _ in funcs]
    target = side["funcs"][a.fn]
    prog = EF.load_program(a.img, None, a.compact)
    src = prog["src"]
    meta = json.loads(Path(a.prof + ".json").read_text())
    nfr = meta["counted_to"] - meta["counted_from"]
    c = np.load(a.prof + ".npz")["counts"]
    cnt = {src[i]: int(c[i]) for i in range(len(src)) if src[i] is not None}
    code, _d, _a, _h = E.load_c4img(Path(a.img))
    rows = []
    for i, (op, imm) in enumerate(code):
        if op == 3 and imm == target and cnt.get(i, 0):
            rows.append((cnt[i] / nfr, funcs[bisect.bisect_right(starts, i) - 1][1], i))
    for k, f, i in sorted(rows, reverse=True):
        print(f"{k:10.1f}/frame  {f}  @{i}")


if __name__ == "__main__":
    main()
