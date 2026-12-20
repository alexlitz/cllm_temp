#!/usr/bin/env python3
"""Step histograms from a prof.py profile: per opcode, per function, hottest n-grams.
*[draft — AI-written, pending review]*  docs/DOOM_STEPS_OPT.md

    python analysis/doom_steps_opt/analyze.py --prof ~/c4_runs/steps_opt/prof_lean_walk7 \
        --img X.c4img --compact [--n 2,3,4,5,6] [--top 40] [--json out.json]
"""
import argparse
import bisect
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from c4_min.minparam_frames import e1m1_faithful as EF  # noqa: E402

NAMES = ["LEA", "IMM", "JMP", "JSR", "BZ", "BNZ", "ENT", "ADJ", "LEV", "LI", "LC", "SI", "SC", "PSH",
         "OR", "XOR", "AND", "EQ", "NE", "LT", "GT", "LE", "GE", "SHL", "SHR", "ADD", "SUB", "MUL",
         "DIV", "MOD", "OPEN", "READ", "CLOS", "PRTF", "MALC", "?35", "?36", "?37", "EXIT", "NOP",
         "LSEEK", "FSTAT"]


def nm(op):
    return NAMES[op] if op < len(NAMES) else {64: "GETC", 65: "PUTC"}.get(op, str(op))


def tok(op, imm):
    """n-gram token: mnemonic + a coarse immediate class (exact small constants kept)."""
    n = nm(op)
    if op == 1:                                    # IMM
        if -16 <= imm <= 16 or imm in (255, 65535, 1 << 16, 0x7fffffff):
            return f"IMM {imm}"
        return "IMM big"
    if op == 0:
        return "LEA +" if imm > 0 else "LEA -"
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prof", required=True)
    ap.add_argument("--img", required=True)
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--n", default="2,3,4,5,6,8")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    meta = json.loads(Path(a.prof + ".json").read_text())
    cnt = np.load(a.prof + ".npz")["counts"].astype(np.int64)
    prog = EF.load_program(a.img, None, a.compact)
    code = prog["code"]
    side = json.loads(Path(a.img + ".json").read_text())
    nfr = meta["counted_to"] - meta["counted_from"]
    total = int(cnt.sum())
    out = dict(profile=a.prof, frames=nfr, steps=total, steps_per_frame=total / nfr)
    print(f"{total:,} steps over {nfr} frames = {total / nfr / 1e6:.3f}M steps/frame")
    # ---- per opcode
    ops = np.array([i.op for i in code])
    byop = Counter()
    for op in np.unique(ops):
        byop[nm(int(op))] = int(cnt[ops == op].sum())
    print("\nper opcode (% of steps):")
    for k, v in byop.most_common():
        print(f"  {k:6s} {v / total * 100:6.2f}%  {v / nfr / 1e6:7.3f}M/frame")
    out["per_op"] = {k: v / nfr for k, v in byop.most_common()}
    # ---- per function (translated index -> doom index -> function)
    src = prog["src"]
    funcs = sorted((v, k) for k, v in side["funcs"].items())
    starts = [v for v, _ in funcs]
    byfn = Counter()
    stub0 = min(prog["stubs"].values())
    for i in np.nonzero(cnt)[0]:
        s = src[i]
        if s is None:
            # inserted instructions: result stubs, or the JSR after a request -> its function
            if i >= stub0:
                f = "<stubs>"
            else:
                j = i
                while src[j] is None:
                    j -= 1
                f = funcs[bisect.bisect_right(starts, src[j]) - 1][1]
        else:
            f = funcs[bisect.bisect_right(starts, s) - 1][1]
        byfn[f] += int(cnt[i])
    print("\nper function (self steps):")
    for k, v in byfn.most_common(a.top):
        print(f"  {k:28s} {v / total * 100:6.2f}%  {v / nfr / 1e6:7.3f}M/frame")
    out["per_function"] = {k: v / nfr for k, v in byfn.most_common(200)}
    # ---- n-grams: weight = min count over the window (dynamic straight-line executions)
    toks = [tok(i.op, i.imm) for i in code]
    out["ngrams"] = {}
    for n in [int(x) for x in a.n.split(",")]:
        c = Counter()
        nz = np.nonzero(cnt)[0]
        for i in nz:
            if i + n > len(code):
                continue
            w = int(cnt[i:i + n].min())
            if w:
                c[" ; ".join(toks[i:i + n])] += w
        print(f"\nhottest {n}-grams (dynamic, % of steps covered = n*w/total):")
        for k, v in c.most_common(a.top):
            print(f"  {v / nfr / 1e6:7.3f}M/frame x{n}  {n * v / total * 100:5.1f}%  {k}")
        out["ngrams"][n] = [(k, v / nfr) for k, v in c.most_common(a.top)]
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=0))


if __name__ == "__main__":
    main()
