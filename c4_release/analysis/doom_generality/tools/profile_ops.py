#!/usr/bin/env python3
"""Dynamic opcode mix of a frame program: the executed opcode of every step, read off the native reference's
own frame tokens (FastRef writes the 35-token frames; a frame's first five tokens are PC and its four bytes),
counted per frame and mapped to the evaluator's opcode classes (gpu_frames10.classes10: moe.FAMILIES
BIT = OR XOR AND SHL SHR, CMP = EQ..GE, ADDSUB = ADD SUB, MUL, DIVMOD = DIV MOD; the control family split into
LEA IMM LEV LI LC SI PSH and CTRL_O = the rest).
*[draft -- AI-written, pending review]*

    python analysis/doom_generality/tools/profile_ops.py --img IMG.c4img --keys K.bin --frames N --compact --wordhex --out X.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from c4_min.minparam_frames import doom_e1m1 as E  # noqa: E402
from c4_min.minparam_frames import e1m1_faithful as EF  # noqa: E402
from c4_min.minparam_frames.gpu_frames10 import CTRL_SPLIT  # noqa: E402
from c4_min.minparam_frames.moe import FAMILIES  # noqa: E402

F = 35
NAMES = {0: "LEA", 1: "IMM", 2: "JMP", 3: "JSR", 4: "BZ", 5: "BNZ", 6: "ENT", 7: "ADJ", 8: "LEV", 9: "LI", 10: "LC",
         11: "SI", 12: "SC", 13: "PSH", 14: "OR", 15: "XOR", 16: "AND", 17: "EQ", 18: "NE", 19: "LT", 20: "GT", 21: "LE",
         22: "GE", 23: "SHL", 24: "SHR", 25: "ADD", 26: "SUB", 27: "MUL", 28: "DIV", 29: "MOD", 30: "OPEN", 31: "READ",
         32: "CLOS", 33: "PRTF", 38: "EXIT", 39: "NOP", 40: "LSEEK", 41: "FSTAT", 64: "GETCHAR", 65: "PUTCHAR"}


def klass(op):
    f = None
    for fam, ops in FAMILIES.items():
        if op in ops:
            f = fam
    if f is None:
        f = CTRL_SPLIT.get(op, "CTRL_O")
    return f


CLASSES = ["IMM", "LEA", "LC", "PSH", "SI", "ADDSUB", "MUL", "CMP", "LI", "CTRL_O", "LEV", "BIT", "DIVMOD", "GENERIC"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True)
    ap.add_argument("--keys", required=True)
    ap.add_argument("--frames", type=int, required=True)
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--wordhex", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=None, help="a reference checkpoint (frameKK_read.pkl): profile from there")
    ap.add_argument("--skip", type=int, default=0, help="frames to run before counting (the seeded run's first frames)")
    a = ap.parse_args()
    t0 = time.time()
    prog = E.load_program(Path(a.img), expect_sha=None, compact=a.compact)
    ops_np = np.ascontiguousarray([i.op for i in prog["code"]], np.int64)
    n_ops = len(ops_np)
    tool = E.E1M1Tool(E.read_wad(), script=EF.load_keys(a.keys))
    tool.planar = "word" if a.wordhex else False
    from c4_min.minparam_frames.frref import FastRef
    fr = FastRef(prog, tool)
    if a.ckpt:
        import pickle
        fr.load(pickle.load(open(a.ckpt, "rb"))["ref"])
    out = np.empty(F * (1 << 20) + 1, np.uint16)
    per_frame = []            # opcode histogram per frame index (frames detected so far)
    cls_of = np.zeros(256, np.int64)
    for o in range(256):
        cls_of[o] = CLASSES.index(klass(o)) if o in NAMES or o < 40 else CLASSES.index("CTRL_O")
    reqs_per_frame = []
    steps_total = 0
    hist = np.zeros(256, np.int64)
    hist_all = np.zeros(256, np.int64)
    reqs = 0
    skip = a.skip
    hist_all = np.zeros(256, np.int64)
    tot = 0
    while len(tool.frames) < a.frames + skip:
        toks, evs, halted = fr.run(1 << 20, out)
        if halted or len(toks) == 0:
            break
        n = len(toks) // F
        fr35 = toks[:n * F].reshape(n, F)
        pc = fr35[:, 1].astype(np.int64) | (fr35[:, 2].astype(np.int64) << 8) | (fr35[:, 3].astype(np.int64) << 16) | \
            (fr35[:, 4].astype(np.int64) << 24)
        # a request frame's PC field is already the next instruction (frref_finish_req): the request is at pc - 1
        pc = np.where(fr35[:, 34] == 580, pc - 1, pc)
        ok = (pc >= 0) & (pc < n_ops)
        ops = np.where(ok, ops_np[np.clip(pc, 0, n_ops - 1)], -1)
        h = np.bincount(ops[ok], minlength=256)
        hist += h
        if len(tool.frames) >= skip:
            hist_all += h
            steps_total += n
            reqs += len(evs)
        # a frame is complete when the tool detected it (inside the request handling): close the frame's histogram
        while len(per_frame) < len(tool.frames):
            per_frame.append(dict(frame=len(per_frame), steps=int(hist.sum()), ops={NAMES.get(int(o), str(int(o))): int(c)
                                                                               for o, c in enumerate(hist) if c}))
            reqs_per_frame.append(reqs)
            hist[:] = 0
            reqs = 0
    tot = hist_all.sum()
    by_cls = np.zeros(len(CLASSES), np.int64)
    for o, c in enumerate(hist_all):
        by_cls[cls_of[o]] += c
    by_op = {NAMES.get(int(o), str(int(o))): int(c) for o, c in enumerate(hist_all) if c}
    res = dict(image=a.img, image_sha256=prog["image"]["sha256"], compact=a.compact, keys=a.keys, frames=len(per_frame),
               steps_total=int(tot), steps_per_frame=[p["steps"] for p in per_frame],
               requests_per_frame=reqs_per_frame,
               opcode_counts=by_op,
               opcode_share={k: round(v / max(1, tot), 5) for k, v in by_op.items()},
               class_share={c: round(float(by_cls[i] / max(1, tot)), 5) for i, c in enumerate(CLASSES)},
               class_counts={c: int(by_cls[i]) for i, c in enumerate(CLASSES)},
               mean_step_row_cells=None, per_frame=per_frame, wall_s=round(time.time() - t0, 1))
    rec = ROOT / "analysis" / "doom_netspeed" / "results13" / "gates" / "v11static_fp32.json"
    if rec.exists():
        d = json.loads(rec.read_text())["step_cells"]
        res["step_row_cells_by_class_fp32"] = {k: v["M"] for k, v in d.items()}
        m = sum(d[c]["M"] * by_cls[i] for i, c in enumerate(CLASSES)) / max(1, tot)
        res["mean_step_row_cells"] = round(float(m), 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_frame", "opcode_counts", "class_counts")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
