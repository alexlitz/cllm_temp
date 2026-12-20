#!/usr/bin/env python3
"""Steps per pixel from a prof.py profile: pixels written per frame by each drawer (its executed SC
instructions) and the drawer's steps per frame; plus the frame total per framebuffer pixel (64,000).
*[draft — AI-written, pending review]*  docs/DOOM_STEPS_OPT.md §9

    python analysis/doom_steps_opt/pixels.py --img X.c4img --prof P [--json out.json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[1] / "analysis" / "browser_doom"))
from c4_min.minparam_frames import doom_e1m1 as E  # noqa: E402
from c4_min.minparam_frames import e1m1_faithful as EF  # noqa: E402

DRAWERS = ("R_DrawSpan", "R_DrawColumn", "V_DrawPatch", "R_DrawMaskedColumn")
SC = 12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True)
    ap.add_argument("--prof", required=True)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    side = json.loads(Path(a.img + ".json").read_text())
    starts = sorted(side["funcs"].values())
    prog = EF.load_program(a.img, None, True)
    src = prog["src"]
    meta = json.loads(Path(a.prof + ".json").read_text())
    nfr = meta["counted_to"] - meta["counted_from"]
    c = np.load(a.prof + ".npz")["counts"]
    cnt = {src[i]: int(c[i]) for i in range(len(src)) if src[i] is not None}
    code, _d, _a, _h = E.load_c4img(Path(a.img))
    total = int(c.sum()) / nfr
    out = dict(image=side["sha256"][:8], frames=nfr, steps_per_frame=total, steps_per_fb_pixel=total / 64000)
    for fn in DRAWERS:
        if fn not in side["funcs"]:
            continue
        s = side["funcs"][fn]
        e = starts[starts.index(s) + 1]
        steps = sum(cnt.get(i, 0) for i in range(s, e)) / nfr
        px = sum(cnt.get(i, 0) for i in range(s, e) if code[i][0] == SC) / nfr
        out[fn] = dict(pixels=px, steps=steps, steps_per_pixel=steps / px if px else None)
    print(json.dumps(out, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
