#!/usr/bin/env python3
"""doom_steps_opt/build.py with the session-length patches registered (sl_patches.py); `fin1c=auto` reads
screens[0] from a first build with fin1 in its place (the same rule as build.py's finc=auto).
*[draft -- AI-written, pending review]*

    build_sl.py --src ../doom_steps_opt/images/doom_fidelity.c --patches out,mem,loop \
        --hot cmr4,finx,fin1,fdiv,fmul,planes,segclip,lhdr,noprecache --opt 2 --out X.c4img
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "doom_steps_opt"))
import build as B  # noqa: E402
import sl_patches  # noqa: E402,F401


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--patches", default="out,mem,loop")
    ap.add_argument("--opt", type=int, default=0)
    ap.add_argument("--hot", default="")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    hot = tuple(x for x in a.hot.split(",") if x)
    pat = [p for p in a.patches.split(",") if p]
    for auto, plain in (("finc=auto", None), ("fin1c=auto", "fin1")):
        if auto in hot:
            first = tuple(plain if x == auto else x for x in hot if not (x == auto and plain is None))
            first = tuple(x for x in first if x not in ("finc=auto", "fin1c=auto"))
            if plain and plain not in first:
                first = first + (plain,)
            B.build(a.src, pat, a.out, a.opt, (), first, "")
            fb = B.screens0(a.out)
            hot = tuple((auto.split("=")[0] + "=%d" % fb) if x == auto else x for x in hot)
    r = dict(B.build(a.src, pat, a.out, a.opt, (), hot, ""))
    r.pop("funcs")
    r.pop("opt_stats", None)
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
