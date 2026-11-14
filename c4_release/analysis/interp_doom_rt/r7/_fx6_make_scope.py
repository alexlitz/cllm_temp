#!/usr/bin/env python3
"""_fx6_make_scope.py -- FX-6 scope builder (wave-local helper; same shape as
make_scope.py but materializes the CURRENT WORKTREE's files instead of a git rev,
so uncommitted fixes can be scoped).

Usage:
  python _fx6_make_scope.py --dst <dir> [--base-worktree <dir>] \
      [--head-tree]  (symlink everything from the FX-6 worktree)
  or, to mirror W-R7's aug8_base+HEAD-swap scopes:
  python _fx6_make_scope.py --dst <dir> --base <aug8_root> --swap-from <fx6_worktree> \
      [--except isa.py ...]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil


def symlink_farm(src_pkg: str, dst_pkg: str, skip=()):
    n = 0
    for root, dirs, files in os.walk(src_pkg):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        rel_dir = os.path.relpath(root, src_pkg)
        tgt_dir = os.path.join(dst_pkg, rel_dir) if rel_dir != "." else dst_pkg
        os.makedirs(tgt_dir, exist_ok=True)
        for fn in files:
            rel = os.path.join(rel_dir, fn) if rel_dir != "." else fn
            if rel in skip:
                continue
            t = os.path.join(tgt_dir, fn)
            if os.path.lexists(t):
                continue
            os.symlink(os.path.abspath(os.path.join(root, fn)), t)
            n += 1
    return n


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dst", required=True)
    p.add_argument("--base", default=None, help="base tree containing c4_min/ (aug8)")
    p.add_argument("--swap-from", default=None, help="worktree whose c4_min/*.py replace base's")
    p.add_argument("--except", dest="except_", action="append", default=[],
                   help="rels to NOT swap (e.g. isa.py)")
    p.add_argument("--head-tree", action="store_true", help="whole scope = the FX-6 worktree")
    p.add_argument("--note", default="")
    args = p.parse_args()

    dst = args.dst
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(os.path.join(dst, "c4_min"), exist_ok=True)
    meta = {"dst": dst, "note": args.note, "swapped": [], "symlinked": 0}

    if args.head_tree:
        base = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
        n = symlink_farm(os.path.join(base, "c4_min"), os.path.join(dst, "c4_min"))
        for top in ("run_c4_min.py", "src"):
            s = os.path.join(base, top)
            if os.path.exists(s) and not os.path.lexists(os.path.join(dst, top)):
                os.symlink(os.path.abspath(s), os.path.join(dst, top))
        meta["base"] = base
        meta["symlinked"] = n
    else:
        assert args.base and args.swap_from
        n = symlink_farm(os.path.join(args.base, "c4_min"), os.path.join(dst, "c4_min"))
        for top in ("run_c4_min.py", "src"):
            s = os.path.join(args.base, top)
            if os.path.exists(s) and not os.path.lexists(os.path.join(dst, top)):
                os.symlink(os.path.abspath(s), os.path.join(dst, top))
        meta["base"] = args.base
        meta["symlinked"] = n
        skip = set(args.except_)
        src_pkg = os.path.join(args.swap_from, "c4_min")
        for root, dirs, files in os.walk(src_pkg):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            rel_dir = os.path.relpath(root, src_pkg)
            for fn in files:
                if not fn.endswith(".py"):
                    continue
                rel = os.path.join(rel_dir, fn) if rel_dir != "." else fn
                if rel in skip or not os.path.exists(os.path.join(args.base, "c4_min", rel)):
                    continue  # never ADD a HEAD-only module to an aug8 base (import-set parity)
                a = os.path.join(args.base, "c4_min", rel)
                b = os.path.join(src_pkg, rel)
                if open(a, "rb").read() == open(b, "rb").read():
                    continue
                t = os.path.join(dst, "c4_min", rel)
                if os.path.lexists(t):
                    os.remove(t)
                shutil.copyfile(b, t)
                meta["swapped"].append(rel)

    with open(os.path.join(dst, "_r7_scope.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
