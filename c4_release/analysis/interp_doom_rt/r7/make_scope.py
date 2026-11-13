#!/usr/bin/env python3
"""make_scope.py -- W-R7 bisection scope builder (analysis-only, no repo edits).

Builds an overlay import scope:
    <dst>/c4_min/...      (symlink farm copied from a BASE tree)
    <dst>/run_c4_min.py   (from the base tree)
with individual files REPLACED by materialized historical versions
(``git show <rev>:<path>``), so a single module can be reverted while the rest
of the tree stays put.  Symlinks keep this cheap and make the non-reverted
provenance explicit.  __pycache__ directories are pruned (never symlinked) so
nothing is ever written into the base tree.

Usage:
  python make_scope.py --dst <dir> --base <dir> [--file c4_min/x.py@REV ...]
                       [--note "..."]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

REPO = "/home/alexlitz/Documents/misc/c4_release/.claude/worktrees/agent-a0858d513c456cf10"


def sh(*cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd} -> rc={r.returncode}\n{r.stderr[:400]}")
    return r.stdout


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dst", required=True)
    p.add_argument("--base", required=True, help="base tree containing c4_min/")
    p.add_argument("--file", action="append", default=[],
                   help="<repopath>@<rev> to materialize over the base, e.g. "
                        "c4_min/pf_speculative.py@91aa67e9^")
    p.add_argument("--note", default="")
    args = p.parse_args()

    dst = args.dst
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(dst, exist_ok=True)
    replaced = {}
    for spec in args.file:
        rel, rev = spec.rsplit("@", 1)
        blob = sh("git", "-C", REPO, "show", f"{rev}:c4_release/{rel}")
        tgt = os.path.join(dst, rel)
        os.makedirs(os.path.dirname(tgt), exist_ok=True)
        with open(tgt, "w") as f:
            f.write(blob)
        base_v = os.path.join(args.base, rel)
        replaced[rel] = dict(rev=rev,
                             sha=sh("git", "-C", REPO, "rev-parse",
                                    rev).strip()[:12],
                             base_same=bool(os.path.exists(base_v) and
                                            open(base_v).read() == blob))
    # symlink farm for everything else under c4_min/ + run_c4_min.py (pycache
    # dirs pruned -- the base tree is read-only)
    src_pkg = os.path.join(args.base, "c4_min")
    dst_pkg = os.path.join(dst, "c4_min")
    os.makedirs(dst_pkg, exist_ok=True)
    n = 0
    for root, dirs, files in os.walk(src_pkg):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        rel_dir = os.path.relpath(root, src_pkg)
        tgt_dir = os.path.join(dst_pkg, rel_dir) if rel_dir != "." else dst_pkg
        os.makedirs(tgt_dir, exist_ok=True)
        for fn in files:
            s = os.path.join(root, fn)
            t = os.path.join(tgt_dir, fn)
            rel_spec = os.path.join("c4_min", rel_dir, fn) if rel_dir != "." \
                else os.path.join("c4_min", fn)
            if rel_spec in replaced or os.path.lexists(t):
                continue
            os.symlink(os.path.abspath(s), t)
            n += 1
    for top in ("run_c4_min.py", "src"):
        s = os.path.join(args.base, top)
        t = os.path.join(dst, top)
        if os.path.exists(s) and not os.path.lexists(t):
            os.symlink(os.path.abspath(s), t)
    meta = dict(base=args.base, dst=dst, replaced=replaced,
                symlinked=n, note=args.note)
    with open(os.path.join(dst, "_r7_scope.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
