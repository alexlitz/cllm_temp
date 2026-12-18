#!/usr/bin/env python3
"""Read-only: for every inventory row with untracked (non-ignored) files, check whether each file
exists byte-identical in minflop-canonical at the same path.  *[draft -- AI-written, pending review]*"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
inv = json.loads((HERE / "inventory_2026_12_18.json").read_text())
inv = inv["rows"] if isinstance(inv, dict) else inv
out = {}
for r in inv:
    if not r.get("untracked_count") or r.get("action_class") == "main":
        continue
    p = r["path"]
    try:
        top = subprocess.run(["git", "--no-optional-locks", "-C", p, "rev-parse", "--show-toplevel"],
                             capture_output=True, text=True, check=True).stdout.strip()
        files = subprocess.run(["git", "--no-optional-locks", "-C", p, "ls-files", "-o", "--exclude-standard",
                                "--full-name"], capture_output=True, text=True, check=True).stdout.split()
    except subprocess.CalledProcessError as e:
        out[p] = dict(error=str(e)[:200])
        continue
    same, differ, absent = [], [], []
    for f in files:
        h = subprocess.run(["git", "hash-object", str(Path(top) / f)], capture_output=True, text=True).stdout.strip()
        c = subprocess.run(["git", "--no-optional-locks", "-C", p, "rev-parse", "-q", "--verify",
                            f"minflop-canonical:{f}"], capture_output=True, text=True).stdout.strip()
        (same if c == h else differ if c else absent).append(f)
    out[p] = dict(files=len(files), in_canonical_identical=len(same), in_canonical_different=differ[:8],
                  n_different=len(differ), not_in_canonical=absent[:8], n_absent=len(absent),
                  action=r.get("action_class"))
    print(p, len(files), "same", len(same), "diff", len(differ), "absent", len(absent), absent[:3], flush=True)
(HERE / "untracked_vs_canonical.json").write_text(json.dumps(out, indent=1))
