#!/usr/bin/env python3
"""Downgrade 'safe to remove' rows of docs/WORKTREE_INVENTORY_2026_12_18.md whose untracked result files
are not in minflop-canonical (untracked_vs_canonical.json), and add the headline split.
*[draft -- AI-written, pending review]*"""
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOC = HERE.parents[1] / "docs/WORKTREE_INVENTORY_2026_12_18.md"
inv = json.loads((HERE / "inventory_2026_12_18.json").read_text())
rows = inv["rows"] if isinstance(inv, dict) else inv
unt = json.loads((HERE / "untracked_vs_canonical.json").read_text())
home = os.path.expanduser("~")
REPO = home + "/Documents/misc/c4_release"


def short(p):
    if p.startswith(REPO + "/.claude/worktrees/"):
        return ".claude/worktrees/" + p[len(REPO + "/.claude/worktrees/"):]
    return p.replace(home, "~", 1)


lines = DOC.read_text().splitlines()
held, gb_held, gb_clean, n_clean = [], 0, 0, 0
for r in rows:
    if r["action_class"] != "safe":
        continue
    x = unt.get(r["path"], {})
    n = x.get("n_absent", 0) + x.get("n_different", 0)
    if not n:
        gb_clean += r["size_b"]
        n_clean += 1
        continue
    gb_held += r["size_b"]
    ex = (x.get("not_in_canonical") or []) + (x.get("in_canonical_different") or [])
    ex = [e.replace("c4_release/", "", 1) for e in ex[:2]]
    held.append(short(r["path"]))
    key = f"| `{short(r['path'])}` |"
    for i, l in enumerate(lines):
        if l.startswith(key) and "| safe to remove" in l:
            head, _, _ = l.rpartition("| safe to remove")
            lines[i] = (head + f"| **keep until copied: {n} untracked result file(s) not in canonical** "
                        f"(e.g. `{'`, `'.join(ex)}`); git-wise safe (commits in canonical, no tracked edits) |")
            break
    else:
        raise SystemExit(f"row not found: {key}")
for i, l in enumerate(lines):
    if l.startswith("| `.claude/worktrees/agent-a556e05ad196f0f98` |"):
        lines[i] = l.rpartition("| keep: in use (this task)")[0] + \
            "| keep: in use (this task); cwd of the 14 pending `mixcells-*` queue jobs submitted after the inventory |"
add = [
    "",
    "### Correction to the headline above (untracked result files)",
    "",
    "The first pass classed rows with only untracked, non-code files as safe. Each untracked (non-ignored) file was",
    "then compared with `minflop-canonical` at the same path (`git hash-object` vs `rev-parse minflop-canonical:<path>`,",
    "`analysis/worktree_inventory/untracked_vs_canonical.py` → `untracked_vs_canonical.json`). In "
    f"{len(held)} of the 58 \"safe\" rows",
    "some untracked files are absent from canonical (or differ), mostly queue-job result JSONs/logs written into",
    "frozen snapshots. Those rows are now **keep until copied** (copy the files into a branch, or confirm they are",
    "superseded, before removing):",
    "",
    f"- **Safe to remove now: {gb_clean / 1e9:.1f} GB in {n_clean} rows** (commits in canonical, no tracked edits, no",
    "  untracked files outside canonical, no pending/running queue job, no live process).",
    f"- **Keep until result files are copied: {gb_held / 1e9:.1f} GB in {len(held)} rows** (git-wise safe).",
    "- Gitignored files are not compared (they are in the size column only).",
    "",
]
idx = next(i for i, l in enumerate(lines) if l.startswith("Note on 'commits"))
lines[idx:idx] = add
DOC.write_text("\n".join(lines) + "\n")
print(f"clean {n_clean} rows {gb_clean / 1e9:.2f} GB; held {len(held)} rows {gb_held / 1e9:.2f} GB")
