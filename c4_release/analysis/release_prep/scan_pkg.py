#!/usr/bin/env python3
"""Release hygiene for one package directory: file list + sizes + sha256, and a scan of
every file for secrets, absolute paths and personal information.

    python3 scan_pkg.py <package dir> [--json out.json] [--sha256sums out.txt]

Text files are scanned line by line; binary files (.npz) are scanned as their member
names plus a raw-bytes search for the same patterns. Hits are reported, never fixed.
Files excluded from the upload (.gitignore'd caches, the upload helper scripts) are
listed separately.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

PATTERNS = {
    "abs_path_home": r"/home/[A-Za-z0-9_.-]+",
    "abs_path_users": r"/Users/[A-Za-z0-9_.-]+",
    "abs_path_tmp": r"(?<![\w.])/tmp/[\w./-]+",
    "worktree_path": r"\.claude/worktrees|c4_wt/|c4_runs/",
    "owner_name": r"(?i)litzenberger|alex\s+litz",
    "handle": r"(?i)alexlitz",
    "email": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    "hf_token": r"hf_[A-Za-z0-9]{30,}",
    "openai_like_key": r"sk-[A-Za-z0-9_-]{20,}",
    "github_token": r"gh[pousr]_[A-Za-z0-9]{30,}",
    "aws_key": r"AKIA[0-9A-Z]{16}",
    "private_key": r"BEGIN [A-Z ]*PRIVATE KEY",
    "secret_assign": r"(?i)(api[_-]?key|secret|password|passwd|auth[_-]?token)\s*[:=]\s*['\"][^'\"]{8,}",
    "ipv4": r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
}
SKIP_DIRS = {"__pycache__", ".pytest_cache", ".git"}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scan_text(text: str):
    hits = []
    for i, line in enumerate(text.splitlines(), 1):
        for name, pat in PATTERNS.items():
            for m in re.finditer(pat, line):
                s = m.group(0)
                if name == "ipv4" and all(int(x) < 256 for x in s.split(".")) is False:
                    continue
                hits.append(dict(line=i, kind=name, match=s[:80], context=line.strip()[:160]))
    return hits


def main():
    root = Path(sys.argv[1]).resolve()
    out_json = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    out_sums = sys.argv[sys.argv.index("--sha256sums") + 1] if "--sha256sums" in sys.argv else None
    files, total = [], 0
    for p in sorted(root.rglob("*")):
        if not p.is_file() or any(part in SKIP_DIRS for part in p.relative_to(root).parts):
            continue
        rel = str(p.relative_to(root))
        size = p.stat().st_size
        total += size
        entry = dict(path=rel, bytes=size, sha256=sha256(p), hits=[])
        data = p.read_bytes()
        if p.suffix == ".npz":
            with zipfile.ZipFile(p) as z:
                entry["members"] = len(z.namelist())
                entry["hits"] += [dict(kind="npz_member", **h) for h in scan_text("\n".join(z.namelist()))]
            entry["hits"] += [dict(kind="npz_bytes:" + h["kind"], match=h["match"])
                              for h in scan_text(data.decode("latin-1"))
                              if h["kind"] not in ("ipv4",)]
        else:
            try:
                entry["hits"] = scan_text(data.decode("utf-8"))
            except UnicodeDecodeError:
                entry["binary"] = True
                entry["hits"] = scan_text(data.decode("latin-1"))
        files.append(entry)
    n_hits = sum(len(f["hits"]) for f in files)
    print(f"{root.name}: {len(files)} files, {total:,} bytes, {n_hits} pattern hits")
    for f in files:
        print(f"  {f['bytes']:>10,}  {f['sha256'][:16]}  {f['path']}")
    for f in files:
        for h in f["hits"]:
            print(f"  HIT {f['path']}:{h.get('line', '-')} [{h['kind']}] {h['match']!r}  | {h.get('context', '')}")
    if out_json:
        json.dump(dict(package=root.name, files=files, total_bytes=total), open(out_json, "w"), indent=1)
    if out_sums:
        with open(out_sums, "w") as fh:
            for f in files:
                fh.write(f"{f['sha256']}  {f['path']}\n")


if __name__ == "__main__":
    main()
