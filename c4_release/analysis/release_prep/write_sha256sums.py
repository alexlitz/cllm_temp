#!/usr/bin/env python3
"""Write <pkg>/SHA256SUMS over exactly the files the upload command sends.

Excluded (never uploaded): UPLOAD_CHECKLIST.md, SHA256SUMS itself, .gitignore,
__pycache__/, .pytest_cache/, *.pyc. Verify later with `sha256sum -c SHA256SUMS`
from inside the package directory.

    python3 write_sha256sums.py <pkg dir> [--check]
"""
import hashlib
import sys
from pathlib import Path

EXCLUDE_NAMES = {"UPLOAD_CHECKLIST.md", "SHA256SUMS", ".gitignore"}
EXCLUDE_DIRS = {"__pycache__", ".pytest_cache", ".git"}


def files(root: Path):
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if p.is_file() and p.name not in EXCLUDE_NAMES and p.suffix != ".pyc" \
                and not any(part in EXCLUDE_DIRS for part in rel.parts):
            yield rel


def main():
    root = Path(sys.argv[1]).resolve()
    lines = []
    for rel in files(root):
        h = hashlib.sha256((root / rel).read_bytes()).hexdigest()
        lines.append(f"{h}  {rel.as_posix()}\n")
    text = "".join(lines)
    if "--check" in sys.argv:
        old = (root / "SHA256SUMS").read_text()
        print("SHA256SUMS up to date" if old == text else "SHA256SUMS STALE")
        sys.exit(0 if old == text else 1)
    (root / "SHA256SUMS").write_text(text)
    print(f"{root.name}: {len(lines)} files hashed")


if __name__ == "__main__":
    main()
