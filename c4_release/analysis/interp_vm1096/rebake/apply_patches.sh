#!/usr/bin/env bash
# apply_patches.sh [--dry-run] <target_root> <patch>...
# Apply rebake patches (-p1, paths c4_release/...) to a golden extraction
# rooted at <target_root> (the directory that CONTAINS c4_release/).
set -eu
dry=""
if [ "${1:-}" = "--dry-run" ]; then dry="--dry-run"; shift; fi
tgt="$1"; shift
for p in "$@"; do
  echo "== $(basename "$p")"
  patch -p1 --forward $dry -d "$tgt" -i "$(readlink -f "$p")"
done
