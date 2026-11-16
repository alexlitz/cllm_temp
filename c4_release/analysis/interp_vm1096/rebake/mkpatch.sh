#!/usr/bin/env bash
# mkpatch.sh <pristine_root> <scratch_root> <out.patch> <relpath>...
# Unified diff (git-apply compatible, -p1, paths a/<relpath> b/<relpath>) of
# each <relpath> between a pristine golden extraction and a scratch tree.
set -u
pr="$1"; sc="$2"; out="$3"; shift 3
: > "$out"
for f in "$@"; do
  diff -u --label "a/$f" --label "b/$f" "$pr/$f" "$sc/$f" >> "$out"
done
exit 0
