#!/usr/bin/env bash
# Build + check the Lean proof layer (core only, no lake, no mathlib).
#   analysis/interp_lean.lean     W-Lean    integer composition layer
#   analysis/interp_lean_fp.lean  W-LeanFP  nonneg binary64 model
#   analysis/interp_lean2.lean    W-Lean2   signed model + DIV margin + SiLU columns
# interp_lean2 imports the other two, so they are compiled to .olean first
# (into a scratch dir; nothing is written into the repo).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
LEAN="${LEAN:-$HOME/.elan/toolchains/leanprover--lean4---v4.36.0-rc2/bin/lean}"
OUT="${LEAN_OLEAN_DIR:-/tmp/c4_lean_olean}"
mkdir -p "$OUT"
"$LEAN" --version
"$LEAN" --root="$HERE" -o "$OUT/interp_lean.olean"    "$HERE/interp_lean.lean"
"$LEAN" --root="$HERE" -o "$OUT/interp_lean_fp.olean" "$HERE/interp_lean_fp.lean"
LEAN_PATH="$OUT" "$LEAN" "$HERE/interp_lean2.lean"
echo "OK: all three Lean files compiled (see #print axioms lines above)"
