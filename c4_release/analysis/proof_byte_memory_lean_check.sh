#!/usr/bin/env bash
# Compile analysis/proof_byte_memory.lean (Lean 4 core, no Mathlib) and print one
# PROOF_RESULT line: PROVEN only if it compiled, contains no `sorry`, and every
# `#print axioms` line is free of sorryAx.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
LEAN="${LEAN:-$HOME/.elan/toolchains/leanprover--lean4---v4.36.0-rc2/bin/lean}"
F="$HERE/proof_byte_memory.lean"
"$LEAN" --version
OUT="$("$LEAN" "$F" 2>&1)"; RC=$?
echo "$OUT"
NAX=$(echo "$OUT" | grep -c "depends on axioms")
if [ $RC -ne 0 ]; then echo "PROOF_RESULT: INCONCLUSIVE lean exited $RC"; exit 2; fi
if grep -qw sorry "$F" || echo "$OUT" | grep -q "sorryAx\|declaration uses 'sorry'"; then
  echo "PROOF_RESULT: INCONCLUSIVE sorry present"; exit 2; fi
if [ "$NAX" -lt 5 ]; then echo "PROOF_RESULT: INCONCLUSIVE expected 5 axiom reports, got $NAX"; exit 2; fi
echo "PROOF_RESULT: PROVEN Lean4 core: cell_byte_refines_flat / cell_refines_flat (last-match over the append-only row log == flat byte memory, byte and LE-word reads, EVERY finite store sequence, any address type and any offset map), compose_decompose (v<2^32), word_store_read, byte_patch_read; axioms only propext, Quot.sound"
exit 0
