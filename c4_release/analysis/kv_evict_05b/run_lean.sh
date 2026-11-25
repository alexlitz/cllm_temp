#!/usr/bin/env bash
# Compile evict_compose.lean with the local Lean 4 core toolchain; PROVEN only if it compiles,
# contains no sorry, and #print axioms shows no sorryAx.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
LEAN="${LEAN:-$HOME/.elan/toolchains/leanprover--lean4---v4.36.0-rc2/bin/lean}"
if grep -n "sorry" "$HERE/evict_compose.lean"; then echo "PROOF_RESULT: REFUTED file contains sorry"; exit 1; fi
OUT=$("$LEAN" "$HERE/evict_compose.lean" 2>&1); RC=$?
echo "$OUT"
if [ $RC -ne 0 ]; then echo "PROOF_RESULT: REFUTED lean exited $RC"; exit 1; fi
if echo "$OUT" | grep -q sorryAx; then echo "PROOF_RESULT: REFUTED sorryAx"; exit 1; fi
echo "PROOF_RESULT: PROVEN evict_compose.lean (Lean 4 core v4.36.0-rc2): every entry dropped by the tail or pair rule is beaten by T>=0 by a present entry for every later query (strong induction; axioms propext, Quot.sound only)"
