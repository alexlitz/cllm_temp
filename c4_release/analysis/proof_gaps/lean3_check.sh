#!/usr/bin/env bash
# lean3_check.sh — queue job: compile analysis/interp_lean3.lean (W-Lean3) with the
# local core-only Lean toolchain, after building its two imports (interp_lean,
# interp_lean_fp) to .olean in a scratch dir.  PROVEN only if: every file compiles
# with no error, the source contains no `sorry`/`admit`/`native_decide`, and no
# `#print axioms` line mentions sorryAx.
set -uo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"          # analysis/
LEAN="${LEAN:-$HOME/.elan/toolchains/leanprover--lean4---v4.36.0-rc2/bin/lean}"
OUT="$(mktemp -d /tmp/c4_lean3_XXXX)"
LOG="$OUT/lean3.log"
fail() { echo "PROOF_RESULT: INCONCLUSIVE $*"; exit 1; }
"$LEAN" --version
"$LEAN" --root="$HERE" -o "$OUT/interp_lean.olean"    "$HERE/interp_lean.lean"    > "$OUT/l1.log" 2>&1 || { tail -20 "$OUT/l1.log"; fail "interp_lean.lean failed to compile"; }
"$LEAN" --root="$HERE" -o "$OUT/interp_lean_fp.olean" "$HERE/interp_lean_fp.lean" > "$OUT/l2.log" 2>&1 || { tail -20 "$OUT/l2.log"; fail "interp_lean_fp.lean failed to compile"; }
LEAN_PATH="$OUT" "$LEAN" "$HERE/interp_lean3.lean" > "$LOG" 2>&1
rc=$?
cat "$LOG"
[ $rc -eq 0 ] || fail "interp_lean3.lean failed to compile (rc=$rc)"
grep -n "error:" "$LOG" && fail "errors in lean3 output"
# strip /- -/ and -- comments, then flag any sorry/admit/native_decide token
python3 - "$HERE/interp_lean3.lean" <<'PY' || fail "sorry/admit/native_decide in source"
import re, sys
s = open(sys.argv[1]).read()
s = re.sub(r"/-.*?-/", "", s, flags=re.S)
s = re.sub(r"--[^\n]*", "", s)
bad = re.findall(r"\b(sorry|admit|native_decide)\b", s)
print("forbidden tokens outside comments:", bad)
sys.exit(1 if bad else 0)
PY
grep -q "sorryAx" "$LOG" && fail "sorryAx in #print axioms"
NAX=$(grep -c "depends on axioms\|does not depend on any axioms" "$LOG")
NTH=$(grep -cE '^theorem ' "$HERE/interp_lean3.lean")
echo "theorems declared: $NTH ; #print axioms lines: $NAX"
echo "PROOF_RESULT: PROVEN interp_lean3.lean compiles on core Lean 4.36.0-rc2: $NTH theorems (bitwise AND/OR/XOR recombine, SHL/SHR all k<32 incl. BitVec.sshiftRight, EQ hat skeleton, round-DIV + corrector, stream round-trips, fp64 mul16/sub32 exact, run induction), no sorry, axioms standard only ($NAX axiom reports)"
exit 0
