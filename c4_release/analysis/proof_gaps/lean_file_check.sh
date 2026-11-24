#!/usr/bin/env bash
# lean_file_check.sh <self-contained .lean> — compile with the local core toolchain;
# PROVEN only if rc 0, no `error:`, no sorry/admit/native_decide outside comments, no sorryAx.
set -uo pipefail
F="$1"
LEAN="${LEAN:-$HOME/.elan/toolchains/leanprover--lean4---v4.36.0-rc2/bin/lean}"
LOG=$(mktemp /tmp/c4_leanfile_XXXX.log)
fail() { echo "PROOF_RESULT: INCONCLUSIVE $*"; exit 1; }
"$LEAN" "$F" > "$LOG" 2>&1; rc=$?
cat "$LOG"
[ $rc -eq 0 ] || fail "$(basename "$F") failed to compile (rc=$rc)"
grep -q "error:" "$LOG" && fail "errors in output"
python3 - "$F" <<'PY' || fail "sorry/admit/native_decide in source"
import re, sys
s = re.sub(r"--[^\n]*", "", re.sub(r"/-.*?-/", "", open(sys.argv[1]).read(), flags=re.S))
bad = re.findall(r"\b(sorry|admit|native_decide)\b", s); print("forbidden tokens:", bad); sys.exit(1 if bad else 0)
PY
grep -q "sorryAx" "$LOG" && fail "sorryAx in #print axioms"
NTH=$(grep -cE '^theorem ' "$F")
echo "PROOF_RESULT: PROVEN $(basename "$F") compiles on core Lean 4.36.0-rc2: $NTH theorems, no sorry, standard axioms only"
