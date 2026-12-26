#!/usr/bin/env bash
# run_gates.sh IMG NAME  -- the fewer-steps images' frame gates (doom_steps_opt/run_gates.sh, word-hex line) for a
# session-length image, on the frame reference (frref); results in THIS folder's results/ (nothing existing is
# overwritten):
#   scripted frames 0-25 == native (fidelity_script26_ref.json), compact and full translation;
#   walk_7 and combat_7 frames 0-1099 == the faithful image's frames (refvm traces).
# *[draft -- AI-written, pending review]*
set -uo pipefail
H="$(cd "$(dirname "$0")" && pwd)"
R="$H/../.."
PY=${PY:-$HOME/.pyenv/versions/3.12.6/bin/python3}
IMG=$1; NAME=$2
OUT="$H/results"; mkdir -p "$OUT"
T="$R/analysis/frames_doom_faithful/lean"
cd "$R"
run() { echo "== $*"; "$PY" -m c4_min.minparam_frames.e1m1_faithful ref --img "$IMG" --expect "" --wordhex "$@" | tail -c 400; echo; }
run --frames 26 --compact --out "$OUT/gate_${NAME}_script26_compact.json" &
run --frames 26 --out "$OUT/gate_${NAME}_script26_full.json" &
run --frames 1100 --compact --keys walk_7 --want "$T/trace_faithful_walk_7.json" --no-stop --out "$OUT/gate_${NAME}_walk7_1100.json" &
run --frames 1100 --compact --keys combat_7 --want "$T/trace_faithful_combat_7.json" --no-stop --out "$OUT/gate_${NAME}_combat7_1100.json" &
wait
"$PY" - "$OUT" "$NAME" <<'EOF'
import json, sys
o, n = sys.argv[1:]
for g in ("script26_compact", "script26_full", "walk7_1100", "combat7_1100"):
    j = json.load(open(f"{o}/gate_{n}_{g}.json"))
    print(g, "frames", j["n_frames"], "all_equal", j["all_equal"], "first_mismatch", j["first_mismatch"],
          "rows", j["input_rows_total"], "steps/frame", round(j["steps"] / max(1, j["n_frames"])))
EOF
