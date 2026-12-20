#!/usr/bin/env bash
# run_gates.sh IMG NAME [planar]  -- frame gates for one E1M1 image on the frame reference (frref):
#   scripted frames 0-25 == native (fidelity_script26_ref.json), compact and full translation;
#   walk_7 and combat_7 frames 0-1099 == the faithful image's frames (refvm traces).
# Results: analysis/doom_steps_opt/results/gate_NAME_*.json
# *[draft -- AI-written, pending review]*  docs/DOOM_STEPS_OPT.md
set -uo pipefail
H="$(cd "$(dirname "$0")" && pwd)"
R="$H/../.."
PY=${PY:-$HOME/.pyenv/versions/3.12.6/bin/python3}
IMG=$1; NAME=$2; PL=${3:-}
OUT="$H/results"; mkdir -p "$OUT"
T="$R/analysis/frames_doom_faithful/lean"
cd "$R"
run() { echo "== $*"; "$PY" -m c4_min.minparam_frames.e1m1_faithful ref --img "$IMG" --expect "" $PL "$@" | tail -c 600; echo; }
run --frames 26 --compact --out "$OUT/gate_${NAME}_script26_compact.json"
run --frames 26 --out "$OUT/gate_${NAME}_script26_full.json"
run --frames 1100 --compact --keys walk_7 --want "$T/trace_faithful_walk_7.json" --no-stop --out "$OUT/gate_${NAME}_walk7_1100.json"
run --frames 1100 --compact --keys combat_7 --want "$T/trace_faithful_combat_7.json" --no-stop --out "$OUT/gate_${NAME}_combat7_1100.json"
