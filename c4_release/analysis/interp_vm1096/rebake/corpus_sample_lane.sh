#!/usr/bin/env bash
# corpus_sample_lane.sh <lane_file> <out_dir> <golden_root> <combined_root>
# For each corpus id in <lane_file> (short-first), run the production CPU
# verdict (tools/cpu_full_trace.py --spec-k 0, efficient build, 1 worker) in
# BOTH states — golden (flags unset) and combined (all six C4_REBAKE_* = 1) —
# writing one JSON per (state, id) so partial progress is never lost.
set -u
lane="$1"; out="$2"; groot="$3"; croot="$4"
mkdir -p "$out"
FLAGS="C4_REBAKE_MUL_NAN_FIX=1 C4_REBAKE_PUTCHAR_REPIN=1 C4_REBAKE_IMM_SIGNEXT=1 C4_REBAKE_IMMB_OB1_CARRY=1 C4_REBAKE_JMP_AX_PRESERVE=1 C4_REBAKE_JSR_RA=1"
while read -r id; do
  [ -z "$id" ] && continue
  if [ ! -s "$out/golden_$id.json" ]; then
    ( cd "$groot/c4_release" && env C4_VM_CACHE_DIR="$out/../cache_golden" \
        PYTHONHASHSEED=0 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= \
        timeout 14400 python tools/cpu_full_trace.py --ids "$id" --spec-k 0 \
        --workers 1 --max-steps-cap 40 --output "$out/golden_$id.json" \
        > "$out/golden_$id.log" 2>&1 )
  fi
  if [ ! -s "$out/combined_$id.json" ]; then
    # shellcheck disable=SC2086
    ( cd "$croot/c4_release" && env $FLAGS C4_VM_CACHE_DIR="$out/../cache_combined" \
        PYTHONHASHSEED=0 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= \
        timeout 14400 python tools/cpu_full_trace.py --ids "$id" --spec-k 0 \
        --workers 1 --max-steps-cap 40 --output "$out/combined_$id.json" \
        > "$out/combined_$id.log" 2>&1 )
  fi
done < "$lane"
