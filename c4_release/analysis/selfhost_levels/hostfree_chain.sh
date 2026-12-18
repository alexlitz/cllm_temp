#!/bin/bash
# Host-link-free self-host chain on a frame network (SELFHOST_LEVELS.md §12).
# *[draft — AI-written, pending review]*
#   seed C0 --L2--> C1 --L3a--> 3 programs;  C1 --L3b--> C2;  C2 --L4--> 3 programs.
# Each stage is skipped when its result json already passes; long stages checkpoint under $CK.
#   analysis/selfhost_levels/hostfree_chain.sh fp64 ~/c4_runs/frames_selfhost_hostfree
set -e
KIND=${1:-fp64}
CK=${2:-$HOME/c4_runs/frames_selfhost_hostfree}
HERE=$(cd "$(dirname "$0")" && pwd)
R=$HERE/results
PY=${PY:-$HOME/.pyenv/versions/3.12.6/bin/python3}
mkdir -p "$CK"
run() {  # tag src [compiler-from]
  local tag=$1 src=$2 from=$3
  local out=$R/frames_${KIND}_${src}_${tag}.json
  if [ -f "$out" ] && grep -q '"pass": true' "$out"; then echo "skip $tag $src (pass)"; return 0; fi
  OMP_NUM_THREADS=2 nice -n 10 "$PY" "$HERE/frames_selfhost_gpu.py" --kind "$KIND" --unbounded --hostfree \
    --src "$src" --tag "$tag" --need-gib 7 --ckpt "$CK/${KIND}_${src}_${tag}.ck" \
    ${from:+--compiler-from "$from"} 2>&1 | grep -E 'PROOF_RESULT|Error|Traceback' || true
  grep -q '"pass": true' "$out" || { echo "FAIL $tag $src"; exit 1; }
  rm -f "$CK/${KIND}_${src}_${tag}.ck"
}
run gpu_hf_l2 selfhf
L2=$R/frames_${KIND}_selfhf_gpu_hf_l2.json
for p in oneliner ifelse loop; do run gpu_hf_l3a $p "$L2"; done
run gpu_hf_l3b selfhf "$L2"
L3B=$R/frames_${KIND}_selfhf_gpu_hf_l3b.json
for p in oneliner ifelse loop; do run gpu_hf_l4 $p "$L3B"; done
echo "chain $KIND done"
