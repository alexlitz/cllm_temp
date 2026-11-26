#!/bin/bash
# I/O C-program gates under speculation on GPU (dense, B=1 host engine): gpu_iogates.sh <device> <weights...>
source "$(dirname "$0")/weights.sh"
export CUDA_VISIBLE_DEVICES=${1#cuda:}; shift
cd $WT/c4_release
declare -A IONPZ=([v2]=$HOME/c4_runs/io05b [v3]=$HOME/c4_runs/v3_memhead/io05b_v3b [v3v4b]=$HOME/c4_runs/spec05b_everywhere/io05b_v3v4b)
for W in "$@"; do
  for MS in "neural print" "neural stdin" "tool tool" "neural argv" "tool argv"; do set -- $MS
    out=$RES/io_${W}_gate_$2_$1_spec_gpu
    [ -s $out.json ] && continue
    echo "=== $(date -Is) $out"
    IO05B_NPZ_DIR=${IONPZ[$W]} python -m c4_min.io05b_gate --engine spec --S 140 --mode $1 --set $2 --device cuda:0 \
        --linear dense --queue --output $out.json > $out.log 2>&1; echo "rc=$? $(date -Is) $out"
  done
done
