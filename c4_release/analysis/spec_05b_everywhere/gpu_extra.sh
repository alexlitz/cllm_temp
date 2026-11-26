#!/bin/bash
# lean CUDA-graph one-token loop (the previous fast path) at B=1 on the 3 speed-row programs
source "$(dirname "$0")/weights.sh"
export CUDA_VISIBLE_DEVICES=${1#cuda:}; D=cuda:0
cd $WT/c4_release
for W in v2 v3 v3v4b; do
  out=$RES/lean_${W}_c88_3prog_graph_b1_gpu
  [ -s $out.json ] && continue
  echo "=== $(date -Is) $out"
  LLMVM_05B_NPZ=${NPZ[$W]} python c4_min/fast_qwen05b.py --stage lanes --set corpus88 --ids 425 1046 775 --batch 1 \
     --graph --device $D --linear dense --output $out.json > $out.log 2>&1; echo "rc=$? $(date -Is) $out"
done
