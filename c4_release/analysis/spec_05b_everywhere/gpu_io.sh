#!/bin/bash
# I/O-build workloads under speculation on one GPU: gpu_io.sh <device>
source "$(dirname "$0")/weights.sh"
export CUDA_VISIBLE_DEVICES=${1#cuda:}; D=cuda:0
cd $WT/c4_release
declare -A IONPZ=([v2]=$HOME/c4_runs/io05b [v3]=$HOME/c4_runs/v3_memhead/io05b_v3b [v3v4b]=$HOME/c4_runs/spec05b_everywhere/io05b_v3v4b)
runc() { local out=$1; shift; [ -s "$RES/$out.json" ] && { echo "skip $out"; return; }
  for try in 1 2 3 4 5 6; do
    echo "=== $(date -Is) $out (try $try): $*"
    "$@" --output "$RES/$out.json" > "$RES/$out.log" 2>&1; rc=$?
    echo "rc=$rc $(date -Is) $out"
    [ $rc -eq 0 ] && return
    grep -q "OutOfMemory\|CUDA out of memory" "$RES/$out.log" || return
    mv "$RES/$out.log" "$RES/$out.oom$try.log"; sleep 120
  done; }
for W in v2 v3 v3v4b; do
  runc io_${W}_c1096_lanes_spec_b16 python -m c4_min.io05b_corpus --stage lanes --device $D --linear dense --graph \
       --batch 16 --spec --S 140 --npz ${IONPZ[$W]}/llmvm_qwen05b_io_neural.sparse.npz
done
for W in v2 v3 v3v4b; do
  runc io_${W}_c1096_long_spec_gpu python -m c4_min.io05b_corpus --stage long --device $D --linear dense \
       --spec --S 140 --npz ${IONPZ[$W]}/llmvm_qwen05b_io_neural.sparse.npz
done
