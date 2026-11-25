#!/bin/bash
# 1,096 corpus on the I/O builds under speculation (GPU): lanes for trace <= 13,651 tokens (1,072 programs),
# the 16 longest <= 32,768 in 4-lane batches (v3, v3+v4b) or with compaction (v2: age limit), and the
# 8 beyond the window with compaction.  (16-lane batches of the 16 longest ran out of GPU memory on the
# shared GPU; the v2 rec_fib lanes diverge without compaction, as on the base model.)
source "$(dirname "$0")/weights.sh"
export CUDA_VISIBLE_DEVICES=${1#cuda:}; D=cuda:0
cd $WT/c4_release
declare -A IONPZ=([v2]=$HOME/c4_runs/io05b [v3]=$HOME/c4_runs/v3_memhead/io05b_v3b [v3v4b]=$HOME/c4_runs/spec05b_everywhere/io05b_v3v4b)
LONG16="470 477 451 473 496 746 450 454 466 472 474 727 730 735 741 749"
runc() { local out=$1; shift; [ -s "$RES/$out.json" ] && { echo "skip $out"; return; }
  for try in 1 2 3 4; do
    echo "=== $(date -Is) $out (try $try)"
    "$@" --output "$RES/$out.json" > "$RES/$out.log" 2>&1; rc=$?
    echo "rc=$rc $(date -Is) $out"
    [ $rc -eq 0 ] && return
    grep -q "OutOfMemory\|CUDA out of memory" "$RES/$out.log" || return
    mv "$RES/$out.log" "$RES/$out.oom$try.log"; sleep 120
  done; }
for W in v3 v3v4b v2; do
  N=${IONPZ[$W]}/llmvm_qwen05b_io_neural.sparse.npz
  runc io_${W}_c1096_lanes_spec_b16_le13651 python -m c4_min.io05b_corpus --stage lanes --device $D --linear dense --graph \
       --batch 16 --spec --S 140 --max-tokens 13651 --npz $N
  if [ $W = v2 ]; then
    runc io_v2_c1096_longest16_spec_compaction_gpu python -m c4_min.io05b_corpus --stage long --device $D --linear dense \
         --spec --S 140 --npz $N --ids $LONG16
  else
    runc io_${W}_c1096_lanes_spec_b4_gt13651 python -m c4_min.io05b_corpus --stage lanes --device $D --linear dense --graph \
         --batch 4 --spec --S 140 --min-tokens 13651 --npz $N
  fi
done
for W in v2 v3v4b v3; do
  runc io_${W}_c1096_long_spec_gpu python -m c4_min.io05b_corpus --stage long --device $D --linear dense \
       --spec --S 140 --npz ${IONPZ[$W]}/llmvm_qwen05b_io_neural.sparse.npz
done
