#!/bin/bash
# usage: gpu_chain.sh <device> <chain-name>   (runs the chain's gates sequentially, skipping finished outputs)
source "$(dirname "$0")/weights.sh"
DEV=$1; CH=$2
export CUDA_VISIBLE_DEVICES=${DEV#cuda:}; D=cuda:0
run() { local out=$1; shift; [ -s "$RES/$out.json" ] && { echo "skip $out"; return; }
  for try in 1 2 3 4 5 6; do
    echo "=== $(date -Is) $out (try $try): $*"
    $SPEC "$@" --device $D --output "$RES/$out.json" > "$RES/$out.log" 2>&1; rc=$?
    echo "rc=$rc $(date -Is) $out"
    [ $rc -eq 0 ] && return
    grep -q "OutOfMemory\|CUDA out of memory" "$RES/$out.log" || return
    mv "$RES/$out.log" "$RES/$out.oom$try.log"; sleep 120
  done; }
case $CH in
 A) for W in v2 v3 v3v4b; do
      run q05b_${W}_c1096_le9000_rb140_b32 --stage gate --set corpus1096 --npz ${NPZ[$W]} --graph --batch 32 --S 140 --rowblock 140 --max-tokens 9000 --verbose
    done ;;
 B) for W in v2 v3 v3v4b; do
      run q05b_${W}_c1096_le9000_norb_b64 --stage gate --set corpus1096 --npz ${NPZ[$W]} --graph --batch 64 --S 140 --max-tokens 9000 --verbose
    done
    for W in v2 v3 v3v4b; do for BS in "16 35" "32 140" "64 70"; do set -- $BS
      run q05b_${W}_divmod64_norb_b$1_s$2 --stage gate --set corpus1096 --npz ${NPZ[$W]} --graph --batch $1 --S $2 --max-tokens 9000 --opfilter DIV,MOD --limit 64
    done; done ;;
 L) for W in v2 v3 v3v4b; do
      run q05b_${W}_c1096_long_rb140_b8 --stage gate --set corpus1096 --npz ${NPZ[$W]} --graph --batch 8 --S 140 --rowblock 140 --min-tokens 9000 --verbose
    done ;;
 LR) for W in v2 v3 v3v4b; do
      run q05b_${W}_c1096_beyondwindow_longrun_gpu --stage longrun --set corpus1096 --npz ${NPZ[$W]} --S 140 --compact-tokens 9000 --max-steps 20000 --verbose
    done
    run q05b_v2_c1096_recfib6_longrun_gpu --stage longrun --set corpus1096 --npz ${NPZ[v2]} --S 140 --compact-tokens 9000 --ids 727 730 735 741 746 749 --verbose ;;
 V1) for BS in "64 140" "16 35" "32 140"; do set -- $BS
      run q05b_v1_divmod64_norb_b$1_s$2 --stage gate --set corpus1096 --npz ${NPZ[v1]} --graph --batch $1 --S $2 --max-tokens 9000 --opfilter DIV,MOD --limit 64
    done ;;
 P) for W in v2 v3 v3v4b; do
      run q05b_${W}_c88_3prog_b1_vs_package_gpu --stage gate --set corpus88 --npz ${NPZ[$W]} --ids 425 1046 775 --batch 1 --graph --S 140 --compare-plain 3 --plain-device cuda:0 --compare-lean 3
    done ;;
esac
