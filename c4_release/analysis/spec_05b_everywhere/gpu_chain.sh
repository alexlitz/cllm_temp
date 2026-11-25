#!/bin/bash
# usage: gpu_chain.sh <device> <chain-name>   (runs the chain's gates sequentially, skipping finished outputs)
source "$(dirname "$0")/weights.sh"
DEV=$1; CH=$2
export CUDA_VISIBLE_DEVICES=${DEV#cuda:}; D=cuda:0
run() { local out=$1; shift; [ -s "$RES/$out.json" ] && { echo "skip $out"; return; }
  echo "=== $(date -Is) $out: $*"; $SPEC "$@" --device $D --output "$RES/$out.json" > "$RES/$out.log" 2>&1; echo "rc=$? $(date -Is) $out"; }
case $CH in
 A) for W in v2 v3 v3v4b; do
      run q05b_${W}_c1096_le9000_rb140_b64 --stage gate --set corpus1096 --npz ${NPZ[$W]} --graph --batch 64 --S 140 --rowblock 140 --max-tokens 9000 --verbose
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
esac
