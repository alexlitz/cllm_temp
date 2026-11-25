#!/bin/bash
source "$(dirname "$0")/weights.sh"
export CUDA_VISIBLE_DEVICES=${1#cuda:}
out=$RES/q05b_v3v4b_c1096_long_rb140_b4
for try in 1 2 3 4 5 6; do
  [ -s $out.json ] && break
  echo "=== $(date -Is) $out try $try"
  $SPEC --stage gate --set corpus1096 --npz ${NPZ[v3v4b]} --graph --batch 4 --S 140 --rowblock 140 --min-tokens 9000 --verbose --device cuda:0 --output $out.json > $out.log 2>&1
  echo "rc=$? $(date -Is)"; [ -s $out.json ] || sleep 120
done
