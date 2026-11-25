#!/bin/bash
# plain lean loop on GPU for two I/O programs (the spec rows' baseline on the same device)
source "$(dirname "$0")/weights.sh"
export CUDA_VISIBLE_DEVICES=${1#cuda:}
cd $WT/c4_release
out=$RES/io_v2_gate_hello_printchars_neural_plain_gpu
[ -s $out.json ] || IO05B_NPZ_DIR=$HOME/c4_runs/io05b python -m c4_min.io05b_gate --engine lean --mode neural --set print \
   --names hello print_chars --device cuda:0 --linear dense --queue --output $out.json > $out.log 2>&1
