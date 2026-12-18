#!/bin/bash
# DOOM_REALTIME_2 final interleaved series: base ISA vs the mx ISA (LLMVM_MX=1, its own AOT draft),
# 1 / 2 GPUs, +4 CPU verifier threads, CPU only; fp32 / mixed kernels on one GPU; draft alone.
# Draft pinned to core 63; every other thread on CCDs 0-2 (cores 0-23, 32-55).  E1M1 12 frames from
# boot, every frame hash checked.   usage: rt2_series3.sh OUTDIR [reps]
# *[draft -- AI-written, pending review]*
O=${1:?outdir}; REPS=${2:-3}; mkdir -p $O
T=${T:-/tmp/drt2_target}; A0=/tmp/aot_e1m1/libaot_e1m1.so; A1=/tmp/aot_e1m1_mx/libaot_e1m1.so
RT=$T/release/doom_rt; G=$T/release/doom_gpu; LIB=$T/libgpu_verify.so
P="--pin-draft 63 --verifier-cpus 0-23,32-55"
for rep in $(seq 1 $REPS); do
  for isa in base mx; do
    if [ $isa = mx ]; then export LLMVM_MX=1; A=$A1; else unset LLMVM_MX; A=$A0; fi
    C="--mode e1m1 --frames 12 --aot $A --quiet --lib $LIB $P"
    $G $C --draft-only --K 1024 --S 128 > $O/${isa}_draft_k1024_r$rep.json 2>/dev/null
    $G $C --draft-only --K 8192 --S 16 > $O/${isa}_draft_k8192_r$rep.json 2>/dev/null
    $G $C --K 1024 --S 128 --gpus 1 --json $O/${isa}_gpu1_r$rep.json >/dev/null 2>&1
    $G $C --K 1024 --S 128 --gpus 0,1 --json $O/${isa}_gpu2_r$rep.json >/dev/null 2>&1
    $G $C --K 1024 --S 256 --gpus 1 --cpu-workers 4 --cpu-queue 2 --json $O/${isa}_gpu1_cpu4_r$rep.json >/dev/null 2>&1
    $G $C --K 1024 --S 256 --gpus 0,1 --cpu-workers 4 --cpu-queue 2 --json $O/${isa}_gpu2_cpu4_r$rep.json >/dev/null 2>&1
    $RT --mode e1m1 --frames 12 --aot $A --quiet --workers 4 $P --json $O/${isa}_cpu4_r$rep.json >/dev/null 2>&1
  done
  unset LLMVM_MX
  for m in fp32 mixed; do
    LLMVM_MACHINE=$m $G --mode e1m1 --frames 12 --aot $A0 --quiet --lib $LIB $P --K 1024 --S 128 --gpus 1 --json $O/base_gpu1_${m}_r$rep.json >/dev/null 2>&1
  done
done
echo SERIES3_DONE
