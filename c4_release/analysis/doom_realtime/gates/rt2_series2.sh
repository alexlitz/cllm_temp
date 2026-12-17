#!/bin/bash
# DOOM_REALTIME_2 series 2: verifier/GPU/orchestrator threads off the draft's CCD (cores 24-31,56-63),
# 1 vs 2 GPUs (+4 CPU threads), and the fp64 / fp32 / mixed machines on one GPU and on 4 CPU threads.
# E1M1 12 frames from boot, every frame hash checked.   usage: rt2_series2.sh OUTDIR [reps]
# *[draft -- AI-written, pending review]*
O=${1:?outdir}; REPS=${2:-3}; mkdir -p $O
T=${T:-/tmp/drt2_target}; AOT=${AOT:-/tmp/aot_e1m1/libaot_e1m1.so}
RT=$T/release/doom_rt; G=$T/release/doom_gpu; LIB=$T/libgpu_verify.so
P="--pin-draft 63 --verifier-cpus 0-23,32-55"
C="--mode e1m1 --frames 12 --aot $AOT --quiet --lib $LIB $P"
for rep in $(seq 1 $REPS); do
  $G $C --draft-only --K 1024 --S 128 > $O/draft_only_k1024_r$rep.json 2>/dev/null
  for m in fp64 fp32 mixed; do
    LLMVM_MACHINE=$m $G $C --K 1024 --S 128 --gpus 1 --json $O/gpu1_${m}_r$rep.json >/dev/null 2>&1
  done
  $G $C --K 1024 --S 128 --gpus 0,1 --json $O/gpu2_fp64_r$rep.json >/dev/null 2>&1
  $G $C --K 1024 --S 256 --gpus 1 --cpu-workers 4 --cpu-queue 2 --json $O/gpu1_cpu4_fp64_r$rep.json >/dev/null 2>&1
  $G $C --K 1024 --S 256 --gpus 0,1 --cpu-workers 4 --cpu-queue 2 --json $O/gpu2_cpu4_fp64_r$rep.json >/dev/null 2>&1
  for m in fp64 fp32 mixed; do
    LLMVM_MACHINE=$m $RT --mode e1m1 --frames 12 --aot $AOT --quiet --workers 4 $P --json $O/cpu4_${m}_r$rep.json >/dev/null 2>&1
  done
done
echo SERIES2_DONE
