#!/bin/bash
# Interleaved series for DOOM_REALTIME_2 §A: 1 GPU vs 2 GPUs vs 2 GPUs + CPU threads (+ the draft
# alone and CPU-only references).  E1M1 12 frames from boot, every frame hash checked.
# usage: gpu2_series.sh OUTDIR [reps]      *[draft -- AI-written, pending review]*
O=${1:?outdir}; REPS=${2:-3}; mkdir -p $O
T=${T:-/tmp/drt2_target}; AOT=${AOT:-/tmp/aot_e1m1/libaot_e1m1.so}
RT=$T/release/doom_rt; G=$T/release/doom_gpu; LIB=$T/libgpu_verify.so
CW=${CW:-4}
P="--pin-draft 63 --verifier-cpus 0-30,32-62"
C="--mode e1m1 --frames 12 --aot $AOT --quiet --lib $LIB"
for rep in $(seq 1 $REPS); do
  $G $C --draft-only --K 8192 --S 32 $P > $O/draft_only_r$rep.json 2>/dev/null
  $G $C --K 1024 --S 128 --gpus 1 $P --json $O/gpu1_r$rep.json >/dev/null 2>&1
  $G $C --K 1024 --S 128 --gpus 0,1 $P --json $O/gpu2_r$rep.json >/dev/null 2>&1
  $G $C --K 1024 --S 256 --gpus 1 --cpu-workers $CW --cpu-queue 2 $P --json $O/gpu1_cpu${CW}_r$rep.json >/dev/null 2>&1
  $G $C --K 1024 --S 256 --gpus 0,1 --cpu-workers $CW --cpu-queue 2 $P --json $O/gpu2_cpu${CW}_r$rep.json >/dev/null 2>&1
  $RT --mode e1m1 --frames 12 --aot $AOT --quiet --workers $CW $P --json $O/cpu${CW}_r$rep.json >/dev/null 2>&1
done
echo SERIES_DONE
