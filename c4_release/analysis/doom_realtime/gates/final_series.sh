#!/bin/bash
cd /tmp; AOT=/tmp/aot_e1m1/libaot_e1m1.so; RT=/tmp/doom_gpu_target/release/doom_rt; G=/tmp/doom_gpu_target/release/doom_gpu
V="--pin-draft 63 --verifier-cpus 0-30,32-62"
for rep in 1 2 3; do
  $RT --mode e1m1 --frames 12 --workers 16 --aot $AOT --quiet --json /tmp/gpuv/final/cpu_base_r$rep.json >/dev/null 2>&1
  $RT --mode e1m1 --frames 12 --workers 16 --aot $AOT --quiet $V --json /tmp/gpuv/final/cpu_pin_r$rep.json >/dev/null 2>&1
  $RT --mode e1m1 --frames 12 --workers 16 --aot $AOT --quiet --pin-draft 63 --verifier-cpus 0-23,32-55 --json /tmp/gpuv/final/cpu_pinccd_r$rep.json >/dev/null 2>&1
  $G --mode e1m1 --frames 12 --aot $AOT --K 1024 --S 256 --cpu-workers 16 --cpu-queue 2 $V --quiet --json /tmp/gpuv/final/hyb_q2_pin_r$rep.json >/dev/null 2>&1
  $G --mode e1m1 --frames 12 --aot $AOT --K 1024 --S 256 --cpu-workers 16 --cpu-queue 1 $V --quiet --json /tmp/gpuv/final/hyb_q1_pin_r$rep.json >/dev/null 2>&1
  $G --mode e1m1 --frames 12 --aot $AOT --K 1024 --S 128 $V --quiet --json /tmp/gpuv/final/gpu_pin_r$rep.json >/dev/null 2>&1
done
echo FINAL_DONE
