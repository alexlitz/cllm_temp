#!/bin/bash
# interleaved series: CPU-only baseline (doom_rt, canonical config) vs GPU and GPU+CPU (doom_gpu)
cd /tmp
AOT=/tmp/aot_e1m1/libaot_e1m1.so
for rep in 1 2 3; do
  /tmp/doom_gpu_target/release/doom_rt --mode e1m1 --frames 12 --workers 16 --aot $AOT --quiet --json /tmp/gpuv/series/cpu_w16_r$rep.json > /dev/null 2>&1
  /tmp/doom_gpu_target/release/doom_gpu --mode e1m1 --frames 12 --aot $AOT --K 1024 --S 128 --quiet --json /tmp/gpuv/series/gpu_only_r$rep.json > /dev/null 2>&1
  /tmp/doom_gpu_target/release/doom_gpu --mode e1m1 --frames 12 --aot $AOT --K 1024 --S 128 --cpu-workers 8 --cpu-queue 1 --quiet --json /tmp/gpuv/series/gpu_cpu8q1_r$rep.json > /dev/null 2>&1
  /tmp/doom_gpu_target/release/doom_gpu --mode e1m1 --frames 12 --aot $AOT --K 1024 --S 128 --cpu-workers 16 --cpu-queue 1 --quiet --json /tmp/gpuv/series/gpu_cpu16q1_r$rep.json > /dev/null 2>&1
  /tmp/doom_gpu_target/release/doom_gpu --mode e1m1 --frames 12 --aot $AOT --K 1024 --S 128 --cpu-workers 16 --cpu-queue 2 --quiet --json /tmp/gpuv/series/gpu_cpu16q2_r$rep.json > /dev/null 2>&1
done
echo SERIES_DONE
