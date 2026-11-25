#!/bin/bash
cd /tmp; AOT=/tmp/aot_e1m1/libaot_e1m1.so; RT=/tmp/doom_gpu_target/release/doom_rt; G=/tmp/doom_gpu_target/release/doom_gpu
for rep in 1 2 3; do
  $G --mode e1m1 --draft-only --aot $AOT --frames 12 --K 8192 --S 32 --recycle > /tmp/gpuv/draft/alone_r$rep.json 2>/dev/null
  $RT --mode e1m1 --frames 12 --workers 16 --aot $AOT --quiet --json /tmp/gpuv/draft/base_r$rep.json >/dev/null 2>&1
  $RT --mode e1m1 --frames 12 --workers 16 --aot $AOT --quiet --ext-cache --json /tmp/gpuv/draft/extc_r$rep.json >/dev/null 2>&1
  $RT --mode e1m1 --frames 12 --workers 16 --aot $AOT --quiet --pin-draft 63 --verifier-cpus 0-62 --json /tmp/gpuv/draft/pin_r$rep.json >/dev/null 2>&1
  $RT --mode e1m1 --frames 12 --workers 16 --aot $AOT --quiet --nice-verifiers 10 --json /tmp/gpuv/draft/nice_r$rep.json >/dev/null 2>&1
  $RT --mode e1m1 --frames 12 --workers 16 --aot $AOT --quiet --pin-draft 63 --verifier-cpus 0-62 --nice-verifiers 10 --ext-cache --json /tmp/gpuv/draft/all_r$rep.json >/dev/null 2>&1
  $RT --mode e1m1 --frames 12 --workers 8 --aot $AOT --quiet --json /tmp/gpuv/draft/w8_r$rep.json >/dev/null 2>&1
  $RT --mode e1m1 --frames 12 --workers 24 --aot $AOT --quiet --json /tmp/gpuv/draft/w24_r$rep.json >/dev/null 2>&1
done
echo DRAFT_SERIES_DONE
