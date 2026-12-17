#!/bin/sh
# Build libgpu_verify.so (CUDA verifier lanes).  --fmad=false: no a*b+c contraction; no
# fast-math (IEEE div, no FTZ).  sm_86 = RTX A5000.
set -e
cd "$(dirname "$0")"
OUT=${GPU_OUT:-/tmp/doom_gpu_target/libgpu_verify.so}
mkdir -p "$(dirname "$OUT")"
# host compiler: gcc 16 headers are not accepted by nvcc 13.2; use gcc-15/14 when present
CCBIN=${CCBIN:-$(command -v g++-15 || command -v g++-14 || command -v g++)}
/opt/cuda/bin/nvcc -ccbin "$CCBIN" -O3 --fmad=false -prec-div=true -prec-sqrt=true -ftz=false -arch=sm_86 \
  -cudart static -Xcompiler -fPIC -shared -o "$OUT" gpu_verify.cu
echo "built $OUT"
