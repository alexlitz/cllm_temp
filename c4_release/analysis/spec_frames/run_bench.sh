#!/bin/bash
# plain vs speculative tokens/s per build (CPU, 1 thread)
cd "$(dirname "$0")/../.."
for b in "fp64" "fp32" "fp64 neural" "fp64 tool" "fp32 neural" "fp32 tool"; do
  set -- $b
  io=""; tag=$1; [ -n "$2" ] && io="--io $2" && tag=$1-$2
  nice -n 10 python -m c4_min.minparam_frames.spec_bench --kind $1 $io --chunks 280 1120 --out analysis/spec_frames/bench_$tag.json 2>&1 | tail -1
done
