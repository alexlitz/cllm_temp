#!/bin/bash
cd /home/alexlitz/c4_wt/spec-frames/c4_release
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for kind in fp64 fp32; do
  nice -n 10 python -m c4_min.minparam_frames.selfemu --kind $kind --engine spec --out analysis/spec_frames/selfemu_${kind}_sum_spec.json 2>&1 | tail -1
  for w in div mod subneg mul cmp; do
    nice -n 10 python -m c4_min.minparam_frames.selfemu --kind $kind --which alu:$w --engine spec --out analysis/spec_frames/selfemu_${kind}_${w}_spec.json 2>&1 | tail -1
  done
done
