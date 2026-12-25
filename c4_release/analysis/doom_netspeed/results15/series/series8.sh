#!/bin/bash
# series 8 (10:30, machine nearly quiet): two workers, placement: default (drafter on the hash cores' SMT siblings: u/v) vs
# the drafter on the worker's own CCD (DC="" : x/y), knobs off (u/x) and on (v/y), alternating
cd /home/alexlitz/c4_runs/wave14_netspeed_two_workers
K="NS14_EARLY_HASH=1 NS14_DEC_ST=1 NS14_HASH_PIECE=65536 NS14_SPARE_CPUS=worker"
for r in 5 6; do
  ./run.sh u$r walk2
  DC="" ./run.sh x$((r - 4)) walk2
done
env $K ./run.sh v5 walk2
DC="" env $K ./run.sh y1 walk2
echo SERIES8 DONE
