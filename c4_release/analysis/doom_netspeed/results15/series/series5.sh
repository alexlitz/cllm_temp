#!/bin/bash
# series 5: one worker and two workers, alternating knobs off (o/u) vs on (k/v: early hash + scan decode + piecewise hash +
# spare set-up on the worker's cores)
cd /home/alexlitz/c4_runs/wave14_netspeed_two_workers
K="NS14_EARLY_HASH=1 NS14_DEC_ST=1 NS14_HASH_PIECE=65536 NS14_SPARE_CPUS=worker"
for r in 1 2; do
  ./run.sh o$r walk1
  env $K ./run.sh k$r walk1
done
for r in 1 2; do
  ./run.sh u$r walk2
  env $K ./run.sh v$r walk2
done
echo SERIES5 DONE
