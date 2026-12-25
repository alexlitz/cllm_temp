#!/bin/bash
# series 6: one worker, knobs off (o) vs on with the C piecewise hash (k), two rounds
cd /home/alexlitz/c4_runs/wave14_netspeed_two_workers
K="NS14_EARLY_HASH=1 NS14_DEC_ST=1 NS14_HASH_PIECE=65536 NS14_SPARE_CPUS=worker"
for r in 3 4; do
  ./run.sh o$r walk1
  env $K ./run.sh k$r walk1
done
echo SERIES6 DONE
