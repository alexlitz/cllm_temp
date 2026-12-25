#!/bin/bash
# series 7 (machine nearly quiet, 10:06): the knobs off (o/u/uf) vs on (k/v/vf) back-to-back and alternating, two rounds:
# walk1 (one worker, cuda:0), walk2 (two workers), walk2f (two workers, ff751b71)
cd /home/alexlitz/c4_runs/wave14_netspeed_two_workers
K="NS14_EARLY_HASH=1 NS14_DEC_ST=1 NS14_HASH_PIECE=65536 NS14_SPARE_CPUS=worker"
for r in 5 6; do
  ./run.sh o$r walk1
  env $K ./run.sh k$r walk1
done
for r in 3 4; do
  ./run.sh u$r walk2
  env $K ./run.sh v$r walk2
  ./run.sh uf$r walk2f
  env $K ./run.sh vf$r walk2f
done
echo SERIES7 DONE
