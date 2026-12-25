#!/bin/bash
# series 3: two workers (cuda:0, cuda:1 [contended]), alternating: default vs the spare's set-up on the worker's cores
cd /home/alexlitz/c4_runs/wave14_netspeed_two_workers
for r in 1 2; do
  ./run.sh t$r walk2
  NS14_SPARE_CPUS=worker ./run.sh s$r walk2
done
echo SERIES3 DONE
