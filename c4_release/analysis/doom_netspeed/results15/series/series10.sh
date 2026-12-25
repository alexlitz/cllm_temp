#!/bin/bash
# series 10: the same 110-frame stream alone in each worker slot: worker 0's cores (0-7, hash 16-23, drafter 48-55) on cuda:0
# against worker 1's cores (8-15, hash 24-31, drafter 56-63) on cuda:1 (W0=1), alternating, no probes
cd /home/alexlitz/c4_runs/wave14_netspeed_two_workers
for r in 1 2; do
  W0=0 DEVS=cuda:0 NOCHASE=1 SAMPLER=0 ./run.sh s0_$r walk1
  W0=1 DEVS=cuda:1 NOCHASE=1 SAMPLER=0 ./run.sh s1_$r walk1
done
echo SERIES10 DONE
