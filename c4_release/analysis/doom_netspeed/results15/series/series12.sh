#!/bin/bash
# series 12: the memory-pressure A/B with the sampler on (SPIN=5, no chasers): pressure (16 GB dead tmpfs file) vs none
cd /home/alexlitz/c4_runs/wave14_netspeed_two_workers
P=/dev/shm/w14f/press.bin
for r in 1 2; do
  rm -f $P; NOCHASE=1 SPIN=5 ./run.sh pq_off$r walk2 2>&1 | tail -1 | cut -c1-60
  fallocate -l 16G $P; NOCHASE=1 SPIN=5 ./run.sh pq_on$r walk2 2>&1 | tail -1 | cut -c1-60
done
rm -f $P
echo SERIES12 DONE
