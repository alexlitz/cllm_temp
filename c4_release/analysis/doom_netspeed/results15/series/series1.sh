#!/bin/bash
# alternating one-worker series: A = default layout, B = drafter on its own CCD (24-31)
cd /home/alexlitz/c4_runs/wave14_netspeed_two_workers
for r in 1 2 3; do
  ./run.sh a$r walk1
  DC=24 ./run.sh b$r walk1
done
echo SERIES1 DONE
