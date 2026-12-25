#!/bin/bash
# series 2: one worker (cuda:0, default layout) next to controlled loads on the second worker's CCDs (8-15, 24-31)
cd /home/alexlitz/c4_runs/wave14_netspeed_two_workers
CPUS="8,9,10,11,12,13,14,15,24,25,26,27,28,29,30,31"
SPIN="for c in 8 9 10 11 12 13 14 15 24 25 26 27 28 29 30 31; do ./clkprobe \$c 100 150 >/dev/null & done; wait"
./run.sh m0 walk1
BURN="./memprobe read $CPUS 128 150 10" WAIT=3 ./run.sh r10 walk1
BURN="$SPIN" WAIT=3 ./run.sh c1 walk1
BURN="./memprobe read $CPUS 128 150 25" WAIT=3 ./run.sh r25 walk1
./run.sh m1 walk1
BURN="./memprobe read $CPUS 128 150" WAIT=3 ./run.sh rx walk1
BURN="./memprobe read $CPUS 128 150 10" WAIT=3 ./run.sh r10b walk1
BURN="$SPIN" WAIT=3 ./run.sh c2 walk1
echo SERIES2 DONE
