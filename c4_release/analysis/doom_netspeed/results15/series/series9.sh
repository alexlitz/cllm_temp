#!/bin/bash
# series 9: the H2D copy's own duration (NS14_UPLOAD_T=1) — one worker on cuda:1, knobs off (t) x3 and on (q) x1
cd /home/alexlitz/c4_runs/wave14_netspeed_two_workers
K="NS14_EARLY_HASH=1 NS14_DEC_ST=1 NS14_HASH_PIECE=65536 NS14_SPARE_CPUS=worker"
for r in 1 2 3; do NS14_UPLOAD_T=1 DEVS=cuda:1 ./run.sh t$r walk1; done
env $K NS14_UPLOAD_T=1 DEVS=cuda:1 ./run.sh q1 walk1
echo SERIES9 DONE
