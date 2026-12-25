#!/bin/bash
# series 4: (a) the decode microbenchmark (decbench.py) in its placements; (b) one worker next to a pinned-memory H2D copy
# loop on cuda:1 (PCIe / IOMMU), alternating with a baseline
cd /home/alexlitz/c4_runs/wave14_netspeed_two_workers
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3
bash series_decbench.sh 2>&1 | grep -v '^$'
./run.sh n0 walk1
BURN="$PY dmaburn.py cuda:1 150 32" WAIT=3 ./run.sh d1 walk1
BURN="$PY dmaburn.py cuda:1 150 32 3" WAIT=3 ./run.sh d3 walk1
./run.sh n1 walk1
BURN="$PY dmaburn.py cuda:1 150 32" WAIT=3 ./run.sh d1b walk1
echo SERIES4 DONE
