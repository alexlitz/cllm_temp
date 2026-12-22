#!/bin/bash
# round 11: the recorded fp32 stream hashes through v13 -- loop v3 (token mode, as round 10) and loop v4 (records mode:
# lazy acceptance, deferred / crossed requests).  steps-opt dd7124e4 1-10 (c86a3753...), lean 1-10 (05749b3d...),
# faithful script 1-25 (8c883187...).  *[draft -- AI-written, pending review]*
D=$(cd "$(dirname "$0")/.." && pwd)
export S=${S:-/dev/shm/w11} W=${W:-/home/alexlitz/c4_runs/wave11_netspeed13} O=${O:-$D/results11} EV=v13
LOOP=3 NS11_REC=0 bash $D/round6_hash.sh cuda:1 fp32:o2:8400000 fp32:lean10:8400000 fp32:s25:8400000
LOOP=4 NS11_REC=1 NS_FD_WORKERS=4 NS_HASH_THREADS=4 bash $D/round6_hash.sh cuda:1 fp32:o2:16800000 fp32:lean10:16800000 fp32:s25:16800000
