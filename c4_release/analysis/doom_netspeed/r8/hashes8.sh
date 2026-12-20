#!/bin/bash
# round 8: the recorded Doom stream hashes through evaluator EV (default v10) on the three builds, one GPU (cuda:1, lock
# held per run): steps-opt dd7124e4 1-10 (c86a3753), lean 1-10 (05749b3d), faithful script 1-25 (8c883187).
# *[draft -- AI-written, pending review]*   usage: hashes8.sh [KINDS...]
D=$(cd "$(dirname "$0")/.." && pwd)
export S=${S:-/dev/shm/w8ns8} W=${W:-/home/alexlitz/c4_runs/wave8_netspeed8} O=${O:-$D/results8}
export NS_HASH_THREADS=${NS_HASH_THREADS:-4} EV=${EV:-v10}
KINDS=${*:-fp32 fp64 mixed-plan}
for k in $KINDS; do
  c=8400000; [ "$k" != fp32 ] && c=4200000
  "$D/round6_hash.sh" cuda:1 "${k}:o2:${c}" "${k}:lean10:${c}" "${k}:s25:${c}"
done
