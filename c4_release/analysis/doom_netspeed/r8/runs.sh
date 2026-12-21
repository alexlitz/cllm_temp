#!/bin/bash
# round 8: round6_runs.sh with round-8 paths (scratch /dev/shm/w8ns8, logs ~/c4_runs/wave8_netspeed8, results8) and the
# round-6/7 loop settings (drafter process with native slots, native host decode, numpy seeding, loop v3, threaded hash).
# *[draft -- AI-written, pending review]*
# usage: [EV=v10] [TAG=..] [KINDS=..] [CHUNK=..] [IMG=..] runs.sh DEV what...   (what: as round6_runs.sh)
D=$(cd "$(dirname "$0")/.." && pwd)
export S=${S:-/dev/shm/w8ns8} W=${W:-/home/alexlitz/c4_runs/wave8_netspeed8}
export O=${O:-$D/results8}
export NS_DRAFT_PROC=${NS_DRAFT_PROC:-1} NS_DRAFT_NATIVE=${NS_DRAFT_NATIVE:-1} NS_HOST_NATIVE=${NS_HOST_NATIVE:-1}
export NS_FAST_SEED=${NS_FAST_SEED:-1} NS_LOOP=${NS_LOOP:-3} NS_HASH_THREADS=${NS_HASH_THREADS:-4} EV=${EV:-v9}
mkdir -p $O $W
exec "$D/round6_runs.sh" "$@"
