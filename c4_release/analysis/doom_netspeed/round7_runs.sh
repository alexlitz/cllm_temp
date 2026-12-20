#!/bin/bash
# round 7: round6_runs.sh with round-7 paths (scratch /dev/shm/w8ns7, logs ~/c4_runs/wave8_netspeed7, results7) and the
# round-6 loop settings (drafter process with native slots, native host decode, numpy seeding, loop v3).
# *[draft -- AI-written, pending review]*
# usage: [EV=v9] [TAG=..] [KINDS=..] [CHUNK=..] round7_runs.sh DEV what...   (what: as round6_runs.sh)
export S=${S:-/dev/shm/w8ns7} W=${W:-/home/alexlitz/c4_runs/wave8_netspeed7}
export O=${O:-$(cd "$(dirname "$0")" && pwd)/results7}
export NS_DRAFT_PROC=${NS_DRAFT_PROC:-1} NS_DRAFT_NATIVE=${NS_DRAFT_NATIVE:-1} NS_HOST_NATIVE=${NS_HOST_NATIVE:-1}
export NS_FAST_SEED=${NS_FAST_SEED:-1} NS_LOOP=${NS_LOOP:-3} EV=${EV:-v9}
mkdir -p $O $W
exec "$(dirname "$0")/round6_runs.sh" "$@"
