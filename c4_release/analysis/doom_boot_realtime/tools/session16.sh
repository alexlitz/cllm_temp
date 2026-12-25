#!/bin/bash
# (wave 16) one measurement session under ONE acquisition of the two shared bench locks: the served worker pair is started, the
# boot runs and their seeded baselines go through it back to back, the pair is stopped.  *[draft -- AI-written, pending review]*
# usage: session16.sh TAG [REPS=2]         results analysis/doom_boot_realtime/results/segments_<TAG>_*.json, log w/runs16.log
#   env: MM=65536 (NS16_MAX_MERGE of the workers; MM= for the default 4,096), IMGF=1 (ff751b71), QUIET=1 (label only: written to the log),
#        ONLY="b1 s1 b2 s2 b2bal" (which runs; also b2long / s2long: boot,0,550,1099 and its seeded baseline), BAL=70 (the balanced split frame)
T=$(cd "$(dirname "$0")" && pwd)
LOCKB=${LOCKB:-$HOME/c4_runs/gpu_bench.lock}; LOCKL=${LOCKL:-$HOME/c4_runs/gpu1_long.lock}
if [ -z "$HELD" ]; then exec env HELD=1 flock $LOCKL flock $LOCKB "$0" "$@"; fi
TAG=$1; REPS=${2:-2}
export S=${S:-/dev/shm/w16boot}; mkdir -p $S
export LOCK=$S/own_q.lock LOCK1=$S/own_1.lock
export W=${W:-$HOME/c4_runs/wave16_boot_realtime/w}; mkdir -p $W
[ -n "${MM-65536}" ] && export NS16_MAX_MERGE=${MM-65536}
ONLY=${ONLY:-b1 s1 b2 s2 b2bal}; BAL=${BAL:-70}
echo "#### $(date '+%F %T') session $TAG reps $REPS MM=${NS16_MAX_MERGE:-4096} IMGF=${IMGF:-0} QUIET=${QUIET:-0} load $(cut -d' ' -f1-3 /proc/loadavg) MemAvailable $(awk '/MemAvailable/ {print $2}' /proc/meminfo) kB" >> $W/runs16.log
has() { case " $ONLY " in *" $1 "*) return 0;; esac; return 1; }
# one GPU first (worker 0 alone on cuda:0), then the pair
if has b1 || has s1; then
  DEVS="cuda:0" $T/runs16.sh start || exit 1
  for i in $(seq 1 $REPS); do
    has b1 && DEVS="cuda:0" $T/runs16.sh run ${TAG}_b1_$i boot,110 | head -1
    has s1 && DEVS="cuda:0" $T/runs16.sh run ${TAG}_s1_$i 0,110 | head -1
  done
  $T/runs16.sh stop
fi
if has b2 || has s2 || has b2bal || has b2long || has s2long; then
  DEVS="cuda:1 cuda:0" $T/runs16.sh start || exit 1
  for i in $(seq 1 $REPS); do
    has b2 && DEVS="cuda:1 cuda:0" $T/runs16.sh run ${TAG}_b2_$i boot,0,55,110 | head -1
    has s2 && DEVS="cuda:1 cuda:0" $T/runs16.sh run ${TAG}_s2_$i 0,55,110 | head -1
    has b2bal && DEVS="cuda:1 cuda:0" $T/runs16.sh run ${TAG}_b2bal_$i boot,0,$BAL,110 | head -1
    has b2long && DEVS="cuda:1 cuda:0" $T/runs16.sh run ${TAG}_b2long_$i boot,0,550,1099 | head -1
    has s2long && DEVS="cuda:1 cuda:0" $T/runs16.sh run ${TAG}_s2long_$i 0,550,1099 | head -1
  done
  $T/runs16.sh stop
fi
echo "#### $(date '+%F %T') session $TAG done; psm blocks now $(ls /dev/shm/psm_* 2>/dev/null | wc -l)" >> $W/runs16.log
tail -40 $W/runs16.log | grep -E "rc=|####"
