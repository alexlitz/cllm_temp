#!/bin/bash
# run helper for the wave14 two-worker attribution: wraps r14tw/runs14.sh (= r13/runs13q.sh with the core sets as parameters)
# with private locks (the shared bench locks are NOT taken: the machine is shared anyway and the coordinator takes the
# final numbers), my results dir, the sampler, per-CCD DRAM-latency probes (memprobe chase) and a log of the GPU tenants
# and the load average before / after each run.
# usage: run.sh TAG WHAT...        (WHAT as runs13q.sh: walk walkf walk1 walk1f walk2 walk2f)
# env: WC/HC/DC/HP/DP (core sets, see runs14.sh; DC="" unpinned), DEVS (space separated; default "cuda:0" for one-worker
#      targets, "cuda:0 cuda:1" for two), DEV1 (cuda:0), SAMPLER=1, PROF=1 -> NS12_LOOPPROF=1, CHASE="39 47 55 63" (chasers),
#      NOCHASE=1, BURN="shell command" started (own process group) WAIT seconds (default 1) before the run and killed after.
# (portable) WT is the c4_release tree whose code runs (default: the one this script is in), MY the work folder (results/, runs.log,
# compiled probes; its sampler and memprobe are taken from this script's folder), PY as in runs14.sh.  All three are environment
# overrides.  On a machine of your own use try_here.sh (same folder), which sets them.
MY=${MY:-/home/alexlitz/c4_runs/wave14_netspeed_two_workers}
TOOLS=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
WT=${WT:-$(cd "$TOOLS/../../../.." && pwd)}
PY=${PY:-$([ -x /home/alexlitz/.pyenv/versions/3.12.6/bin/python3 ] && echo /home/alexlitz/.pyenv/versions/3.12.6/bin/python3 || command -v python3)}
TAG=$1; shift
export S=${S:-/dev/shm/w14f} W=${W:-$MY/w} O=${O:-$MY/results} KIND=${KIND:-fp32} EV=${EV:-v14} TAG=$TAG
export LOCK1=${LOCK1:-$S/own.lock} LOCKQ=${LOCKQ:-$S/ab_bench.lock}
mkdir -p "$S"
export DEV1=${DEV1:-cuda:0}
case "$1" in walk1*|walk|walkf|w20*) DEVS=${DEVS:-cuda:0} ;; *) DEVS="${DEVS:-cuda:0 cuda:1}" ;; esac
export DEVS
export WC=${WC-0} HC=${HC-16} DC=${DC-48} HP=${HP-1} DP=${DP-1}
[ "${PROF:-1}" = 1 ] && export NS12_LOOPPROF=1
mkdir -p "$S" "$W" "$O"
LOG=$MY/runs.log
export LOG
# (round 15) PERSIST=1: the served worker pair is started once per image and kept across runs (runs15.sh); `./run.sh x stop` stops it
RUNNER=$WT/analysis/doom_netspeed/r14tw/runs14.sh
[ "${PERSIST:-0}" = 1 ] && RUNNER=$WT/analysis/doom_netspeed/r14tw/runs15.sh
if [ "$1" = stop ] || [ "$1" = status ]; then bash $RUNNER "$@"; exit $?; fi
echo "== $(date +%H:%M:%S) TAG=$TAG what=$* WC=$WC HC=$HC DC='$DC' HP=$HP DP=$DP HASH_THREADS=${NS_HASH_THREADS:-8} FD_WORKERS=${NS_FD_WORKERS:-4} DEVS='$DEVS' BURN='$BURN'" >> $LOG
echo "   compute-apps before: $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr '\n' ';')  $(uptime)" >> $LOG
BURNPID=""; CHPIDS=""
if [ -n "$BURN" ]; then
  setsid bash -c "$BURN" > $W/burn_$TAG.out 2>&1 &
  BURNPID=$!
  sleep ${WAIT:-1}
fi
if [ "${NOCHASE:-0}" != 1 ]; then
  rm -f $MY/chase_${TAG}_*.jsonl
  [ -x $MY/memprobe ] || { mkdir -p $MY; gcc -O2 -o $MY/memprobe $TOOLS/memprobe.c; }
  for c in ${CHASE:-39 47 55 63}; do
    $MY/memprobe chase $c 128 60 > $MY/chase_${TAG}_$c.jsonl 2>/dev/null &
    CHPIDS="$CHPIDS $!"
  done
fi
if [ "${SAMPLER:-1}" = 1 ]; then
  rm -f $MY/stop_$TAG
  $PY $TOOLS/sampler.py --out $MY/samples.jsonl --hz 10 --pin ${SPIN:-46} --stopfile $MY/stop_$TAG --match "gpu-serve|spawn_main" > $W/sampler_$TAG.out 2>&1 &
  SPID=$!
  sleep 0.5
fi
T0=$(date +%s.%N)
ls /dev/shm/psm_* 2>/dev/null | sort > $S/psm_before_$TAG.txt
echo "   buddyinfo before: $(grep 'zone *Normal' /proc/buddyinfo | sed 's/  */ /g') | AnonHugePages $(grep AnonHugePages /proc/meminfo | awk '{print $2}') kB, MemAvailable $(grep MemAvailable /proc/meminfo | awk '{print $2}') kB" >> $LOG
bash $RUNNER "$@" > $W/run_$TAG.out 2>&1
RC=$?
T1=$(date +%s.%N)
# (round 14) the drafter's shared-memory blocks must not outlive the run: any new psm_* file that no live process maps is
# logged as a leak and removed (the workers unlink theirs at exit; 127 leaked blocks had filled /dev/shm).
# (ROCm branch / integration) PSM_CLEAN=0: only count the new names and delete nothing -- on a machine where other
# sessions create psm_* blocks during the run (try_here.sh sets it); the count is then "new", not "leaked".
LEAK=0
if [ "${PSM_CLEAN:-1}" = 1 ]; then
  for f in $(ls /dev/shm/psm_* 2>/dev/null | sort | comm -13 "$S/psm_before_$TAG.txt" -); do
    if ! grep -lqs "$(basename $f)" /proc/[0-9]*/maps 2>/dev/null; then LEAK=$((LEAK + 1)); echo "   PSM LEAK (removed, unmapped): $f $(stat -c %s $f) bytes" >> $LOG; rm -f $f; fi
  done
  PSMWORD="psm leak count"
else
  LEAK=$(ls /dev/shm/psm_* 2>/dev/null | sort | comm -13 "$S/psm_before_$TAG.txt" - | wc -l)
  PSMWORD="new psm count (nothing removed)"
fi
rm -f "$S/psm_before_$TAG.txt"
echo "   buddyinfo after:  $(grep 'zone *Normal' /proc/buddyinfo | sed 's/  */ /g') | AnonHugePages $(grep AnonHugePages /proc/meminfo | awk '{print $2}') kB, MemAvailable $(grep MemAvailable /proc/meminfo | awk '{print $2}') kB" >> $LOG
echo "   $PSMWORD: $LEAK  (psm_* files now: $(ls /dev/shm/psm_* 2>/dev/null | wc -l), /dev/shm used/free: $(df -h /dev/shm | tail -1 | awk '{print $3, $4}'))" >> $LOG
if [ -n "$BURNPID" ]; then kill -TERM -- -$BURNPID 2>/dev/null; sleep 0.2; kill -KILL -- -$BURNPID 2>/dev/null; fi
if [ "${SAMPLER:-1}" = 1 ]; then touch $MY/stop_$TAG; sleep 0.3; kill $SPID 2>/dev/null; fi
for p in $CHPIDS; do kill $p 2>/dev/null; done
echo "   rc=$RC wall=$(awk "BEGIN{print $T1 - $T0}")  compute-apps after: $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr '\n' ';')  $(uptime)" >> $LOG
grep -E '"event": "(end|job_done)"' $W/run_$TAG.out | tail -2 | cut -c1-900 >> $LOG
echo "rc=$RC"; grep -E '"event": "(end|job_done)"' $W/run_$TAG.out | tail -2 | cut -c1-900
exit $RC
