#!/bin/bash
# wave 15: the long two-GPU REPLAY, sustained: the ported 10-minute bot session's committed key log, frames 1-N in two
# segments (cuda:1: 1..N/2, cuda:0: N/2+1..N, at the same time) through ONE persistent worker pair, R times back to back.
# N is bounded by the machine's input region (NOTES.md §11): with this log the region is full at frame ~2,490, so the
# default is N=2400 (the first run with N=6000 was refused at frame 2,491: "input reservation exhausted").  Every frame is
# compared with the reference VM's; soak_report.py makes the table.   *[draft — AI-written, pending review]*
# usage: soak_chain.sh NAME [R=1] [N=2400]        results ~/c4_runs/wave15_live_input/soak/NAME
# The two bench locks are held for the whole chain (no other measurement between the replays); runs15.sh gets private ones.
if [ -z "$HELD" ]; then exec env HELD=1 flock $HOME/c4_runs/gpu1_long.lock flock $HOME/c4_runs/gpu_bench.lock "$0" "$@"; fi
export LOCKQ=$HOME/c4_runs/wave15_live_input/private_q.lock LOCK1=$HOME/c4_runs/wave15_live_input/private_1.lock
NAME=$1; R=${2:-1}; N=${3:-2400}
R15=$(cd "$(dirname "$0")" && pwd); WT=$(cd "$R15/../../.." && pwd)
PY=${PY:-/home/alexlitz/.pyenv/versions/3.12.6/bin/python3}
B=$HOME/c4_runs/wave15_live_input
S=/dev/shm/w15f; mkdir -p $S $B/w15/refck_soak $B/soak/$NAME $B/logs
[ -e $S/prefix_e_fp32.pkl ] || ln -s /dev/shm/w14f/prefix_e_fp32.pkl $S/prefix_e_fp32.pkl
[ -e $S/refck_e_walk7 ] || ln -s /dev/shm/w14f/refck_e_walk7 $S/refck_e_walk7
[ -e $S/refck_soak ] || ln -s $B/w15/refck_soak $S/refck_soak          # the reference checkpoints live on disk
cd $WT
export S W=$B/w15 O=$B/soak/$NAME LOG=$B/logs/soak_$NAME.log KIND=fp32 PERSIST=1 N BND=$((N / 2))
export IMGDIR=$HOME/c4_runs/steps_opt
$PY -c "import json,sys; from c4_min.minparam_frames.live_job import machine_snapshot; json.dump(machine_snapshot(), open(sys.argv[1], 'w'))" $O/machine_start.json
date +%s.%N > $O/t_start
TAG=${NAME}_start bash analysis/doom_netspeed/r14tw/runs15.sh x start || { echo "start failed"; exit 1; }
RC=0
for i in $(seq 1 $R); do
  for sd in $S/serve_*; do p=$(cat $sd/pid); echo "$i $(date +%s.%N) $p $(grep VmRSS /proc/$p/status | awk '{print $2}') $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | grep "^$p," | cut -d, -f2) $(df --output=used -B1M /dev/shm | tail -1)"; done >> $O/resources.txt
  TAG=${NAME}_r$i bash analysis/doom_netspeed/r14tw/runs15.sh x soak > $O/run_r$i.out 2>&1 || { RC=1; echo "replay $i failed"; tail -c 300 $O/run_r$i.out; break; }
done
for sd in $S/serve_*; do [ -f $sd/pid ] && { p=$(cat $sd/pid); echo "end $(date +%s.%N) $p $(grep VmRSS /proc/$p/status | awk '{print $2}') $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | grep "^$p," | cut -d, -f2) $(df --output=used -B1M /dev/shm | tail -1)"; }; done >> $O/resources.txt
date +%s.%N > $O/t_end
TAG=${NAME} bash analysis/doom_netspeed/r14tw/runs15.sh x stop
$PY -c "import json,sys; from c4_min.minparam_frames.live_job import machine_snapshot; json.dump(machine_snapshot(), open(sys.argv[1], 'w'))" $O/machine_end.json
$PY $R15/soak_report.py $O
exit $RC
