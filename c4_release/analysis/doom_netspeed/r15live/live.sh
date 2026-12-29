#!/bin/bash
# wave 15: ONE live session on ONE GPU with a fresh worker process (the direct path; for a persistent worker use
# c4_min.minparam_frames.live_job).  Everything is recorded: the session directory (the orchestrator's summary.json,
# events.jsonl, frames.tsv), the job directory (result.json), the machine state before and after (who else was on the box).
#
# usage: live.sh NAME DEV LEAD SECONDS [--f] [--boot] [--ref] [--record FILE] [--role solo|leader|follower]
#                         [--session NAME] [--cores "0-7,32-39"] [--hash-cpus 16-23] [--draft-cpus 48-55] PEER...
#   --f       the ff751b71 image (r3_o3.c4img); default the e8d9b910 image (r2_e_o2.c4img)
#   --boot    from the program start (no frame-0 checkpoint); default from the frame-0 read checkpoint
#   --ref     also replay the committed key log on the reference VM (about 1 fps: short sessions only)
#   --role    two GPUs (two.sh): leader = commits the key batches; follower = the displayed session (waits for the leader)
#   PEER      poisson:MEAN_MS:SEED | bot:SEED | file[:DIR]   (repeatable)
# session dir /dev/shm/llmvm_live/w15/NAME, job dir /dev/shm/w15live/NAME, logs $L/NAME.log
# Speed figures from this script are only measurements under ~/c4_runs/gpu_bench.lock on a quiet box (the lock is taken
# unless LOCKED=1 says the caller holds it; a queued job's measurement is never run beside).
NAME=$1; DEV=$2; LEAD=$3; SECS=$4; shift 4
FIMG=; BOOT=; REF=; REC=; ROLE=solo; SESSION=$NAME; CORES=0-7,32-39; HC=16-23; DC=48-55; PEERS=()
while [ $# -gt 0 ]; do case "$1" in
  --boot) BOOT=1;; --ref) REF=1;; --record) REC=$2; shift;; --f) FIMG=1;;
  --role) ROLE=$2; shift;; --session) SESSION=$2; shift;; --cores) CORES=$2; shift;;
  --hash-cpus) HC=$2; shift;; --draft-cpus) DC=$2; shift;; *) PEERS+=("$1");; esac; shift; done
R15=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$R15/../../.." && pwd)
PY=${PY:-/home/alexlitz/.pyenv/versions/3.12.6/bin/python3}
S=/dev/shm/llmvm_live/w15/$SESSION; O=/dev/shm/w15live/$NAME; L=${L:-$HOME/c4_runs/wave15_live_input/logs}
rm -rf "$O"; mkdir -p "$O" "$L"
if [ "$ROLE" != follower ]; then rm -rf "$S"; mkdir -p "$S"; fi     # the follower never touches the session directory
cd "$WT"
if [ -n "$FIMG" ]; then IMG=~/c4_runs/steps_opt/r3_o3.c4img; PC=/dev/shm/w14f/prefix_r3_fp32.pkl; CK=/dev/shm/w14f/refck_r3_walk7/frame00_read.pkl
else IMG=~/c4_runs/steps_opt/r2_e_o2.c4img; PC=/dev/shm/w14f/prefix_e_fp32.pkl; CK=/dev/shm/w14f/refck_e_walk7/frame00_read.pkl; fi
# (wave 16) another image with its own prefix cache and frame-0 checkpoint (e.g. the session-length images)
IMG=${LLMVM_IMG:-$IMG}; PC=${LLMVM_PREFIX:-$PC}; CK=${LLMVM_CKPT:-$CK}
[ -n "$BOOT" ] && CK=boot
PA=(); for p in "${PEERS[@]}"; do PA+=(--peer "$p"); done
[ -n "$REC" ] && PA+=(--record-keys "$REC")
# (wave 16 integration) LLMVM_MIN_FRAMES=N [LLMVM_MAX_SECONDS=S]: the session does not end at SECONDS before N frames are
# verified (live_play --min-frames; a gate on a loaded machine)
[ -n "$LLMVM_MIN_FRAMES" ] && PA+=(--min-frames "$LLMVM_MIN_FRAMES")
[ -n "$LLMVM_MAX_SECONDS" ] && PA+=(--max-seconds "$LLMVM_MAX_SECONDS")
RA=(); [ "$ROLE" != solo ] && RA=(--role "$ROLE")
snap() { taskset -c 0-3 "$PY" -c "import json; from c4_min.minparam_frames.live_job import machine_snapshot; print(json.dumps(machine_snapshot()))" > "$1" 2>/dev/null; }
[ "$ROLE" != follower ] && snap "$O/machine_start.json"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NS_DRAFT_PROC=1 NS_FAST_SEED=1 NS_HASH_THREADS=8 NS_LOOP=4 NS_FD_WORKERS=4 NS_DRAFT_NATIVE=1 NS_HOST_NATIVE=1
export NS11_REC=1 NS14_HASH_ASYNC=1 NS_NO_FINAL_CKPT=1 NS14_HASH_CPUS=$HC NS14_DRAFT_CPUS=$DC
[ -n "$REF" ] && export NS15_REFERENCE=1
FLOCK="flock -w ${LOCKWAIT:-1800} $HOME/c4_runs/gpu_bench.lock"; [ -n "$LOCKED" ] && FLOCK=""
MODULE=c4_min.minparam_frames.e1m1_faithful
if [ "${LLMVM_PACE_DISPLAY:-0}" = 1 ]; then MODULE=analysis.doom_live.paced; fi
date +%s.%N > "$O/t_submit"
$FLOCK taskset -c $CORES "$PY" -m "$MODULE" gpu --kind fp32 --dev "$DEV" \
  --ckpt $CK --img $IMG --expect "" --compact --wordhex --frames 10000000 --ev v14 --pipe --need-gib 8 --chunk 16800000 \
  --prefix-cache $PC --want "" --keys live:$S --lead $LEAD --seconds $SECS "${RA[@]}" "${PA[@]}" --out $O > $L/$NAME.log 2>&1
RC=$?
date +%s.%N > "$O/t_done"
[ "$ROLE" != follower ] && snap "$O/machine_end.json"
echo "rc=$RC $NAME $(date +%T)" >> $L/rc.txt
exit $RC
