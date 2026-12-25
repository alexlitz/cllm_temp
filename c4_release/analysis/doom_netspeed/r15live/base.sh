#!/bin/bash
# wave 15: the NON-LIVE baseline of a live session's length on the same image and GPU: the scripted walk_7 keys through the
# same pipeline flags (frames 1..40*SECONDS), with the machine state recorded before and after.  usage: base.sh NAME DEV SECONDS [--f]
NAME=$1; DEV=$2; SECS=$3; F=""
[ "$4" = "--f" ] && F=1
R15=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$R15/../../.." && pwd)
PY=${PY:-/home/alexlitz/.pyenv/versions/3.12.6/bin/python3}
O=/dev/shm/w15live/$NAME; L=${L:-$HOME/c4_runs/wave15_live_input/logs}
rm -rf "$O"; mkdir -p "$O" "$L"
cd "$WT"
if [ -n "$F" ]; then IMG=~/c4_runs/steps_opt/r3_o3.c4img; PC=/dev/shm/w14f/prefix_r3_fp32.pkl; CK=/dev/shm/w14f/refck_r3_walk7/frame00_read.pkl
else IMG=~/c4_runs/steps_opt/r2_e_o2.c4img; PC=/dev/shm/w14f/prefix_e_fp32.pkl; CK=/dev/shm/w14f/refck_e_walk7/frame00_read.pkl; fi
# (wave 16) another image with its own prefix cache and frame-0 checkpoint (e.g. the session-length images)
IMG=${LLMVM_IMG:-$IMG}; PC=${LLMVM_PREFIX:-$PC}; CK=${LLMVM_CKPT:-$CK}
NF=$((SECS * 40))
snap() { taskset -c 0-3 "$PY" -c "import json; from c4_min.minparam_frames.live_job import machine_snapshot; print(json.dumps(machine_snapshot()))" > "$1" 2>/dev/null; }
snap "$O/machine_start.json"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NS_DRAFT_PROC=1 NS_FAST_SEED=1 NS_HASH_THREADS=8 NS_LOOP=4 NS_FD_WORKERS=4 NS_DRAFT_NATIVE=1 NS_HOST_NATIVE=1
export NS11_REC=1 NS14_HASH_ASYNC=1 NS_NO_FINAL_CKPT=1 NS14_HASH_CPUS=16-23 NS14_DRAFT_CPUS=48-55
date +%s.%N > "$O/t_submit"
flock -w ${LOCKWAIT:-1800} ~/c4_runs/gpu_bench.lock taskset -c 0-7,32-39 "$PY" -m c4_min.minparam_frames.e1m1_faithful gpu --kind fp32 --dev $DEV \
  --ckpt $CK --img $IMG --expect "" --compact --wordhex --frames $NF --ev v14 --pipe --need-gib 8 --chunk 16800000 \
  --prefix-cache $PC --keys walk_7 --want analysis/doom_steps_opt/results/gate_faithful_walk7_1100.json --out $O > $L/$NAME.log 2>&1
RC=$?
date +%s.%N > "$O/t_done"
snap "$O/machine_end.json"
echo "rc=$RC $NAME $(date +%T)" >> $L/rc.txt
exit $RC
