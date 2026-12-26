#!/bin/bash
# (wave 16) runs with an unseeded boot through the persistent served workers of r14tw/runs15.sh (same worker command, same
# environment, same locks); only the bounds differ: "boot,b0,b1,..." (fast_segments).   *[draft -- AI-written, pending review]*
# usage: runs16.sh start | stop | status | run NAME BOUNDS
#   DEVS="cuda:1 cuda:0" (two workers; segment i goes to worker i mod 2: the boot segment to the FIRST device) or DEVS="cuda:0"
#   run b1 boot,110            one GPU, ONE unseeded stream: step 0 -> frame 110
#   run b2 boot,0,55,110       two GPUs: worker 0 checks the boot while worker 1 runs frames 1-55 seeded at the frame-0 reference
#                              checkpoint; worker 0 then runs 56-110 seeded at frame 55; accepted only if both seams are equal
# env: S scratch (/dev/shm/w16boot), W work, O results, LOCK / LOCK1 the bench locks (the shared ones by default), WC HC DC STEP SIB
# core layout as runs15.sh, JOB_TIMEOUT, IMGF=1 for ff751b71 (r3_o3)
D=$(cd "$(dirname "$0")/.." && pwd); R=$(cd "$D/../.." && pwd); cd "$R"
PY=${PY:-$([ -x $HOME/.pyenv/versions/3.12.6/bin/python3 ] && echo $HOME/.pyenv/versions/3.12.6/bin/python3 || command -v python3)}
S=${S:-/dev/shm/w16boot}; W=${W:-$HOME/c4_runs/wave16_boot_realtime/w}; O=${O:-$D/results}
LOCK=${LOCK:-$HOME/c4_runs/gpu_bench.lock}; LOCK1=${LOCK1:-$HOME/c4_runs/gpu1_long.lock}
KIND=fp32; EV=v14; CHUNK=${CHUNK:-16800000}
mkdir -p $S $W $O
LOG=${LOG:-$W/runs16.log}
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NS12_SEEDPROF=${NS12_SEEDPROF:-0} NS_DRAFT_PROC=1 NS_FAST_SEED=1 NS_HASH_THREADS=${NS_HASH_THREADS:-8} NS_LOOP=4 NS_FD_WORKERS=4 NS_DRAFT_NATIVE=1 NS_HOST_NATIVE=1
export NS11_REC=1 NS14_HASH_ASYNC=1 NS15_LIVE_DRAFT=${NS15_LIVE_DRAFT:-1} NS12_LOOPPROF=${NS12_LOOPPROF:-1}
IMGDIR=${IMGDIR:-$R/analysis/doom_steps_opt/images}
if [ "${IMGF:-0}" = 1 ]; then IMG=$IMGDIR/r3_o3.c4img; RCK=$S/refck_r3_walk7; PX=$S/prefix_r3_fp32.pkl; else IMG=$IMGDIR/r2_e_o2.c4img; RCK=$S/refck_e_walk7; PX=$S/prefix_e_fp32.pkl; fi
A=(--img $IMG --expect "" --compact --wordhex --keys walk_7)
WANT7=$R/analysis/doom_steps_opt/results/gate_faithful_walk7_1100.json
WC=${WC:-0}; HC=${HC-16}; DC=${DC-48}; STEP=${STEP:-8}; SIB=${SIB-32}
rng() { echo "$(($1 + STEP * $2))-$(( $1 + STEP * $2 + STEP - 1))"; }
sib() { if [ -n "$SIB" ] && [ "$SIB" != 0 ]; then echo ",$(rng $(($1 + SIB)) $2)"; fi; }
cores() { echo "$(rng $WC $1)$(sib $WC $1)"; }
hcores() { if [ -n "$HC" ]; then echo "$(rng $HC $(($1 % 2)))"; else echo ""; fi; }
dcores() { if [ -n "$DC" ]; then echo "$(rng $DC $(($1 % 2)))"; else echo ""; fi; }
DEVL=(${DEVS:-cuda:1 cuda:0})
start_workers() {
  [ -f $PX ] || { echo "$(date +%T) making the prefix cache $PX (CPU, about 2 minutes)" | tee -a $LOG
    $PY -m c4_min.minparam_frames.e1m1_faithful prefix --kind $KIND "${A[@]}" --out $S/x --prefix-cache $PX > $W/prefix.out 2>&1 || { tail -5 $W/prefix.out; return 1; }; }
  w=0
  for d in "${DEVL[@]}"; do
    sd=$S/serve_$w; conf="img=$IMG px=$PX dev=$d cores=$(cores $w)/$(hcores $w)/$(dcores $w) live=$NS15_LIVE_DRAFT"
    if [ -f $sd/pid ] && kill -0 "$(cat $sd/pid)" 2>/dev/null && [ -f $sd/ready.json ] && [ "$(cat $sd/conf 2>/dev/null)" = "$conf" ]; then w=$((w + 1)); continue; fi
    if [ -f $sd/pid ]; then p=$(cat $sd/pid); kill -0 $p 2>/dev/null && { touch $sd/stop; for t in $(seq 1 60); do kill -0 $p 2>/dev/null || break; sleep 0.5; done; kill -0 $p 2>/dev/null && kill $p; }; fi
    rm -rf $sd; mkdir -p $sd; echo "$conf" > $sd/conf
    NS14_DRAFT_CPUS=$(dcores $w) NS14_HASH_CPUS=$(hcores $w) NS_FD_SPARE_NEXT=1 NS_PREFIX_MEMO=1 NS_NO_FINAL_CKPT=1 nohup taskset -c $(cores $w) $PY -m c4_min.minparam_frames.e1m1_faithful \
        gpu-serve --kind $KIND --dev $d --ev $EV --jobs $sd --out $S/x "${A[@]}" --prefix-cache $PX > $W/serve_$w.out 2>&1 &
    echo $! > $sd/pid
    echo "worker $w started (pid $!, $d) $(date +%T) MemAvailable $(awk '/MemAvailable/ {print $2}' /proc/meminfo) kB load $(cut -d' ' -f1-3 /proc/loadavg)" >> $LOG
    w=$((w + 1))
  done
  for i in "${!DEVL[@]}"; do
    sd=$S/serve_$i; p=$(cat $sd/pid)
    while [ ! -f $sd/ready.json ]; do kill -0 $p 2>/dev/null || { echo "worker $i died"; tail -5 $W/serve_$i.out; return 1; }; sleep 0.5; done
  done
}
stop_workers() {
  for sd in $S/serve_*; do
    [ -f $sd/pid ] || continue
    p=$(cat $sd/pid); touch $sd/stop
    for t in $(seq 1 40); do kill -0 $p 2>/dev/null || break; sleep 0.5; done
    if kill -0 $p 2>/dev/null; then kill $p; for t in $(seq 1 30); do kill -0 $p 2>/dev/null || break; sleep 0.5; done; fi
    kill -0 $p 2>/dev/null && { kill -9 $p; sleep 1; }
    echo "worker $sd (pid $p) stopped $(date +%T)" >> $LOG; rm -rf $sd
  done
  for f in /dev/shm/psm_*; do      # a killed worker leaves its block: remove blocks no live process maps
    [ -f "$f" ] || continue
    n=$(basename $f); grep -lqs "$n" /proc/[0-9]*/maps 2>/dev/null || rm -f "$f"
  done
}
case "$1" in
  start) start_workers ;;
  stop) stop_workers ;;
  status) for sd in $S/serve_*; do [ -f $sd/pid ] && { p=$(cat $sd/pid); kill -0 $p 2>/dev/null && echo "$sd: pid $p alive $(ps -o etime= -p $p) $(cat $sd/conf | cut -c1-120)" || echo "$sd: pid $p dead"; }; done ;;
  run)
    n=$2; bd=$3; shift 3
    start_workers || exit 1
    sleep 0.2
    sds=(); for i in "${!DEVL[@]}"; do sds+=($S/serve_$i); done
    DL=$(IFS=,; echo "${DEVL[*]}"); SL=$(IFS=,; echo "${sds[*]}")
    rm -rf $S/seg_$n
    echo "== $(date +%T) run $n bounds $bd devs $DL waiting for the locks" >> $LOG
    export NS_PREFIX_MEMO=1 NS_NO_FINAL_CKPT=1 LOG PY
    flock $LOCK1 flock $LOCK bash -c 'echo "   $(date +%T) locks held; load $(cut -d" " -f1-3 /proc/loadavg); MemAvailable $(awk "/MemAvailable/ {print \$2}" /proc/meminfo) kB; gpu $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | tr "\n" ";") apps $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr "\n" ";")" >> $LOG; exec "$@"' _ \
      $PY -m c4_min.minparam_frames.fast_segments --kind $KIND --bounds $bd --devs $DL --ev $EV --chunk $CHUNK --job-timeout ${JOB_TIMEOUT:-900} \
      --img $IMG --expect "" --compact --wordhex --keys walk_7 --want $WANT7 --refck $RCK --prefix-cache $PX --out $S/seg_$n --serve $SL "$@" > $W/seg_$n.out 2>&1
    RC=$?
    if [ -f $S/seg_$n/result.json ]; then
      cp $S/seg_$n/result.json $O/segments_$n.json
      for f in $S/seg_$n/seg*/result.json; do [ -f "$f" ] && { i=$(basename $(dirname $f)); cp $f $O/segments_${n}_$i.json; }; done
    fi
    rm -rf $S/seg_$n
    echo "   $(date +%T) rc=$RC $(grep -E '"event": "end"' $W/seg_$n.out | tail -1 | cut -c1-700)" >> $LOG
    echo "rc=$RC"; tail -c 900 $W/seg_$n.out; echo
    exit $RC ;;
esac
