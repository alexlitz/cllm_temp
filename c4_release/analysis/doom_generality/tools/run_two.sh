#!/bin/bash
# wave15-generality: a frame program on TWO GPUs through the newest evaluator (v14): two persistent served workers
# (e1m1_faithful gpu-serve, one per GPU, warmed on the program's prefix cache) and fast_segments with segments at
# frame boundaries and seam checks -- analysis/doom_netspeed/r13/runs13q.sh `two()` for any program image.
# *[draft -- AI-written, pending review]*
#   tools/run_two.sh NAME REFCK_DIR PREFIX_PKL IMG EXTRA_ARGS_FILE BOUNDS     (BOUNDS e.g. 0,50,100: checkpoints
#   frameKK_read.pkl for every bound but the last must exist in REFCK_DIR; EXTRA_ARGS_FILE as for run_one.sh, with --want)
# Env: S, W, TAG, CHUNK (16800000), EV (v14), WC/HC/DC core bases (0/16/48), DEVS (cuda:1 cuda:0), LOCKQ
D=$(cd "$(dirname "$0")/.." && pwd); R=$(cd "$D/../.." && pwd); cd "$R"
PY=${PY:-/home/alexlitz/.pyenv/versions/3.12.6/bin/python3}
S=${S:-/dev/shm/w15g}; W=${W:-/home/alexlitz/c4_runs/wave15_generality}; mkdir -p $S $W
LOCK=${LOCKQ:-/home/alexlitz/c4_runs/gpu_bench.lock}; LOCK1=${LOCK1:-/home/alexlitz/c4_runs/gpu1_long.lock}
n=$1; rc=$2; px=$3; img=$4; extra=$5; bd=$6
EV=${EV:-v14}; CHUNK=${CHUNK:-16800000}; TAG=${TAG:-a}
WC=${WC:-0}; HC=${HC:-16}; DC=${DC:-48}
cores() { echo "$((WC + 8 * $1))-$((WC + 8 * $1 + 7)),$((WC + 32 + 8 * $1))-$((WC + 39 + 8 * $1))"; }
hcores() { echo "$((HC + 8 * ($1 % 2)))-$((HC + 8 * ($1 % 2) + 7))"; }
dcores() { echo "$((DC + 8 * ($1 % 2)))-$((DC + 8 * ($1 % 2) + 7))"; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NS12_SEEDPROF=${NS12_SEEDPROF:-0} NS_DRAFT_PROC=1 NS_FAST_SEED=1 NS_HASH_THREADS=${NS_HASH_THREADS:-8} NS_LOOP=4 NS_FD_WORKERS=4 NS_DRAFT_NATIVE=1 NS_HOST_NATIVE=1
export NS11_REC=1 NS14_HASH_ASYNC=1
args=(); if [ -s "$extra" ]; then while IFS= read -r line; do [ -n "$line" ] && eval "a=($line)" && args+=("${a[@]}"); done < "$extra"; fi
devs=(${DEVS:-cuda:1 cuda:0}); sds=(); pids=(); w=0
{
  echo "== $n (two GPUs) $(date +%F_%T) kind=fp32 ev=$EV chunk=$CHUNK bounds=$bd img=$img"
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
  echo "load: $(cut -d' ' -f1-3 /proc/loadavg)  free: $(free -g | awk 'NR==2{print $7" GiB available"}')"
} > $W/$n.state
for d in "${devs[@]}"; do
  sd=$S/serve_${n}_$w; rm -rf $sd; mkdir -p $sd; sds+=("$sd")
  rm -f $W/${n}_frames_w$w.jsonl
  FRAMES_TIMING=$W/${n}_frames_w$w.jsonl NS14_DRAFT_CPUS=$(dcores $w) NS14_HASH_CPUS=$(hcores $w) NS_FD_SPARE_NEXT=1 NS_PREFIX_MEMO=1 NS_NO_FINAL_CKPT=1 nohup taskset -c $(cores $w) $PY $D/tools/timed_run.py \
      gpu-serve --kind fp32 --dev $d --ev $EV --jobs $sd --out $S/x --prefix-cache $px "${args[@]}" > $W/serve_${n}_$w.out 2>&1 &
  pids+=($!); w=$((w + 1))
done
for i in "${!sds[@]}"; do
  while [ ! -f ${sds[$i]}/ready.json ]; do kill -0 ${pids[$i]} 2>/dev/null || { echo "worker $i died"; tail -5 $W/serve_${n}_$i.out; exit 1; }; sleep 0.5; done
done
rm -rf $S/seg_$n
DL=$(IFS=,; echo "${devs[*]}"); SL=$(IFS=,; echo "${sds[*]}")
NS_PREFIX_MEMO=1 NS_NO_FINAL_CKPT=1 flock $LOCK1 flock $LOCK $PY -m c4_min.minparam_frames.fast_segments --kind fp32 --bounds $bd \
    --devs $DL --ev $EV --chunk $CHUNK --img $img --expect "" "${args[@]}" --refck $rc --prefix-cache $px --out $S/seg_$n --serve $SL > $W/seg_$n.out 2>&1
rc_=$?
cp $S/seg_$n/result.json $W/${n}.json 2>/dev/null
for f in $S/seg_$n/seg*/result.json; do i=$(basename $(dirname $f)); cp $f $W/${n}_$i.json; done
rm -rf $S/seg_$n
for sd in "${sds[@]}"; do touch $sd/stop; done
for p in "${pids[@]}"; do
  for t in $(seq 1 60); do kill -0 $p 2>/dev/null || break; sleep 0.5; done
  # (by PID, and only a process that is still this run's own worker: its command line is checked first)
  if kill -0 $p 2>/dev/null && ps -o args= -p $p | grep -q "timed_run.py gpu-serve"; then kill $p; fi
done
rm -rf "${sds[@]}"
{
  echo "== done $(date +%F_%T) rc=$rc_"
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
  echo "load: $(cut -d' ' -f1-3 /proc/loadavg)"
} >> $W/$n.state
$PY - "$W/${n}.json" <<'EOF'
import json, sys
try:
    r = json.load(open(sys.argv[1]))
except Exception as e:
    print("no result:", e); sys.exit(0)
print(json.dumps(dict(accepted=r.get("accepted"), frames=r.get("frames"), frames_equal=r.get("frames_equal"), frame_reports=r.get("frame_reports"), seams_equal=[s.get("equal") for s in r.get("seams", [])],
                      fps=r.get("verified_fps"), decode_fps=r.get("verified_fps_decode_span"),
                      wall_fps=r.get("verified_fps_wall_span"), decode_span_s=r.get("decode_span_s"),
                      segments=[(x["i"], x["dev"], x["exact"], x["decode_wall_s"]) for x in r.get("segments", [])])))
EOF
tail -c 500 $W/seg_$n.out; echo
