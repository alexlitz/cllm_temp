#!/bin/bash
# wave15-generality: one seeded run of a frame program through the newest evaluator (v14) on one GPU, under the bench
# lock, with the core placement of analysis/doom_netspeed/r13/runs13q.sh (`one`).  *[draft -- AI-written, pending review]*
#   tools/run_one.sh NAME REFCK_DIR PREFIX_PKL KIND DEV FRAMES CKPT_FRAME IMG EXTRA_ARGS_FILE
# CKPT_FRAME: the reference checkpoint frame (frameKK_read.pkl inside REFCK_DIR; 'boot' = from the program start, no seed)
# EXTRA_ARGS_FILE: a file with one shell-quoted argument per line (e.g. --keys /path/keys.bin), or /dev/null
# Env: S (scratch, default /dev/shm/w15g), W (logs, default ~/c4_runs/wave15_generality), TAG, CHUNK (16800000), EV (v14),
#      WC/HC/DC core bases (0/16/48), NEED (GiB free needed, 8), LOCKQ (bench lock path)
D=$(cd "$(dirname "$0")/.." && pwd); R=$(cd "$D/../.." && pwd); cd "$R"
PY=${PY:-/home/alexlitz/.pyenv/versions/3.12.6/bin/python3}
S=${S:-/dev/shm/w15g}; W=${W:-/home/alexlitz/c4_runs/wave15_generality}; mkdir -p $S $W
LOCK=${LOCKQ:-/home/alexlitz/c4_runs/gpu_bench.lock}
n=$1; rc=$2; px=$3; KIND=${4:-fp32}; DEV=${5:-cuda:1}; fr=$6; ckf=$7; img=$8; extra=$9
EV=${EV:-v14}; CHUNK=${CHUNK:-16800000}; TAG=${TAG:-a}
WC=${WC:-0}; HC=${HC:-16}; DC=${DC:-48}
cores() { echo "$((WC + 8 * 0))-$((WC + 7)),$((WC + 32))-$((WC + 39))"; }
hcores() { echo "$((HC))-$((HC + 7))"; }
dcores() { echo "$((DC))-$((DC + 7))"; }
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NS12_SEEDPROF=${NS12_SEEDPROF:-0} NS_DRAFT_PROC=1 NS_FAST_SEED=1 NS_HASH_THREADS=${NS_HASH_THREADS:-8} NS_LOOP=4 NS_FD_WORKERS=4 NS_DRAFT_NATIVE=1 NS_HOST_NATIVE=1
export NS11_REC=1 NS14_HASH_ASYNC=1 NS_NO_FINAL_CKPT=${NS_NO_FINAL_CKPT:-1}   # (no final checkpoint: /dev/shm has a user quota)
if [ "$ckf" = boot ]; then ck=boot; else ck=$rc/frame$(printf %02d $ckf)_read.pkl; fi
args=(); if [ -s "$extra" ]; then while IFS= read -r line; do [ -n "$line" ] && eval "a=($line)" && args+=("${a[@]}"); done < "$extra"; fi
rm -rf $S/$n
{
  echo "== $n $(date +%F_%T) kind=$KIND dev=$DEV ev=$EV chunk=$CHUNK frames=$fr ckpt=$ck img=$img"
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
  echo "load: $(cut -d' ' -f1-3 /proc/loadavg)  free: $(free -g | awk 'NR==2{print $7" GiB available"}')"
} > $W/$n.state
rm -f $W/$n.frames.jsonl
FRAMES_TIMING=$W/$n.frames.jsonl NS14_DRAFT_CPUS=$(dcores) NS14_HASH_CPUS=$(hcores) flock $LOCK taskset -c $(cores) $PY $D/tools/timed_run.py gpu --kind $KIND --dev $DEV \
    --ckpt $ck --img $img --expect "" "${args[@]}" --frames $fr --ev $EV --pipe --need-gib ${NEED:-8} --chunk $CHUNK --prefix-cache $px \
    --out $S/$n > $W/$n.out 2>&1
rc_=$?
cp $S/$n/result.json $W/$n.json 2>/dev/null; cp $S/$n/log.jsonl $W/${n}_log.jsonl 2>/dev/null; rm -rf $S/$n
{
  echo "== done $(date +%F_%T) rc=$rc_"
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
  echo "load: $(cut -d' ' -f1-3 /proc/loadavg)"
} >> $W/$n.state
$PY - "$W/$n.json" <<'EOF'
import json, sys
try:
    r = json.load(open(sys.argv[1]))
except Exception as e:
    print("no result:", e); sys.exit(0)
fr = r.get("frames_verified", [])
g = [b["wall_s"] - a["wall_s"] for a, b in zip(fr, fr[1:])]
tg = [b["tokens"] - a["tokens"] for a, b in zip(fr, fr[1:])]
print(json.dumps(dict(exact=r["exact"], first_bad=r["first_bad"], frames=len(fr), equal=r.get("frames_equal"),
                      fps=r.get("verified_fps_frames_after_first"), decode_s=round(sum(g), 3), total_s=r.get("total_s"),
                      tokens=sum(tg), steps=sum(tg) // 35, ns_per_step=round(1e9 * sum(g) / max(1, sum(tg) // 35), 2),
                      stream=r.get("stream_sha256", "")[:16], phase=r.get("phase_s"), seed=r.get("seed", {}).get("start_step") if r.get("seed") else None)))
EOF
tail -c 300 $W/$n.out; echo
