#!/bin/bash
# round 8 (fast draft) runs through the network, one GPU (DEV, lock held per run).  *[draft -- AI-written, pending review]*
#   e10:<cfg>  : e8d9b910 scripted frames 1-10 (stream hash e26b99eb...) on fp32 v9, configuration cfg:
#                base  = round 7 (loop v3, drafter process with native slots, native host decode, threaded hash)
#                tok   = base + NS_DRAFT_FAST=1 (fast pass + expanders, tokens into the slots)
#                rec   = loop v4 (records, device expansion + device compare, record host decode)
#                recT  = rec with NS_FD_HOSTDEC=tokens (v3's full token decode on host-expanded tokens) + NS_FD_XCHECK=1
#                recX  = rec with NS_TAMPER_DRAFT=50000000 (one wrong record; must be rejected at that index)
#   s25:<cfg>  : faithful image, scripted frames 1-25 (8c883187...)
# usage: [W=4] [TAG=x] round8_runs.sh DEV what...
DEV=$1; shift
R=$(cd "$(dirname "$0")/../.." && pwd)
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3
S=${S:-/dev/shm/w8fd}; WD=${WD:-/home/alexlitz/c4_runs/wave8_fastdraft}; O=${O:-$R/analysis/doom_fastdraft/results}
LOCK=/home/alexlitz/c4_runs/gpu_bench.lock
IMG=/home/alexlitz/c4_runs/steps_opt/r2_e_o2.c4img
W=${W:-4}; TAG=${TAG:-a}
mkdir -p $O $WD
cd "$R"
export PYTHONPATH=$R OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True FRREF_CACHE=$S/cache
R7=(NS_DRAFT_PROC=1 NS_DRAFT_NATIVE=1 NS_HOST_NATIVE=1 NS_FAST_SEED=1 NS_LOOP=3 NS_HASH_THREADS=4)
cfgenv() {
  case $1 in
    base) echo "${R7[@]}" ;;
    tok)  echo "${R7[@]} NS_DRAFT_FAST=1 NS_FD_MODE=tokens NS_FD_WORKERS=$W" ;;
    rec)  echo "${R7[@]} NS_LOOP=4 NS_FD_WORKERS=$W" ;;
    recT) echo "${R7[@]} NS_LOOP=4 NS_FD_WORKERS=$W NS_FD_HOSTDEC=tokens NS_FD_XCHECK=1" ;;
    recX) echo "${R7[@]} NS_LOOP=4 NS_FD_WORKERS=$W NS_TAMPER_DRAFT=50000001" ;;
    tokX) echo "${R7[@]} NS_DRAFT_FAST=1 NS_FD_MODE=tokens NS_FD_WORKERS=$W NS_TAMPER_DRAFT=50000000" ;;
  esac
}
for spec in "$@"; do
  IFS=: read WHAT CFG <<< "$spec"
  if [ "$WHAT" = seg ] || [ "$WHAT" = segX ]; then
    # segments 1-5 / 6-10 in turn on DEV through one long-lived worker; seams compared field by field.
    # segX: seed segment 1 with one wrong memory word (fast_segments --tamper-seam 1): must be rejected
    n=${WHAT}_${CFG}_${TAG}; rm -rf $S/$n
    X=(); [ "$WHAT" = segX ] && X=(--tamper-seam 1)
    env $(cfgenv $CFG) flock $LOCK $PY -m c4_min.minparam_frames.fast_segments --kind fp32 --bounds 0,5,10 --devs $DEV \
        --ev v9 --chunk 8400000 --img $IMG --expect "" --compact --wordhex --refck $S/refck_e \
        --prefix-cache $S/prefix_e_fp32.pkl --long-lived "${X[@]}" --out $S/$n > $WD/$n.out 2>&1
    cp $S/$n/result.json $O/$n.json 2>/dev/null
    rm -rf $S/$n
    $PY -c "import json,sys; r=json.load(open('$O/$n.json')); print(json.dumps({k: r.get(k) for k in ('accepted','frames_equal','seams','verified_fps_decode')})[:900])" 2>&1 | tail -1
    continue
  fi
  case $WHAT in
    e10) A=(--kind fp32 --ckpt $S/refck_e/frame00_read.pkl --img $IMG --expect "" --compact --wordhex --frames 10
            --prefix-cache $S/prefix_e_fp32.pkl) ;;
    f10) A=(--kind fp32 --ckpt $S/refck_f/frame00_read.pkl --img /home/alexlitz/c4_runs/steps_opt/r3_o3.c4img --expect ""
            --compact --wordhex --frames 10 --want $S/ref_f.json --prefix-cache $S/prefix_f_fp32.pkl) ;;
    s25) A=(--kind fp32 --ckpt /home/alexlitz/c4_runs/frames_doom_faithful/refck/frame00_read.pkl --frames 25
            --prefix-cache $S/prefix_s25_fp32.pkl) ;;
  esac
  n=${WHAT}_${CFG}_${TAG}
  rm -rf $S/$n
  env $(cfgenv $CFG) flock $LOCK $PY -m c4_min.minparam_frames.e1m1_faithful gpu --dev $DEV "${A[@]}" --ev v9 --pipe \
      --need-gib 8 --chunk 8400000 --out $S/$n > $WD/$n.out 2>&1
  cp $S/$n/result.json $O/$n.json 2>/dev/null
  cp $S/$n/log.jsonl $O/${n}_log.jsonl 2>/dev/null
  rm -rf $S/$n
  $PY - $O/$n.json <<'EOF'
import json, sys
try:
    r = json.load(open(sys.argv[1]))
except Exception as e:
    print("no result", e); sys.exit()
print(json.dumps({k: r.get(k) for k in ("exact", "frames_equal", "stream_sha256", "verified_fps_frames_after_first", "first_bad",
                                        "seconds_per_frame", "host_stats", "loop", "draft")})[:900])
EOF
done
