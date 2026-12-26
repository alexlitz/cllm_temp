#!/bin/bash
# The long runs of wave 15 (owner's directive of 2026-12-24: realtime programs at >= 5,000 frames per run, two GPUs
# first, inputs from a recorded scripted key source).  Two GPUs = two fresh persistent served workers per run
# (tools/run_two.sh, = runs13q.sh `two`; the persistent pair PERSIST=1 of wave15-live-input was not on this branch),
# segments at frame boundaries with seam checks; one GPU = one seeded run from the frame-0 checkpoint (tools/run_one.sh).
# brick: the image with the corrected digit font (`632c291e`, "brickB" in the run names; the first image read past its font
# string for the digit 9, so its frames differed from the native build's from frame 488 on).
# Doom e8d9b910: 2,600 frames, not 5,000+ -- the image enters frame 0 with 1,906,013 of the fp32 build's 2,097,151 reserved
# input rows consumed (the WAD loads) and takes 70-78 per frame: with walk_7 the stream ends after frame 2,612 ("input
# reservation exhausted"; the attempts at 5,500 and 2,700 frames failed there, FRAMES_DOOM_FAITHFUL.md section 1).
# Each step is skipped when its statistics file exists.  Every run holds the bench lock for its own duration (< 5 min)
# and logs who else was on the box (nvidia-smi, load) in its .state file.  *[draft -- AI-written, pending review]*
#   bash tools/long_runs.sh step ...      steps: warm chains two one stats      env: TAGX, MZCHUNK, BRICK, S, W
D=$(cd "$(dirname "$0")/.." && pwd); G=$D; R=$(cd "$D/../.." && pwd); cd "$R"
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3; S=${S:-/dev/shm/w15g}; W=${W:-/home/alexlitz/c4_runs/wave15_generality}; L=$W/long; mkdir -p $L
export OMP_NUM_THREADS=2
E8D9=/home/alexlitz/c4_runs/steps_opt/r2_e_o2.c4img
BRICK=${BRICK:-$G/images/brick.c4img}
X=${TAGX:-}            # suffix of the run names (a quiet-window repeat: TAGX=_q)
MZCHUNK=${MZCHUNK:-16800000}   # mzoom two GPUs (the first long run used 8400000, the workaround from before the token-piece retry)
printf -- "--compact\n--wordhex\n--keys\n$G/keys/brick_bot_12500.bin\n--want\n$S/brickB_ref12001.json\n" > $S/args_brick_long.txt
printf -- "--compact\n--wordhex\n--keys\n$G/keys/chip8_12500.bin\n--want\n$S/chip8_ref12001.json\n" > $S/args_chip8_long.txt
printf -- "--compact\n--wordhex\n--keys\n$G/keys/none.bin\n--want\n$S/mzoom_ref501.json\n" > $S/args_mzoom_long.txt
printf -- "--compact\n--wordhex\n--keys\nwalk_7\n--want\n$S/e8d9_walk2600_ref.json\n" > $S/args_e8d9_long.txt
chains() {  # (streamed: the native text of 12,001 frames is 1.5 GB; the reference chain covers frames 0..N-1 = N lines)
  (cd $G && KEYS=keys/brick_bot_12500.bin NREAD=12001 tools/native/brick 2>/dev/null) | $PY $G/tools/chain_compare.py --reference $S/brickB_ref12001.json --native - --out $L/brickB_native_chain.json
  (cd $G && KEYS=keys/chip8_12500.bin NREAD=12001 tools/native/chip8 2>/dev/null) | $PY $G/tools/chain_compare.py --reference $S/chip8_ref12001.json --native - --out $L/chip8_native_chain.json
  (cd $G && KEYS=keys/none.bin NREAD=501 tools/native/mzoom 2>/dev/null) | $PY $G/tools/chain_compare.py --reference $S/mzoom_ref501.json --native - --out $L/mzoom_native_chain.json
}
chain_opt() {  # CHAINJSON REFJSON -> the two chain options, or nothing
  if [ -f "$1" ] && $PY -c "import json,sys; d=json.load(open('$1')); sys.exit(0 if d.get('native_chain') and d.get('equal') else 1)"; then
    echo "--native-chain $($PY -c "import json;print(json.load(open('$1'))['native_chain'])") --reference-chain $($PY -c "import json;print(json.load(open('$2'))['tool_hash_chain'])")"
  fi
}
stats() {  # NAME "timing files" BOUNDS want-json CHAINJSON
  $PY $G/tools/frame_stats.py --timing $2 --bounds $3 --want $4 $(chain_opt $5 $4) --out $L/$1_stats.json > $L/$1_stats.txt 2>&1
  head -1 $L/$1_stats.txt | cut -c1-1200
}
waitfor() { for f in "$@"; do while [ ! -f "$f" ]; do sleep 5; done; done; }
two() {  # NAME REFCK PX IMG ARGS BOUNDS CHUNK want-json CHAINJSON
  local n=$1; [ -f $W/$n.json ] && { echo "skip $n (run exists)"; return; }
  CHUNK=${7:-16800000} TAG=long bash $G/tools/run_two.sh $n $2 $3 $4 $5 $6 > $L/${n}_run.txt 2>&1
  grep -o '"accepted": [a-z]*\|"verified_fps_decode_span": [0-9.]*\|"decode_span_s": [0-9.]*' $W/$n.json 2>/dev/null | tr '\n' ' '; echo
  [ -f $W/$n.json ] && stats $n "$W/${n}_frames_w0.jsonl $W/${n}_frames_w1.jsonl" $6 $8 $9
}
one() {  # NAME REFCKDIR PX IMG ARGS FRAMES want-json CHAINJSON
  local n=$1; [ -f $W/$n.json ] && { echo "skip $n (run exists)"; return; }
  TAG=long bash $G/tools/run_one.sh $n $2 $3 fp32 cuda:1 $6 0 $4 $5 > $L/${n}_run.txt 2>&1
  grep '^{"exact"' $L/${n}_run.txt | cut -c1-500
  [ -f $W/$n.json ] && stats $n "$W/$n.frames.jsonl" 0,$6 $7 $8
}
restats() {
  waitfor $L/brickB_native_chain.json $L/chip8_native_chain.json $L/mzoom_native_chain.json
  stats brickB2_long$X "$W/brickB2_long${X}_frames_w0.jsonl $W/brickB2_long${X}_frames_w1.jsonl" 0,2000,4000,6000,8000,10000,12000 $S/brickB_ref12001.json $L/brickB_native_chain.json
  stats chip82_long$X "$W/chip82_long${X}_frames_w0.jsonl $W/chip82_long${X}_frames_w1.jsonl" 0,2000,4000,6000,8000,10000,12000 $S/chip8_ref12001.json $L/chip8_native_chain.json
  stats mzoom2_long$X "$W/mzoom2_long${X}_frames_w0.jsonl $W/mzoom2_long${X}_frames_w1.jsonl" 0,250,500 $S/mzoom_ref501.json $L/mzoom_native_chain.json
  stats e8d92_2600$X "$W/e8d92_2600${X}_frames_w0.jsonl $W/e8d92_2600${X}_frames_w1.jsonl" 0,1300,2600 $S/e8d9_walk2600_ref.json /nonexistent
  stats brickB1_long$X "$W/brickB1_long$X.frames.jsonl" 0,12000 $S/brickB_ref12001.json $L/brickB_native_chain.json
  stats chip81_long$X "$W/chip81_long$X.frames.jsonl" 0,12000 $S/chip8_ref12001.json $L/chip8_native_chain.json
  stats mzoom1_long$X "$W/mzoom1_long$X.frames.jsonl" 0,500 $S/mzoom_ref501.json $L/mzoom_native_chain.json
  stats e8d91_2600$X "$W/e8d91_2600$X.frames.jsonl" 0,2600 $S/e8d9_walk2600_ref.json /nonexistent
}
for step in "$@"; do
  case $step in
    stats) restats ;;
    chains) chains ;;
    warm)   # (a new image's first run builds the drafter's mirror, ~170 s of gcc, and its prefix cache: outside the long runs)
      waitfor $S/brickB_ref12001.json
      $PY -c "import json; d=json.load(open('$S/brickB_ref12001.json')); d['frames']=d['frames'][:101]; json.dump(d, open('$S/brickB_ref101.json','w'))"
      printf -- "--compact\n--wordhex\n--keys\n$G/keys/brick_bot_12500.bin\n--want\n$S/brickB_ref101.json\n" > $S/args_brickB100.txt
      one brickB100_fp32 $S/refck_brickB_long $S/prefix_brickB_fp32.pkl $BRICK $S/args_brickB100.txt 100 $S/brickB_ref101.json /nonexistent ;;
    two)
      waitfor $S/brickB_ref12001.json $S/refck_brickB_long/frame12000_read.pkl
      two brickB2_long$X $S/refck_brickB_long $S/prefix_brickB_fp32.pkl $BRICK $S/args_brick_long.txt 0,2000,4000,6000,8000,10000,12000 16800000 $S/brickB_ref12001.json $L/brickB_native_chain.json
      waitfor $S/chip8_ref12001.json $S/refck_chip8_long/frame12000_read.pkl
      two chip82_long$X $S/refck_chip8_long $S/prefix_chip8_fp32.pkl $G/images/chip8.c4img $S/args_chip8_long.txt 0,2000,4000,6000,8000,10000,12000 16800000 $S/chip8_ref12001.json $L/chip8_native_chain.json
      waitfor $S/mzoom_ref501.json $S/refck_mzoom_long/frame500_read.pkl
      two mzoom2_long$X $S/refck_mzoom_long $S/prefix_mzoom_fp32.pkl $G/images/mzoom.c4img $S/args_mzoom_long.txt 0,250,500 $MZCHUNK $S/mzoom_ref501.json $L/mzoom_native_chain.json
      waitfor $S/e8d9_walk2600_ref.json $S/refck_e_2600/frame2600_read.pkl
      two e8d92_2600$X $S/refck_e_2600 /dev/shm/w14f/prefix_e_fp32.pkl $E8D9 $S/args_e8d9_long.txt 0,1300,2600 16800000 $S/e8d9_walk2600_ref.json /nonexistent ;;
    one)
      one brickB1_long$X $S/refck_brickB_long $S/prefix_brickB_fp32.pkl $BRICK $S/args_brick_long.txt 12000 $S/brickB_ref12001.json $L/brickB_native_chain.json
      one chip81_long$X $S/refck_chip8_long $S/prefix_chip8_fp32.pkl $G/images/chip8.c4img $S/args_chip8_long.txt 12000 $S/chip8_ref12001.json $L/chip8_native_chain.json
      one mzoom1_long$X $S/refck_mzoom_long $S/prefix_mzoom_fp32.pkl $G/images/mzoom.c4img $S/args_mzoom_long.txt 500 $S/mzoom_ref501.json $L/mzoom_native_chain.json
      one e8d91_2600$X $S/refck_e_2600 /dev/shm/w14f/prefix_e_fp32.pkl $E8D9 $S/args_e8d9_long.txt 2600 $S/e8d9_walk2600_ref.json /nonexistent ;;
  esac
done
echo "long_runs: done $(date +%F_%T)"
