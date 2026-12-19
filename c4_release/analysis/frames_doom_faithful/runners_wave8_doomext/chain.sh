#!/bin/bash
# wave8 doom-ext chain (one GPU process at a time on cuda:0). Each step is resumable; re-running the
# chain skips finished steps (result.json present and frames reached). Stops on the first failure.
W=/home/alexlitz/c4_runs/wave8_doomext
G=$W/run_gpu.sh
log() { echo "$(date '+%F %T') $*" >> $W/chain.out; }
done_n() { [ -f $W/$1/result.json ] && python3 -c "import json,sys;r=json.load(open('$W/$1/result.json'));sys.exit(0 if r['exact'] and len(r['frames_verified'])>=$2 else 1)"; }
step() {  # NAME FRAMES KIND KEYS CKPT [EXTRA]
  if done_n $1 $2 && [ -z "$6" ]; then log "skip $1 ($2)"; return 0; fi
  log "start $1 frames=$2 $6"; $G $3 $4 $5 $1 $2 "$6"; rc=$?; log "end $1 rc=$rc"
  [ $rc -eq 0 ] || { log "STOP"; exit 1; }
}
while pgrep -f "run_walk7_fp64.sh" >/dev/null; do sleep 60; done
python3 -c "import json,sys;r=json.load(open('$W/walk7_fp64/result.json'));sys.exit(0 if r['exact'] else 1)" || { log "walk7 not exact; STOP"; exit 1; }
[ -f $W/walk7_fp64/result_80.json ] || cp $W/walk7_fp64/result.json $W/walk7_fp64/result_80.json
# boot prefix (rate measurement), 300M tokens, then stops and checkpoints
[ -f $W/boot_fp64/ckpt.pkl ] || step boot_fp64 1 fp64 walk_7 boot "--max-tokens 300000000"
step combat7_fp64 60 fp64 combat_7 $W/refck_combat7/frame00_read.pkl
step boot_fp64 2 fp64 walk_7 boot; rm -f $W/boot_fp64/ckpt.pkl
step combat7_fp32 60 fp32 combat_7 $W/refck_combat7/frame00_read.pkl; rm -f $W/combat7_fp32/ckpt.pkl
log "start walk7_fp64 extension to 110"; $W/run_walk7_fp64.sh 110; log "end walk7 ext rc=$?"
log "chain done"
