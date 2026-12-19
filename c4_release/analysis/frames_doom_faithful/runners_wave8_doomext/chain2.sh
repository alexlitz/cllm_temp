#!/bin/bash
# after chain.sh: extend combat_7 on fp64 from frame 60 to 100 (same stream, resumes from its ckpt.pkl)
W=/home/alexlitz/c4_runs/wave8_doomext
log() { echo "$(date '+%F %T') $*" >> $W/chain.out; }
while pgrep -f "wave8_doomext/chain.sh|chain.sh" >/dev/null; do sleep 60; done
grep -q "chain done" $W/chain.out || { log "chain2: chain not done; STOP"; exit 1; }
python3 -c "import json,sys;r=json.load(open('$W/walk7_fp64/result.json'));sys.exit(0 if r['exact'] else 1)" || { log "chain2: walk7 ext not exact; STOP"; exit 1; }
[ -f $W/combat7_fp64/result_60.json ] || cp $W/combat7_fp64/result.json $W/combat7_fp64/result_60.json
log "start combat7_fp64 extension to 100"
$W/run_gpu.sh fp64 combat_7 $W/refck_combat7/frame00_read.pkl combat7_fp64 100
log "end combat7_fp64 ext rc=$?"
