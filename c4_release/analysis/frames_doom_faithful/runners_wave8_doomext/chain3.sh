#!/bin/bash
# cuda:1 follow-up: after the fp32 unseeded boot+walk_7 run, the mixed-plan unseeded boot through frames 0-1
W=/home/alexlitz/c4_runs/wave8_doomext
log() { echo "$(date '+%F %T') $*" >> $W/chain3.out; }
while pgrep -f "kind fp32 --dev cuda:1" >/dev/null; do sleep 60; done
python3 -c "import json,sys;r=json.load(open('$W/boot_walk7_fp32/result.json'));sys.exit(0 if r['exact'] else 1)" || { log "fp32 run not exact; STOP"; exit 1; }
rm -f $W/boot_walk7_fp32/ckpt.pkl
log "start mixed-plan boot"
DEV=cuda:1 $W/run_gpu_dev.sh mixed-plan walk_7 boot boot_mixedplan 2
log "end mixed-plan boot rc=$?"
rm -f $W/boot_mixedplan/ckpt.pkl
