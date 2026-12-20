#!/bin/bash
# cuda:1: after the mixed-plan unseeded boot, combat_7 frames 1-100 on fp32, then on mixed-plan (chunk 1M rows)
W=/home/alexlitz/c4_runs/wave8_doomext
log() { echo "$(date '+%F %T') $*" >> $W/chain4.out; }
while pgrep -f "kind mixed-plan --dev cuda:1" >/dev/null; do sleep 60; done
rm -f $W/boot_mixedplan/ckpt.pkl
log "start combat7_fp32_100"
DEV=cuda:1 $W/run_gpu_dev.sh fp32 combat_7 $W/refck_combat7/frame00_read.pkl combat7_fp32_100 100; rc=$?
log "end combat7_fp32_100 rc=$rc"
[ $rc -eq 0 ] || { log STOP; exit 1; }
rm -f $W/combat7_fp32_100/ckpt.pkl
log "start combat7_mixedplan"
DEV=cuda:1 $W/run_gpu_dev.sh mixed-plan combat_7 $W/refck_combat7/frame00_read.pkl combat7_mixedplan 100 "--chunk 1000000"; rc=$?
log "end combat7_mixedplan rc=$rc"
[ $rc -eq 0 ] && rm -f $W/combat7_mixedplan/ckpt.pkl
