#!/bin/bash
# self-host + emulation (code paging + compaction) under speculation: gpu_paged.sh <device> <part>
source "$(dirname "$0")/weights.sh"
export CUDA_VISIBLE_DEVICES=${1#cuda:}; D=cuda:0
cd $WT/c4_release
runc() { local out=$1; shift; [ -s "$RES/$out.json" ] && { echo "skip $out"; return; }
  for try in 1 2 3 4 5 6; do
    echo "=== $(date -Is) $out (try $try): $*"
    "$@" --output "$RES/$out.json" > "$RES/$out.log" 2>&1; rc=$?
    echo "rc=$rc $(date -Is) $out"
    [ $rc -eq 0 ] && return
    grep -q "OutOfMemory\|CUDA out of memory" "$RES/$out.log" || return
    mv "$RES/$out.log" "$RES/$out.oom$try.log"; sleep 120
  done; }
SH="python c4_min/run_selfhost_05b.py --task compile --device $D --rz --prefetch 2"
EM="python c4_min/emulation05b/run_paged_emulation.py --device $D --rz"
case $2 in
 one) for W in v3v4b v3; do
        runc sh_${W}_oneliner_spec $SH --src oneliner --npz ${NPZ[$W]} --spec --frame-tokens 22000 --code-tokens 10400 --page 8
        # plain paged loop over the same first 1,500 frames (52,500 tokens), and spec over the same prefix
        runc sh_${W}_oneliner_plain_1500f $SH --src oneliner --npz ${NPZ[$W]} --frame-tokens 22000 --code-tokens 10400 --page 8 --max-frames 1500
        runc sh_${W}_oneliner_spec_1500f $SH --src oneliner --npz ${NPZ[$W]} --spec --frame-tokens 22000 --code-tokens 10400 --page 8 --max-frames 1500
      done ;;
 emu) for W in v3v4b v3; do
        for p in div mod mul subneg cmp sum; do
          runc em_${W}_depth2_${p}_spec $EM --what depth2:$p --npz ${NPZ[$W]} --spec
        done
        runc em_${W}_ownstep_pshli_full_spec $EM --what ownstep:pshli:full --npz ${NPZ[$W]} --spec --frame-tokens 11000
        runc em_${W}_depth2_div_plain $EM --what depth2:div --npz ${NPZ[$W]}
      done ;;
 big) for W in v3v4b; do
        runc sh_${W}_ifelse_spec $SH --src ifelse --npz ${NPZ[$W]} --spec --frame-tokens 24000 --code-tokens 8400 --page 4 --prefetch 3
        runc sh_${W}_loop_spec $SH --src loop --npz ${NPZ[$W]} --spec --frame-tokens 24000 --code-tokens 8400 --page 4 --prefetch 3
      done ;;
esac
