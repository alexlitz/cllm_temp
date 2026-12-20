#!/bin/bash
# fast pass alone (26 scripted frames, K=262144 block-aligned, pinned core 29) and the CPU verifier alone (vbench, 300 rounds after frame 0, pinned core 5)
F=/home/alexlitz/Documents/misc/c4_release/.claude/worktrees/agent-aadd6df36ed3e694e/c4_release/analysis/doom_realtime/results/mirror/faster/fastpass_alone
mkdir -p $F
B=/tmp/dnf/v3/doom_rt; V=/tmp/dnf/v3/vbench
FI=/tmp/fid2/doom_fidelity.c4img; LI=/tmp/dnf/lean/fid_out_mem_loop.c4img
run() { # name env img lib
  for i in 1 2; do env $2 $B --mode e1m1 --img $3 --ref /tmp/fid2/fid_ref26.json --mirror $4 --draft-only --fast-only --block-aligned --S 1 --K 262144 --frames 26 --pin-draft 29 --json $F/fast_$1_r$i.json > /dev/null 2>&1
    python3 -c "
import json;d=json.load(open('$F/fast_$1_r$i.json'));print('$1',round(d['stepsPerS']/1e6),'Msteps/s',d['msPerFrameAfterFirst'],'ms/frame',d['stepsPerFrameAfterFirst'],'steps/frame',sum(f['equalsCommitted'] for f in d['frames']),'/26')"; done; }
run pad_old X=1 $FI /tmp/fid2/libmir_e1m1.so
run pad_opt X=1 $FI /tmp/dnf/fidpad/libmir_opt.so
run pad_pgo X=1 $FI /tmp/dnf/fidpad/pgo/libpgo.so
run fidc_opt LLMVM_DOOM_COMPACT=1 $FI /tmp/dnf/fidc/libmir_opt.so
run fidc_pgo LLMVM_DOOM_COMPACT=1 $FI /tmp/dnf/pgo/libpgo.so
L="LLMVM_DOOM_COMPACT=1 LLMVM_DOOM_PLANAR=1 LLMVM_DOOM_CSTR_MAX=65536"
run lean_noopt "$L" $LI /tmp/dnf/lean/libmir_noopt.so
run lean_pgo "$L" $LI /tmp/dnf/lean/pgo/libpgo.so
vb() { # name env img lib skip
  for fast in 0 1; do env $2 LLMVM_VERIFY_FAST=$fast $V --img $3 --mirror $4 --skip-steps $5 --rounds 300 --pin 5 > $F/vbench_$1_fast$fast.json; echo "$1 fast=$fast $(cat $F/vbench_$1_fast$fast.json)"; done; }
vb pad X=1 $FI /tmp/dnf/fidpad/pgo/libpgo.so 240000000
vb fidc LLMVM_DOOM_COMPACT=1 $FI /tmp/dnf/pgo/libpgo.so 170000000
vb lean "$L" $LI /tmp/dnf/lean/pgo/libpgo.so 130000000
