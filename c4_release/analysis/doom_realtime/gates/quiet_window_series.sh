#!/bin/bash
O=/tmp/mirror_q/qw1
B=/tmp/doom_mirror_target/release/doom_rt; A=/tmp/mirror_e1m1/libaot_e1m1.so; M=/tmp/mirror_e1m1/libmir_e1m1.so; D=/tmp/mirror_dirty/libmir_e1m1.so; X=/tmp/mirror_mxd/libmir_e1m1.so
trap '~/c4_runs/quiet_window.sh cont > $O/cont.txt 2>&1' EXIT
uptime > $O/load_before_stop.txt
~/c4_runs/quiet_window.sh stop > $O/stop.txt 2>&1
sleep 3
uptime > $O/load_start.txt
date +%s > $O/t_start.txt
C="--mode e1m1 --frames 26 --quiet --pin-draft 63"
for i in 1 2 3; do
  uptime > $O/load_r$i.txt
  timeout 60 $B $C --json $O/c0c7_w16e3_r$i.json --workers 16 --verifier-pin-each 0-15 --mirror $M --aot $A --expanders 3 --expander-cpus 60-62 --local-states --inflight 160 >/dev/null
  for W in 16 20 24 28; do
    timeout 60 $B $C --json $O/c1p_w${W}_r$i.json --workers $W --verifier-pin-each 0-$((W-1)) --mirror $D --rule c1prime --K 262144 --S 1 --inflight 160 >/dev/null
  done
  for W in 20 28; do
    LLMVM_MX=1 timeout 60 $B $C --json $O/mx_c1p_w${W}_r$i.json --workers $W --verifier-pin-each 0-$((W-1)) --mirror $X --rule c1prime --K 131072 --S 1 --inflight 320 >/dev/null
  done
done
date +%s > $O/t_end.txt
uptime > $O/load_end.txt
