#!/bin/bash
# tput.sh: throughput series on the walk_7 key log (--events file:, lead inf), FR frames, interleaved; frames compared with refvm
O=${O:-/tmp/dnf/tput}; mkdir -p $O; R=${RUNS:-3}; FR=${FR:-600}; TR=${TR:-walk_7}
F=/home/alexlitz/c4_wt/doom-fidelity/c4_release/analysis/doom_fidelity/results
for i in $(seq 1 $R); do
  for c in $CONFIGS; do
    ( . /tmp/dnf/cfg/$c.sh
      CMD=$(echo "$CMD" | sed 's/--frames [0-9]*//')
      uptime > $O/${c}_r$i.load
      timeout ${TMO:-300} $CMD $EXTRA --events file:$F/keys_$TR.bin --frames $FR --dump-inputs $O/${c}_r${i}_keys.bin --json $O/${c}_r$i.json > /dev/null 2> $O/${c}_r$i.err )
    python3 /tmp/dnf/bin/detcmp.py $O/${c}_r$i.json /tmp/fid2/detf/ref_$TR.json $F/keys_$TR.bin $O/${c}_r${i}_keys.bin 2>&1 | tail -1
  done
done
