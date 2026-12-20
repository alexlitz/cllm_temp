#!/bin/bash
# det.sh NAME: walk_7 + combat_7 1,100 frames (lead 1, --events file:) through config NAME; compare with refvm (faithful image)
c=$1; O=${O:-/tmp/dnf/det}; mkdir -p $O; N=${N:-1100}
F=/home/alexlitz/c4_wt/doom-fidelity/c4_release/analysis/doom_fidelity/results
for n in ${TRACES:-walk_7 combat_7}; do
  ( . /tmp/dnf/cfg/$c.sh
    CMD=$(echo "$CMD" | sed 's/--batch-steps [0-9]*/--batch-steps 8388608/; s/--frames [0-9]*//')
    timeout 300 $CMD --lead 1 --events file:$F/keys_$n.bin --frames $N --dump-inputs $O/${c}_keys_$n.bin --json $O/${c}_$n.json > /dev/null 2> $O/${c}_$n.err )
  python3 /tmp/dnf/bin/detcmp.py $O/${c}_$n.json /tmp/fid2/detf/ref_$n.json $F/keys_$n.bin $O/${c}_keys_$n.bin
done
