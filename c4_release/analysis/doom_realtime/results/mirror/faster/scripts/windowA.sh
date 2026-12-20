#!/bin/bash
# GPU window A: gpu_battery, GPU C1' tampers (fp64 kernel), determinism walk_7/combat_7 1,100 frames (lead 1), latency (lead 1, 200 frames)
D=/home/alexlitz/Documents/misc/c4_release/.claude/worktrees/agent-aadd6df36ed3e694e/c4_release/analysis/doom_realtime
R=$D/results/mirror/faster; mkdir -p $R
date
/tmp/dnf/v2/gpu_battery /home/alexlitz/c4_wt/doom-mirror/c4_release/analysis/web_canonical/results/port_battery $R/gpu_battery.json --lib /tmp/dnf/v2/libgpu_verify.so | cut -c1-600
date
(cd $D && DOOM_GPU=/tmp/dnf/v2/doom_gpu GPUS=0,1 python3 gates/tamper_c1p_gpu.py /tmp/mirror_e1m1/libmir_e1m1.so /tmp/dnf/v2/libgpu_verify.so) > /tmp/dnf/tamper_gpu.log 2>&1
tail -3 /tmp/dnf/tamper_gpu.log
date
O=/tmp/dnf/det N=1100 /tmp/dnf/bin/det.sh latfidc
O=/tmp/dnf/det N=1100 /tmp/dnf/bin/det.sh latlean
date
# latency: lead 1, 200 frames, traces walk:7 combat:7 turns:7
for i in 1 2; do
  for c in latbase latfidc latlean; do
    for tr in walk:7 combat:7 turns:7; do
      t=$(echo $tr | tr ':' '_')
      ( . /tmp/dnf/cfg/$c.sh; CMD=$(echo "$CMD" | sed 's/--frames [0-9]*//'); timeout 90 $CMD --lead 1 --frames 200 --events $tr --json /tmp/dnf/lat/${c}_${t}_r$i.json > /dev/null 2>&1 )
    done
  done
done
date
