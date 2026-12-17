#!/bin/bash
O=/tmp/mirror_q/qw4
G=/tmp/doom_mirror_target/release/doom_gpu; L=/tmp/doom_mirror_target/libgpu_verify.so
M=/tmp/mirror_e1m1/libmir_e1m1.so; MP=/tmp/mirror_patch/m/libmir_e1m1.so; IMGP=/tmp/mirror_patch/doom_angle_patch.c4img
trap '~/c4_runs/quiet_window.sh cont > $O/cont.txt 2>&1' EXIT
uptime > $O/load_before_stop.txt
~/c4_runs/quiet_window.sh stop > $O/stop.txt 2>&1
sleep 3
uptime > $O/load_start.txt; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader >> $O/load_start.txt
date +%s > $O/t_start.txt
C="--mode e1m1 --lib $L --quiet --rule c1prime --block-aligned --K 4096 --S 32 --pin-draft 29 --gpus 0,1 --verifier-cpus 0-27 --cpu-workers 24 --cpu-queue 4 --cpu-K 262144 --cpu-S 1 --batch-steps 8388608 --lead 1 --frames 200"
for i in 1 2 3; do
  for tr in walk:7 combat:7 turns:7; do
    t=$(echo $tr | tr ':' '_')
    timeout 90 $G $C --mirror $M --events $tr --json $O/ref_${t}_r$i.json >/dev/null 2>&1
    timeout 90 $G $C --mirror $MP --img $IMGP --events $tr --json $O/patched_${t}_r$i.json >/dev/null 2>&1
  done
done
date +%s > $O/t_end.txt
uptime > $O/load_end.txt
