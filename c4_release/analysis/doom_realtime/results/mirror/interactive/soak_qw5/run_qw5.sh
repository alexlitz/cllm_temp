#!/bin/zsh
# quiet-window soak (<= 10 min window: 540 s run); always resumes the paused jobs
O=/tmp/mirror_soak/qw5; mkdir -p $O
G=/tmp/doom_mirror_target/release/doom_gpu; L=/tmp/doom_mirror_target/libgpu_verify.so; M=/tmp/mirror_patch/m/libmir_e1m1.so; IMG=/tmp/mirror_patch/doom_angle_patch.c4img
W=/home/alexlitz/c4_wt/doom-mirror/c4_release/analysis/browser_webgpu/web
trap '/home/alexlitz/c4_runs/quiet_window.sh cont >> $O/qw.txt 2>&1' EXIT
/home/alexlitz/c4_runs/quiet_window.sh stop > $O/qw.txt 2>&1
date +%s >> $O/qw.txt
uptime > $O/load_start.txt; free -g >> $O/load_start.txt; nvidia-smi --query-compute-apps=pid,used_memory --format=csv >> $O/load_start.txt
$G --mode e1m1 --img $IMG --lib $L --mirror $M --rule c1prime --block-aligned --K 4096 --S 32 --pin-draft 29 --gpus 0,1 --verifier-cpus 0-27 --cpu-workers 16 --cpu-queue 4 --cpu-K 262144 --cpu-S 1 --batch-steps 8388608 --lead 1 --events combat:11 --frames 1000000 --max-wall-s 540 --dump-inputs $O/keys.bin --json $O/soak.json > /dev/null 2> $O/progress.txt &
P=$!
while kill -0 $P 2>/dev/null; do echo "$(date +%s) $(awk '/VmRSS|VmSwap/{printf "%s ", $2}' /proc/$P/status 2>/dev/null)" >> $O/mem.txt; sleep 5; done
uptime > $O/load_end.txt
/home/alexlitz/c4_runs/quiet_window.sh cont >> $O/qw.txt 2>&1
date +%s >> $O/qw.txt
trap - EXIT
/tmp/refvm_target/release/c4draft $IMG --cwd $W --keys $O/keys.bin --want-frames $(python3 -c "import json;print(len(json.load(open('$O/soak.json'))['frames']))") --frames-out $O/ref.json --max-cycles 100000000000000 2> $O/ref_err.txt
