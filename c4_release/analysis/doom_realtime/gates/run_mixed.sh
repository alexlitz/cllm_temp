#!/bin/zsh
O=/tmp/mirror_g/$1; mkdir -p $O; GPU=${2:-0}
G=/tmp/doom_mirror_target/release/doom_gpu; L=/tmp/doom_mirror_target/libgpu_verify.so; M=/tmp/mirror_e1m1/libmir_e1m1.so
C="--mode e1m1 --frames 26 --lib $L --quiet --mirror $M --rule c1prime --block-aligned --K 4096 --S 32 --batch-steps 67108864"
for i in 1 2 3; do
  uptime > $O/load_r$i.txt; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader >> $O/load_r$i.txt
  LLMVM_MACHINE=mixed $G ${=C} --gpus $GPU --pin-draft 62 --json $O/mixed_g1_pin62_r$i.json >/dev/null 2>&1
  LLMVM_MACHINE=mixed $G ${=C} --gpus $GPU --pin-draft 29 --verifier-cpus 9-15 --json $O/mixed_g1_quiet_r$i.json >/dev/null 2>&1
  $G ${=C} --gpus 0,1 --pin-draft 29 --verifier-cpus 9-15 --cpu-workers 8 --cpu-queue 2 --cpu-K 262144 --cpu-S 1 --json $O/fp64_g2_cpu8_r$i.json >/dev/null 2>&1
done
