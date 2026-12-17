#!/bin/zsh
O=/tmp/mirror_g/$1; mkdir -p $O
G=/tmp/doom_mirror_target/release/doom_gpu; L=/tmp/doom_mirror_target/libgpu_verify.so; M=/tmp/mirror_e1m1/libmir_e1m1.so
C="--mode e1m1 --frames 26 --lib $L --quiet --mirror $M --rule c1prime --block-aligned --K 4096 --S 32 --batch-steps 67108864 --pin-draft 29"
for i in 1 2 3; do
  uptime > $O/load_r$i.txt; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader >> $O/load_r$i.txt
  $G ${=C} --gpus 0,1 --verifier-cpus 0-27 --cpu-workers 24 --cpu-queue 4 --cpu-K 262144 --cpu-S 1 --json $O/fp64_g2_cpu24_r$i.json >/dev/null 2>&1
  $G ${=C} --gpus 0,1 --verifier-cpus 0-27 --cpu-workers 28 --cpu-queue 4 --cpu-K 262144 --cpu-S 1 --json $O/fp64_g2_cpu28_r$i.json >/dev/null 2>&1
  LLMVM_MACHINE=mixed $G ${=C} --gpus 0 --verifier-cpus 9-15 --json $O/mixed_g1_r$i.json >/dev/null 2>&1
  LLMVM_MACHINE=mixed $G ${=C} --gpus 0,1 --verifier-cpus 0-27 --cpu-workers 16 --cpu-queue 4 --cpu-K 262144 --cpu-S 1 --json $O/mixed_g2_cpu16_r$i.json >/dev/null 2>&1
done
