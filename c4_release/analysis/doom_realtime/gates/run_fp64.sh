#!/bin/zsh
O=/tmp/mirror_g/$1; mkdir -p $O
G=/tmp/doom_mirror_target/release/doom_gpu; L=/tmp/doom_mirror_target/libgpu_verify.so; M=/tmp/mirror_e1m1/libmir_e1m1.so
C="--mode e1m1 --frames 26 --lib $L --quiet --mirror $M --rule c1prime --block-aligned --K 4096 --S 32 --batch-steps 67108864 --gpus 0,1 --pin-draft 29"
for i in 1 2; do
  uptime > $O/load_r$i.txt
  for W in 16 24; do
    $G ${=C} --verifier-cpus 0-27 --cpu-workers $W --cpu-queue 2 --cpu-K 262144 --cpu-S 1 --json $O/fp64_g2_cpu${W}_r$i.json >/dev/null 2>&1
    $G ${=C} --verifier-cpus 0-27 --cpu-workers $W --cpu-queue 4 --cpu-K 262144 --cpu-S 1 --json $O/fp64_g2_cpu${W}q4_r$i.json >/dev/null 2>&1
  done
done
