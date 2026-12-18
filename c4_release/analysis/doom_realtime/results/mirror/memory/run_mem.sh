#!/bin/zsh
O=/tmp/mirror_mem/${RUN:-r2}; mkdir -p $O
G=/tmp/doom_mirror_target/release/doom_gpu; L=/tmp/doom_mirror_target/libgpu_verify.so; M=/tmp/mirror_patch/m/libmir_e1m1.so; IMG=/tmp/mirror_patch/doom_angle_patch.c4img
$G --mode e1m1 --img $IMG --lib $L --mirror $M --rule c1prime --block-aligned --K 4096 --S 32 --pin-draft 29 --gpus 0,1 --verifier-cpus 0-27 --cpu-workers ${CW:-16} --cpu-queue 4 --cpu-K 262144 --cpu-S 1 --batch-steps 8388608 --lead 1 --events combat:11 --frames 1000000 --max-wall-s ${WALL:-240} --dump-inputs $O/keys.bin --json $O/soak.json > /dev/null 2> $O/progress.txt &
P=$!
sleep 2
~/.pyenv/versions/3.12.6/bin/python3 /tmp/mirror_mem/maps2.py $P $O/cat.txt 10
