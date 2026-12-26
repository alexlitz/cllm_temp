#!/bin/bash
# wave15-generality: the same programs on the OTHER builds of the Doom-variant frame network that the fast pipeline has
# kernels for (fp64 cc937c27 and mixed 1b63ba67, evaluator v14 since round 13), one GPU, short runs from the frame-0
# checkpoint: brick 1-100, chip8 1-40, mzoom 1-16, Doom e8d9b910 walk_7 1-110.  The reference checkpoints and the wanted
# frames are the long runs' (tools/long_runs.sh); the prefix cache of a (program, build) pair is made on first use.
# Each run holds the bench lock; a run whose result exists is skipped.  *[draft -- AI-written, pending review]*
#   bash tools/other_builds.sh [KIND ...]        (default: fp64 mixed)       env: DEV (cuda:1), TAGX (suffix of the run names)
D=$(cd "$(dirname "$0")/.." && pwd); G=$D; R=$(cd "$D/../.." && pwd); cd "$R"
S=${S:-/dev/shm/w15g}; W=${W:-/home/alexlitz/c4_runs/wave15_generality}; L=$W/long; mkdir -p $L
DEV=${DEV:-cuda:1}; BRICK=${BRICK:-$G/images/brick.c4img}; E8D9=${E8D9:-/home/alexlitz/c4_runs/steps_opt/r2_e_o2.c4img}
X=${TAGX:-}
printf -- "--compact\n--wordhex\n--keys\n$G/keys/chip8_12500.bin\n--want\n$S/chip8_ref12001.json\n" > $S/args_chip8_long.txt
printf -- "--compact\n--wordhex\n--keys\n$G/keys/none.bin\n--want\n$S/mzoom_ref501.json\n" > $S/args_mzoom_long.txt
printf -- "--compact\n--wordhex\n--keys\n$G/keys/brick_bot_12500.bin\n--want\n$S/brickB_ref12001.json\n" > $S/args_brick_long.txt
one() {  # NAME REFCK PX KIND FRAMES IMG ARGS [CHUNK]
  [ -f $W/$1.json ] && { echo "skip $1"; return; }
  CHUNK=${8:-16800000} TAG=builds bash $G/tools/run_one.sh $1 $2 $3 $4 $DEV $5 0 $6 $7 > $L/$1_run.txt 2>&1
  grep '^{"exact"' $L/$1_run.txt | cut -c1-400
}
for k in ${@:-fp64 mixed}; do
  one brickB100_${k}$X $S/refck_brickB_long $S/prefix_brickB_$k.pkl $k 100 $BRICK $S/args_brick_long.txt
  one chip8_40_${k}$X $S/refck_chip8_long $S/prefix_chip8_$k.pkl $k 40 $G/images/chip8.c4img $S/args_chip8_long.txt
  one mzoom16_${k}$X $S/refck_mzoom_long $S/prefix_mzoom_$k.pkl $k 16 $G/images/mzoom.c4img $S/args_mzoom_long.txt
  one e8d9_walk110_${k}$X /dev/shm/w14f/refck_e_walk7 /dev/shm/w14f/prefix_e_$k.pkl $k 110 $E8D9 $S/args_e_walk7.txt
done
echo "other_builds: done $(date +%F_%T)"
