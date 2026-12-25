#!/bin/bash
# (wave 16) the inputs of the boot runs, CPU only, no lock: the walk_7 reference checkpoints (frames 0, 55, 70, 550) and the
# program prefix cache of each image, in the scratch folder.  About 300 MB of /dev/shm for both images.  Idempotent.
# usage: setup16.sh [e] [f]        (e = e8d9b910, f = ff751b71; default both)      *[draft -- AI-written, pending review]*
D=$(cd "$(dirname "$0")/.." && pwd); R=$(cd "$D/../.." && pwd); cd "$R"
PY=${PY:-$([ -x $HOME/.pyenv/versions/3.12.6/bin/python3 ] && echo $HOME/.pyenv/versions/3.12.6/bin/python3 || command -v python3)}
S=${S:-/dev/shm/w16boot}; W=${W:-$HOME/c4_runs/wave16_boot_realtime/w}; mkdir -p $S $W
IMGDIR=${IMGDIR:-$R/analysis/doom_steps_opt/images}
WANT=$R/analysis/doom_steps_opt/results/gate_faithful_walk7_1100.json
one() {  # IMG RCK PREFIX
  A=(--img $1 --expect "" --compact --wordhex --keys walk_7)
  miss=""; for k in 00 55 70 550; do [ -f $2/frame${k}_read.pkl ] || miss="$miss $k"; done
  if [ -n "$miss" ]; then
    echo "$(date +%T) reference checkpoints of $(basename $1):$miss"
    mkdir -p $2.tmp
    $PY -m c4_min.minparam_frames.e1m1_faithful ref "${A[@]}" --frames 551 --ckpt-dir $2.tmp --ckpt-frames 0,55,70,550 --want $WANT \
        --out $W/ref_$(basename $2).json > $W/ref_$(basename $2).out 2>&1 || { tail -3 $W/ref_$(basename $2).out; return 1; }
    mkdir -p $2; for f in $2.tmp/*.pkl; do [ -f $2/$(basename $f) ] || mv $f $2/; done; rm -rf $2.tmp
  fi
  [ -f $3 ] || { echo "$(date +%T) prefix cache $3 (about 2 minutes)"
    $PY -m c4_min.minparam_frames.e1m1_faithful prefix --kind fp32 "${A[@]}" --out $S/x --prefix-cache $3 > $W/prefix_$(basename $3).out 2>&1 || { tail -3 $W/prefix_$(basename $3).out; return 1; }; }
  ls $2 | tr '\n' ' '; echo
}
for w in ${@:-e f}; do
  case $w in
    e) one $IMGDIR/r2_e_o2.c4img $S/refck_e_walk7 $S/prefix_e_fp32.pkl ;;
    f) one $IMGDIR/r3_o3.c4img $S/refck_r3_walk7 $S/prefix_r3_fp32.pkl ;;
  esac
done
du -sh $S
