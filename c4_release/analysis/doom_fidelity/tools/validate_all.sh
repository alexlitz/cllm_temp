#!/usr/bin/env bash
# validate_all.sh IMAGE -- the full gate set for a fidelity image (results/ + validation_log.txt)
# *[draft -- AI-written, pending review]*
set -u
H=$(cd "$(dirname "$0")/.." && pwd); I=$(realpath "$1"); PY=${PY:-$HOME/.pyenv/versions/3.12.6/bin/python3}
log=$H/results/validation_log.txt; : > $log
echo "image $(sha256sum $I)" | tee -a $log
python3 $H/tools/classify.py script 26 $I $H/results/classify_script.json | tee -a $log
for t in walk_7 combat_7 turns_7 idle combat_11_soak bot_g1; do
  python3 $H/tools/classify.py $t 3000 $I $H/results/classify_$t.json | tee -a $log
done
python3 $H/tools/classify.py cheat_test 60 $I $H/results/classify_cheat_test.json | tee -a $log
# heap-shift invariance: same frames with the heap base moved by 512 B and 64 KiB
python3 $H/fidelity_patches.py ${PORT_SRC:-/home/alexlitz/Documents/misc/c4_doom/.wt-playdoom-e1m1/id_port/interactive_full/doom_interactive.c} /tmp/fid_val.c >/dev/null 2>&1
for s in 0 512 65536; do $PY $H/tools/build_variant.py /tmp/fid_val.c /tmp/fid_val_shift$s.c4img --heap-shift $s >/dev/null; done
cmp -s /tmp/fid_val_shift0.c4img $I && echo "shift-0 rebuild == image" | tee -a $log
for t in combat_7 combat_11_soak bot_g1 walk_7; do
  for s in 0 512 65536; do $H/tools/run_port.sh /tmp/fid_val_shift$s.c4img $H/results/keys_$t.bin 3000 /tmp/fid_val_${t}_$s.json >/dev/null; done
  for s in 512 65536; do echo -n "heap-shift $s $t: " | tee -a $log; python3 $H/tools/diffruns.py /tmp/fid_val_${t}_0.json /tmp/fid_val_${t}_$s.json | tee -a $log; done
done
# native determinism: two runs, identical hashes
for t in combat_7 bot_g1; do
  for r in 1 2; do python3 $H/tools/run_native.py /tmp/doom_fid_native/linuxdoom_native /home/alexlitz/Documents/misc/c4_doom/id_port $H/results/keys_$t.bin 3000 /tmp/fid_det_${t}_$r.json >/dev/null; done
  echo -n "native determinism $t: " | tee -a $log; python3 $H/tools/diffruns.py /tmp/fid_det_${t}_1.json /tmp/fid_det_${t}_2.json | tee -a $log
done
rm -f /tmp/fid_val_shift*.c4img
