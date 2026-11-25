#!/bin/bash
cd /home/alexlitz/c4_wt/spec-frames/c4_release
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for kind in $1; do for src in oneliner ifelse loop; do
  f=analysis/spec_frames/selfhost_${kind}_${src}_spec.json
  [ -f $f ] && python -c "import json,sys; sys.exit(0 if json.load(open('$f'))['pass'] else 1)" && continue
  nice -n 10 python -m c4_min.minparam_frames.selfhost_io --kind $kind --src $src --engine spec --out $f 2>&1 | grep -E "PROOF_RESULT|Error|error"
done; done
