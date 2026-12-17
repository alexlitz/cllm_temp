#!/bin/bash
# Paging / eviction regression gate (docs/REBUILD_05B_V5_UNBOUNDED.md §12.7).  Pins the host bugs found by the
# Doom runs: replaced code slot (two entries), page-load position (after the frame's PC bytes), eviction tail
# measured from host rows (monitor --check-host-rows), and the current instruction's slot replaced mid-frame
# (pagealias:6 diverged at token 711 before that fix).  Prints PROOF_RESULT (TEST) for the queue.
set -u
OUT=${OUT:-/tmp/paging_regress.json}
LLMVM_SIGNED_DIVMOD=1 python3 -m c4_min.run_v5_gate --npz ${NPZ:-/home/alexlitz/c4_runs/v5_unbounded/v5i_io_neural.sparse.npz} \
  --spec --page 32 --check-host-rows --threads 4 pagealias:6 pagealias:3:128 pagealias:4:20000 base:func base:si_li src:loop_sum:3 \
  --output "$OUT" || { echo "PROOF_RESULT: REFUTED runner error (host-row monitor or crash)"; exit 1; }
python3 - "$OUT" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
bad = [r['spec'] for r in d['rows'] if not r['exact']]
ok = not bad and d['programs'] == 6
print('PROOF_RESULT:', 'PROVEN' if ok else 'REFUTED', f"{d['exact']}/{d['programs']} exact, host-row monitor on", bad)
sys.exit(0 if ok else 1)
PY
