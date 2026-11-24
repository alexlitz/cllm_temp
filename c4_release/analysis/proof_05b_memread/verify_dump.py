"""Provenance check: rebuild the canonical 0.5B VM (END-park + phase
compensation, c4_min/autonomous_qwen05b_divmod_endpark.py) from source on
CPU, re-extract its sparse weights / RoPE tables (extract_weights.py), and
require every array to equal the dump the proofs read.

  PYTHONPATH=. python analysis/proof_05b_memread/verify_dump.py DUMP_DIR
"""
import os, sys, subprocess, tempfile, json
import numpy as np

dump = sys.argv[1]
here = os.path.dirname(os.path.abspath(__file__))
with tempfile.TemporaryDirectory() as td:
    r = subprocess.run([sys.executable, os.path.join(here, "extract_weights.py"), td],
                       env=dict(os.environ, PYTHONPATH="."), capture_output=True, text=True)
    print(r.stdout[-2000:], r.stderr[-2000:])
    if r.returncode != 0:
        print("PROOF_RESULT: INCONCLUSIVE rebuild failed rc=%d" % r.returncode); sys.exit(1)
    a, b = np.load(os.path.join(dump, "weights.npz")), np.load(os.path.join(td, "weights.npz"))
    ma, mb = json.load(open(os.path.join(dump, "meta.json"))), json.load(open(os.path.join(td, "meta.json")))
    bad = [k for k in set(a.files) | set(b.files) if k not in a.files or k not in b.files
           or not np.array_equal(a[k], b[k])]
    same_meta = ma["sparse_sha256"] == mb["sparse_sha256"] and ma["total_nonzero"] == mb["total_nonzero"]
    if bad or not same_meta:
        print("PROOF_RESULT: REFUTED dump differs from a fresh build: %s meta_same=%s" % (sorted(bad)[:10], same_meta))
        sys.exit(1)
    print("PROOF_RESULT: PROVEN dump == fresh build (%d arrays, sparse sha256 %s, %d nonzero)"
          % (len(a.files), mb["sparse_sha256"], mb["total_nonzero"]))
