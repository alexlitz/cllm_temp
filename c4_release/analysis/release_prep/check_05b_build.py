#!/usr/bin/env python3
"""Deterministic-build check for the llmvm-qwen2.5-0.5b package, from a clean copy.

Copies the clean package to a scratch dir, runs its own `tools/build_weights.py`
(v2 default, then --version 1) with run_pkg_tests.py's isolated venv, and compares:
  * state-dict sha256, non-zero count, channels with build_manifest(.v1).json;
  * the rebuilt sparse export's arrays with the shipped .npz, array by array.

    python3 check_05b_build.py --pkg <clean pkg> --venv <venv> --scratch <dir>
Ends with PROOF_RESULT: PROVEN|REFUTED (TEST).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--pkg", required=True)
ap.add_argument("--venv", required=True)
ap.add_argument("--scratch", required=True)
a = ap.parse_args()
src = Path(a.pkg).resolve()
scratch = Path(a.scratch).resolve()
if scratch.exists():
    shutil.rmtree(scratch)
shutil.copytree(src, scratch)
here = Path(__file__).resolve().parent
runner = here / "run_pkg_tests.py"
problems, notes = [], []
for version, ship_manifest, ship_npz in [
        (None, "build_manifest.json", "weights/llmvm_qwen05b.sparse.npz"),
        (1, "build_manifest.v1.json", "weights/v1/llmvm_qwen05b.v1.sparse.npz")]:
    # tools/build_weights.py records --out relative to the package dir, so it must be inside it
    out = scratch / "weights" / f"rebuilt_v{version or 2}.npz"
    step = f"script tools/build_weights.py --out {out}" + (f" --version {version}" if version else "")
    rc = subprocess.run([sys.executable, str(runner), "--pkg", str(scratch), "--venv", a.venv,
                         "--threads", "2", "--step", step]).returncode
    if rc != 0:
        problems.append(f"build v{version or 2} rc={rc}")
        continue
    new = json.load(open(scratch / "build_manifest.json"))
    old = json.load(open(src / ship_manifest))
    for k in ("state_dict_sha256", "nonzero", "total", "channels_used", "version"):
        if new.get(k) != old.get(k):
            problems.append(f"v{version or 2} {k}: rebuilt {new.get(k)} != shipped {old.get(k)}")
    za, zb = np.load(out, allow_pickle=False), np.load(src / ship_npz, allow_pickle=False)
    if sorted(za.files) != sorted(zb.files):
        problems.append(f"v{version or 2} npz member names differ")
    else:
        diff = [k for k in za.files if not np.array_equal(za[k], zb[k])]
        if diff:
            problems.append(f"v{version or 2} npz arrays differ: {diff[:5]}")
    notes.append(f"v{version or 2}: sha {new['state_dict_sha256'][:8]} nnz {new['nonzero']:,} "
                 f"ch {new['channels_used']} reload_ok={new.get('sparse_reload_hash_matches')} "
                 f"build {new['build_seconds']}s rss {new['peak_rss_mib']} MiB")
    shutil.copy(scratch / "build_manifest.json", scratch.parent / f"rebuilt_manifest_v{version or 2}.json")
print("\n".join(notes))
if problems:
    print("PROOF_RESULT: REFUTED (TEST) " + "; ".join(problems))
    sys.exit(1)
print("PROOF_RESULT: PROVEN (TEST) clean-copy rebuild reproduces the shipped weights: " + " | ".join(notes)
      + "; every sparse array equal to the shipped .npz")
