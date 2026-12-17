"""PROVEN iff NPZ is, array for array, the sparse export of a fresh build(divide=DIVIDE) from this tree.

  PYTHONPATH=../.. python npz_provenance.py NPZ [--divide v4] [--version 2]
"""
import argparse, json, os, sys, tempfile
from pathlib import Path
import numpy as np
os.environ.setdefault('HF_HUB_OFFLINE', '1')
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'c4_release')); sys.path.insert(0, str(ROOT / 'hf_release/llmvm-qwen2.5-0.5b'))
import torch
torch.set_num_threads(2)
from llmvm_qwen05b import sparse_io
from c4_min import autonomous_qwen05b_divmod_endpark as EP
ap = argparse.ArgumentParser(); ap.add_argument('npz'); ap.add_argument('--divide', default='v4b')
ap.add_argument('--version', type=int, default=4); ap.add_argument('--fixes', default='mul')
a = ap.parse_args()
vm = EP.build(version=a.version, fixes=tuple(f for f in a.fixes.split(',') if f))
sha = sparse_io.state_dict_sha256(vm.model)
tmp = Path(tempfile.mkdtemp()) / 'fresh.npz'
sparse_io.export_sparse(vm.model, str(tmp))
del vm
A, B = np.load(os.path.expanduser(a.npz)), np.load(tmp)
same = sorted(A.keys()) == sorted(B.keys()) and all(np.array_equal(A[k], B[k]) for k in A.keys())
meta = json.loads(bytes(A['meta']).decode())
if same and meta['state_dict_sha256'] == sha:
    print(f"PROOF_RESULT: PROVEN {Path(a.npz).name} == sparse export of a fresh build(version={a.version}, fixes=({a.fixes})), "
          f"state-dict sha256 {sha}, {len(A.keys())} arrays identical")
    sys.exit(0)
print(f"PROOF_RESULT: REFUTED {a.npz} differs from a fresh build (fresh sha {sha}, file meta {meta['state_dict_sha256']})")
sys.exit(1)
