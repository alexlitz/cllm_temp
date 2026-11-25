"""Build the 0.5B with the v4 divide (opt-in) on CPU, print state-dict sha256 / census, export sparse.

  PYTHONPATH=. python analysis/rebuild_05b_v4_divide/build_v4.py OUT.sparse.npz [--divide v4|v2] [--version 2|3]
"""
import argparse, json, os, sys, inspect
from pathlib import Path
os.environ.setdefault('HF_HUB_OFFLINE', '1')
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'hf_release/llmvm-qwen2.5-0.5b'))
import torch
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '2')))
from llmvm_qwen05b import sparse_io
from c4_min import autonomous_qwen05b_divmod_endpark as EP

ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--divide', default='v4')
ap.add_argument('--version', type=int, default=EP.DEFAULT_VERSION)
a = ap.parse_args()
vm = EP.build(version=a.version, divide=a.divide)
info = dict(sha256=sparse_io.state_dict_sha256(vm.model), census=sparse_io.census(vm.model),
            channels=vm.B.D, divide=vm.divide, version=vm.version, div_added_units=vm.div_added_units,
            ffn_units=vm.ffn_units)
sparse_io.export_sparse(vm.model, a.out)
print(json.dumps(info, indent=1, default=str))
json.dump(info, open(a.out + '.json', 'w'), indent=1, default=str)
