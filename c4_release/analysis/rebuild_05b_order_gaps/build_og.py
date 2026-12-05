"""Build the 0.5B version 4 with opt-in order-certification fixes, print sha256 / census, export sparse.

  PYTHONPATH=. python analysis/rebuild_05b_order_gaps/build_og.py OUT.sparse.npz --fixes mul
"""
import argparse, json, os, sys
from pathlib import Path
os.environ.setdefault('HF_HUB_OFFLINE', '1')
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'hf_release/llmvm-qwen2.5-0.5b')); sys.path.insert(0, str(ROOT / 'c4_release'))
import torch
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '2')))
from llmvm_qwen05b import sparse_io
from c4_min import autonomous_qwen05b_divmod_endpark as EP

ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--fixes', default='mul')
ap.add_argument('--version', type=int, default=4)
a = ap.parse_args()
fixes = tuple(f for f in a.fixes.split(',') if f)
vm = EP.build(version=a.version, fixes=fixes)
info = dict(sha256=sparse_io.state_dict_sha256(vm.model), census=sparse_io.census(vm.model),
            channels=vm.B.D, divide=vm.divide, version=vm.version, fixes=list(vm.fixes),
            exact_mul=getattr(vm, 'exact_mul', None), ffn_units=vm.ffn_units)
sparse_io.export_sparse(vm.model, a.out)
print(json.dumps(info, indent=1, default=str))
json.dump(info, open(a.out + '.json', 'w'), indent=1, default=str)
