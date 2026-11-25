"""Build the v5 candidate (v3 + v4b divide + v5 fixes) on CPU, print sha256 / census, export sparse.

  PYTHONPATH=. python analysis/rebuild_05b_v5/build_v5.py OUT.sparse.npz [--version 5] [--divide v4b]
"""
import argparse, json, os, sys
from pathlib import Path
os.environ.setdefault('HF_HUB_OFFLINE', '1')
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'hf_release/llmvm-qwen2.5-0.5b'))
import torch
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
from llmvm_qwen05b import sparse_io
from c4_min import autonomous_qwen05b_divmod_endpark as EP

ap = argparse.ArgumentParser()
ap.add_argument('out')
ap.add_argument('--version', type=int, default=5)
ap.add_argument('--divide', default='v4b')
a = ap.parse_args()
vm = EP.build(version=a.version, divide=a.divide)
info = dict(sha256=sparse_io.state_dict_sha256(vm.model), census=sparse_io.census(vm.model),
            channels=vm.B.D, version=a.version, divide=a.divide,
            fetch_readout=getattr(vm, 'fetch_readout', None), memory_readout=getattr(vm, 'memory_readout', None),
            memcam_v5=getattr(vm, 'memcam_v5', None))
sparse_io.export_sparse(vm.model, a.out)
print(json.dumps(info, indent=1, default=str))
json.dump(info, open(a.out + '.json', 'w'), indent=1, default=str)
