"""Build the v3 candidate on CPU, print its state-dict sha256 / census / memcam parameters,
and export the sparse weights (loadable by fast_qwen05b via LLMVM_05B_NPZ).

  PYTHONPATH=. python analysis/rebuild_05b_v3/build_v3.py OUT.sparse.npz
"""
import json, os, sys
from pathlib import Path
os.environ.setdefault('HF_HUB_OFFLINE', '1')
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'hf_release/llmvm-qwen2.5-0.5b'))
import torch
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
from llmvm_qwen05b import sparse_io
from c4_min import autonomous_qwen05b_divmod_endpark as EP

out = sys.argv[1]
vm = EP.build(version=3)
info = dict(sha256=sparse_io.state_dict_sha256(vm.model), census=sparse_io.census(vm.model),
            channels=vm.B.D, memcam_v3=vm.memcam_v3)
sparse_io.export_sparse(vm.model, out)
print(json.dumps(info, indent=1, default=str))
json.dump(info, open(out + '.json', 'w'), indent=1, default=str)
