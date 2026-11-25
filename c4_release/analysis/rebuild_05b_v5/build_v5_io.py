"""Build v5 (+ optional LLMVM_05B_SELW selector weights) and optionally the I/O wrapper on top.
  PYTHONPATH=. python analysis/rebuild_05b_v5/build_v5_io.py OUT.sparse.npz [--io neural|tool]"""
import argparse, json, os, sys
from pathlib import Path
os.environ.setdefault('HF_HUB_OFFLINE', '1')
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'hf_release/llmvm-qwen2.5-0.5b'))
import torch
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
from llmvm_qwen05b import sparse_io
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--io', default=None)
a = ap.parse_args()
if a.io:
    from c4_min import autonomous_qwen05b_io as IO
    vm = IO.build_io(a.io, version=5)
else:
    from c4_min import autonomous_qwen05b_divmod_endpark as EP
    vm = EP.build(version=5)
info = dict(sha256=sparse_io.state_dict_sha256(vm.model), census=sparse_io.census(vm.model), io=a.io, signed_divmod=os.environ.get('LLMVM_SIGNED_DIVMOD'),
            selw=os.environ.get('LLMVM_05B_SELW'), selector_reweight=getattr(vm, 'selector_reweight', None),
            fetch_readout=getattr(vm, 'fetch_readout', None), memory_readout=getattr(vm, 'memory_readout', None))
sparse_io.export_sparse(vm.model, a.out)
print(json.dumps(info, default=str)[:600])
json.dump(info, open(a.out + '.json', 'w'), indent=1, default=str)
