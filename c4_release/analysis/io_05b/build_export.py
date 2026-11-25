"""Build the I/O wrapper (mode neural|tool) and export it sparsely (+ manifest json).
The default v2 build is NOT touched; output goes to ~/c4_runs/io05b/."""
import os, sys, json, time, resource
os.environ.setdefault('PYTHONHASHSEED', '0'); os.environ.setdefault('HF_HUB_OFFLINE', '1')
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(os.path.dirname(ROOT), 'hf_release/llmvm-qwen2.5-0.5b'))
import torch
torch.set_num_threads(2)
from llmvm_qwen05b import sparse_io
from c4_min import autonomous_qwen05b_io as IO
mode = sys.argv[1]
out = os.path.join(os.path.expanduser(os.environ.get('IO05B_DIR', '~/c4_runs/io05b')), f'llmvm_qwen05b_io_{mode}.sparse.npz')
t = time.time()
vm = IO.build_io(mode)
info = sparse_io.export_sparse(vm.model, out)
man = dict(mode=mode, state_dict_sha256=info['state_dict_sha256'], nonzero=info['nonzero'], total=info['total'],
           io={k: (v if not isinstance(v, tuple) else list(v)) for k, v in vm.io.items()},
           build_seconds=round(time.time() - t, 1), peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
json.dump(man, open(out.replace('.sparse.npz', '.manifest.json'), 'w'), indent=1, default=str)
print(json.dumps(man, default=str))
