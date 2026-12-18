"""PROVEN iff NPZ is, array for array, the sparse export of a fresh build from this tree.

  python npz_provenance_v5.py NPZ --variant v5c_mul     # build(version=5, fixes=('mul',))            (v5c layout)
  python npz_provenance_v5.py NPZ --variant v5i_mul     # build_io('neural', version=5) with LLMVM_SIGNED_DIVMOD=1,
                                                        # LLMVM_05B_SELW=2,0.5,1,2, LLMVM_05B_FIXES=mul (v5i + mul)
"""
import argparse, json, os, sys, tempfile
from pathlib import Path
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('npz'); ap.add_argument('--variant', required=True, choices=['v5c_mul', 'v5i_mul', 'v5c_mulcmp', 'v5i_mulcmp'])
a = ap.parse_args()
if a.variant in ('v5i_mul', 'v5i_mulcmp'):
    os.environ.update(LLMVM_SIGNED_DIVMOD='1', LLMVM_05B_SELW='2,0.5,1,2', LLMVM_05B_FIXES='mul,cmp' if a.variant == 'v5i_mulcmp' else 'mul')
else:
    for k in ('LLMVM_SIGNED_DIVMOD', 'LLMVM_05B_SELW', 'LLMVM_05B_FIXES'):
        os.environ.pop(k, None)
os.environ.setdefault('HF_HUB_OFFLINE', '1')
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'c4_release')); sys.path.insert(0, str(ROOT / 'hf_release/llmvm-qwen2.5-0.5b'))
import torch
torch.set_num_threads(2)
from llmvm_qwen05b import sparse_io
if a.variant in ('v5i_mul', 'v5i_mulcmp'):
    from c4_min import autonomous_qwen05b_io as IO
    vm = IO.build_io('neural', version=5)
    desc = f"build_io('neural', version=5) [signed, SELW 2,0.5,1,2, fixes={os.environ['LLMVM_05B_FIXES']}]"
else:
    from c4_min import autonomous_qwen05b_divmod_endpark as EP
    fx = ('mul', 'cmp') if a.variant == 'v5c_mulcmp' else ('mul',)
    vm = EP.build(version=5, fixes=fx)
    desc = f"build(version=5, fixes={fx})"
assert 'mul' in vm.fixes, vm.fixes
sha = sparse_io.state_dict_sha256(vm.model)
tmp = Path(tempfile.mkdtemp()) / 'fresh.npz'
sparse_io.export_sparse(vm.model, str(tmp))
del vm
A, B = np.load(os.path.expanduser(a.npz)), np.load(tmp)
same = sorted(A.keys()) == sorted(B.keys()) and all(np.array_equal(A[k], B[k]) for k in A.keys())
meta = json.loads(bytes(A['meta']).decode())
if same and meta['state_dict_sha256'] == sha:
    print(f"PROOF_RESULT: PROVEN {Path(a.npz).name} == sparse export of a fresh {desc}, state-dict sha256 {sha}, "
          f"{len(A.keys())} arrays identical")
    sys.exit(0)
print(f"PROOF_RESULT: REFUTED {a.npz} differs from a fresh {desc} (fresh sha {sha}, file meta {meta['state_dict_sha256']})")
sys.exit(1)
