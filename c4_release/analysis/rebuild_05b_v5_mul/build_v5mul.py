"""Build + export one rebuild/05b-v5-mul candidate (sparse npz + .json record).
  PYTHONPATH=. python analysis/rebuild_05b_v5_mul/build_v5mul.py v5c_mul|v5h_mul|v5i_mul OUT.sparse.npz
v5c_mul = build(version=5, fixes=('mul',))  (plain v5c layout, unsigned, bank weights 1,1,1,1)
v5i_mul = build_io('neural', version=5) with LLMVM_SIGNED_DIVMOD=1 LLMVM_05B_SELW=2,0.5,1,2 LLMVM_05B_FIXES=mul
v5c_mulcmp = build(version=5, fixes=('mul', 'cmp'))  (research: + exact comparison enable, §4.5)
v5i_mulcmp = v5i_mul + fix 'cmp' (LLMVM_05B_FIXES=mul,cmp)
v5h_mul = v5i_mul without the L0 g0 veto (IO._NO_L0G0_VETO; base of the veto proof)"""
import json, os, sys
from pathlib import Path
which, out = sys.argv[1], sys.argv[2]
if which in ('v5h_mul', 'v5i_mul', 'v5i_mulcmp', 'v5h_mulcmp'):
    os.environ.update(LLMVM_SIGNED_DIVMOD='1', LLMVM_05B_SELW='2,0.5,1,2', LLMVM_05B_FIXES='mul,cmp' if which.endswith('cmp') else 'mul')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'hf_release/llmvm-qwen2.5-0.5b')); sys.path.insert(0, str(ROOT / 'c4_release'))
import torch
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
from llmvm_qwen05b import sparse_io
if which in ('v5c_mul', 'v5c_mulcmp'):
    from c4_min import autonomous_qwen05b_divmod_endpark as EP
    vm = EP.build(version=5, fixes=('mul',) if which == 'v5c_mul' else ('mul', 'cmp'))
else:
    from c4_min import autonomous_qwen05b_io as IO
    IO._NO_L0G0_VETO = which.startswith('v5h')
    vm = IO.build_io('neural', version=5)
assert 'mul' in vm.fixes
info = dict(variant=which, sha256=sparse_io.state_dict_sha256(vm.model), census=sparse_io.census(vm.model), fixes=list(vm.fixes),
            io=None if which.startswith('v5c') else 'neural', signed_divmod=os.environ.get('LLMVM_SIGNED_DIVMOD'),
            selw=os.environ.get('LLMVM_05B_SELW'), selector_reweight=getattr(vm, 'selector_reweight', None),
            fetch_readout=getattr(vm, 'fetch_readout', None), memory_readout=getattr(vm, 'memory_readout', None),
            io_l0g0_selector_veto=getattr(vm, 'io_l0g0_selector_veto', None))
sparse_io.export_sparse(vm.model, out)
print(json.dumps(info, default=str)[:400])
json.dump(info, open(out + '.json', 'w'), indent=1, default=str)
