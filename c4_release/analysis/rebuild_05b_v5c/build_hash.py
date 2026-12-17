"""Rebuild one 0.5B variant and print its state-dict sha256 (no export).
  python analysis/rebuild_05b_v5c/build_hash.py v2|v4|v5c|v5h|v5i
v5h/v5i need LLMVM_SIGNED_DIVMOD=1 LLMVM_05B_SELW=2,0.5,1,2 (set here); v5h = v5i without the L0 g0 veto."""
import os, sys, json
from pathlib import Path
which = sys.argv[1]
if which in ('v5h', 'v5i'):
    os.environ['LLMVM_SIGNED_DIVMOD'] = '1'
    os.environ['LLMVM_05B_SELW'] = '2,0.5,1,2'
os.environ.setdefault('HF_HUB_OFFLINE', '1')
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'hf_release/llmvm-qwen2.5-0.5b'))
sys.path.insert(0, str(ROOT / 'c4_release'))
import torch
torch.set_num_threads(4)
from llmvm_qwen05b import sparse_io
if which in ('v5h', 'v5i'):
    from c4_min import autonomous_qwen05b_io as IO
    if which == 'v5h':
        IO._NO_L0G0_VETO = True
    vm = IO.build_io('neural', version=5)
else:
    from c4_min import autonomous_qwen05b_divmod_endpark as EP
    vm = EP.build(version={'v2': 2, 'v4': 4, 'v5c': 5}[which])
print(json.dumps(dict(variant=which, sha256=sparse_io.state_dict_sha256(vm.model))), flush=True)
