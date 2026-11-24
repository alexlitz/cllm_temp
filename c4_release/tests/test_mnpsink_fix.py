"""The opt-in MNP-sink fix leaves the canonical build byte-identical by default.

* the v1 END-park build (endpark.build(version=1)) hashes to the first release's hash 5bccf8bb;
* autonomous_qwen05b_divmod_endpark_mnpsink.build(mnp_sink_fix=False) hashes the same;
* with the fix on, exactly the documented entries change: L0 o_proj +5 (G_MNPE, 4x NMNP),
  L3 FFN -5 (old G_MNPE unit) and +17 (NMNP gate on the MVAL-row G_MEME units).

Builds three dense models in sequence (~2 GB each, freed between builds).
"""
import gc
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('PYTHONHASHSEED', '0')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'c4_release'))
sys.path.insert(0, str(ROOT / 'hf_release/llmvm-qwen2.5-0.5b'))

import torch  # noqa: E402

from llmvm_qwen05b import sparse_io  # noqa: E402

MANIFEST = ROOT / 'hf_release/llmvm-qwen2.5-0.5b/build_manifest.json'
V1_SHA = '5bccf8bbd5c289d1997e29ba2dd32b4f610f769592d631384fa43e776c32ee09'


def _h(t):
    import hashlib
    return hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()


def test_default_byte_identical_and_fix_delta():
    from c4_min import autonomous_qwen05b_divmod_endpark as EP
    from c4_min import autonomous_qwen05b_divmod_endpark_mnpsink as FX
    # The package now ships v2 (docs/REBUILD_05B_V2.md); fix 1 alone is measured against v1.
    want = V1_SHA
    vm = EP.build(version=1)
    assert sparse_io.state_dict_sha256(vm.model) == want
    base = {k: t.detach().clone() for k, t in sparse_io._items(vm.model)
            if k in ('model.layers.0.self_attn.o_proj.weight', 'model.layers.3.mlp.gate_proj.weight',
                     'model.layers.3.mlp.up_proj.weight', 'model.layers.3.mlp.down_proj.weight')}
    base_nnz = sparse_io.census(vm.model)['nonzero']
    base_hashes = {k: _h(t) for k, t in sparse_io._items(vm.model)}
    del vm; gc.collect()
    vm = FX.build(mnp_sink_fix=False)
    assert sparse_io.state_dict_sha256(vm.model) == want
    del vm; gc.collect()
    vm = FX.build()
    fixed_hash = sparse_io.state_dict_sha256(vm.model)
    assert fixed_hash != want
    changed = {}
    for k, t in sparse_io._items(vm.model):
        if k in base:
            d = (t != base[k]).nonzero().tolist()
            changed[k] = d
    assert len(changed['model.layers.0.self_attn.o_proj.weight']) == 5
    l3 = sum(len(changed[k]) for k in changed if '.3.mlp' in k)
    assert l3 == 5 + 17, changed
    assert len(vm.mnp_sink_fix['gated_g_meme_units']) == 17
    assert sparse_io.census(vm.model)['nonzero'] == base_nnz + 17
    for k, t in sparse_io._items(vm.model):   # every other tensor is untouched
        if k not in base:
            assert _h(t) == base_hashes[k], k
    print('fixed state_dict_sha256', fixed_hash)


if __name__ == '__main__':
    torch.set_num_threads(4)
    test_default_byte_identical_and_fix_delta()
    print('ok')
