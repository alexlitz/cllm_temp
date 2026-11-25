"""llmvm-qwen2.5-0.5b v2 build (docs/REBUILD_05B_V2.md).

* endpark.build(version=1) reproduces the first release (5bccf8bb...ee09, 881,546 non-zeros);
* endpark.build() (v2) equals the package manifest (hash, non-zeros, channels);
* the four fixes are present with exactly the documented structure.
Builds two dense CPU models in sequence (~4 GB peak each).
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

MANIFEST = json.loads((ROOT / 'hf_release/llmvm-qwen2.5-0.5b/build_manifest.json').read_text())
V1_SHA = '5bccf8bbd5c289d1997e29ba2dd32b4f610f769592d631384fa43e776c32ee09'


def test_v1_reproducible_and_v2_is_the_package():
    from c4_min import autonomous_qwen05b_divmod_endpark as EP
    vm = EP.build(version=1)
    assert sparse_io.state_dict_sha256(vm.model) == V1_SHA
    assert sparse_io.census(vm.model)['nonzero'] == 881546 and vm.B.D == 894
    del vm; gc.collect()
    vm = EP.build()
    assert vm.version == 2 and MANIFEST.get('version') == 2
    assert sparse_io.state_dict_sha256(vm.model) == MANIFEST['state_dict_sha256']
    assert sparse_io.census(vm.model)['nonzero'] == MANIFEST['nonzero']
    assert vm.B.D == MANIFEST['channels_used'] == 895
    # fix 1: marker-derived memory flags
    assert len(vm.mnp_sink_fix['gated_g_meme_units']) == 17
    # fix 2: spline compiled to the last position the config admits
    assert vm.phase_compensation['horizon'] == vm.model.config.max_position_embeddings - 1
    # fix 3: END rows carry exactly the BOS sink key/value in the memcam's kv group
    assert vm.end_sink['layer'] == 22 and vm.end_sink['entries'] == 11
    # fix 5: fetch CAM phase-compensated with the same spline as the memory CAM
    assert vm.fetch_phase_compensation['horizon'] == vm.phase_compensation['horizon']
    assert vm.fetch_phase_compensation['added_ffn_units'] == {0: vm.phase_compensation['knots'] + 2, 1: 176}
    assert len(vm.instruction_entry_role_veto['role_lanes']) == 7
    # fix 4: exact-zero OFF gates
    assert vm.step_gain == 512
    assert float(torch.nn.functional.silu(torch.tensor(-vm.step_gain / 4.))) == 0.0
