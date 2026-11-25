"""The default builder (autonomous_qwen05b_divmod_endpark.build(), v2) is unchanged by the I/O work:
build it from this worktree and print its state-dict sha256 (expect 8306321d...)."""
import os, sys
os.environ.setdefault('PYTHONHASHSEED', '0'); os.environ.setdefault('HF_HUB_OFFLINE', '1')
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(os.path.dirname(ROOT), 'hf_release/llmvm-qwen2.5-0.5b'))
import torch; torch.set_num_threads(2)
from llmvm_qwen05b import sparse_io
from c4_min import autonomous_qwen05b_divmod_endpark as EP
from c4_min import autonomous_qwen05b_io  # noqa: F401  (importing the wrapper must not change the default build)
h = sparse_io.state_dict_sha256(EP.build().model)
print('default build sha256', h, 'MATCHES v2 8306321d' if h.startswith('8306321d') else 'DIFFERS')
