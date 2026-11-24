"""Teacher-force a long program up to one row and dump every layer's residual at the last rows.
  python row_probe.py SPEC TOKEN OUT.npz   (TOKEN = emitted-token index whose producing row is probed)"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np, torch
torch.set_num_threads(8)
from c4_min import fast_qwen05b as FQ
from c4_min import run_v2_program_gate as G
from c4_min import validate_autonomous_longrun as LRV
from transformers import DynamicCache
spec, tok, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
A, V = FQ.load_A()
sys.path.insert(0, str(FQ.PKG))
from llmvm_qwen05b import api
model = api.load_sparse(FQ.NPZ)
code = G.program(spec, A, V)
tr = A.ref_steps(code, max_steps=4096)
prompt = A.build_prompt(code); exp = LRV.expected_tokens(A, tr, True)
ids = (prompt + exp)[:len(prompt) + tok]
cache = DynamicCache()
with torch.no_grad():
    for s in range(0, len(ids) - 70, 512):
        model(input_ids=torch.tensor([ids[s:min(s + 512, len(ids) - 70)]]), past_key_values=cache, use_cache=True)
    s0 = (len(ids) - 70) // 512 * 512 + (512 if (len(ids) - 70) % 512 == 0 else 0)
    s0 = cache.get_seq_length()
    o = model(input_ids=torch.tensor([ids[s0:]]), past_key_values=cache, use_cache=True, output_hidden_states=True)
hs = torch.stack([h[0] for h in o.hidden_states]).numpy()       # [25, rows, 896]
logits = o.logits[0, -1]
top = torch.topk(logits, 3)
print('pred', top.indices.tolist(), 'want', exp[tok], 'rows', hs.shape)
np.savez(out, hs=hs, first_pos=s0, want=exp[tok], pred=top.indices.tolist())
