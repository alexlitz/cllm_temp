"""Teacher-force src:loop_sum:<n> and dump the L22 memcam scores at one failing query row.
  python loopsum_memcam_probe.py N TOKEN [npz]"""
import os, sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np, torch
torch.set_num_threads(8)
from c4_min import fast_qwen05b as FQ
from c4_min import run_v2_program_gate as G
from transformers import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
spec, tok = sys.argv[1], int(sys.argv[2])
if ':' not in spec: spec = f'src:loop_sum:{spec}'
A, V = FQ.load_A()
sys.path.insert(0, str(FQ.PKG))
from llmvm_qwen05b import api
model = api.load_sparse(sys.argv[3] if len(sys.argv) > 3 else FQ.NPZ)
code = G.program(spec, A, V)
from c4_min import validate_autonomous_longrun as LRV
tr = A.ref_steps(code, max_steps=4096)
prompt = A.build_prompt(code); exp = LRV.expected_tokens(A, tr, True)
ids = prompt + exp
qpos = len(prompt) + tok - 1           # row that predicts emitted token `tok`
ids = ids[:qpos + 1]
grab = []
h = model.model.layers[22].self_attn.q_proj.register_forward_pre_hook(lambda m, i: grab.append(i[0][0].detach().clone()))
cache = DynamicCache()
with torch.no_grad():
    for s in range(0, len(ids), 512):
        o = model(input_ids=torch.tensor([ids[s:s + 512]]), past_key_values=cache, use_cache=True)
pred = int(o.logits[0, -1].argmax())
h.remove()
x = torch.cat(grab)                    # normed input of L22 attention, [T, 896]
att = model.model.layers[22].self_attn
q = att.q_proj(x)[:, 7 * 64:8 * 64]; k = att.k_proj(x)[:, 64:128]
pos = torch.arange(len(ids))[None]
cos, sin = model.model.rotary_emb(x[None], pos)
qr, kr = apply_rotary_pos_emb(q[None, None], k[None, None], cos, sin)
sc = (kr[0, 0] @ qr[0, 0, -1]) / 8.0
top = torch.topk(sc, 12)
B = None
rows = []
for v, i in zip(top.values.tolist(), top.indices.tolist()):
    rel = i - len(prompt); fr, off = (rel // 35, rel % 35) if rel >= 0 else (None, None)
    rows.append(dict(pos=i, delta=qpos - i, frame=fr, offset=off, token=ids[i], score=v))
near = [dict(delta=d, offset=(qpos - d - len(prompt)) % 35, token=ids[qpos - d], score=float(sc[qpos - d]))
        for d in range(1, 80)]
print(json.dumps(dict(qpos=qpos, pred=pred, want=exp[tok], top=rows[:4], near=[r for r in near if r['score'] > 4.85e6]), indent=1))
if len(sys.argv) > 4:
    np.savez(sys.argv[4], x=x[-120:].numpy(), q=q[-1].detach().numpy(), k=k[-120:].detach().numpy(), sc=sc[-120:].detach().numpy())
