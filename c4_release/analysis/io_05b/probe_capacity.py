"""Capacity probe of the v2 build: free q-heads, FFN units, channels (CPU, dense build ~3.5 GB)."""
import os, sys, time, json, resource
os.environ.setdefault('PYTHONHASHSEED', '0'); os.environ.setdefault('HF_HUB_OFFLINE', '1')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import torch
torch.set_num_threads(2)
from c4_min import autonomous_qwen05b_divmod_endpark as EP
t = time.time(); vm = EP.build(); print('build s', round(time.time()-t, 1))
m = vm.model; B = vm.B
print('B.D', B.D)
out = {}
for L, lay in enumerate(m.model.layers):
    a, f = lay.self_attn, lay.mlp
    used = [h for h in range(14) if bool((a.o_proj.weight[:, h*64:(h+1)*64] != 0).any()) or bool((a.q_proj.weight[h*64:(h+1)*64] != 0).any())]
    live = (f.gate_proj.weight != 0).any(1) | (f.down_proj.weight != 0).any(0)
    last = int(torch.nonzero(live).max()) + 1 if live.any() else 0
    out[L] = dict(free_heads=[h for h in range(14) if h not in used], units=int(live.sum()), last_unit=last)
    print(L, out[L])
ch = [c for c in range(896) if not bool((m.model.embed_tokens.weight[:, c] != 0).any()) and not any(
      bool((w[:, c] != 0).any()) for lay in m.model.layers for w in (lay.self_attn.q_proj.weight, lay.self_attn.k_proj.weight, lay.self_attn.v_proj.weight, lay.mlp.gate_proj.weight, lay.mlp.up_proj.weight))
      and not any(bool((W[c] != 0).any()) for lay in m.model.layers for W in (lay.self_attn.o_proj.weight, lay.mlp.down_proj.weight))]
print('unused channels', ch)
a0 = m.model.layers[0].self_attn
for lane in (30, 31, 62, 63):
    print('L0 g0 K lane', lane, 'nnz', int((a0.k_proj.weight[lane] != 0).sum()), 'q readers', [h for h in range(7) if bool((a0.q_proj.weight[h*64+lane] != 0).any())])
print('vm.ffn_units', vm.ffn_units)
emb = m.model.embed_tokens.weight
used_ids = torch.nonzero((emb[:, 2:] != 0).any(1)).reshape(-1).tolist()
print('ids with non-anchor features', len(used_ids), used_ids[0], used_ids[-1])
print('rss MiB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
json.dump(out, open('/tmp/w3_capacity.json', 'w'))
