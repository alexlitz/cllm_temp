import sys, os, json, math
sys.path.insert(0, 'c4_release')
sys.path.insert(0, 'hf_release/c4-vm-minflop')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
import torch
from c4_min import autonomous_qwen05b_divmod_phasecomp as A
from c4_min import validate_normanchor_base as G
from c4vm_minflop import compiler32 as compiler, abi as package_abi, isa

SAMPLE = {p['id']: p for p in json.load(open('hf_release/c4-vm-minflop/tests/corpus_sample.json'))}
src = SAMPLE[450]['src']
words, data = compiler.compile_c(src, link_stdlib=True)
code = package_abi.tag_syscalls([int(w) & 255 for w in words], [int(w) >> 8 for w in words], len(words))
trace = A.ref_steps(code, max_steps=10000)
assert len(trace) >= 358, len(trace)
STEP, OFF = 357, 21
prompt = A.build_prompt(code)
ctx = prompt + sum((G.frame_tokens(s) for s in trace[:STEP]), []) \
      + G.frame_tokens(trace[STEP])[:OFF + 1]
print('context tokens:', len(ctx))
vm = A.build(device='cuda')
ids = torch.tensor([ctx], device='cuda')
with torch.no_grad():
    out = vm.model(input_ids=ids, use_cache=False, output_hidden_states=True)
B = vm.B
row = len(ctx) - 1          # STK byte0 row of frame STEP
hs = out.hidden_states
g = lambda li, d: round(float(hs[li][0, row, d]), 2)
print('row', row, 'step', STEP, 'offset', OFF)
print('LMQ=', g(22, B.LMQ[0]), 'LMATCH=', g(22, B.LMATCH[0]))
print('LMV=', [round(float(x), 2) for x in hs[22][0, row, B.LMV[0]:B.LMV[0]+8].tolist()])
print('VBIT=', [round(float(x), 1) for x in hs[24][0, row, B.VBIT[0]:B.VBIT[0]+8].tolist()])
top = out.logits[0, row].topk(3)
print('next-token top3:', top.indices.tolist(), 'want 100105:',
      round(float(out.logits[0, row, 100105]), 1), 'got00:',
      round(float(out.logits[0, row, 100000]), 1))
# ref state at this step
s = trace[STEP]
print('ref step', STEP, 'pc', hex(s['pc']), 'ax', hex(s['ax']), 'sp', hex(s['sp']),
      'stk', hex(s['stk']), 'mrow', s['mrow'])
# where is the last store to address sp? scan trace backwards
want_addr = s['sp'] & 0xffffffff
last = None
for k in range(STEP - 1, -1, -1):
    mr = trace[k].get('mrow')
    if mr and (mr[0] & 0xffffffff) == want_addr:
        last = (k, mr)
        break
print('last store to sp:', last, '-> age steps:', STEP - last[0] if last else None)

# manual head-(22,7) scores: q/k from hidden states + rope
attn = vm.model.model.layers[22].self_attn
x = vm.model.model.layers[22].input_layernorm(hs[22][0])  # input to L22, normed
q = attn.q_proj(x.unsqueeze(0))[0]
k = attn.k_proj(x.unsqueeze(0))[0]
v = attn.v_proj(x.unsqueeze(0))[0]
L22 = vm.model.model.layers[22]
pos = torch.arange(x.shape[0], device='cuda')
inv = vm.model.model.rotary_emb.inv_freq.float()
def rope(t):
    d = t.shape[1]
    cos = torch.cos(pos[:, None] * inv[None, :d // 2])
    sin = torch.sin(pos[:, None] * inv[None, :d // 2])
    t1, t2 = t[:, :d // 2], t[:, d // 2:]
    return torch.cat([t1 * cos - t2 * sin, t2 * cos + t1 * sin], dim=-1)
q7 = rope(q[:, 7 * 64:8 * 64])
k0 = rope(k[:, 64:128])   # head7 -> kv group 1
scores = (q7[row] @ k0.T) / math.sqrt(64)
top = scores.topk(6)
print('manual memcam top6:', [(int(i), round(float(v) / 1e6, 2)) for i, v in
                              zip(top.indices.tolist(), top.values.tolist())])
f356 = len(prompt) + 35 * 356
print('store-frame rows 25..33 (M):', [(r, round(float(scores[f356 + r]) / 1e6, 2)) for r in range(25, 34)])
print('BOS row0:', round(float(scores[0]) / 1e6, 2), ' (scores in millions)')

# per-nibble content dots from the MQB/ADRB hidden dims (phasors)
qrow = hs[22][0, row]; krow = hs[22][0, 12842]
import math
tot = 0.0
for nib in range(8):
    qc = float(qrow[B.MQB[0] + 2 * nib]); qs = float(qrow[B.MQB[0] + 2 * nib + 1])
    kc = float(krow[B.ADRB[0] + 2 * nib]); ks = float(krow[B.ADRB[0] + 2 * nib + 1])
    qm, km = math.hypot(qc, qs), math.hypot(kc, ks)
    cosd = (qc * kc + qs * ks) / (qm * km) if qm > 0 and km > 0 else 0.0
    tot += (qc * kc + qs * ks) / 2200.0 ** 2
    print(f'  nib{nib}: phasor-cos={cosd:+.4f}  qmag={qm:.1f} kmag={km:.1f} '
          f'addr-q={math.atan2(qs, qc) / math.pi:+.3f}pi addr-k={math.atan2(ks, kc) / math.pi:+.3f}pi')
print('content total (unit-normalized):', round(tot, 3), 'of 8.0 ideal')
