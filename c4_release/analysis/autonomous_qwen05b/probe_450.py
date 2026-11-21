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
