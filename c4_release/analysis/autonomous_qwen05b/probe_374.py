import sys, os, json, math
sys.path.insert(0, 'c4_release')
sys.path.insert(0, 'hf_release/c4-vm-minflop')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
import torch
from c4_min import autonomous_qwen05b_divmod_park as A
from c4_min import validate_normanchor_base as G
from c4vm_minflop import compiler32 as compiler, abi as package_abi, isa

SAMPLE = {p['id']: p for p in json.load(open('hf_release/c4-vm-minflop/tests/corpus_sample.json'))}
src = SAMPLE[450]['src']
words, data = compiler.compile_c(src, link_stdlib=True)
code = package_abi.tag_syscalls([int(w) & 255 for w in words], [int(w) >> 8 for w in words], len(words))
trace = A.ref_steps(code, max_steps=10000)
assert len(trace) >= 358, len(trace)
STEP, OFF = 374, 6
prompt = A.build_prompt(code)
ctx = prompt + sum((G.frame_tokens(s) for s in trace[:STEP]), []) \
      + G.frame_tokens(trace[STEP])[:OFF + 1]
print('context tokens:', len(ctx))

vm = A.build(device='cpu')
B = vm.B
import math
def phases_at(step):
    ctx = prompt + sum((G.frame_tokens(t) for t in trace[:step]), [])           + G.frame_tokens(trace[step])[:22]
    ids2 = torch.tensor([ctx], device='cpu')
    with torch.no_grad():
        o = vm.model(input_ids=ids2, use_cache=False, output_hidden_states=True)
    h = o.hidden_states[22][0, len(ctx) - 1]
    mags = [round(math.hypot(float(h[B.MQB[0] + 2 * n]), float(h[B.MQB[0] + 2 * n + 1])), 2)
            for n in range(8)]
    qa = [round(math.hypot(float(h[B.QAXB[0] + 2 * n]), float(h[B.QAXB[0] + 2 * n + 1])), 2)
          for n in range(8)]
    print(f'step {step} (pos {len(ctx)-1}): MQB mags {mags}  QAXB mags {qa}')
import math
ctx = prompt + sum((G.frame_tokens(t) for t in trace[:357]), []) + G.frame_tokens(trace[357])[:22]
ids2 = torch.tensor([ctx], device='cpu')
with torch.no_grad():
    o = vm.model(input_ids=ids2, use_cache=False, output_hidden_states=True)
r = len(ctx) - 1
with torch.no_grad():
    out = vm.model(input_ids=ids2, use_cache=False, output_hidden_states=True, num_logits_to_keep=2)
hs = out.hidden_states
st = trace[STEP]
print('ref step', STEP, 'pc', hex(st['pc']), 'ax', hex(st['ax']), 'sp', hex(st['sp']),
      'stk', hex(st['stk']), 'mrow', st['mrow'])
prev = trace[STEP-1]
print('prev pc', hex(prev['pc']), 'ax', hex(prev['ax']), 'op-names:',
      [__import__('c4_min.isa', fromlist=['NAMES']).NAMES.get(i.op) for i in code[max(0,st['pc']-2):st['pc']+1]])
g = lambda li, d: round(float(hs[li][0, r, d]), 2)
# the failing token is at offset 6 (PC byte0); the PC-byte0 emission reads
# PCB/PCPB copies. Check the copy-source bands for over-scale.
for band, nm in ((B.PCB, 'PCB'), (B.PCPB2, 'PCPB2'), (B.QAXB, 'QAXB/QSPB')):
    for li in range(1, 24):
        h = hs[li][0, r]
        v = [round(float(h[band[0] + d]), 1) for d in range(8)]
        if any(abs(x) > 1.6 for x in v):
            print(f'hs[{li:2d}] {nm} over-1.5:', v)
            break
print('VBIT@24 (PC b0):', [round(float(x),1) for x in hs[24][0, r, B.VBIT[0]:B.VBIT[0]+8].tolist()])
import torch
top = out.logits[0, r].topk(3)
print('top3:', top.indices.tolist(), 'want 100001:', round(float(out.logits[0, r, 100001]),1))
