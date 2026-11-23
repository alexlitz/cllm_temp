import sys, os, json, math
sys.path.insert(0, 'c4_release')
sys.path.insert(0, 'hf_release/c4-vm-minflop')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
import torch
from c4_min import autonomous_qwen05b_divmod as A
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
B = vm.B
import math
def phases_at(step):
    ctx = prompt + sum((G.frame_tokens(t) for t in trace[:step]), [])           + G.frame_tokens(trace[step])[:22]
    ids2 = torch.tensor([ctx], device='cuda')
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
ids2 = torch.tensor([ctx], device='cuda')
with torch.no_grad():
    o = vm.model(input_ids=ids2, use_cache=False, output_hidden_states=True)
r = len(ctx) - 1
def bigdims(li, row, n=8):
    h = o.hidden_states[li][0, row]
    v, i = h.abs().topk(n)
    names = {}
    for nm in dir(B):
        val = getattr(B, nm)
        if isinstance(val, tuple) and len(val) == 2 and isinstance(val[0], int):
            lo, w = val
            for d in i.tolist():
                if lo <= d < lo + w:
                    names[d] = f'{nm}[{d-lo}]'
    print(f'hs[{li}] row{row}:', [(names.get(int(d), int(d)), round(float(x), 1))
                                  for d, x in zip(i.tolist(), v.tolist())])
# step 357 failing row vs step 330 working row (same offset)
ctx330 = prompt + sum((G.frame_tokens(t) for t in trace[:330]), []) + G.frame_tokens(trace[330])[:22]
ids3 = torch.tensor([ctx330], device='cuda')
with torch.no_grad():
    o2 = vm.model(input_ids=ids3, use_cache=False, output_hidden_states=True)
r330 = len(ctx330) - 1
for li in (8, 9):
    bigdims(li, r); bigdims(li, r330)
print('---')
