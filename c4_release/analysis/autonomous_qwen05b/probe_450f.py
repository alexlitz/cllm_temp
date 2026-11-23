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
for st in (150, 250, 300, 330, 350, 357):
    phases_at(st)
