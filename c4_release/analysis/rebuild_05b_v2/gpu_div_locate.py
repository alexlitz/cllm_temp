"""Locate where a GPU batch-16 AR run of a DIV program leaves the exact fp32 values of the
CPU run: capture every layer's residual input at the DIV frame rows, compare channel-wise.
  python gpu_div_locate.py cuda:1 OUT.npz
"""
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np, torch
torch.backends.cuda.matmul.allow_tf32 = False
from c4_min import autonomous_qwen05b_divmod_endpark as EP
from c4_min import validate_divmod_integrated as VD
A = VD.A
dev, out = sys.argv[1], sys.argv[2]
version = int(os.environ.get('V', '2'))
P = A.isa.assemble
pairs = json.load(open(os.path.expanduser('~/c4_runs/rebuild_05b_v2/gates/failing_pairs.json')))
progs = [P([('IMM', a), ('PSH', 0), ('IMM', b), (op, 0), ('HALT', 0)]) for a, b in pairs[224:232] for op in ('DIV', 'MOD')]
names = [f'{op}:{a:#x}:{b:#x}' for a, b in pairs[224:232] for op in ('DIV', 'MOD')]
FR = A.FRAME

@torch.no_grad()
def run(model, batch_idx, device):
    from transformers import DynamicCache
    prompts = [A.build_prompt(progs[i]) for i in batch_idx]
    ids = torch.tensor(prompts, device=device)
    cache = DynamicCache(); L0 = len(prompts[0])
    caps = {}  # forward index -> [layers+1, B, 896] (decode rows only)
    emitted = [[] for _ in batch_idx]
    for f in range(5 * FR + 1):
        o = model(input_ids=ids, past_key_values=cache, use_cache=True, output_hidden_states=True)
        if 2 * FR <= f <= 4 * FR + 1:
            caps[f] = torch.stack([h[:, -1] for h in o.hidden_states]).float().cpu().numpy()
        ids = o.logits[:, -1].argmax(-1, keepdim=True)
        for s, t in zip(emitted, ids[:, 0].tolist()): s.append(t)
    return caps, emitted, L0

vm = EP.build(device=None, version=version)
res = {}
torch.set_num_threads(8)
for tag, device, bidx in (('gpu_b16', dev, list(range(16))), ('gpu_b1', dev, [4]), ('cpu_b1', 'cpu', [4])):
    if device.startswith('cuda'):
        while torch.cuda.mem_get_info(torch.device(device))[0] < 5 * 2**30: time.sleep(30)
    vm.model.to(device)
    t = time.time(); caps, em, L0 = run(vm.model, bidx, device)
    m = bidx.index(4)
    res[tag] = np.stack([caps[f][:, m] for f in sorted(caps)])  # [F, L+1, 896]
    trace = A.ref_steps(progs[4])
    import c4_min.validate_normanchor_base as G; G.A = A
    exp = sum((G.frame_tokens(s) for s in trace), []) + [A.T_HALT]
    bad = next((i for i, (x, y) in enumerate(zip(em[m], exp)) if x != y), None)
    print(tag, names[4], 'first bad', bad, round(time.time() - t, 1), flush=True)
vm.model.to('cpu')
np.savez_compressed(out, **res, forwards=np.array(sorted(caps)), prompt=np.array([L0]),
                    div_layout=json.dumps(vm.div_layout), div_flags=json.dumps(vm.div_flags))
