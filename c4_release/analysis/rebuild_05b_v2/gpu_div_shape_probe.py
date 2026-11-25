"""GPU-only DIV/MOD misses: do they depend on the batch shape?  Runs the 9 programs that miss
on GPU in the failing-pair battery under several batch compositions (genuine AR, run_batch)."""
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
torch.backends.cuda.matmul.allow_tf32 = False
from c4_min import autonomous_qwen05b_divmod_endpark as EP
from c4_min import validate_divmod_integrated as VD
from c4_min import validate_normanchor_base as G
A = VD.A; G.A = A
dev = sys.argv[1] if len(sys.argv) > 1 else 'cuda:1'
version = int(sys.argv[2]) if len(sys.argv) > 2 else 2
if dev.startswith('cuda'):
    while torch.cuda.mem_get_info(torch.device(dev))[0] < 5 * 2**30: time.sleep(30)
vm = EP.build(device=dev, version=version)
P = A.isa.assemble
pairs = json.load(open(os.path.expanduser('~/c4_runs/rebuild_05b_v2/gates/failing_pairs.json')))
def ent(op, a, b):
    want = 0 if b == 0 else (a // b if op == 'DIV' else a % b)
    return (f'{op}:{a:#x}:{b:#x}', (P([('IMM', a), ('PSH', 0), ('IMM', b), (op, 0), ('HALT', 0)]), {3: want}))
last = [ent(op, a, b) for a, b in pairs[224:232] for op in ('DIV', 'MOD')]
first = [ent(op, a, b) for a, b in pairs[0:24] for op in ('DIV', 'MOD')]
def run(entries):
    res, _ = VD.run_batch(vm, entries)
    return sorted(n for n, r in res.items() if not r['ok'])
out = {}
out['batch16_as_battery'] = run(last)
out['batch64_last16_plus48'] = sorted(set(run(last + first)) & {n for n, _ in last})
out['batch16_reversed'] = run(last[::-1])
out['batch1_each'] = [n for e in last for n in run([e])]
for bs in (2, 4, 8, 12, 15, 17, 24, 32):
    pad = (last * 4)[:bs] if bs <= 64 else last
    out[f'batch{bs}'] = run(pad)
print(json.dumps(dict(device=dev, version=version, **out), indent=1))
