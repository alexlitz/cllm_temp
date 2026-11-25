"""MEASURED: one stock HF forward over a prompt whose input section has all N_MAX = 1,024 rows
(mixed kinds), reading the residual at the L10 input (after the address phases, MBYTE and
G_MEME are written, before compensation) on every input row: ADRB vs the exact address phases,
G_MEME, MBYTE vs the row's byte, and that no frame-row selector (MSEL, ROLE) or MNP sink flag
(G_MNPE) is set on any input row.  CPU, dense model from the sparse export."""
import os, sys, json, math, random
os.environ.setdefault('PYTHONHASHSEED', '0'); os.environ.setdefault('HF_HUB_OFFLINE', '1')
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(os.path.dirname(ROOT), 'hf_release/llmvm-qwen2.5-0.5b'))
import torch; torch.set_num_threads(4)
from llmvm_qwen05b import sparse_io
from c4_min import autonomous_qwen05b_io as IO, isa
EP = IO.EP; B = EP.Bands()
mode = sys.argv[1] if len(sys.argv) > 1 else 'neural'
model = sparse_io.load_sparse(os.path.expanduser(f'~/c4_runs/io05b/llmvm_qwen05b_io_{mode}.sparse.npz'))
rng = random.Random(5)
inp, want = [], []
for i in range(IO.N_MAX):
    r = rng.random()
    if i == IO.N_MAX - 1:
        t, base, v = IO.T_IEOF, IO.FLAG_BASE, 2
    elif r < 0.45:
        v = rng.randrange(256); t, base = IO.T_IB(v), IO.IN_BASE
    elif r < 0.9:
        v = rng.randrange(256); t, base = IO.T_IS(v), IO.STDIN_BASE
    else:
        t, base, v = IO.T_IE, IO.FLAG_BASE, 1
    inp.append(t); want.append((base + i, v))
code = isa.assemble([("IMM", 1), ("HALT", 0)])
prompt = IO.build_prompt_io(code, inp)
start = prompt.index(inp[0])
cap = {}
h = model.model.layers[10].register_forward_pre_hook(lambda m, a: cap.__setitem__('x', a[0].detach()))
with torch.no_grad():
    model(input_ids=torch.tensor([prompt]))
h.remove()
x = cap['x'][0]
worst = dict(adrb=0.0, gmeme=0.0, mbyte=0.0, msel=0.0, role=0.0, gmnpe=0.0)
for i, (addr, v) in enumerate(want):
    r = x[start + i].double()
    for n in range(8):
        ang = 2 * math.pi * ((addr >> (4 * n)) & 15) / 16
        worst['adrb'] = max(worst['adrb'], abs(float(r[B.ADRB[0] + 2 * n]) - math.cos(ang)),
                            abs(float(r[B.ADRB[0] + 2 * n + 1]) - math.sin(ang)))
    worst['gmeme'] = max(worst['gmeme'], abs(float(r[B.G_MEME[0]]) - 1))
    for j in range(8):
        worst['mbyte'] = max(worst['mbyte'], abs(float(r[B.MBYTE[0] + j]) - (1.5 if (v >> j) & 1 else -1.5)))
    worst['msel'] = max(worst['msel'], float(r[B.MSEL[0]:B.MSEL[0] + 35].abs().max()))
    worst['role'] = max(worst['role'], float(r[B.ROLE[0]:B.ROLE[0] + 7].abs().max()))
    worst['gmnpe'] = max(worst['gmnpe'], abs(float(r[B.G_MNPE[0]])))
out = dict(mode=mode, rows=len(want), prompt_tokens=len(prompt), worst=worst)
print(json.dumps(out))
json.dump(out, open(os.path.expanduser(f'~/c4_runs/io05b/probe_input_rows_{mode}.json'), 'w'), indent=1)
