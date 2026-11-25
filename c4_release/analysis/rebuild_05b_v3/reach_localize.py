"""Localise the prompt-reach failure: teacher-forced capture of the residual stream after every
attention and FFN sublayer at the 8 rows of the IMM entry (instruction N+1) of the probe program,
for two N (same relative layout, entry at different absolute positions).  Prints, per sublayer,
the channels whose value differs by more than --tol between the two runs (positional channels
included; read the band names).
  LLMVM_05B_NPZ=... python analysis/rebuild_05b_v3/reach_localize.py 1500 1550
"""
import sys, os, json
sys.path.insert(0, '.'); sys.path.insert(0, 'analysis/kv_evict_05b'); sys.path.insert(0, 'analysis/proof_05b_memread')
import numpy as np, torch, torch.nn.functional as F
from c4_min import fast_qwen05b as FQ
import capture as C
torch.set_num_threads(int(os.environ.get('THREADS', '2')))
A, V = FQ.load_A(); isa = V.isa
vm = FQ.LeanVM()
HD, NKV, GROUP = FQ.HD, FQ.NKV, FQ.GROUP

def prog(N):
    code = [isa.Instr(isa.JMP, N+1)] + [isa.Instr(isa.NOP, 0)]*N + [isa.Instr(isa.IMM, 0x12345678), isa.Instr(isa.PSH, 0), isa.Instr(isa.IMM, 59), isa.Instr(isa.HALT, 0)]
    return FQ.draft(A, V, code, 50)

@torch.no_grad()
def run(ids, rows, chunk=1024):
    T = len(ids); NL = len(vm.layers)
    Kc = [[torch.zeros(T, HD) for _ in range(NKV)] for _ in range(NL)]
    Vc = [[torch.zeros(T, HD) for _ in range(NKV)] for _ in range(NL)]
    rec = {}
    for s0 in range(0, T, chunk):
        s1 = min(T, s0+chunk); S = s1-s0
        x = vm.embed([ids[s0:s1]])
        cos, sin = C.rope_tables(torch.arange(s0, s1), vm.inv_freq)
        sel = [r - s0 for r in rows if s0 <= r < s1]
        for L, ly in enumerate(vm.layers):
            h = vm.rms(x, ly['ln1']); nh, nq = len(ly['heads']), ly['nq']
            qkv = ly['qkv'](h)
            kpre = qkv[:, nq:nq+NKV*HD].reshape(S, NKV, HD); v = qkv[:, nq+NKV*HD:].reshape(S, NKV, HD)
            k = C.rope(kpre.transpose(0, 1), cos, sin)
            for g in range(NKV):
                Kc[L][g][s0:s1] = k[g]; Vc[L][g][s0:s1] = v[:, g]
            if nh:
                q = C.rope(qkv[:, :nq].reshape(S, nh, HD).transpose(0, 1), cos, sin)
                a = torch.zeros(S, nh, HD); mask = torch.ones(S, s1, dtype=torch.bool).tril(s0)
                for hi, hh in enumerate(ly['heads'].tolist()):
                    g = hh // GROUP
                    sc = (q[hi] @ Kc[L][g][:s1].t()) * (HD ** -0.5)
                    w = torch.softmax(sc.masked_fill(~mask, float('-inf')), dim=-1)
                    a[:, hi] = w @ Vc[L][g][:s1]
                    if sel:
                        for r in sel:
                            top = torch.topk(w[r], 3)
                            rec.setdefault(('attn_top', L, hh), {})[r+s0] = [(int(i), round(float(p), 4)) for p, i in zip(top.values, top.indices)]
                x = x + ly['o'](a.reshape(S, nh*HD))
            if sel: rec[('attn', L)] = {r+s0: x[r].numpy().copy() for r in sel}
            h = vm.rms(x, ly['ln2']); gu = ly['gu'](h)
            x = x + ly['down'](F.silu(gu[:, :ly['nu']]) * gu[:, ly['nu']:])
            if sel: rec[('ffn', L)] = {r+s0: x[r].numpy().copy() for r in sel}
    return rec

from memread_lib import W
names = W(os.path.expanduser('~/c4_runs/v3_memhead/memread_weights_v3')).colnames()
Ns = [int(a) for a in sys.argv[1:3]]; tol = float(os.environ.get('TOL', '1e-3'))
R = []
for N in Ns:
    ep, ee, er = prog(N)
    if os.environ.get('ROWS') == 'seed':      # the seed frame (last 36 prompt tokens) + frame 1
        base = len(ep) + 35                    # generated frame 2 (executes the far-fetched IMM)
        rows = list(range(base, base + 35)); ids = (ep + ee)[:base + 35]
    else:
        base = 1 + 8*(N+1)
        rows = list(range(base, base+8)); ids = ep[:base+8]
    R.append((base, run(ids, rows)))
(b0, r0), (b1, r1) = R
for L in range(len(vm.layers)):
    for kind in ('attn', 'ffn'):
        k = (kind, L)
        if k not in r0: continue
        for j in range(len(r0[k])):
            x0, x1 = r0[k][b0+j], r1[k][b1+j]
            d = np.abs(x0-x1); idx = np.nonzero(d > tol*(1+np.abs(x0)))[0]
            if len(idx):
                print(f'L{L} {kind} row+{j}:', [(names.get(int(i), i), round(float(x0[i]), 4), round(float(x1[i]), 4)) for i in idx[:12]], flush=True)
tops = {k: v for k, v in r1.items() if k[0] == 'attn_top'}
json.dump({f'{k[1]}.{k[2]}': {str(r-b1): v for r, v in d.items()} for k, d in tops.items()}, open(os.path.expanduser(f'~/c4_runs/v3_memhead/reach/attn_top_{os.environ.get('ROWS','entry')}_{Ns[1]}.json'), 'w'))
json.dump({f'{k[1]}.{k[2]}': {str(r-b0): v for r, v in d.items()} for k, d in r0.items() if k[0] == 'attn_top'}, open(os.path.expanduser(f'~/c4_runs/v3_memhead/reach/attn_top_{os.environ.get('ROWS','entry')}_{Ns[0]}.json'), 'w'))
