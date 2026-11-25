"""Teacher-forced per-head attention diff between two weight files at the same geometry."""
import os, sys
os.environ.setdefault('PYTHONHASHSEED', '0')
import torch
from c4_min import fast_qwen05b as FQ, unbounded_qwen05b as UB, run_v2_program_gate as G, validate_autonomous_longrun as LRV
from c4_min import autonomous_qwen05b_v5_fixes as FX5
spec, J, bad, npz_a, npz_b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
torch.set_num_threads(2)
A, V = FQ.load_A()
code = G.program(spec, A, V)
trace = A.ref_steps(code, max_steps=20000); halted = bool(trace and trace[-1]['halt'])
prompt, exp = FX5.build_prompt(A, code), LRV.expected_tokens(A, trace, halted)
def run(npz):
    b = UB.BoundedVM(FQ.LeanVM(npz=npz), A, evict=True, jump=J)
    b.reset(prompt, code)
    ys = b._prefill(prompt) if bad == 0 else None
    if bad > 0:
        b._prefill(prompt)
        i = 0
        while i < bad:
            t = len(b.tokens); g = t - b.P
            k = min(35 - g % 35, bad - i)
            if i + k == bad:
                b.record = []
            ys = b.forward(exp[i:i + k], all_positions=True)
            i += k
            for r in range(t, t + k):
                b._after_row(r, 0)
        ys = ys[-1]
    return b, ys
ba, oa = run(npz_a); bb, ob = run(npz_b)
print('pred', oa, ob, 'want', exp[bad])
for (L, g, mem, r0, w0), (_, _, _, rj, wj) in zip(ba.record, bb.record):
    for i, h in enumerate(mem):
        a0 = dict(zip(r0.tolist(), w0[i, -1].tolist())); aj = dict(zip(rj.tolist(), wj[i, -1].tolist()))
        diff = max(abs(a0.get(k, 0) - aj.get(k, 0)) for k in set(a0) | set(aj))
        if diff > 1e-3:
            t0 = sorted(a0.items(), key=lambda kv: -kv[1])[:3]; tj = sorted(aj.items(), key=lambda kv: -kv[1])[:3]
            print(f'L{L} g{g} head#{h} diff {diff:.3g}  A {[(k, round(v,4)) for k,v in t0]}  B {[(k, round(v,4)) for k,v in tj]}')
