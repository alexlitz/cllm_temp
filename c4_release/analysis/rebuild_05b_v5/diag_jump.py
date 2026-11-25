"""Teacher-forced comparison of per-head attention between jump=0 and jump=J at a given token."""
import os, sys, json, numpy as np
os.environ.setdefault('PYTHONHASHSEED','0')
import torch
from c4_min import fast_qwen05b as FQ, unbounded_qwen05b as UB, run_v2_program_gate as G, validate_autonomous_longrun as LRV
spec, J, bad = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
npz = sys.argv[4]
torch.set_num_threads(2)
A, V = FQ.load_A()
vm = FQ.LeanVM(npz=npz)
code = G.program(spec, A, V)
trace = A.ref_steps(code, max_steps=20000); halted = bool(trace and trace[-1]['halt'])
from c4_min import autonomous_qwen05b_v5_fixes as FX5
prompt, exp = FX5.build_prompt(A, code), LRV.expected_tokens(A, trace, halted)
def run(jump):
    b = UB.BoundedVM(vm, A, evict=True, jump=jump)
    b.reset(prompt, code)
    if jump:
        b.forward(prompt[:b.seed0]); b.evict(late=True); b.forward(prompt[b.seed0:])
    else:
        b.forward(prompt)
    # teacher-forced: feed expected tokens up to (excluding) the row predicting token `bad`
    for i in range(bad):
        t = len(b.tokens)
        if i == bad - 1:
            b.record = []
        out = b.forward([exp[i]])
        g = t - b.P
        if g >= 0 and g % 35 == 34:
            b.frames_done += 1; b._account_frame(b.frames_done); b.evict()
    return b, out
b0, o0 = run(0); bj, oj = run(J)
print('pred', o0, oj, 'want', exp[bad])
for (L, g, mem, r0, w0), (_, _, _, rj, wj) in zip(b0.record, bj.record):
    for i, h in enumerate(mem):
        a0 = dict(zip(r0.tolist(), w0[i, -1].tolist())); aj = dict(zip(rj.tolist(), wj[i, -1].tolist()))
        keys = set(a0) | set(aj)
        diff = max(abs(a0.get(k, 0) - aj.get(k, 0)) for k in keys)
        if diff > 1e-3:
            top0 = sorted(a0.items(), key=lambda kv: -kv[1])[:3]; topj = sorted(aj.items(), key=lambda kv: -kv[1])[:3]
            print(f'L{L} g{g} head#{h} diff {diff:.3g}  jump0 {[(k, round(v,4)) for k,v in top0]}  jumpJ {[(k, round(v,4)) for k,v in topj]}')
