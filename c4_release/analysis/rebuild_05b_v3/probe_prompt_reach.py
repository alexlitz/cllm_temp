"""Prompt-reach probe (from feat/05b-emulation 4ed462d5, c4_min/emulation05b/probe_prompt_reach.py):
JMP N+1; NOP x N; IMM 0x12345678; PSH; IMM 59; HALT.  The fetch of IMM sits at prompt row ~8(N+2)
tokens, the query a few hundred tokens away.  Every emitted token vs the reference (CPU lean runner).
  LLMVM_05B_NPZ=... python analysis/rebuild_05b_v3/probe_prompt_reach.py cpu 1500 1550 3500
"""
import sys, json
sys.path.insert(0, '.')
from c4_min import fast_qwen05b as FQ
import torch
A, V = FQ.load_A(); isa = V.isa
torch.set_num_threads(int(__import__('os').environ.get('THREADS', '2')))
dev = sys.argv[1]
vm = FQ.LeanVM(device=dev)
print('weights', vm.info['state_dict_sha256'][:8], flush=True)
for N in [int(x) for x in sys.argv[2:]]:
    code = [isa.Instr(isa.JMP, N+1)] + [isa.Instr(isa.NOP, 0)]*N + [isa.Instr(isa.IMM, 0x12345678), isa.Instr(isa.PSH, 0), isa.Instr(isa.IMM, 59), isa.Instr(isa.HALT, 0)]
    ep, ee, er = FQ.draft(A, V, code, 50)
    vm.reset(1, cap=len(ep)+400); nxt = None
    for i in range(0, len(ep), 512): nxt = vm.forward([ep[i:i+512]])[0]
    out = [nxt]
    while len(out) < len(ee): out.append(vm.forward([[out[-1]]])[0])
    d = FQ.first_diff(out, ee)
    print(json.dumps(dict(N=N, prompt=len(ep), tokens=len(ee), first_diff=d,
                          where=None if d is None else (d//35, d % 35, out[d]-100000, ee[d]-100000))), flush=True)
