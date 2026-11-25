import sys; sys.path.insert(0,'.')
from c4_min.emulation05b import run_isa_emulation as R
from c4_min import fast_qwen05b as FQ
A,V=FQ.load_A(); isa=V.isa
import torch; torch.set_num_threads(4)
dev=sys.argv[1]
if dev.startswith('cuda'): R.install_rowblock(FQ,140)
vm=FQ.LeanVM(device=dev, linear='dense' if dev.startswith('cuda') else 'csr'); vm.softmax_lastdim=(len(sys.argv)>0 and dev!="cpu")
for N in [int(x) for x in sys.argv[2:]]:
    code=[isa.Instr(isa.JMP,N+1)]+[isa.Instr(isa.NOP,0)]*N+[isa.Instr(isa.IMM,0x12345678),isa.Instr(isa.PSH,0),isa.Instr(isa.IMM,59),isa.Instr(isa.HALT,0)]
    ep,ee,er=FQ.draft(A,V,code,50)
    vm.reset(1,cap=len(ep)+400); nxt=None
    for i in range(0,len(ep),512): nxt=vm.forward([ep[i:i+512]])[0]
    out=[nxt]
    while len(out)<len(ee): out.append(vm.forward([[out[-1]]])[0])
    d=FQ.first_diff(out,ee); print(N, 'prompt',len(ep), 'first_diff', d, None if d is None else (d//35, d%35, out[d]-100000, ee[d]-100000), flush=True)
