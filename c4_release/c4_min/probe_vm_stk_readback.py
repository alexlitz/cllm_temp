import sys, json, torch
sys.path.insert(0,'.')
torch.backends.cuda.matmul.allow_tf32=False
which=sys.argv[1]
if which=='endpark':
    from c4_min import autonomous_qwen05b_divmod_endpark as M
    from c4_min import validate_divmod_integrated as VD
    vm=M.build(device='cuda:0')
else:
    from c4_min import validate_divmod_integrated as VD
    vm=VD.A.build(device='cuda:0')
from c4_min import validate_normanchor_base as G
G.A=VD.A
P=VD.A.isa.assemble
vals=[0x05000000,0x0D000000,0x15255acf,0xe5fb8ef8,0x04000000,0x06000000,0x12345678,0x0C000000]
entries=[]
for a in vals:
    entries.append((f'pshonly:{a:#x}',(P([('IMM',a),('PSH',0),('IMM',1),('NOP',0),('HALT',0)]),{})))
res,_=VD.run_batch(vm,entries)
for k,r in res.items():
    print(which,k,'OK' if r['ok'] else f"FAIL step{r['first_bad']['step']} off{r['first_bad']['offset']} got{r['first_bad']['got_token']} exp{r['first_bad']['expected_token']}")
