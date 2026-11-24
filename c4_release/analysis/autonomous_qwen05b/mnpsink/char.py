import os,sys,json,time,math,random
os.environ.update(OMP_NUM_THREADS='4',USE_TF='0',HF_HUB_OFFLINE='1')
sys.path.insert(0,'/home/alexlitz/Documents/misc/c4_release/.claude/worktrees/fix-05b-step2-stk/c4_release')
import torch; torch.set_num_threads(4)
import importlib
modname=sys.argv[1]  # build module
outp=sys.argv[2]
EP=importlib.import_module('c4_min.'+modname)
from c4_min import validate_normanchor_base as G
A=EP._DIVMOD; G.A=A
vm=EP.build(device='cpu'); B=vm.B; model=vm.model
P=A.isa.assemble
caps={}
def hook(L):
    def f(mod,args,kwargs,out): caps[L]=kwargs['hidden_states'].detach()
    return f
for L in (3,4,5,22): model.model.layers[L].self_attn.register_forward_hook(hook(L),with_kwargs=True)
rng=random.Random(7)
rows=[]
cases=[]
for hb in range(256):
    for rep in range(2):
        a=(hb<<24)|rng.getrandbits(24); b=rng.getrandbits(32)
        cases.append((a,b,'DIV' if rep==0 else 'MOD'))
psh=B.OPB[0]+A.isa.PSH
@torch.no_grad()
def go(batch):
    seqs=[];meta=[]
    for a,b,op in batch:
        code=P([('IMM',a),('PSH',0),('IMM',b),(op,0),('HALT',0)])
        tr=A.ref_steps(code); pr=A.build_prompt(code)
        exp=sum((G.frame_tokens(s) for s in tr),[])+[A.T_HALT]
        seqs.append(pr+exp[:-1]); meta.append((len(pr),exp))
    assert len({len(s) for s in seqs})==1
    out=model(input_ids=torch.tensor(seqs)).logits
    for k,(a,b,op) in enumerate(batch):
        plen,exp=meta[k]
        pred=out[k,plen-1:].argmax(-1).tolist()
        bad=next((i for i,(x,y) in enumerate(zip(pred,exp)) if x!=y),None)
        s=plen-2
        rows.append(dict(a=a,b=b,op=op,ok=bad is None,first_bad=None if bad is None else divmod(bad,35),
            got=None if bad is None else pred[bad]-100000,want=None if bad is None else exp[bad]-100000,
            psh_w=round(float(caps[3][k,s,psh]),4),lst=round(float(caps[4][k,s,B.LST[0]]),5),
            g_mnpe=round(float(caps[5][k,s,B.G_MNPE[0]]),5),g_mnpe22=round(float(caps[22][k,s,B.G_MNPE[0]]),5)))
t=time.time()
for i in range(0,len(cases),32): go(cases[i:i+32])
print('secs',time.time()-t)
json.dump(rows,open(outp,'w'))
fails=sorted({r['a']>>24 for r in rows if not r['ok']})
print('n',len(rows),'fail',sum(not r['ok'] for r in rows),'top bytes',[hex(x) for x in fails])
