import os,sys,json,time,math
os.environ.update(OMP_NUM_THREADS='4',USE_TF='0',HF_HUB_OFFLINE='1')
sys.path.insert(0,'/home/alexlitz/Documents/misc/c4_release/.claude/worktrees/fix-05b-step2-stk/c4_release')
import torch; torch.set_num_threads(4)
from c4_min import autonomous_qwen05b_divmod_endpark as EP
from c4_min import validate_normanchor_base as G
A=EP._DIVMOD; G.A=A
vm=EP.build(device='cpu'); B=vm.B; model=vm.model
P=A.isa.assemble
def seq_for(a,b,upto_step=2,upto_off=20):
    code=P([('IMM',a),('PSH',0),('IMM',b),('DIV',0),('HALT',0)])
    tr=A.ref_steps(code)
    toks=A.build_prompt(code)
    plen=len(toks)
    exp=sum((G.frame_tokens(s) for s in tr),[])
    toks=toks+exp[:upto_step*35+upto_off+1]
    return toks,plen,tr
caps={}
def mk(L):
    def hook(mod,args,kwargs,out):
        caps[L]=(kwargs['hidden_states'].detach().clone(),[t.detach().clone() for t in kwargs['position_embeddings']])
    return hook
for L in range(24): model.model.layers[L].self_attn.register_forward_hook(mk(L),with_kwargs=True)
res={}
def layer_in(L): return caps[L][0][0]
@torch.no_grad()
def run(a,b):
    toks,plen,tr=seq_for(a,b)
    out=model(input_ids=torch.tensor([toks]))
    q=len(toks)-1
    pred=out.logits[0,q].topk(3)
    return toks,plen,tr,q,pred
def rope(x,cos,sin):
    h=x.shape[-1]//2
    rot=torch.cat([-x[...,h:],x[...,:h]],-1)
    return x*cos+rot*sin
def scores(L,head,q):
    x=caps[L][0][0]; cos,sin=caps[L][1]; cos=cos[0];sin=sin[0]
    att=model.model.layers[L].self_attn
    Q=(x@att.q_proj.weight.T+att.q_proj.bias)[:,head*64:(head+1)*64]
    g=head//7
    K=(x@att.k_proj.weight.T+att.k_proj.bias)[:,g*64:(g+1)*64]
    Qr=rope(Q,cos,sin); Kr=rope(K,cos,sin)
    s=(Kr[:q+1]@Qr[q])/8.0
    return s,Q,K,Qr,Kr
for a in [int(x,0) for x in sys.argv[1:]]:
    toks,plen,tr,q,pred=run(a,3)
    print('=== a',hex(a),'pred',[(int(i)-100000,round(float(v),1)) for v,i in zip(pred.values,pred.indices)])
    s,Q,K,Qr,Kr=scores(22,7,q)
    top=s.topk(8)
    for v,i in zip(top.values,top.indices):
        i=int(i); rel=i-plen; st,off=divmod(rel,35)
        print(f'  key pos {i} step {st} off {off} tok {toks[i]-100000} score {float(v):.1f}')
    # per-lane contribution for top keys
    def lanes(i):
        prod=Qr[q]*Kr[i]
        pairs={}
        for p in range(32): pairs[p]=float(prod[p]+prod[p+32])/8
        return {p:round(v,1) for p,v in pairs.items() if abs(v)>0.5}
    for i in [int(x) for x in top.indices[:4]]:
        print('   lanes',i-plen,lanes(i))
    x=caps[22][0][0]
    for i in [plen+35+30+k for k in range(4)]+[plen+33, plen-2]:
        r=x[i]
        print('   row',i-plen,'G_MEME',round(float(r[B.G_MEME[0]]),2),'G_MNPE',round(float(r[B.G_MNPE[0]]),2),
              'ADRB',[round(float(v),2) for v in r[B.ADRB[0]:B.ADRB[0]+16]],'MBYTE',[round(float(v),1) for v in r[B.MBYTE[0]:B.MBYTE[0]+8]])
    r=x[q]; print('  query MQB',[round(float(v),2) for v in r[B.MQB[0]:B.MQB[0]+16]],'LMQ',float(r[B.LMQ[0]]))
