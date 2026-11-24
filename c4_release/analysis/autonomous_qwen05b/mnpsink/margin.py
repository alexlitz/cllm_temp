# Teacher-forced: G_MNPE / NMNP / G_MEME values on every frame row 30..33, canonical vs fixed.
import os,sys,json
os.environ.update(OMP_NUM_THREADS='4',USE_TF='0',HF_HUB_OFFLINE='1')
sys.path.insert(0,'/home/alexlitz/Documents/misc/c4_release/.claude/worktrees/fix-05b-step2-stk/c4_release')
import torch; torch.set_num_threads(4)
from c4_min import autonomous_qwen05b_divmod_endpark_mnpsink as FX
from c4_min import validate_normanchor_base as G
A=FX._DIVMOD; G.A=A
P=A.isa.assemble
progs={'div_0x05':P([('IMM',0x05123456),('PSH',0),('IMM',3),('DIV',0),('HALT',0)]),
 'jsr_first':P([('JSR',2),('HALT',0),('ENT',1),('IMM',0x0d000007),('PSH',0),('IMM',9),('SI',0),('IMM',0x0d000007),('LI',0),('LEV',0)]),
 'psh_si':P([('IMM',0x1d00aa55),('PSH',0),('IMM',0x2000),('PSH',0),('IMM',77),('SI',0),('IMM',0x2000),('LI',0),('HALT',0)])}
out={}
for fix in (False,True):
    vm=FX.build(mnp_sink_fix=fix); B=vm.B; model=vm.model
    cap={}
    model.model.layers[22].self_attn.register_forward_hook(lambda m,a,k,o: cap.__setitem__('x',k['hidden_states'].detach()),with_kwargs=True)
    nm=B.D-1 if fix else None
    for name,code in progs.items():
        tr=A.ref_steps(code); pr=A.build_prompt(code)
        exp=sum((G.frame_tokens(s) for s in tr),[])+[A.T_HALT]
        with torch.no_grad(): lg=model(input_ids=torch.tensor([pr+exp[:-1]])).logits[0]
        pred=lg[len(pr)-1:].argmax(-1).tolist()
        x=cap['x'][0]; plen=len(pr)
        rows=[]
        for s in range(-1,len(tr)):
            base=plen-35+35*(s+1) if s>=0 else plen-35
            base=plen+35*s
            for o in range(30,34):
                r=x[base+o]
                rows.append(dict(step=s,off=o,g_mnpe=float(r[B.G_MNPE[0]]),g_meme=float(r[B.G_MEME[0]]),
                                 nmnp=None if nm is None else float(r[nm])))
        ok=pred==exp
        out[f'{name}:{"fixed" if fix else "canonical"}']=dict(exact=ok,rows=rows)
        print(name,'fixed' if fix else 'canon','exact',ok)
        for rr in rows:
            if rr['off']==33 or abs(rr['g_meme'])>1e-3: print('  ',rr)
    del vm,model
json.dump(out,open('/tmp/stk2/margin.json','w'),indent=1)
