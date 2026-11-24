"""fp64 shiftmix on CPU vs CUDA lanes: the first step whose lane state is not canonical/equal
(found: XOR on CUDA returns 2365759.9999999995 at step 4958; CPU exact).  The graph row
of this script is NOT meaningful (capture warm-up steps run before .run())."""
import sys, torch, numpy as np
W='/home/alexlitz/Documents/misc/c4_release/.claude/worktrees/speculation-all/c4_release/analysis/'
sys.path.insert(0,W+'speculation_all'); sys.path.insert(0,W+'specdecode')
import tier2_core as T, run_tier2 as RT
api=RT.pkg('fp64')
src=dict(RT.LONG)['shiftmix']
instrs,code,mem=RT.compile_prog('fp64',src)
for dev, mode in (('cpu','eager'),('cuda:0','eager'),('cuda:0','graph')):
    K=6000
    dr=T.machine_draft(code,mem,K=K,sp0=api.STACK_TOP,max_steps=K)
    ad=RT.adapter_for('fp64',instrs,2,K,64,dev)
    regs=np.array([[0,0,api.STACK_TOP,api.STACK_TOP]]*2,dtype=np.float64)
    ba=np.full((2,64),-2.0); bv=np.zeros((2,64))
    for i,(k,v) in enumerate(mem.items()): ba[:,i]=k; bv[:,i]=v
    ad.seed_np(regs,ba,bv)
    out=T.Tier2Lanes(ad, mode=mode).run()
    vals,ok=ad.regs_int(out)
    want=torch.from_numpy(dr.states).to(out.device)
    c1=(vals[:, :, 0]==want).all(dim=1)
    bad=torch.nonzero(~(ok[:,0]&c1)).flatten()
    print(dev, mode, 'first bad step', bad[:3].tolist())
    if len(bad):
        t=int(bad[0]); pc=int(dr.states[t-1][0])
        print(' raw', out[t,:,0].tolist(), 'draft', dr.states[t].tolist(), 'prev', dr.states[t-1].tolist(), 'op', code[pc])
