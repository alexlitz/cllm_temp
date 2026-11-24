import os,sys,json
os.environ.update(OMP_NUM_THREADS='4',USE_TF='0',HF_HUB_OFFLINE='1')
sys.path.insert(0,'/home/alexlitz/Documents/misc/c4_release/.claude/worktrees/fix-05b-step2-stk/c4_release')
import torch; torch.set_num_threads(4)
import importlib
M=importlib.import_module('c4_min.'+sys.argv[1])
from c4_min import validate_normanchor_base as G
A=M._DIVMOD; G.A=A; P=A.isa.assemble
vm=M.build(); model=vm.model
cases=[('DIV',0x2d00b630,0xf04d),('MOD',0x2d00b630,0xf04d),('DIV',0x5793ba2,0x18),('MOD',0x5793ba2,0x18),('DIV',0xd8b7817,3),('MOD',0xd8b7817,3),('MOD',0x54a4db8,0x3f5f22e8),('MOD',0x53d5cac,0x76434d),('MOD',0x1d1dfa83,0x74ca7)]
cases+= [(op,(a&0x00ffffff)|0x2c000000,b) for op,a,b in cases]
for op,a,b in cases:
    code=P([('IMM',a),('PSH',0),('IMM',b),(op,0),('HALT',0)])
    tr=A.ref_steps(code); pr=A.build_prompt(code)
    exp=sum((G.frame_tokens(s) for s in tr),[])+[A.T_HALT]
    with torch.no_grad(): lg=model(input_ids=torch.tensor([pr+exp[:-1]])).logits[0]
    pred=lg[len(pr)-1:].argmax(-1).tolist()
    pos=len(pr)-1+3*35+6; top=lg[pos].topk(2); gap=float(top.values[0]-top.values[1])
    print(op,hex(a),hex(b),'gap',gap,'top',[int(i)-100000 for i in top.indices],'want',exp[3*35+6]-100000)
