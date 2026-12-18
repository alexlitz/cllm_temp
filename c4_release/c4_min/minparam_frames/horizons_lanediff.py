import sys
sys.path[:0]=['.','../hf_release/c4-vm-minflop','tests']
import numpy as np
from c4_min.minparam_frames import horizons as H, codec as C
from c4_min.minparam_frames.core import Runner
b=sys.argv[1]; S=int(eval(sys.argv[2])); G=int(eval(sys.argv[3]))
spec,comp=H.get(b); kw=H.BUILDS[b][1]
code=H.programs()['loop']
ref,exp,prompt=H._reference(code,kw.get('signed_divmod',False),kw.get('fetch24',False))
names={i:n for n,i in spec.lanes.items()}
def go(s,g):
    run=Runner(comp,mode='fast',step_lane='ROLE_END_0',evict=True,start_pos=s)
    xs=[]; si=prompt.index(C.L_SEED)
    for i,t in enumerate(prompt+exp[:-1]):
        if i==si and g: run.start+=g
        run.feed(t); xs.append(run.last_x.copy())
    return np.array(xs)
a=go(0,0); c=go(S,G)
d=np.nonzero((a!=c).any(0))[0]
print(b,S,G,len(d), sorted(names[i] for i in d))
