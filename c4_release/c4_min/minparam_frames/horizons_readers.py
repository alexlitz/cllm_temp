import sys
sys.path[:0]=['.','../hf_release/c4-vm-minflop','tests']
from c4_min.minparam_frames import horizons as H
from c4_min.minparam_frames.core import Head
from c4_min.minparam_frames.proofs.check_unbounded import reads
spec,_=H.get(sys.argv[1])
tgt=set(sys.argv[2:])
for si,L in enumerate(spec.sub):
    for c in L:
        r=reads(c)&tgt
        if r:
            if isinstance(c,Head):
                inq={l for d in c.q for l,_ in d[0]}; ink={l for d in c.k for l,_ in d[0]}; inv={l for d in c.v for l,_ in d}
                print(si,'HEAD',c.name,c.role,'q',sorted(inq&tgt),'k',sorted(ink&tgt),'v',sorted(inv&tgt),'flag_dim',c.flag_dim)
            else: print(si,type(c).__name__,c.name,getattr(c,'role',None),sorted(r))
