import hashlib,json,os,resource,sys,time
from pathlib import Path
ROOT=Path('/home/alexlitz/Documents/misc/c4_release/.claude/worktrees/codex-si-forwarding')
sys.path.insert(0,str(ROOT/'c4_release'))
import torch
from c4_min import autonomous_qwen05b as A
from c4_min import autonomous_qwen05b_normanchor as F
start=time.monotonic();torch.set_num_threads(2)
direct=A.build(device='cpu');frozen=F.build(device='cpu')
state1=direct.model.state_dict();state2=frozen.model.state_dict()
assert state1.keys()==state2.keys()
checked=0;different=[]
for key,left in state1.items():
 right=state2[key]
 checked+=left.numel()
 if not torch.equal(left,right):different.append(key)
 assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss < 8*1024*1024
paths=[A.__file__,F.__file__,F._SOURCE,__file__]
report=dict(scope='CPU parameter equality, not model execution. Frozen wrapper at e7269850, with no SI routing change.',
 exact=not different,different_tensors=different,tensors=len(state1),state_dict_elements_checked=checked,
 parameters=sum(p.numel() for p in direct.model.parameters()),band_dimensions=direct.B.D,
 ffn_units=direct.ffn_units,anchor_channels=direct.norm_anchor_channels,anchor_values=direct.norm_anchor_values,
 anchor_gain=direct.norm_anchor_gain,wall_seconds=time.monotonic()-start,
 peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
 source_sha256={Path(p).name:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths})
p=ROOT/'c4_release/analysis/autonomous_qwen05b/si_forwarding_anchor_weight_parity.json'
p.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
assert not different
