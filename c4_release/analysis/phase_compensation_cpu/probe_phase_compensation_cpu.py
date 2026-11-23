import os,sys
sys.dont_write_bytecode=True
if os.environ.get('PYTHONHASHSEED')!='0':os.execve(sys.executable,[sys.executable,'-u',*sys.argv],{**os.environ,'PYTHONHASHSEED':'0'})
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
for k in ('USE_TF','USE_FLAX'):os.environ[k]='0'
os.environ['HF_HUB_OFFLINE']='1'
from pathlib import Path
import time,json,hashlib,resource
import numpy as np, torch,transformers
from transformers import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import Qwen2MLP,apply_rotary_pos_emb
ROOT=Path('/home/alexlitz/Documents/misc/c4_release')
sys.path.insert(0,str(ROOT/'c4_release'))
from c4_min import autonomous_qwen05b_normanchor as A
from phase_spline_design import design,HORIZON,theta
torch.set_num_threads(2);torch.manual_seed(0)
torch.backends.cuda.matmul.allow_tf32=False
started=time.monotonic()
report={'scope':'CPU component feasibility only. Synthetic reciprocal scalars and synthetic cached prefixes are declared component inputs; no genuine VM token gate or production position overlay.',
        'horizon':HORIZON,'torch_version':torch.__version__,'transformers_version':transformers.__version__,'device':'cpu'}
def save():
 report['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
 report['seconds']=time.monotonic()-started
 report['source_sha256']={str(Path(p)):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (__file__,'/tmp/phase_spline_design.py',A.__file__,A._SOURCE)}
 Path('/tmp/phase_compensation_cpu.json').write_text(json.dumps(report,indent=2)+'\n')
 assert report['peak_rss_mib']<8192

with torch.inference_mode():
 vm=A.build(device='cpu');B=vm.B;model=vm.model
 scalar=B.D;assert scalar<896
 phase=list(range(B.QAXB[0],B.QAXB[0]+16))
 anchors=list(vm.norm_anchor_channels)
 layer=model.model.layers[0];attn=layer.self_attn
 h=4;lane=8+A.MID_NAMES.index('BOS')
 assert lane==18
 assert torch.count_nonzero(attn.q_proj.weight[h*64:(h+1)*64])==0
 assert torch.count_nonzero(attn.o_proj.weight[:,h*64:(h+1)*64])==0
 assert torch.count_nonzero(attn.v_proj.weight[lane])==1
 assert attn.v_proj.weight[lane,B.MID[0]+A.MID_NAMES.index('BOS')]==1
 attn.o_proj.weight[scalar,h*64+lane]=1
 bos=layer.input_layernorm(model.model.embed_tokens(torch.tensor([[A.T_BOS]])))
 byte=layer.input_layernorm(model.model.embed_tokens(torch.tensor([[A.T_BYTE(0)]])))
 uniform=[]
 for p in (0,1,2,10,31,63,255,1023,4095,8191,16383,19999,20000):
  cache=DynamicCache()
  if p:
   # Synthetic cache is built from actual L0 projections of BOS + zero-byte
   # embeddings and ordinary stock RoPE. It is not a generated VM prefix.
   prefix=byte.expand(1,p,896).clone();prefix[:,0]=bos[:,0]
   k=attn.k_proj(prefix).view(1,p,2,64).transpose(1,2)
   v=attn.v_proj(prefix).view(1,p,2,64).transpose(1,2)
   cos,sin=model.model.rotary_emb(prefix,torch.arange(p).unsqueeze(0))
   _,k=apply_rotary_pos_emb(torch.zeros_like(k),k,cos,sin)
   cache.update(k,v,0)
  current=bos if p==0 else byte
  cos,sin=model.model.rotary_emb(current,torch.tensor([[p]]))
  output,_=attn(current,position_embeddings=(cos,sin),attention_mask=None,past_key_values=cache,cache_position=torch.tensor([p]))
  actual=float(output[0,0,scalar]);expected=1/(p+1)
  uniform.append({'position':p,'actual':actual,'expected':expected,'absolute_error':abs(actual-expected),'relative_error':abs(actual-expected)/expected})
 report['uniform_head']={'head':h,'kv_group':0,'existing_bos_value_lane':lane,'new_scalar_channel':scalar,'samples':uniform,
   'max_absolute_error':max(r['absolute_error'] for r in uniform),'max_relative_error':max(r['relative_error'] for r in uniform)}
 print('uniform_head',json.dumps(report['uniform_head']),flush=True);save()

 knots,alpha,coef,b,c=design(stride=32,sharp=32,adaptive=.125)
 mlp=Qwen2MLP(model.config).eval()
 for param in mlp.parameters():param.zero_()
 n=len(knots)
 mlp.gate_proj.weight[:n,B.ONE[0]]=torch.tensor(knots*alpha,dtype=torch.float32)
 mlp.gate_proj.weight[:n,scalar]=-torch.tensor(alpha,dtype=torch.float32)
 mlp.up_proj.weight[:n,B.ONE[0]]=1
 mlp.down_proj.weight[phase,:n]=torch.tensor((coef/alpha[:,None]).T,dtype=torch.float32)
 # Shared constant and linear terms; SiLU(32)/32 is exactly one in fp32.
 for u,src,co in ((n,B.ONE[0],b),(n+1,scalar,c)):
  mlp.gate_proj.weight[u,B.ONE[0]]=32
  mlp.up_proj.weight[u,src]=1
  mlp.down_proj.weight[phase,u]=torch.tensor(co,dtype=torch.float32)/32
 clear=Qwen2MLP(model.config).eval()
 for param in clear.parameters():param.zero_()
 for j,d in enumerate(phase):
  clear.gate_proj.weight[j,B.ONE[0]]=32;clear.up_proj.weight[j,d]=1;clear.down_proj.weight[d,j]=-1/32
 units=n+2
 assert units+vm.ffn_units.get(9,0)<=4864
 norm=layer.input_layernorm
 predictions=[];norm_error=0.
 for start in range(0,HORIZON+1,256):
  pos=torch.arange(start,min(HORIZON+1,start+256))
  x=torch.zeros(len(pos),896)
  x[:,B.ONE[0]]=1
  x[:,anchors]=torch.tensor(vm.norm_anchor_values)
  x[:,scalar]=1/(pos.float()+1)
  # QAXB is still live raw32 storage on entry; clear/reuse 16 bit lanes.
  for j,d in enumerate(phase):x[:,d]=torch.where(((pos>>(j%15))&1).bool(),1.5,-1.5)
  z=norm(x);norm_error=max(norm_error,float((x-z).abs().max()))
  cleared=x+clear(z)
  assert torch.count_nonzero(cleared[:,phase])==0
  y=cleared+mlp(norm(cleared))
  predictions.append(y[:,phase].numpy().copy())
 predicted=np.concatenate(predictions).reshape(-1,8,2)
 pos=np.arange(HORIZON+1)
 target=np.stack((np.cos(pos[:,None]*theta),np.sin(pos[:,None]*theta)),axis=-1)
 angle=np.angle((predicted[:,:,0]+1j*predicted[:,:,1])/(target[:,:,0]+1j*target[:,:,1]))
 report['spline']={'stride_cap':32,'adaptive_step_coefficient':.125,'sharpness':32,'knots':n,'added_ffn_units':units,
   'proposed_layer':9,'existing_layer_units':vm.ffn_units.get(9,0),'combined_layer_units':units+vm.ffn_units.get(9,0),
   'reused_channels':phase,'positions_tested':HORIZON+1,'old_raw_bit_lanes_cleared':16,'separate_clear_layer':8,'separate_clear_units':16,'clear_layer_combined_units':16+vm.ffn_units.get(8,0),
   'max_rmsnorm_change':norm_error,'max_absolute_component_error':float(abs(predicted-target).max()),
   'max_absolute_angle_error':float(abs(angle).max()),'max_absolute_radius_squared_error':float(abs((predicted**2).sum(-1)-1).max()),
   'max_output_amplitude':float(abs(predicted).max())}
 np.save('/tmp/phase_stock_spline.npy',predicted)
 print('spline',json.dumps(report['spline']),flush=True);save()

 rot=Qwen2MLP(model.config).eval()
 for param in rot.parameters():param.zero_()
 u=0
 for band in (B.MQB,B.ADRB):
  for nib in range(8):
   ar,ai=band[0]+2*nib,band[0]+2*nib+1
   cr,si=phase[2*nib],phase[2*nib+1]
   for coeff,raw,dest,sign in ((cr,ar,ar,1),(si,ai,ar,1),(cr,ai,ai,1),(si,ar,ai,-1)):
    for gatesign in (1,-1):
     rot.gate_proj.weight[u,coeff]=gatesign
     rot.up_proj.weight[u,raw]=1
     rot.down_proj.weight[dest,u]=sign*gatesign
     u+=1
   for d in (ar,ai):
    rot.gate_proj.weight[u,B.ONE[0]]=32;rot.up_proj.weight[u,d]=1;rot.down_proj.weight[d,u]=-1/32;u+=1
 assert u==160
 assert u+vm.ffn_units.get(10,0)<=4864
 worst=worst_comp=worst_radius=0.;norm_error=0.
 for start in range(0,HORIZON+1,256):
  pp=np.arange(start,min(HORIZON+1,start+256),dtype=np.int64)
  x=torch.zeros(len(pp),896);x[:,B.ONE[0]]=1;x[:,anchors]=torch.tensor(vm.norm_anchor_values)
  x[:,phase]=torch.from_numpy(predicted[start:start+len(pp)].reshape(-1,16))
  sources=[]
  for index,band in enumerate((B.MQB,B.ADRB)):
   digits=((pp[:,None]*(7+2*index)+np.arange(8)[None,:]*(3+index))%16)
   phi=digits*np.pi/8
   values=np.stack((np.cos(phi),np.sin(phi)),axis=-1).astype(np.float32)
   x[:,band[0]:band[0]+16]=torch.from_numpy(values.reshape(-1,16));sources.append((phi,values))
  z=norm(x);norm_error=max(norm_error,float((x-z).abs().max()))
  y=x+rot(z)
  for band,(phi,raw) in zip((B.MQB,B.ADRB),sources):
   actual=y[:,band[0]:band[0]+16].numpy().reshape(-1,8,2)
   exact=np.stack((np.cos(phi-pp[:,None]*theta),np.sin(phi-pp[:,None]*theta)),axis=-1)
   c=predicted[start:start+len(pp),:,0];s=predicted[start:start+len(pp),:,1]
   comp=np.stack((raw[:,:,0]*c+raw[:,:,1]*s,raw[:,:,1]*c-raw[:,:,0]*s),axis=-1)
   worst=max(worst,float(abs(actual-exact).max()));worst_comp=max(worst_comp,float(abs(actual-comp).max()))
   worst_radius=max(worst_radius,float(abs((actual**2).sum(-1)-1).max()))
 report['rotation']={'added_ffn_units':u,'proposed_layer':10,'existing_layer_units':vm.ffn_units.get(10,0),
   'combined_layer_units':u+vm.ffn_units.get(10,0),'positions_tested':HORIZON+1,'bands':['MQB','ADRB'],
   'max_rmsnorm_change':norm_error,'max_absolute_component_error_to_exact_phase':worst,
   'max_rounding_error_against_compiled_coefficients':worst_comp,'max_absolute_radius_squared_error':worst_radius}
 report['resources']={'parameters_of_unchanged_carrier':sum(p.numel() for p in model.parameters()),
  'anchored_existing_dimensions':B.D,'proposed_dimensions_with_scalar':B.D+1,'hidden_limit':896,
  'new_persistent_dimensions':1,'reused_after_L8_dimensions':16,'added_ffn_units':16+units+u,'intermediate_limit':4864,
  'added_prototype_head':{'layer':0,'head':4,'scalar_output_weights':1}}
 report['complete']=True
 print('rotation',json.dumps(report['rotation']),flush=True);save()
 print('resources',json.dumps(report['resources']),flush=True)
 print('peak_rss_mib',report['peak_rss_mib'],'seconds',report['seconds'],flush=True)
