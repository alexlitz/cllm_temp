"""Stock FFN/RMSNorm CPU feasibility; synthetic operand inputs, not token VM."""
import sys,json,hashlib,time,random,resource
from pathlib import Path
import torch
sys.path.insert(0,'/home/alexlitz/Documents/misc/c4_release/c4_release')
from c4_min import divide_radix16_feasibility as R
from transformers.models.qwen2.modeling_qwen2 import Qwen2RMSNorm
L=R.L;S=R.SCALE;F=R.FLAG_SCALE;RB=128

def small_stage1():
 c=R.Compiler()
 for k in range(1,16): c.step({L.UL:1/S,L.BL:-k/S},-.5,{L.VALID+k-1:F})
 return c

def small_stage2(digit):
 c=R.Compiler();factor=1 if digit==7 else 16
 if digit!=7:c.linear({L.UL:factor-1,L.A+digit+1:1},{L.UL:1})
 for k in range(1,16):c.gated({L.VALID+k-1:1},{L.BL:-factor},{L.UL:1})
 for bit in range(4):
  terms={L.VALID+k-1:(((k>>bit)&1)-(((k-1)>>bit)&1))/F for k in range(1,16)}
  c.linear(terms,{L.QBIT+4*(7-digit)+bit:F})
 for i in range(15):c.linear({L.VALID+i:-1},{L.VALID+i:1})
 return c

def byte_bits(c,src,dst):
 for k in range(1,256):
  writes={dst+b:float(((k>>b)&1)-(((k-1)>>b)&1)) for b in range(8) if ((k>>b)&1)!=(((k-1)>>b)&1)}
  c.step({src:1/S},k-.5,writes)

def decoder_small():
 c=R.Compiler();byte_bits(c,L.UL,RB);return[c]

def decoder_big():
 high=R.Compiler();split=R.Compiler();low=R.Compiler()
 for limb,src in enumerate((L.UL,L.UH)):
  h=L.BORROW+limb;l=L.BORROW+2+limb
  for k in range(1,256):high.step({src:1/S},256*k-.5,{h:S})
  split.linear({src:1,h:-256},{l:1})
  byte_bits(split,h,RB+16*limb+8)
  byte_bits(low,l,RB+16*limb)
 return[high,split,low]

@torch.inference_mode()
def run(pairs,big):
 gain=2**20;x=torch.zeros(len(pairs),896)
 x[:,L.ONE]=1;x[:,L.COMP]=24*gain;x[:,895]=16*gain;x[:,894]=8*gain
 x[:,256:512]=1.5
 start=2 if big else 0
 for row,(a,b) in enumerate(pairs):
  x[row,L.BL]=(b&65535)*S;x[row,L.BH]=(b>>16)*S
  x[row,L.UL]=(a>>(28-4*start))*S
  for j in range(8):x[row,L.A+j]=(a>>(28-4*j)&15)*S
 norm=Qwen2RMSNorm(896,eps=1e-6);norm.weight.fill_(gain)
 units=[];drift=0.;intermediate=[];max_state_error=0.
 for digit in range(start,8):
  comps=[R.stage1(),R.stage2(digit),R.stage3(digit)] if big else[small_stage1(),small_stage2(digit)]
  for c in comps:
   units.append(len(c.units));mlp=c.compile();n=norm(x)
   drift=max(drift,float((n-x).abs().max()));x=x+mlp(n)
  for row,(a,b) in enumerate(pairs):
   prefix=a>>(4*(7-digit));r=prefix%b
   want=r if digit==7 else 16*r+(a>>(4*(6-digit))&15)
   got=float(x[row,L.UL]/S)+(65536*float(x[row,L.UH]/S) if big else 0)
   max_state_error=max(max_state_error,abs(got-want))
   if abs(got-want)>=.5:intermediate.append(dict(row=row,digit=digit,got=got,want=want))
 for c in (decoder_big() if big else decoder_small()):
  units.append(len(c.units));mlp=c.compile();n=norm(x)
  drift=max(drift,float((n-x).abs().max()));x=x+mlp(n)
 results=[];max_bit_error=0.
 for row,(a,b) in enumerate(pairs):
  q=sum(int(x[row,L.QBIT+i]>F/2)<<i for i in range(32))
  r=sum(int(x[row,RB+i]>.5)<<i for i in range(32))
  for i in range(32):
   max_bit_error=max(max_bit_error,abs(float(x[row,L.QBIT+i]/F)-((a//b>>i)&1)),abs(float(x[row,RB+i])-((a%b>>i)&1)))
  results.append(dict(a=a,b=b,q=q,r=r,expected_q=a//b,expected_r=a%b,exact=(q==a//b and r==a%b)))
 return dict(case_count=len(pairs),exact=sum(y['exact'] for y in results),layers=len(units),units=units,max_norm_drift=drift,max_state_error=max_state_error,max_bit_error=max_bit_error,intermediate_failure_count=len(intermediate),first_intermediate_failure=intermediate[:1],results=results)

torch.set_num_threads(2);started=time.monotonic();rng=random.Random(20261121)
small=[(0xffffffff,b) for b in range(1,256)]+[(rng.randrange(1<<32),b) for b in range(1,256)]
big=[(a,b) for a,b in R.cases(228) if b>=256]
for b in (256,257,65535,65536,65537,0x80000000,0xffffffff):
 for a in (0,1,b-1,b,min(b+1,0xffffffff),0xffffffff):big.append((a,b))
report=dict(scope='Actual stock Qwen2 FFNs and RMSNorm on synthetic residual operands. No causal/token-model claim. Both quotient and remainder are decoded from emitted bit channels, not host-rounded residue. Divisor zero excluded and requires production guard.',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),compiler_sha256=hashlib.sha256(Path(R.__file__).read_bytes()).hexdigest(),small=run(small,False),big=run(big,True))
report.update(seconds=time.monotonic()-started,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
Path('/tmp/divmod_byte_schedule.json').write_text(json.dumps(report,indent=2)+'\n')
for key in ('small','big'):print(key,{k:v for k,v in report[key].items() if k!='results'},flush=True)
print('seconds',report['seconds'],'rss',report['peak_rss_mib'],flush=True)
