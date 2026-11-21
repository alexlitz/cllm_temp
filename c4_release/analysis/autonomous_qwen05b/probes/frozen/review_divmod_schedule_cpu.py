"""Bounded independent limb/boundary audit of the frozen synthetic schedule."""
import hashlib,json,resource,time
from pathlib import Path
import torch
source=Path('/tmp/probe_divmod_byte_schedule.py').read_text()
original=json.loads(Path('/tmp/divmod_byte_schedule.json').read_text())
assert hashlib.sha256(source.encode()).hexdigest()==original['source_sha256']
head=source.split('torch.set_num_threads(2);started=')[0]
head=head.replace('max_state_error=0.','max_state_error=0.;max_limb_error=0.;limb_failure_count=0')
head=head.replace('   max_state_error=max(max_state_error,abs(got-want))','''   max_state_error=max(max_state_error,abs(got-want))
   wants=(want&65535,want>>16) if big else (want,0)
   actuals=(float(x[row,L.UL]/S),float(x[row,L.UH]/S))
   limb_error=max(abs(value-target) for value,target in zip(actuals,wants))
   max_limb_error=max(max_limb_error,limb_error)
   limb_failure_count+=int(limb_error>=.5)''')
head=head.replace('max_bit_error=max_bit_error,intermediate_failure_count=',
                  'max_bit_error=max_bit_error,max_limb_error=max_limb_error,limb_failure_count=limb_failure_count,intermediate_failure_count=')
ns={};exec(compile(head,'/tmp/probe_divmod_byte_schedule.py','exec'),ns)
R=ns['R'];assert hashlib.sha256(Path(R.__file__).read_bytes()).hexdigest()==original['compiler_sha256']
small=set()
for b in range(1,256):
 for a in (0,b-1,b,b+1,15*b-1,15*b,15*b+1,16*b-1,16*b,16*b+1):small.add((a,b))
big=set();M=0xffffffff
for b in (256,257,511,512,4095,4096,65535,65536,65537,0x10001,0x7fffffff,0x80000000,0xffffffff):
 for q in (0,1,15,16,255,256,4095,4096,65535,65536):
  for delta in (-1,0,1,b-1,255,256,257,65535,65536):
   a=b*q+delta
   if 0<=a<=M:big.add((a,b))
torch.set_num_threads(2);start=time.monotonic();report={}
for kind,pairs,isbig in (('small',sorted(small),False),('big',sorted(big),True)):
 result=ns['run'](pairs,isbig)
 failures=[row for row in result.pop('results') if not row['exact']]
 report[kind]=dict(result,first_failures=failures[:5])
 print(kind,report[kind],flush=True)
report.update(scope='Additional synthetic CPU FFN/RMSNorm boundary and per-limb audit; not token validation.',
 source_sha256=original['source_sha256'],compiler_sha256=original['compiler_sha256'],
 audit_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 seconds=time.monotonic()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
assert report['peak_rss_mib']<8192
Path('/tmp/divmod_schedule_review.json').write_text(json.dumps(report,indent=2)+'\n')
