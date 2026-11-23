"""Ideal-score replay using CPU stock-FFN phase coefficients; not token execution."""
import os,sys
sys.dont_write_bytecode=True
os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
import json,math,hashlib,time
from pathlib import Path
import numpy as np
ROOT=Path('/home/alexlitz/Documents/misc/c4_release')
sys.path.insert(0,str(ROOT/'c4_release'))
from c4_min import validate_autonomous_corpus88 as C
raw=(ROOT/'c4_release/analysis/autonomous_qwen05b/corpus88_token_gate.json').read_bytes()
source=json.loads(raw)
ages=json.load(open('/tmp/corpus88_memory_ages.json'))
pred=np.load('/tmp/phase_stock_spline.npy')
theta=np.array([1e6**(-j/32) for j in range(24,32)])
t_gate=1e6**(-22/32);t_rec=1e6**(-23/32)
G=2200.;slope=.25
selected={325,326,450,451,500,501,525,526,725,726,750,751,775,776}
pos=np.arange(len(pred))[:,None]
z=(pred[:,:,0]-1j*pred[:,:,1])*np.exp(1j*pos*theta)
events={key:[ev for ev in ages['events'] if ev['id']==key and ev['category'] in ('STK_CAM','LI','LEV_saved_BP','LEV_return_PC')] for key in selected}
rows=[]
for row in source['programs']:
 if row['id'] not in selected:continue
 code=C.isa.assemble([(x['op'],x['imm']) for x in row['program']])
 trace=C.reference(code,512,0x10000)['trace'];prompt=row['prompt_tokens']
 keys=[dict(position=0,kind='BOS',address=0,value=0,step=-1,row=0)]
 for step,state in enumerate(trace):
  if state['mrow'] is None:keys.append(dict(position=prompt+35*step+33,kind='sink',address=0,value=0,step=step,row=33))
  else:
   address,value=state['mrow']
   for k in range(4):
    for start in ([6,30] if state['op']==C.isa.SI else [30]):
     keys.append(dict(position=prompt+35*step+start+k,kind='store',address=(address+k)&0xffffffff,value=(value>>(8*k))&255,step=step,row=start+k))
 positions=np.array([k['position'] for k in keys]);kinds=np.array([k['kind']=='store' for k in keys])
 phases=np.array([[(k['address']>>(4*n)&15)*math.pi/8 for n in range(8)] for k in keys])
 key_phases=np.exp(-1j*phases)
 variants={str(r):dict(wrong_bytes=0,wrong_address_bytes=0,queries=0,first_wrong=None,minimum_correct_address_margin=None,minimum_distinct_value_same_address_margin=None) for r in (800,400)}
 for event in events[row['id']]:
  start={'STK_CAM':20,'LI':5,'LEV_saved_BP':15,'LEV_return_PC':0}[event['category']]
  for byte in range(4):
   address=(event['address']+byte)&0xffffffff;position=prompt+35*event['step']+start+byte
   delta=position-positions
   phi=np.array([(address>>(4*n)&15)*math.pi/8 for n in range(8)])
   # Algebraically the stock RoPE rotation times the pre-rotation leaves z.
   # FFN component rounding during the actual address multiplication is
   # separately measured; this replay uses its phase coefficients exactly.
   content=np.real(np.exp(1j*phi)*key_phases*z[position]*np.conj(z[positions])).sum(-1)*G*G
   base=np.where(kinds,content,7.96*G*G*np.cos(t_gate*delta))
   expected=(event['expected_word']>>(8*byte))&255
   correct=np.array([((k['address']==address) if k['kind']=='store' else event['byte_sources'][byte]['missing']) for k in keys])&(delta>=0)
   for R in (800,400):
    score=base+R*R*(np.cos(t_rec*delta)-slope*np.sin(t_rec*delta));score[delta<0]=-np.inf
    winner=int(score.argmax());key=keys[winner];v=variants[str(R)];v['queries']+=1
    if not correct[winner]:v['wrong_address_bytes']+=1
    if np.any(correct):
     margin=float(score[correct].max()-score[~correct].max())
     if v['minimum_correct_address_margin'] is None or margin<v['minimum_correct_address_margin']:v['minimum_correct_address_margin']=margin
    same_address_other_value=np.array([k['kind']=='store' and k['address']==address and k['value']!=expected for k in keys])&(delta>=0)
    correct_value=correct&np.array([k['value']==expected for k in keys])
    if np.any(same_address_other_value) and np.any(correct_value):
     value_margin=float(score[correct_value].max()-score[same_address_other_value].max())
     old=v['minimum_distinct_value_same_address_margin']
     if old is None or value_margin<old:v['minimum_distinct_value_same_address_margin']=value_margin
    if key['value']!=expected:
     v['wrong_bytes']+=1
     if v['first_wrong'] is None:v['first_wrong']=dict(step=event['step'],category=event['category'],byte=byte,query_position=position,address=address,expected=expected,winner=key)
 rows.append(dict(id=row['id'],variants=variants));print(row['id'],variants,flush=True)
loss_factor=1-(math.cos(20000*t_rec)-slope*math.sin(20000*t_rec))
report=dict(scope='Ideal CAM score replay on CPU reference traces using phase coefficients from the actual stock FFN CPU component; no model token run. Full-model numerical interactions and later FFN multiplication/QK rounding remain untested.',
 report_sha256=hashlib.sha256(raw).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 phase_component_sha256=hashlib.sha256(Path('/tmp/phase_stock_spline.npy').read_bytes()).hexdigest(),
 age_source_sha256=hashlib.sha256(Path('/tmp/corpus88_memory_ages.json').read_bytes()).hexdigest(),rows=rows,
 total_queries=sum(r['variants']['800']['queries'] for r in rows),
 recency_limit=dict(age=20000,content_margin=.04*G*G,loss_factor=loss_factor,loss_R800=800**2*loss_factor,
                   loss_R400=400**2*loss_factor,max_R_for_positive_old_store_fresh_sink_margin=math.sqrt(.04*G*G/loss_factor)))
Path('/tmp/compensated_memcam_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print('summary',report['total_queries'],report['recency_limit'],flush=True)
