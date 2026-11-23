"""Read-only CPU memory-age inventory; no model execution or source edits."""
import hashlib,json,sys
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path('/home/alexlitz/Documents/misc/c4_release')
sys.path.insert(0,str(ROOT/'c4_release'))
from c4_min import validate_autonomous_corpus88 as C
from c4_min.byte_memory_oracle import byte_ref_steps

MASK=0xffffffff
BINARY={C.isa.ADD,C.isa.SUB,C.isa.MUL,C.isa.DIV,C.isa.MOD,C.isa.OR,C.isa.AND,C.isa.XOR,
        C.isa.SHL,C.isa.SHR,C.isa.EQ,C.isa.NE,C.isa.LT,C.isa.GT,C.isa.LE,C.isa.GE}
source_hashes={'corpus_validator':hashlib.sha256(Path(C.__file__).read_bytes()).hexdigest(),
 'sample':hashlib.sha256(C.SAMPLE.read_bytes()).hexdigest(),
 'audit_script':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
events=[];programs=[];excluded=[]
for sample in json.loads(C.SAMPLE.read_text()):
 code,packaged,mem_init,row=C.compile_case(sample)
 if any(ins.op in (C.isa.DIV,C.isa.MOD) for ins in code):
  excluded.append(sample['id']);continue
 trace=C.reference(code,512,0x10000)
 assert trace['status']=='halted' and trace['exit']==row['expected_exit']
 assert trace['trace']==byte_ref_steps(code,512)
 prompt=8*len(code)+37
 assert prompt==row['instructions']*8+37
 memory={};before=dict(pc=0,ax=0,sp=0x10000,bp=0x10000,stk=0)
 local=[];last_stk=None
 def read(category,step,address,query_row=None,direct=False):
  address&=MASK
  sources=[];word=0
  for byte in range(4):
   pos=(address+byte)&MASK;src=memory.get(pos)
   value=0 if src is None else src['value'];word|=value<<(8*byte)
   if src is None:
    sources.append(dict(address=pos,value=0,missing=True));continue
   origin=dict(src)
   origin.update(address=pos,missing=False,age_steps=step-src['store_step'])
   if query_row is not None:
    if src['store_step']==step:
     # SI's emitted AX bytes act as early stores before STK is emitted.
     key_row=6+src['store_byte'] if src['store_op']=='SI' else None
    else:
     key_row=30+src['store_byte']
    if key_row is not None:
     origin['key_row']=key_row
     origin['query_row']=query_row+byte
     origin['key_position']=prompt+35*src['store_step']+key_row
     origin['query_position']=prompt+35*step+query_row+byte
     origin['token_distance']=origin['query_position']-origin['key_position']
   sources.append(origin)
  ages=[x['age_steps'] for x in sources if not x['missing']]
  distances=[x['token_distance'] for x in sources if 'token_distance' in x]
  event=dict(id=sample['id'],desc=sample['desc'],category=category,
             step=step,pc=before['pc'],op=C.isa.NAMES[code[before['pc']].op],
             address=address,address_hex=f'0x{address:08x}',expected_word=word,
             expected_word_hex=f'0x{word:08x}',present_bytes=len(ages),
             max_age_steps=max(ages,default=None),max_token_distance=max(distances,default=None),
             direct_forward=direct,byte_sources=sources)
  local.append(event);events.append(event)
  return event
 for step,after in enumerate(trace['trace']):
  op=code[before['pc']].op
  assert op==after['op']
  if op==C.isa.LI:
   e=read('LI',step,before['ax'],5)
   assert e['expected_word']==after['ax']
  if op in BINARY:
   e=read('binary_operand',step,before['sp'])
   e['model_direct_copy_distance_tokens']=19
   if last_stk:
    e['previous_STK_source']=dict(step=last_stk['step'],category=last_stk['category'],
          max_token_distance=last_stk['max_token_distance'],direct_forward=last_stk['direct_forward'])
   assert e['expected_word']==before['stk']
  if op==C.isa.SI:
   e=read('SI_address_operand',step,before['sp'])
   e['model_direct_copy_distance_tokens']=39
   assert e['expected_word']==after['mrow'][0]
  if op==C.isa.LEV:
   e=read('LEV_saved_BP',step,before['bp'],15)
   assert e['expected_word']==after['bp']
   e=read('LEV_return_PC',step,(before['bp']+4)&MASK,0)
   assert e['expected_word']==after['pc']
  if after['mrow'] is not None:
   address,value=after['mrow']
   for byte in range(4):
    memory[(address+byte)&MASK]=dict(value=(value>>(8*byte))&255,
      store_step=step,store_pc=before['pc'],store_op=C.isa.NAMES[op],
      store_address=address,store_byte=byte)
  direct=op in (C.isa.PSH,C.isa.JSR) or (op==C.isa.ENT and ((code[before['pc']].imm*4)&MASK)==0)
  last_stk=read('STK_direct' if direct else 'STK_CAM',step,after['sp'],None if direct else 20,direct)
  assert last_stk['expected_word']==after['stk']
  before=after
 def key(e):return -1 if e['max_token_distance'] is None else e['max_token_distance']
 peaks={category:max([e for e in local if e['category']==category],key=key)
        for category in {e['category'] for e in local}}
 programs.append(dict(id=sample['id'],desc=sample['desc'],instructions=len(code),
  executed_frames=len(trace['trace']),prompt_tokens=prompt,
  total_positions=prompt+35*len(trace['trace'])+1,
  source=sample['src'],program=row['program'],peak_reads=peaks))

def compact(e):
 return {k:v for k,v in e.items() if k!='byte_sources'}|{'stores':[x for x in e['byte_sources'] if not x['missing']][:1]}
by_category={}
for category in sorted({e['category'] for e in events}):
 relevant=[e for e in events if e['category']==category]
 sortkey='max_age_steps' if category in ('binary_operand','SI_address_operand','STK_direct') else 'max_token_distance'
 ranked=sorted(relevant,key=lambda e:e[sortkey] if e[sortkey] is not None else -1,reverse=True)
 by_category[category]=dict(count=len(relevant),missing_all=sum(e['present_bytes']==0 for e in relevant),
      top20=[compact(e) for e in ranked[:20]])
report=dict(scope='Independent CPU trace/read-age audit, not model validation. Steps and PCs are zero-based. Token distances assume the fixed35-token frame and current byte-MEM keys.',
 sources=source_hashes,eligible_count=len(programs),excluded_divmod_ids=excluded,
 byte_vs_word_trace_parity=True,total_frames=sum(p['executed_frames'] for p in programs),
 categories=by_category,programs=programs,events=events)
Path('/tmp/corpus88_memory_ages.json').write_text(json.dumps(report,indent=2)+'\n')
print('programs',len(programs),'frames',report['total_frames'],'events',len(events))
for cat,data in by_category.items():
 print('\n',cat,'count',data['count'],'missing_all',data['missing_all'])
 for e in data['top20'][:8]:
  print(e['id'],e['desc'],'step',e['step'],'pc',e['pc'],'addr',e['address_hex'],
        'value',e['expected_word_hex'],'age_steps',e['max_age_steps'],'token_delta',e['max_token_distance'],
        'store',[(s['store_step'],s['store_pc'],s['store_op']) for s in e['stores']])
