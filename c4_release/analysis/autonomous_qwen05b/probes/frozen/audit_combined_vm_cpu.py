"""Read-only independent CPU audit; constructs weights but executes no model."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='2'
for key in ('USE_TF','USE_FLAX'):
    os.environ[key]='0'
os.environ['HF_HUB_OFFLINE']='1'
import argparse, hashlib, json, math, resource, sys, time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--source-root',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
args=p.parse_args()
sys.path.insert(0,str(args.source_root/'c4_release'))
import torch
torch.set_num_threads(2)
from c4_min import autonomous_qwen05b_combined as A
from c4_min import validate_autonomous_corpus88 as C
from c4_min import divide_radix16_feasibility, divide_radix16_divmod, byte_memory_oracle_divmod

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def dependencies():
    result={}
    for name,module in sorted(sys.modules.items()):
        path=getattr(module,'__file__',None)
        if name.startswith(('c4_min.','c4vm_minflop.')) and path and Path(path).suffix=='.py':
            result[name]={'path':str(Path(path).resolve()),'sha256':digest(path)}
    return result

initial=dependencies()
start=time.monotonic()
report={'scope':'Independent CPU-only source, compiled-weight liveness, and full88 reference audit; zero model forwards.',
        'source_root':str(args.source_root),'sample_sha256':digest(C.SAMPLE),
        'script_sha256':digest(__file__),'cases':[],'model_forwards':0}
samples=json.loads(C.SAMPLE.read_text())
assert len(samples)==88 and len({s['id'] for s in samples})==88
for sample in samples:
    code,_,_,meta=C.compile_case(sample)
    assert meta['main_parameters']==0 and meta['data_bytes']==0
    host=C.reference(code,512,A.SP_INIT)
    byte=A.ref_steps(code,512)
    assert host['status']=='halted' and byte[-1]['halt']
    expected=sample['expected']&0xffffffff
    assert host['exit']==byte[-1]['ax']==expected
    ht=[t for state in host['trace'] for t in C.frame_tokens(A,state)]+[A.T_HALT]
    bt=[t for state in byte for t in C.frame_tokens(A,state)]+[A.T_HALT]
    assert ht==bt, sample['id']
    assert all(i.op in A.OPS_WIRED for i in code)
    prompt=len(A.build_prompt(code))
    assert prompt+len(ht)<=20000 and len(byte)<=512
    report['cases'].append(dict(id=sample['id'],frames=len(byte),final_ax=expected,
        expected_emitted_tokens=len(ht),prompt_tokens=prompt,total_positions=prompt+len(ht),
        independent_trace_sha256=C.json_sha(ht),program_sha256=meta['program_sha256'],
        word_byte_oracle_agreement=True,
        divmod_ops=[op for op in ('DIV','MOD') if op in meta['static_instruction_counts']]))
report['corpus_summary']=dict(programs=88,frames=sum(r['frames'] for r in report['cases']),
    checked_tokens=sum(r['expected_emitted_tokens'] for r in report['cases']),
    maximum_frames=max(r['frames'] for r in report['cases']),
    maximum_positions=max(r['total_positions'] for r in report['cases']),
    div_ids=[r['id'] for r in report['cases'] if 'DIV' in r['divmod_ops']],
    mod_ids=[r['id'] for r in report['cases'] if 'MOD' in r['divmod_ops']])
groups=C.group_batches(report['cases'],4)
report['batch4_planning']=dict(batches=len(groups),
    physical_calls=sum(max(r['expected_emitted_tokens'] for r in g) for g in groups),
    checked_tokens=sum(r['expected_emitted_tokens'] for r in report['cases']),
    total_lane_outputs=sum(len(g)*max(r['expected_emitted_tokens'] for r in g) for g in groups),
    reference_lengths_for_planning_only=True)

original_phase=A.compile_phase_compensation
original_parking=A.center_bos_parking
def checked_phase(vm,base,**kwargs):
    channels=list(range(vm.B.QAXB[0],vm.B.QAXB[0]+16))
    conflicts=[]
    for layer in range(9,24):
        block=vm.model.model.layers[layer]
        for name in ('q_proj','k_proj','v_proj'):
            if torch.count_nonzero(getattr(block.self_attn,name).weight[:,channels]):
                conflicts.append((layer,name,'read'))
        if torch.count_nonzero(block.self_attn.o_proj.weight[channels,:]):
            conflicts.append((layer,'o_proj','write'))
        for name in ('gate_proj','up_proj'):
            if torch.count_nonzero(getattr(block.mlp,name).weight[:,channels]):
                conflicts.append((layer,name,'read'))
        if torch.count_nonzero(block.mlp.down_proj.weight[channels,:]):
            conflicts.append((layer,'down_proj','write'))
    assert not conflicts,conflicts
    assert torch.count_nonzero(vm.model.lm_head.weight[:,channels])==0
    report['phase_alias_liveness']=dict(reused_channels=channels,checked_layers=list(range(9,24)),
        pre_phase_late_reads_and_writes=conflicts,final_lm_head_reads=0,
        div_flags=vm.div_flags,div_layout=vm.div_layout,channels_before_phase=vm.B.D)
    return original_phase(vm,base,**kwargs)

def checked_parking(vm,center=A.PARK_WINDOW_CENTER):
    old=[]
    for layer in vm.model.model.layers:
        q=layer.self_attn.q_proj.weight.view(14,64,-1)
        assert torch.count_nonzero(q[:,53,:])==0
        old.append(q[:,21,:].clone())
    result=original_parking(vm,center)
    angle=A._BASE.rope_theta_j(21)*center
    for layer,real in zip(vm.model.model.layers,old):
        q=layer.self_attn.q_proj.weight.view(14,64,-1)
        assert torch.equal(q[:,21,:],math.cos(angle)*real)
        assert torch.equal(q[:,53,:],-math.sin(angle)*real)
    try:original_parking(vm,center)
    except AssertionError:rejected=True
    else:rejected=False
    assert rejected
    report['parking_audit']=dict(pre_rotation_imaginary_nonzeros=0,
        exact_single_rotation=True,second_application_rejected=True,metadata=vm.parking_phase)
    return result

A.compile_phase_compensation=checked_phase
A.center_bos_parking=checked_parking
vm=A.build(device=None)
assert type(vm.model).__name__=='Qwen2ForCausalLM'
assert {p.dtype for p in vm.model.parameters()}=={torch.float32}
assert vm.B.D==894 and max(vm.ffn_units.values())==4102
report['construction']=dict(channels=vm.B.D,ffn_units=vm.ffn_units,
    parameters=sum(p.numel() for p in vm.model.parameters()),
    composition=vm.composition,phase=vm.phase_compensation,actual_dtype='torch.float32')
final=dependencies()
for name,source in initial.items():assert final[name]==source,name
report['project_dependencies']=final
report['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
assert report['peak_rss_mib']<8192
report['seconds']=time.monotonic()-start
args.output.parent.mkdir(parents=True,exist_ok=True)
args.output.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k not in ('cases','project_dependencies')},indent=2))
