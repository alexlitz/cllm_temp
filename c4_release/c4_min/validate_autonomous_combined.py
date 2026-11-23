"""Independent full-token gate for the composed stock VM weights.

135 retained programs (including history/byte/fetch) plus34 DIV/MOD fixtures.
No previous component result is credited to this composed model.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import hashlib,json,os,resource,sys,time
from pathlib import Path
if os.environ.get('PYTHONHASHSEED')!='0':
    os.execve(sys.executable,[sys.executable,'-u',*sys.argv],{**os.environ,'PYTHONHASHSEED':'0'})
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='2'
for key in ('USE_TF','USE_FLAX'):os.environ[key]='0'
os.environ['HF_HUB_OFFLINE']='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from c4_min import autonomous_qwen05b_combined as A
from c4_min import validate_autonomous_qwen05b as G
from c4_min import validate_autonomous_isa as I
from c4_min import validate_autonomous_arithmetic as R
from c4_min import validate_autonomous_byte_memory as M
from c4_min import validate_autonomous_fetch as F
from c4_min import validate_divmod_integrated as D
from c4_min import byte_memory_oracle_divmod  # freeze lazy reference dependency before generation


def dependencies():
    out={}
    for name,module in sorted(sys.modules.items()):
        path=getattr(module,'__file__',None)
        if name.startswith(('c4_min.','c4vm_minflop.')) and path and Path(path).suffix=='.py':
            path=Path(path).resolve()
            out[name]={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    out['validator']={'path':str(Path(__file__).resolve()),'sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    return out


def cases():
    batch={};single={};fields={}
    for category,module in (('isa',I),('arithmetic',R)):
        for name,value in module.programs().items():batch[category+'/'+name]=value
    for name,(code,answers,literal) in M.programs().items():
        key='byte_memory/'+name;batch[key]=(code,answers);fields[key]=literal
    for name,(code,answer) in D.cases().items():batch['divmod/'+name]=(code,{len(code)-1:answer})
    for name,code in G.memory_history_programs().items():
        answer=0 if name.startswith('history_missing_') else 0xdeadbeef
        batch['history/'+name]=(code,{len(code)-1:answer})
    for name,code in G.programs().items():single['baseline/'+name]=(code,G.EXPECTED_AX.get(name),20)
    for name,(code,answer) in F.programs().items():single['fetch/'+name]=(code,answer,8)
    return batch,single,fields


@torch.inference_mode()
def run(args):
    G.A=A;I.A=A;I.G=G;D.A=A;D.G=G
    batch,single,fields=cases()
    all_names=list(batch)+list(single)
    if args.only:
        assert not set(args.only)-set(all_names),set(args.only)-set(all_names)
        batch={k:v for k,v in batch.items() if k in args.only}
        single={k:v for k,v in single.items() if k in args.only}
    selected=list(batch)+list(single)
    started=time.monotonic()
    vm=A.build(device=args.device)
    model=vm.model;source=dependencies()
    assert {p.dtype for p in model.parameters()}=={torch.float32}
    assert model.model.embed_tokens.weight.data_ptr()==model.lm_head.weight.data_ptr()
    report=dict(scope='New complete-token measurement of composed weights',complete=False,
        device=args.device,selected_cases=selected,results={},deferred_cases=[],
        physical_forward_calls=0,build_seconds=time.monotonic()-started,
        parameters=sum(p.numel() for p in model.parameters()),model_class=type(model).__name__,
        parameter_dtype='float32',tf32=False,tied_embeddings=True,config=model.config.to_dict(),
        channels=vm.B.D,ffn_units=vm.ffn_units,composition=vm.composition,
        phase_compensation=vm.phase_compensation,parking_phase=vm.parking_phase,
        project_dependencies=source,batch_size_limit=args.batch_size,frame_tokens=35,
        extension_tokens=0,custom_mask=False,host_arithmetic_overlay=False)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    def save():
        assert dependencies()==source,'Source changed while a frozen gate was running'
        report['wall_seconds']=time.monotonic()-started
        report['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        assert report['peak_rss_mib']<8192
        if args.device.startswith('cuda'):
            report['peak_gpu_allocated_mib']=torch.cuda.max_memory_allocated(args.device)/2**20
            report['peak_gpu_reserved_mib']=torch.cuda.max_memory_reserved(args.device)/2**20
        result=report['results'];report['passed']=sum(r['ok'] for r in result.values())
        report['measured']=len(result)
        report['emitted_sequence_tokens']=sum(r.get('emitted_tokens',0) for r in result.values())
        report['first_failure']=next(({'case':name,**r.get('first_bad',{'error':r.get('error')})} for name,r in result.items() if not r['ok']),None)
        report['by_category']={category:{'measured':sum(n.startswith(category+'/') for n in result),
            'passed':sum(n.startswith(category+'/') and r['ok'] for n,r in result.items())}
            for category in sorted({n.split('/')[0] for n in selected})}
        args.output.write_text(json.dumps(report,indent=2)+'\n')
    print('build',json.dumps({k:report[k] for k in ('parameters','channels','ffn_units','composition')}),flush=True)
    save()
    groups=defaultdict(list)
    priority=['divmod/mod_remainder_byte2','divmod/div_boundary256',
              'byte_memory/compiled_slot_update_7','byte_memory/compiled_slot_update_28']
    ordered=sorted(batch,key=lambda name:priority.index(name) if name in priority else len(priority))
    for name in ordered:
        data=batch[name];groups[len(data[0])].append((name,data))
    for group in groups.values():
        for start in range(0,len(group),args.batch_size):
            entries=group[start:start+args.batch_size]
            try:
                results,calls=I.run_batch(vm,entries)
                report['physical_forward_calls']+=calls
                for name,result in results.items():
                    if fields.get(name):
                        trace=A.ref_steps(batch[name][0])
                        for step,literal in fields[name].items():assert {k:trace[step][k] for k in literal}==literal
                        result['literal_state_answers']=fields[name]
                    report['results'][name]=result
                    print(name,json.dumps({k:v for k,v in result.items() if k!='program'}),flush=True)
            except Exception as error:
                for name,_ in entries:report['results'][name]=dict(ok=False,error=f'{type(error).__name__}: {error}')
                save();raise
            save()
            if any(not r['ok'] for r in results.values()) and not args.keep_going:
                report['stopped_after_failure']=True;save();return report
    for name,(code,answer,max_steps) in single.items():
        if name.startswith('fetch/') and args.device.startswith('cuda'):
            free,total=torch.cuda.mem_get_info(args.device)
            report.setdefault('fetch_free_memory',{})[name]=free
            if free<args.min_fetch_free_gib*2**30:
                report['deferred_cases'].append(name);save();continue
        try:result=G.run_case(vm,code,max_steps=max_steps,expected_ax=answer)
        except Exception as error:
            report['results'][name]=dict(ok=False,error=f'{type(error).__name__}: {error}');save();raise
        report['results'][name]=result;report['physical_forward_calls']+=result['forwards']
        print(name,json.dumps({k:v for k,v in result.items() if k!='program'}),flush=True);save()
        if not result['ok'] and not args.keep_going:
            report['stopped_after_failure']=True;save();return report
    report['complete']=not report['deferred_cases']
    report['all_cases_exact']=report['complete'] and report['passed']==len(selected)
    save();print('summary',report['passed'],len(selected),report['physical_forward_calls'],flush=True)
    return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:1');p.add_argument('--only',nargs='+')
    p.add_argument('--batch-size',type=int,default=4);p.add_argument('--min-fetch-free-gib',type=float,default=9.)
    p.add_argument('--keep-going',action='store_true');p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();assert 1<=args.batch_size<=4
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    return int(not run(args).get('all_cases_exact',False))

if __name__=='__main__':raise SystemExit(main())
