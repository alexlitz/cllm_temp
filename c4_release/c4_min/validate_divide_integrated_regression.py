"""Frozen 128-program retained-ISA gate against the isolated DIV builder."""
import argparse,hashlib,json,resource,time
from collections import defaultdict
from pathlib import Path
import torch
from c4_min import autonomous_qwen05b_divide as A
from c4_min import validate_normanchor_base as G
from c4_min.validate_divide_integrated import run_batch

@torch.inference_mode()
def run(args):
    G.A=A
    start=time.monotonic();vm=A.build(device=args.device)
    fixture=Path(args.fixtures);data=json.loads(fixture.read_text())
    report={'complete':False,'device':args.device,'results':{},'batch_size_limit':4,
            'physical_forward_calls':0,'source_sha256':{str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest()
                   for p in (fixture,Path(__file__),Path(A.__file__),A._SOURCE)},
            'shape':{'layers':24,'hidden':896,'intermediate':4864,'allocated_channels':vm.B.D},
            'ffn_units':vm.ffn_units,'fixture_sources':data['source_sha256']}
    output=Path(args.report)
    def save():
        report['seconds']=time.monotonic()-start
        report['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report['passed']=sum(r['ok'] for r in report['results'].values())
        report['sequence_tokens']=sum(r['emitted_tokens'] for r in report['results'].values())
        report['first_bad']=next(({'name':n,**r['first_bad']} for n,r in report['results'].items() if not r['ok']),None)
        output.write_text(json.dumps(report,indent=2)+'\n')
    groups=defaultdict(list);sequential=[];entries={}
    for item in data['cases']:
        code=[A.isa.Instr(**ins) for ins in item['code']]
        name=item['category']+'/'+item['name'];entries[name]=item
        if item['category'] in ('baseline','fetch'):sequential.append((name,code,item))
        else:groups[len(code)].append((name,(code,{int(k):v for k,v in item['answers'].items()})))
    save()
    for group in groups.values():
        for i in range(0,len(group),4):
            results,calls=run_batch(vm,group[i:i+4])
            for name,result in results.items():
                item=entries[name]
                if item['fields']:
                    code=[A.isa.Instr(**ins) for ins in item['code']]
                    trace=A.ref_steps(code)
                    for step,fields in item['fields'].items():
                        assert {k:trace[int(step)][k] for k in fields}==fields
                print(name,json.dumps({k:v for k,v in result.items() if k!='program'}),flush=True)
            report['results'].update(results);report['physical_forward_calls']+=calls;save()
    for name,code,item in sequential:
        result=G.run_case(vm,code,max_steps=80,expected_ax=item.get('expected_final_ax'))
        report['results'][name]=result;report['physical_forward_calls']+=result['forwards']
        print(name,json.dumps({k:v for k,v in result.items() if k!='program'}),flush=True);save()
    report['complete']=True;report['selected']=len(data['cases'])
    report['all_exact']=report['passed']==len(data['cases'])
    report['cuda_peak_allocated_bytes']=torch.cuda.max_memory_allocated(args.device) if args.device.startswith('cuda') else None
    save();return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:1');p.add_argument('--report',required=True)
    p.add_argument('--fixtures',default=str(Path(__file__).parents[1]/'docs/results/divide_integrated_regression_fixtures.json'))
    args=p.parse_args();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    raise SystemExit(not run(args)['all_exact'])
