"""Bounded true-token probes across the old 8-bit instruction-fetch alias."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time

if os.environ.get('PYTHONHASHSEED') != '0':
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, 'PYTHONHASHSEED':'0'})
os.environ.setdefault('USE_TF','0')
os.environ.setdefault('HF_HUB_OFFLINE','1')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import torch
from c4_min import autonomous_qwen05b as A
from c4_min import validate_autonomous_qwen05b as G


def programs():
    cases={}
    for target in (256,511,767):
        code=[('NOP',0)]*(target+2)
        code[0]=('JMP',target)
        code[target]=('IMM',0x12345678)
        code[target+1]=('HALT',0)
        cases[f'jump_{target}']=(A.isa.assemble(code),0x12345678)
    code=[('NOP',0)]*258
    code[0]=('JMP',254)
    code[254:]=[('IMM',0x11111111),('IMM',0x22222222),('IMM',0x33333333),('HALT',0)]
    cases['cross_255']=(A.isa.assemble(code),0x33333333)
    code=[('NOP',0)]*259
    code[0]=('JSR',256); code[1]=('HALT',0)
    code[256:]=[('ENT',0),('IMM',42),('LEV',0)]
    cases['call_256']=(A.isa.assemble(code),42)
    code=[('NOP',0)]*257
    code[0]=('JMP',256); code[256]=('BZ',5)
    code[5:7]=[('IMM',0x89abcdef),('HALT',0)]
    cases['back_branch_256']=(A.isa.assemble(code),0x89abcdef)
    return cases


def main():
    global A
    ap=argparse.ArgumentParser()
    ap.add_argument('--device',default='cuda:1')
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--only',nargs='+')
    ap.add_argument('--model-source',type=Path)
    args=ap.parse_args()
    if args.model_source:
        spec=importlib.util.spec_from_file_location('c4_min.fetch_baseline',args.model_source)
        A=importlib.util.module_from_spec(spec); sys.modules[spec.name]=A
        spec.loader.exec_module(A); G.A=A
    cases=programs()
    if args.only:
        assert not set(args.only)-set(cases)
        cases={k:v for k,v in cases.items() if k in args.only}
    torch.set_num_threads(2)
    started=time.monotonic(); vm=A.build(device=args.device)
    report=dict(complete=False,selected_cases=list(cases),device=args.device,max_steps=8,
        config=vm.model.config.to_dict(),parameters=sum(p.numel() for p in vm.model.parameters()),
        nonzero_parameters=sum(int(torch.count_nonzero(p)) for p in vm.model.parameters()),
        band_dimensions=vm.B.D,ffn_units=vm.ffn_units,build_seconds=time.monotonic()-started,
        source_sha256={str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest()
                       for p in (A.__file__,G.__file__,__file__)},results={})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    def save():
        report['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        args.output.write_text(json.dumps(report,indent=2)+'\n')
    save()
    for name,(code,answer) in cases.items():
        result=G.run_case(vm,code,max_steps=8,expected_ax=answer)
        report['results'][name]=result; save()
        print(name,json.dumps({k:v for k,v in result.items() if k!='program'}),flush=True)
    report['complete']=True
    report['passed']=sum(r['ok'] for r in report['results'].values()); save()
    print(f'{report["passed"]}/{len(cases)} token-exact',flush=True)
    return int(report['passed']!=len(cases))


if __name__=='__main__':
    raise SystemExit(main())
