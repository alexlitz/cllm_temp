"""Compiled-circuit CPU gate and genuine token gates for MUL/SHL/SHR.

SHR is arithmetic and the whole unsigned count is used. Counts >=32 collapse
SHL to zero and SHR to the sign fill, matching the canonical minimal runtimes.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import resource
import sys
import time
from types import SimpleNamespace

if os.environ.get('PYTHONHASHSEED') != '0':
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, 'PYTHONHASHSEED':'0'})
os.environ.setdefault('USE_TF','0')
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from c4_min import autonomous_qwen05b as A
from c4_min import validate_autonomous_isa as I
from c4_min import validate_autonomous_qwen05b as G

# Fixed answers are independent of ref_steps and compiled tensor execution.
MUL = [
    (0,0,0),(0xffffffff,0,0),(1,0xffffffff,0xffffffff),
    (0xffffffff,0xffffffff,1),(0x80000000,2,0),(0x7fffffff,2,0xfffffffe),
    (0x10000,0x10000,0),(0xffff,0xffff,0xfffe0001),(0x10001,0x10001,0x20001),
    (15,17,255),(255,257,65535),(65535,65537,0xffffffff),
    (0x80000001,3,0x80000003),(0xfffffffe,0xfffffffe,4),(0x12345678,16,0x23456780),
    (0xaaaaaaaa,3,0xfffffffe),(0x55555555,3,0xffffffff),(0xdeadbeef,1,0xdeadbeef),
    (0xffffffff,0x89abcdef,0x76543211),(0x89abcdef,0xffffffff,0x76543211),
    (0x7fffffff,0x7fffffff,1),
]
SHL = [
    (0,0,0),(0xffffffff,0,0xffffffff),(0x89abcdef,0,0x89abcdef),
    (1,1,2),(0x80000001,1,2),(0x12345678,4,0x23456780),
    (0x12345678,7,0x1a2b3c00),(0x12345678,8,0x34567800),(0x12345678,16,0x56780000),
    (1,15,0x8000),(1,31,0x80000000),(0xffffffff,31,0x80000000),
    (0xffffffff,32,0),(1,33,0),(0x89abcdef,63,0),
    (1,0x10000,0),(0xffffffff,0xffffffff,0),(0xffffffff,256,0),
    (0x80000000,0,0x80000000),(0x80000000,7,0),(0xffffffff,16,0xffff0000),
    (0x89abcdef,3,0x4d5e6f78),(0x10001,15,0x80008000),(0x7fffffff,1,0xfffffffe),
]
SHR = [
    (0,0,0),(0xffffffff,0,0xffffffff),(0x89abcdef,0,0x89abcdef),
    (0x80000000,1,0xc0000000),(0x7fffffff,1,0x3fffffff),(0xffffffff,1,0xffffffff),
    (0x89abcdef,4,0xf89abcde),(0x89abcdef,8,0xff89abcd),(0x89abcdef,16,0xffff89ab),
    (0x80000001,31,0xffffffff),(0x7fffffff,31,0),(1,31,0),
    (0x80000000,32,0xffffffff),(0x7fffffff,32,0),(0xffffffff,33,0xffffffff),
    (0x89abcdef,63,0xffffffff),(0x89abcdef,0x10000,0xffffffff),(0x89abcdef,0xffffffff,0xffffffff),
    (0x7fffffff,0x10000,0),(0x7fffffff,0xffffffff,0),(0x80000000,256,0xffffffff),
    (0x12345678,7,0x2468ac),(0x80010001,15,0xffff0002),(0x80000001,0,0x80000001),
]


def programs():
    cases={}
    for op, rows in (('MUL',MUL),('SHL',SHL),('SHR',SHR)):
        for start in range(0,len(rows),3):
            cases[f'{op.lower()}_{start//3}']=I.binary_program(op,rows[start:start+3])
    return cases


@torch.no_grad()
def cpu_gate():
    """Use the actual FFN compiler, with synthetic AX-marker residual inputs.

    This checks arithmetic/normalization only; it supplies operand bands and
    does not claim to validate token attention. The AR gate supplies that test.
    """
    B=A.Bands()
    specs=defaultdict(list)
    A._wire_arithmetic_ffn(B,lambda layer,*args:specs[layer].append(args))
    layers=[]
    for layer in range(24):
        n=max(1,len(specs[layer]))
        projections={name:SimpleNamespace(weight=torch.zeros(shape)) for name,shape in
            [('gate_proj',(n,896)),('up_proj',(n,896)),('down_proj',(896,n))]}
        layers.append(SimpleNamespace(mlp=SimpleNamespace(**projections)))
    compiler=A.FFN(SimpleNamespace(model=SimpleNamespace(layers=layers)),B)
    for layer,units in specs.items():
        for args in units:
            compiler.unit(layer,*args)
    packed=[]
    for layer,units in sorted(specs.items()):
        if not units:
            continue
        mlp=layers[layer].mlp
        used=((mlp.gate_proj.weight.abs().sum(0)+mlp.up_proj.weight.abs().sum(0))!=0).nonzero().flatten()
        dest=(mlp.down_proj.weight.abs().sum(1)!=0).nonzero().flatten()
        packed.append((used,dest,mlp.gate_proj.weight[:,used],mlp.up_proj.weight[:,used],mlp.down_proj.weight[dest]))
    edge=[0,1,2,15,16,255,256,65535,65536,0x7fffffff,0x80000000,0x80000001,0xfffffffe,0xffffffff,0x89abcdef]
    cases=[(A.isa.MUL,a,b,(a*b)&0xffffffff) for a in edge for b in edge]
    rng=random.Random(0)
    for _ in range(1024):
        a,b=rng.getrandbits(32),rng.getrandbits(32)
        cases.append((A.isa.MUL,a,b,(a*b)&0xffffffff))
    for a in edge:
        for count in list(range(34))+[63,255,256,65536,0xffffffff]:
            cases.append((A.isa.SHL,a,count,0 if count>=32 else (a<<count)&0xffffffff))
            signed=a-2**32 if a&2**31 else a
            cases.append((A.isa.SHR,a,count,(signed>>min(count,32))&0xffffffff))
    started=time.monotonic()
    failures=[]
    margin=1.0
    max_scratch=0.0
    for start in range(0,len(cases),128):
        rows=cases[start:start+128]
        x=torch.zeros(len(rows),896)
        x[:,B.ONE[0]]=1.0
        x[:,B.COMP[0]]=A.NORM_K
        x[:,B.MSEL[0]+5]=1.0
        for index,(op,left,right,_) in enumerate(rows):
            x[index,B.OPB[0]+op]=1.0
            for bit in range(32):
                x[index,B.CMP_STK[0]+bit]=1.5 if (left>>bit)&1 else -1.5
                x[index,B.AZB[0]+bit]=1.5 if (right>>bit)&1 else -1.5
        for used,dest,gate,up,down in packed:
            # Algebraically the stock RMSNorm, with epsilon retained.
            normed=x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)*(A.NORM_K/(896**0.5))
            small=normed[:,used]
            x[:,dest]+=(torch.nn.functional.silu(small@gate.T)*(small@up.T))@down.T
        bits=x[:,B.ARITH_BITS[0]:B.ARITH_BITS[0]+32]
        margin=min(margin,float((bits-.5).abs().min()))
        max_scratch=max(max_scratch,float(x[:,B.MUL_COL[0]:B.MUL_CARRY[0]+8].abs().max()))
        for index,(op,left,right,expected) in enumerate(rows):
            got=sum(int(bits[index,bit]>.5)<<bit for bit in range(32))
            if got!=expected:
                failures.append(dict(op=A.isa.NAMES[op],left=left,right=right,expected=expected,got=got))
    return dict(ok=not failures,cases=len(cases),failures=failures,
                min_bit_margin=margin,max_scaled_scratch=max_scratch,
                arithmetic_ffn_units=compiler.count,seconds=time.monotonic()-started,
                scope='actual FFN compiler with synthetic operands; no attention tested')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--device',default='cuda:1')
    ap.add_argument('--only',nargs='*')
    ap.add_argument('--cpu-only',action='store_true')
    ap.add_argument('--baseline',action='store_true')
    ap.add_argument('--batch-size',type=int,default=4)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    assert 1<=args.batch_size<=4
    torch.set_num_threads(2)
    report=dict(cpu=cpu_gate(),results={},baseline={},physical_instruction_forward_calls=0,
                source_sha256={Path(p).name:hashlib.sha256(Path(p).read_bytes()).hexdigest()
                               for p in (A.__file__,I.__file__,G.__file__,__file__)})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    def save():
        report['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        args.output.write_text(json.dumps(report,indent=2)+'\n')
    save()
    print('cpu',json.dumps(report['cpu']),flush=True)
    assert report['cpu']['ok']
    if args.cpu_only:
        return 0
    cases=programs()
    if args.only:
        assert not set(args.only)-set(cases)
        cases={k:v for k,v in cases.items() if k in args.only}
    for code, answers in cases.values():
        trace=A.ref_steps(code)
        assert {step:trace[step]['ax'] for step in answers}==answers
    started=time.monotonic()
    vm=A.build(device=args.device)
    report.update(parameters=sum(p.numel() for p in vm.model.parameters()),
                  nonzero_parameters=sum(int(torch.count_nonzero(p)) for p in vm.model.parameters()),
                  band_dimensions=vm.B.D,ffn_units=vm.ffn_units,
                  config=vm.model.config.to_dict(),torch_version=torch.__version__,
                  build_seconds=time.monotonic()-started)
    print('build',report['parameters'],report['band_dimensions'],report['ffn_units'],flush=True)
    grouped=defaultdict(list)
    for name,data in cases.items():
        grouped[len(data[0])].append((name,data))
    for entries in grouped.values():
        for start in range(0,len(entries),args.batch_size):
            results,calls=I.run_batch(vm,entries[start:start+args.batch_size])
            report['physical_instruction_forward_calls']+=calls
            for name,result in results.items():
                assert result['prompt_tokens']+result['emitted_tokens']<800
                report['results'][name]=result
                print(name,json.dumps(result),flush=True)
            save()
    if args.baseline:
        for name,code in G.programs().items():
            result=G.run_case(vm,code,max_steps=20,expected_ax=G.EXPECTED_AX.get(name))
            report['baseline'][name]=result
            print('baseline',name,json.dumps(result),flush=True)
            save()
    results=list(report['results'].values())+list(report['baseline'].values())
    passed=sum(r['ok'] for r in results)
    print(f'{passed}/{len(results)} programs token-exact',flush=True)
    return int(passed!=len(results))


if __name__=='__main__':
    raise SystemExit(main())
