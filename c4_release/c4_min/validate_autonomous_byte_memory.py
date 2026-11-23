"""Bounded, genuine token-loop gates for byte-coherent memory.

Expected state is calculated only after model execution by the independent
CPU byte-memory oracle. Literal answers also guard fixture/oracle mistakes.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

if os.environ.get('PYTHONHASHSEED') != '0':
    os.execve(sys.executable,[sys.executable,*sys.argv],{**os.environ,'PYTHONHASHSEED':'0'})
os.environ.setdefault('USE_TF','0')
os.environ.setdefault('USE_FLAX','0')
os.environ.setdefault('HF_HUB_OFFLINE','1')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from c4_min import autonomous_qwen05b as A
from c4_min import byte_memory_oracle as O
from c4_min import validate_autonomous_isa as I
from c4_min import validate_autonomous_qwen05b as G


def store(address,value,op='SI'):
    return [('IMM',address),('PSH',0),('IMM',value),(op,0)]


def programs():
    cases={}
    def add(name,body,answers,fields=None):
        cases[name]=(A.isa.assemble(body+[('HALT',0)]),answers,fields or {})
    add('unaligned_left',store(0x10003,0x11223344)+[('IMM',0x10002),('LI',0)],{5:0x22334400})
    add('unaligned_right',store(0x10003,0x11223344)+[('IMM',0x10004),('LI',0)],{5:0x00112233})
    add('sc_patch_word',store(0x10004,0x11223344)+store(0x10005,0xffffff80,'SC')+
        [('IMM',0x10004),('LI',0)],{9:0x11228044})
    add('word_to_lc',store(0x10004,0x81abcdef)+[('IMM',0x10007),('LC',0)],{5:0xffffff81})
    add('sc_to_li',store(0x10006,0x5a,'SC')+[('IMM',0x10004),('LI',0)],{5:0x005a0000})
    add('overlap_words',store(0x10004,0x11223344)+store(0x10006,0xaabbccdd)+
        [('IMM',0x10004),('LI',0)],{9:0xccdd3344})
    add('wrap_word',store(0xffffffff,0x44332211)+[('IMM',0),('LI',0)],{5:0x00443322})
    add('wrap_patch',store(0xffffffff,0x44332211)+store(0,0xaa,'SC')+
        [('IMM',0xffffffff),('LI',0)],{9:0x4433aa11})
    for name,address,value,op,want in (
        ('forward_si_exact',0x10000,0x11223344,'SI',0x11223344),
        ('forward_si_overlap',0xffff,0x11223344,'SI',0x00112233),
        ('forward_sc_overlap',0x10001,0x80,'SC',0x00008000)):
        add(name,store(address,value,op),{3:value},{3:{'sp':0x10000,'stk':want}})
    for value,want in ((0x7f,0x7f),(0x80,0xffffff80),(0xff,0xffffffff)):
        add(f'lc_{value:02x}',store(0x10004,value,'SC')+[('IMM',0x10004),('LC',0)],{5:want})
    add('lc_absent',[('IMM',0x10004),('LC',0)],{1:0})
    add('ent_wrap_zero',[('ENT',0x40000000)],{0:0},{0:{'sp':0xfffc,'bp':0xfffc,'stk':0x10000}})
    for name,old,new in (('word_ones_to_zero',0xffffffff,0),('word_zero_to_ones',0,0xffffffff)):
        add(name,store(0x10004,old)+store(0x10004,new)+
            [('IMM',0x10004),('LI',0)],{9:new})
    for name,old,byte,want in (('byte_ones_to_zero',0xffffffff,0,0xffff00ff),
                              ('byte_zero_to_ones',0,0xff,0x0000ff00)):
        add(name,store(0x10004,old)+store(0x10005,byte,'SC')+
            [('IMM',0x10004),('LI',0)],{9:want})

    # Compiled var_update sources325/326: SI pops into the existing local
    # slot it overwrites. The original failure affected only that frame's STK.
    for increment in (7,28):
        code=[('JSR',3),('HALT',0),('NOP',0),('ENT',1),('LEA',-1),('PSH',0),
              ('IMM',50),('SI',0),('LEA',-1),('PSH',0),('LEA',-1),('LI',0),
              ('PSH',0),('IMM',increment),('ADD',0),('SI',0),('LEA',-1),
              ('LI',0),('HALT',0)]
        cases[f'compiled_slot_update_{increment}']=(A.isa.assemble(code),
            {13:50+increment,16:50+increment},
            {13:{'sp':0xfff4,'stk':50+increment,'mrow':(0xfff4,50+increment)}})
    for name,old,new in (('forward_existing_zero_to_ones',0,0xffffffff),
                         ('forward_existing_ones_to_zero',0xffffffff,0)):
        add(name,store(0x10000,old)+store(0x10000,new),{7:new},
            {7:{'sp':0x10000,'stk':new}})
    for name,address,value,op,want in (
        ('forward_existing_si_left',0xffff,0x11223344,'SI',0x88112233),
        ('forward_existing_si_right',0x10001,0x11223344,'SI',0x22334455),
        ('forward_existing_sc_middle',0x10001,0xaa,'SC',0x8877aa55)):
        add(name,store(0x10000,0x88776655)+store(address,value,op),{7:value},
            {7:{'sp':0x10000,'stk':want}})
    return cases


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--device',default='cuda:1')
    ap.add_argument('--only',nargs='*')
    ap.add_argument('--batch-size',type=int,default=4)
    ap.add_argument('--baseline',action='store_true')
    ap.add_argument('--history',action='store_true',help='Also run all eight finite-memory history fixtures')
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    assert 1<=args.batch_size<=4
    torch.set_num_threads(2)
    cases=programs()
    if args.only:
        assert not set(args.only)-set(cases)
        cases={k:v for k,v in cases.items() if k in args.only}
    selected_byte_cases=list(cases)
    history_cases=[]
    if args.history:
        for name,code in G.memory_history_programs().items():
            answer=0 if name.startswith('history_missing_') else 0xdeadbeef
            cases[name]=(code,{len(code)-1:answer},{})
            history_cases.append(name)
    started=time.monotonic()
    vm=A.build(device=args.device)
    cfg=vm.model.config
    assert (cfg.hidden_size,cfg.num_hidden_layers,cfg.intermediate_size,cfg.num_attention_heads,
            cfg.num_key_value_heads,cfg.vocab_size,cfg.rope_theta)==(896,24,4864,14,2,151936,1000000)
    assert vm.model.lm_head.weight.data_ptr()==vm.model.model.embed_tokens.weight.data_ptr()
    report=dict(scope='Finite short-program byte-memory gate; no full ISA or unbounded-history claim.',
                source_sha256={Path(p).name:hashlib.sha256(Path(p).read_bytes()).hexdigest()
                               for p in (A.__file__,O.__file__,I.__file__,G.__file__,__file__)},
                device=args.device,torch_version=torch.__version__,config=cfg.to_dict(),
                parameters=sum(p.numel() for p in vm.model.parameters()),band_dimensions=vm.B.D,
                ffn_units=vm.ffn_units,build_seconds=time.monotonic()-started,
                selected_cases=list(cases),selected_byte_cases=selected_byte_cases,
                selected_history_cases=history_cases,results={},baseline={},complete=False)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    def save():
        report['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        assert report['peak_rss_mib']<8192
        args.output.write_text(json.dumps(report,indent=2)+'\n')
    save()
    print('build',report['parameters'],vm.B.D,max(vm.ffn_units.values()),flush=True)
    groups=defaultdict(list)
    for name,(code,answers,fields) in cases.items():
        groups[len(code)].append((name,(code,answers)))
    for group in groups.values():
        for start in range(0,len(group),args.batch_size):
            batch=group[start:start+args.batch_size]
            results,calls=I.run_batch(vm,batch)
            for name,result in results.items():
                code,answers,fields=cases[name]
                trace=O.byte_ref_steps(code)
                for step,expected in fields.items():
                    assert {k:trace[step][k] for k in expected}==expected
                result['literal_state_answers']=fields
                report['results'][name]=result
                print(name,json.dumps({k:v for k,v in result.items() if k!='program'}),flush=True)
            save()
    if args.baseline:
        for name,code in G.programs().items():
            report['baseline'][name]=G.run_case(vm,code,20,G.EXPECTED_AX.get(name))
            print('baseline',name,report['baseline'][name]['ok'],flush=True)
            save()
    all_results=[*report['results'].values(),*report['baseline'].values()]
    report['complete']=True
    report['passed']=sum(r['ok'] for r in all_results)
    report['total']=len(all_results)
    report['wall_seconds']=time.monotonic()-started
    save()
    print(f"{report['passed']}/{report['total']} exact",flush=True)
    return int(report['passed']!=report['total'])

if __name__=='__main__':
    raise SystemExit(main())
