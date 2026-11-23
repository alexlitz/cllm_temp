"""Reproducible token-level gates for the autonomous, stock Qwen2 VM.

Run from the worktree with python -u c4_release/c4_min/validate_autonomous_qwen05b.py.
The oracle builds expected tokens only after model execution; it never feeds a
computed state or mask to the model.
"""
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
os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from c4_min import autonomous_qwen05b_normanchor as A


def programs():
    cases = A._programs()
    cases.pop('loop')  # The old entry is explicitly an unfinished placeholder.
    P = A.isa.assemble
    cases.update({
        'halt_only':P([('HALT',0)]),
        'imm_edge':P([('IMM',0xffffffff),('IMM',255),('IMM',0x80000000),('HALT',0)]),
        'sum15':P(sum(([('IMM',n),('PSH',0)] for n in range(1,5)),[])+[('IMM',5)]+[('ADD',0)]*4+[('HALT',0)]),
        'stack_two':P([('IMM',5),('PSH',0),('IMM',7),('PSH',0),('ADD',0),('HALT',0)]),
        'ent_adj':P([('ENT',2),('IMM',9),('ADJ',2),('NOP',0),('HALT',0)]),
        'bnz_taken':P([('IMM',5),('BNZ',3),('IMM',99),('HALT',0)]),
        'bnz_not':P([('IMM',0),('BNZ',4),('IMM',6),('HALT',0),('IMM',9),('HALT',0)]),
        'li_zfod':P([('IMM',0x10004),('LI',0),('HALT',0)]),
        'func_locals':P([('JSR',4),('HALT',0),('NOP',0),('NOP',0),
                         ('ENT',2),('IMM',7),('LEV',0)]),
        'nested_calls':P([('JSR',4),('HALT',0),('NOP',0),('NOP',0),
                         ('ENT',1),('JSR',9),('LEV',0),('NOP',0),('NOP',0),
                         ('ENT',2),('IMM',42),('LEV',0)]),
        'near_miss_zfod':P([('IMM',0x10004),('PSH',0),('IMM',0xdeadbeef),('SI',0),
                            ('IMM',0x10014),('LI',0),('HALT',0)]),
    })
    for address in (0x104, 0x10004, 0x1000004, 0x80000004):
        name=f'address_{address:08x}'
        cases[name]=P([('IMM',4),('PSH',0),('IMM',17),('SI',0),
                       ('IMM',address),('PSH',0),('IMM',93),('SI',0),
                       ('IMM',4),('LI',0),('IMM',address),('LI',0),('HALT',0)])
    cases['latest_write']=P([('IMM',0x10004),('PSH',0),('IMM',17),('SI',0),
                             ('IMM',0x10004),('PSH',0),('IMM',93),('SI',0),
                             ('IMM',0x10004),('LI',0),('HALT',0)])
    cases['wide_word']=P([('IMM',0x12345678),('PSH',0),('IMM',0x89abcdef),('SI',0),
                          ('IMM',0x12345678),('LI',0),('HALT',0)])
    return cases


# Independent expected answers guard against a fixture/oracle agreeing on the
# wrong program (the historical five-push "sum15" fixture computes 19).
EXPECTED_AX = {'halt_only':0, 'sum15':15, 'func':0, 'func_locals':7, 'nested_calls':42,
               'wide_word':0x89abcdef, 'near_miss_zfod':0, 'li_zfod':0,
               'latest_write':93, **{f'address_{a:08x}':93 for a in
                                   (0x104,0x10004,0x1000004,0x80000004)}}


def memory_history_programs():
    """Age a stored word and its adjacent absent address without host state."""
    cases = {}
    for age in (16, 32, 64):
        prefix = [('IMM',0x10004),('PSH',0),('IMM',0xdeadbeef),('SI',0)]
        prefix += [('NOP',0)] * age
        for kind,address in [('present',0x10004),('missing',0x10014)]:
            cases[f'history_{kind}_{age}'] = A.isa.assemble(
                prefix + [('IMM',address),('LI',0),('HALT',0)])
    cases['history_latest_32'] = A.isa.assemble(
        [('IMM',0x10004),('PSH',0),('IMM',17),('SI',0)] + [('NOP',0)]*32 +
        [('IMM',0x10004),('PSH',0),('IMM',0xdeadbeef),('SI',0),
         ('IMM',0x10004),('LI',0),('HALT',0)])
    cases['history_neighbors_32'] = A.isa.assemble(
        [('IMM',0x10004),('PSH',0),('IMM',0xdeadbeef),('SI',0)] + [('NOP',0)]*32 +
        sum(([('IMM',address),('LI',0)] for address in
             (0x10003,0x10005,0x10014,0x10004)),[]) + [('HALT',0)])
    return cases


def frame_tokens(state):
    out=[]
    for name,key in [('PC','pc'),('AX','ax'),('SP','sp'),('BP','bp'),('STK','stk')]:
        out += [A.M_IDS[name]] + [A.T_BYTE((state[key] >> (8*j)) & 255) for j in range(4)]
    memory=state['mrow']
    out.append(A.T_MST if memory else A.T_MNP)
    for value in memory or (0,0):
        out += [A.T_BYTE((value >> (8*j)) & 255) for j in range(4)]
    return out+[A.T_END]


def run_case(vm, code, max_steps, expected_ax=None):
    t0=time.monotonic()
    calls=[]
    original=vm.model.forward
    def guarded(*args, **kwargs):
        assert not args, 'Use named input_ids'
        assert set(kwargs) == {'input_ids','past_key_values','use_cache'}, set(kwargs)
        assert kwargs['input_ids'].dtype == torch.long
        calls.append(kwargs['input_ids'].shape[1])
        return original(**kwargs)
    vm.model.forward=guarded
    try:
        frames, emitted, forwards, halted=A.run_program(vm,code,max_steps=max_steps)
    finally:
        vm.model.forward=original
    reference=A.ref_steps(code,max_steps=max_steps)
    if expected_ax is not None:
        assert reference and reference[-1]['halt'] and reference[-1]['ax']==expected_ax
    expected=sum((frame_tokens(row) for row in reference),[])
    if reference and reference[-1]['halt']:
        expected.append(A.T_HALT)
    different=next((i for i,(x,y) in enumerate(zip(emitted,expected)) if x != y),None)
    if different is None and len(emitted) != len(expected):
        different=min(len(emitted),len(expected))
    assert len(calls)==forwards==len(emitted)
    assert calls[0]==len(A.build_prompt(code)) and all(n==1 for n in calls[1:])
    result=dict(ok=different is None,frames=len(frames),expected_frames=len(reference),
                halted=halted,forwards=forwards,wall_seconds=time.monotonic()-t0,
                prompt_tokens=len(A.build_prompt(code)),emitted_tokens=len(emitted),
                final_ax=A.decode_frame_ids(frames[-1])['AX'] if frames else None,
                program=[{'op':A.isa.NAMES[i.op],'imm':i.imm} for i in code])
    if different is not None:
        step,offset=divmod(different,A.FRAME)
        result['first_bad']=dict(step=step,offset=offset,
            got_token=emitted[different] if different<len(emitted) else None,
            expected_token=expected[different] if different<len(expected) else None,
            got_frame=A.decode_frame_ids(frames[step]) if step<len(frames) else None,
            expected_state=reference[step] if step<len(reference) else None)
    return result


def main():
    global A
    ap=argparse.ArgumentParser()
    ap.add_argument('--device',default='cuda:1')
    ap.add_argument('--only',nargs='*')
    ap.add_argument('--max-steps',type=int,default=32)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--suite',choices=['short','history','all'],default='short')
    ap.add_argument('--model-source',type=Path,
                    help='Load a local historical builder for a source-hashed baseline comparison')
    args=ap.parse_args()
    if args.model_source:
        spec=importlib.util.spec_from_file_location('c4_min.autonomous_qwen05b_baseline',args.model_source)
        A=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=A
        spec.loader.exec_module(A)
    all_cases=programs() if args.suite in ('short','all') else {}
    if args.suite in ('history','all'):
        all_cases.update(memory_history_programs())
    if args.only:
        assert not set(args.only)-set(all_cases),set(args.only)-set(all_cases)
    selected={name:code for name,code in all_cases.items() if not args.only or name in args.only}
    started=time.monotonic()
    vm=A.build(device=args.device)
    cfg=vm.model.config
    assert (cfg.hidden_size,cfg.num_hidden_layers,cfg.num_attention_heads,cfg.num_key_value_heads,
            cfg.intermediate_size,cfg.vocab_size,cfg.rope_theta)==(896,24,14,2,4864,151936,1000000)
    assert vm.model.lm_head.weight.data_ptr()==vm.model.model.embed_tokens.weight.data_ptr()
    sources=[A.__file__,__file__]
    oracle_source=Path(__file__).with_name('byte_memory_oracle.py')
    if oracle_source.exists():
        sources.append(str(oracle_source))
    report={'config':cfg.to_dict(),'band_dimensions':vm.B.D,'ffn_units':vm.ffn_units,
            'parameters':sum(p.numel() for p in vm.model.parameters()),
            'nonzero_parameters':sum(torch.count_nonzero(p).item() for p in vm.model.parameters()),
            'source_sha256':{Path(p).name:hashlib.sha256(Path(p).read_bytes()).hexdigest()
                             for p in sources},
            'torch_version':torch.__version__,
            'scope':'Token-only word-memory programs; not full ISA or unbounded-history conformance.',
            'suite':args.suite,'device':args.device,
            'complete':False,'selected_cases':list(selected),'max_steps':args.max_steps,
            'build_seconds':time.monotonic()-started,'results':{}}
    print('Built',report['parameters'],'parameters;',vm.B.D,'bands; max FFN',max(vm.ffn_units.values()),flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    for name,code in selected.items():
        expected_ax=EXPECTED_AX.get(name)
        if name.startswith('history_'):
            expected_ax=0 if name.startswith('history_missing_') else 0xdeadbeef
        result=run_case(vm,code,args.max_steps,expected_ax)
        report['results'][name]=result
        report['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        args.output.write_text(json.dumps(report,indent=2)+'\n')
        print(name,json.dumps({k:v for k,v in result.items() if k!='program'}),flush=True)
    passed=sum(r['ok'] for r in report['results'].values())
    report['complete']=True
    report['passed']=passed
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(f'{passed}/{len(report["results"])} token-exact; peak RSS {report["peak_rss_mib"]:.0f} MiB',flush=True)
    return int(passed != len(report['results']))


if __name__=='__main__':
    raise SystemExit(main())
