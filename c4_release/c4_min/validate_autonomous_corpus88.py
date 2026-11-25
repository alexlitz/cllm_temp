"""Bounded, denominator-preserving gate for the shipped fp32 88-source sample.

The readiness phase uses CPU references only. Execution requires its saved
manifest, generates with input_ids alone, then computes the comparison trace.
The explicit standalone-noargs adapter accepts only empty-data, no-argument
programs; the package argv/mem_init ABI is separately inventoried, never hidden.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
import types

if os.environ.get('PYTHONHASHSEED') != '0':
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ,'PYTHONHASHSEED':'0'})
for key,value in [('USE_TF','0'),('USE_FLAX','0'),('HF_HUB_OFFLINE','1'),
                  ('OMP_NUM_THREADS','2'),('MKL_NUM_THREADS','2')]:
    os.environ.setdefault(key,value)
ROOT=Path(__file__).resolve().parents[2]
PACKAGE=ROOT/'hf_release/c4-vm-minflop'
SAMPLE=PACKAGE/'tests/corpus_sample.json'
SAMPLE_SHA='e4603b7b6065097e610bed460da276a32d32cfa52ef45de7fd46f076251aa5e4'
COMPILER_SHA='06a9c5e0ca577cca20eaa01a93a12a074183c43a94b3c3e1c4b84a0ccd572640'
FP32_RELEASE='275eaafe2a4317d58326f49c51a7cef0def1242f'
sys.path.insert(0,str(PACKAGE))
sys.path.insert(0,str(ROOT/'c4_release'))
from c4vm_minflop import api as package_api
from c4vm_minflop import abi as package_abi
from c4vm_minflop import compiler32 as compiler
from c4vm_minflop import isa

MASK=0xffffffff
ADAPTER='standalone-noargs-empty-data-v1'
REFERENCE_OPS={isa.IMM,isa.LEA,isa.PSH,isa.ADD,isa.SUB,isa.MUL,isa.DIV,isa.MOD,
               isa.OR,isa.AND,isa.XOR,isa.SHL,isa.SHR,isa.EQ,isa.NE,isa.LT,
               isa.GT,isa.LE,isa.GE,isa.LI,isa.SI,isa.JMP,isa.BZ,isa.BNZ,
               isa.JSR,isa.ENT,isa.ADJ,isa.LEV,isa.NOP,isa.HALT}
IO_OPS={isa.OPEN,isa.READ,isa.CLOS,isa.PRTF,isa.MALC,isa.FREE,isa.MSET,isa.MCMP}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def json_sha(value):
    return sha(json.dumps(value,sort_keys=True,separators=(',',':')).encode())


def source_hashes():
    paths={'sample':SAMPLE,'compiler':Path(compiler.__file__),
           'package_api':Path(package_api.__file__),'package_abi':Path(package_abi.__file__),
           'package_isa':Path(isa.__file__),'validator':Path(__file__)}
    return {key:sha(path.read_bytes()) for key,path in paths.items()}


def load_model_source(path):
    # Snapshot the exact module text before execution, even if a parent branch
    # changes the file during a long gate. No model is built in readiness mode.
    path=path.resolve()
    source=path.read_text()
    name='c4_min._corpus88_checked_vm'
    module=types.ModuleType(name)
    module.__file__=str(path)
    module.__package__='c4_min'
    sys.modules[name]=module
    # Integrated models may import new sibling wiring modules. Search their
    # own package directory first, while this validator's reference stays fixed.
    import c4_min
    if path.parent.name=='c4_min' and str(path.parent) not in c4_min.__path__:
        c4_min.__path__.insert(0,str(path.parent))
    exec(compile(source,str(path),'exec'),module.__dict__)
    dependencies={}
    for name,loaded in list(sys.modules.items()):
        filename=getattr(loaded,'__file__',None)
        if name.startswith('c4_min.') and name!=__name__ and name!=module.__name__ and filename:
            candidate=Path(filename)
            if candidate.suffix=='.py' and candidate.is_file():
                dependencies[name]=dict(path=str(candidate.resolve()),sha256=sha(candidate.read_bytes()))
    # The integrated byte-memory reference may be imported lazily by ref_steps.
    oracle=path.parent/'byte_memory_oracle.py'
    if oracle.is_file():
        dependencies['c4_min.byte_memory_oracle']=dict(path=str(oracle),sha256=sha(oracle.read_bytes()))
    return module,dict(path=str(path),sha256=sha(source.encode()),dependencies=dependencies)


def compile_case(sample):
    words,data=compiler.compile_c(sample['src'],link_stdlib=True)
    # These exact sources do not need stdlib linking. Inspect the compiler's
    # parsed signature rather than guessing from a source-text regex.
    parsed=compiler.Compiler32()
    parsed.compile(sample['src'])
    main_parameters=parsed.function_param_counts.get('main')
    code=package_abi.tag_syscalls([int(w)&255 for w in words],
                                 [int(w)>>8 for w in words],len(words))
    packaged,mem_init=package_api.compile_c(sample['src'])
    program=[dict(op=isa.NAMES.get(i.op,str(i.op)),opcode=i.op,imm=i.imm) for i in code]
    row=dict(id=sample['id'],desc=sample['desc'],source=sample['src'],
             source_sha256=sha(sample['src'].encode()),expected_exit=sample['expected']&MASK,
             adapter=ADAPTER,main_parameters=main_parameters,data_bytes=len(data),
             instructions=len(code),program=program,program_sha256=json_sha(program),
             static_instruction_counts=dict(sorted(Counter(x['op'] for x in program).items())),
             io_instructions=sorted({isa.NAMES[i.op] for i in code if i.op in IO_OPS}),
             package_abi=dict(instructions=len(packaged),stack_top=package_abi.STACK_TOP,
                 initial_memory_cells=len(mem_init),initial_memory_sha256=json_sha(mem_init),
                 initial_memory=sorted(mem_init.items()),
                 autonomous_stock_prompt_blockers=['initial-memory serialization absent',
                     'package SP/BP differ from autonomous seed',
                     'package argc/argv setup is not the standalone adapter']))
    return code,packaged,mem_init,row


# DIV/MOD semantics of the reference.  False: the historical UNSIGNED floor on the
# 32-bit words (what the default 0.5B build and the base frame builds compute).
# True: c4.c's SIGNED truncating division (old/c4_original.c:514-515 on signed ints;
# b == 0 -> 0, INT_MIN / -1 -> INT_MIN, INT_MIN % -1 -> 0), what the signed-divmod
# builds compute (docs/SIGNED_DIVMOD.md).  Default from LLMVM_SIGNED_DIVMOD=1.
SIGNED_DIVMOD = os.environ.get('LLMVM_SIGNED_DIVMOD', '0') == '1'


def sdiv32(left, right):
    """Signed truncating left / right on 32-bit words (word result); 0 if right == 0."""
    if not right:
        return 0
    l = left - 2**32 if left & 2**31 else left
    r = right - 2**32 if right & 2**31 else right
    q = abs(l) // abs(r)
    return (-q if (l < 0) != (r < 0) else q) & MASK


def smod32(left, right):
    """Signed left % right on 32-bit words (sign of the dividend); 0 if right == 0."""
    if not right:
        return 0
    l = left - 2**32 if left & 2**31 else left
    r = abs(l) % abs(right - 2**32 if right & 2**31 else right)
    return (-r if l < 0 else r) & MASK


def reference(code,max_steps,sp_init,mem_init=None,signed_divmod=None):
    """Independent bounded word-state trace for the actual sample's core ISA.

    Unsupported byte/I/O operations get an explicit verdict; this oracle does
    not claim byte-coherent memory or silently delegate those operations.
    """
    sdm=SIGNED_DIVMOD if signed_divmod is None else bool(signed_divmod)
    memory=dict(mem_init or {})
    pc=ax=0
    sp=bp=sp_init&MASK
    trace=[]
    counts=Counter()
    def word(address):
        return memory.get(address&MASK,0)&MASK
    def signed(value):
        return value-2**32 if value&2**31 else value
    for step in range(max_steps):
        if not 0<=pc<len(code):
            return dict(status='pc_out_of_range',steps=len(trace),trace=trace,exit=ax,
                        dynamic_instruction_counts=dict(counts))
        ins=code[pc]
        op,imm=ins.op,ins.imm
        if op not in REFERENCE_OPS:
            return dict(status='unsupported_reference',unsupported_op=isa.NAMES.get(op,str(op)),
                        steps=len(trace),trace=trace,exit=ax,dynamic_instruction_counts=dict(counts))
        counts[isa.NAMES[op]]+=1
        old_pc=pc
        pc+=1
        mrow=None
        if op==isa.IMM:
            ax=imm&MASK
        elif op==isa.LEA:
            ax=(bp+4*imm)&MASK
        elif op==isa.PSH:
            sp=(sp-4)&MASK
            memory[sp]=ax
            mrow=(sp,ax)
        elif op in {isa.ADD,isa.SUB,isa.MUL,isa.DIV,isa.MOD,isa.OR,isa.AND,isa.XOR,
                    isa.SHL,isa.SHR,isa.EQ,isa.NE,isa.LT,isa.GT,isa.LE,isa.GE}:
            left=word(sp)
            sp=(sp+4)&MASK
            right=ax
            if op==isa.ADD: ax=left+right
            elif op==isa.SUB: ax=left-right
            elif op==isa.MUL: ax=left*right
            elif op==isa.DIV: ax=sdiv32(left,right) if sdm else (left//right if right else 0)
            elif op==isa.MOD: ax=smod32(left,right) if sdm else (left%right if right else 0)
            elif op==isa.OR: ax=left|right
            elif op==isa.AND: ax=left&right
            elif op==isa.XOR: ax=left^right
            elif op==isa.SHL: ax=left<<right if right<32 else 0
            elif op==isa.SHR: ax=signed(left)>>min(right,32)
            elif op==isa.EQ: ax=int(left==right)
            elif op==isa.NE: ax=int(left!=right)
            elif op==isa.LT: ax=int(signed(left)<signed(right))
            elif op==isa.GT: ax=int(signed(left)>signed(right))
            elif op==isa.LE: ax=int(signed(left)<=signed(right))
            elif op==isa.GE: ax=int(signed(left)>=signed(right))
            ax&=MASK
        elif op==isa.LI:
            ax=word(ax)
        elif op==isa.SI:
            address=word(sp)
            sp=(sp+4)&MASK
            memory[address]=ax
            mrow=(address,ax)
        elif op==isa.JMP: pc=imm
        elif op==isa.BZ: pc=imm if ax==0 else pc
        elif op==isa.BNZ: pc=imm if ax!=0 else pc
        elif op==isa.JSR:
            sp=(sp-4)&MASK
            memory[sp]=(old_pc+1)&MASK
            mrow=(sp,memory[sp])
            pc=imm
        elif op==isa.ENT:
            sp=(sp-4)&MASK
            memory[sp]=bp
            mrow=(sp,bp)
            bp=sp
            sp=(sp-4*imm)&MASK
        elif op==isa.ADJ: sp=(sp+4*imm)&MASK
        elif op==isa.LEV:
            sp=bp
            bp=word(sp)
            pc=word(sp+4)
            sp=(sp+8)&MASK
        elif op in {isa.NOP,isa.HALT}: pass
        trace.append(dict(pc=pc&MASK,ax=ax,sp=sp,bp=bp,stk=word(sp),mrow=mrow,
                          op=op,halt=int(op==isa.HALT)))
        if op==isa.HALT:
            return dict(status='halted',steps=len(trace),trace=trace,exit=ax,
                        dynamic_instruction_counts=dict(counts))
    return dict(status='reference_timeout',steps=len(trace),trace=trace,exit=ax,
                dynamic_instruction_counts=dict(counts))


def frame_tokens(model_module,state):
    A=model_module
    out=[]
    for name,key in [('PC','pc'),('AX','ax'),('SP','sp'),('BP','bp'),('STK','stk')]:
        out+=[A.M_IDS[name]]+[A.T_BYTE((state[key]>>(8*j))&255) for j in range(4)]
    memory=state['mrow']
    out.append(A.T_MST if memory is not None else A.T_MNP)
    for value in memory if memory is not None else (0,0):
        out+=[A.T_BYTE((value>>(8*j))&255) for j in range(4)]
    return out+[A.T_END]


def compare_tokens(actual,expected):
    bad=next((i for i,(a,b) in enumerate(zip(actual,expected)) if a!=b),None)
    if bad is None and len(actual)!=len(expected):
        bad=min(len(actual),len(expected))
    return dict(exact=bad is None,actual_count=len(actual),expected_count=len(expected),
                actual_sha256=json_sha(actual),expected_sha256=json_sha(expected),
                first_bad=None if bad is None else dict(index=bad,step=bad//35,offset=bad%35,
                    actual=actual[bad] if bad<len(actual) else None,
                    expected=expected[bad] if bad<len(expected) else None))


def cpu_guard_checks(A):
    loop=reference([isa.Instr(isa.JMP,0)],3,A.SP_INIT)
    assert loop['status']=='reference_timeout' and loop['steps']==3
    unknown=reference([isa.Instr(isa.PRTF,0)],3,A.SP_INIT)
    assert unknown['status']=='unsupported_reference'
    stop=reference([isa.Instr(isa.HALT,0)],3,A.SP_INIT)
    expected=frame_tokens(A,stop['trace'][0])+[A.T_HALT]
    assert compare_tokens(expected,expected)['exact']
    assert not compare_tokens(expected[:-1],expected)['exact']
    bad=list(expected)
    bad[26]=A.T_BYTE(1) # A wrong non-store memory field must fail.
    assert not compare_tokens(bad,expected)['exact']
    return dict(bounded_loop=True,unsupported_io=True,exact_stop=True,
                truncated_stop_rejected=True,nonzero_mnp_rejected=True)


def readiness_case(A,code,packaged,mem_init,row,max_steps):
    standalone=reference(code,max_steps,A.SP_INIT)
    packaged_ref=reference(packaged,max_steps,package_abi.STACK_TOP,mem_init)
    oracle_regs,_,runner=package_abi.ref_trace_compiler_abi(packaged,max_steps,b'',mem_init,
                                                          sp_init=package_abi.STACK_TOP)
    row['reference']=dict(status=standalone['status'],steps=standalone['steps'],
        exit=standalone['exit'],dynamic_instruction_counts=standalone['dynamic_instruction_counts'],
        trace_sha256=json_sha(standalone['trace']),initial_sp=A.SP_INIT,
        initial_bp=A.SP_INIT,initial_memory={},stdout_hex='')
    row['package_reference']=dict(status=packaged_ref['status'],steps=packaged_ref['steps'],
        exit=packaged_ref['exit'],shipped_oracle_exit=oracle_regs['ax']&MASK,
        shipped_oracle_stdout_hex=bytes(runner.stdout).hex(),
        caveat='shipped helper does not expose halt/step count; independent bounded trace supplies them')
    row['reference_expected_pass']=(standalone['status']==packaged_ref['status']=='halted'
        and standalone['exit']==packaged_ref['exit']==(oracle_regs['ax']&MASK)==row['expected_exit']
        and not runner.stdout)
    row['expected_emitted_tokens']=35*standalone['steps']+1 if standalone['status']=='halted' else None
    row['prompt_tokens']=len(A.build_prompt(code))
    row['expected_total_positions']=(row['prompt_tokens']+row['expected_emitted_tokens']
                                     if row['expected_emitted_tokens'] is not None else None)


def blockers(A,code,row,max_context,max_steps):
    reasons=[]
    if row['main_parameters']!=0 or row['data_bytes']:
        reasons.append(dict(kind='unsupported_adapter',main_parameters=row['main_parameters'],
                            data_bytes=row['data_bytes']))
    missing=sorted({i.op for i in code}-set(A.OPS_WIRED))
    if missing: reasons.append(dict(kind='unsupported_isa',ops=[isa.NAMES.get(i,str(i)) for i in missing]))
    if row['io_instructions']: reasons.append(dict(kind='unsupported_io',ops=row['io_instructions']))
    ref=row.get('reference',{})
    if ref.get('status')!='halted': reasons.append(dict(kind='reference_timeout' if ref.get('status')=='reference_timeout' else 'unsupported_reference'))
    elif not row.get('reference_expected_pass'): reasons.append(dict(kind='reference_mismatch'))
    if ref.get('initial_sp')!=A.SP_INIT: reasons.append(dict(kind='seed_mismatch'))
    if ref.get('steps',0)>max_steps: reasons.append(dict(kind='step_budget',steps=ref['steps']))
    total=row.get('expected_total_positions')
    if total is not None and total>max_context:
        reasons.append(dict(kind='context_budget',positions=total,limit=max_context))
    if len(code)>256:
        reasons.append(dict(kind='unverified_fetch_extent',instructions=len(code)))
    return reasons


def group_batches(entries,batch_size):
    """Group equal prompt lengths, preserving corpus order within each bucket."""
    groups=defaultdict(list)
    for row in entries:
        groups[row['prompt_tokens']].append(row)
    return [rows[start:start+batch_size] for rows in groups.values()
            for start in range(0,len(rows),batch_size)]


def run_token_batch(A,model,prompts,token_limits,max_seconds,total_token_budget,clock=time.monotonic):
    """Only emitted HALT or explicit budgets stop a checked stream.

    Finished members continue feeding their OWN argmax outputs until the last
    member terminates. Their later outputs are not part of the checked prefix.
    No padding, masks, oracle lengths, or reference state enter the forward.
    The wall watchdog is checked between forwards; one in-flight forward can
    finish after its deadline. That observed overrun is recorded separately
    from token correctness, without discarding an otherwise complete HALT.
    """
    import torch
    from transformers import DynamicCache
    batch=len(prompts)
    assert 1<=batch<=4 and len(token_limits)==batch
    assert len({len(prompt) for prompt in prompts})==1
    assert all(limit>0 for limit in token_limits)
    device=next(model.parameters()).device
    cache=DynamicCache()
    ids=torch.tensor(prompts,dtype=torch.long,device=device)
    streams=[[] for _ in prompts]
    termination=[None]*batch
    finished_seconds=[None]*batch
    shapes=[]
    attempted_shapes=[]
    produced_steps=0
    execution_error=None
    started=clock()
    original=model.forward
    def guarded(*args,**kwargs):
        assert not args and set(kwargs)=={'input_ids','past_key_values','use_cache'}
        assert kwargs['input_ids'].dtype==torch.long and kwargs['use_cache'] is True
        shape=list(kwargs['input_ids'].shape)
        assert shape==[batch,len(prompts[0]) if not attempted_shapes else 1]
        attempted_shapes.append(shape)
        result=original(**kwargs)
        shapes.append(shape)
        return result
    model.forward=guarded
    checked_tokens=0
    try:
        with torch.no_grad():
            while True:
                elapsed=clock()-started
                for index,stream in enumerate(streams):
                    if termination[index] is None:
                        if len(stream)>=token_limits[index]:
                            termination[index]='token_budget'
                            finished_seconds[index]=elapsed
                        elif elapsed>=max_seconds:
                            termination[index]='wall_timeout'
                            finished_seconds[index]=elapsed
                active=[i for i,status in enumerate(termination) if status is None]
                if not active:
                    break
                if checked_tokens+len(active)>total_token_budget:
                    for index in active:
                        termination[index]='total_token_budget'
                        finished_seconds[index]=elapsed
                    break
                out=model(input_ids=ids,past_key_values=cache,use_cache=True)
                ids=out.logits[:,-1].argmax(dim=-1,keepdim=True)
                values=ids[:,0].tolist()
                produced_steps+=1
                observed_at=clock()-started
                for index in active:
                    streams[index].append(values[index])
                    checked_tokens+=1
                    if values[index]==A.T_HALT:
                        termination[index]='halt'
                        finished_seconds[index]=observed_at
    except Exception as exc:
        # Keep already checked prefixes, including members that finished
        # successfully before another member's batch forward failed.
        execution_error=f'{type(exc).__name__}: {exc}'
        elapsed=clock()-started
        for index in range(batch):
            if termination[index] is None:
                termination[index]='execution_error'
                finished_seconds[index]=elapsed
    finally:
        model.forward=original
    shared=dict(physical_forward_calls=len(shapes),
        attempted_physical_forward_calls=len(attempted_shapes),
        failed_physical_forward_calls=len(attempted_shapes)-len(shapes),batch_size=batch,
        prefill_input_shape=shapes[0] if shapes else None,decode_input_shape=[batch,1],
        decode_forward_calls=max(0,len(shapes)-1),forward_guard_passed=True,
        wall_seconds=clock()-started,checked_prefix_tokens=checked_tokens,
        total_lane_outputs=produced_steps*batch,wall_watchdog='between_forwards')
    shared['wall_budget_overrun_seconds']=max(0.0,shared['wall_seconds']-max_seconds)
    if execution_error is not None:
        shared['execution_error']=execution_error
    results=[]
    for index,stream in enumerate(streams):
        results.append(dict(termination=termination[index],emitted_prefix_tokens=len(stream),
            prefix_forward_calls=len(stream),shared_batch_forward_calls=len(shapes),
            post_termination_forward_calls=len(shapes)-len(stream),
            token_limit=token_limits[index],max_seconds=max_seconds,
            prefix_wall_seconds=finished_seconds[index],
            prefix_wall_budget_overrun_seconds=max(0.0,finished_seconds[index]-max_seconds),
            batch_wall_seconds=shared['wall_seconds'],**{
                key:shared[key] for key in ('batch_size','prefill_input_shape','decode_input_shape',
                                           'forward_guard_passed')}))
        if termination[index]=='execution_error':
            results[-1]['error']=execution_error
    return streams,results,shared


def finish_case(A,code,max_steps,expected_exit,emitted,execution):
    """Compare only after generation; a completed member survives peer errors."""
    ref=reference(code,max_steps,A.SP_INIT)
    expected=[token for state in ref['trace'] for token in frame_tokens(A,state)]
    if ref['status']=='halted':
        expected.append(A.T_HALT)
    comparison=compare_tokens(emitted,expected)
    verdict=('pass' if execution['termination']=='halt' and comparison['exact']
             and ref['status']=='halted' and ref['exit']==expected_exit else
             'execution_error' if execution['termination']=='execution_error' else
             'timeout' if execution['termination'] in ('token_budget','wall_timeout','total_token_budget')
             else 'token_mismatch')
    result=dict(execution=execution,token_comparison=comparison,emitted_ids=emitted,verdict=verdict)
    if execution.get('error'):
        result['error']=execution['error']
    return result


def summarize(report):
    rows=report['programs']
    counts=Counter(row['verdict'] for row in rows)
    missing=Counter(op for row in rows for reason in row.get('blockers',[])
                    if reason['kind']=='unsupported_isa' for op in reason['ops'])
    totals=[r['expected_total_positions'] for r in rows if r.get('expected_total_positions') is not None]
    steps=[r['reference']['steps'] for r in rows if r.get('reference',{}).get('status')=='halted']
    core=[r for r in rows if r.get('reference',{}).get('status')=='halted'
          and not {'DIV','MOD'}&r.get('static_instruction_counts',{}).keys()]
    return dict(denominator=88,recorded=len(rows),selected=sum(r['selected'] for r in rows),
        non_divmod_programs=len(core),non_divmod_expected_frames=sum(r['reference']['steps'] for r in core),
        non_divmod_expected_forwards=sum(r['expected_emitted_tokens'] for r in core),
        model_passes=counts['pass'],verdict_counts=dict(counts),missing_isa_program_counts=dict(missing),
        reference_expected_passes=sum(r.get('reference_expected_pass',False) for r in rows),
        expected_steps_min=min(steps) if steps else None,expected_steps_max=max(steps) if steps else None,
        expected_positions_min=min(totals) if totals else None,expected_positions_max=max(totals) if totals else None,
        context_eligible_counts={str(limit):sum(t<=limit for t in totals)
                                for limit in (800,2048,3072,4096,8192,16384,32768)},
        checked_model_prefix_tokens=sum(r.get('execution',{}).get('emitted_prefix_tokens',0) for r in rows),
        physical_model_forward_calls=sum(b['physical_forward_calls'] for b in report.get('batches',[])),
        attempted_physical_model_forward_calls=sum(b.get('attempted_physical_forward_calls',b['physical_forward_calls'])
                                                   for b in report.get('batches',[])))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--phase',choices=['readiness','execute'],default='readiness')
    ap.add_argument('--readiness-report',type=Path)
    ap.add_argument('--model-source',type=Path,default=Path(__file__).with_name('autonomous_qwen05b.py'))
    ap.add_argument('--device',default='cuda:1')
    ap.add_argument('--batch-size',type=int,default=4)
    ap.add_argument('--only',type=int,nargs='*')
    ap.add_argument('--max-steps',type=int,default=10000)
    ap.add_argument('--max-context-tokens',type=int)
    ap.add_argument('--total-token-budget',type=int,default=20000)
    ap.add_argument('--max-seconds-per-case',type=float,default=180)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    if args.max_context_tokens is None:
        if args.phase=='execute':
            ap.error('execute requires an explicit --max-context-tokens budget')
        args.max_context_tokens=800
    assert 1<=args.max_steps<=100000 and args.max_context_tokens>=80
    assert args.total_token_budget>0 and args.max_seconds_per_case>0
    assert 1<=args.batch_size<=4
    hashes=source_hashes()
    assert hashes['sample']==SAMPLE_SHA and hashes['compiler']==COMPILER_SHA
    samples=json.loads(SAMPLE.read_text())
    assert len(samples)==88 and len({p['id'] for p in samples})==88
    if args.only is not None: assert not set(args.only)-{p['id'] for p in samples}
    A,model_source=load_model_source(args.model_source)
    import torch
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    report=dict(phase=args.phase,adapter=ADAPTER,source_sha256=hashes,model_source=model_source,
        provenance=dict(fp32_release_commit=FP32_RELEASE,
            fp32_sample_path='hf_release/c4-vm-minflop-fp32/tests/corpus_sample.json',
            fp32_compiler_path='hf_release/c4-vm-minflop-fp32/c4vm_minflop_fp32/compiler32.py',
            note='sample and compiler byte-identical to the canonical fp64 package copies'),
        limits=dict(max_steps=args.max_steps,max_context_tokens=args.max_context_tokens,
                    total_token_budget=args.total_token_budget,max_seconds_per_case=args.max_seconds_per_case,
                    batch_size=args.batch_size),
        selected_ids=[p['id'] for p in samples if args.only is None or p['id'] in args.only],
        programs=[],batches=[])
    if args.phase=='readiness':
        report['guard_checks']=cpu_guard_checks(A)
    previous={}
    if args.phase=='execute':
        if args.readiness_report is None: ap.error('execute requires a separate --readiness-report')
        prior=json.loads(args.readiness_report.read_text())
        assert prior['phase']=='readiness' and prior['source_sha256']==hashes
        assert prior['summary']['denominator']==88 and len(prior['programs'])==88
        previous={r['id']:r for r in prior['programs']}
        report['guard_checks']=prior['guard_checks']
        report['readiness_manifest']=dict(path=str(args.readiness_report.resolve()),sha256=sha(args.readiness_report.read_bytes()))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    def save():
        report['summary']=summarize(report)
        report['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        assert report['peak_rss_mib']<8192
        if 'model' in report and str(args.device).startswith('cuda'):
            report['peak_gpu_allocated_mib']=torch.cuda.max_memory_allocated(args.device)/2**20
            report['peak_gpu_reserved_mib']=torch.cuda.max_memory_reserved(args.device)/2**20
        args.output.write_text(json.dumps(report,indent=2)+'\n')
    compiled={}
    for sample in samples:
        selected=args.only is None or sample['id'] in args.only
        try:
            code,packaged,mem_init,row=compile_case(sample)
            compiled[row['id']]=code
            if args.phase=='readiness':
                readiness_case(A,code,packaged,mem_init,row,args.max_steps)
            else:
                old=previous[row['id']]
                assert old['program_sha256']==row['program_sha256'] and old['source_sha256']==row['source_sha256']
                for key in ('reference','package_reference','reference_expected_pass','expected_emitted_tokens',
                            'prompt_tokens','expected_total_positions'):
                    row[key]=old[key]
                assert row['prompt_tokens']==len(A.build_prompt(code))
            row['blockers']=blockers(A,code,row,args.max_context_tokens,args.max_steps)
            kinds={reason['kind'] for reason in row['blockers']}
            row['verdict']=('not_selected' if not selected else
                'reference_timeout' if 'reference_timeout' in kinds else
                'reference_mismatch' if 'reference_mismatch' in kinds else
                'unsupported' if kinds-{'context_budget','step_budget'} else
                'not_run_context_budget' if 'context_budget' in kinds else
                'not_run_step_budget' if 'step_budget' in kinds else
                'ready' if args.phase=='readiness' else 'pending')
        except Exception as exc:
            row=dict(id=sample['id'],desc=sample['desc'],source=sample['src'],selected=selected,
                     verdict='compile_or_reference_error',error=f'{type(exc).__name__}: {exc}')
        row['selected']=selected
        report['programs'].append(row)
    save()
    assert len(report['programs'])==88
    eligible=[r for r in report['programs'] if r['verdict'] in ('ready','pending')]
    planned=group_batches(eligible,args.batch_size)
    report['batch_plan']=dict(batch_size=args.batch_size,batch_count=len(planned),
        grouping='equal prompt length, corpus order within each bucket',
        planned_physical_forward_calls=sum(max(r['expected_emitted_tokens'] for r in batch) for batch in planned),
        expected_checked_prefix_tokens=sum(r['expected_emitted_tokens'] for r in eligible),
        planned_total_lane_outputs=sum(len(batch)*max(r['expected_emitted_tokens'] for r in batch) for batch in planned),
        reference_lengths_used_only_for_planning=True,
        batches=[dict(ids=[r['id'] for r in batch],prompt_tokens=batch[0]['prompt_tokens'],
                      expected_physical_calls=max(r['expected_emitted_tokens'] for r in batch)) for batch in planned])
    save()
    if args.phase=='execute' and eligible:
        try:
            vm=A.build(device=args.device)
        except Exception as exc:
            report['model_build_error']=f'{type(exc).__name__}: {exc}'
            for row in eligible:
                row['verdict']='model_build_error'
            save()
            print(json.dumps(report['summary'],indent=2),flush=True)
            return 1
        dtype_counts=Counter()
        for parameter in vm.model.parameters():
            dtype_counts[str(parameter.dtype)]+=parameter.numel()
        report['model']=dict(config=vm.model.config.to_dict(),
            parameters=sum(dtype_counts.values()),
            parameter_dtype_counts=dict(dtype_counts),
            parameter_devices=sorted({str(p.device) for p in vm.model.parameters()}),
            band_dimensions=vm.B.D,ffn_units=vm.ffn_units,
            actual_parameter_dtypes=sorted(dtype_counts),tf32=False,
            composition=getattr(vm,'composition',None),
            phase_compensation=getattr(vm,'phase_compensation',None),
            parking_phase=getattr(vm,'parking_phase',None))
        spent=0
        for batch_index,entries in enumerate(planned):
            if spent>=args.total_token_budget:
                for row in entries:
                    row['verdict']='not_run_total_budget'
                save()
                continue
            prompts=[A.build_prompt(compiled[row['id']]) for row in entries]
            # Bounds are declared constants, independent of reference lengths.
            limits=[min(35*args.max_steps+1,args.max_context_tokens-len(prompt)) for prompt in prompts]
            try:
                streams,executions,shared=run_token_batch(A,vm.model,prompts,limits,
                    args.max_seconds_per_case,args.total_token_budget-spent)
            except Exception as exc:
                for row in entries:
                    row['verdict']='execution_error'
                    row['error']=f'{type(exc).__name__}: {exc}'
                for remaining in eligible:
                    if remaining['verdict']=='pending':
                        remaining['verdict']='not_run_after_execution_error'
                save()
                break
            shared.update(index=batch_index,ids=[row['id'] for row in entries])
            report['batches'].append(shared)
            spent+=shared['checked_prefix_tokens']
            for row,emitted,execution in zip(entries,streams,executions):
                # Independent reference executes only AFTER batch generation.
                execution=dict(batch_index=batch_index,**execution)
                row.update(finish_case(A,compiled[row['id']],args.max_steps,
                                       row['expected_exit'],emitted,execution))
                print(row['id'],row['desc'],row['verdict'],flush=True)
            if shared.get('execution_error'):
                for remaining in eligible:
                    if remaining['verdict']=='pending':
                        remaining['verdict']='not_run_after_execution_error'
                save()
                break
            save()
    save()
    print(json.dumps(report['summary'],indent=2),flush=True)
    print(f"{report['summary']['model_passes']}/88 model passes; phase={args.phase}",flush=True)
    if args.phase=='readiness':
        return int(report['summary']['reference_expected_passes']!=88)
    return int(report['summary']['model_passes']!=88)


if __name__=='__main__':
    raise SystemExit(main())
