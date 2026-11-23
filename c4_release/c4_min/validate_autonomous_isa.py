"""Strict token gates for signed comparisons, 32-bit bitwise operations and LEA.

Every fixture has independently specified answers. Three operand pairs per
program keep the longest prompt plus trace below the checkpoint's 800-token
regime. This is an instruction subset gate, not full ISA/corpus conformance.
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
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, 'PYTHONHASHSEED':'0'})
os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from c4_min import autonomous_qwen05b as A
from c4_min import validate_autonomous_qwen05b as G


# Third column is the independently specified signed ordering of left/right.
COMPARISONS = [
    (0, 0, 0), (0, 1, -1), (1, 0, 1),
    (0xffffffff, 0xffffffff, 0), (0x89abcdef, 0x89abcdef, 0),
    (0x00ffffff, 0x01000000, -1),
    (0x7fffffff, 0x80000000, 1), (0x80000000, 0x7fffffff, -1),
    (0x80000000, 0x80000001, -1),
    (0xfffffffe, 0xffffffff, -1), (0x12345678, 0x13345678, -1),
    (0x12345678, 0x12345679, -1),
    (0x12345678, 0x12345778, -1), (0x12345678, 0x12355678, -1),
    (0x80000001, 0x80000000, 1),
]

# left, right, OR, AND, XOR; expected values are constants, not oracle results.
BITWISE = [
    (0, 0, 0, 0, 0),
    (0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0),
    (0xaaaaaaaa, 0x55555555, 0xffffffff, 0, 0xffffffff),
    (0x80000001, 0x7ffffffe, 0xffffffff, 0, 0xffffffff),
    (0x89abcdef, 0xf0f0f0f0, 0xf9fbfdff, 0x80a0c0e0, 0x795b3d1f),
    (0x12345678, 0xff00ff00, 0xff34ff78, 0x12005600, 0xed34a978),
    (0xffffffff, 0, 0xffffffff, 0, 0xffffffff),
]


def programs():
    cases = {}
    for op in ('EQ', 'NE', 'LT', 'GT', 'LE', 'GE'):
        rows = [(a, b, int({'EQ':r == 0, 'NE':r != 0, 'LT':r < 0,
                           'GT':r > 0, 'LE':r <= 0, 'GE':r >= 0}[op]))
                for a, b, r in COMPARISONS]
        for start in range(0, len(rows), 3):
            cases[f'cmp_{op.lower()}_{start//3}'] = binary_program(op, rows[start:start+3])
    for index, op in enumerate(('OR', 'AND', 'XOR'), 2):
        rows = [(row[0], row[1], row[index]) for row in BITWISE]
        for start in range(0, len(rows), 3):
            cases[f'bit_{op.lower()}_{start//3}'] = binary_program(op, rows[start:start+3])
    for name, instructions, answers in (
        ('lea_zero', [('LEA',0),('HALT',0)], {0:0x10000}),
        ('lea_negative', [('LEA',-1),('HALT',0)], {0:0xfffc}),
        ('lea_wrap', [('LEA',0x3fffffff),('HALT',0)], {0:0xfffc}),
        ('lea_high', [('LEA',0x20000000),('HALT',0)], {0:0x80010000}),
        ('lea_locals', [('ENT',2),('LEA',2),('HALT',0)], {1:0x10004}),
    ):
        cases[name] = A.isa.assemble(instructions), answers
    return cases


def binary_program(op, rows):
    instructions = []
    for left, right, expected in rows:
        instructions += [('IMM', left), ('PSH', 0), ('IMM', right), (op, 0)]
    return A.isa.assemble(instructions + [('HALT', 0)]), {4*i+3:r[2] for i,r in enumerate(rows)}


@torch.no_grad()
def run_batch(vm, entries):
    """Equal-length programs: standard batched AR without padding or masks.

    A physical forward jointly produces one token for each independent batch
    member. Successful fixtures all halt together at their final token; the
    trace bound prevents a broken fixture from running without limit.
    """
    from transformers import DynamicCache
    prompts = [A.build_prompt(code) for _, (code, _) in entries]
    assert len({len(p) for p in prompts}) == 1
    cache = DynamicCache()
    device = next(vm.model.parameters()).device
    ids = torch.tensor(prompts, device=device, dtype=torch.long)
    emitted = [[] for _ in entries]
    limit = len(entries[0][1][0]) * A.FRAME + 1
    calls = []
    original = vm.model.forward
    def guarded(*args, **kwargs):
        assert not args
        assert set(kwargs) == {'input_ids','past_key_values','use_cache'}
        assert kwargs['use_cache'] is True
        shape = tuple(kwargs['input_ids'].shape)
        assert shape == (len(entries),len(prompts[0]) if not calls else 1)
        assert kwargs['input_ids'].dtype == torch.long
        calls.append(shape)
        return original(**kwargs)
    vm.model.forward = guarded
    started = time.monotonic()
    try:
        for forward in range(limit):
            # No attention mask, embedding overlay, supplied state, or
            # reference-driven next token. Each member feeds its own argmax.
            out = vm.model(input_ids=ids, past_key_values=cache, use_cache=True)
            ids = out.logits[:, -1].argmax(dim=-1, keepdim=True)
            values = ids[:, 0].tolist()
            for stream, token in zip(emitted, values):
                stream.append(token)
            if all(token == A.T_HALT for token in values):
                break
    finally:
        vm.model.forward = original
    wall = time.monotonic() - started
    results = {}
    for (name, (code, answers)), stream in zip(entries, emitted):
        # Compute reference state only after all model execution.
        trace = A.ref_steps(code)
        assert {step:trace[step]['ax'] for step in answers} == answers
        expected = sum((G.frame_tokens(s) for s in trace), []) + [A.T_HALT]
        different = next((i for i,(a,b) in enumerate(zip(stream,expected)) if a != b), None)
        if different is None and len(stream) != len(expected):
            different = min(len(stream),len(expected))
        frames = [stream[i:i+A.FRAME] for i in range(0,len(stream)-A.FRAME+1,A.FRAME)]
        result = dict(ok=different is None, frames=len(frames), expected_frames=len(trace),
                      halted=stream[-1] == A.T_HALT, forwards_per_sequence=forward+1,
                      shared_batch_forward_calls=forward+1, batch_size=len(entries),
                      prefill_input_shape=calls[0],decode_input_shape=(len(entries),1),
                      decode_forward_calls=len(calls)-1,forward_guard_passed=True,
                      batch_wall_seconds=wall, prompt_tokens=len(prompts[0]),
                      emitted_tokens=len(stream), expected_operator_answers=answers,
                      final_ax=A.decode_frame_ids(frames[-1])['AX'] if frames else None,
                      program=[{'op':A.isa.NAMES[i.op],'imm':i.imm} for i in code])
        assert len(stream) == forward+1 == len(calls)
        if different is not None:
            step, offset = divmod(different,A.FRAME)
            result['first_bad'] = dict(step=step,offset=offset,
                got_token=stream[different] if different<len(stream) else None,
                expected_token=expected[different] if different<len(expected) else None,
                got_frame=A.decode_frame_ids(frames[step]) if step<len(frames) else None,
                expected_state=trace[step] if step<len(trace) else None)
        results[name] = result
    return results, forward+1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:1')
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--baseline', action='store_true')
    ap.add_argument('--history', action='store_true',help='Also validate the longer memory-history fixtures')
    ap.add_argument('--arithmetic',action='store_true',help='Include MUL/SHL/SHR and their compiled CPU circuit gate')
    ap.add_argument('--fetch',action='store_true',help='Include cross-page instruction-fetch fixtures at batch size one')
    ap.add_argument('--byte-memory',action='store_true',help='Include byte-coherence and same-step forwarding fixtures')
    ap.add_argument('--batch-size',type=int,default=4)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    assert 1 <= args.batch_size <= 4
    torch.set_num_threads(2)
    cases = programs()
    extra_sources=[]
    oracle_source=Path(__file__).with_name('byte_memory_oracle.py')
    if oracle_source.exists():
        extra_sources.append(str(oracle_source))
    arithmetic_cpu=None
    fetch_cases={}
    literal_fields={}
    if args.arithmetic:
        from c4_min import validate_autonomous_arithmetic as R
        cases.update(R.programs())
        arithmetic_cpu=R.cpu_gate()
        assert arithmetic_cpu['ok'],arithmetic_cpu
        extra_sources.append(R.__file__)
    if args.fetch:
        from c4_min import validate_autonomous_fetch as F
        fetch_cases=F.programs()
        extra_sources.append(F.__file__)
    if args.byte_memory:
        from c4_min import validate_autonomous_byte_memory as M
        for name,(code,answers,fields) in M.programs().items():
            assert name not in cases,name
            cases[name]=(code,answers)
            literal_fields[name]=fields
        extra_sources.append(M.__file__)
    if args.only:
        assert not set(args.only) - set(cases)
        cases = {k:v for k,v in cases.items() if k in args.only}
    started = time.monotonic()
    vm = A.build(device=args.device)
    report = dict(parameters=sum(p.numel() for p in vm.model.parameters()),
                  nonzero_parameters=sum(int(torch.count_nonzero(p)) for p in vm.model.parameters()),
                  band_dimensions=vm.B.D, ffn_units=vm.ffn_units,
                  config=vm.model.config.to_dict(), torch_version=torch.__version__,
                  source_sha256={Path(p).name:hashlib.sha256(Path(p).read_bytes()).hexdigest()
                                 for p in (A.__file__, G.__file__, __file__, *extra_sources)},
                  build_seconds=time.monotonic()-started, results={}, baseline={},fetch={},
                  history={},complete=False,selected_instruction_cases=list(cases),
                  selected_baseline_cases=list(G.programs()) if args.baseline else [],
                  selected_history_cases=list(G.memory_history_programs()) if args.history else [],
                  selected_fetch_cases=list(fetch_cases),arithmetic_cpu=arithmetic_cpu,
                  baseline_max_steps=20,device=args.device,batch_size_limit=args.batch_size,
                  physical_instruction_forward_calls=0,physical_history_forward_calls=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def save():
        report['peak_rss_mib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        args.output.write_text(json.dumps(report, indent=2)+'\n')
    print('build',report['parameters'],report['band_dimensions'],flush=True)
    save()
    grouped = defaultdict(list)
    for name, data in cases.items():
        grouped[len(data[0])].append((name,data))
    for entries in grouped.values():
        for start in range(0,len(entries),args.batch_size):
            results, calls = run_batch(vm,entries[start:start+args.batch_size])
            report['physical_instruction_forward_calls'] += calls
            for name,result in results.items():
                assert result['prompt_tokens'] + result['emitted_tokens'] < 800
                if name in literal_fields:
                    trace=A.ref_steps(cases[name][0])
                    for step,expected in literal_fields[name].items():
                        assert {k:trace[step][k] for k in expected}==expected
                    result['literal_state_answers']=literal_fields[name]
                report['results'][name] = result
                print(name,json.dumps({k:v for k,v in result.items() if k!='program'}),flush=True)
            save()
    if args.history:
        history_groups=defaultdict(list)
        for name,code in G.memory_history_programs().items():
            answer=0 if name.startswith('history_missing_') else 0xdeadbeef
            history_groups[len(code)].append((name,(code,{len(code)-1:answer})))
        for entries in history_groups.values():
            for start in range(0,len(entries),args.batch_size):
                results,calls=run_batch(vm,entries[start:start+args.batch_size])
                report['physical_history_forward_calls']+=calls
                report['history'].update(results)
                for name,result in results.items():
                    print(name,json.dumps({k:v for k,v in result.items() if k!='program'}),flush=True)
                save()
    if args.baseline:
        for name, code in G.programs().items():
            result = G.run_case(vm, code, max_steps=20, expected_ax=G.EXPECTED_AX.get(name))
            report['baseline'][name] = result
            save()
            print('baseline',name,json.dumps({k:v for k,v in result.items() if k!='program'}),flush=True)
    for name,(code,answer) in fetch_cases.items():
        result=G.run_case(vm,code,max_steps=8,expected_ax=answer)
        report['fetch'][name]=result
        save()
        print('fetch',name,json.dumps({k:v for k,v in result.items() if k!='program'}),flush=True)
    results = [r for group in ('results','baseline','history','fetch') for r in report[group].values()]
    passed = sum(r['ok'] for r in results)
    report['complete']=True
    report['passed']=passed
    report['total_physical_forward_calls']=(report['physical_instruction_forward_calls']+
        report['physical_history_forward_calls']+
        sum(r['forwards'] for group in ('baseline','fetch') for r in report[group].values()))
    save()
    print(f'{passed}/{len(results)} programs token-exact',flush=True)
    return int(passed != len(results))


if __name__ == '__main__':
    raise SystemExit(main())
