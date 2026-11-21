"""Full-frame strict-token DIV and retained-opcode regression gate."""
import argparse,hashlib,json,resource,time
from pathlib import Path
import torch
from c4_min import autonomous_qwen05b_divmod as A
from c4_min import validate_normanchor_base as G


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


def cases():
    P=A.isa.assemble
    pairs=[('zero',0xffffffff,0),('one',0xffffffff,1),('small3',0xabcdef01,3),
           ('small15',0xffffffff,15),('sixteen',0xffffffff,16),('small255',0xffffffff,255),
           ('boundary256',0xffffffff,256),('seventeen',0xffffffff,17),
           ('carry',0xffffffff,65535),('high',0xdeadbeef,0x80000000),
           ('below',0xfffffffe,0xffffffff),('equal',0xffffffff,0xffffffff),
           ('mixed',0xdeadbeef,257),('near_third',0xffffffff,0xaaaaaaaa),
           ('remainder_byte2',0x12345678,0x1000000)]
    out={}
    for name,a,b in pairs:
        for op in ('DIV','MOD'):
            expected=0 if b==0 else a//b if op=='DIV' else a%b
            out[op.lower()+'_'+name]=(P([('IMM',a),('PSH',0),('IMM',b),(op,0),('HALT',0)]),expected)
    out['mul_wrap']=(P([('IMM',0xffffffff),('PSH',0),('IMM',0xffffffff),('MUL',0),('HALT',0)]),1)
    out['shr_sign']=(P([('IMM',0x80000001),('PSH',0),('IMM',31),('SHR',0),('HALT',0)]),0xffffffff)
    out['cmp_signed']=(P([('IMM',0x80000000),('PSH',0),('IMM',1),('LT',0),('HALT',0)]),1)
    out['chained']=(P([('IMM',0xffffffff),('PSH',0),('IMM',3),('DIV',0),('PSH',0),('IMM',17),('MOD',0),('HALT',0)]),0xffffffff//3%17)
    return out


@torch.inference_mode()
def run(args):
    G.A=A
    start=time.monotonic()
    vm=A.build(device=args.device)
    selected=cases()
    if args.only:selected={name:selected[name] for name in args.only}
    from collections import defaultdict
    results={};groups=defaultdict(list);physical=0
    for name,(code,want) in selected.items():groups[len(code)].append((name,(code,{len(code)-1:want})))
    for group in groups.values():
        for start_index in range(0,len(group),args.batch_size):
            batch,calls=run_batch(vm,group[start_index:start_index+args.batch_size])
            physical+=calls;results.update(batch)
            for name,result in batch.items(): print(name,json.dumps(result),flush=True)
            if any(not r['ok'] for r in batch.values()) and not args.keep_going:break
        if any(not r['ok'] for r in results.values()) and not args.keep_going:break
    model=vm.model
    files=[Path(__file__),Path(A.__file__),A._SOURCE,Path(G.__file__),Path(A.__file__).with_name('byte_memory_oracle_divmod.py')]
    report={'results':results,'passed':sum(r['ok'] for r in results.values()),'selected':len(selected),
            'all_exact':len(results)==len(selected) and all(r['ok'] for r in results.values()),
            'first_bad':next(({'case':n,**r['first_bad']} for n,r in results.items() if not r['ok']),None),
            'shape':{'layers':model.config.num_hidden_layers,'hidden':model.config.hidden_size,
                     'intermediate':model.config.intermediate_size,'allocated_channels':vm.B.D,
                     'parameters':sum(p.numel() for p in model.parameters()),'model_class':type(model).__name__,
                     'tied_embeddings':model.model.embed_tokens.weight.data_ptr()==model.lm_head.weight.data_ptr()},
            'ffn_units':vm.ffn_units,'div_layout':vm.div_layout,'input_contract':{'token_only':True,'custom_mask':False,
                  'batch_size_limit':args.batch_size,'frame_tokens':35,'extension_tokens':0,
                  'per_sequence_emitted_tokens':{n:r['emitted_tokens'] for n,r in results.items()},
                  'physical_forward_calls':physical},
            'device':args.device,'seconds':time.monotonic()-start,
            'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'cuda_peak_allocated_bytes':torch.cuda.max_memory_allocated(args.device) if args.device.startswith('cuda') else None,
            'limitations':['isolated builder; canonical unchanged','bounded finite program/history coverage']}
    Path(args.report).write_text(json.dumps(report,indent=2)+'\n')
    print('summary',json.dumps({k:v for k,v in report.items() if k not in ('results','source_sha256','ffn_units')}),flush=True)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');p.add_argument('--only',nargs='*')
    p.add_argument('--batch-size',type=int,default=4);p.add_argument('--keep-going',action='store_true');p.add_argument('--report',required=True);args=p.parse_args()
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    raise SystemExit(not run(args)['all_exact'])
