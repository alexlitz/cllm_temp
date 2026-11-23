"""Bounded teacher-forced SI forwarding diagnostic; never an autoregressive validation gate.

Replays a correct compiled-update prefix and inspects selected rows and attention
heads. It uses one prefill with logits_to_keep=1, a CUDA allocation fraction of
0.25, and an 8-GiB CPU peak-RSS check. It does not change the loaded VM source.
The frozen original observation used revision 762d9af4; this portable script
always records the hashes of whichever source checkout is selected.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True,
                        help='Repository checkout containing the VM builder and history fixtures')
    parser.add_argument('--device', required=True, help='Torch device, e.g. cuda:1 or cpu')
    parser.add_argument('--output', type=Path, required=True, help='Full diagnostic JSON destination')
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    if os.environ.get('PYTHONHASHSEED') != '0':
        os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, 'PYTHONHASHSEED': '0'})
    os.environ.setdefault('USE_TF', '0')
    os.environ.setdefault('USE_FLAX', '0')
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    root = args.source_root.resolve()
    for relative in ('c4_release/c4_min/autonomous_qwen05b.py',
                     'c4_release/c4_min/validate_autonomous_qwen05b.py'):
        if not (root / relative).is_file():
            parser.error(f'--source-root is missing {relative}')
    sys.path.insert(0, str(root / 'c4_release'))
    import torch
    from c4_min import autonomous_qwen05b as A
    from c4_min import validate_autonomous_qwen05b as V

    torch.set_num_threads(2)
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(0.25, device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    snapshot=json.loads((root/'c4_release/analysis/autonomous_qwen05b/si_forwarding_original_cases.json').read_text())
    entry=next(row for row in snapshot['programs'] if row['id']==325)
    code=[A.isa.Instr(row['opcode'],row['imm']) for row in entry['program']]
    reference = A.ref_steps(code, max_steps=80)
    prompt = A.build_prompt(code)
    expected = sum((V.frame_tokens(state) for state in reference), []) + [A.T_HALT]
    target_output = 13 * 35 + 21
    tokens = prompt + expected[:target_output]
    positions = {f'step{step}_row{row}': len(prompt) + step * 35 + row
                 for step, row in [(5,6),(5,30),(13,6),(13,7),(13,8),(13,9),(13,20)]}
    assert max(positions.values()) == len(tokens)-1
    print('Building; teacher-forced prefix',len(tokens),'tokens;',positions,flush=True)
    vm = A.build(device=str(device))
    B = vm.B
    baseline={}
    for row in snapshot['programs']:
        instructions=[A.isa.Instr(item['opcode'],item['imm']) for item in row['program']]
        baseline[str(row['id'])]=V.run_case(vm,instructions,20,row['expected_exit'])
        print('B1 baseline',row['id'],baseline[str(row['id'])].get('first_bad'),flush=True)
    bands = ['ONE','VALB','ADRB','MQB','QAXB','QOFF','KCARRY','MQB4','MBYTE','LMV','LMATCH','G_MEME','G_MNPE','LMQ','OPB','MSEL','BITB']
    report = dict(scope=__doc__, source_sha256={Path(p).name:hashlib.sha256(Path(p).read_bytes()).hexdigest()
                  for p in [A.__file__,V.__file__,__file__]}, device=str(device),
                  source_root=str(root), cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                  torch_version=torch.__version__,
                  baseline_genuine_B1=baseline,teacher_forced=True,prompt_tokens=len(prompt),prefix_tokens=len(tokens),
                  target_output_index=target_output,positions=positions,states={},attention={})

    def label(pos):
        if pos < len(prompt):
            return dict(position=pos,region='prompt',token=tokens[pos])
        frame,offset=divmod(pos-len(prompt),35)
        return dict(position=pos,frame=frame,offset=offset,token=tokens[pos])

    def capture(stage, hidden):
        h=hidden[0,list(positions.values())].detach().float().cpu()
        report['states'][stage]={name:{band:[round(float(v),7) for v in h[i,start:start+length]]
                                      for band in bands for start,length in [getattr(B,band)]}
                                 for i,name in enumerate(positions)}
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > 8*1024*1024:
            raise RuntimeError('CPU peak RSS exceeded 8 GiB')

    def rot(x):
        return torch.cat((-x[...,32:],x[...,:32]),dim=-1)

    heads = {5:{10:'madrb0',11:'madrb1',12:'madrb2',13:'madrb3'},22:{7:'memcam'}}
    def attn_pre(layer):
        def hook(module,args,kwargs):
            hidden=kwargs['hidden_states']
            capture(f'L{layer}_attn_input',hidden)
            if layer not in heads:
                return
            q=module.q_proj(hidden[:,list(positions.values())]).view(1,len(positions),14,64)[0]
            k=module.k_proj(hidden).view(1,len(tokens),2,64)[0]
            v=module.v_proj(hidden).view(1,len(tokens),2,64)[0]
            cos,sin=kwargs['position_embeddings']
            q=q*cos[0,list(positions.values()),None,:]+rot(q)*sin[0,list(positions.values()),None,:]
            k=k*cos[0,:,None,:]+rot(k)*sin[0,:,None,:]
            for h,name in heads[layer].items():
                records={}
                for qi,(position_name,pos) in enumerate(positions.items()):
                    scores=(k[:pos+1,h//7] @ q[qi,h])*module.scaling
                    probs=scores.softmax(-1)
                    top=torch.topk(scores,min(8,len(scores)))
                    top_positions=top.indices.cpu().tolist()
                    records[position_name]=dict(top=[{**label(i),'score':float(scores[i]),'probability':float(probs[i]),
                                                          'value_lanes_0_16':v[i,h//7,:16].cpu().tolist()}
                                                         for i in top_positions])
                    if name=='prevb':
                        i=pos-34
                        records[position_name]['intended']={**label(i),'score':float(scores[i]),'probability':float(probs[i])}
                    if name=='wacopy':
                        i=pos-1
                        records[position_name]['intended']={**label(i),'score':float(scores[i]),'probability':float(probs[i])}
                report['attention'][f'L{layer}_{name}']=records
        return hook

    handles=[]
    for layer,block in enumerate(vm.model.model.layers):
        handles.append(block.self_attn.register_forward_pre_hook(attn_pre(layer),with_kwargs=True))
        handles.append(block.register_forward_hook(lambda module,args,out,L=layer: capture(f'L{L}_output',out)))
        if layer in (3,20,21,22,23):
            handles.append(block.post_attention_layernorm.register_forward_hook(
                lambda module,args,out,L=layer:capture(f'L{L}_mlp_input',out)))

    def final_hook(module,args,out):
        hidden=out[0,list(positions.values())]
        logits=vm.model.lm_head(hidden)
        report['predictions']={name:dict(next_token=int(logits[i].argmax()),
            expected_token=expected[pos-len(prompt)+1],
            top_tokens=torch.topk(logits[i],4).indices.cpu().tolist(),
            top_logits=torch.topk(logits[i],4).values.cpu().tolist())
            for i,(name,pos) in enumerate(positions.items())}
    handles.append(vm.model.model.norm.register_forward_hook(final_hook))

    with torch.inference_mode():
        result=vm.model(input_ids=torch.tensor([tokens],device=device),use_cache=False,logits_to_keep=1)
    report.update(last_token=int(result.logits[0,-1].argmax()),
                  expected_last_token=expected[target_output],wall_seconds=time.monotonic()-started,
                  peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                  gpu_peak_allocated_mib=(torch.cuda.max_memory_allocated(device)/1024**2
                                          if device.type == 'cuda' else None),
                  attention_implementation=vm.model.config._attn_implementation)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['predictions','last_token','expected_last_token','wall_seconds','peak_rss_mib','gpu_peak_allocated_mib']},indent=2),flush=True)
    for name in ['L22_memcam']:
        print(name, json.dumps({p:{'top':v['top'][:2],'intended':v.get('intended')} for p,v in report['attention'][name].items()}),flush=True)


if __name__ == '__main__':
    main()
