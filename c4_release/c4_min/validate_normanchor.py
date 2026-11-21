"""Bounded stock-model token smoke for the isolated normalization builder."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import resource
import time
import torch
from c4_min import autonomous_qwen05b_normanchor as A
from c4_min import validate_normanchor_base as G


def cases():
    P=A.isa.assemble
    out={"halt_only":(P([("HALT",0)]),0),
         "zero":(P([("IMM",0),("HALT",0)]),0),
         "mul_wrap":(P([("IMM",0xffffffff),("PSH",0),("IMM",0xffffffff),("MUL",0),("HALT",0)]),1),
         "shr_sign":(P([("IMM",0x80000001),("PSH",0),("IMM",31),("SHR",0),("HALT",0)]),0xffffffff),
         "byte_overlap":(P([("IMM",0x10004),("PSH",0),("IMM",0x11223344),("SI",0),
                           ("IMM",0x10005),("PSH",0),("IMM",0xaa),("SC",0),
                           ("IMM",0x10004),("LI",0),("HALT",0)]),0x1122aa44)}
    ordinary=G.programs()
    out['sum15']=(ordinary['sum15'],15)
    history=G.memory_history_programs()
    out['history_present_32']=(history['history_present_32'],0xdeadbeef)
    out['history_missing_32']=(history['history_missing_32'],0)
    return out


@torch.inference_mode()
def run(device,only=None):
    G.A=A
    started=time.monotonic()
    vm=A.build(device=device)
    model=vm.model
    categories={}
    checks={"max_anchor_after_cancellation":0.,"max_last_mlp_norm_change":0.,
            "max_last_mlp_payload_squared_norm":0.,"model_forward_calls":0}
    anchors=list(vm.norm_anchor_channels)
    payload=[index for index in range(896) if index not in anchors]
    marker_ids=set(A.M_IDS.values())|{A.T_MST,A.T_MNP,A.T_END}
    def final_input(module,args):
        x=args[0]
        checks['max_anchor_after_cancellation']=max(checks['max_anchor_after_cancellation'],float(x[...,anchors].abs().max()))
    def last_norm(module,args,output):
        checks['max_last_mlp_norm_change']=max(checks['max_last_mlp_norm_change'],float((args[0]-output).abs().max()))
        checks['max_last_mlp_payload_squared_norm']=max(checks['max_last_mlp_payload_squared_norm'],float(args[0][...,payload].square().sum(-1).max()))
    def logits_hook(module,args,output):
        checks['model_forward_calls']+=1
        logits=output.logits[0,-1]
        top=logits.topk(2)
        token=int(top.indices[0])
        category='stop' if token==A.T_HALT else 'zero_byte' if token==A.T_BYTE(0) else 'marker' if token in marker_ids else 'other'
        record=categories.setdefault(category,{'count':0,'min_top2_margin':float('inf'),'min_unused_row_margin':float('inf')})
        record['count']+=1
        record['min_top2_margin']=min(record['min_top2_margin'],float(top.values[0]-top.values[1]))
        record['min_unused_row_margin']=min(record['min_unused_row_margin'],float(top.values[0]-logits[0]))
    # Diagnostic contrast uses a fresh prompt and cache; no state is transferred
    # from the unstripped model into the genuine token run below.
    mlp=model.model.layers[23].mlp
    indices=list(range(vm.ffn_units[23]-3,vm.ffn_units[23]))
    saved=mlp.down_proj.weight[:,indices].clone()
    mlp.down_proj.weight[:,indices]=0
    prompt=torch.tensor([A.build_prompt(A.isa.assemble([('HALT',0)]))],device=device)
    out=model(input_ids=prompt,past_key_values=None,use_cache=True)
    logits=out.logits[0,-1]
    unstripped={'top_token':int(logits.argmax()),'expected_token':A.M_IDS['PC'],
                'top2_margin':float(logits.topk(2).values.diff().abs()[0])}
    del out,logits
    mlp.down_proj.weight[:,indices]=saved
    hooks=[model.model.norm.register_forward_pre_hook(final_input),
           model.model.layers[23].post_attention_layernorm.register_forward_hook(last_norm),
           model.register_forward_hook(logits_hook)]
    results={}
    selected=cases()
    if only: selected={name:selected[name] for name in only}
    try:
        for name,(code,expected) in selected.items():
            result=G.run_case(vm,code,max_steps=80,expected_ax=expected)
            results[name]=result
            print(name,json.dumps(result),flush=True)
    finally:
        for hook in hooks: hook.remove()
    report={'device':device,'results':results,'checks':checks,'output_categories':categories,
            'unstripped_prefill':unstripped,'all_cases_exact':all(r['ok'] for r in results.values()),
            'layers':model.config.num_hidden_layers,'hidden':model.config.hidden_size,
            'intermediate':model.config.intermediate_size,'parameters':sum(p.numel() for p in model.parameters()),
            'tied_embedding_storage':model.model.embed_tokens.weight.data_ptr()==model.lm_head.weight.data_ptr(),
            'model_class':type(model).__name__,'allocated_channels':vm.B.D,'anchor_channels':anchors,
            'anchors':vm.norm_anchor_values,'norm_gain':vm.norm_anchor_gain,'ffn_units':vm.ffn_units,
            'canonical_unchanged':True,'divider_composed':False,
            'input_contract':{'token_only':True,'custom_mask':False,'batch_size':1,
                'physical_generation_forward_calls':checks['model_forward_calls'],
                'diagnostic_forward_calls':1,
                'total_emitted_sequence_tokens':sum(r['emitted_tokens'] for r in results.values())},
            'cuda_peak_allocated_bytes':torch.cuda.max_memory_allocated() if str(device).startswith('cuda') else None,
            'source_sha256':{Path(p).name:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (A.__file__,A._SOURCE,G.__file__,__file__)},
            'seconds':time.monotonic()-started,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    print('summary',json.dumps({k:v for k,v in report.items() if k not in ('results','ffn_units','source_sha256')}),flush=True)
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--device',default='cpu')
    p.add_argument('--only',nargs='*')
    p.add_argument('--report',required=True)
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    r=run(args.device,args.only)
    Path(args.report).write_text(json.dumps(r,indent=2)+'\n')
    return 0 if r['all_cases_exact'] and r['checks']['max_anchor_after_cancellation']==0 else 1


if __name__=='__main__':
    raise SystemExit(main())
