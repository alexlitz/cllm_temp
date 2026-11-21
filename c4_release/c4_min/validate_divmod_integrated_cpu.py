"""Bounded actual fp32 FFN/RMSNorm gate, with explicit synthetic operands.

This checks circuit arithmetic/resource use only. It is not a token VM test.
The synthetic marker self-gather copies the circuit's own quotient bits into
the output band before L23; it does not inject any reference result.
"""
import argparse,json,random,resource,time
from pathlib import Path
import torch
from c4_min import autonomous_qwen05b_divmod as A
from c4_min import divide_radix16_feasibility as R


def cases():
    values=[0,1,15,16,17,255,256,257,65535,65536,0x7fffffff,0x80000000,0xabcdef01,0xffffffff]
    out=[(a,b) for b in range(16) for a in (0,17,0xabcdef01,0xffffffff)]
    out+=R.cases(24)
    out += [(a,b) for a,b in zip(values,values)]
    return out


@torch.inference_mode()
def run():
    start=time.monotonic()
    vm=A.build()
    B=vm.B
    inputs=[(a,b,op) for a,b in cases() for op in (A.isa.DIV,A.isa.MOD)]
    x=torch.zeros(len(inputs),896)
    x[:,B.ONE[0]]=1
    for channel,value in zip(vm.norm_anchor_channels,vm.norm_anchor_values):x[:,channel]=value
    
    x[:,B.MID[0]+A.MID_NAMES.index('AX')]=1
    x[:,B.MSEL[0]+5]=1
    x[:,B.ROLE[0]+1]=1
    x[:,B.IMMB[0]:B.IMMB[0]+32]=-1.5
    for row,(a,b,op) in enumerate(inputs):
        x[row,B.OPB[0]+op]=1
        for bit in range(32):
            x[row,B.AZB[0]+bit]=1.5 if b>>bit&1 else -1.5
            x[row,B.CMP_STK[0]+bit]=1.5 if a>>bit&1 else -1.5
    stages=[]
    maxnorm=0.
    for index in range(2,24):
        layer=vm.model.model.layers[index]
        if index==23:
            x[:,B.ARITH_BYTE[0]:B.ARITH_BYTE[0]+8]=x[:,B.ARITH_BITS[0]:B.ARITH_BITS[0]+8]
        norm=layer.post_attention_layernorm(x)
        maxnorm=max(maxnorm,float((norm-x).abs().max()))
        x=x+layer.mlp(norm)
        if index%3==2:
            stages.append({'layer':index,'finite':bool(torch.isfinite(x).all()),
                           'q_head':x[0,B.ARITH_BITS[0]:B.ARITH_BITS[0]+32].tolist()})
    results=[]
    for row,(a,b,op) in enumerate(inputs):
        q=sum(int(float(x[row,B.ARITH_BITS[0]+bit])>.5)<<bit for bit in range(32))
        byte=sum(int(float(x[row,B.VBIT[0]+bit])>0)<<bit for bit in range(8))
        want=(a//b if op==A.isa.DIV else a%b) if b else 0
        results.append({'a':a,'b':b,'op':A.isa.NAMES[op],'q':q,'expected':want,'byte0':byte,
                        'exact':q==want and byte==want&255,
                        'max_q_bit_error':max(abs(float(x[row,B.ARITH_BITS[0]+bit])-((want>>bit)&1)) for bit in range(32))})
    report={'fixture':'synthetic residual operands and marker self-copy of model-computed result bits; actual stock fp32 MLP/RMSNorm; no attention/token claim',
            'count':len(results),'passed':sum(r['exact'] for r in results),'results':results,
            'first_bad':next((r for r in results if not r['exact']),None),
            'shape':{'layers':24,'hidden':896,'intermediate':4864,'allocated_channels':B.D},
            'ffn_units':vm.ffn_units,'added_units':vm.div_added_units,'layout':vm.div_layout,
            'max_norm_change':maxnorm,'seconds':time.monotonic()-start,
            'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    print(json.dumps({k:v for k,v in report.items() if k!='results'}),flush=True)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--report',required=True);args=p.parse_args()
    torch.set_num_threads(2)
    result=run();Path(args.report).write_text(json.dumps(result,indent=2)+'\n')
    raise SystemExit(result['passed']!=result['count'])
