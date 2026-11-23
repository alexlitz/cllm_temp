"""Read-only stock RMSNorm payload equality probe, CPU or CUDA."""
import argparse
import json
import math
from pathlib import Path
import torch
from transformers.models.qwen2.modeling_qwen2 import Qwen2RMSNorm


@torch.inference_mode()
def probe(device="cpu"):
    reports=[]
    for mode,anchors,gain in (
        ("single_power2",[2.**20],2.**20/math.sqrt(896)),
        ("single_sqrt",[math.sqrt(896)*2**15],2.**15),
        ("three_exact",[24.*2**15,16.*2**15,8.*2**15],2.**15),
        ("three_vm_scale",[24.*2**20,16.*2**20,8.*2**20],2.**20)):
        x=torch.zeros(4,896,device=device)
        x[:,0]=1
        for i,value in enumerate(anchors):
            x[:,1+i]=value
        x[:,16:116]=torch.arange(100,device=device)/2**20
        for row,count in enumerate((0,64,256,512)):
            x[row,128:128+count]=1.5
        norm=Qwen2RMSNorm(896,eps=1e-6).to(device)
        norm.weight.fill_(gain)
        y=norm(x)
        variance=x.square().mean(-1)
        reports.append(dict(mode=mode,device=device,anchors=anchors,gamma=float(norm.weight[0]),
                            variance=variance.tolist(),rsqrt=torch.rsqrt(variance+1e-6).tolist(),
                            normalized_one=y[:,0].tolist(),changed_lanes=(x!=y).sum(-1).tolist(),
                            max_difference=(x-y).abs().max(-1).values.tolist()))
    return reports


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--device",default="cpu")
    p.add_argument("--report",required=True)
    args=p.parse_args()
    torch.set_num_threads(2)
    reports=probe(args.device)
    Path(args.report).write_text(json.dumps(reports,indent=2)+"\n")
    for r in reports:
        print(json.dumps(r),flush=True)


if __name__=="__main__":
    main()
