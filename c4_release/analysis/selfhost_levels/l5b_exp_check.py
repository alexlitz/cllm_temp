#!/usr/bin/env python3
"""L5b: is 'the network's exp' a well-defined function?  Compares, bit for bit on 20,000
arguments in [-20, 20], torch CPU exp (vectorised and 1-element), numpy exp and libm
(math.exp), in float64 and float32.  The R form computes exp with torch (DIV log-sink
reciprocal, fp64_whole.py), the frame networks with numpy (core.py)."""
import json, math, os
import numpy as np
import torch
torch.manual_seed(0)
x = torch.rand(20000, dtype=torch.float64) * 40 - 20
v = torch.exp(x)
s = torch.stack([torch.exp(x[i:i + 1])[0] for i in range(len(x))])
lib = torch.tensor([math.exp(float(t)) for t in x], dtype=torch.float64)
npv = torch.from_numpy(np.exp(x.numpy()))
x32 = x.float()
v32 = torch.exp(x32)
s32 = torch.stack([torch.exp(x32[i:i + 1])[0] for i in range(len(x))])
np32 = torch.from_numpy(np.exp(x32.numpy()))
r = dict(n=len(x), torch=torch.__version__, numpy=np.__version__,
         fp64_torch_vec_vs_torch_1elem=int((v != s).sum()), fp64_torch_vs_libm=int((v != lib).sum()),
         fp64_numpy_vs_libm=int((npv != lib).sum()), fp64_numpy_vs_torch=int((npv != v).sum()),
         fp32_torch_vec_vs_1elem=int((v32 != s32).sum()), fp32_numpy_vs_torch=int((np32 != v32).sum()))
print(json.dumps(r))
os.makedirs(os.path.join(os.path.dirname(__file__), "results"), exist_ok=True)
json.dump(r, open(os.path.join(os.path.dirname(__file__), "results", "l5b_exp_check.json"), "w"), indent=1)
