# tuning_probe.py — diagnostic: tuning curves of one neuron per task and under
# task-token swap. usage: python tuning_probe.py GROUP MODEL_IDX LAYER UNIT [k]
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from census import balanced, acts_at_ans

g, m, l, u = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
k = int(sys.argv[5]) if len(sys.argv) > 5 else 2
ck = torch.load(os.path.join(HERE, "ckpts", f"{g}.pt"), weights_only=False)
cfg = ck["cfgs"][m]; tasks = cfg["tasks"]; L = cfg["layers"]
p = slice_model({kk: v.to(DEV) for kk, v in ck["params"].items()}, m)
d4 = p["l0.W1"].shape[-1]
tid, toks = balanced(tasks, 2000, 31)
A = acts_at_ans(p, toks, L)[:, :, l * d4 + u].cpu().numpy()   # (N, ND)
tk = toks.cpu().numpy()
print(f"{g} m{m} L{l} u{u} at k={k}: E[act | a_k] per task (rows) and E[act | b_k]")
for i, t in enumerate(tasks):
    mm = (tid == i).cpu().numpy()
    a = tk[mm, 1 + k]; b = tk[mm, 7 + k]; x = A[mm, k]
    ca = [x[a == v].mean() if (a == v).any() else np.nan for v in range(10)]
    cb = [x[b == v].mean() if (b == v).any() else np.nan for v in range(10)]
    print(f"  {t:>5} mean={x.mean():6.2f} sd={x.std():5.2f} | a: " + " ".join(f"{c:5.2f}" for c in ca) +
          " | b: " + " ".join(f"{c:5.2f}" for c in cb))
# swap: operands of task i under token j
print("swap (rows: source task's inputs; shows E[act|a_k] under each target token)")
src = [i for i, t in enumerate(tasks) if t not in BINARY_TASKS][:3]
for i in src:
    mm = (tid == i)
    for j in range(len(tasks)):
        if tasks[j] in BINARY_TASKS: continue
        t2 = toks[mm].clone(); t2[:, 0] = TASK_TOK0 + TASKS.index(tasks[j])
        x = acts_at_ans(p, t2, L)[:, k, l * d4 + u].cpu().numpy()
        a = t2[:, 1 + k].cpu().numpy()
        ca = [x[a == v].mean() for v in range(10)]
        x0 = A[mm.cpu().numpy(), k]
        c = np.corrcoef(x, x0)[0, 1]
        print(f"  {tasks[i]:>5}-inputs under {tasks[j]:>5}: mean={x.mean():6.2f} sd={x.std():5.2f} corr_with_own={c:5.2f} | a: " +
              " ".join(f"{cc:5.2f}" for cc in ca))
