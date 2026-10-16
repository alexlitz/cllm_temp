# sanity.py — checks task answers vs a pure-python reference, factor identities,
# and per-step timing of the batched model. Run before training.
import os, sys, time
import torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

torch.set_num_threads(12)
gen = torch.Generator(device=DEV).manual_seed(0)
tasks = TASK_SETS[8]
tid = torch.arange(8, device=DEV).repeat_interleave(500)
toks = make_batch(tid, tasks, gen).cpu().numpy()


def num(ds):
    return int("".join(map(str, ds[::-1])))


def ref(t, a, b):
    A, B = num(a), num(b)
    z = lambda v: [int(c) for c in str(v).zfill(6)[::-1]]
    if t == "ADD": return z((A + B) % 10 ** 6)
    if t == "SUB": return z((A - B) % 10 ** 6)
    if t == "SMUL": return z((A * b[0]) % 10 ** 6)
    if t == "DMUL": return [(x * y) % 10 for x, y in zip(a, b)]
    if t == "XOR": return [x ^ y for x, y in zip(a, b)]
    if t == "AND": return [x & y for x, y in zip(a, b)]
    if t == "CMP":
        out = []
        for k in range(6):
            x, y = num(a[:k + 1]), num(b[:k + 1])
            out.append(0 if x < y else (1 if x == y else 2))
        return out
    if t == "PAR":
        out, s = [], 0
        for k in range(6):
            s += a[k] + b[k]; out.append(s % 2)
        return out


bad = 0
for row in toks:
    t = TASKS[row[0] - TASK_TOK0]; a = list(row[1:7]); b = list(row[7:13]); r = list(row[14:20])
    assert row[13] == EQ_TOK
    if ref(t, a, b) != r:
        bad += 1; print("BAD", t, a, b, r, ref(t, a, b))
print("answer check: bad =", bad, "of", len(toks))
for t in tasks:
    m = toks[:, 0] == TASK_TOK0 + TASKS.index(t)
    f = factors_np(t, toks[m, 1:7], toks[m, 7:13], toks[m, 14:20])
    print(t, {k: (int(v.min()), int(v.max())) for k, v in f.items()}, "binary-factor mean(k>=1)",
          binary_factor(t, f)[:, 1:].mean().round(3))
m = toks[:, 0] == TASK_TOK0; f = factors_np("ADD", toks[m, 1:7], toks[m, 7:13], toks[m, 14:20])
assert ((f["a"] + f["b"] + f["carry"]) % 10 == toks[m, 14:20]).all()
m = toks[:, 0] == TASK_TOK0 + TASKS.index("SUB"); f = factors_np("SUB", toks[m, 1:7], toks[m, 7:13], toks[m, 14:20])
assert ((f["dlt"] - 9 - f["borrow"]) % 10 == toks[m, 14:20]).all()
m = toks[:, 0] == TASK_TOK0 + TASKS.index("SMUL"); f = factors_np("SMUL", toks[m, 1:7], toks[m, 7:13], toks[m, 14:20])
assert ((f["prod"] + f["carry"]) % 10 == toks[m, 14:20]).all()
print("factor identities OK")
print("zipf probs seed0", task_probs(8, "zipf", 0).round(3), "seed1", task_probs(8, "zipf", 1).round(3))
if "--tf32" in sys.argv:
    torch.backends.cuda.matmul.allow_tf32 = True
if "--time" in sys.argv:
    for d in [8, 16, 32, 64]:
        M = 6
        p = init_params(M, d)
        opt = torch.optim.AdamW(list(p.values()), lr=1e-3)
        x = torch.randint(0, 19, (M, 256, 19), device=DEV)
        for i in range(30):
            if i == 10: torch.cuda.synchronize(); t0 = time.time()
            lg = forward(p, x); loss = lg.mean(); opt.zero_grad(); loss.backward(); opt.step()
        torch.cuda.synchronize(); print("d", d, "M=6 ms/step", round((time.time() - t0) / 20 * 1000, 2))
