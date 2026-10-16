# retry_narrow.py — best-effort retry for widths that failed the 480s pass
# (d=16, d=8). Longer budget (1500s), lr 1e-3 with cosine decay: separates
# "cannot fit the task" from "slow optimization". Reported alongside the
# 480s numbers in the frontier.
import os, sys, time, json, math
import numpy as np
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Adder, make_batch, encode, greedy_eval, DEV, ANS_START

HERE = os.path.dirname(os.path.abspath(__file__))


def train(d, n_layers, budget, lr, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    model = Adder(d, n_layers, 4).to(DEV)
    steps_per_ep = 50
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    t0 = time.time(); step = 0
    best = 0.0
    sched_max = 60000
    while time.time() - t0 < budget:
        for _ in range(steps_per_ep):
            lr_now = lr * 0.5 * (1 + math.cos(math.pi * min(step, sched_max) / sched_max))
            for g in opt.param_groups: g["lr"] = lr_now
            a, b = make_batch(rng, 256)
            xs = torch.tensor([encode(int(ai), int(bi)) for ai, bi in zip(a, b)], device=DEV)
            logits = model(xs[:, :-1])
            tgt = xs[:, 1:]
            mask = torch.zeros_like(tgt, dtype=torch.bool)
            mask[:, ANS_START - 1:] = True
            loss = F.cross_entropy(logits[mask], tgt[mask])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); step += 1
        acc = greedy_eval(model, np.random.default_rng(123), n=512)
        best = max(best, acc)
        print(f"d={d} L={n_layers} step {step} loss {float(loss):.4f} acc512 {acc:.4f} lr {lr_now:.2e} ({time.time()-t0:.0f}s)", flush=True)
        if acc == 1.0 and greedy_eval(model, np.random.default_rng(456), n=2000) >= 0.999:
            break
    final = greedy_eval(model, np.random.default_rng(789), n=5000)
    print(f"== RETRY d={d} L={n_layers} FINAL 5000: {final:.4f}", flush=True)
    torch.save(model.state_dict(), os.path.join(HERE, "ckpts", f"adder_d{d}_L{n_layers}.pt"))
    json.dump(dict(d=d, n_layers=n_layers, final_acc_5000=final, steps=step, best_acc512=best),
              open(os.path.join(HERE, "ckpts", f"adder_d{d}_L{n_layers}.json"), "w"))
    return final


if __name__ == "__main__":
    for d in [16, 8]:
        train(d, 2, 1500, 1e-3)
