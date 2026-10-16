# train_widths.py — EXPERIMENT 1 (pressure): the SAME adder at shrinking width.
# d_model in {128, 64, 32, 16, 8}, 2 layers (+ 3-layer variants at 64/32).
# Trains to equal accuracy where achievable; records the accuracy frontier.
import os, sys, time, json
import numpy as np
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Adder, make_batch, encode, greedy_eval, DEV, ND, ANS_START

CONFIGS = [(128, 2), (64, 2), (32, 2), (16, 2), (8, 2), (64, 3), (32, 3)]
TIME_BUDGET = 480  # seconds per config
CKPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ckpts")


def train_one(d, n_layers, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    model = Adder(d, n_layers, n_heads=4).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    t0 = time.time(); step = 0
    best_acc = 0.0
    log = []
    bs = 256
    while time.time() - t0 < TIME_BUDGET:
        for _ in range(50):
            a, b = make_batch(rng, bs)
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
        best_acc = max(best_acc, acc)
        log.append(dict(step=step, t=round(time.time() - t0), loss=round(float(loss), 5), acc512=acc))
        print(f"d={d} L={n_layers} step {step} loss {loss.item():.4f} acc512 {acc:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if acc == 1.0:
            acc2 = greedy_eval(model, np.random.default_rng(456), n=2000)
            if acc2 >= 0.999:
                break
    final = greedy_eval(model, np.random.default_rng(789), n=5000)
    print(f"== d={d} L={n_layers} FINAL heldout-5000 exact-match: {final:.4f}", flush=True)
    path = os.path.join(CKPT_DIR, f"adder_d{d}_L{n_layers}.pt")
    torch.save(model.state_dict(), path)
    return dict(d=d, n_layers=n_layers, params=sum(p.numel() for p in model.parameters()),
                final_acc_5000=final, best_acc512=best_acc, steps=step, log=log)


if __name__ == "__main__":
    os.makedirs(CKPT_DIR, exist_ok=True)
    out = []
    for d, L in CONFIGS:
        cfg_file = os.path.join(CKPT_DIR, f"adder_d{d}_L{L}.json")
        if os.path.exists(cfg_file):
            out.append(json.load(open(cfg_file)))
            print(f"skip d={d} L={L} (already trained)")
            continue
        res = train_one(d, L)
        json.dump(res, open(cfg_file, "w"), indent=1)
        out.append(res)
    json.dump(out, open(os.path.join(os.path.dirname(CKPT_DIR), "frontier.json"), "w"), indent=1)
    for r in out:
        print(f"d={r['d']:>3} L={r['n_layers']} params={r['params']:>7} acc5000={r['final_acc_5000']:.4f} steps={r['steps']}")
