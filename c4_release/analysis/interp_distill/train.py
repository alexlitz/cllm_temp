#!/usr/bin/env python3
"""train.py — train the tiny transformer on the min-flop ALU mapping.

Usage:
  python -m analysis.interp_distill.train --W 8  --steps 25000
  python -m analysis.interp_distill.train --W 16 --steps 100000

Deterministic (torch/numpy seeds).  Writes:
  ckpts/corpus_W{W}.npz       (cache; gitignored)
  ckpts/aluflop_W{W}.pt       (checkpoint; gitignored)
  results/curve_W{W}.json     (learning curve + final test battery)
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .corpus import build, result_pred_positions
from .model import TinyALU
from .alu import OPS

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "ckpts")
RES = os.path.join(HERE, "results")


SPLITS = ("train", "val", "test_uniform", "test_edges", "band_a", "band_b")


def corpus_for(W, train_per_op, seed=1000):
    """structured corpus dict, cached as a flat npz in ckpts/ (gitignored)."""
    path = os.path.join(CKPT, f"corpus_W{W}.npz")
    d = None
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        if int(z["W"]) == W and int(z["train_per_op"]) == train_per_op:
            d = {s: {k: z[f"{s}__{k}"] for k in
                     ("op", "a", "b", "imm", "r", "tokens")} for s in SPLITS}
    if d is None:
        b = build(W, seed=seed, train_per_op=train_per_op)
        d = {"train": b["train"], "val": b["val"],
             "test_uniform": b["test_uniform"], "test_edges": b["test_edges"],
             "band_a": b["bands"]["band_a"], "band_b": b["bands"]["band_b"]}
        flat = {"W": W, "train_per_op": train_per_op}
        for s in SPLITS:
            for k in ("op", "a", "b", "imm", "r", "tokens"):
                flat[f"{s}__{k}"] = d[s][k]
        np.savez_compressed(path, **flat)
    return d


@torch.no_grad()
def evaluate(model, split, W, device, bs=8192):
    """per-op + overall byte-exact (all result digits argmax-correct)."""
    model.eval()
    toks = torch.from_numpy(split["tokens"].astype(np.int64)).to(device)
    pp = torch.from_numpy(result_pred_positions(W)).to(device)
    op = split["op"]
    N = len(op)
    exact = np.zeros(N, dtype=bool)
    dig = np.zeros((N, len(pp)), dtype=bool)
    for i in range(0, N, bs):
        t = toks[i:i + bs]
        logits = model(t)
        pred = logits[:, pp - 1, :].argmax(-1).cpu().numpy()   # (n, D)
        tgt = toks[i:i + bs][:, pp].cpu().numpy()
        dig[i:i + bs] = pred == tgt
        exact[i:i + bs] = (pred == tgt).all(-1)
    out = {"exact": float(exact.mean()), "digit": float(dig.mean())}
    for j, o in enumerate(OPS):
        m = op == j
        out[o] = float(exact[m].mean()) if m.any() else None
    out["per_position_digit"] = dig.mean(0).round(4).tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--W", type=int, required=True)
    ap.add_argument("--steps", type=int, default=25000)
    ap.add_argument("--train_per_op", type=int, default=None)
    ap.add_argument("--d_model", type=int, default=192)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tpo = args.train_per_op or {8: 50_000, 16: 200_000, 32: 200_000}[args.W]
    d = corpus_for(args.W, tpo)
    tag = args.tag or f"W{args.W}"
    os.makedirs(CKPT, exist_ok=True)
    os.makedirs(RES, exist_ok=True)

    from .corpus import L
    model = TinyALU(L(args.W), d_model=args.d_model).to(device)
    nparam = sum(p.numel() for p in model.parameters())
    train_toks = torch.from_numpy(d["train"]["tokens"].astype(np.int64))
    val_toks = torch.from_numpy(d["val"]["tokens"].astype(np.int64)).to(device)
    pp = torch.from_numpy(result_pred_positions(args.W)).to(device)
    N = train_toks.shape[0]
    print(f"W={args.W} L={L(args.W)} params={nparam} train={N} "
          f"device={device}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.wd, betas=(0.9, 0.98))
    warm = 500
    def lr_at(s):
        if s < warm:
            return args.lr * s / warm
        t = (s - warm) / max(1, args.steps - warm)
        return 1e-6 + 0.5 * (args.lr - 1e-6) * (1 + np.cos(np.pi * t))

    cfgd = dict(vars(args))
    cfgd["train_per_op"] = tpo          # record the EFFECTIVE value
    curve = {"config": cfgd, "params": nparam, "train_n": N, "points": []}
    t0 = time.time()
    g = torch.Generator().manual_seed(args.seed + 1)
    perfect_streak = 0
    for step in range(1, args.steps + 1):
        for pg in opt.param_groups:
            pg["lr"] = lr_at(step)
        idx = torch.randint(0, N, (args.batch,), generator=g)
        t = train_toks[idx].to(device)
        logits = model(t)
        loss = F.cross_entropy(logits[:, pp - 1, :].reshape(-1, logits.shape[-1]),
                               t[:, pp].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % args.eval_every == 0 or step == 1:
            model.eval()
            ev = evaluate(model, {"tokens": d["val"]["tokens"],
                                  "op": d["val"]["op"]}, args.W, device)
            model.train()
            curve["points"].append(dict(step=step, loss=float(loss.item()),
                                        val_exact=ev["exact"],
                                        val_digit=ev["digit"],
                                        per_op={k: ev[k] for k in OPS}))
            dt = time.time() - t0
            print(f"step {step:6d} loss {loss.item():.4f} "
                  f"val_exact {ev['exact']:.4f} digit {ev['digit']:.4f} "
                  f"({dt:.0f}s)", flush=True)
            if ev["exact"] >= 0.9999:
                perfect_streak += 1
                if perfect_streak >= 3 and step > 4000:
                    print("perfect streak -> early stop", flush=True)
                    break
            else:
                perfect_streak = 0

    # final battery
    model.eval()
    fin = {"val": evaluate(model, d["val"], args.W, device),
           "test_uniform": evaluate(model, d["test_uniform"], args.W, device),
           "test_edges": evaluate(model, d["test_edges"], args.W, device),
           "band_a": evaluate(model, d["band_a"], args.W, device),
           "band_b": evaluate(model, d["band_b"], args.W, device)}
    curve["final"] = fin
    curve["wall_s"] = time.time() - t0
    # grokking transition: first eval >=0.9 after one <0.5
    tr = None
    pts = curve["points"]
    for i in range(1, len(pts)):
        if pts[i - 1]["val_exact"] < 0.5 and pts[i]["val_exact"] >= 0.9:
            tr = pts[i]["step"]
            break
    curve["grokking_step"] = tr
    torch.save({"model": model.state_dict(), "config": cfgd,
                "nparam": nparam}, os.path.join(CKPT, f"aluflop_{tag}.pt"))
    # never silently clobber a committed curve: pick a fresh name unless
    # --force (the 2026-10-24 checkpoint regen overwrote all four original
    # curves — recovered from git; the regen runs were bit-identical in their
    # final metrics, only the eval granularity differed)
    out = os.path.join(RES, f"curve_{tag}.json")
    if os.path.exists(out) and "--force" not in sys.argv:
        k = 2
        while os.path.exists(os.path.join(RES, f"curve_{tag}_{k}.json")):
            k += 1
        out = os.path.join(RES, f"curve_{tag}_{k}.json")
    with open(out, "w") as f:
        json.dump(curve, f, indent=1)
    print("curve ->", out)
    print(json.dumps({k: v["exact"] for k, v in fin.items()}, indent=1))
    print("grokking_step", tr, "wall", round(curve["wall_s"]), "s")


if __name__ == "__main__":
    main()
