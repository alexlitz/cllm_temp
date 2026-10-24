#!/usr/bin/env python3
"""attn_map.py — per-head attention-pattern roles (the arc's technique #1):
for each head, the mean attention from each result-query position to the token
regions (a digits, b digits, imm, op, seps, result prefix).  Patterns are
recomputed from the LN outputs captured with hooks (manual QKV replay, no
monkeypatching).  Writes results/attn_{tag}.json.
Usage: python -m analysis.interp_distill.attn_map --W 8 --tag W8
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from .analyze import load, layout

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OPS = ["ADD", "SUB", "MUL", "DIV", "MOD", "AND", "OR", "XOR", "SHL", "SHR",
       "EQ", "LT"]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--W", type=int, required=True)
    ap.add_argument("--tag", type=str, default=None)
    args = ap.parse_args()
    tag = args.tag or f"W{args.W}"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, corp, ck = load(args.W, tag, device)
    lay = layout(args.W)
    D, T = lay["D"], lay["T"]
    val = corp["val"]
    rng = np.random.default_rng(11)
    out = {}
    regions = dict(
        a=list(range(2, 2 + D)), b=list(range(2 + D + 1, 2 + 2 * D + 1)),
        imm=list(lay["pos_imm"]), op=[lay["pos_op"]],
        seps=[2 + 2 * D, 3 + 2 * D],
        result_prefix=[lay["pos_eq"]] + [lay["pos_r"](k)
                                         for k in range(D - 1)])
    for opi, op in enumerate(OPS):
        m = np.where(val["op"] == opi)[0]
        m = rng.choice(m, 512, replace=False)
        toks = torch.from_numpy(val["tokens"][m].astype(np.int64)).to(device)
        ln_out = {li: [] for li in range(len(model.blocks))}

        def mk(li):
            def hook(mod, inp, o):
                ln_out[li].append(o.detach())
            return hook

        hs = [model.blocks[li].ln1.register_forward_hook(mk(li))
              for li in range(len(model.blocks))]
        model(toks)
        for h in hs:
            h.remove()
        rec = {}
        for li, blk in enumerate(model.blocks):
            x = torch.cat(ln_out[li], 0)
            a = blk.attn
            B, Tt, C = x.shape
            q, k, _ = a.qkv(x).split(C, dim=2)
            q = q.view(B, Tt, a.n_head, a.hd).transpose(1, 2)
            k = k.view(B, Tt, a.n_head, a.hd).transpose(1, 2)
            att = (q @ k.transpose(-2, -1)) / (a.hd ** 0.5)
            mask = torch.triu(torch.ones(Tt, Tt, dtype=torch.bool,
                                         device=x.device), 1)
            att = torch.softmax(att.masked_fill(mask, float("-inf")), -1)
            P = att.float().mean(0).cpu()                  # (H, T, T)
            for h in range(P.shape[0]):
                row = {}
                for kpos in range(D):
                    qpos = lay["query"](kpos)
                    row[f"q{kpos}"] = {r: round(float(P[h, qpos, idx].mean()), 4)
                                       for r, idx in regions.items()}
                rec[f"L{li}H{h}"] = row
        out[op] = rec
    with open(os.path.join(RES, f"attn_{tag}.json"), "w") as f:
        json.dump(out, f)
    for li in range(len(model.blocks)):
        for h in range(4):
            regs = {}
            for op in out:
                r = out[op][f"L{li}H{h}"]["q0"]
                top = max(r, key=r.get)
                regs[op] = f"{top[:4]}:{r[top]:.2f}"
            print(f"L{li}H{h}", " ".join(f"{o}={v}" for o, v in regs.items()))


if __name__ == "__main__":
    main()
