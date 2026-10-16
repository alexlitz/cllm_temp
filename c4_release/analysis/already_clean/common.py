# common.py — shared infra for the "Neural Networks Are Already Clean" testbed.
#
# Subject: the trained 10-digit addition transformer (transfer_trained/
# train_addition.py architecture) at multiple widths. Ground truth for the
# census is the addition algorithm's intermediates, which are EXACT by
# construction for every sample (a_k, b_k, carry c_k, partial sum s_k).
from __future__ import annotations
import os, sys, json
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
DEV = "cuda:0" if torch.cuda.is_available() else "cpu"
ND = 10          # digits per operand
VOCAB = 12
SEQ = 33
ANS_START = 2 * ND + 2          # index of '=' token (answer r_k predicted from prefix ending at 21+k)
TOK = {c: i for i, c in enumerate("0123456789+=")}


def encode(a, b):
    s = str(a).zfill(ND)[::-1]
    t = str(b).zfill(ND)[::-1]
    r = str(a + b).zfill(ND + 1)[::-1]
    toks = [TOK[c] for c in s] + [TOK["+"]] + [TOK[c] for c in t] + [TOK["="]] + [TOK[c] for c in r]
    return toks


def make_batch(rng, bs, with_hi=True):
    """Random (a,b); ~half forced to produce the 11th digit (same scheme as training)."""
    a = rng.integers(0, 10 ** ND, size=bs)
    b = rng.integers(0, 10 ** ND, size=bs)
    if with_hi:
        hi = rng.random(bs) < 0.5
        b[hi] = 10 ** ND - 1 - rng.integers(0, 10 ** 7, size=int(hi.sum()))
    return a, b


def features(a, b):
    """Ground-truth algorithm features per answer position k=0..10.

    Returns dict of arrays (bs, 11): a_k, b_k (padded 0 beyond 9), c_k carry-in,
    s_k = a_k+b_k+? (raw digit sum a_k+b_k, 0..18; padded 0), r_k output digit,
    c_out_k carry-out.
    """
    K = ND + 1
    A = np.zeros((len(a), K), dtype=np.int64)
    B = np.zeros((len(a), K), dtype=np.int64)
    for k in range(K):
        A[:, k] = (a // (10 ** k)) % 10 if k < ND else 0
        B[:, k] = (b // (10 ** k)) % 10 if k < ND else 0
    S = A + B
    C_in = np.zeros_like(A)
    C_out = np.zeros_like(A)
    for k in range(K):
        C_in[:, k] = 0 if k == 0 else C_out[:, k - 1]
        C_out[:, k] = (A[:, k] + B[:, k] + C_in[:, k]) >= 10
    R = (A + B + C_in) % 10
    return dict(a=A, b=B, s=S, c=C_in.astype(np.int64), r=R)


# ---------------------------------------------------------------- model
import torch.nn as nn


class Adder(nn.Module):
    """Same architecture as transfer_trained.train_addition.TinyAdder, parameterized."""

    def __init__(self, d=128, n_layers=2, n_heads=4):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, d)
        self.pos = nn.Embedding(SEQ, d)
        self.blocks = nn.ModuleList()
        for _ in range(n_layers):
            self.blocks.append(nn.ModuleDict(dict(
                ln1=nn.LayerNorm(d),
                attn=nn.MultiheadAttention(d, n_heads, batch_first=True),
                ln2=nn.LayerNorm(d),
                mlp=nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)))))
        self.lnf = nn.LayerNorm(d)
        self.unemb = nn.Linear(d, VOCAB, bias=False)
        self.d, self.n_layers, self.n_heads = d, n_layers, n_heads

    def forward(self, x, cache=None):
        B, T = x.shape
        h = self.emb(x) + self.pos(torch.arange(T, device=x.device))
        mask = torch.where(torch.ones(T, T, device=x.device).tril().bool(), 0.0, float("-inf"))
        for bi, blk in enumerate(self.blocks):
            a_in = blk["ln1"](h)
            attn_out, _ = blk["attn"](a_in, a_in, a_in, attn_mask=mask, need_weights=False)
            h = h + attn_out
            m_in = blk["ln2"](h)
            pre = m_in @ blk["mlp"][0].weight.T + blk["mlp"][0].bias
            act = torch.nn.functional.gelu(pre)          # post-GELU MLP hidden (census target)
            m = act @ blk["mlp"][2].weight.T + blk["mlp"][2].bias
            h = h + m
            if cache is not None:
                cache.setdefault(f"L{bi}_mlp_act", []).append(act.detach())
                cache.setdefault(f"L{bi}_resid", []).append(h.detach())
                cache.setdefault(f"L{bi}_attn_out", []).append(attn_out.detach())
        h = self.lnf(h)
        return self.unemb(h)


def greedy_eval(model, rng, n=2000, bs=256):
    """Exact-match accuracy, autoregressive greedy decode (same protocol as training)."""
    model.eval()
    correct = 0
    remaining = n
    with torch.no_grad():
        while remaining > 0:
            b_ = min(bs, remaining)
            a, b = make_batch(rng, b_)
            prompts = [encode(int(ai), int(bi))[:ANS_START] for ai, bi in zip(a, b)]
            cur = torch.tensor(prompts, device=DEV)
            gen = []
            for _ in range(ND + 1):
                logits = model(cur)
                nxt = logits[:, -1].argmax(-1, keepdim=True)
                gen.append(nxt)
                cur = torch.cat([cur, nxt], dim=1)
            gen = torch.cat(gen, 1).cpu().numpy()
            for ai, bi, g in zip(a, b, gen):
                r = str(int(ai) + int(bi)).zfill(ND + 1)[::-1]
                if "".join(str(x) for x in g) == r:
                    correct += 1
            remaining -= b_
    model.train()
    return correct / n
