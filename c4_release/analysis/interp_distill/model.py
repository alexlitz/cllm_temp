#!/usr/bin/env python3
"""model.py — a deliberately STANDARD tiny transformer for the ALU task.

No hand-built structure beyond the tokenization (corpus.py): learned token
embedding, learned positional embedding, 2 pre-LN blocks (4-head causal
self-attention, GELU MLP 4x), final LN, untied linear head.  Named submodules
expose clean hook points for the analysis batteries:
    block_{i}.attn.qkv / attn.proj / mlp.fc1 / mlp.act / mlp.fc2
`forward(tokens, sites=True)` additionally returns residual-stream sites
embed / mid (after block 0) / late (after block 1).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .corpus import VOCAB


class CausalSelfAttn(nn.Module):
    def __init__(self, d, n_head):
        super().__init__()
        assert d % n_head == 0
        self.n_head = n_head
        self.hd = d // n_head
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)

    def forward(self, x, head_mask=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.hd).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.hd).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.hd).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.hd)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool,
                                      device=x.device), 1)
        att = att.masked_fill(mask, float("-inf"))
        att = F.softmax(att, dim=-1)
        y = att @ v                              # (B, H, T, hd)
        if head_mask is not None:                # analysis: mask heads;
            y = y * head_mask.view(B, -1, 1, 1).to(y.dtype)  # (B,n_head) or (B,H,1,1)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class MLP(nn.Module):
    def __init__(self, d, mult=4):
        super().__init__()
        self.fc1 = nn.Linear(d, mult * d)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(mult * d, d)

    def forward(self, x, neuron_mask=None):
        h = self.act(self.fc1(x))
        if neuron_mask is not None:              # analysis: mask neurons;
            h = h * neuron_mask.to(h.dtype)      # shape (B, 1, H)
        return self.fc2(h)


class Block(nn.Module):
    def __init__(self, d, n_head, mult=4):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = CausalSelfAttn(d, n_head)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = MLP(d, mult)

    def forward(self, x, head_mask=None, neuron_mask=None):
        x = x + self.attn(self.ln1(x), head_mask)
        x = x + self.mlp(self.ln2(x), neuron_mask)
        return x


class TinyALU(nn.Module):
    def __init__(self, seq_len, d_model=192, n_layer=2, n_head=4, mult=4,
                 vocab=VOCAB):
        super().__init__()
        self.tok = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(seq_len, d_model)
        self.blocks = nn.ModuleList(
            [Block(d_model, n_head, mult) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)
        self.seq_len = seq_len
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, tokens, sites=False, head_masks=None, neuron_masks=None):
        """tokens (B, T) int64.  head_masks/neuron_masks: {layer_idx: tensor}."""
        B, T = tokens.shape
        x = self.tok(tokens) + self.pos(torch.arange(T, device=tokens.device))
        out = {"embed": x}
        for i, b in enumerate(self.blocks):
            hm = head_masks.get(i) if head_masks else None
            nm = neuron_masks.get(i) if neuron_masks else None
            x = b(x, hm, nm)
            out[f"after{i}"] = x
        x = self.ln_f(x)
        logits = self.head(x)
        if sites:
            n = len(self.blocks)
            out["mid"] = out["after0"]
            out["late"] = out[f"after{n - 1}"]
            return logits, out
        return logits
