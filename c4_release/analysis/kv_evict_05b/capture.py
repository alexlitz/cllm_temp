"""Capture per-row attention inputs of the llmvm-qwen2.5-0.5b weights on a real
teacher-forced context (prompt + the reference token stream).

Used by the eviction analysis (docs/KV_EVICTION_05B.md) to see, from the model's
own forward, which pre-RoPE key / query vectors each kv group and head produces.
It evaluates the same function as c4_min.fast_qwen05b.LeanVM.forward (it reuses
its layer tables), chunked, and records:
  K[L][g]  [T, HD]  pre-RoPE key of kv group g (all HD lanes)
  V[L][g]  [T, HD]
  Q[L][h]  [T, HD]  pre-RoPE query of every active head h
Nothing here feeds a value back into the model.
"""
from __future__ import annotations
import os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
os.environ.setdefault('PYTHONHASHSEED', '0')

import numpy as np
import torch
import torch.nn.functional as F

from c4_min import fast_qwen05b as FQ

HD, NKV, NL, GROUP = FQ.HD, FQ.NKV, FQ.NL, FQ.GROUP


def rope_tables(pos, inv_freq, dtype=torch.float32):
    freqs = pos.to(torch.float32)[:, None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rope(t, cos, sin):
    half = torch.cat((-t[..., HD // 2:], t[..., :HD // 2]), dim=-1)
    return t * cos + half * sin


@torch.no_grad()
def capture(vm, ids, chunk=1024, want_layers=None):
    """Teacher-forced forward over `ids` (one lane). Returns dict with K,V,Q (numpy fp32)
    and the argmax token after every position."""
    T = len(ids)
    want = set(range(NL)) if want_layers is None else set(want_layers)
    out = dict(K={}, V={}, Q={}, heads={}, argmax=np.zeros(T, dtype=np.int64))
    Kc = [[None] * NKV for _ in range(NL)]
    Vc = [[None] * NKV for _ in range(NL)]
    for L in range(NL):
        for g in range(NKV):
            Kc[L][g] = torch.zeros(T, HD)
            Vc[L][g] = torch.zeros(T, HD)
    for L, ly in enumerate(vm.layers):
        out['heads'][L] = [int(h) for h in ly['heads']]
    Ks = {L: torch.zeros(NKV, T, HD) for L in want}
    Vs = {L: torch.zeros(NKV, T, HD) for L in want}
    Qs = {L: torch.zeros(len(vm.layers[L]['heads']), T, HD) for L in want}
    for s0 in range(0, T, chunk):
        s1 = min(T, s0 + chunk)
        S = s1 - s0
        x = vm.embed([ids[s0:s1]])
        cos, sin = rope_tables(torch.arange(s0, s1), vm.inv_freq)
        for L, ly in enumerate(vm.layers):
            h = vm.rms(x, ly['ln1'])
            nh, nq = len(ly['heads']), ly['nq']
            qkv = ly['qkv'](h)
            kpre = qkv[:, nq:nq + NKV * HD].reshape(S, NKV, HD)
            v = qkv[:, nq + NKV * HD:].reshape(S, NKV, HD)
            k = rope(kpre.transpose(0, 1), cos, sin)                  # [NKV,S,HD]
            for g in range(NKV):
                Kc[L][g][s0:s1] = k[g]
                Vc[L][g][s0:s1] = v[:, g]
            if L in want:
                Ks[L][:, s0:s1] = kpre.transpose(0, 1)
                Vs[L][:, s0:s1] = v.transpose(0, 1)
            if nh:
                qpre = qkv[:, :nq].reshape(S, nh, HD).transpose(0, 1)    # [nh,S,HD]
                if L in want:
                    Qs[L][:, s0:s1] = qpre
                q = rope(qpre, cos, sin)
                a = torch.zeros(S, nh, HD)
                mask = torch.ones(S, s1, dtype=torch.bool).tril(s0)       # [S, s1] True = visible
                for hi, hh in enumerate(ly['heads'].tolist()):
                    g = hh // GROUP
                    sc = (q[hi] @ Kc[L][g][:s1].t()) * (HD ** -0.5)
                    sc = sc.masked_fill(~mask, float('-inf'))
                    w = torch.softmax(sc, dim=-1)
                    a[:, hi] = w @ Vc[L][g][:s1]
                x = x + ly['o'](a.reshape(S, nh * HD))
            h = vm.rms(x, ly['ln2'])
            gu = ly['gu'](h)
            x = x + ly['down'](F.silu(gu[:, :ly['nu']]) * gu[:, ly['nu']:])
        logits = vm.head(vm.rms(x, vm.norm))
        am = logits.argmax(dim=-1)
        if vm.head_mode == 'dedup':
            am = vm.cand_t[am]
        out['argmax'][s0:s1] = am.numpy()
    for L in want:
        out['K'][L] = Ks[L].numpy()
        out['V'][L] = Vs[L].numpy()
        out['Q'][L] = Qs[L].numpy()
    return out


def program_tokens(spec, max_steps=4096):
    A, V = FQ.load_A()
    from c4_min import run_v2_program_gate as G
    code = G.program(spec, A, V)
    prompt, expected, ref = FQ.draft(A, V, code, max_steps)
    return A, V, code, prompt, expected, ref
