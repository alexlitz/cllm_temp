"""Row-substitution engine for per-opcode UNIT lemmas on the canonical 0.5B weights.

Structure used (asserted on the npz): layers 7..21 have no attention weights, so from
the layer-7 input onward a row's computation is position-wise except for the
attention of layers 22 and 23.  A unit lemma fixes a REAL reference context (one
single-step case built exactly as in p05b_e2e: program prompt, previous frame,
emitted frame), picks the emitting row of one output token, and replaces the row's
operand lanes at a chosen layer input with the nominal encoding of every value u of the
unit's input domain.  The rest of that row and every other row stay as in the reference
forward.  It then evaluates the rest of the network for that row with the real weights
(MLPs of layers L..23, attention of 22/23 against the reference keys/values of rows
< p plus the row's own recomputed key/value) and the tied head, and compares the
argmax with the spec token.

The resulting statement is CONDITIONAL on H_ROW: the row's non-operand lanes equal the
reference row's (other contexts with the same (op, offset) give the same lanes), and
the operand lanes carry the nominal encoding.  p05b_unit_engine.invariance() measures
H_ROW (BATTERY).

Evaluation order: CSR products (p05b_model order='csr'), attention as
softmax(q k^T / 8) v in fp32 with the reference rows first (a fixed order).  The decode
lemma (order-free) is applied separately; here the argmax margin is also reported.
"""
from __future__ import annotations
import math, os, sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import p05b_model as PM  # noqa: E402
import p05b_spec as S  # noqa: E402
from c4_min import isa  # noqa: E402

_M = {}


def model():
    if "m" not in _M:
        m = PM.Sparse05B(order="csr")
        for L in range(7, 22):
            for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
                kind, Mx = m.layers[L][nm]
                assert Mx.nnz == 0, (L, nm)       # position-wise layers
        _M["m"] = m
    return _M["m"]


def bands():
    from c4_min import autonomous_qwen05b_divmod_endpark as E
    return E.Bands()


def context(op, imm, st, mem=None):
    """Reference single-step context.  Returns (ids list, row_of(offset), cur frame)."""
    code = [isa.Instr(isa.NOP, 0), isa.Instr(op, imm)]
    pre = S.prompt(code)
    st = dict(st, pc=1)
    cur = S.step(op, imm, st, dict(mem or {}))
    ids = pre + S.frame_tokens(st) + S.frame_tokens(cur) + ([S.T_HALT] if cur["halt"] else [])
    base = len(pre) + 35            # index of the emitted frame's first token

    def row_of(k):                  # row whose argmax predicts emitted offset k
        return base + k - 1
    return ids, row_of, cur


class Ref:
    """Reference forward of one context with taps at every layer input."""

    def __init__(self, ids):
        m = model()
        self.ids = ids
        taps = {("pre", L): None for L in range(PM.NL)}
        taps.update({("mid", L): None for L in range(PM.NL)})
        taps["resid"] = None
        with torch.inference_mode():
            self.logits = m.forward(torch.tensor([ids]), taps=taps)[0]
        self.taps = {k: v[0] for k, v in taps.items()}
        c, s_ = m._rope(len(ids), 0)                # [1,1,T,64]
        self.cos, self.sin = c[0, 0], s_[0, 0]      # [T,64]
        self.kv = {}
        self.att_layers = [L for L in range(PM.NL) if m.layers[L]["q_proj"][1].nnz]
        for L in self.att_layers:
            d = m.layers[L]
            h = m._norm(self.taps[("pre", L)], d["n1"])
            k = m._apply(d["k_proj"], h).view(-1, PM.NKV, PM.HD)
            v = m._apply(d["v_proj"], h).view(-1, PM.NKV, PM.HD)
            k = k * self.cos[:, None] + m._rot(k) * self.sin[:, None]
            self.kv[L] = (k, v)

    def run_from(self, L0, p, X, want_x=False, mid=False, stop_at=None, at=None):
        """at: optional {layer: fn(x)} applied to the layer-L input (in place) before
        layer L runs (L > L0).  stop_at: return the layer-stop_at input instead."""
        """X: [N, 896] substituted layer-L0 inputs for row p.  Returns logits [N, 309]."""
        m = model()
        x = X.clone()
        cos, sin = self.cos[p], self.sin[p]
        with torch.inference_mode():
            for L in range(L0, PM.NL):
                if stop_at is not None and L == stop_at:
                    return x
                if at and L in at and L > L0:
                    x = x.clone()
                    at[L](x)
                d = m.layers[L]
                if L in self.att_layers and not (mid and L == L0):
                    h = m._norm(x, d["n1"])
                    q = m._apply(d["q_proj"], h).view(-1, PM.NH, PM.HD)
                    k = m._apply(d["k_proj"], h).view(-1, PM.NKV, PM.HD)
                    v = m._apply(d["v_proj"], h).view(-1, PM.NKV, PM.HD)
                    q = q * cos + m._rot(q) * sin
                    k = k * cos + m._rot(k) * sin
                    Kr, Vr = self.kv[L]
                    Kr, Vr = Kr[:p], Vr[:p]                       # rows < p
                    rep = PM.NH // PM.NKV
                    Kr_ = Kr.repeat_interleave(rep, 1)            # [p,14,64]
                    Vr_ = Vr.repeat_interleave(rep, 1)
                    k_ = k.repeat_interleave(rep, 1)              # [N,14,64]
                    v_ = v.repeat_interleave(rep, 1)
                    s_ref = torch.einsum("nhd,phd->nhp", q, Kr_) / 8.0
                    s_own = (q * k_).sum(-1, keepdim=True) / 8.0
                    s = torch.cat([s_ref, s_own], -1)
                    w = torch.softmax(s, -1)
                    a = torch.einsum("nhp,phd->nhd", w[..., :p], Vr_) + w[..., p:] * v_
                    x = x + m._apply(d["o_proj"], a.reshape(-1, PM.NH * PM.HD))
                h = m._norm(x, d["n2"])
                g = m._apply(d["gate_proj"], h)
                u = m._apply(d["up_proj"], h)
                x = x + m._apply(d["down_proj"], F.silu(g) * u)
            h = m._norm(x, m.nf)
            lg = m._apply(m.head, h)
            return (lg, x) if want_x else lg

    def selfcheck(self, p, L0=7, mid=False):
        """the engine reproduces the reference logits at row p bit-for-bit or nearly"""
        X = self.taps[("mid" if mid else "pre", L0)][p][None]
        lg = self.run_from(L0, p, X, mid=mid)[0]
        ref = self.logits[p]
        return float((lg - ref).abs().max()), int(lg.argmax()), int(ref.argmax())


def pat(v, n=8):
    """+-1.5 bit pattern of v (LSB first)"""
    return torch.tensor([1.5 if (v >> j) & 1 else -1.5 for j in range(n)], dtype=torch.float32)


def red(tok):
    return PM.to_reduced(tok)


def margins(lg, want):
    """lg [N,309], want LongTensor [N] reduced ids -> (ok mask, margin)"""
    lg = lg.double()
    ref = lg.gather(1, want[:, None])[:, 0]
    oth = lg.scatter(1, want[:, None], float("-inf")).max(1).values
    mg = ref - oth
    return mg > 0, mg
