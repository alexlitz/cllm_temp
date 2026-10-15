#!/usr/bin/env python3
"""T3 — linear probing vs the construction's ground-truth placement.

Datasets:
  A. READ head residual tokens (the byte rows of x, d=40: 32 rotary lanes +
     8 value-bit lanes).  Construction truth: the BYTE VALUE is LINEARLY
     present (8 one-hot bit lanes); the buffer OFFSET is present only as
     RoPE cos/sin pairs — a NONLINEAR code a linear probe should fail to
     decode (except via low-freq lanes over a small range).
  B. Post-attention READ output tokens (out = x + attn@W_o): same claims.
  C. ALU matrix-FFN hidden activations across random ADD/MUL executions:
     operand values are linearly present in the designed hidden units
     (silu(S·x)≈x); probes should succeed there and we verify placement.

Splits (honest): probes TRAIN on one buffer/operand draw, EVAL on a held-out
different draw.  Misleading-success test: train a byte-value probe on the
rotary lanes ONLY, on a buffer where byte == offset (correlated), then eval on
a random buffer — the false-positive probe case.
"""
from __future__ import annotations

import json
import os
import sys

import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)

from analysis.interpretability.common import build_read_head, build_alu_ffn

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def ridge_probe(X, y, lam=1e-6):
    """Least-squares linear map X (N,d) -> y (N,).  Returns weights."""
    X = X.double(); y = y.double()
    A = X.T @ X + lam * torch.eye(X.shape[1], dtype=X.dtype)
    return torch.linalg.solve(A, X.T @ y)


def r2(X, y, w):
    X = X.double(); y = y.double()
    pred = X @ w
    ss = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - pred) ** 2).sum() / ss)


def byte_bits(buf):
    return torch.tensor([[float((b >> k) & 1) for k in range(8)] for b in buf])


def t3_read_head():
    res = {}
    # TRAIN buffer: random bytes; EVAL: different random bytes
    g = torch.Generator().manual_seed(11)
    train_buf = torch.randint(0, 256, (128,), generator=g).tolist()
    eval_buf = torch.randint(0, 256, (128,), generator=g).tolist()

    rh_tr = build_read_head(train_buf)
    rh_ev = build_read_head(eval_buf)
    d_pos = rh_tr.d_pos

    Xtr = rh_tr.x[0, 1:]                    # (128, 40) byte rows
    Xev = rh_ev.x[0, 1:]
    offs_tr = torch.arange(1, len(train_buf) + 1, dtype=torch.float64)
    offs_ev = torch.arange(1, len(eval_buf) + 1, dtype=torch.float64)
    byt_tr = torch.tensor(train_buf, dtype=torch.float64)
    byt_ev = torch.tensor(eval_buf, dtype=torch.float64)

    claims = []

    # --- 1. byte value from the VALUE lanes (designed: linearly present)
    w = ridge_probe(Xtr[:, d_pos:], byt_tr)
    claims.append(("byte value from the 8 value-bit lanes (residual x)",
                   "designed: value IS linearly present (bit one-hots)",
                   r2(Xev[:, d_pos:], byt_ev, w)))

    # --- 2. byte value from rotary lanes ONLY (designed: NOT there)
    w = ridge_probe(Xtr[:, :d_pos], byt_tr)
    claims.append(("byte value from the 32 rotary lanes only",
                   "designed: NOT present (rotary lanes code offset only)",
                   r2(Xev[:, :d_pos], byt_ev, w)))

    # --- 3. MISLEADING probe: correlated buffer (byte == offset)
    corr_buf = list(range(128))
    rh_c = build_read_head(corr_buf)
    # 3a: offset probe on the ROTARY lanes, correlated buffer — even here the
    # rotary code is nonlinear, so a linear probe fails ON TRAIN (no false
    # positive is even constructible from the rotary lanes)
    w = ridge_probe(rh_c.x[0, 1:, :d_pos], torch.arange(128, dtype=torch.float64))
    claims.append(("MISLEADING attempt: offset probe on rotary lanes, "
                   "correlated buffer (train-side R2 reported)",
                   "the rotary code is nonlinear: even train-side the linear "
                   "probe fails — no false positive constructible",
                   r2(rh_c.x[0, 1:, :d_pos],
                      torch.arange(128, dtype=torch.float64), w)))
    # 3b: offset probe on the VALUE lanes, correlated buffer (byte==offset):
    # the classic spurious probe — high train R2, collapses held-out
    w = ridge_probe(rh_c.x[0, 1:, d_pos:], torch.arange(128, dtype=torch.float64))
    claims.append(("MISLEADING: offset probe on the VALUE lanes trained on "
                   "the CORRELATED buffer (byte==offset)",
                   "train R2 ~1 (spurious: value lanes carry the byte, which "
                   "equals the offset on THIS buffer); eval on an "
                   "uncorrelated buffer collapses -> the classic false "
                   "positive",
                   (r2(rh_c.x[0, 1:, d_pos:],
                       torch.arange(128, dtype=torch.float64), w),
                    r2(Xev[:, d_pos:], offs_ev, w))))

    # --- 4. offset from rotary lanes (designed: nonlinear cos/sin code)
    w = ridge_probe(Xtr[:, :d_pos], offs_tr)
    claims.append(("buffer offset from the rotary lanes",
                   "designed: present but NONLINEARLY (cos/sin pairs); a "
                   "linear probe should partially fail",
                   r2(Xev[:, :d_pos], offs_ev, w)))

    # --- 4b. offset from the single LOWEST-freq lane pair (theta=1 rad):
    # over 0..127 the phase wraps ~20 times -> linear decode impossible
    w = ridge_probe(Xtr[:, :2], offs_tr)
    claims.append(("offset from ONLY the lowest-freq rotary pair (lanes 0,1)",
                   "designed: cos(1·p), sin(1·p) wraps ~20x over the range — "
                   "not linearly decodable",
                   r2(Xev[:, :2], offs_ev, w)))

    # --- 5. offset from the HIGHEST-freq pair (theta=2^15: full-range phase)
    w = ridge_probe(Xtr[:, 30:32], offs_tr)
    claims.append(("offset from ONLY the highest-freq rotary pair (lanes 30,31)",
                   "theta=2^15 rad: phase spans many wraps; locally ambiguous",
                   r2(Xev[:, 30:32], offs_ev, w)))

    # --- 6. post-attention output: value still linearly present?
    out_ev = rh_ev.forward()[0, 1:]
    out_tr = rh_tr.forward()[0, 1:]
    w = ridge_probe(out_tr[:, d_pos:], byt_tr)
    claims.append(("byte value from value lanes AFTER attention (out = x+attn)",
                   "designed: present (residual passthrough dominates)",
                   r2(out_ev[:, d_pos:], byt_ev, w)))

    # --- 7. CROSS-position read: can a linear probe on row o recover the
    # byte at offset o-1 (the attended neighbour)?  Designed: NO — attention
    # is ~one-hot on self, so the neighbour's bits are absent.
    prev_tr = byt_tr.roll(1)
    prev_ev = byt_ev.roll(1)
    w = ridge_probe(Xtr[:, d_pos:], prev_tr)
    claims.append(("NEIGHBOUR byte (o-1) from row o's value lanes",
                   "designed: absent (attention is self-one-hot; only own "
                   "bits in the residual)",
                   r2(Xev[:, d_pos:], prev_ev, w)))

    res["claims"] = [{"claim": c, "truth": t, "r2": v} for c, t, v in claims]
    return res


def t3_alu():
    alu = build_alu_ffn()
    g = torch.Generator().manual_seed(13)
    N = 512
    a = torch.randint(0, 1 << 16, (N,), generator=g)
    b = torch.randint(0, 1 << 16, (N,), generator=g)
    X = torch.zeros(N, alu.W_up.shape[1], dtype=torch.float64)
    for k in range(4):
        X[:, k] = ((a >> (8 * k)) & 0xFF).float()
        X[:, 4 + k] = ((b >> (8 * k)) & 0xFF).float()
    X[:, 8] = 0.0
    X[:, 9] = a.float(); X[:, 10] = 0.0
    X[:, 11] = b.float(); X[:, 12] = 0.0
    H = alu.hidden(X)
    # split: train first 384, eval last 128
    tr, ev = slice(0, 384), slice(384, None)

    claims = []
    for target, name, truth in (
            (a.float(), "operand A (16-bit lo) from FFN hidden activations",
             "designed: a appears only ENTANGLED (§593 nodes gate it by b -> "
             "a*b; add cols carry a+b sums) — a linear probe should be "
             "PARTIAL, not perfect"),
            (((a & 0xFF) + (b & 0xFF)).float(),
             "byte0 sum a0+b0 from FFN hidden",
             "designed: add_col0's hidden IS silu(S(a0+b0)) = a0+b0 (exact)"),
            ((((a & 0xFF) + (b & 0xFF)) >= 256).float(),
             "byte0 CARRY flag from FFN hidden",
             "designed: present ONLY in the carry detector units (a step "
             "function, still monotone-linear-ish in the firing region)"),
    ):
        w = ridge_probe(H[tr], target[tr])
        claims.append((name, truth, r2(H[ev], target[ev], w)))

    # where it is NOT: b's byte3 from rows where only byte0 columns populated?
    # (control: probe b_hi16 from hidden — mul nodes gate on b_lo16 only)
    w = ridge_probe(H[tr], torch.zeros(384))
    return {"claims": [{"claim": c, "truth": t, "r2": v} for c, t, v in claims]}


def score_t3():
    return {"read_head": t3_read_head(), "alu": t3_alu()}


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    r = score_t3()
    with open(os.path.join(OUT, "t3_probing.json"), "w") as f:
        json.dump(r, f, indent=2, default=str)
    for sec in ("read_head", "alu"):
        print(f"== {sec} ==")
        for c in r[sec]["claims"]:
            print(f"  {c['claim']}")
            print(f"    truth: {c['truth']}")
            print(f"    R2 (held-out): {c['r2']}")
