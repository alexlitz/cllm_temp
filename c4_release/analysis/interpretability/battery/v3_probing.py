#!/usr/bin/env python3
"""V3 — re-test the wave-1 T3 linear-probing verdicts on BROAD batteries.

Original claims (t3_probing.py; train/eval = two 128-byte random buffers, and
one 384/128 split of 512 uniform 16-bit pairs for the ALU):
  (a) byte value decodes from the 8 value-bit lanes at held-out R2 ~= 1.0
  (b) byte value NOT from the 32 rotary lanes (R2 ~ -3.9)
  (c) the RoPE offset is NOT linearly decodable from the rotary lanes
  (d) operand A decodes only PARTIALLY from ALU FFN hidden (R2 0.58)

Batteries: 2048-byte buffers (1024 train / 1024 eval rows) per family, both
in-family held-out and cross-family (train uniform -> eval family); short-range
offset probes at N=8/16/32 with DISJOINT eval offsets; ALU operand families
{uniform16, b_zero, b_const, equal, zipf, boundary, tiny}.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

_BAT = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_BAT)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from analysis.interpretability.common import build_read_head, build_alu_ffn, D_IN
from analysis.interpretability.battery.batteries import (
    SEEDS, byte_buffers, operand_pairs)


def ridge(X, y, lam=1e-6):
    X = X.double(); y = y.double()
    A = X.T @ X + lam * torch.eye(X.shape[1], dtype=X.dtype)
    return torch.linalg.solve(A, X.T @ y)


def r2(X, y, w):
    X = X.double(); y = y.double()
    pred = X @ w
    ss = ((y - y.mean()) ** 2).sum()
    if float(ss) == 0.0:
        return None            # constant target: R^2 undefined (0/0)
    return float(1 - ((y - pred) ** 2).sum() / ss)


def _rows(buf):
    rh = build_read_head(buf)
    return rh.x[0, 1:], rh.d_pos          # (N, 40), 32


def read_head_probes():
    fams = ["uniform", "near_dup_2sym", "near_dup_4sym", "all_zero",
            "all_ff", "correlated_ident", "correlated_mult",
            "anti_correlated", "bit_lane_over"]
    bufs = {f: byte_buffers(f, 1, 2048, SEEDS["probing"] + i)[0]
            for i, f in enumerate(fams)}
    out = {}
    # in-family held-out (train first 1024 rows, eval last 1024)
    for f, buf in bufs.items():
        X, dp = _rows(buf)
        Xtr, Xev = X[:1024], X[1024:]
        ytr = torch.tensor(buf[:1024], dtype=torch.float64)
        yev = torch.tensor(buf[1024:], dtype=torch.float64)
        w_val = ridge(Xtr[:, dp:], ytr)
        w_rot = ridge(Xtr[:, :dp], ytr)
        out[f"in_family/{f}"] = {
            "byte_from_8_bitlanes_R2": r2(Xev[:, dp:], yev, w_val),
            "byte_from_32_rotary_lanes_R2": r2(Xev[:, :dp], yev, w_rot)}
    # cross-family: train on uniform, eval on each family (value lanes only)
    Xu, dpu = _rows(bufs["uniform"])
    w_val = ridge(Xu[:1024, dpu:],
                  torch.tensor(bufs["uniform"][:1024], dtype=torch.float64))
    for f, buf in bufs.items():
        X, dp = _rows(buf)
        yev = torch.tensor(buf[1024:], dtype=torch.float64)
        out[f"train_uniform_eval/{f}"] = {
            "byte_from_8_bitlanes_R2": r2(X[1024:, dp:], yev, w_val)}
    return out


def offset_probes():
    """(c) RoPE offset from the rotary lanes, incl. SHORT ranges and disjoint
    eval offsets (rotary lanes are a pure function of offset -> in-range eval
    would be memorization; we eval on UNSEEN offsets)."""
    out = {}
    for N, n_train in ((8, 4), (16, 8), (32, 16), (128, 64), (1024, 512),
                       (2048, 1024)):
        buf = byte_buffers("uniform", 1, N, SEEDS["probing"] + 500 + N)[0]
        X, dp = _rows(buf)
        offs = torch.arange(1, N + 1, dtype=torch.float64)
        tr = torch.arange(n_train)
        ev = torch.arange(n_train, N)
        w = ridge(X[tr, :dp], offs[tr])
        out[f"N={N}"] = {
            "train_offsets": f"1..{n_train}",
            "eval_offsets": f"{n_train + 1}..{N}",
            "offset_from_rotary_R2_disjoint": r2(X[ev, :dp], offs[ev], w),
            "offset_from_rotary_R2_inrange_memorization":
                r2(X[tr, :dp], offs[tr], w)}
    # lowest / highest freq lane pairs at the broad range
    buf = byte_buffers("uniform", 1, 2048, SEEDS["probing"] + 501)[0]
    X, dp = _rows(buf)
    offs = torch.arange(1, 2049, dtype=torch.float64)
    for nm, sl in (("lowest_freq_pair", slice(0, 2)),
                   ("highest_freq_pair", slice(30, 32))):
        w = ridge(X[:1024, sl], offs[:1024])
        out[f"2048/{nm}"] = r2(X[1024:, sl], offs[1024:], w)
    return out


def alu_operand_a_probes():
    alu = build_alu_ffn()

    def hidden16(a, b):
        X = torch.zeros(len(a), D_IN, dtype=torch.float64)
        for k in range(4):
            X[:, k] = torch.as_tensor((a >> (8 * k)) & 0xFF, dtype=torch.float64)
            X[:, 4 + k] = torch.as_tensor((b >> (8 * k)) & 0xFF, dtype=torch.float64)
        X[:, 9] = torch.as_tensor(a, dtype=torch.float64)
        X[:, 11] = torch.as_tensor(b, dtype=torch.float64)
        return alu.hidden(X)

    fams = ["uniform16", "b_zero16", "b_const16", "equal16", "zipf16",
            "boundary16", "tiny16"]
    exhaustive = {"boundary16", "tiny16"}       # deterministic full grids

    def draw(f, seed):
        if f in exhaustive:
            return operand_pairs(f, 0, 0)
        return operand_pairs(f, 5000, seed)

    data = {}
    for i, f in enumerate(fams):
        a, b = draw(f, SEEDS["probing"] + 100 + i)
        n = len(a) // 2
        H = hidden16(a, b)
        y = torch.as_tensor(a, dtype=torch.float64)
        w = ridge(H[:n], y[:n])
        data[f] = {"n_train": int(n), "n_eval": int(len(a) - n),
                   "in_family_R2": r2(H[n:], y[n:], w)}
    # cross-family: train uniform, eval each
    au, bu = draw("uniform16", SEEDS["probing"] + 199)
    Hu = hidden16(au, bu)
    wu = ridge(Hu[:2500], torch.as_tensor(au[:2500], dtype=torch.float64))
    for i, f in enumerate(fams):
        a, b = draw(f, SEEDS["probing"] + 200 + i)
        H = hidden16(a, b)
        y = torch.as_tensor(a, dtype=torch.float64)
        n = len(a) // 2
        data[f]["train_uniform_eval_R2"] = r2(H[n:], y[n:], wu)
    return data


def run():
    return {
        "read_head": read_head_probes(),
        "offset": offset_probes(),
        "alu_operand_a": alu_operand_a_probes(),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=1, default=str))
