#!/usr/bin/env python3
"""V1 — re-test the wave-1 T1 attention-pattern verdicts on BROAD batteries.

Original claims (INTERPRETABILITY_ON_MINFLOP.md / t1_attention.py, ONE 256-byte
buffer `list(range(256))` + one 64-byte control buffer):
  (a) self-mass ~= 1.0 on the query's own position
  (b) argmax == self on 100% of queries  (position not value)
  (c) sink mass < 1e-3, off-diagonal mass < 1e-3
  (d) entropy ~ 1e-14
  (e) self-score == designed SCALE 60 with min cross gap > 5

Batteries: 100 buffers x {uniform(64B), near-dup 2/4-symbol, all-zero, all-FF,
correlated identity/mult, anti-correlated, wave-1 BUF replica, bit-lane
families}, a length sweep {1,2,8,64,256,1024} x 30 uniform buffers, one 4096B
probe, plus the production ZFOD short-read path (out-of-buffer reads == 0).
"""
from __future__ import annotations

import os
import sys

import torch

_BAT = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_BAT)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from analysis.interpretability.common import (
    build_read_head, IOPositionBuffer, ATTN_MODE_ROPE)
from analysis.interpretability.battery.batteries import (
    SEEDS, byte_buffers, WAVE1_BUF, buf_lane_fractions)


def pattern_stats(buf):
    rh = build_read_head(buf)
    W = rh.attention()                                   # (S, S+1) w/ sink col
    S = W.shape[0]
    q_rows = torch.arange(1, S)
    self_mass = W[q_rows, q_rows + 1]
    off_mass = W[q_rows, 1:].sum(-1) - self_mass
    ent = -(W[q_rows] * (W[q_rows] + 1e-30).log()).sum(-1)
    sc = rh.raw_scores()
    offdiag = sc[q_rows].clone()
    rel = torch.arange(len(q_rows))
    offdiag[rel, q_rows] = -1e9
    read_ok = rh.read_all() == list(buf)
    return {
        "self_mass_min": float(self_mass.min()),
        "argmax_self_frac": float((W[q_rows, 1:].argmax(-1) == q_rows).float().mean()),
        "sink_mass_max": float(W[:, 0].max()),
        "offdiag_mass_max": float(off_mass.max()),
        "entropy_mean": float(ent.mean()),
        "self_score_mean": float(sc[q_rows, q_rows].mean()),
        "self_score_min": float(sc[q_rows, q_rows].min()),
        "cross_gap_min": float((sc[q_rows, q_rows] - offdiag.max(-1).values).min()),
        "read_exact": bool(read_ok),
    }


def family_sweep():
    families = [
        ("uniform", 64), ("near_dup_2sym", 64), ("near_dup_4sym", 64),
        ("all_zero", 64), ("all_ff", 64), ("correlated_ident", 64),
        ("correlated_mult", 64), ("anti_correlated", 64),
        ("wave1_buf", 64), ("bit_lane_under", 64), ("bit_lane_at_thresh", 64),
        ("bit_lane_over", 64),
    ]
    out = {}
    for fam, size in families:
        seed = SEEDS["buf_uniform"] if fam == "uniform" else SEEDS["buf_adversarial"]
        bufs = byte_buffers(fam, 100, size, seed)
        rows = [pattern_stats(b) for b in bufs]
        agg = {}
        for k in rows[0]:
            if k == "read_exact":
                agg[k] = sum(r[k] for r in rows)
            else:
                agg[k + "_min_across_bufs"] = min(r[k] for r in rows)
                agg[k + "_max_across_bufs"] = max(r[k] for r in rows)
        out[f"{fam}(N={size})"] = {"n_buffers": len(bufs), **agg}
    return out


def length_sweep():
    out = {}
    for size, nbuf in [(1, 30), (2, 30), (8, 30), (64, 30), (256, 30),
                       (1024, 30), (4096, 1)]:
        bufs = byte_buffers("uniform", nbuf, size, SEEDS["buf_uniform"] + size)
        rows = [pattern_stats(b) for b in bufs]
        out[f"uniform(N={size})"] = {
            "n_buffers": nbuf,
            "self_mass_min": min(r["self_mass_min"] for r in rows),
            "argmax_self_frac_min": min(r["argmax_self_frac"] for r in rows),
            "sink_mass_max": max(r["sink_mass_max"] for r in rows),
            "entropy_mean_max": max(r["entropy_mean"] for r in rows),
            "cross_gap_min": min(r["cross_gap_min"] for r in rows),
            "reads_exact": sum(r["read_exact"] for r in rows),
        }
    return out


def wave1_buf_lanes():
    """Quantify the erratum's description of wave-1's own BUF."""
    return {"wave1_BUF_lane_fractions": buf_lane_fractions(WAVE1_BUF)}


def zfod_short_read():
    """Production read path beyond EOF: bytes outside the buffer read 0."""
    ok = 0
    n = 50
    for i, buf in enumerate(byte_buffers("uniform", n, 64,
                                         SEEDS["buf_uniform"] + 999)):
        b = IOPositionBuffer(0, 8)
        b.extend(buf)
        want = list(buf[-3:]) + [0] * 7
        got = b.read_run_neural(len(buf) - 3, 10, attn_mode=ATTN_MODE_ROPE,
                                compute_dtype=torch.float32)
        ok += int(got == want)
    return {"n_buffers": n, "exact_short_read_rate": ok / n}


def run():
    return {
        "families": family_sweep(),
        "length_sweep": length_sweep(),
        "wave1_buf_lanes": wave1_buf_lanes(),
        "zfod_short_read": zfod_short_read(),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=1))
