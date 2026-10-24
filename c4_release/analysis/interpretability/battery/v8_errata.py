#!/usr/bin/env python3
"""V8 — quantify the three ALREADY-ERRATUM'd claims properly.

  (a) READ-head "causally inert" (wave-1) / "removable but NOT inert"
      (2026-10-16 erratum): N>=100 random buffers x EACH knockout
      {zero W_k, zero W_q, zero W_v, zero W_o} -> exact-match rates; the
      wave-1 BUF family + bit-lane families; a CLOSED-FORM prediction of when
      a broken-attention read stays exact (uniform blend decode), verified
      against every buffer; single-lane W_q/W_k knockouts (margin redundancy).
  (b) the "16 tiny load-bearing units" (SAE headline) -> 2 live + 14 dead
      constants: on the wave-1 matrix-FFN substrate, the full per-unit
      max|series| + nnz table over the battery union, isolating the dead
      neg-half family (silu(-SCALE*a) == -0.0 exactly) — the same mechanism
      the SAE erratum identified.  (The 63-unit SAE machine itself is NOT
      re-run here: interp_sae/minflop_machine.py has a readout() bug in
      flight; its 14/16 breakdown stays the erratum's numbers.)
  (c) the constant-target probe artifact: ridge R^2 with ss_tot clamped at
      1e-30 reports ~1.0 on an identically-zero series (the "probe R^2 > 0.9
      on dead units" mechanism), while the honest value is undefined.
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
    SEEDS, byte_buffers, operand_pairs, WAVE1_BUF, buf_lane_fractions)


# --------------------------------------------------------------------------- #
# (a) READ-head knockouts, N>=100 buffers per family
# --------------------------------------------------------------------------- #
def _knockout_exact(buf, which):
    rh = build_read_head(buf)
    with torch.no_grad():
        if which in ("W_k", "W_q", "W_v", "W_o"):
            getattr(rh.attn, which).zero_()
    return rh.read_all() == list(buf)


def _broken_attn_predicted_exact(buf):
    """Closed form (CAUSAL forward + BOS-sink column): with Q or K zeroed
    every score is 0, so byte row o's softmax is UNIFORM over its o+3 visible
    columns {sink, BOS key, bytes 0..o}.  decode(row o, bit b) = own_bit +
    (prefix sum of bit b over bytes 0..o)/(o+3).  A 1-bit is always right; a
    0-bit is right iff prefix_sum < (o+3)/2.  The read is exact iff this
    holds for every row and bit.  (Verified: reproduces wave-1's BUF artifact
    = exact AND the random-buffer 0/N breakage.)"""
    prefix = [0] * 8
    for o, byte in enumerate(buf):
        denom = o + 3
        for b in range(8):
            own = (byte >> b) & 1
            if own == 0 and 2 * prefix[b] >= denom:
                return False
            prefix[b] += own
    return True


def read_knockout_battery():
    out = {}
    fams = [("uniform", 16, 100), ("uniform", 64, 100),
            ("wave1_buf", 64, 1), ("bit_lane_under", 64, 30),
            ("bit_lane_at_thresh", 64, 30), ("bit_lane_over", 64, 30),
            ("near_dup_2sym", 64, 30), ("all_ff", 64, 30)]
    for fam, size, n in fams:
        seed = SEEDS["knockout"] + size + (0 if fam != "wave1_buf" else 99)
        bufs = byte_buffers(fam, n, size, seed)
        row = {"n_buffers": n, "n_bytes_total": n * size}
        for which in ("W_k", "W_q", "W_v", "W_o"):
            ex = sum(_knockout_exact(b, which) for b in bufs)
            row[f"zero_{which}_exact_rate"] = f"{ex}/{n}"
        if fam in ("uniform", "wave1_buf", "bit_lane_under",
                   "bit_lane_at_thresh", "bit_lane_over"):
            pred = np.array([_broken_attn_predicted_exact(b) for b in bufs])
            obs_k = np.array([_knockout_exact(b, "W_k") for b in bufs])
            obs_q = np.array([_knockout_exact(b, "W_q") for b in bufs])
            row["closed_form_agrees_with_W_k"] = int((pred == obs_k).sum())
            row["closed_form_agrees_with_W_q"] = int((pred == obs_q).sum())
        out[f"{fam}/N={size}"] = row
    # single-lane margin redundancy: W_q[j,j] and W_k[j,j] one at a time
    bufs = byte_buffers("uniform", 20, 64, SEEDS["knockout"] + 7)
    wrong = {"W_q": 0, "W_k": 0}
    total = {"W_q": 0, "W_k": 0}
    for b in bufs:
        for j in range(32):
            for m in wrong:
                rh = build_read_head(b)
                with torch.no_grad():
                    getattr(rh.attn, m)[j, j] = 0.0
                w = sum(1 for x, y in zip(rh.read_all(), b) if x != y)
                wrong[m] += w
                total[m] += len(b)
    out["single_lane_knockouts/uniform64x20_all32lanes"] = {
        "W_q_wrong_bytes": wrong["W_q"], "W_k_wrong_bytes": wrong["W_k"],
        "bytes_tested_per_matrix": total["W_q"]}
    return out


# --------------------------------------------------------------------------- #
# (b) tiny / dead units: per-unit max|series| + nnz over the battery union
# --------------------------------------------------------------------------- #
def tiny_units_table():
    alu = build_alu_ffn()
    batteries = []
    for i, (fam, n) in enumerate([("uniform16", 4096), ("tiny16", 0),
                                  ("boundary16", 0), ("uniform32", 2000)]):
        a, b = operand_pairs(fam, n, SEEDS["tiny"] + i)
        X = torch.zeros(len(a), D_IN, dtype=torch.float64)
        for k in range(4):
            X[:, k] = torch.as_tensor((a >> (8 * k)) & 0xFF, dtype=torch.float64)
            X[:, 4 + k] = torch.as_tensor((b >> (8 * k)) & 0xFF,
                                          dtype=torch.float64)
        X[:, 9] = torch.as_tensor(a & 0xFFFF, dtype=torch.float64)
        X[:, 10] = torch.as_tensor(a >> 16, dtype=torch.float64)
        X[:, 11] = torch.as_tensor(b & 0xFFFF, dtype=torch.float64)
        X[:, 12] = torch.as_tensor(b >> 16, dtype=torch.float64)
        # the remaining designed input lanes (bit slices, cmp delta, shift amt)
        X[:, 13] = torch.as_tensor((a >> 3) & 1, dtype=torch.float64)
        X[:, 14] = torch.as_tensor((b >> 3) & 1, dtype=torch.float64)
        X[:, 15] = torch.as_tensor(a - b, dtype=torch.float64)
        X[:, 16] = torch.as_tensor(a & 31, dtype=torch.float64)
        batteries.append((fam, X))
    rows = []
    for i, name in enumerate(alu.unit_names):
        rec = {"unit": name, "family": alu.unit_family[i]}
        for fam, X in batteries:
            h = alu.hidden(X)[:, i]
            wd = alu.W_down[:, i]
            contrib = h * wd.abs().max()          # per-unit write magnitude
            rec[f"max|h|/{fam}"] = float(h.abs().max())
            rec[f"nnz_h/{fam}"] = int((h != 0).sum())
            rec[f"max_write/{fam}"] = float(contrib.abs().max())
            rec[f"nnz_write/{fam}"] = int((contrib != 0).sum())
        rows.append(rec)
    neg = [r for r in rows if r["unit"].endswith("_neg")]
    summary = {
        "n_units": len(rows),
        "neg_half_units": [r["unit"] for r in neg],
        "neg_units_all_identically_zero": all(
            r[f"nnz_h/{fam}"] == 0 for r in neg for fam, _ in batteries),
        "units_with_zero_down_weight_contribution": [
            r["unit"] for r in rows
            if all(r[f"max_write/{fam}"] == 0.0 for fam, _ in batteries)
            and any(r[f"nnz_h/{fam}"] > 0 for fam, _ in batteries)],
        "note": ("the interp_sae 16-unit list is NOT re-measured here "
                 "(minflop_machine.py readout() bug in flight); this table is "
                 "the same dead-neg-half mechanism on wave-1's substrate"),
    }
    return {"summary": summary, "rows": rows,
            "n_rows_per_battery": {f: len(X) for f, X in batteries}}


# --------------------------------------------------------------------------- #
# (c) constant-target probe artifact
# --------------------------------------------------------------------------- #
def probe_artifact():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(512, 32, generator=g, dtype=torch.float64)
    y = torch.zeros(512, dtype=torch.float64)     # a dead (constant-0) series
    A = X.T @ X + 1e-6 * torch.eye(32, dtype=torch.float64)
    w = torch.linalg.solve(A, X.T @ y)
    pred = X @ w
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {
        "learned_probe_weights_all_zero": bool((w == 0).all()),
        "ss_res": ss_res, "ss_tot": ss_tot,
        "R2_with_erratum_clamp_1e-30": 1.0 - ss_res / max(ss_tot, 1e-30),
        "honest_R2": None,   # undefined (0/0)
    }


def run():
    return {
        "read_knockouts": read_knockout_battery(),
        "tiny_units": tiny_units_table(),
        "probe_artifact": probe_artifact(),
        "wave1_BUF_lane_fractions": buf_lane_fractions(WAVE1_BUF),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=1, default=str))
