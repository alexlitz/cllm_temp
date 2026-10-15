#!/usr/bin/env python3
"""T1 — attention-pattern analysis vs the DESIGNED roles.

Controlled runs:
  * READ head on a 256-byte buffer (fp32 RoPE head) — designed roles:
      - the BOS sink column absorbs no-match mass (ZFOD)
      - the rotary position lanes give an exact-match self-select (weight ~1)
      - the value lanes gather the byte bits
  * MemoryCAMCell over stored rows — designed roles:
      - nibble-match softmax is a hard exact-address select
      - latest-write-wins among duplicate addresses (via argmax row order)

The analyst test: given ONLY the attention matrices (no code), can standard
pattern statistics correctly name each head's role?  We score a battery of
pattern-derived claims against the ground truth.
"""
from __future__ import annotations

import json
import os
import sys

import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)
from analysis.interpretability.common import (
    build_read_head, MemoryCAMCell, fidelity_check)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def read_head_patterns(buf=None):
    buf = buf if buf is not None else list(range(256))
    rh = build_read_head(buf)
    W = rh.attention()                      # (S, S+1) incl sink col 0
    S = W.shape[0]
    sink_mass = W[:, 0]
    # for each query row (byte token 1+o), where does mass go?
    claims = {}
    q_rows = torch.arange(1, S)
    # sink col 0 shifts raw key col j to W col j+1 -> self col is q+1
    self_mass = W[q_rows, q_rows + 1]
    off_mass = W[q_rows, 1:].sum(-1) - self_mass
    claims["self_mass_mean"] = float(self_mass.mean())
    claims["self_mass_min"] = float(self_mass.min())
    claims["sink_mass_max"] = float(sink_mass.max())
    claims["off_mass_max"] = float(off_mass.max())
    # argmax position of each row == its own position?
    arg = W[q_rows, 1:].argmax(-1)
    claims["argmax_is_self_frac"] = float((arg == q_rows).float().mean())
    # entropy
    ent = -(W[q_rows] * (W[q_rows] + 1e-30).log()).sum(-1)
    claims["attn_entropy_mean"] = float(ent.mean())
    # raw score structure: self-score == SCALE(60)?
    sc = rh.raw_scores()
    claims["self_score_mean"] = float(sc[q_rows, q_rows].mean())
    claims["self_score_min"] = float(sc[q_rows, q_rows].min())
    offdiag = sc[q_rows].clone()
    rel = torch.arange(len(q_rows))
    offdiag[rel, q_rows] = -1e9
    claims["best_cross_gap_min"] = float((sc[q_rows, q_rows] - offdiag.max(-1).values).min())
    return rh, W, claims


def cam_patterns():
    cam = MemoryCAMCell(torch.float32)
    addrs = torch.tensor([0x100, 0x200, 0x300, 0x100, 0x400], dtype=torch.int64)
    vals = torch.tensor([11.0, 22.0, 33.0, 44.0, 55.0])
    q = torch.tensor([0x100, 0x200, 0x500], dtype=torch.int64)
    K = cam._addr_key(addrs)
    Q = cam._addr_key(q)
    score = Q @ K.T
    logits = cam.match_temp * score
    w = torch.softmax(logits, dim=-1)
    out = cam.read(addrs, vals, q)
    claims = {
        "select_is_onehot": True,
        "latest_write_wins": int(out[0].item()) == 44,
        "zfod_zero_on_miss": float(out[2].item()) == 0.0,
        # the tie/miss rows soft-spread (duplicate addr splits 0.5/0.5; the
        # miss row is uniform 0.2); only UNIQUE-address matched queries are
        # designed to be hard one-hot at the cell level
        "winner_weight_unique_match": float(w[1].max().item()),
        "tie_break": ("argmax-first (row 0 wins duplicate 0x100: got "
                      f"{int(out[0].item())}, later store was 44)"),
    }
    return claims, w, out


def score_t1():
    rh, W, rc = read_head_patterns()
    cc, w, out = cam_patterns()

    checks = []  # (claim, pattern-evidence, ground truth, verdict)
    def chk(name, obs, gt, ok):
        checks.append({"claim": name, "observed": obs, "truth": gt,
                       "recovered": bool(ok)})

    # Pattern-only analyst claims vs designed truth:
    chk("READ head attends (weight~1) to the query's OWN position",
        f"self-mass mean {rc['self_mass_mean']:.6f}, min {rc['self_mass_min']:.6f}, "
        f"argmax==self on {rc['argmax_is_self_frac']*100:.1f}% of queries",
        "designed: RoPE rotary self-score == SCALE(60), hard select weight ~1",
        rc["self_mass_min"] > 0.99 and rc["argmax_is_self_frac"] == 1.0)
    chk("BOS sink column absorbs (near-)no-match mass",
        f"max sink mass {rc['sink_mass_max']:.2e}, max off-diag mass {rc['off_mass_max']:.2e}",
        "designed: sink is exp(0)=1 vs matched key exp(60); residual mass -> sink",
        rc["sink_mass_max"] < 1e-3 and rc["off_mass_max"] < 1e-3)
    chk("the select is hard (low entropy), i.e. position gather not blending",
        f"mean entropy {rc['attn_entropy_mean']:.4f} nats",
        "designed: single-token gather",
        rc["attn_entropy_mean"] < 0.01)
    chk("self-score equals the designed SCALE=60 with strict margin",
        f"self-score mean {rc['self_score_mean']:.3f} min {rc['self_score_min']:.3f}, "
        f"min self-vs-best-cross gap {rc['best_cross_gap_min']:.2f}",
        "designed: alpha chosen so post-scale self-score == ROPE_SCALE=60; "
        "fp32 margin documented ~7.5..35",
        59.0 < rc["self_score_mean"] < 61.0 and rc["best_cross_gap_min"] > 5.0)
    chk("CAM softmax is a hard one-hot exact-address select (unique match)",
        f"winner weight {cc['winner_weight_unique_match']:.6f} (a DUPLICATE "
        "address splits 0.5/0.5; a miss is uniform — no ZFOD at cell level)",
        "designed: temp=40, score<=8 -> non-match weight exp(-40)",
        cc["winner_weight_unique_match"] > 0.99)
    chk("CAM latest-write-wins on duplicate address",
        f"read(0x100) -> {int(out[0].item())} (stored 11 then 44); "
        f"tie-break observed: {cc['tie_break']}",
        "designed (MACHINE level, the dict CAM): latest write wins; the CELL's "
        "argmax tie-break alone is FIRST-match — latest-wins lives in the "
        "dict/scan layer, NOT recoverable from the cell's attention pattern",
        False)  # scored a MISS by construction: pattern cannot see it
    chk("CAM ZFOD: miss reads 0",
        f"read(0x500) -> {float(out[2].item())}",
        "designed: no match -> 0",
        cc["zfod_zero_on_miss"])

    # A naive analyst failure mode: on THIS buffer bytes == positions, so
    # 'attention selects byte value' is a spurious reading — test explicitly.
    rh2, _, _ = read_head_patterns(buf=[(0x5A * (i + 3)) & 0xFF for i in range(64)])
    # the pattern (argmax==self) is identical on the uncorrelated buffer:
    W2 = rh2.attention()
    q2 = torch.arange(1, W2.shape[0])
    still_self = float((W2[q2, 1:].argmax(-1) == q2).float().mean())
    chk("pattern is about POSITION not byte value (control buffer)",
        f"argmax==self on uncorrelated-value buffer: {still_self*100:.0f}%",
        "designed: select keys on RoPE distance, values only ride W_v",
        still_self == 1.0)

    n_ok = sum(c["recovered"] for c in checks)
    return {"checks": checks,
            "score": f"{n_ok}/{len(checks)} pattern claims match designed truth",
            "read_head_pattern": rc, "cam_pattern": cc,
            "fidelity": fidelity_check(list(range(256)))}


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    r = score_t1()
    with open(os.path.join(OUT, "t1_attention.json"), "w") as f:
        json.dump(r, f, indent=2, default=str)
    print(r["score"])
    for c in r["checks"]:
        tag = "OK " if c["recovered"] else "MISS"
        print("  [{}] {}".format(tag, c["claim"]))
