#!/usr/bin/env python3
"""V7 — re-test the ACDC verdicts (docs/INTERP_ACDC.md) on BROAD batteries.

Claims:
  (a) READ head: ACDC zero-patch minimal circuit == EMPTY (kept = {}); the
      doc's run used ReadGraph(n=256, nbytes=16) i.e. 256 RANDOM 16-byte
      buffers.  Mean/resample kept {V}.
  (b) "-1 branch never fires": the §653 div correction's dec branch (hi > a)
      has 0.0% firing on the eval distribution PRE-C4_OPT_MAGIC_FOLD; the doc's
      scope note says post-fold the polarity flips (dec ~44.3%, inc 0.0%).

Batteries: (a) the wave's own ReadGraph on 50 random 16B + 50 random 64B
buffers + 50 adversarial-value buffers (near-dup + bit-lane-imbalanced),
zero/mean/resample modes.  (b) an exact replica of the deployed correction
(validated BITWISE vs divmod_logsink_batched under BOTH flag states) on
uniform 32-bit pairs N=5000 + exact-quotient / small-divisor / byte-boundary /
pow2 / boundary32 sets; report dec/inc firing rates pre/post fold.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

_BAT = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_BAT)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "analysis", "interp_acdc"))
sys.path.insert(0, os.path.join(_ROOT, "analysis", "interpretability"))

import acdc  # analysis/interp_acdc/acdc.py (validated harness)
from examples.clever_fp64_whole_runtime import (
    DT, divmod_logsink_batched, MG)
from analysis.interpretability.battery.batteries import (
    SEEDS, byte_buffers, div_pairs)


# --------------------------------------------------------------------------- #
# (b) the ±1 correction replica (verbatim deployed semantics, instrumented)
# --------------------------------------------------------------------------- #
def div_replica(a: torch.Tensor, b: torch.Tensor, fold: bool):
    """(q, r, dec_fired, inc_fired) — copies divmod_logsink_batched's path."""
    from examples.clever_fp64_whole_runtime import reciprocal_logsink_batched
    recip = reciprocal_logsink_batched(b)
    qf = a * recip
    if not fold:
        q = ((qf - 0.5) + MG) - MG                # §555 MAGIC floor
    else:
        q = qf.round()                            # C4_OPT_MAGIC_FOLD
    q = q.round()
    ai = a.round().to(torch.int64)
    bi = b.round().to(torch.int64)
    qi = q.round().to(torch.int64)
    hi = qi * bi
    dec = hi > ai                                 # the "-1 branch"
    inc = hi + bi <= ai                           # the "+1 branch"
    q = torch.where(dec, q - 1.0, q)
    q = torch.where(inc, q + 1.0, q)
    qi = q.round().to(torch.int64)
    r = ai - qi * bi
    zb = (b == 0.0)
    q = torch.where(zb, torch.zeros_like(q), q)
    r = torch.where(zb, ai, r)
    return q, (r & 0xFFFFFFFF).to(DT), dec, inc


def div_branch_battery():
    fams = ["uniform", "exact_quotient", "small_divisor", "byte_boundary",
            "pow2", "boundary32"]
    out = {}
    env_prev = os.environ.get("C4_OPT_MAGIC_FOLD")
    try:
        for i, fam in enumerate(fams):
            a_np, b_np = div_pairs(fam, 5000, SEEDS["div"] + i)
            a = torch.as_tensor(a_np.tolist(), dtype=DT)
            b = torch.as_tensor(b_np.tolist(), dtype=DT)
            row = {"n": int(len(a))}
            # oracle correctness + bitwise-vs-deployed for both flag states
            q_ref_int = [int(x) // int(y) for x, y in zip(a_np, b_np)]
            r_ref_int = [int(x) % int(y) for x, y in zip(a_np, b_np)]
            for fold in (False, True):
                os.environ["C4_OPT_MAGIC_FOLD"] = "1" if fold else "0"
                q, r, dec, inc = div_replica(a, b, fold)
                qd, rd = divmod_logsink_batched(a, b)      # deployed
                bitwise = bool(torch.equal(q.round().to(torch.int64),
                                            qd.round().to(torch.int64))
                               and torch.equal(r.round().to(torch.int64),
                                               rd.round().to(torch.int64)))
                got_q = [int(x) for x in q.round().to(torch.int64).tolist()]
                oracle_ok = got_q == q_ref_int
                tag = "fold" if fold else "magic(pre-fold)"
                row[f"replica==deployed_bitwise/{tag}"] = bitwise
                row[f"oracle_exact/{tag}"] = oracle_ok
                row[f"dec(-1)_fires/{tag}"] = float(dec.float().mean())
                row[f"inc(+1)_fires/{tag}"] = float(inc.float().mean())
            out[fam] = row
    finally:
        if env_prev is None:
            os.environ.pop("C4_OPT_MAGIC_FOLD", None)
        else:
            os.environ["C4_OPT_MAGIC_FOLD"] = env_prev
    return out


# --------------------------------------------------------------------------- #
# (a) READ-head ACDC on broad buffers
# --------------------------------------------------------------------------- #
def _readgraph_with_bufs(bufs):
    rg = acdc.ReadGraph(n=1, nbytes=max(len(b) for b in bufs), seed=1)
    rg.bufs = [list(b) for b in bufs]
    rg.rhs = [acdc.build_read_head(b) for b in bufs]
    rg._truth = torch.tensor(rg.bufs, dtype=DT)
    if hasattr(rg, "_m"):
        del rg._m
    return rg


def read_acdc_battery():
    out = {}
    configs = {
        "random16x50": byte_buffers("uniform", 50, 16, SEEDS["acdc"]),
        "random64x50": byte_buffers("uniform", 50, 64, SEEDS["acdc"] + 1),
        "adversarial64x50": (
            byte_buffers("near_dup_2sym", 20, 64, SEEDS["acdc"] + 2)
            + byte_buffers("all_ff", 10, 64, SEEDS["acdc"] + 3)
            + byte_buffers("bit_lane_over", 20, 64, SEEDS["acdc"] + 4)),
    }
    for name, bufs in configs.items():
        rg = _readgraph_with_bufs(bufs)
        row = {"n_buffers": len(bufs)}
        clean = all(rg._decode(rg._forward_one(rh), rh.buf) == rh.buf
                    for rh in rg.rhs)
        row["clean_reads_exact"] = bool(clean)
        for mode in ("zero", "mean", "resample"):
            circuit, sweeps, fwds = rg.acdc(mode=mode)
            row[f"acdc_{mode}"] = {"kept": sorted(circuit), "sweeps": sweeps}
        out[name] = row
    return out


def run():
    return {
        "read_acdc": read_acdc_battery(),
        "div_branch": div_branch_battery(),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=1, default=str))
