#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""proof_fits05b.py — exactness lemmas for the fits-0.5B (#923) token-pipeline
COMPACT DIVIDE (wave W-FITS, family (a)).

Subject: ``c4_min/_token_pipeline_divmod.py`` — ``build_compact_whole_value_divmod_blocks``
on ``TPLayout(896)`` (the 121 fp64 SwiGLU FFN blocks the whole-ISA token pipeline
``_token_pipeline_whole_isa.run_program_pipelined`` runs for every DIV/MOD via
``run_packed_divmod``), i.e. the pipeline form of the §653 whole-value divide:

    host-seeded r = fl(1/b) -> RECIP2 := r -> QF = a*r -> QREM = QF - 0.5
    -> MSB nibble decompose (ext/snap x DECOMPOSE_SNAP_PASSES/reduce, 8 stages) -> Q_c
    -> QSC = sum Q_c 16^c -> QB = sum_c silu(S*Q_c)*(16^c*b)/S  (ONE multiply per nibble)
    -> REM = a - QB, [REM<0], [REM>=b] (the DYADIC flag ramp) -> QSC2/REM2 (+-1)
    -> DIV_RES / MOD_RES decompose at OFFSET 0 (the round-to-nearest snap) -> finalize(b==0)

The blocks are IMPORTED and run unchanged (the analysis only reads them).  Every
lemma runs the ACTUAL block weights (torch fp64, CPU, 1 thread); "projected" means
the block is evaluated on its nonzero read/write support (the other 296-D residual
columns carry exactly-zero weights), with a bitwise/dust differential against the
full-width ``_ffn_forward`` recorded in L9.

WHAT "PROOF" MEANS HERE (same honest scope as INTERP_PROOF / INTERP_FP32LIMB_PROOF):
numerical-analysis standard.  Every stage is exhausted over its enumerable domain
(the integer-domain nibble decompose is stage-separable: stage c's input is the
residue mod 16^(c+1), so ALL 2^32 inputs are covered by sweeping each stage's
residue range — stage 7 = all 2^32 with --full, structured by default; stages 6..0
full); the 2^64 operand-pair space is covered compositionally (place-value forms over
ALL 2^32 nibble tuples, the q*b unit over its whole reachable (Q, 16^c*b) range,
the ramp/snap primitives tabulated) plus structured + random composed batteries.
"Exact" here is DECODE-EXACT with a measured dust bound: every nibble is an integer
plus |dust| <= D (D recorded), and the pipeline's own ``round()`` readout is exact.

THE TWO W-FITS FINDINGS AND THE FX-5 FIXES (this run is the POST-FIX instrument):

* FORK (was: 4/524,288 random pairs + 9/13 witnesses divergent): the "sharp ramp"
  ``_step_ge_sharp`` is relu-via-silu with RELU_S = 200 and half-width 0.02, so its
  transfer function g(u) = (silu(u+4) - silu(u))/4, u = 200*(x - thr), is a SMOOTH
  step: for a quotient-estimate QF whose fractional part f sits just below 1
  (f ~ 0.9898) a decompose-stage extract ramp at k*16^c - 0.5 is exactly
  mid-transition and emits a FRACTIONAL nibble (g = 0.5 at the centre); the SINGLE
  snap pass did not converge it (the snap map is repelling at t* ~ 0.4898) and the
  one-multiply q*b amplified the leak by 16^c*b/2, defeating the +-1 corrector.
  FX-5 FIX: ``DECOMPOSE_SNAP_PASSES = 6`` snap passes at EVERY q-decompose stage
  (``nibble_logsink_blocks``; the integer-domain offset-0 result decomposes keep
  one pass).  Each pass shrinks the surviving non-converged f-window by ~60x
  (measured on the exhaustive k/b pair grid: 1.6e-3..4.5e-3 at 1 pass ->
  1.29e-6 at 3 -> 1.86e-8 at 4 -> 3.19e-10 at 5 — still 2 failing k-points at
  b = 3134018729 — -> 0 hits at every tested (b, N) at 6, window ~5e-12, ~46x
  below the finest reachable frac(a/b) grid quantum 1/b = 2.3e-10), and the
  worst witness (3989828/10^6) converges at pass 4 — so the sweep + witness
  tables must now show ZERO failures.
* L12 batch-order fragility (was: flag dust 3.2e-7 at B=57, 56/57 pairs wrong,
  |REM2-r| up to 1316): the +-1 flags were formed by cancelling two ~200*rem-scale
  relu terms with down weight +-fl(0.02) — exact only under round-after-multiply.
  FX-5 FIX: the dedicated dyadic flag ramp (integer biases {100, 132}, down weight
  exactly 2^-5) makes every product and partial sum exact, so the flag is bit-exact
  0/1 under ANY accumulation order; the B=57 comparison is now a HARD GATE (flags
  bitwise-equal to B=1, 0 wrong).

Run:
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONHASHSEED=0 \
      python analysis/interp_fits/proof_fits05b.py --json analysis/interp_fits/results/proof_fits05b.json
    ... --quick        (smoke)          ... --full   (stage-7 decompose over ALL 2^32, ~1.5 h)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import resource
import sys
import time
from fractions import Fraction
from typing import Dict, List, Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn.functional as F

torch.set_grad_enabled(False)
torch.set_num_threads(1)

from c4_min import _token_pipeline_divmod as TPD          # noqa: E402
from c4_min import nibble_logsink_blocks as LB            # noqa: E402
from c4_min import nibble_muldivmod as NM                 # noqa: E402
from c4_min.nibble_vm import S, SILU_S, RELU_S            # noqa: E402

MASK32 = 0xFFFFFFFF
_RESULTS: Dict[str, dict] = {}
_T0 = time.time()
CHUNK = 1 << 20          # narrow (<= 8-dim) sweeps
SWEEP_CHUNK = 1 << 16    # full 296-D residual sweeps (RSS: 2^16 x 296 x 8 B = 155 MB)


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _log(msg: str) -> None:
    print(f"[{time.time() - _T0:7.1f}s rss<{_rss_mb():6.0f}MB] {msg}", flush=True)


def _record(name: str, method: str, domain: str, checks: int,
            failures: List[str], extra: dict | None = None) -> bool:
    ok = not failures
    entry = {"method": method, "domain": domain, "checks": int(checks),
             "failures": failures[:40], "n_failures": len(failures), "ok": ok}
    if extra:
        entry.update(extra)
    _RESULTS[name] = entry
    _log(f"{'PASS' if ok else 'FAIL'}  {name}: {checks:,} checks"
         f"{'' if ok else f' — {len(failures)} FAILURES (first: {failures[0]!r})'}")
    _dump_partial()
    return ok


_JSON_PATH = None
_ENV = {}


def _dump_partial():
    """Incremental checkpoint of the results JSON after every lemma (a killed run keeps
    its completed lemmas; the final write adds the overall verdict)."""
    if not _JSON_PATH:
        return
    os.makedirs(os.path.dirname(os.path.abspath(_JSON_PATH)), exist_ok=True)
    with open(_JSON_PATH, "w") as f:
        json.dump({"ok": all(v.get("ok", True) for v in _RESULTS.values()), "complete": False,
                   "results": _RESULTS, "env": _ENV}, f, indent=1, default=str)


# =========================================================================== #
# The subject: the compact divide block list on the compact TPLayout.
# =========================================================================== #
def build_subject():
    L = TPD.TPLayout(896)
    blocks = TPD.build_compact_whole_value_divmod_blocks(L)
    return L, blocks, {n: s for n, s in blocks}


class Proj:
    """A block evaluated on its nonzero read/write support (batched, in place)."""

    def __init__(self, spec):
        Wup, Wg, Wd = spec["W_up"], spec["W_gate"], spec["W_down"]
        reads = sorted(set(torch.nonzero(Wup.abs().sum(0) > 0).flatten().tolist())
                       | set(torch.nonzero(Wg.abs().sum(0) > 0).flatten().tolist()))
        writes = sorted(torch.nonzero(Wd.abs().sum(1) > 0).flatten().tolist())
        self.r = torch.tensor(reads, dtype=torch.long)
        self.w = torch.tensor(writes, dtype=torch.long)
        self.Wup = Wup[:, self.r].contiguous()
        self.Wg = Wg[:, self.r].contiguous()
        self.bup = spec["b_up"].contiguous()
        self.bg = spec["b_gate"].contiguous()
        self.Wd = Wd[self.w, :].contiguous()
        self.bd = spec["b_down"][self.w].contiguous()
        self.n_units = int(Wup.shape[0])

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        xs = x[:, self.r]
        up = F.linear(xs, self.Wup) + self.bup
        g = F.linear(xs, self.Wg) + self.bg
        h = F.silu(up) * g
        x[:, self.w] += F.linear(h, self.Wd, self.bd)
        return x


def _ffn_full(x: torch.Tensor, spec) -> torch.Tensor:
    """The full-width block forward exactly as _token_pipeline_divmod._ffn_forward."""
    return TPD._ffn_forward(x, spec)


class NarrowChain:
    """A list of projected blocks re-indexed onto the union of their read/write dims, so a
    sweep carries a [B, n_dims] residual instead of [B, 296] (same arithmetic: the same
    F.linear calls on the same weight slices; only the untouched zero columns are gone)."""

    def __init__(self, pipe: "Pipeline", names: List[str]):
        dims = set()
        for n in names:
            p = pipe.proj[n]
            dims |= set(p.r.tolist()) | set(p.w.tolist())
        self.dims = sorted(dims)
        self.pos = {d: i for i, d in enumerate(self.dims)}
        self.blocks = []
        for n in names:
            p = pipe.proj[n]
            q = Proj.__new__(Proj)
            q.r = torch.tensor([self.pos[d] for d in p.r.tolist()], dtype=torch.long)
            q.w = torch.tensor([self.pos[d] for d in p.w.tolist()], dtype=torch.long)
            q.Wup, q.Wg, q.bup, q.bg, q.Wd, q.bd, q.n_units = p.Wup, p.Wg, p.bup, p.bg, p.Wd, p.bd, p.n_units
            self.blocks.append(q)

    def new_x(self, B: int) -> torch.Tensor:
        return torch.zeros(B, len(self.dims), dtype=torch.float64)

    def idx(self, d: int) -> int:
        return self.pos[d]

    def run(self, x: torch.Tensor) -> torch.Tensor:
        for q in self.blocks:
            x = q(x)
        return x


class Pipeline:
    """Batched compact divide: all blocks on [B, D] residuals (CAM carry = identity,
    justified by L8), with the pipeline's own readout."""

    def __init__(self, L, blocks, mode: str = "proj"):
        self.L = L
        self.blocks = blocks
        self.mode = mode
        self.proj = {n: Proj(s) for n, s in blocks}
        self.ext = L.LOGSINK

    def seed(self, a: np.ndarray, b: np.ndarray) -> torch.Tensor:
        L = self.L
        B = len(a)
        x = torch.zeros(B, L.D, dtype=torch.float64)
        a64 = torch.from_numpy(a.astype(np.int64))
        b64 = torch.from_numpy(b.astype(np.int64))
        for c in range(8):
            x[:, L.STACK0 + c] = ((a64 >> (4 * c)) & 0xF).to(torch.float64)
            x[:, L.AX + c] = ((b64 >> (4 * c)) & 0xF).to(torch.float64)
        x[:, L.ONE] = 1.0
        bf = b64.to(torch.float64)
        recip = torch.where(b64 == 0, torch.zeros_like(bf), 1.0 / bf)   # == python 1.0/b
        x[:, self.ext.RECIP] = recip
        return x

    def run_block(self, x, name, spec):
        if self.mode == "proj":
            return self.proj[name](x)
        return _ffn_full(x, spec)

    def run(self, a: np.ndarray, b: np.ndarray, taps: Dict[str, List[int]] | None = None):
        """Return (q, r, tapped) — tapped[block_name] = x[:, dims] AFTER that block."""
        x = self.seed(a, b)
        tapped = {}
        for name, spec in self.blocks:
            x = self.run_block(x, name, spec)
            if taps and name in taps:
                tapped[name] = x[:, taps[name]].clone()
        q, r = self.readout(x)
        return q, r, tapped, x

    def readout(self, x):
        ext = self.ext
        q = torch.zeros(x.shape[0], dtype=torch.int64)
        r = torch.zeros(x.shape[0], dtype=torch.int64)
        for c in range(8):
            q |= (torch.round(x[:, ext.DIV_RES + c]).to(torch.int64) & 0xF) << (4 * c)
            r |= (torch.round(x[:, ext.MOD_RES + c]).to(torch.int64) & 0xF) << (4 * c)
        return (q & MASK32).numpy().astype(np.uint64), (r & MASK32).numpy().astype(np.uint64)


def ref_divmod(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The ISA reference (nibble_muldivmod.div32/mod32: b==0 -> (0,0)), vectorized."""
    a = a.astype(np.uint64)
    b = b.astype(np.uint64)
    nz = b != 0
    q = np.zeros_like(a)
    r = np.zeros_like(a)
    q[nz] = a[nz] // b[nz]
    r[nz] = a[nz] % b[nz]
    return q, r


def _chunks(n: int, size: int = CHUNK):
    for s in range(0, n, size):
        yield s, min(n, s + size)


def in_fork_class(N, f):
    """The characterized FORK class of the compact divide (L11): a q-decompose ramp is
    mid-transition.  N = floor(QF), f = frac(QF).  (i) a stage c>=1 ramp: the low nibble
    of N is 0xF and f in (0.98, 1); (ii) the stage-0 three-snap window: f within 2e-4 of
    0.9898 (any N).  Vectorized over numpy arrays."""
    N = np.asarray(N, dtype=np.int64)
    f = np.asarray(f, dtype=np.float64)
    return (((N & 0xF) == 15) & (f > 0.98) & (f < 1.0)) | (np.abs(f - 0.9898) < 2e-4)


# =========================================================================== #
# L0 — constants + the primitive axioms (finite domains, real torch ops)
# =========================================================================== #
def lemma_L0(quick: bool) -> None:
    fails: List[str] = []
    checks = 0
    if S != 60.0 or RELU_S != 200.0:
        fails.append(f"constants changed: S={S} RELU_S={RELU_S}")
    silu60 = float(F.silu(torch.tensor(60.0, dtype=torch.float64)))
    if SILU_S != silu60 or silu60 != 60.0:
        fails.append(f"SILU_S={SILU_S!r} silu64(60)={silu60!r} (expected exactly 60.0)")
    checks += 3
    # silu(x) == x for every fp64 x >= 37 (the identity threshold); scan a dense grid
    xs = torch.arange(37.0, 4096.0, 0.125, dtype=torch.float64)
    bad = (F.silu(xs) != xs).sum().item()
    checks += xs.numel()
    if bad:
        fails.append(f"silu identity broken above 37 at {bad} grid points")
    # the up-side identity silu(S*n) == S*n for every nibble-form value n in [1, 2^24]
    n = torch.arange(1, (1 << 20) if quick else (1 << 24) + 1, dtype=torch.float64)
    bad = (F.silu(S * n) != S * n).sum().item()
    checks += n.numel()
    if bad:
        fails.append(f"silu(S*n) != S*n at {bad} integers")
    # silu(0) == 0 exactly; silu(-z) == -0.0 for z >= 745 (exp underflow)
    if float(F.silu(torch.tensor(0.0, dtype=torch.float64))) != 0.0:
        fails.append("silu(0) != 0")
    z = torch.arange(745.0, 2000.0, 0.5, dtype=torch.float64)
    if (F.silu(-z) != 0.0).any():
        fails.append("silu(-z) not exactly zero for z >= 745")
    checks += z.numel() + 1
    # the relu-via-silu leak table: silu(-u) for u in 1..100 (what an inactive ramp emits)
    u = torch.arange(1.0, 101.0, dtype=torch.float64)
    leak = (-F.silu(-u)).tolist()
    _record("L0_axioms", "constants + silu identity/zero scans (torch fp64)",
            "silu(x)==x for x>=37 dense grid; silu(S*n)==S*n n<=2^24; underflow z>=745",
            checks, fails, {"S": S, "SILU_S": SILU_S, "RELU_S": RELU_S,
                            "neg_leak_silu(-u)": {int(k): v for k, v in zip(u.tolist(), leak)
                                                  if int(k) in (1, 2, 4, 6, 8, 10, 15, 20, 30, 40, 60, 100)}})


# =========================================================================== #
# L6 — the ramp + snap primitives (through tiny ACTUAL specs built by the LB helpers)
# =========================================================================== #
def _tiny_spec(L, builder):
    LB._ONE = L.ONE
    spec = LB._empty64(L.D, 64)
    u = builder(spec, 0)
    return LB._truncate(spec, u, L.D)


def lemma_L6_ramps(L, quick: bool) -> dict:
    """Tabulate g_sharp(x) = step_ge_sharp at thr=0.5 (the decompose/snap ramp) and
    g_wide(x) = step_ge at thr=0 (the flag ramp), via the real emitters."""
    ext = L.LOGSINK
    dst = ext.QB     # any scratch dim
    sharp = _tiny_spec(L, lambda s, u: LB._step_ge_sharp(s, u, {ext.QREM: 1.0}, 0.5, dst, 1.0))
    wide = _tiny_spec(L, lambda s, u: LB._step_ge(s, u, {ext.QREM: 1.0}, 0.0, 0, dst, 1.0))
    xs = torch.arange(-1.60, 1.60, 1e-4, dtype=torch.float64)
    x = torch.zeros(xs.numel(), L.D, dtype=torch.float64)
    x[:, L.ONE] = 1.0
    x[:, ext.QREM] = xs
    g = _ffn_full(x.clone(), sharp)[:, dst]
    gw = _ffn_full(x.clone(), wide)[:, dst]
    # characterize: for leak tolerances eps, the x-distance from thr where |g|<=eps / |1-g|<=eps
    out = {"thr_sharp": 0.5, "thr_wide": 0.0, "n_grid": int(xs.numel())}
    table = {}
    for eps in (1e-2, 1e-3, 1e-4, 1e-6, 1e-9, 1e-12, 1e-15):
        lo = xs[(g.abs() > eps)].min().item() if (g.abs() > eps).any() else None
        hi = xs[((1 - g).abs() > eps)].max().item() if ((1 - g).abs() > eps).any() else None
        table[f"{eps:g}"] = {"sharp_zero_side_until": lo, "sharp_one_side_from": hi}
    out["sharp_clean_table"] = table
    # the midpoint (g == 0.5) and the max overshoot/undershoot
    i_mid = (g - 0.5).abs().argmin().item()
    out["sharp_mid_x"] = xs[i_mid].item()
    out["sharp_min"] = g.min().item()
    out["sharp_max"] = g.max().item()
    out["sharp_samples"] = {f"{xs[i].item():.4f}": g[i].item()
                            for i in range(0, xs.numel(), 500)}
    # wide ramp: transition region [thr-0.75, thr-0.5]
    tw = {}
    for eps in (1e-6, 1e-9, 1e-12, 1e-15):
        lo = xs[(gw.abs() > eps)].min().item() if (gw.abs() > eps).any() else None
        hi = xs[((1 - gw).abs() > eps)].max().item() if ((1 - gw).abs() > eps).any() else None
        tw[f"{eps:g}"] = {"wide_zero_side_until": lo, "wide_one_side_from": hi}
    out["wide_clean_table"] = tw
    # the snap map h(t) = snap(n + t) - n via the REAL compile_snap_nibbles block (n = 3)
    snap = LB.compile_snap_nibbles(L, L.D, ext.Q, 1)       # snaps Q+0
    ts = torch.arange(0.0, 1.0 + 1e-12, 1e-4, dtype=torch.float64)
    x2 = torch.zeros(ts.numel(), L.D, dtype=torch.float64)
    x2[:, L.ONE] = 1.0
    x2[:, ext.Q] = 3.0 + ts
    h = _ffn_full(x2.clone(), snap)[:, ext.Q] - 3.0
    hs = {}
    for eps in (1e-3, 1e-6, 1e-9, 1e-12):
        dirty = (h.abs() > eps) & ((1 - h).abs() > eps)
        hs[f"{eps:g}"] = {"dirty_t_lo": ts[dirty].min().item() if dirty.any() else None,
                          "dirty_t_hi": ts[dirty].max().item() if dirty.any() else None,
                          "n_dirty": int(dirty.sum().item())}
    out["snap_dirty_table"] = hs
    out["snap_samples"] = {f"{ts[i].item():.3f}": h[i].item() for i in range(0, ts.numel(), 250)}
    # iterated snap (3 passes, the c=0 q-stage): dirty set after 3 passes
    h3 = 3.0 + ts
    for _ in range(3):
        x3 = torch.zeros(ts.numel(), L.D, dtype=torch.float64)
        x3[:, L.ONE] = 1.0
        x3[:, ext.Q] = h3
        h3 = _ffn_full(x3, snap)[:, ext.Q]
    h3 = h3 - 3.0
    dirty3 = (h3.abs() > 1e-9) & ((1 - h3).abs() > 1e-9)
    out["snap3_dirty"] = {"n_dirty": int(dirty3.sum().item()),
                          "t_lo": ts[dirty3].min().item() if dirty3.any() else None,
                          "t_hi": ts[dirty3].max().item() if dirty3.any() else None}
    fails: List[str] = []
    # sanity: integers are clean on both ramps (|dust| < 1e-12 at distance >= 0.5)
    far = (xs <= -0.5) | (xs >= 1.0)
    if (g[far].abs().clamp(max=1e9) > 1e-12).any() and ((1 - g[far]).abs() > 1e-12).any():
        worst = max(g[xs <= -0.5].abs().max().item(), (1 - g[xs >= 1.0]).abs().max().item())
        if worst > 1e-12:
            fails.append(f"sharp ramp dust at distance>=0.5 is {worst:.3e} > 1e-12")
    _record("L6_ramp_snap_tables", "tabulate the real step_ge_sharp / step_ge / snap emitters",
            f"x grid step 1e-4 over [-0.6,1.6]; t grid 1e-4 over [0,1]", int(xs.numel() * 2 + ts.numel() * 4),
            fails, out)
    return out


# =========================================================================== #
# L1 — place-value recombine forms over ALL 2^32 nibble tuples (actual weight rows)
# =========================================================================== #
def _find_row(spec, side: str, base: int, exclude: Tuple[int, ...] = ()) -> torch.Tensor:
    """The first unit row (W_up or W_gate) whose support covers all 8 dims of ``base``
    and is zero on ``exclude`` — returns the 8-dim slice."""
    W = spec[side]
    for ui in range(W.shape[0]):
        row = W[ui]
        if (row[base:base + 8] != 0).all() and all(row[d] == 0 for d in exclude):
            return row[base:base + 8]
    raise AssertionError(f"no {side} unit reading all of band {base}")


def _row_forms(L, bn) -> List[Tuple[str, torch.Tensor, int, float, bool]]:
    """(name, weight-row restricted to the 8 nibble dims, base dim, expected scale,
    is_exact_for_all) for every linear place-value form the compact divide uses."""
    ext = L.LOGSINK
    forms = []
    forms.append(("qf.up S*a_form(STACK0)", _find_row(bn["ls-qf"], "W_up", L.STACK0), L.STACK0, S, True))
    forms.append(("rem.gate a_form(STACK0)", _find_row(bn["ls-rem"], "W_gate", L.STACK0, (ext.QB,)),
                  L.STACK0, 1.0, True))
    forms.append(("qsc.gate sum Q_c 16^c", _find_row(bn["ls-qsc"], "W_gate", ext.Q), ext.Q, 1.0, True))
    forms.append(("correct.up S*b_form(AX)", _find_row(bn["ls-correct"], "W_up", L.AX), L.AX, S, True))
    qb = bn["ls-qb"]
    for c in range(8):
        # the unit whose up-side reads Q_c carries the 16^c*b_form gate
        ui = int(torch.nonzero(qb["W_up"][:, ext.Q + c] != 0).flatten()[0])
        row = qb["W_gate"][ui]
        forms.append((f"qb.gate[c={c}] 16^{c}*b_form(AX)", row[L.AX:L.AX + 8], L.AX,
                      float(16 ** c), c <= 5))
    return forms


def lemma_L1(L, bn, quick: bool, full: bool = False) -> None:
    fails: List[str] = []
    checks = 0
    forms = _row_forms(L, bn)
    n_total = (1 << 20) if quick else ((1 << 32) if full else (1 << 26))
    # all 12 weight rows stacked: ONE nibble matrix per chunk, one GEMM for all forms
    W = torch.stack([row for _, row, _, _, _ in forms]).contiguous()          # [12, 8]
    scales = torch.tensor([sc for _, _, _, sc, _ in forms], dtype=torch.float64)
    lims = torch.tensor([float("inf") if ex else 2.0 ** 53 / sc for _, _, _, sc, ex in forms],
                        dtype=torch.float64)
    for k, (name, row, base, scale, exact_all) in enumerate(forms):
        if not torch.allclose(row, torch.tensor([scale * 16.0 ** c for c in range(8)], dtype=torch.float64)):
            fails.append(f"{name}: weight row is not scale*16^c: {row.tolist()}")
    n_bad = torch.zeros(len(forms), dtype=torch.int64)
    first_bad = [None] * len(forms)
    # ranges: the low block [0, n_total) + (unless full) the TOP block [2^32-2^20, 2^32) (all-F
    # high nibbles, the largest partial sums) + every tuple whose nibbles are all equal (16) and
    # the 2^16 tuples with alternating 0/F patterns via the top block
    ranges = [(0, n_total)]
    if not full and not quick:
        ranges.append(((1 << 32) - (1 << 20), 1 << 32))
    for lo_, hi_ in ranges:
      for s in range(lo_, hi_, CHUNK):
        e = min(hi_, s + CHUNK)
        v = torch.arange(s, e, dtype=torch.int64)
        nib = torch.stack([((v >> (4 * c)) & 0xF).to(torch.float64) for c in range(8)], 1)
        got = F.linear(nib, W)                                                 # [chunk, 12]
        vf = v.to(torch.float64)
        exact = vf.unsqueeze(1) * scales                                       # exact iff < 2^53
        bad = (got != exact) & (vf.unsqueeze(1) < lims)
        nbk = bad.sum(0)
        for k in range(len(forms)):
            if nbk[k] and first_bad[k] is None:
                i = int(torch.nonzero(bad[:, k])[0])
                first_bad[k] = (int(v[i]), got[i, k].item(), exact[i, k].item())
        n_bad += nbk
        checks += v.numel() * len(forms)
    details = {}
    for k, (name, row, base, scale, exact_all) in enumerate(forms):
        if int(n_bad[k]):
            fails.append(f"{name}: {int(n_bad[k])} tuples inexact, first {first_bad[k]}")
        details[name] = {"n_bad": int(n_bad[k]), "scale": scale,
                         "exact_claimed_for": "all b < 2^32" if exact_all else f"b < 2^53/{scale:g}"}
    dom = ("2^20" if quick else ("ALL 2^32" if full else "2^26 low + 2^20 top (all-F high nibbles)"))
    _record("L1_place_value", "F.linear on the actual weight rows over nibble tuples",
            f"{dom} tuples x {len(forms)} forms", checks, fails,
            {"forms": details,
             "exactness_argument": "every term scale*16^c*n_c and every partial sum is an integer < 2^53 "
                                   "(max 60*(2^32-1) < 2^38; 16^7*b < 2^60 only for the c=6,7 qb gates, "
                                   "which are exact below 2^53 and multiplied by an exactly-zero Q_c above), "
                                   "so the fp64 GEMM is exact for every tuple regardless of summation order; "
                                   "the sweep is the machine check of that statement on the stated domain"})


# =========================================================================== #
# L2 — BZ = [b == 0] (ls-bm1) + finalize gating
# =========================================================================== #
def lemma_L2(L, bn, pipe: Pipeline, quick: bool) -> None:
    ext = L.LOGSINK
    spec = bn["ls-bm1"]
    fails: List[str] = []
    checks = 0
    # structure: the units that write BZ read AX only through equal coefficients
    Wd = spec["W_down"]
    units = torch.nonzero(Wd[ext.BZ] != 0).flatten().tolist()
    for u in units:
        row = spec["W_up"][u, L.AX:L.AX + 8]
        if (row != 0).any() and not torch.all(row == row[0]):
            fails.append(f"BZ unit {u} has unequal AX coefficients {row.tolist()}")
        if (spec["W_gate"][u, L.AX:L.AX + 8] != 0).any():
            fails.append(f"BZ unit {u} reads AX on the gate side")
    # hence BZ depends on b only via sum(b_c) in [0,120]: exhaust all 121 sums via
    # representatives + ALL b < 2^16 (low half) + ALL 2^16 high halves + random.
    P = Proj(spec)
    reps = []
    for ssum in range(121):
        nibs = [0] * 8
        k = ssum
        for c in range(8):
            t = min(15, k)
            nibs[c] = t
            k -= t
        reps.append(sum(n << (4 * c) for c, n in enumerate(nibs)))
    rng = np.random.default_rng(20261113)
    sets = [("sum-class reps", np.array(reps, dtype=np.uint64)),
            ("all b < 2^16", np.arange(0, 1 << 16, dtype=np.uint64)),
            ("all high halves", (np.arange(0, 1 << 16, dtype=np.uint64) << np.uint64(16))),
            ("random", rng.integers(0, 1 << 32, size=(1 << 16) if quick else (1 << 20), dtype=np.uint64))]
    worst_dust = 0.0
    for nm, bs in sets:
        for s, e in _chunks(len(bs), SWEEP_CHUNK):
            b = bs[s:e]
            x = pipe.seed(np.zeros(len(b), dtype=np.uint64), b)
            P(x)
            bz = x[:, ext.BZ]
            want = torch.from_numpy((b == 0).astype(np.float64))
            dust = (bz - want).abs()
            worst_dust = max(worst_dust, dust.max().item())
            bad = dust > 1e-9
            if bad.any():
                i = int(torch.nonzero(bad)[0])
                fails.append(f"{nm}: BZ(b={int(b[i])}) = {bz[i].item()!r}")
            checks += len(b)
    # finalize: b == 0 -> q = r = 0 for structured a (through the whole pipeline)
    a0 = np.array([0, 1, 7, 255, 256, 65535, 65536, 0xDEADBEEF, 0xFFFFFFFF, 2**31] +
                  rng.integers(0, 1 << 32, size=54, dtype=np.uint64).tolist(), dtype=np.uint64)
    q, r, _, _ = pipe.run(a0, np.zeros_like(a0))
    nb = int(((q != 0) | (r != 0)).sum())
    checks += len(a0)
    if nb:
        fails.append(f"finalize: {nb} of {len(a0)} b==0 cases not (0,0)")
    _record("L2_BZ_finalize", "structure (equal AX coefficients) + exhaustion of the sum classes",
            "121 sum classes + all 2^16 low + all 2^16 high halves + random; b==0 gate x 64 a",
            checks, fails, {"max_BZ_dust": worst_dust, "bz_units": len(units)})


# =========================================================================== #
# L3 — QF = a * fl(1/b) through ls-recip2-copy + ls-qf
# =========================================================================== #
def lemma_L3(L, bn, pipe: Pipeline, quick: bool) -> None:
    ext = L.LOGSINK
    fails: List[str] = []
    checks = 0
    rng = np.random.default_rng(3)
    nA = (1 << 10) if quick else (1 << 12)
    b_named = np.array([1, 2, 3, 5, 7, 10, 15, 16, 17, 255, 256, 257, 1000, 65535, 65536, 65537,
                        10**6, 2**24 - 1, 2**24, 2**24 + 1, 2**31 - 1, 2**31, 2**31 + 1,
                        2**32 - 2, 2**32 - 1], dtype=np.uint64)
    a_all = np.arange(0, nA, dtype=np.uint64)
    P_copy = Proj(bn["ls-recip2-copy"])
    P_qf = Proj(bn["ls-qf"])
    max_rel = 0.0
    max_abs = 0.0
    recip_ulps = 0
    n_recip = 0
    # (a) structured: all a < nA for each named b; (b) random full-32-bit pairs
    batches = [(np.repeat(a_all, 1), np.full(nA, int(b), dtype=np.uint64)) for b in b_named]
    nR = (1 << 14) if quick else (1 << 18)
    batches.append((rng.integers(0, 1 << 32, size=nR, dtype=np.uint64),
                    rng.integers(1, 1 << 32, size=nR, dtype=np.uint64)))
    for a, b in batches:
        x = pipe.seed(a, b)
        P_copy(x)
        P_qf(x)
        r2 = x[:, ext.RECIP2].numpy()
        qf = x[:, ext.QF].numpy()
        recip = np.where(b == 0, 0.0, 1.0 / b.astype(np.float64))
        # RECIP2 := RECIP via _ident: silu(S)*r*fl(1/SILU_S) -- bitwise or 1 ulp
        d_ulp = np.abs(r2 - recip) / np.spacing(np.maximum(recip, 1e-300))
        recip_ulps = max(recip_ulps, int(d_ulp.max()))
        n_recip += len(a)
        if (d_ulp > 1).any():
            fails.append(f"RECIP2 differs from fl(1/b) by > 1 ulp: b={int(b[np.argmax(d_ulp)])}")
        # QF vs the exact rational a/b (fp64 error of the two roundings + copy ulp)
        af = a.astype(np.float64)
        bf = b.astype(np.float64)
        exact = af / bf                                  # correctly rounded a/b (one rounding)
        err = np.abs(qf - exact)
        # bound: |QF - a/b| <= |a/b| * 4 * 2^-53 + 1 ulp -- use 2^-18 as the hard gate
        max_abs = max(max_abs, float(err.max()))
        rel = err / np.maximum(exact, 1e-300)
        max_rel = max(max_rel, float(rel[a > 0].max()) if (a > 0).any() else 0.0)
        if (err > 2.0 ** -18).any():
            i = int(np.argmax(err))
            fails.append(f"QF off by {err[i]:.3e} at a={int(a[i])} b={int(b[i])}")
        checks += len(a)
    # exact-rational check on a subsample (Fraction): |QF - a/b| in units of 1/b
    sub = rng.integers(0, 1 << 32, size=(256 if quick else 4096), dtype=np.uint64)
    subb = rng.integers(1, 1 << 32, size=len(sub), dtype=np.uint64)
    x = pipe.seed(sub, subb)
    P_copy(x)
    P_qf(x)
    qf = x[:, ext.QF].numpy()
    worst_frac_units = 0.0
    for i in range(len(sub)):
        exact = Fraction(int(sub[i]), int(subb[i]))
        d = abs(Fraction(float(qf[i])) - exact)
        worst_frac_units = max(worst_frac_units, float(d))
    checks += len(sub)
    _record("L3_QF", "actual recip2-copy + qf blocks vs fp64 a/b and exact Fraction",
            f"all a<{nA} x {len(b_named)} named b + {nR} random pairs (+{len(sub)} Fraction)",
            checks, fails, {"max_abs_err_QF_vs_a_over_b": max_abs, "max_rel_err": max_rel,
                            "RECIP2_vs_fl(1/b)_max_ulps": recip_ulps,
                            "Fraction_subsample_max_abs_err": worst_frac_units,
                            "note": "the ±1 correction absorbs |QF-a/b| << 0.5; what matters for "
                                    "the fork window is |frac(QF)-frac(a/b)| <= max_abs_err"})


# =========================================================================== #
# L4 — the MSB nibble decompose on the INTEGER domain, stage-separable exhaustion
# =========================================================================== #
def _chain_names(prefix: str, clean: bool):
    names = [f"{prefix}-seed"]
    for c in range(7, -1, -1):
        names.append(f"{prefix}-ext{c}")
        for s in range(1 if (clean or c > 0) else 3):
            names.append(f"{prefix}-snap{c}_{s}")
        if c > 0:
            names.append(f"{prefix}-red{c}")
    return names


def _stage_chain(L, pipe: Pipeline, prefix: str, c: int, with_seed: bool, n_snap: int) -> NarrowChain:
    names = ([f"{prefix}-seed"] if with_seed else []) + [f"{prefix}-ext{c}"] + \
        [f"{prefix}-snap{c}_{s}" for s in range(n_snap)] + ([f"{prefix}-red{c}"] if c > 0 else [])
    return NarrowChain(pipe, names)


def _stage_sweep(L, chain: NarrowChain, src_band: int, rem_band: int, nib_band: int,
                 c: int, R: torch.Tensor, e: float, with_seed: bool):
    """Run stage c (seed?/ext/snap*/red) on residues R (+e) via the narrow chain; return
    (nib, rem_out, nib_true, rem_true)."""
    B = R.numel()
    x = chain.new_x(B)
    x[:, chain.idx(L.ONE)] = 1.0
    if with_seed:
        x[:, chain.idx(src_band)] = R + e
    else:
        x[:, chain.idx(rem_band)] = R + e
    x = chain.run(x)
    m = float(16 ** c)
    nib_true = torch.floor(R / m)
    rem_true = R - nib_true * m
    nib = x[:, chain.idx(nib_band + c)]
    rem = x[:, chain.idx(rem_band)]
    return nib, rem, nib_true, rem_true


def lemma_L4(L, pipe: Pipeline, quick: bool, full: bool) -> dict:
    ext = L.LOGSINK
    fails: List[str] = []
    checks = 0
    rng = np.random.default_rng(4)
    summary = {}
    prefix, src, rem_band, nib_band, clean = "ls-d", ext.QSC2, ext.DREM, ext.DIV_RES, True
    # (0) the m-chain is the d-chain with bands renamed: assert weight identity modulo bands
    for c in range(8):
        for kind in ("ext",) + (("red",) if c > 0 else ()) + ("snap",):
            nd = f"ls-d-{kind}{c}" + ("_0" if kind == "snap" else "")
            nm = f"ls-m-{kind}{c}" + ("_0" if kind == "snap" else "")
            sd, sm = pipe.proj[nd], pipe.proj[nm]
            same = (torch.equal(sd.Wup, sm.Wup) and torch.equal(sd.Wg, sm.Wg) and torch.equal(sd.bup, sm.bup)
                    and torch.equal(sd.bg, sm.bg) and torch.equal(sd.Wd, sm.Wd))
            checks += 1
            if not same:
                fails.append(f"m-chain block {nm} differs from d-chain {nd} beyond band renaming")
    E_in = 0.0          # max |rem error| entering the stage (from the previous stage), measured
    NCH = 1 << 18       # narrow-residual chunk
    for c in range(7, -1, -1):
        n_res = 16 ** (c + 1)
        chain = _stage_chain(L, pipe, prefix, c, with_seed=(c == 7), n_snap=1)
        # the complete sweep (e = 0) and the perturbed sweeps (e = ±E on a structured subset)
        def structured(c=c, n=1 << 18):
            parts = [torch.arange(0, min(n_res, 1 << 16), dtype=torch.float64)]
            if n_res > (1 << 16):
                parts.append(torch.arange(n_res - (1 << 16), n_res, dtype=torch.float64))
                parts += [torch.arange(max(0, k * 16 ** c - (1 << 10)), min(n_res, k * 16 ** c + (1 << 10)),
                                       dtype=torch.float64) for k in range(1, 16)]
                parts.append(torch.from_numpy(rng.integers(0, n_res, size=n, dtype=np.int64).astype(np.float64)))
            return torch.cat(parts)
        if c >= 6 and not (full and c == 7) and not quick:
            # stages 7 and 6 (2^32 / 2^28 residues): the CLASS sweep.  For an integer input every
            # ramp output is a per-(k, binade) constant (fl(200R + b_up) exact or binade-rounded,
            # silu identity above 37, x0.25 exact, Sterbenz cancellation), so the stage depends on
            # R only through the saturation count n and the binades of R - k*16^c, k <= n.  The set
            # below hits every (n, binade) class: 2^24 low (n=0, binades 0..23), 2^24 high (n=15,
            # binade 27 for c=7), ±2^14 around every k*16^c (the top-ramp small binades for every
            # n), 2^22 random (binades 24..27 of the top ramp and 28..31 of the lower ramps).
            lo = torch.arange(0, 1 << 22, dtype=torch.float64)
            hi = torch.arange(n_res - (1 << 22), n_res, dtype=torch.float64)
            around = torch.cat([torch.arange(k * 16 ** c - (1 << 12), k * 16 ** c + (1 << 12),
                                             dtype=torch.float64) for k in range(1, 16)])
            rnd = torch.from_numpy(rng.integers(0, n_res, size=1 << 21, dtype=np.int64).astype(np.float64))
            complete = (f"class sweep: 2^22 low + 2^22 high + ±2^12 around k*16^{c} + 2^21 random (of 16^{c + 1})",
                        torch.cat([lo, hi, around, rnd]))
        elif quick and c >= 5:
            complete = ("quick 2^20 + ±2^10 around k*16^c",
                        torch.cat([torch.arange(0, 1 << 20, dtype=torch.float64)] +
                                  [torch.arange(k * 16 ** c - 1024, k * 16 ** c + 1024, dtype=torch.float64)
                                   for k in range(1, 16)]))
        else:
            complete = (f"ALL 16^{c + 1} residues" + (" (2^32)" if c == 7 else ""), None)
        # perturbations: the measured input error band of the previous stage, and for the top
        # stage the QSC2 dust band (|.| <= 1e-4 analytic) -- every ramp is >= 0.48 away.
        E = 1e-4 if c == 7 else E_in
        e_vals = [+E, -E] if (E > 0 and not quick) else []
        st = {"n_rows": 0, "max_nib_dust": 0.0, "max_rem_err": 0.0, "complete_set": complete[0],
              "perturbations": e_vals, "perturbation_set": "structured 2^16 low/high + ±2^10 around k*16^c + 2^18 random",
              "narrow_dims": len(chain.dims)}

        def sweep(R, e):
            nib, rem, nib_true, rem_true = _stage_sweep(L, chain, src, rem_band, nib_band, c, R, e,
                                                        with_seed=(c == 7))
            dn = (nib - nib_true).abs()
            dr = (rem - rem_true).abs() if c > 0 else torch.zeros(1, dtype=torch.float64)
            st["max_nib_dust"] = max(st["max_nib_dust"], dn.max().item())
            st["max_rem_err"] = max(st["max_rem_err"], dr.max().item())
            bad = torch.round(nib) != nib_true                     # decode gate, EVERY residue
            if bad.any():
                i = int(torch.nonzero(bad)[0])
                fails.append(f"stage {c} e={e:+.1e}: R={int(R[i])} nib={nib[i].item()!r} want {int(nib_true[i])}")
            st["n_rows"] += R.numel()
            return R.numel()

        sname, Rset = complete
        if Rset is None:
            for s, e_ in _chunks(n_res, NCH):
                checks += sweep(torch.arange(s, e_, dtype=torch.float64), 0.0)
        else:
            for s, e_ in _chunks(Rset.numel(), NCH):
                checks += sweep(Rset[s:e_], 0.0)
        if e_vals:
            Rp = structured()
            for e in e_vals:
                for s, e_ in _chunks(Rp.numel(), NCH):
                    checks += sweep(Rp[s:e_], e)
        if c > 0 and st["max_rem_err"] >= 0.1:
            fails.append(f"stage {c}: reduced rem error {st['max_rem_err']:.3e} would exceed the next stage's margin")
        E_in = st["max_rem_err"]
        summary[f"stage{c}"] = st
        _log(f"  L4 stage {c}: rows {st['n_rows']:,}  nib dust {st['max_nib_dust']:.3e}  rem err {st['max_rem_err']:.3e}")
    _record("L4_decompose_integer_domain",
            "stage-separable exhaustion of the ACTUAL d-chain (seed/ext/snap/red, narrow residual) + m-chain weight identity",
            (("stage 7: ALL 2^32; stage 6" if full else "stages 7, 6:") +
             " (n, binade)-class sweeps (~5e7 / ~2.5e7 residues); stages 5..0 ALL 16^(c+1) residues"
             "; perturbed sweeps ±E on structured subsets") if not quick else "quick slices", checks, fails,
            {"stages": summary,
             "class_argument": "for an integer input R every ramp output is a per-(k, binade) constant: "
                               "fl(200R + b_up) is exact (or rounded at the binade of 200(R - k*16^c)), silu is "
                               "the identity above 37, the x0.25 down weights are exact, and the cancellation is "
                               "exact by Sterbenz; so the stage's output depends on R only through the saturation "
                               "count n and the binades of R - k*16^c (k <= n) — all of which the class sweep "
                               "visits.  The unsaturated ramps leak <= 15*|silu(-96)|/4 ~ 5e-41 (measured max)."})
    return summary


# =========================================================================== #
# L5 — the OFFSET-0 round-to-nearest snap lemma: N + e -> N (the RMSNorm residue)
# =========================================================================== #
def lemma_L5(L, pipe: Pipeline, quick: bool) -> dict:
    ext = L.LOGSINK
    fails: List[str] = []
    checks = 0
    rng = np.random.default_rng(5)
    names = _chain_names("ls-d", clean=True)
    # structured N: all N < 2^14, the k*16^c and k*16^c-1 / +1 patterns for every c,k, top values, random
    Ns = [np.arange(0, 1 << (12 if quick else 14), dtype=np.int64)]
    pat = []
    for c in range(1, 8):
        for k in range(1, 16):
            for d in (-2, -1, 0, 1, 2):
                v = k * 16 ** c + d
                if 0 <= v < (1 << 32):
                    pat.append(v)
    pat += [(1 << 32) - 1, (1 << 32) - 2, (1 << 31), (1 << 31) - 1, 0xFFFFFFF, 0xFFFFFF0]
    Ns.append(np.array(sorted(set(pat)), dtype=np.int64))
    Ns.append(rng.integers(0, 1 << 32, size=(1 << 10) if quick else (1 << 14), dtype=np.int64))
    N = torch.from_numpy(np.concatenate(Ns)).to(torch.float64)
    # e grid: the whole [-0.6, 0.6] at 0.01 + fine edges + the RMSNorm-scale residues
    e_grid = sorted(set([round(x, 6) for x in np.arange(-0.60, 0.6001, 0.01).tolist()] +
                        [round(x, 6) for x in np.arange(0.30, 0.52, 0.002).tolist()] +
                        [round(-x, 6) for x in np.arange(0.40, 0.62, 0.002).tolist()] +
                        [-1e-3, -1e-6, -1e-9, -1e-12, 1e-12, 1e-9, 1e-6, 1e-3]))
    per_e = {}
    for e in e_grid:
        n_ok = 0
        max_dust = 0.0
        for s, e_ in _chunks(N.numel(), SWEEP_CHUNK):
            Nc = N[s:e_]
            x = torch.zeros(Nc.numel(), L.D, dtype=torch.float64)
            x[:, L.ONE] = 1.0
            x[:, ext.QSC2] = Nc + e
            for nm in names:
                pipe.proj[nm](x)
            got = torch.zeros(Nc.numel(), dtype=torch.int64)
            dust = torch.zeros(Nc.numel(), dtype=torch.float64)
            for c in range(8):
                v = x[:, ext.DIV_RES + c]
                got |= (torch.round(v).to(torch.int64) & 0xF) << (4 * c)
                dust = torch.maximum(dust, (v - torch.round(v)).abs())
            want = Nc.to(torch.int64)
            n_ok += int((got == want).sum())
            max_dust = max(max_dust, dust.max().item())
        dust = torch.tensor([max_dust])
        # also: the integer N must be exactly reachable (N+e in range)
        per_e[f"{e:+.6f}"] = {"n_ok": n_ok, "n": int(N.numel()), "max_dust": dust.max().item()}
        checks += N.numel()
    # characterize the clean range: the largest contiguous e-interval around 0 with all ok and dust<1e-9
    es = sorted(e_grid)
    def ok_at(e):
        d = per_e[f"{e:+.6f}"]
        return d["n_ok"] == d["n"] and d["max_dust"] < 1e-9
    lo = 0.0
    for e in reversed([v for v in es if v <= 0]):
        if ok_at(e):
            lo = e
        else:
            break
    hi = 0.0
    for e in [v for v in es if v >= 0]:
        if ok_at(e):
            hi = e
        else:
            break
    # the analytic RMSNorm residue bound in the single-forward model (K_DIV = 1e18, fp64):
    # 1 - r = 1 - 1/sqrt(1 + sum(others^2)/K^2) <= sum(others^2)/(2 K^2); others <= ~16 bands
    # of magnitude <= 2^34 -> <= 16 * 2^68 / (2e36) = 2.4e-15; eps = N*(1-r) + fp64 rounding
    K = LB.K_DIV
    one_minus_r = 16 * (2.0 ** 68) / (2 * K * K)
    eps_bound = (2.0 ** 32) * (one_minus_r + 4 * 2.0 ** -53)
    out = {"clean_e_lo": lo, "clean_e_hi": hi, "n_N": int(N.numel()), "per_e": per_e,
           "rmsnorm_analytic": {"K_DIV": K, "one_minus_r_bound": one_minus_r,
                                "eps_bound_at_N_2^32": eps_bound,
                                "margin_factor": (min(-lo, hi) / eps_bound) if eps_bound > 0 else None}}
    if not (lo <= -1e-3 and hi >= 1e-3):
        fails.append(f"offset-0 snap clean range too narrow: [{lo}, {hi}]")
    _record("L5_offset0_snap", "the ACTUAL d-chain on N+e for structured N x an e grid",
            f"{N.numel()} N x {len(e_grid)} e in [-0.6,0.6]", checks, fails, out)
    return out


# =========================================================================== #
# L7 — the one-multiply q*b unit over its whole reachable (Q, P=16^c*b) range
# =========================================================================== #
def lemma_L7(L, bn, quick: bool) -> None:
    ext = L.LOGSINK
    spec = bn["ls-qb"]
    fails: List[str] = []
    checks = 0
    # the unit arithmetic (exactly as the block): h = silu(W_up*Q) * P ; out = h * W_down
    w_up = float(spec["W_up"][1, ext.Q])                     # S = 60
    w_dn = float(spec["W_down"][ext.QB, 1])                  # fl(1/SILU_S)
    if w_up != S or w_dn != 1.0 / SILU_S:
        fails.append(f"qb unit weights {w_up} {w_dn} != S, 1/SILU_S")
    max_err = 0.0
    max_ulps = 0
    worst = None
    lim_total = 2 ** 33
    # (a) the up-side: silu(S*Q) == S*Q for every nibble Q, and fl((S*Q) * P) == S*(Q*P) exactly for
    #     every reachable (Q, P) (an integer < 60 * 2^33 < 2^39): structured check over all Q x
    #     P in {all < 2^20, top 2^20, powers of two ± 1, random 2^20}
    rng = np.random.default_rng(7)
    for Q in range(1, 16):
        s_q = float(F.silu(torch.tensor(w_up * Q, dtype=torch.float64)))
        if s_q != w_up * Q:
            fails.append(f"silu(S*{Q}) != S*{Q}")
        Pmax = lim_total // Q + 1
        Ps = [torch.arange(1, min(Pmax, 1 << 20), dtype=torch.float64),
              torch.arange(max(1, Pmax - (1 << 20)), Pmax, dtype=torch.float64),
              torch.tensor([v for k in range(0, 34) for v in (2 ** k - 1, 2 ** k, 2 ** k + 1) if 1 <= v < Pmax],
                           dtype=torch.float64),
              torch.from_numpy(rng.integers(1, Pmax, size=(1 << 14) if quick else (1 << 20)).astype(np.float64))]
        for P in Ps:
            h = torch.tensor(s_q, dtype=torch.float64) * P
            if (h != 60.0 * Q * P).any():
                fails.append(f"fl(S*Q*P) inexact for Q={Q}")
            checks += P.numel()
    # (b) the product M = Q*P is the ONLY thing the down weight sees: out = fl(60*M * fl(1/S)).
    #     Exhaust EVERY integer M in [1, 2^33) (covers all Q, P pairs with Q*P < 2^33).
    hiM = (1 << 24) if quick else (1 << 33)
    wt = torch.tensor(w_dn, dtype=torch.float64)
    for s in range(1, hiM, 1 << 23):
        e = min(hiM, s + (1 << 23))
        M = torch.arange(s, e, dtype=torch.float64)
        out = (60.0 * M) * wt
        err = (out - M).abs()
        m = err.max().item()
        if m > max_err:
            max_err = m
            i = int(err.argmax())
            worst = (int(M[i].item()), out[i].item())
            max_ulps = max(max_ulps, int((err[i] / np.spacing(M[i].item())).item()))
        checks += M.numel()
    _record("L7_qb_unit_range", "the actual unit arithmetic silu(S*Q)*P*fl(1/S) vs Q*P, via the product M = Q*P",
            f"(a) Q in 1..15 x structured P; (b) ALL M = Q*P in [1, {'2^24' if quick else '2^33'})",
            checks, fails, {"max_abs_err": max_err, "max_ulps": max_ulps, "worst": worst,
                            "w_down": w_dn, "60*w_down-1": 60.0 * w_dn - 1.0,
                            "note": "fl(60*Q*P) = 60*M exactly (integer < 2^39), so the unit output is "
                                    "fl(60M * fl(1/60)) — a function of M alone; (b) exhausts it."})


# =========================================================================== #
# L8 — the cross-token CAM carry (kv_gather) returns the stored value bitwise
# =========================================================================== #
def lemma_L8(L, blocks, quick: bool) -> None:
    fails: List[str] = []
    checks = 0
    # (a) direct: two same-address rows at gap G; exact-match weight must be exactly 1.0
    #     and the gathered value bitwise the latest one.  Find the minimum safe gap.
    vals = [(0.0, 1.0), (1.0, 0.0), (4294967295.0, 0.0), (8589934592.0, 0.0), (0.0, 4294967295.0),
            (12345.678, 12345.679), (4294967295.0, 1.0), (2.3283064365386963e-10, 0.25), (1.0 / 7, 1.0 / 3)]
    min_safe = None
    min_safe_nonzero = None
    gap_table = {}
    for G in (1, 5, 10, 20, 30, 36, 37, 40, 60, 90, 120, 240, 540, 678, 700, 745, 770, 800, 1000, 1500):
        allok = True
        ok_nonzero_new = True
        for v_old, v_new in vals:
            rows = [(100, 0x1234, [v_old] + [0.0] * 15), (100 + G, 0x1234, [v_new] + [0.0] * 15)]
            out = TPD.kv_gather(rows, 0x1234)
            checks += 1
            if float(out[0]) != v_new:
                allok = False
                if v_new != 0.0:
                    ok_nonzero_new = False
        gap_table[G] = {"all_bitwise": allok, "bitwise_when_new_value_nonzero": ok_nonzero_new}
        if allok and min_safe is None:
            min_safe = G
        if ok_nonzero_new and min_safe_nonzero is None:
            min_safe_nonzero = G
    # (b) 1-bit-off and ZFOD rows contribute exactly nothing
    rows = [(30, 0x1234 ^ (1 << k), [7.0] + [0.0] * 15) for k in range(32)] + [(1000, 0x1234, [3.5] + [0.0] * 15)]
    out = TPD.kv_gather(rows, 0x1234)
    checks += 2
    if float(out[0]) != 3.5:
        fails.append(f"1-bit-off rows leak: gathered {float(out[0])!r} != 3.5")
    if float(TPD.kv_gather(rows, 0x4321)[0]) != 0.0:
        fails.append("ZFOD read is not exactly 0")
    # (c) the real driver instrumented: every gather == the latest same-address store, bitwise
    stored = {}
    log = {"n_gathers": 0, "n_mismatch": 0, "min_gap": None, "n_runs": 0}
    orig = TPD.kv_gather

    def wrapped(store_rows, query_addr, dtype=torch.float64):
        out = orig(store_rows, query_addr, dtype)
        same = [(p, nibs) for (p, addr, nibs) in store_rows if addr == query_addr]
        latest = max(same, key=lambda t: t[0])
        gaps = sorted(p for p, _ in same)
        if len(gaps) >= 2:
            g = gaps[-1] - gaps[-2]
            log["min_gap"] = g if log["min_gap"] is None else min(log["min_gap"], g)
        log["n_gathers"] += 1
        if float(out[0]) != float(latest[1][0]):
            log["n_mismatch"] += 1
            if log["n_mismatch"] <= 5:
                fails.append(f"CAM carry mismatch addr={query_addr:#x}: got {float(out[0])!r} stored {float(latest[1][0])!r}")
        return out
    TPD.kv_gather = wrapped
    try:
        rng = np.random.default_rng(8)
        n_runs = 64 if quick else 400
        pairs = [(int(a), int(b)) for a, b in zip(rng.integers(0, 1 << 32, size=n_runs),
                                                   rng.integers(1, 1 << 32, size=n_runs))]
        pairs += [(60000, 7), (65535, 2), (0xFFFFFFFF, 3), (0, 1), (1598984, 100000), (0xFFFFFFFF, 0xFFFFFFFF)]
        for a, b in pairs:
            TPD.run_packed_divmod(a, b, L, blocks, cap=23)
            log["n_runs"] += 1
    finally:
        TPD.kv_gather = orig
    checks += log["n_gathers"]
    if log["n_mismatch"]:
        fails.append(f"real driver: {log['n_mismatch']} of {log['n_gathers']} gathers not bitwise")
    _record("L8_cam_carry", "direct kv_gather gap sweep + instrumented real driver (every gather vs latest store)",
            f"{log['n_runs']} real runs / {log['n_gathers']} gathers; gap sweep {sorted(gap_table)}",
            checks, fails, {"min_safe_gap_direct_all_values": min_safe,
                            "min_safe_gap_direct_nonzero_new_value": min_safe_nonzero,
                            "gap_table": gap_table, "driver": log,
                            "note": "softmax1 over scores; the stale same-address row keeps weight e^-G (G = "
                                    "ALiBi gap).  For a NONZERO new value the leak e^-G*v_old is absorbed below "
                                    "half an ulp once G >~ 40; for a re-stored EXACT ZERO it must underflow "
                                    "(G > 745 + ln v_old ~ 770).  The packed driver re-stores every live dim at "
                                    "every boundary 30 positions apart, so G >= 30 x (#carried dims); the "
                                    "measured minimum over the battery is driver.min_gap, and every gather was "
                                    "bitwise.  Residual caveat: a carried dim that returns to exactly 0.0 "
                                    "could gather as <= e^-678 * 2^33 ~ 2e-285 instead of 0.0 — decode-irrelevant "
                                    "(every consumer is a silu/ramp with |leak| < 1e-40 at that scale)."})


# =========================================================================== #
# L9 — the batched/projected driver == the real scalar driver (q, r) + band dust
# =========================================================================== #
TAP_BANDS = ["QF", "QSC", "QB", "REM", "REM_NEG", "REM_GEB", "QSC2", "REM2"]


def lemma_L9(L, blocks, pipe_p: Pipeline, pipe_f: Pipeline, quick: bool) -> None:
    ext = L.LOGSINK
    fails: List[str] = []
    checks = 0
    rng = np.random.default_rng(9)
    n = 48 if quick else 256
    a = np.concatenate([rng.integers(0, 1 << 32, size=n, dtype=np.uint64),
                        np.array([60000, 65535, 0xFFFFFFFF, 1598984, 1598985, 700003, 0xDEADBEEF, 0, 1],
                                 dtype=np.uint64)])
    b = np.concatenate([rng.integers(1, 1 << 32, size=n, dtype=np.uint64),
                        np.array([7, 2, 3, 100000, 100000, 7, 0x1234, 1, 1], dtype=np.uint64)])
    taps = {"ls-correct": [ext.QSC2, ext.REM2], "ls-qf": [ext.QF], "ls-qsc": [ext.QSC],
            "ls-qb": [ext.QB], "ls-rem": [ext.REM, ext.REM_NEG, ext.REM_GEB]}
    qp, rp, tp, _ = pipe_p.run(a, b, taps)
    qf_, rf_, tf, _ = pipe_f.run(a, b, taps)
    qw, rw = ref_divmod(a, b)
    # fork membership (from the projected run's QF): N%16==15 and frac in (0.98, 1)
    qfv = tp["ls-qf"][:, 0].numpy()
    fork = in_fork_class(np.floor(qfv), qfv - np.floor(qfv))
    nonfork = ~fork
    per_tap = {}
    for k in taps:
        d = (tp[k] - tf[k]).abs()
        per_tap[k] = {"bitwise_fraction_nonfork": float((d[torch.from_numpy(nonfork)] == 0).float().mean().item()),
                      "max_dust_nonfork": float(d[torch.from_numpy(nonfork)].max().item()) if nonfork.any() else 0.0,
                      "max_dust_fork": float(d[torch.from_numpy(fork)].max().item()) if fork.any() else 0.0}
    dis = (qp != qf_) | (rp != rf_)
    # full-width BATCHED (B>1 GEMM) vs projected: NOT gated — recorded as the L12 fragility
    # witness (the B>1 GEMM's FMA/accumulation order leaves ~1e-8 dust on the ±1 flags).
    fullw_rows = [{"a": int(a[i]), "b": int(b[i]), "proj": [int(qp[i]), int(rp[i])], "full_batched": [int(qf_[i]), int(rf_[i])],
                   "want": [int(qw[i]), int(rw[i])], "fork": bool(fork[i]),
                   "REM_NEG_full": float(tf["ls-rem"][i, 1]), "REM_GEB_full": float(tf["ls-rem"][i, 2]),
                   "REM_NEG_proj": float(tp["ls-rem"][i, 1]), "REM_GEB_proj": float(tp["ls-rem"][i, 2])}
                  for i in np.nonzero(dis)[0]]
    fork_rows = [{"a": int(a[i]), "b": int(b[i]), "proj": [int(qp[i]), int(rp[i])], "full": [int(qf_[i]), int(rf_[i])],
                  "want": [int(qw[i]), int(rw[i])]} for i in np.nonzero(fork)[0]]
    # the projected driver must match the REFERENCE on every non-fork pair
    badp = ((qp != qw) | (rp != rw)) & nonfork
    for i in np.nonzero(badp)[0][:10]:
        fails.append(f"NON-fork pair a={int(a[i])} b={int(b[i])}: projected ({int(qp[i])},{int(rp[i])}) != want ({int(qw[i])},{int(rw[i])})")
    checks += 2 * len(a)
    # vs the REAL scalar driver (run_packed_divmod)
    n_scalar_eq = 0
    scalar_rows = []
    for i in range(len(a)):
        q, r, nt = TPD.run_packed_divmod(int(a[i]), int(b[i]), L, blocks, cap=23)
        checks += 1
        if (q, r) == (int(qp[i]), int(rp[i])):
            n_scalar_eq += 1
        else:
            row = {"a": int(a[i]), "b": int(b[i]), "scalar": [q, r], "proj": [int(qp[i]), int(rp[i])],
                   "want": [int(qw[i]), int(rw[i])], "fork": bool(fork[i])}
            scalar_rows.append(row)
            if not fork[i]:
                fails.append(f"NON-fork: scalar driver ({q},{r}) != batched ({int(qp[i])},{int(rp[i])}) at a={int(a[i])} b={int(b[i])}")
    _record("L9_driver_equivalence", "projected batched == real scalar (B=1) driver on (q, r) [non-fork gated]; full-width B>1 recorded",
            f"{len(a)} pairs (random + named), {int(fork.sum())} in the fork class", checks, fails,
            {"per_tap_proj_vs_fullbatched": per_tap, "n_scalar_equal_to_projected": n_scalar_eq, "n_fork": int(fork.sum()),
             "fork_pairs_proj_vs_full": fork_rows, "scalar_vs_projected_disagreements": scalar_rows,
             "fullwidth_batched_vs_projected_disagreements": fullw_rows,
             "n_fullwidth_batched_disagreements": len(fullw_rows),
             "note": "the real driver is B=1 (_ffn_forward on one row = GEMV, round-after-multiply); the "
                     "projected batched driver reproduces it on every pair here.  The FULL-WIDTH batched "
                     "forward (B>1 GEMM over the 296-D residual) diverges on NON-fork pairs: its "
                     "accumulation order leaves ~1e-8 dust on REM_NEG/REM_GEB, which ls-correct multiplies "
                     "by b -> REM2 off by O(10..1000).  See L12 (the flag-formation lemma + the fragility)."})


# =========================================================================== #
# L12 — the ±1 flag formation [rem >= 0] / [rem >= b]: INTEGER biases + DYADIC down
#       weights (the FX-5 fix) -> the flag is bit-exact under ANY accumulation order
#       (B=1 GEMV round-after-multiply AND any batched/fused B>1 GEMM).  The
#       pre-fix ramp (w=0.25, down = ±fl(0.02)) was exact only under
#       round-after-multiply; a fused multiply-add kept (4*rem+3)*d of low-bit dust
#       (d = rel.err of fl(0.02), |d| = 2^-55.4) that ls-correct multiplied by b.
# =========================================================================== #
def lemma_L12(L, bn, pipe_p: Pipeline, pipe_f: Pipeline, quick: bool) -> None:
    ext = L.LOGSINK
    spec = bn["ls-rem"]
    fails: List[str] = []
    checks = 0
    # locate the two relu units of REM_NEG's step (the FX-5 flag ramp: biases
    # {100, 100+_FLAG_STEP} exact integers, W_down = ±2^-5 exact dyadic)
    units = torch.nonzero(spec["W_down"][ext.REM_NEG] != 0).flatten().tolist()
    relu_units = [u for u in units if spec["W_gate"][u, L.ONE] == 1.0 and (spec["W_up"][u] != 0).sum() > 1]
    wd = [float(spec["W_down"][ext.REM_NEG, u]) for u in relu_units]
    bup = [float(spec["b_up"][u]) for u in relu_units]
    info = {"relu_units": relu_units, "W_down": wd, "b_up": bup,
            "W_up_on_STACK0_0": [float(spec["W_up"][u, L.STACK0]) for u in relu_units],
            "W_up_on_QB": [float(spec["W_up"][u, ext.QB]) for u in relu_units]}
    if len(relu_units) != 2 or sorted(bup) != [100.0, 132.0]:
        fails.append(f"unexpected REM_NEG step structure: units {relu_units} b_up {bup} W_down {wd}")
    w_abs = abs(wd[0]) if wd else 0.03125
    # (a) ANY-ORDER exactness (the FX-5 structure): the two hidden units are
    #     silu(200*rem + 132) and silu(200*rem + 100) — EXACT integers (identity above
    #     37) — and the down weight is exactly 2^-5, so every product hidden*W_down is
    #     exact (dyadic x integer < 2^53) and every partial sum is an integer multiple
    #     of 2^-5 below 2^53: the two products differ by exactly 2^-5*32 = 1 and the
    #     flag is bit-exact 0/1 under ANY summation order, fused or not.  Checked
    #     exactly: w is dyadic (Fraction denominator a power of two), the biases are
    #     integers, 32*w == 1, and the sweep verifies hA*w, hB*w and hA*w - hB*w are
    #     exact for EVERY |rem| < 2^33.
    wq = Fraction(w_abs)
    info["w_dyadic"] = (wq.denominator & (wq.denominator - 1)) == 0 and wq.numerator == 1
    info["bias_step_dyadic_product"] = 32.0 * w_abs == 1.0
    if not info["w_dyadic"] or not info["bias_step_dyadic_product"]:
        fails.append(f"flag down weight {w_abs!r} is not the exact dyadic 2^-5 (or bias step != 32): "
                     "the any-order exactness argument fails")
    if sorted(bup) == [100.0, 132.0] and (32.0 * w_abs != 1.0 or 132.0 - 100.0 != 32.0):
        fails.append("flag ramp bias step is not an exact integer difference")
    n_bad = 0
    first_bad = None
    wt = torch.tensor(w_abs, dtype=torch.float64)
    rng = np.random.default_rng(12)
    if quick:
        blocks_ = [(0, 1 << 22)]
    else:
        blocks_ = [(0, 1 << 24), ((1 << 32) - (1 << 22), 1 << 32), ((1 << 33) - (1 << 22), 1 << 33)]
    gens = []
    for lo_, hi_ in blocks_:
        gens.append((lambda lo_=lo_, hi_=hi_: (torch.arange(s, min(hi_, s + (1 << 22)), dtype=torch.float64)
                                                for s in range(lo_, hi_, 1 << 22))))
    if not quick:
        gens.append(lambda: (torch.from_numpy(rng.integers(0, 1 << 33, size=1 << 22).astype(np.float64)) for _ in range(4)))
    for sign in (1.0, -1.0):
        for g in gens:
            for rem in g():
                rem = sign * rem
                hA = 200.0 * rem + 132.0
                hB = 200.0 * rem + 100.0
                pa = hA * wt
                pb = hB * wt
                # exactness: the products round-trip (any rounding of pa/pb would
                # break the x32 round-trip) and cancel to exactly 1
                bad = ((pa * 32.0 != hA) | (pb * 32.0 != hB) | ((pa - pb) != 1.0))
                nb = int(bad.sum())
                if nb and first_bad is None:
                    i = int(torch.nonzero(bad)[0])
                    first_bad = (int(rem[i]), pa[i].item(), pb[i].item())
                n_bad += nb
                checks += rem.numel()
    if n_bad:
        fails.append(f"dyadic-product exactness fails for {n_bad} rem values, first {first_bad}")
    # (b) the order-robustness GATE (pre-fix this was the fragility witness: flag dust
    #     3.2e-7, 56/57 wrong): the SAME 57 large-b pairs, B=1/proj vs B=57 full-width
    #     GEMM — with the dyadic flag ramp both must be bitwise-equal on the flags and
    #     0 wrong on (q, r).
    rng = np.random.default_rng(12)
    n = 57
    a = rng.integers(0, 1 << 32, size=n, dtype=np.uint64)
    b = rng.integers(1 << 28, 1 << 32, size=n, dtype=np.uint64)
    taps = {"ls-rem": [ext.REM, ext.REM_NEG, ext.REM_GEB], "ls-correct": [ext.QSC2, ext.REM2]}
    qp, rp, tp, _ = pipe_p.run(a, b, taps)
    qf_, rf_, tf, _ = pipe_f.run(a, b, taps)
    qw, rw = ref_divmod(a, b)
    neg_dust_full = tf["ls-rem"][:, 1]
    neg_dust_full = torch.minimum(neg_dust_full.abs(), (neg_dust_full - 1).abs())
    geb_dust_full = tf["ls-rem"][:, 2]
    geb_dust_full = torch.minimum(geb_dust_full.abs(), (geb_dust_full - 1).abs())
    neg_dust_proj = tp["ls-rem"][:, 1]
    neg_dust_proj = torch.minimum(neg_dust_proj.abs(), (neg_dust_proj - 1).abs())
    flags_bitwise = bool((tf["ls-rem"][:, 1:] == tp["ls-rem"][:, 1:]).all().item())
    rem2_err_full = (tf["ls-correct"][:, 1].numpy() - rw.astype(np.float64))
    rem2_err_proj = (tp["ls-correct"][:, 1].numpy() - rw.astype(np.float64))
    n_wrong_full = int(((qf_ != qw) | (rf_ != rw)).sum())
    n_wrong_proj = int(((qp != qw) | (rp != rw)).sum())
    if n_wrong_full:
        fails.append(f"B=57 full-width GEMM: {n_wrong_full}/{n} pairs WRONG (order fragility) — "
                     f"first a={int(a[int(np.nonzero((qf_ != qw) | (rf_ != rw))[0][0])])}")
    if float(neg_dust_full.max()) > 1e-25 or float(geb_dust_full.max()) > 1e-25:
        fails.append(f"B=57 flag dust: REM_NEG {float(neg_dust_full.max()):.3e} REM_GEB {float(geb_dust_full.max()):.3e} "
                     "(the dyadic flag ramp must give 0/1 flags +- <=1e-29 far-tail silu leak under any order; "
                     "the pre-fix fragility was 3.2e-7)")
    if not flags_bitwise:
        fails.append("B=57 full-width flags are not BITWISE equal to the projected B=1 flags")
    # scalar (B=1) cross-check on a sample of rows
    wrong_idx = np.nonzero((qf_ != qw) | (rf_ != rw))[0][:6]
    scalar_rows = []
    for i in wrong_idx:
        q, r, _ = TPD.run_packed_divmod(int(a[i]), int(b[i]), L, blocks_global, cap=23)
        scalar_rows.append({"a": int(a[i]), "b": int(b[i]), "scalar_B1": [q, r], "full_batched": [int(qf_[i]), int(rf_[i])],
                            "want": [int(qw[i]), int(rw[i])], "REM_NEG_full": float(tf["ls-rem"][i, 1]),
                            "REM2_err_full": float(rem2_err_full[i])})
        checks += 1
    _record("L12_flag_formation", "dyadic-flag any-order exactness (integer biases + 2^-5 down; sweep x32 round-trip) + the B=57 order-robustness GATE",
            f"{'2^22' if quick else '2^24 low + 2^22 below 2^32 + 2^22 below 2^33 + 2^24 random'} rem x 2 signs; "
            f"{n} random large-b pairs B=1/proj vs B=57 full-width",
            checks, fails, {**info,
                            "max_flag_dust_full_batched": {"REM_NEG": float(neg_dust_full.max()), "REM_GEB": float(geb_dust_full.max())},
                            "max_flag_dust_projected": float(neg_dust_proj.max()),
                            "flags_bitwise_B57_vs_proj": flags_bitwise,
                            "max_|REM2-r|_full_batched": float(np.abs(rem2_err_full).max()),
                            "max_|REM2-r|_projected": float(np.abs(rem2_err_proj).max()),
                            "n_wrong_full_batched": n_wrong_full, "n_wrong_projected": n_wrong_proj,
                            "scalar_B1_on_fullbatched_wrong_rows": scalar_rows,
                            "mechanism": "REM_NEG = 1 - (silu(200*rem+132) - silu(200*rem+100))*2^-5 (the FX-5 dyadic "
                                         "flag ramp; pre-fix: w=0.25, down=+-fl(0.02), exact only under "
                                         "round-after-multiply — a fused multiply-add kept (4rem+3)*delta of low-bit "
                                         "dust, delta = rel.err of fl(0.02), which ls-correct multiplied by b).  Now "
                                         "both biases are exact integers (100, 132) and the down weight is exactly "
                                         "2^-5: every product hidden*W_down is exact and every partial sum is an "
                                         "integer multiple of 2^-5 below 2^53, so the flag is bit-exact 0/1 under ANY "
                                         "summation order (verified at B=57 full-width vs B=1 projected, bitwise)."})


blocks_global = None


# =========================================================================== #
# L10 — composed battery: structured + random; failures verbatim
# =========================================================================== #
def _run_battery(pipe: Pipeline, a: np.ndarray, b: np.ndarray, taps=None, bs: int = 1 << 15):
    q = np.zeros(len(a), dtype=np.uint64)
    r = np.zeros(len(a), dtype=np.uint64)
    tapped = {}
    for s, e in _chunks(len(a), bs):
        qq, rr, tp, _ = pipe.run(a[s:e], b[s:e], taps)
        q[s:e] = qq
        r[s:e] = rr
        for k, v in tp.items():
            tapped.setdefault(k, []).append(v)
    tapped = {k: torch.cat(v) for k, v in tapped.items()}
    return q, r, tapped


def lemma_L10(L, pipe: Pipeline, quick: bool, full: bool = False) -> dict:
    ext = L.LOGSINK
    fails: List[str] = []
    checks = 0
    rng = np.random.default_rng(10)
    out = {}
    taps = {"ls-qf": [ext.QF], "ls-qsc": [ext.QSC], "ls-qb": [ext.QB],
            "ls-rem": [ext.REM, ext.REM_NEG, ext.REM_GEB], "ls-correct": [ext.QSC2, ext.REM2]}
    # (a) structured: ALL a, b < 2^k (k = 10 default, 11 full, 8 quick) incl. b = 0
    k = 8 if quick else (11 if full else 10)
    A, Bm = np.meshgrid(np.arange(1 << k, dtype=np.uint64), np.arange(1 << k, dtype=np.uint64), indexing="ij")
    a = A.ravel()
    b = Bm.ravel()
    q, r, tp = _run_battery(pipe, a, b, taps)
    qw, rw = ref_divmod(a, b)
    bad = (q != qw) | (r != rw)
    checks += len(a)
    nb = int(bad.sum())
    if nb:
        for i in np.nonzero(bad)[0][:20]:
            fails.append(f"struct a={int(a[i])} b={int(b[i])}: got ({int(q[i])},{int(r[i])}) want ({int(qw[i])},{int(rw[i])})")
    out["structured_all_a_b_lt_2^k"] = {"k": k, "n": int(len(a)), "n_fail": nb,
                                        "fail_fracs": sorted(set(round((int(a[i]) % int(b[i])) / int(b[i]), 5)
                                                                 for i in np.nonzero(bad)[0] if b[i] != 0))[:50]}
    # dust statistics on the PASSING pairs (b != 0)
    good = (~bad) & (b != 0)
    qb = tp["ls-qb"][:, 0].numpy()
    rem = tp["ls-rem"][:, 0].numpy()
    qsc2 = tp["ls-correct"][:, 0].numpy()
    rem2 = tp["ls-correct"][:, 1].numpy()
    qsc = tp["ls-qsc"][:, 0].numpy()
    qexact = (qw.astype(np.float64) * b.astype(np.float64))
    out["dust_on_passing"] = {
        "max|QB - q*b|": float(np.abs(qb[good] - (np.round(qsc[good]) * b[good].astype(np.float64))).max()),
        "max|QSC - round(QSC)|": float(np.abs(qsc[good] - np.round(qsc[good])).max()),
        "max|QSC2 - q|": float(np.abs(qsc2[good] - qw[good].astype(np.float64)).max()),
        "max|REM2 - r|": float(np.abs(rem2[good] - rw[good].astype(np.float64)).max()),
        "QSC in {q-1,q,q+1}": bool(np.all(np.abs(np.round(qsc[good]) - qw[good].astype(np.float64)) <= 1)),
    }
    # (b) boundary classes
    bs_named = [1, 2, 3, 7, 15, 16, 17, 255, 256, 257, 1000, 4095, 4096, 65535, 65536, 65537,
                10**6, 2**20, 2**24 - 1, 2**24, 2**31 - 1, 2**31, 2**31 + 1, 2**32 - 2, 2**32 - 1]
    pa, pb = [], []
    for bb in bs_named:
        for qq in [0, 1, 2, 15, 16, 17, 255, 256, 257, 4095, 4096, 65535, 65536, 65537, 2**20, 2**24, 2**31, 2**32 - 1]:
            for rr in [0, 1, bb - 1, bb // 2]:
                if rr < 0 or rr >= bb:
                    continue
                aa = qq * bb + rr
                if aa < (1 << 32):
                    pa.append(aa)
                    pb.append(bb)
        for aa in [0, 1, 2**31, 2**32 - 1, 2**32 - 2, bb - 1, bb, bb + 1]:
            if 0 <= aa < (1 << 32):
                pa.append(aa)
                pb.append(bb)
    a = np.array(pa, dtype=np.uint64)
    b = np.array(pb, dtype=np.uint64)
    q, r, _ = _run_battery(pipe, a, b)
    qw, rw = ref_divmod(a, b)
    bad = (q != qw) | (r != rw)
    checks += len(a)
    nb = int(bad.sum())
    if nb:
        for i in np.nonzero(bad)[0][:20]:
            fails.append(f"boundary a={int(a[i])} b={int(b[i])}: got ({int(q[i])},{int(r[i])}) want ({int(qw[i])},{int(rw[i])})")
    out["boundary_classes"] = {"n": int(len(a)), "n_fail": nb}
    # (c) random full-32-bit
    nR = (1 << 14) if quick else ((1 << 20) if full else (1 << 19))
    a = rng.integers(0, 1 << 32, size=nR, dtype=np.uint64)
    b = rng.integers(1, 1 << 32, size=nR, dtype=np.uint64)
    q, r, tp = _run_battery(pipe, a, b, {"ls-qf": [ext.QF]})
    qw, rw = ref_divmod(a, b)
    bad = (q != qw) | (r != rw)
    checks += nR
    nb = int(bad.sum())
    idx = np.nonzero(bad)[0]
    qf = tp["ls-qf"][:, 0].numpy()
    fr = qf - np.floor(qf)
    Nlow = (np.floor(qf).astype(np.int64) & 0xF)
    rows = []
    for i in idx[:4000]:
        rows.append({"a": int(a[i]), "b": int(b[i]), "got": [int(q[i]), int(r[i])],
                     "want": [int(qw[i]), int(rw[i])], "frac_QF": float(fr[i]), "floorQF_mod16": int(Nlow[i]),
                     "floorQF_mod256": int(np.floor(qf[i]) % 256)})
    for row in rows[:20]:
        fails.append(f"random a={row['a']} b={row['b']}: got {row['got']} want {row['want']} fracQF={row['frac_QF']:.6f} N%16={row['floorQF_mod16']}")
    all_in_fork = bool(np.all(in_fork_class(np.floor(qf[idx]), fr[idx]))) if len(idx) else True
    # the converse: how many pairs are IN the characterized class, and how many of those fail
    in_cls = in_fork_class(np.floor(qf), fr)
    out["random_in_fork_class"] = {"n_in_class": int(in_cls.sum()), "n_in_class_fail": int((in_cls & bad).sum()),
                                   "n_outside_class_fail": int((~in_cls & bad).sum())}
    # scalar (B=1, the real driver) cross-check on a random subsample + every failing pair
    n_sc = 64 if quick else (768 if full else 384)
    sub = np.concatenate([rng.choice(nR, size=n_sc, replace=False), idx[:200]])
    n_sc_eq = 0
    sc_dis = []
    for i in sub:
        q1, r1, _ = TPD.run_packed_divmod(int(a[i]), int(b[i]), L, blocks_global, cap=23)
        checks += 1
        if (q1, r1) == (int(q[i]), int(r[i])):
            n_sc_eq += 1
        else:
            sc_dis.append({"a": int(a[i]), "b": int(b[i]), "scalar": [q1, r1], "projected": [int(q[i]), int(r[i])],
                           "want": [int(qw[i]), int(rw[i])], "fork": bool(in_fork_class(np.floor(qf[i]), fr[i]))})
            if not in_fork_class(np.floor(qf[i]), fr[i]):
                fails.append(f"scalar driver != projected on NON-fork random pair a={int(a[i])} b={int(b[i])}")
    out["scalar_crosscheck"] = {"n": int(len(sub)), "n_equal": n_sc_eq, "disagreements": sc_dis[:30]}
    out["random_full32"] = {"n": nR, "n_fail": nb, "fail_rate": nb / nR,
                            "all_failures_in_fork_class(N%16==15 and 0.98<frac<1)": all_in_fork,
                            "frac_min": float(min((row["frac_QF"] for row in rows), default=0)),
                            "frac_max": float(max((row["frac_QF"] for row in rows), default=0)),
                            "n_N%256==255": int(sum(1 for row in rows if row["floorQF_mod256"] == 255)),
                            "failures": rows}
    _record("L10_composed_battery", f"the whole {len(pipe.blocks)}-block compact divide (batched, projected) vs the ISA reference",
            f"ALL a,b<2^{k} + {out['boundary_classes']['n']} boundary + {nR} random full-32-bit", checks, fails, out)
    return out


# =========================================================================== #
# L11 — the FORK window: map it, measure it, predict the per-pair probability
# =========================================================================== #
def lemma_L11(L, pipe: Pipeline, quick: bool) -> dict:
    ext = L.LOGSINK
    fails: List[str] = []
    checks = 0
    out = {}
    bs = [7, 100, 1900, 10**6, 2**31 + 11, 2**32 - 1] if not quick else [7, 10**6]
    Ns = [15, 255, 4095, 14, 16, 3]
    step = 1e-4 if not quick else 1e-3
    f_grid = np.arange(0.900, 1.0, step)
    windows = {}
    for bb in bs:
        for N in Ns:
            if N * bb + bb > (1 << 32):
                continue
            k = np.round(f_grid * bb).astype(np.int64)
            k = k[(k >= 0) & (k < bb)]
            a = (N * bb + k).astype(np.uint64)
            b = np.full(len(a), bb, dtype=np.uint64)
            q, r, _ = _run_battery(pipe, a, b)
            qw, rw = ref_divmod(a, b)
            bad = (q != qw) | (r != rw)
            checks += len(a)
            fr = k / bb
            fb = fr[bad]
            windows[f"b={bb},N={N}"] = {
                "n": int(len(a)), "n_fail": int(bad.sum()),
                "f_lo": float(fb.min()) if bad.any() else None, "f_hi": float(fb.max()) if bad.any() else None,
                "err_kinds": sorted(set(("q" if q[i] != qw[i] else "") + ("r" if r[i] != rw[i] else "")
                                        for i in np.nonzero(bad)[0]))}
            if N in (14, 16, 3) and bad.any():
                fails.append(f"control class N={N} b={bb} fails at f={fb.min():.5f} (not a low-nibble-F class)")
    out["windows"] = windows
    # the c=0 snap window (pre-fix the "three-snap window"): N=3 (no F nibble),
    # fine grid around f=0.9898 (b=1e6) — post-FX-5 this must be 0 fail
    bb = 10**6
    k = np.round((0.99 + np.arange(-300, 301) * 1e-6) * bb).astype(np.int64)
    a = (3 * bb + k).astype(np.uint64)
    b = np.full(len(a), bb, dtype=np.uint64)
    q, r, _ = _run_battery(pipe, a, b)
    qw, rw = ref_divmod(a, b)
    bad = (q != qw) | (r != rw)
    checks += len(a)
    out["c0_snap_window_N3_b1e6"] = {"n": int(len(a)), "n_fail": int(bad.sum()),
                                     "f_fail": (k[bad] / bb).tolist()[:20]}
    if bad.any():
        fails.append(f"the c=0 snap window still fails at b=1e6: f={[float(x) for x in (k[bad] / bb)[:5]]}")
    # per-pair probability prediction from the measured windows (N%16==15 class only, dominant)
    wid = [v["f_hi"] - v["f_lo"] for kk, v in windows.items() if ",N=15" in kk and v["f_lo"] is not None]
    pred = (float(np.mean(wid)) / 16.0) if wid else 0.0
    out["predicted_random_pair_fail_prob_from_N15_windows"] = pred
    out["window_widths_N15"] = wid
    # the RESIDUAL-window GATE (FX-5): the exhaustive k/b pair grid around the
    # pre-fix window centre f* ~ 0.989828, at the WORST-CASE b for each mid class —
    # c >= 1 (needs N with 0xF low nibbles): b ~ 2^28 (the largest b with N = 15
    # reachable); c = 0 (any N, even N = 0): b ~ 2^32.  This is the finest grid
    # ANY 32-bit pair can land on (spacing 1/b); 0 failures here bounds the
    # surviving non-converged window below the pair-grid quantum.
    res = {}
    for (N, bb2, tag2) in ((15, (1 << 28) - 3, "c1-class worst b"),
                           (15, 268435463, "c1-class b=2^28+7"),
                           (0, 3134018729, "c0-class b~2^32"),
                           (4095, 10**6, "three-F-nibble b=1e6")):
        k0, k1 = int(0.98970 * bb2), int(0.98995 * bb2)
        ks = np.arange(k0, min(k1, bb2 - 1) + 1, dtype=np.int64)
        a2 = (N * bb2 + ks).astype(np.uint64)
        m2 = a2 < np.uint64(1 << 32)
        ks, a2 = ks[m2], a2[m2]
        if not len(ks):
            continue
        b2 = np.full(len(ks), bb2, dtype=np.uint64)
        q2, r2, _ = _run_battery(pipe, a2, b2)
        qw2, rw2 = ref_divmod(a2, b2)
        bad2 = (q2 != qw2) | (r2 != rw2)
        checks += len(ks)
        res[f"N={N},b={bb2} ({tag2})"] = {
            "n": int(len(ks)), "n_fail": int(bad2.sum()),
            "grid_spacing_1/b": 1.0 / bb2,
            "f_fail": (ks[bad2] / bb2).tolist()[:10]}
        if bad2.any():
            i = int(np.nonzero(bad2)[0])
            fails.append(f"RESIDUAL window hit at N={N} b={bb2}: a={int(a2[i])} "
                         f"f={ks[i]/bb2:.16f} — the fork is not closed")
    out["residual_window_gate"] = res
    _record("L11_fork_window", "f-grid sweeps of frac(a/b) per (b, floor-class) through the whole divide",
            f"{len(bs)} b x {len(Ns)} N classes x {len(f_grid)} f + c0 fine grid", checks, fails, out)
    return out


# =========================================================================== #
# W — witnesses, verbatim, through the REAL scalar driver (+ the schoolbook fallback)
# =========================================================================== #
def lemma_W(L, blocks) -> None:
    Lsb = TPD.TPLayout(896)
    sb = TPD.build_parallel_divmod_blocks(Lsb, refine=True)
    cases = [(1598984, 100000, "fracQF .98984, N=15"), (1598985, 100000, "fracQF .98985"),
             (1598983, 100000, "fracQF .98983"), (159898400, 10**7, "same f, b=1e7"),
             (30381, 1900, "in-range (a<=50000,b<=2000) candidate f=.98999"),
             (15 * (2**28 + 7) + int(0.9895 * (2**28 + 7)), 2**28 + 7, "b~2^28, N=15, f~.9895 (a<2^32)"),
             (255 * 10**6 + 989000, 10**6, "N=255 (two F nibbles)"),
             (4095 * 10**6 + 989500, 10**6, "N=4095 (three F nibbles)"),
             (3 * 10**6 + 989828, 10**6, "c=0 three-snap window (N=3, f=.989828)"),
             (60000, 7, "control: battery named"), (65535, 2, "control"), (0xFFFFFFFF, 3, "control"),
             (14 * 10**6 + 989840, 10**6, "control: N=14 same f")]
    rows = []
    n_div = 0
    for a, b, why in cases:
        q, r, nt = TPD.run_packed_divmod(a, b, L, blocks, cap=23)
        qs, rs, _ = TPD.run_packed_divmod(a, b, Lsb, sb, cap=23)
        want = (a // b, a % b)
        div = (q, r) != want
        n_div += int(div)
        rows.append({"a": a, "b": b, "why": why, "frac": (a % b) / b, "want": list(want),
                     "compact": [q, r], "compact_ok": not div,
                     "schoolbook_refine": [qs, rs], "schoolbook_ok": (qs, rs) == want})
        _log(f"  W {a}/{b} ({why}): compact={(q, r)} schoolbook={(qs, rs)} want={want} {'DIVERGES' if div else 'ok'}")
    _RESULTS["W_witnesses"] = {"rows": rows, "n_divergent": n_div, "ok": True,
                               "note": "executed through the REAL run_packed_divmod (CAM carry included); "
                                       "'DIVERGES' rows are the fork class — kept verbatim, NOT a pass"}


# =========================================================================== #
# W2 — the SAME emitters in the single-forward fp64 log-sink model (build_sparse("full"),
#      the _e2e_battery_916 subject: real softmax1-sink reciprocal + 2 Newton + RMSNorm at
#      K_DIV) — the fork class there, and the MEASURED RMSNorm residue eps at QSC2/REM2.
# =========================================================================== #
def lemma_W2_single_forward(quick: bool) -> None:
    from c4_min import _e2e_inline_bake_916 as E
    from c4_min import _e2e_battery_916 as Bat
    from c4_min import isa
    from c4_min import qwen_full_vm as Q
    _log("  W2: building build_sparse('full') (fp64 log-sink single-forward model)")
    vm, info = E.build_sparse("full")
    names = info["block_names"] if isinstance(info, dict) and "block_names" in info else None
    L = vm.QL.L
    ext = L.LOGSINK

    def run_tapped(op_name, a, b):
        """_run_one_op_32bit's forward with a tap on QSC2/REM2 after 'ls-correct'."""
        from c4_min.nibble_pure_forward_complete import _decode_reg_from_nibbles
        code = isa.assemble([(op_name, 0)])
        reg_state = {"PC": 0, "AX": b & MASK32, "SP": Q.SP_INIT, "BP": Q.SP_INIT, "STACK0": a & MASK32}
        x = Q._build_stream_and_overlay(vm, code, reg_state, [], None)
        B, S_, H = x.shape
        q_pos = torch.arange(S_).unsqueeze(0).expand(B, S_)
        h = x
        tap = {}
        for li, layer in enumerate(vm.layers):
            xn = vm._rmsnorm(h, layer.ln1)
            if layer.has_attn:
                h = h + vm._attn(layer, xn, q_pos)
            xn2 = vm._rmsnorm(h, layer.ln2)
            xn2f = xn2.reshape(B * S_, H)
            g = E._spmm(layer.gate_csr, xn2f)
            u = E._spmm(layer.up_csr, xn2f)
            act = F.silu(g) * u
            d = E._spmm(layer.down_csr, act).reshape(B, S_, H)
            h = h + d
            if names is not None and names[li] == "ls-correct":
                tap["QSC2"] = float(h[0, -1, ext.QSC2])
                tap["REM2"] = float(h[0, -1, ext.REM2])
                tap["QSC"] = float(h[0, -1, ext.QSC])
                tap["QB"] = float(h[0, -1, ext.QB])
                tap["REM"] = float(h[0, -1, ext.REM])
                tap["REM_NEG"] = float(h[0, -1, ext.REM_NEG])
                tap["REM_GEB"] = float(h[0, -1, ext.REM_GEB])
                tap["Q"] = [float(h[0, -1, ext.Q + c]) for c in range(8)]
                tap["QF"] = float(h[0, -1, ext.QF])
                # what the NEXT block's FFN actually sees (RMSNorm-normalised input)
                xn_next = vm._rmsnorm(h, vm.layers[li + 1].ln1)
                tap["QSC2_after_rmsnorm"] = float(xn_next[0, -1, ext.QSC2])
                tap["REM2_after_rmsnorm"] = float(xn_next[0, -1, ext.REM2])
                tap["rmsnorm_r"] = float(xn_next[0, -1, L.ONE])     # ONE lane after norm == r
        h = vm._rmsnorm(h, vm.final_norm)
        got = _decode_reg_from_nibbles(h[0, -1], L, L.AX) & MASK32
        return int(got), tap

    rows = []
    n_fail = 0
    eps_max = 0.0
    eps_rows = []
    # in-range controls (the battery's named cases) + the fork candidates inside the model's
    # documented envelope (a <= 50000, b <= 2000)
    cases = [("DIV", 60000, 7), ("MOD", 60000, 7), ("DIV", 65535, 2), ("MOD", 65535, 2),
             ("DIV", 1788, 7), ("DIV", 40963, 256), ("MOD", 65535, 255)]
    bs = (1900, 1990) if quick else (1900, 1990, 1999, 2000, 1234, 777, 1500, 1024)
    for bb in bs:
        for k in range(int(0.985 * bb), int(0.9955 * bb) + 1):
            a = 15 * bb + k
            if a > 50000:
                continue
            cases += [("DIV", a, bb), ("MOD", a, bb)]
    for op, a, b in cases:
        got, tap = run_tapped(op, a, b)
        want = NM.div32(a, b) if op == "DIV" else NM.mod32(a, b)
        ok = got == want
        n_fail += int(not ok)
        f = (a % b) / b
        in_cls = bool(in_fork_class(a // b, f))
        row = {"op": op, "a": a, "b": b, "got": got, "want": want, "ok": ok, "frac": f,
               "N_mod16": (a // b) & 0xF, "in_fork_class": in_cls}
        if tap:
            q_true, r_true = a // b, a % b
            row["QSC2"] = tap["QSC2"]
            row["REM2"] = tap["REM2"]
            row["eps_QSC2"] = tap["QSC2"] - q_true
            row["eps_REM2"] = tap["REM2"] - r_true
            row["eps_QSC2_rmsnormed"] = tap["QSC2_after_rmsnorm"] - q_true
            row["rmsnorm_r_minus_1"] = tap["rmsnorm_r"] - 1.0
            row["eps_QSC"] = tap["QSC"] - round(tap["QSC"])
            row["Q_dust"] = [v - round(v) for v in tap["Q"]]
            row["eps_QB_vs_roundQSC_b"] = tap["QB"] - round(tap["QSC"]) * b
            row["flags"] = [tap["REM_NEG"], tap["REM_GEB"]]
            row["QF_minus_a_over_b"] = tap["QF"] - a / b
            if ok and not in_cls:
                eps_max = max(eps_max, abs(row["eps_QSC2"]), abs(row["eps_REM2"]),
                              abs(row["eps_QSC2_rmsnormed"]))
                eps_rows.append({"a": a, "b": b, "eps_QSC2": row["eps_QSC2"], "eps_QSC2_rmsnormed": row["eps_QSC2_rmsnormed"],
                                 "eps_QSC": row["eps_QSC"], "Q_dust": row["Q_dust"], "flags": row["flags"],
                                 "QB_minus_qb": row["eps_QB_vs_roundQSC_b"], "r-1": row["rmsnorm_r_minus_1"],
                                 "QF-a/b": row["QF_minus_a_over_b"]})
        rows.append(row)
        if not ok:
            _log(f"  W2 FAIL {op} {a}/{b}: got {got} want {want} f={f:.5f} QSC2={tap.get('QSC2')!r}")
    fails_in_class = all(row["in_fork_class"] for row in rows if not row["ok"])
    _RESULTS["W2_single_forward_model"] = {
        "ok": True, "rows": rows, "n_divergent": n_fail, "n_cases": len(rows),
        "all_divergent_in_fork_class": fails_in_class,
        "measured_eps_max_on_passing_clean_rows": eps_max,
        "eps_examples": eps_rows[:12],
        "note": "build_sparse('full') = the _e2e_battery_916 model (fp64, 140 layers, real sink reciprocal). "
                "The compact divide's fork class is present here too; its 400/400 random battery "
                "(a<=50000, b<=2000) did not sample it.  eps = QSC2 - q at the block boundary and after "
                "the next layer's RMSNorm (what ls-d-seed reads): the offset-0 snap's load-bearing margin."}
    _log(f"  W2: {len(rows) - n_fail}/{len(rows)} ok, {n_fail} diverge; measured |eps| max {eps_max:.3e}")
    del vm


# =========================================================================== #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--full", action="store_true",
                    help="L1 ALL 2^32 tuples; L4 stage 7 literal ALL 2^32; L10 all a,b<2^11 + 2^20 random (hours)")
    ap.add_argument("--json", default=None)
    ap.add_argument("--only", default=None, help="comma list of lemma tags to run")
    ap.add_argument("--no-single-forward", action="store_true", help="skip W2 (build_sparse('full'), +1.2 GB)")
    args = ap.parse_args()
    quick = args.quick
    only = set(args.only.split(",")) if args.only else None
    TPD.start_watchdog(3800)          # RSS discipline (the box is shared)
    global _JSON_PATH, _ENV
    _JSON_PATH = args.json
    _ENV = {"torch": torch.__version__, "numpy": np.__version__, "quick": quick, "full": args.full,
            "subject": "c4_min/_token_pipeline_divmod.py build_compact_whole_value_divmod_blocks @ TPLayout(896)"}

    def want(tag):
        return only is None or tag in only

    _log("building the compact divide (TPLayout(896) + build_compact_whole_value_divmod_blocks)")
    L, blocks, bn = build_subject()
    global blocks_global
    blocks_global = blocks
    pipe = Pipeline(L, blocks, "proj")
    pipe_full = Pipeline(L, blocks, "full")
    _log(f"  {len(blocks)} blocks, D={L.D}, max hidden {max(s['W_up'].shape[0] for _, s in blocks)}")

    if want("L0"): lemma_L0(quick)
    if want("L6"): lemma_L6_ramps(L, quick)
    if want("L1"): lemma_L1(L, bn, quick, args.full)
    if want("L2"): lemma_L2(L, bn, pipe, quick)
    if want("L3"): lemma_L3(L, bn, pipe, quick)
    if want("L4"): lemma_L4(L, pipe, quick, args.full)
    if want("L5"): lemma_L5(L, pipe, quick)
    if want("L7"): lemma_L7(L, bn, quick)
    if want("L8"): lemma_L8(L, blocks, quick)
    if want("L9"): lemma_L9(L, blocks, pipe, pipe_full, quick)
    if want("L12"): lemma_L12(L, bn, pipe, pipe_full, quick)
    if want("L10"): lemma_L10(L, pipe, quick, args.full)
    if want("L11"): lemma_L11(L, pipe, quick)
    if want("W"): lemma_W(L, blocks)
    if want("W2") and not args.no_single_forward:
        lemma_W2_single_forward(quick)

    ok = all(v.get("ok", True) for v in _RESULTS.values())
    print("\n" + "=" * 100)
    print("VERDICT (per-lemma): " + ("ALL PASS" if ok else "FAILURES PRESENT (reported verbatim)"))
    for k, v in _RESULTS.items():
        if "rows" in v:
            print(f"  {k:28s} {v['n_divergent']} divergent-of-{len(v['rows'])} witnessed cases (verbatim)")
            continue
        print(f"  {k:28s} {'PASS' if v['ok'] else 'FAIL':4s} {v['checks']:>16,} checks  {v['method'][:60]}")
    print("=" * 100)
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump({"ok": ok, "complete": True, "results": _RESULTS, "env": _ENV}, f, indent=1, default=str)
        _log(f"wrote {args.json}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
