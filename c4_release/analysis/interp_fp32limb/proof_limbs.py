#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""proof_limbs.py — exactness lemmas for the fp32-LIMB runtime (W-A6).

Subject: ``examples/clever_minflop_fp32_runtime.py`` (``Fp32LimbFullISAVM`` +
the module-level half-limb primitives + the limb cells it imports from
``examples/clever_fp32_fullops.py`` / ``BitSerialBitwise``) — the limb
arithmetic path of the min-flop machine: every 32-bit quantity carried as two
16-bit halves, every fp32 op on integers < 2^17.  Doc:
``docs/INTERP_FP32LIMB_PROOF.md`` (per-op table + gaps); results land in
``analysis/interp_fp32limb/results/proof_limbs.json``.

WHAT "PROOF" MEANS HERE (same honest scope as analysis/interp_proof.py):
numerical-analysis standard, not Lean.  Every PRIMITIVE is exhausted over its
full enumerable domain; compositions are proven component-wise (an fp32 op on
exactly-representable integers whose exact result is < 2^24 is exact — an
IEEE-754 fact, itself machine-checked on enumerable subdomains) and confirmed
on adversarial batteries exercising every wrap/carry/borrow path.  The only
transcendental touchpoints (torch ``silu`` inside the §593 product gate,
``torch.pow(2,·)``) run on FINITE enumerable domains, exhausted with the real
ops and stated as axioms (the transcendental boundary, as in INTERP_PROOF).

THE CENTRAL QUESTION — limb products up to (2^16-1)^2 ~ 2^32 exceed fp32's
2^24 exact-integer range: the runtime never forms a 16x16 product.  MUL splits
to base-256 limbs (byte products <= 255^2 < 2^16) and scales by S = 2^12
inside the §593 SwiGLU gate, so the largest single fp32 product is
S*(a*b) <= 2^12 * 65025 whose significand needs only 17 bits -> EXACT; DIV/MOD
never multiply (bit-serial restoring division: shift/compare/subtract only);
SHL is MUL by 2^n.  L0/L9/L10 machine-check all of this.

LEMMA MAP (method; full domain where enumerable):
  L0  IEEE binary32 model: numpy float32 == independent Fraction-based
      round-to-nearest-even oracle (boundary-rich battery) == torch CPU
      float32; integer add/mul exactness below 2^24 (exhaustive subdomains);
      power-of-two division exact (all a < 2^18 x k < 19); floor exact.
  L1  split/join: all 2^32 values (chunked) + runtime scalar round-trip.
  L2  fold16: every integer in [-2^17-2, 2^17+2].
  L3  add32 (carry): lo-plane ALL 2^32 (alo,blo) pairs; hi-plane ALL 2^32
      (ahi,bhi) pairs x carry {0,1}; composed battery.  carry is a pure
      function of the lo plane -> the two planes cover ALL 2^64 operand pairs.
  L4  sub32 (borrow): same two-plane structure incl. the negative-hi fold.
  L5  mask_halves: every power-of-two-minus-one mask 2^k-1, k in [0,32]
      (0xFF/0xFFFF/0xFFFFFFFF included), all 2^16 values per half.
  L6  compares: pairwise ==/>=/< sweep over [0,2^17]^2 (compare-exactness
      axiom) + composed eq/ge_u32/ge_s32 vs python ints.
  L7  bit-serial bitwise: peel ALL x in [0,2^16) x k in [0,32); 1-bit op over
      {0,1}^2 via the REAL torch §593 gate; composed battery; AND verified by
      full 2^32 separability sweep (per-bit independence).
  L8  pow2 halves: every n in [0,64) — the runtime's full count domain.
  L9  MUL: §593 byte gate over ALL 65536 byte pairs (real torch); carry-resolve
      over every reachable column value (< 2^18); limb schoolbook vs python
      int on byte-boundary^8 structured + random batteries (runtime torch).
  L10 DIV/MOD: shl1/sub/bit-extract primitives over full planes; composed
      restoring division vs python with the integer-range invariant asserted
      per iteration; d=0 -> 0; every divisor < 2^16 x boundary dividends.
  L11 SHL/SHR composed vs floor(v_signed/2^n) and (v*2^n)&2^32, n in [0,64).
  L12 LC sign-extend over all 256 bytes x widths {8,16,32}.
  L13 framing ops (IMM/LEA/PSH/LI/LC/SI/SC/JMP/BZ/BNZ/JSR/ENT/ADJ/LEV) via the
      runtime's own candidate table over adversarial register states.
  W   divergence WITNESSES limb-vs-fp64-machine (executed, verbatim): CMP
      signed-vs-unsigned order at 32-bit; SHR sign-fill for n in [32,63);
      shift counts >= 2^16 taken mod 2^16; the fp64 machine's OWN wide-MUL
      inexactness (the limb machine is the exact one there).

Run:
    PYTHONHASHSEED=0 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= \
        python analysis/interp_fp32limb/proof_limbs.py            # full, ~15 min
    ... proof_limbs.py --quick                                     # smoke
    ... proof_limbs.py --json analysis/interp_fp32limb/results/proof_limbs.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import resource
import struct
import sys
import time
from fractions import Fraction
from typing import Dict, List, Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch

import examples.clever_minflop_fp32_runtime as RT
from examples.clever_fp32_fullops import swiglu_mul593, SCALE_593
from examples.clever_vm_fullisa import BitSerialBitwise, FullISACleverVM
from c4_min import isa

F32 = np.float32
H = 65536.0
MASK32 = 0xFFFFFFFF
MASK16 = 0xFFFF
MASK8 = 0xFF

_RESULTS: Dict[str, dict] = {}
_T0 = time.time()


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _log(msg: str) -> None:
    print(f"[{time.time() - _T0:7.1f}s rss<{_rss_mb():6.0f}MB] {msg}", flush=True)


def _record(name: str, method: str, domain: str, checks: int,
            failures: List[str], extra: dict | None = None) -> bool:
    ok = not failures
    entry = {"method": method, "domain": domain, "checks": checks,
             "failures": failures[:20], "n_failures": len(failures), "ok": ok}
    if extra:
        entry.update(extra)
    _RESULTS[name] = entry
    _log(f"{'PASS' if ok else 'FAIL'}  {name}: {checks:,} checks"
         f"{'' if ok else f' — {len(failures)} FAILURES (first: {failures[0]!r})'}")
    return ok


# =========================================================================== #
# L0 — the IEEE binary32 model (the schematic's semantics)
# =========================================================================== #
def _rn_binary32(q: Fraction) -> float:
    """Independent round-to-nearest-even of an exact rational to IEEE binary32,
    returned as the float64 holding the same value (binary32 values are exact
    in float64).  Pure integer arithmetic; no numpy."""
    if q == 0:
        return 0.0
    sign = -1.0 if q < 0 else 1.0
    q = abs(q)
    e = q.numerator.bit_length() - q.denominator.bit_length()
    two = Fraction(2)
    while two ** (e + 1) <= q:
        e += 1
    while two ** e > q:
        e -= 1
    shift = e - 23
    if shift >= 0:
        m_frac = Fraction(q.numerator, q.denominator * (1 << shift))
    else:
        m_frac = Fraction(q.numerator * (1 << -shift), q.denominator)
    fl = m_frac.numerator // m_frac.denominator
    rem = m_frac - fl
    m = fl
    if rem > Fraction(1, 2):
        m = fl + 1
    elif rem == Fraction(1, 2):
        m = fl + 1 if fl % 2 else fl
    if m == (1 << 24):
        m >>= 1
        e += 1
    if e > 127:
        return sign * math.inf
    if e < -126:
        val = Fraction(m) * Fraction(2) ** (e - 23)
        if val == 0:
            return 0.0 * sign
        units = val / Fraction(2) ** -149
        fl = units.numerator // units.denominator
        rem = units - fl
        u = fl
        if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and fl % 2):
            u = fl + 1
        if u >= (1 << 24):
            u = (1 << 23)
        return sign * float(u) * 2.0 ** -149
    return sign * math.ldexp(m, e - 23)


def _bits_f64(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def lemma_L0(quick: bool) -> None:
    fails: List[str] = []
    rng = np.random.default_rng(20261113)
    checks = 0

    # (a) numpy float32 == Fraction-RN oracle on a boundary-rich battery
    vals = np.concatenate([
        np.arange(0, 256, dtype=np.float64),
        np.array([0, 1, 2, 15, 16, 17, 4095, 4096, 4097, 2**12 - 1, 2**12,
                  2**12 + 1, 2**16 - 1, 2**16, 2**16 + 1, 2**17 - 2, 2**17 - 1,
                  2**20, 2**23, 2**24 - 1, 2**24, 2**24 + 1, 2**24 + 2,
                  2**25 - 1, 2**28, 2.5, 1.5, 0.5, 16777217.0], dtype=np.float64),
        rng.random(256) * 2**25,
    ]).astype(np.float32)
    n = 2048 if quick else 16384
    ia = rng.integers(0, len(vals), size=n)
    ib = rng.integers(0, len(vals), size=n)
    ops = {"add": lambda x, y: x + y, "sub": lambda x, y: x - y,
           "mul": lambda x, y: x * y}
    for opn, np_op in ops.items():
        a32 = vals[ia]
        b32 = vals[ib]
        got = np_op(a32, b32).astype(np.float32)
        for j in range(n):
            a = Fraction(float(a32[j]))
            b = Fraction(float(b32[j]))
            ref = _rn_binary32({"add": a + b, "sub": a - b,
                                "mul": a * b}[opn])
            g = np.float32(got[j])
            if _bits_f64(float(g)) != _bits_f64(ref):
                fails.append(f"L0a {opn}({float(a32[j])!r},{float(b32[j])!r}):"
                             f" np={float(g)!r} oracle={ref!r}")
            checks += 1
    # (b) power-of-two division: a / 2^k exact for all a in [0,2^18), k<19
    amax = 1 << 13 if quick else 1 << 18
    a_all = np.arange(amax, dtype=np.float32)
    for k in range(19):
        q = (a_all / np.float32(float(1 << k))).astype(np.float32)
        ref = np.arange(amax, dtype=np.float64) / float(1 << k)
        checks += amax
        if np.any(q.astype(np.float64) != ref):
            fails.append(f"L0b pow2-div k={k} nonexact")
    # (c) integer exactness: fl(a+b)==a+b for ALL a,b<4096 (2^24 pairs)
    m = 128 if quick else 4096
    for b0 in range(0, m, 256):
        bs = min(b0 + 256, m) - b0
        a = np.arange(m, dtype=np.float32)
        b = np.arange(b0, b0 + bs, dtype=np.float32)
        s = (a[:, None] + b[None, :]).astype(np.float32)
        ref = (np.arange(m)[:, None] + np.arange(b0, b0 + bs)[None, :])
        checks += s.size
        if np.any(s.astype(np.int64) != ref):
            fails.append(f"L0c int-add block b0={b0} nonexact")
    # bytes: fl(a*b)==a*b for ALL byte pairs; the SCALED gate product exact
    by = np.arange(256, dtype=np.float32)
    prod = (by[:, None] * by[None, :]).astype(np.float32)
    checks += prod.size
    if np.any(prod.astype(np.int64)
              != np.arange(256)[:, None] * np.arange(256)[None, :]):
        fails.append("L0c byte product nonexact")
    sa = (np.float32(SCALE_593) * by[:, None]).astype(np.float32)
    big = (sa * by[None, :]).astype(np.float32)
    checks += big.size
    if np.any(big.astype(np.float64)
              != np.float64(SCALE_593)
              * (np.arange(256)[:, None] * np.arange(256)[None, :])):
        fails.append("L0c scaled byte product (S*a)*b nonexact")
    back = (big / np.float32(SCALE_593)).astype(np.float32)
    checks += back.size
    if np.any(back.astype(np.int64)
              != np.arange(256)[:, None] * np.arange(256)[None, :]):
        fails.append("L0c (S*a)*b/S != a*b")
    # (d) floor exact on all integers in [-2^14, 2^18)
    xs = np.concatenate([np.arange(-(1 << 14), 0),
                         np.arange(0, 1 << 18)]).astype(np.float32)
    checks += xs.size
    if np.any(np.floor(xs).astype(np.int64)
              != np.concatenate([np.arange(-(1 << 14), 0), np.arange(0, 1 << 18)])):
        fails.append("L0d floor nonexact")
    # (e) torch CPU float32 == numpy float32 on the runtime's elementwise set
    ta = torch.from_numpy(vals[ia].copy())
    tb = torch.from_numpy(vals[ib].copy())
    na, nb = vals[ia], vals[ib]
    for opn, np_op, t_op in (
            ("add", lambda x, y: x + y, lambda x, y: x + y),
            ("sub", lambda x, y: x - y, lambda x, y: x - y),
            ("mul", lambda x, y: x * y, lambda x, y: x * y),
            ("div_pow2", lambda x, y: x / np.float32(4096.0),
             lambda x, y: x / 4096.0)):
        t_out = t_op(ta, tb).numpy()
        n_out = np_op(na, nb).astype(np.float32)
        checks += n
        if not np.array_equal(np.atleast_1d(t_out), np.atleast_1d(n_out)):
            fails.append(f"L0e torch!=numpy on {opn}")
    t_out = torch.floor(ta).numpy()
    n_out = np.floor(na).astype(np.float32)
    checks += n
    if not np.array_equal(t_out, n_out):
        fails.append("L0e torch!=numpy on floor")
        if not np.array_equal(np.atleast_1d(t_out), np.atleast_1d(n_out)):
            fails.append(f"L0e torch!=numpy on {opn}")
    _record("L0_model",
            "Fraction-RN oracle battery + exhaustive integer subdomains "
            "(pow2-div, int-add, bytes, floor) + torch-vs-numpy",
            f"oracle n={n}/op; pow2-div a<{amax}; int-add a,b<{m}; "
            f"bytes^2; floor", checks, fails)


# =========================================================================== #
# THE SCHEMATIC — independent re-implementation of every runtime primitive in
# numpy float32 (IEEE binary32, single rounding).  No runtime code imported.
# =========================================================================== #
def sch_fold16(x):
    return (x - F32(H) * np.floor(x / F32(H))).astype(np.float32)


def sch_add32(ahi, alo, bhi, blo):
    lo = (alo + blo).astype(np.float32)
    carry = np.floor(lo / F32(H)).astype(np.float32)
    lo = (lo - carry * F32(H)).astype(np.float32)
    hi = (ahi + bhi + carry).astype(np.float32)
    return sch_fold16(hi), lo


def sch_sub32(ahi, alo, bhi, blo):
    lo = (alo - blo).astype(np.float32)
    borrow = (lo < np.float32(0.0)).astype(np.float32)
    lo = (lo + borrow * F32(H)).astype(np.float32)
    hi = (ahi - bhi - borrow).astype(np.float32)
    return sch_fold16(hi), lo


def sch_mask(hi, lo, mask: int):
    if mask == MASK32:
        return sch_fold16(hi), sch_fold16(lo)
    lo_m = mask & MASK16
    hi_m = (mask >> 16) & MASK16
    if lo_m == MASK16:
        lo2 = sch_fold16(lo)
    else:
        d = np.float32(float(lo_m + 1))
        lo2 = (lo - d * np.floor(lo / d)).astype(np.float32)
    if hi_m == 0:
        hi2 = np.zeros_like(np.asarray(lo), dtype=np.float32)
    elif hi_m == MASK16:
        hi2 = sch_fold16(hi)
    else:
        d = np.float32(float(hi_m + 1))
        hi2 = (hi - d * np.floor(hi / d)).astype(np.float32)
    return hi2, lo2


def sch_pow2(n):
    p = np.power(np.full(np.asarray(n).shape, 2.0, dtype=np.float32),
                 np.minimum(n, np.float32(31.0))).astype(np.float32)
    p = np.where(n >= np.float32(32.0), np.float32(0.0), p).astype(np.float32)
    return sch_fold16(np.floor(p / F32(H)).astype(np.float32)), sch_fold16(p)


def sch_peel(x, k: int):
    s = (np.asarray(x) / np.float32(float(1 << k))).astype(np.float32)
    f = np.floor(s)
    return (f - np.float32(2.0) * np.floor(f / np.float32(2.0))).astype(np.float32)


def sch_bitwise(a, b, op: str):
    c1, c2, c3 = {"AND": (0, 0, 1), "OR": (1, 1, -1), "XOR": (1, 1, -2)}[op]
    out = np.zeros_like(np.asarray(a), dtype=np.float32)
    for k in range(32):
        ak = sch_peel(a, k)
        bk = sch_peel(b, k)
        rk = (np.float32(c1) * ak + np.float32(c2) * bk
              + np.float32(c3) * (ak * bk).astype(np.float32)).astype(np.float32)
        out = (out + rk * np.float32(float(1 << k))).astype(np.float32)
    return out


def sch_byte_limbs(hi, lo):
    lo = sch_fold16(lo)
    hi = sch_fold16(hi)
    l0 = (lo - np.float32(256.0)
          * np.floor(lo / np.float32(256.0))).astype(np.float32)
    l1 = np.floor(lo / np.float32(256.0)).astype(np.float32)
    l2 = (hi - np.float32(256.0)
          * np.floor(hi / np.float32(256.0))).astype(np.float32)
    l3 = np.floor(hi / np.float32(256.0)).astype(np.float32)
    return [l0, l1, l2, l3]


def sch_limb_mul(ahi, alo, bhi, blo):
    al = sch_byte_limbs(ahi, alo)
    bl = sch_byte_limbs(bhi, blo)
    cols = [np.zeros_like(al[0], dtype=np.float32) for _ in range(8)]
    for i in range(4):
        for j in range(4):
            cols[i + j] = (cols[i + j]
                           + (al[i] * bl[j]).astype(np.float32)).astype(np.float32)
    out = []
    carry = np.zeros_like(al[0], dtype=np.float32)
    for p in range(8):
        v = (cols[p] + carry).astype(np.float32)
        carry = np.floor(v / np.float32(256.0)).astype(np.float32)
        out.append((v - np.float32(256.0) * carry).astype(np.float32))
    lo = (out[0] + np.float32(256.0) * out[1]).astype(np.float32)
    hi = (out[2] + np.float32(256.0) * out[3]).astype(np.float32)
    return hi, lo


def sch_shl1(hi, lo, bit):
    lo2 = (lo * np.float32(2.0) + bit).astype(np.float32)
    carry = np.floor(lo2 / F32(H)).astype(np.float32)
    lo_new = (lo2 - carry * F32(H)).astype(np.float32)
    hi2 = (hi * np.float32(2.0) + carry).astype(np.float32)
    hi_new = (hi2 - np.floor(hi2 / F32(H)) * F32(H)).astype(np.float32)
    return hi_new, lo_new


def sch_ge_halves(xhi, xlo, yhi, ylo):
    return (xhi > yhi) | ((xhi == yhi) & (xlo >= ylo))


def sch_sub_halves(xhi, xlo, yhi, ylo):
    lo = (xlo - ylo).astype(np.float32)
    borrow = (lo < np.float32(0.0)).astype(np.float32)
    lo = (lo + borrow * F32(H)).astype(np.float32)
    hi = (xhi - yhi - borrow).astype(np.float32)
    return hi, lo


def sch_divmod(vhi, vlo, dhi, dlo, assert_invariant=False):
    vhi = sch_fold16(vhi)
    vlo = sch_fold16(vlo)
    q_hi = np.zeros_like(vlo, dtype=np.float32)
    q_lo = np.zeros_like(vlo, dtype=np.float32)
    r_hi = np.zeros_like(vlo, dtype=np.float32)
    r_lo = np.zeros_like(vlo, dtype=np.float32)
    peak = 0.0
    for i in range(31, -1, -1):
        src, k = (vhi, i - 16) if i >= 16 else (vlo, i)
        f = np.floor(src / np.float32(float(1 << k))).astype(np.float32)
        bit = (f - np.float32(2.0) * np.floor(f / np.float32(2.0))).astype(np.float32)
        r_hi, r_lo = sch_shl1(r_hi, r_lo, bit)
        q_hi, q_lo = sch_shl1(q_hi, q_lo, np.float32(0.0))
        ge = sch_ge_halves(r_hi, r_lo, dhi, dlo)
        s_hi, s_lo = sch_sub_halves(r_hi, r_lo, dhi, dlo)
        r_hi = np.where(ge, s_hi, r_hi).astype(np.float32)
        r_lo = np.where(ge, s_lo, r_lo).astype(np.float32)
        q_lo = np.where(ge, (q_lo + np.float32(1.0)).astype(np.float32), q_lo)
        if assert_invariant:
            for t in (q_hi, q_lo, r_hi, r_lo, s_hi, s_lo, bit):
                t = np.atleast_1d(np.asarray(t))
                mx = float(np.abs(t).max())
                peak = max(peak, mx)
                if mx >= 2.0 * H:
                    raise AssertionError(f"invariant broken: |t|={mx}")
                if not np.all(t == np.round(t)):
                    raise AssertionError("invariant broken: non-integer")
    dz = (np.asarray(dhi) == np.float32(0.0)) & (np.asarray(dlo) == np.float32(0.0))
    q_hi = np.where(dz, np.float32(0.0), q_hi).astype(np.float32)
    q_lo = np.where(dz, np.float32(0.0), q_lo).astype(np.float32)
    r_hi = np.where(dz, np.float32(0.0), r_hi).astype(np.float32)
    r_lo = np.where(dz, np.float32(0.0), r_lo).astype(np.float32)
    return q_hi, q_lo, r_hi, r_lo, (peak if assert_invariant else None)


def sch_shr(vhi, vlo, n, m=MASK32):
    vhi = sch_fold16(vhi)
    vlo = sch_fold16(vlo)
    if m == MASK32:
        neg = vhi >= np.float32(32768.0)
    else:
        neg = vlo >= np.float32(float((m >> 1) + 1))
    z = np.float32(0.0)
    if m == MASK32:
        nhi, nlo = sch_sub32(z, z, vhi, vlo)
    else:
        nhi, nlo = sch_sub32(np.float32(float((m + 1) >> 16)),
                             np.float32(float((m + 1) & MASK16)), vhi, vlo)
    magh = np.where(neg, nhi, vhi).astype(np.float32)
    magl = np.where(neg, nlo, vlo).astype(np.float32)
    dh, dl = sch_pow2(n)
    qh, ql, _, _ = sch_divmod(magh, magl, dh, dl)[:4]
    dm1h, dm1l = sch_sub32(dh, dl, np.float32(0.0), np.float32(1.0))
    adjh, adjl = sch_add32(magh, magl, dm1h, dm1l)
    qnh, qnl, _, _ = sch_divmod(adjh, adjl, dh, dl)[:4]
    negqh, negql = sch_sub32(np.float32(0.0), np.float32(0.0), qnh, qnl)
    outh = np.where(neg, negqh, qh).astype(np.float32)
    outl = np.where(neg, negql, ql).astype(np.float32)
    # n >= 32 (2^n == 0): the quotient collapses to the SIGN FILL — 0 for
    # v >= 0, the width-mask all-ones for v < 0 (c4/gcc arithmetic shift,
    # count as-is; the G1 fix — the old form returned 0 for both signs).
    big = n >= np.float32(32.0)
    fill_hi = np.float32(float(m >> 16))
    fill_lo = np.float32(float(m & MASK16))
    outh = np.where(big & neg, fill_hi, outh).astype(np.float32)
    outl = np.where(big & neg, fill_lo, outl).astype(np.float32)
    return sch_mask(outh, outl, m)


# =========================================================================== #
# helpers (array-native, RSS-bounded chunks; no .tolist())
# =========================================================================== #
def _chunks(n: int, size: int):
    for s in range(0, n, size):
        yield s, min(s + size, n)


def u32_to_halves(v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    v = np.asarray(v).astype(np.uint32)
    return ((v >> 16).astype(np.float32),
            (v & np.uint32(0xFFFF)).astype(np.float32))


def halves_to_u64(hi: np.ndarray, lo: np.ndarray) -> np.ndarray:
    return ((hi.astype(np.int64) << 16)
            | (lo.astype(np.int64) & 0xFFFF))


# =========================================================================== #
# L1 — split/join over ALL 2^32 values (chunked, no giant allocation)
# =========================================================================== #
def lemma_L1(quick: bool) -> None:
    fails: List[str] = []
    checks = 0
    step = 1 << 22
    total = (1 << 20) if quick else (1 << 32)
    rng = np.random.default_rng(3)
    rand_u32 = rng.integers(0, 1 << 32, size=1 << 16, dtype=np.uint64)
    for s, e in _chunks(total, step):
        vv = (np.arange(s, e, dtype=np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        if quick:  # sample instead of dense in smoke mode
            vv = vv[::64]
        hi = (vv >> 16).astype(np.float32)
        lo = (vv & np.uint32(0xFFFF)).astype(np.float32)
        checks += vv.size * 2
        if np.any(hi.astype(np.uint32) != (vv >> 16)) or \
                np.any(lo.astype(np.uint32) != (vv & np.uint32(0xFFFF))):
            fails.append(f"L1 split nonexact in [{s:#x},{e:#x})")
            break
        joined = (hi.astype(np.uint64) << np.uint64(16)) + lo.astype(np.uint64)
        if np.any(joined != vv.astype(np.uint64)):
            fails.append(f"L1 join identity broken in [{s:#x},{e:#x})")
            break
    # runtime _split32/_join32_int scalar round-trip on boundary + random sample
    sample = np.concatenate([
        np.array([0, 1, 0xFFFF, 0x10000, 0x10001, 0xFFFFFFFE, 0xFFFFFFFF,
                  0x7FFFFFFF, 0x80000000, 0x10000], dtype=np.uint64), rand_u32])
    for x in sample:
        x = int(x) & MASK32
        hi_t, lo_t = RT._split32(x, 1, torch.device("cpu"))
        checks += 2
        if int(hi_t[0]) != (x >> 16) or int(lo_t[0]) != (x & 0xFFFF) \
                or RT._join32_int(hi_t, lo_t) != x:
            fails.append(f"L1 runtime split/join round-trip broken at {x:#x}")
            break
    _record("L1_split_join", "exhaustive over all 2^32 values (chunked) + "
            "runtime scalar round-trip", "split exact + join identity",
            checks, fails)


# =========================================================================== #
# L2 — fold16 over its full integer domain
# =========================================================================== #
def lemma_L2(quick: bool) -> None:
    fails: List[str] = []
    xs = np.arange(-(1 << 17) - 2, (1 << 17) + 3)
    got = sch_fold16(xs.astype(np.float32))
    ref = xs % 65536
    checks = xs.size
    bad = np.nonzero(got.astype(np.int64) != ref)[0]
    if bad.size:
        fails.append(f"L2 schematic x={xs[bad[0]]} -> {got[bad[0]]} != {ref[bad[0]]}")
    t = RT._fold16(torch.tensor(xs, dtype=torch.float32)).numpy()
    checks += xs.size
    if np.any(t != got):
        i = int(np.nonzero(t != got)[0][0])
        fails.append(f"L2 runtime _fold16 != schematic at x={xs[i]}")
    _record("L2_fold16", "exhaustive x in [-2^17-2, 2^17+2]", "schematic + runtime",
            checks, fails)


# =========================================================================== #
# L3/L4 — add32 / sub32 two-plane exhaustion (covers ALL 2^64 operand pairs:
# carry/borrow is a pure function of the lo plane; the hi plane is exhausted
# for both carry values)
# =========================================================================== #
def _plane_rows(quick: bool) -> np.ndarray:
    """a-axis values for the plane sweeps: ALL in full mode; a stride that
    keeps every boundary + a dense sample in quick mode."""
    if not quick:
        return np.arange(1 << 16, dtype=np.int64)
    base = set(range(0, 1 << 16, 257))
    base |= {0, 1, 2, 0x7FFE, 0x7FFF, 0x8000, 0x8001, 0xFFFE, 0xFFFF}
    return np.array(sorted(base), dtype=np.int64)


def _plane_lo(op: str, quick: bool) -> Tuple[int, List[str]]:
    fails: List[str] = []
    checks = 0
    vals = np.arange(1 << 16, dtype=np.float32)
    ints = np.arange(1 << 16, dtype=np.int64)
    rows = _plane_rows(quick)
    block = 256
    for s in range(0, rows.size, block):
        r = rows[s:s + block]
        a = r.astype(np.float32)
        if op == "add":
            lo = (a[:, None] + vals[None, :]).astype(np.float32)
            carry = np.floor(lo / F32(H)).astype(np.float32)
            lo2 = (lo - carry * F32(H)).astype(np.float32)
            ref_sum = r[:, None] + ints[None, :]
            ref_carry = ref_sum >= 65536
            ref_lo2 = ref_sum & 0xFFFF
        else:
            lo = (a[:, None] - vals[None, :]).astype(np.float32)
            carry = (lo < np.float32(0.0)).astype(np.float32)
            lo2 = (lo + carry * F32(H)).astype(np.float32)
            ref_sum = r[:, None] - ints[None, :]
            ref_carry = ref_sum < 0
            ref_lo2 = ref_sum & 0xFFFF          # two's-complement wrap
        checks += lo.size * 2
        bad = np.nonzero((lo2.astype(np.int64) != ref_lo2)
                         | (carry.astype(bool) != ref_carry))[0]
        if bad.size:
            i = int(bad[0])
            fails.append(f"{op} lo-plane a={int(r[i // (1 << 16)])} "
                         f"b={i % (1 << 16)}")
            break
    return checks, fails


def _plane_hi(op: str, quick: bool) -> Tuple[int, List[str]]:
    fails: List[str] = []
    checks = 0
    vals = np.arange(1 << 16, dtype=np.float32)
    ints = np.arange(1 << 16, dtype=np.int64)
    rows = _plane_rows(quick)
    block = 128
    for s in range(0, rows.size, block):
        r = rows[s:s + block]
        a = r.astype(np.float32)
        for c in (0, 1):
            if op == "add":
                hi = (a[:, None] + vals[None, :] + np.float32(c)).astype(np.float32)
                ref = r[:, None] + ints[None, :] + c
            else:
                hi = (a[:, None] - vals[None, :] - np.float32(c)).astype(np.float32)
                ref = r[:, None] - ints[None, :] - c
            got = sch_fold16(hi)
            ref16 = ref & 0xFFFF                  # two's-complement mod 2^16
            checks += hi.size
            bad = np.nonzero(got.astype(np.int64) != ref16)[0]
            if bad.size:
                i = int(bad[0])
                fails.append(f"{op} hi-plane a={int(r[i // (1 << 16)])} "
                             f"b={i % (1 << 16)} c={c}")
                break
        if fails:
            break
    return checks, fails


def _composed_addsub(op: str, quick: bool) -> Tuple[int, List[str]]:
    fails: List[str] = []
    checks = 0
    rng = np.random.default_rng(42)
    n = 1 << 12 if quick else 1 << 20
    edge = np.array([0, 1, 2, 3, 4, 0xFF, 0xFFFF, 0x10000, 0x10001,
                     0x7FFFFFFF, 0x80000000, 0xFFFFFFFE, 0xFFFFFFFF,
                     0x2FF00, 0x30800, 8, 0x7FFF, 0x8000, 0xFFFF0000,
                     0x0000FFFF], dtype=np.int64)
    av = np.concatenate([edge, rng.integers(0, 1 << 32, size=n)])
    bv = np.concatenate([edge[::-1], rng.integers(0, 1 << 32, size=n)])
    ah, al = u32_to_halves(av.astype(np.uint32))
    bh, bl = u32_to_halves(bv.astype(np.uint32))
    if op == "add":
        gh, gl = sch_add32(ah, al, bh, bl)
        ref = (av + bv) % (1 << 32)
        th, tl = RT._add32_halves(
            torch.from_numpy(ah.copy()), torch.from_numpy(al.copy()),
            torch.from_numpy(bh.copy()), torch.from_numpy(bl.copy()))
    else:
        gh, gl = sch_sub32(ah, al, bh, bl)
        ref = (av - bv) % (1 << 32)
        th, tl = RT._sub32_halves(
            torch.from_numpy(ah.copy()), torch.from_numpy(al.copy()),
            torch.from_numpy(bh.copy()), torch.from_numpy(bl.copy()))
    got = halves_to_u64(gh, gl)
    tgot = halves_to_u64(th.numpy(), tl.numpy())
    checks += av.size * 2
    bad = np.nonzero(got != ref)[0]
    if bad.size:
        i = int(bad[0])
        fails.append(f"{op} schematic32 a={int(av[i]):#x} b={int(bv[i]):#x} -> "
                     f"{int(got[i]):#x} != {int(ref[i]):#x}")
    bad = np.nonzero(tgot != ref)[0]
    if bad.size:
        i = int(bad[0])
        fails.append(f"{op} runtime32 a={int(av[i]):#x} b={int(bv[i]):#x} -> "
                     f"{int(tgot[i]):#x} != {int(ref[i]):#x}")
    # _addimm32_halves for k on a stride over [0, 2^16)
    if op == "add":
        for k in ([0, 1, 4, 255, 256, 0xFFFF] if quick
                  else range(0, 1 << 16, 97)):
            ah2, al2 = RT._addimm32_halves(
                torch.from_numpy(ah.copy()), torch.from_numpy(al.copy()), float(k))
            refk = (av + k) % (1 << 32)
            gotk = halves_to_u64(ah2.numpy(), al2.numpy())
            checks += av.size
            if np.any(gotk != refk):
                i = int(np.nonzero(gotk != refk)[0][0])
                fails.append(f"addimm k={k} a={int(av[i]):#x} -> "
                             f"{int(gotk[i]):#x} != {int(refk[i]):#x}")
                break
    return checks, fails


def lemma_L3(quick: bool) -> None:
    c1, f1 = _plane_lo("add", quick)
    c2, f2 = _plane_hi("add", quick)
    c3, f3 = _composed_addsub("add", quick)
    _record("L3_add32",
            "two-plane exhaustion: lo ALL 2^32 (alo,blo) pairs; hi ALL 2^32 "
            "(ahi,bhi) pairs x carry {0,1}; composed 32-bit battery.  carry "
            "is a pure function of the lo plane -> covers ALL 2^64 pairs",
            "schematic + runtime torch", c1 + c2 + c3, f1 + f2 + f3)


def lemma_L4(quick: bool) -> None:
    c1, f1 = _plane_lo("sub", quick)
    c2, f2 = _plane_hi("sub", quick)
    c3, f3 = _composed_addsub("sub", quick)
    _record("L4_sub32",
            "two-plane exhaustion (borrow, incl. negative-hi fold) + composed "
            "32-bit battery; covers ALL 2^64 pairs",
            "schematic + runtime torch", c1 + c2 + c3, f1 + f2 + f3)


# =========================================================================== #
# L5 — mask_halves for every power-of-two-minus-one mask
# =========================================================================== #
def lemma_L5(quick: bool) -> None:
    fails: List[str] = []
    checks = 0
    vals = np.arange(1 << 16, dtype=np.float32)
    ints = np.arange(1 << 16, dtype=np.int64)
    ks = list(range(0, 33, 4)) if quick else list(range(0, 33))
    masks = [(1 << k) - 1 for k in ks]
    for mask in masks:
        for half in (0, 1):
            x = vals
            hi = x if half else np.zeros_like(x)
            lo = np.zeros_like(x) if half else x
            gh, gl = sch_mask(hi, lo, mask)
            ref_lo = (ints if not half else np.zeros_like(ints)) & mask & MASK16
            ref_hi = (((ints << 16) & mask) >> 16) if half else np.zeros_like(ints)
            checks += x.size * 2
            if np.any(gl.astype(np.int64) != ref_lo) or \
                    np.any(gh.astype(np.int64) != ref_hi):
                fails.append(f"mask {mask:#x} half {half} nonexact")
        n = 1 << 10
        rng = np.random.default_rng(mask + 1)
        hh = rng.integers(0, 1 << 16, size=n).astype(np.float32)
        ll = rng.integers(0, 1 << 16, size=n).astype(np.float32)
        hh[:8] = [0, 1, 0x7FFF, 0x8000, 0xFFFE, 0xFFFF, 0, 0xFFFF]
        ll[:8] = [0, 0xFFFF, 0x7FFF, 0x8000, 0xFFFE, 0xFFFF, 0xFF, 0x100]
        rh, rl = RT._mask_halves(torch.tensor(hh), torch.tensor(ll), mask)
        sh, sl = sch_mask(hh, ll, mask)
        checks += n * 2
        if np.any(rh.numpy() != sh) or np.any(rl.numpy() != sl):
            fails.append(f"runtime != schematic at mask {mask:#x}")
    _record("L5_mask",
            "exhaustive per-mask per-half over all 2^16 values; masks 2^k-1 "
            "k in [0,32] (0xFF/0xFFFF/0xFFFFFFFF included); runtime battery",
            "schematic + runtime torch", checks, fails)


# =========================================================================== #
# L6 — comparisons: the exactness axiom + composed limb compares
# =========================================================================== #
def lemma_L6(quick: bool) -> None:
    fails: List[str] = []
    checks = 0
    vmax = (1 << 11) if quick else ((1 << 17) + 1)
    vals = np.arange(vmax, dtype=np.float32)
    ints = np.arange(vmax, dtype=np.int64)
    block = 64 if quick else 256
    for s, e in _chunks(vmax, block):
        a = vals[s:e]
        ai = ints[s:e]
        eq = (a[:, None] == vals[None, :])
        ge = (a[:, None] >= vals[None, :])
        lt = (a[:, None] < vals[None, :])
        req = (ai[:, None] == ints[None, :])
        rge = (ai[:, None] >= ints[None, :])
        rlt = (ai[:, None] < ints[None, :])
        checks += eq.size * 3
        if not (np.array_equal(eq, req) and np.array_equal(ge, rge)
                and np.array_equal(lt, rlt)):
            fails.append(f"L6a fp32 compare != int compare in [{s},{e})")
            break
    # composed limb compares on boundary-cross + random batteries
    rng = np.random.default_rng(11)
    n32 = 1 << 12 if quick else 1 << 20
    edge = np.array([0, 1, 0xFFFF, 0x10000, 0x10001, 0x7FFFFFFF, 0x7FFFFFFE,
                     0x80000000, 0x80000001, 0xFFFFFFFE, 0xFFFFFFFF,
                     0x0000FFFF, 0xFFFF0000], dtype=np.uint32)
    av = np.concatenate([np.repeat(edge, edge.size),
                         rng.integers(0, 1 << 32, size=n32).astype(np.uint32)])
    bv = np.concatenate([np.tile(edge, edge.size),
                         rng.integers(0, 1 << 32, size=n32).astype(np.uint32)])
    s32v = np.where(av >= np.uint32(1 << 31), av.astype(np.int64) - (1 << 32),
                    av.astype(np.int64))
    s32b = np.where(bv >= np.uint32(1 << 31), bv.astype(np.int64) - (1 << 32),
                    bv.astype(np.int64))
    ah, al = u32_to_halves(av)
    bh, bl = u32_to_halves(bv)
    ref_eq = (av == bv)
    ref_geu = (av >= bv)
    ref_ges = (s32v >= s32b)
    sch_eq = (ah == bh) & (al == bl)
    sch_geu = (ah > bh) | ((ah == bh) & (al >= bl))
    a_neg = ah >= np.float32(32768.0)
    b_neg = bh >= np.float32(32768.0)
    sch_ges = np.where(a_neg ^ b_neg, ~a_neg, sch_geu)
    checks += av.size * 3
    if not np.array_equal(sch_eq, ref_eq):
        fails.append("L6b eq_halves wrong")
    if not np.array_equal(sch_geu, ref_geu):
        i = int(np.nonzero(sch_geu != ref_geu)[0][0])
        fails.append(f"L6b ge_u32 wrong at a={int(av[i]):#x} b={int(bv[i]):#x}")
    if not np.array_equal(sch_ges, ref_ges):
        i = int(np.nonzero(sch_ges != ref_ges)[0][0])
        fails.append(f"L6b ge_s32 wrong at a={int(av[i]):#x} b={int(bv[i]):#x}")
    tah = torch.from_numpy(ah.copy())
    tal = torch.from_numpy(al.copy())
    tbh = torch.from_numpy(bh.copy())
    tbl = torch.from_numpy(bl.copy())
    t_eq = RT._eq_halves(tah, tal, tbh, tbl).numpy().astype(bool)
    t_geu = RT._ge_u32_halves(tah, tal, tbh, tbl).numpy().astype(bool)
    t_ges = RT._ge_s32_halves(tah, tal, tbh, tbl).numpy().astype(bool)
    checks += av.size * 3
    if not (np.array_equal(t_eq, ref_eq) and np.array_equal(t_geu, ref_geu)
            and np.array_equal(t_ges, ref_ges)):
        fails.append("L6b runtime limb compare wrong")
    _record("L6_compare",
            "pairwise ==/>=/< sweep over [0,2^17]^2 (compare-exactness axiom) "
            "+ composed eq/ge_u32/ge_s32 vs python on boundary^2 + random",
            "schematic + runtime torch", checks, fails)


# =========================================================================== #
# L7 — bit-serial bitwise cell
# =========================================================================== #
def lemma_L7(quick: bool, cell: BitSerialBitwise) -> None:
    fails: List[str] = []
    checks = 0
    xs = np.arange(1 << 16, dtype=np.float32)
    xints = np.arange(1 << 16, dtype=np.int64)
    for k in range(0, 32, 4 if quick else 1):
        got = sch_peel(xs, k)
        ref = (xints >> k) & 1
        checks += xs.size
        if np.any(got.astype(np.int64) != ref):
            fails.append(f"L7a schematic peel k={k}")
        t = BitSerialBitwise._peel_bit(torch.from_numpy(xs), k).numpy()
        checks += xs.size
        if np.any(t != got):
            fails.append(f"L7a runtime peel k={k} != schematic")
    # the 1-bit op over {0,1}^2 via the REAL torch cell (§593 gate included)
    for op in ("OR", "AND", "XOR"):
        ref = {"OR": lambda a, b: a | b, "AND": lambda a, b: a & b,
               "XOR": lambda a, b: a ^ b}[op]
        for a in (0, 1):
            for b in (0, 1):
                ak = torch.tensor([float(a)], dtype=torch.float32)
                bk = torch.tensor([float(b)], dtype=torch.float32)
                r = float(cell._bit_op(op, ak, bk)[0])
                checks += 1
                if r != ref(a, b):
                    fails.append(f"L7b {op}({a},{b}) -> {r}")
    # composed cell vs python: boundary x random batteries (schematic+runtime)
    rng = np.random.default_rng(13)
    edge = np.array([0, 1, 2, 0x7F, 0x80, 0xFF, 0x8000, 0xFFFF, 0xAAAA,
                     0x5555, 0xFF00, 0x00FF, 0x8001, 0xFFFE], dtype=np.uint32)
    nr = 1 << 12 if quick else 1 << 20
    av = np.concatenate([np.repeat(edge, edge.size),
                         rng.integers(0, 1 << 16, size=nr).astype(np.uint32)])
    bv = np.concatenate([np.tile(edge, edge.size),
                         rng.integers(0, 1 << 16, size=nr).astype(np.uint32)])
    af = av.astype(np.float32)
    bf = bv.astype(np.float32)
    for op, refn in (("OR", np.bitwise_or), ("AND", np.bitwise_and),
                     ("XOR", np.bitwise_xor)):
        got = sch_bitwise(af, bf, op)
        tgot = cell(torch.from_numpy(af.copy()), torch.from_numpy(bf.copy()),
                    op).numpy()
        ref = refn(av, bv).astype(np.int64)
        checks += av.size * 2
        if np.any(got.astype(np.int64) != ref):
            i = int(np.nonzero(got.astype(np.int64) != ref)[0][0])
            fails.append(f"L7c schematic {op} a={int(av[i]):#x} b={int(bv[i]):#x} "
                         f"-> {int(got[i])}")
        if np.any(tgot.astype(np.int64) != ref):
            i = int(np.nonzero(tgot.astype(np.int64) != ref)[0][0])
            fails.append(f"L7c runtime {op} a={int(av[i]):#x} b={int(bv[i]):#x} "
                         f"-> {int(tgot[i])}")
    # full 2^32 AND sweep via per-bit separability (vectorized, block-bounded)
    if not quick:
        vals16 = np.arange(1 << 16, dtype=np.int64)
        block = 64
        broke = False
        for s, e in _chunks(1 << 16, block):
            a = vals16[s:e]
            out = np.zeros((e - s, 1 << 16), dtype=np.int64)
            for k in range(16):
                ak = ((a >> k) & 1)[:, None]
                bk = ((vals16 >> k) & 1)[None, :]
                out += (ak & bk) * (1 << k)
            ref = (a[:, None] & vals16[None, :])
            checks += out.size
            if not np.array_equal(out, ref):
                i, j = np.nonzero(out != ref)
                fails.append(f"L7d AND separability broken a={s + i[0]} b={j[0]}")
                broke = True
                break
    _record("L7_bitwise",
            "peel: all 2^16 x 32 k; 1-bit op: {0,1}^2 (real §593 gate); "
            "composed boundary^2 + random battery; AND full 2^32 separability sweep",
            "schematic + runtime torch cell", checks, fails)


# =========================================================================== #
# L8 — pow2 halves over the runtime's full count domain [0,64)
# =========================================================================== #
def lemma_L8(quick: bool) -> None:
    fails: List[str] = []
    n = np.arange(64, dtype=np.float32)
    hi, lo = sch_pow2(n)
    thi, tlo = RT.Fp32LimbFullISAVM._pow2_halves(torch.from_numpy(n))
    kk = np.arange(64)
    ref = np.where(kk < 32, np.left_shift(1, np.minimum(kk, 31)), 0).astype(np.int64)
    checks = 64 * 4
    if np.any(lo.astype(np.int64) != (ref & 0xFFFF)) or \
            np.any(hi.astype(np.int64) != (ref >> 16)):
        fails.append("L8 schematic pow2 wrong")
    if not (np.array_equal(thi.numpy(), hi) and np.array_equal(tlo.numpy(), lo)):
        fails.append("L8 runtime pow2 != schematic")
    _record("L8_pow2", "exhaustive n in [0,64) (the runtime's count domain)",
            "schematic + runtime torch", checks, fails)


# =========================================================================== #
# L9 — MUL: §593 byte gate, carry resolve, limb schoolbook
# =========================================================================== #
def lemma_L9(quick: bool) -> None:
    fails: List[str] = []
    checks = 0
    # (a) §593 SwiGLU byte gate over ALL 65536 byte pairs — the real torch op
    a = np.arange(256, dtype=np.float32)
    A = np.repeat(a, 256)
    B = np.tile(a, 256)
    got = swiglu_mul593(torch.from_numpy(A.copy()),
                        torch.from_numpy(B.copy())).numpy()
    ref = (A.astype(np.int64) * B.astype(np.int64)).astype(np.float32)
    checks += A.size
    if np.any(got != ref):
        i = int(np.nonzero(got != ref)[0][0])
        fails.append(f"L9a byte gate a={A[i]} b={B[i]} -> {got[i]} != {ref[i]}")
    # silu saturation axioms (the transcendental boundary; FINITE domain)
    import torch.nn.functional as Fn
    S = float(SCALE_593)
    aa = torch.arange(256, dtype=torch.float32)
    sa = Fn.silu(aa * S)
    sna = Fn.silu(-(aa * S))
    checks += 512
    if not bool((sa[1:] == (aa * S)[1:]).all()):
        fails.append("L9a silu(S*a) != S*a for some a in [1,256)")
    if float(sa[0]) != 0.0:
        fails.append("L9a silu(0) != 0")
    if not bool((sna == 0.0).all()):
        fails.append("L9a silu(-S*a) not +-0 for some a in [0,256)")
    # (b) carry resolve over every reachable column value + carry
    col_max = 4 * 255 * 255
    vv = np.arange(0, col_max + 4096, dtype=np.float32)
    carry = np.floor(vv / np.float32(256.0)).astype(np.float32)
    byte = (vv - np.float32(256.0) * carry).astype(np.float32)
    ref_carry = np.arange(col_max + 4096) // 256
    ref_byte = np.arange(col_max + 4096) % 256
    checks += vv.size * 2
    if np.any(carry.astype(np.int64) != ref_carry) or \
            np.any(byte.astype(np.int64) != ref_byte):
        fails.append("L9b carry resolve nonexact")
    # (c) limb schoolbook: structured byte-boundary operands + random 32-bit
    rng = np.random.default_rng(17)
    bset = np.array([0, 1, 2, 0x7F, 0x80, 0xFE, 0xFF], dtype=np.uint32)
    ops_ = bset.copy()
    for p in range(1, 4):
        ops_ = (ops_[:, None] | (bset[None, :] << (8 * p))).ravel()
    av = np.repeat(ops_, ops_.size)
    bv = np.tile(ops_, ops_.size)
    nr = 1 << 12 if quick else 1 << 21
    av = np.concatenate([av, rng.integers(0, 1 << 32, size=nr).astype(np.uint32)])
    bv = np.concatenate([bv, rng.integers(0, 1 << 32, size=nr).astype(np.uint32)])
    if not quick:
        hi_sweep = np.arange(1 << 16, dtype=np.uint32) << 16
        partners = np.array([0x00000000, 0x000000FF, 0x0000FFFF, 0x00FF00FF,
                             0xFF000000, 0xFFFFFFFF, 0x80000000, 0x7FFFFFFF],
                            dtype=np.uint32)
        av = np.concatenate([av, np.repeat(hi_sweep, 8)])
        bv = np.concatenate([bv, np.tile(partners, hi_sweep.size)])
    ref = (av.astype(np.uint64) * bv.astype(np.uint64)) & np.uint64(0xFFFFFFFF)
    ah, al = u32_to_halves(av)
    bh, bl = u32_to_halves(bv)
    gh, gl = sch_limb_mul(ah, al, bh, bl)
    got = ((gh.astype(np.uint64) << np.uint64(16)) | gl.astype(np.uint64))
    checks += av.size
    bad = np.nonzero(got != ref)[0]
    if bad.size:
        i = int(bad[0])
        fails.append(f"L9c schematic mul a={int(av[i]):#x} b={int(bv[i]):#x} -> "
                     f"{int(got[i]):#x} != {int(ref[i]):#x}")
    tgot = _run_mul_halves(ah, al, bh, bl)
    checks += av.size
    bad = np.nonzero(tgot != ref)[0]
    if bad.size:
        i = int(bad[0])
        fails.append(f"L9c runtime mul a={int(av[i]):#x} b={int(bv[i]):#x} -> "
                     f"{int(tgot[i]):#x} != {int(ref[i]):#x}")
    _record("L9_mul",
            "byte gate: ALL 65536 byte pairs (real torch); silu axioms on the "
            "finite arg domain; carry: all reachable column values; schoolbook: "
            "byte-boundary^4x4 structured + random + hi-sweep battery",
            "schematic + runtime torch; forall 2^64 pairs by composition "
            "(byte products exhausted, column sums < 2^24 exact by L0)",
            checks, fails, extra={"col_peak": int(col_max),
                                  "col_peak_fp32_ceiling": 1 << 24})


# =========================================================================== #
# L10 — DIV/MOD: primitives + composed restoring division
# =========================================================================== #
def lemma_L10(quick: bool) -> None:
    fails: List[str] = []
    checks = 0
    lo_v = np.arange(1 << 16, dtype=np.float32)
    lo_i = np.arange(1 << 16, dtype=np.int64)
    # (a) shl1_or_bit: lo-plane (lo x bit), full
    for bit in (0.0, 1.0):
        lo2 = (lo_v * np.float32(2.0) + np.float32(bit)).astype(np.float32)
        carry = np.floor(lo2 / F32(H)).astype(np.float32)
        lo_new = (lo2 - carry * F32(H)).astype(np.float32)
        ref_sum = lo_i * 2 + int(bit)
        checks += lo_v.size * 2
        if np.any(carry.astype(np.int64) != ref_sum // 65536) or \
                np.any(lo_new.astype(np.int64) != ref_sum % 65536):
            fails.append(f"L10a shl1 lo-plane bit={bit}")
    # (a') hi-plane (hi x carry), full
    for c in (0.0, 1.0):
        hi2 = (lo_v * np.float32(2.0) + np.float32(c)).astype(np.float32)
        hi_new = (hi2 - np.floor(hi2 / F32(H)) * F32(H)).astype(np.float32)
        ref = (lo_i * 2 + int(c)) % 65536
        checks += lo_v.size
        if np.any(hi_new.astype(np.int64) != ref):
            fails.append(f"L10a shl1 hi-plane c={c}")
    # runtime torch cross-check
    rng = np.random.default_rng(19)
    n = 1 << 12
    hh = rng.integers(0, 1 << 16, size=n).astype(np.float32)
    ll = rng.integers(0, 1 << 16, size=n).astype(np.float32)
    bb = rng.integers(0, 2, size=n).astype(np.float32)
    sh_, sl_ = sch_shl1(hh, ll, bb)
    from examples.clever_fp32_fullops import _shl1_or_bit_halves
    th, tl = _shl1_or_bit_halves(torch.from_numpy(hh.copy()),
                                 torch.from_numpy(ll.copy()),
                                 torch.from_numpy(bb.copy()))
    checks += n * 2
    if not (np.array_equal(th.numpy(), sh_) and np.array_equal(tl.numpy(), sl_)):
        fails.append("L10a runtime shl1 != schematic")
    # (b) bit extract: all x in [0,2^16) x k in [0,16)
    for k in range(0, 16, 2 if quick else 1):
        f = np.floor(lo_v / np.float32(float(1 << k))).astype(np.float32)
        bit = (f - np.float32(2.0) * np.floor(f / np.float32(2.0))).astype(np.float32)
        ref = (lo_i >> k) & 1
        checks += lo_v.size
        if np.any(bit.astype(np.int64) != ref):
            fails.append(f"L10b bit extract k={k}")
    # (c) composed divmod: boundary^2 + random + every-divisor sweep
    edge = np.array([0, 1, 2, 3, 0xFF, 0x100, 0xFFFF, 0x10000, 0x10001,
                     0x7FFFFFFF, 0x7FFFFFFE, 0x80000000, 0x80000001,
                     0xFFFFFFFE, 0xFFFFFFFF, 0xFFFF0000, 0x0000FFFF],
                    dtype=np.uint32)
    nr = 1 << 12 if quick else 1 << 21
    rng = np.random.default_rng(23)
    av = np.concatenate([np.repeat(edge, edge.size),
                         rng.integers(0, 1 << 32, size=nr).astype(np.uint32)])
    bv = np.concatenate([np.tile(edge, edge.size),
                         rng.integers(0, 1 << 32, size=nr).astype(np.uint32)])
    if not quick:
        sweep = np.arange(1 << 16, dtype=np.uint32)
        part = edge[:4]
        av = np.concatenate([av, np.repeat(sweep, 4)])
        bv = np.concatenate([bv, np.tile(part, sweep.size)])
        av = np.concatenate([av, np.tile(part, sweep.size)])
        bv = np.concatenate([bv, np.repeat(sweep, 4)])
    ah, al = u32_to_halves(av)
    bh, bl = u32_to_halves(bv)
    peak = None
    try:
        qh, ql, rh, rl, peak = sch_divmod(ah, al, bh, bl, assert_invariant=True)
    except AssertionError as ex:
        fails.append(f"L10c invariant: {ex}")
        qh, ql, rh, rl, _ = sch_divmod(ah, al, bh, bl)
    q = ((qh.astype(np.uint64) << np.uint64(16)) | ql.astype(np.uint64))
    r = ((rh.astype(np.uint64) << np.uint64(16)) | rl.astype(np.uint64))
    dv = np.maximum(bv, np.uint32(1)).astype(np.uint64)
    dq = np.where(bv == 0, np.uint64(0), av.astype(np.uint64) // dv)
    dr = np.where(bv == 0, np.uint64(0), av.astype(np.uint64) % dv)
    checks += av.size * 2
    bad = np.nonzero((q != dq) | (r != dr))[0]
    if bad.size:
        i = int(bad[0])
        fails.append(f"L10c schematic divmod a={int(av[i]):#x} d={int(bv[i]):#x} "
                     f"-> q={int(q[i])} (ref {int(dq[i])}) r={int(r[i])} "
                     f"(ref {int(dr[i])})")
    tq, tr = _run_divmod(ah, al, bh, bl)
    checks += av.size * 2
    bad = np.nonzero((tq != dq) | (tr != dr))[0]
    if bad.size:
        i = int(bad[0])
        fails.append(f"L10c runtime divmod a={int(av[i]):#x} d={int(bv[i]):#x} "
                     f"-> q={int(tq[i])} (ref {int(dq[i])}) r={int(tr[i])} "
                     f"(ref {int(dr[i])})")
    _record("L10_divmod",
            "primitives full-plane (shl1 lo/hi, bit extract); composed "
            "restoring division on boundary^2 + random + every-divisor<2^16 "
            "sweeps; integer-range invariant asserted per schematic iteration",
            "schematic + runtime torch; forall 2^64 pairs by the invariant "
            "(every intermediate an integer < 2^17) + restoring-division "
            "induction", checks, fails,
            extra={"schematic_peak_abs": peak})


# =========================================================================== #
# L11 — SHL / SHR composed vs the arithmetic-shift reference
# =========================================================================== #
def lemma_L11(quick: bool) -> None:
    fails: List[str] = []
    checks = 0
    rng = np.random.default_rng(29)
    vedge = np.array([0, 1, 2, 0xFF, 0x100, 0xFFFF, 0x10000, 0x7FFFFFFF,
                      0x7FFFFFFE, 0x80000000, 0x80000001, 0xFFFFFFFE,
                      0xFFFFFFFF, 0xAAAAAAAA, 0x55555555, 0xC0000000],
                     dtype=np.uint32)
    ns = np.arange(0, 64, dtype=np.int64)
    nrand = 0 if quick else (1 << 13)
    vv = np.concatenate([np.repeat(vedge, ns.size),
                         rng.integers(0, 1 << 32, size=nrand).astype(np.uint32)])
    nn = np.concatenate([np.tile(ns, vedge.size),
                         rng.integers(0, 64, size=nrand).astype(np.int64)])
    s32v = np.where(vv >= np.uint32(1 << 31), vv.astype(np.int64) - (1 << 32),
                    vv.astype(np.int64))
    pow2_64 = np.array([2.0 ** k for k in range(64)], dtype=np.float64)  # exact
    d = pow2_64[nn]
    # s32v / 2^n is a dyadic rational with <= 31 significand bits -> the
    # float64 quotient is EXACT; floor and mod are then exact.
    ideal_shr = (np.floor(s32v.astype(np.float64) / d).astype(np.int64)) % (1 << 32)
    pow2_u = pow2_64.astype(np.uint64)   # 2^63 exact via float64
    ideal_shl = np.where(nn >= 32, np.uint64(0),
                         (vv.astype(np.uint64) * pow2_u[nn])) & np.uint64(0xFFFFFFFF)
    # CORRECTNESS domain: ALL n in [0,64) — since the G1 fix (2026-11-13) the
    # former gap (v < 0, n in [32,64)) returns the c4/gcc SIGN FILL
    # (0xFFFFFFFF), not 0.  The former-gap pairs are censused separately and
    # MUST match the ideal — the check was never weakened, the domain grew.
    gap_mask = (nn >= 32) & (s32v < 0)          # the former G1 gap pairs
    claimed = np.ones_like(nn, dtype=bool)      # correctness now claimed everywhere
    ah, al = u32_to_halves(vv)
    gh, gl = sch_shr(ah, al, nn.astype(np.float32))
    got = (halves_to_u64(gh, gl)) % (1 << 32)
    checks += vv.size
    bad = np.nonzero((got != ideal_shr) & claimed)[0]
    if bad.size:
        i = int(bad[0])
        fails.append(f"L11 schematic shr v={int(vv[i]):#x} n={int(nn[i])} -> "
                     f"{int(got[i]):#x} != {int(ideal_shr[i]):#x}")
    tvals = _run_shr(ah, al, nn.astype(np.float32))
    checks += vv.size
    if np.any(tvals != got):
        fails.append("L11 runtime shr != schematic (an EXACTNESS failure)")
    bad = np.nonzero((tvals != ideal_shr) & claimed)[0]
    if bad.size:
        i = int(bad[0])
        fails.append(f"L11 runtime shr v={int(vv[i]):#x} n={int(nn[i])} -> "
                     f"{int(tvals[i]):#x} != {int(ideal_shr[i]):#x}")
    gap_sign_fill_ok = (bool(np.all(got[gap_mask] == ideal_shr[gap_mask]))
                        and bool(np.all(tvals[gap_mask] == ideal_shr[gap_mask]))
                        ) if gap_mask.any() else True
    ph, pl = sch_pow2(nn.astype(np.float32))
    shh, shl_ = sch_limb_mul(ah, al, ph, pl)
    sg = ((shh.astype(np.uint64) << np.uint64(16)) | shl_.astype(np.uint64))
    checks += vv.size
    bad = np.nonzero(sg != ideal_shl)[0]
    if bad.size:
        i = int(bad[0])
        fails.append(f"L11 schematic shl v={int(vv[i]):#x} n={int(nn[i])} -> "
                     f"{int(sg[i]):#x} != {int(ideal_shl[i]):#x}")
    _record("L11_shifts",
            "all n in [0,64) x 16 boundary values (+random).  EXACTNESS "
            "(schematic == runtime, no rounding): all pairs.  CORRECTNESS vs "
            "the ideal floor(v_signed/2^n) / (v*2^n)&mask: ALL n in [0,64) "
            "(since the G1 fix the former gap (v < 0, n >= 32) returns the "
            "c4/gcc sign-fill 0xFFFFFFFF, not 0; censused, never weakened)",
            "schematic + runtime torch", checks, fails,
            extra={"former_gap_pairs_in_battery": int(gap_mask.sum()),
                   "former_gap_sign_fill_matches_ideal": gap_sign_fill_ok})


# =========================================================================== #
# L12 — LC sign-extend over all bytes x widths
# =========================================================================== #
def lemma_L12(quick: bool) -> None:
    fails: List[str] = []
    b = np.arange(256, dtype=np.int64)
    for m in (MASK8, 0xFFFF, MASK32):
        lc_b_lo = (b & 0xFF).astype(np.float32)
        lc_b_hi = np.zeros(256, dtype=np.float32)
        neg = lc_b_lo >= np.float32(128.0)
        nhi, nlo = sch_sub32(lc_b_hi, lc_b_lo, np.float32(0.0), np.float32(256.0))
        hi = np.where(neg, nhi, lc_b_hi)
        lo = np.where(neg, nlo, lc_b_lo)
        gh, gl = sch_mask(hi, lo, m)
        ref = np.where(b >= 128, (b - 256) % (1 << 32), b) & m
        got = halves_to_u64(gh, gl)
        checks = 256
        if np.any(got != ref):
            i = int(np.nonzero(got != ref)[0][0])
            fails.append(f"L12 LC b={b[i]} m={m:#x} -> {int(got[i])} != {int(ref[i])}")
    _record("L12_lc", "exhaustive all 256 bytes x widths {8,16,32}", "schematic",
            checks, fails)


# =========================================================================== #
# runtime-method runners (chunked through the VM's own torch methods)
# =========================================================================== #
class _VMShim:
    """Binds the VM's instance methods (they only use self.device)."""
    device = torch.device("cpu")

    _mul_halves = RT.Fp32LimbFullISAVM._mul_halves
    _divmod_halves = RT.Fp32LimbFullISAVM._divmod_halves
    _shr_halves = RT.Fp32LimbFullISAVM._shr_halves
    _byte_limbs_of_halves = staticmethod(RT.Fp32LimbFullISAVM._byte_limbs_of_halves)
    _pow2_halves = staticmethod(RT.Fp32LimbFullISAVM._pow2_halves)


_SHIM = _VMShim()


def _run_mul_halves(ah, al, bh, bl) -> np.ndarray:
    outs = []
    step = 1 << 20
    for s, e in _chunks(np.asarray(ah).size, step):
        th, tl = RT.Fp32LimbFullISAVM._mul_halves(
            _SHIM, torch.from_numpy(np.ascontiguousarray(ah[s:e])),
            torch.from_numpy(np.ascontiguousarray(al[s:e])),
            torch.from_numpy(np.ascontiguousarray(bh[s:e])),
            torch.from_numpy(np.ascontiguousarray(bl[s:e])), MASK32)
        outs.append(((th.numpy().astype(np.uint64) << np.uint64(16))
                     | tl.numpy().astype(np.uint64)))
    return np.concatenate(outs)


def _run_divmod(ah, al, bh, bl) -> Tuple[np.ndarray, np.ndarray]:
    outs_q, outs_r = [], []
    step = 1 << 20
    for s, e in _chunks(np.asarray(ah).size, step):
        qh, ql, rh, rl = _SHIM._divmod_halves(
            torch.from_numpy(np.ascontiguousarray(ah[s:e])),
            torch.from_numpy(np.ascontiguousarray(al[s:e])),
            torch.from_numpy(np.ascontiguousarray(bh[s:e])),
            torch.from_numpy(np.ascontiguousarray(bl[s:e])), MASK32)
        outs_q.append(((qh.numpy().astype(np.uint64) << np.uint64(16))
                       | ql.numpy().astype(np.uint64)))
        outs_r.append(((rh.numpy().astype(np.uint64) << np.uint64(16))
                       | rl.numpy().astype(np.uint64)))
    return np.concatenate(outs_q), np.concatenate(outs_r)


def _run_shr(ah, al, n) -> np.ndarray:
    outs = []
    step = 1 << 20
    for s, e in _chunks(np.asarray(ah).size, step):
        th, tl = _SHIM._shr_halves(
            torch.from_numpy(np.ascontiguousarray(ah[s:e])),
            torch.from_numpy(np.ascontiguousarray(al[s:e])),
            torch.from_numpy(np.ascontiguousarray(n[s:e])), MASK32)
        outs.append(halves_to_u64(th.numpy(), tl.numpy()))
    return np.concatenate(outs)


# =========================================================================== #
# L13 — framing ops via the runtime's own candidate table
# =========================================================================== #
def lemma_L13(quick: bool, limb_vm) -> None:
    fails: List[str] = []
    checks = 0
    rng = np.random.default_rng(31)
    edge = [0, 1, 4, 0xFF, 0x100, 0xFFFF, 0x10000, 0x2FF00, 0x30800,
            0x7FFFFFFF, 0x80000000, 0xFFFFFFFC, 0xFFFFFFFF]
    imm_edge = [0, 1, 2, 3, 0xFF, 0x100, 0xFFFF, 0x10000, 0x7FFFFFFF,
                0x80000000, 0xFFFFFFFF]
    n_states = 48 if quick else 768
    for _ in range(n_states):
        pc = int(rng.choice(edge))
        sp = int(rng.choice(edge))
        bp = int(rng.choice(edge))
        ax = int(rng.choice(edge))
        imm = int(rng.choice(imm_edge))
        memv = {}
        for addr in (sp & MASK32, ax & MASK32, bp & MASK32, (bp + 4) & MASK32):
            memv[addr] = int(rng.integers(0, 1 << 32)) & MASK32
        limb_vm.mem = RT.HalfLimbCAMMemory(1, limb_vm.device)
        for a, v in memv.items():
            ah, al = RT._split32(a, 1, limb_vm.device)
            vh, vl = RT._split32(v, 1, limb_vm.device)
            limb_vm.mem.write(ah, al, vh, vl, torch.ones(1))
        limb_vm.PChi, limb_vm.PClo = RT._split32(pc, 1, limb_vm.device)
        limb_vm.SPhi, limb_vm.SPlo = RT._split32(sp, 1, limb_vm.device)
        limb_vm.BPhi, limb_vm.BPlo = RT._split32(bp, 1, limb_vm.device)
        limb_vm.AXhi, limb_vm.AXlo = RT._split32(ax, 1, limb_vm.device)
        C = limb_vm._candidates(*RT._split32(imm, 1, limb_vm.device))

        def h2i(name, k):
            return (int(C[k][name + "_hi"][0]) << 16) | int(C[k][name + "_lo"][0])

        m = MASK32
        pcn = (pc + 1) & MASK32          # every non-jump candidate advances PC+1
        stk = memv[sp & MASK32]
        v = stk & m
        axm = ax & m
        li_b = memv[ax & MASK32] & 0xFF
        lc_val = ((li_b - 256) % (1 << 32) if li_b >= 128 else li_b) & m
        exp = {
            isa.IMM: (pcn, sp, bp, imm & m),
            isa.LEA: (pcn, sp, bp, (bp + 4 * imm) & m),
            isa.PSH: (pcn, (sp - 4) & MASK32, bp, axm),
            isa.LI: (pcn, sp, bp, memv[ax & MASK32] & m),
            isa.LC: (pcn, sp, bp, lc_val),
            isa.SI: (pcn, (sp + 4) & MASK32, bp, axm),
            isa.SC: (pcn, (sp + 4) & MASK32, bp, axm),
            isa.ADD: (pcn, (sp + 4) & MASK32, bp, (v + axm) & m),
            isa.SUB: (pcn, (sp + 4) & MASK32, bp, (v - axm) & m),
            isa.JMP: (imm & MASK32, sp, bp, axm),
            isa.JSR: (imm & MASK32, (sp - 4) & MASK32, bp, axm),
            isa.ENT: (pcn, ((sp - 4 - 4 * imm) & MASK32), (sp - 4) & MASK32, axm),
            isa.ADJ: (pcn, (sp + 4 * imm) & MASK32, bp, axm),
            isa.LEV: (memv[(bp + 4) & MASK32] & m, (bp + 8) & MASK32,
                      memv[bp & MASK32] & m, axm),
        }
        for op, (epc, esp, ebp, eax) in exp.items():
            got = (h2i("pc", op) & MASK32, h2i("sp", op) & MASK32,
                   h2i("bp", op) & MASK32, h2i("ax", op) & MASK32)
            ref = (epc & MASK32, esp & MASK32, ebp & MASK32, eax & MASK32)
            checks += 4
            if got != ref:
                fails.append(
                    f"L13 op={isa.NAMES[op]} state(pc={pc:#x},sp={sp:#x},"
                    f"bp={bp:#x},ax={ax:#x},imm={imm:#x}): got "
                    f"{tuple(hex(x) for x in got)} != ref "
                    f"{tuple(hex(x) for x in ref)}")
        z = (ax & m) == 0
        for op, take in ((isa.BZ, z), (isa.BNZ, not z)):
            want = (imm & MASK32) if take else ((pc + 1) & MASK32)
            got = h2i("pc", op) & MASK32
            checks += 1
            if got != want:
                fails.append(f"L13 {isa.NAMES[op]} pc mux wrong at ax={ax:#x}")
        wexp = {
            isa.PSH: ((sp - 4) & MASK32, axm),
            isa.JSR: ((sp - 4) & MASK32, (pc + 1) & m),
            isa.ENT: ((sp - 4) & MASK32, bp & m),
            isa.SI: (stk & MASK32, axm),          # SI stores a WORD at 32-bit
            isa.SC: (stk & MASK32, axm & 0xFF),   # SC stores a BYTE
        }
        for op, (wa, wv_) in wexp.items():
            checks += 2
            if (h2i("wa", op) & MASK32, h2i("wv", op) & MASK32) != (wa, wv_ & MASK32):
                fails.append(f"L13 {isa.NAMES[op]} write channel wrong")
    _record("L13_framing",
            "runtime candidate table over adversarial register states (all "
            "wrap corners), every channel vs python-int reference",
            "runtime torch", checks, fails)


# =========================================================================== #
# L14 — the half-limb CAM: .round() identity + write/read round-trip +
#       latest-write-wins over adversarial sequences
# =========================================================================== #
def lemma_L14(quick: bool) -> None:
    fails: List[str] = []
    checks = 0
    # (a) torch.round is the identity on every representable integer < 2^17
    xs = torch.arange(-(1 << 17), (1 << 17) + 1, dtype=torch.float32)
    checks += xs.numel()
    if not bool((torch.round(xs) == xs).all()):
        fails.append("L14a torch.round not identity on ints < 2^17")
    # (b) CAM write/read round-trip + latest-write-wins + ZFOD-0
    rng = np.random.default_rng(37)
    mem = RT.HalfLimbCAMMemory(1, torch.device("cpu"))
    truth: Dict[int, int] = {}
    n_ops = 512 if quick else 8192
    for it in range(n_ops):
        a = int(rng.integers(0, 64)) * 4          # a small address working set
        v = int(rng.integers(0, 1 << 32)) & MASK32
        ah, al = RT._split32(a, 1, torch.device("cpu"))
        vh, vl = RT._split32(v, 1, torch.device("cpu"))
        mem.write(ah, al, vh, vl, torch.ones(1))
        truth[a] = v
        checks += 1
        if it % 7 == 0:                            # interleaved reads
            q = int(rng.integers(0, 64)) * 4
            qh, ql = RT._split32(q, 1, torch.device("cpu"))
            oh, ol = mem.read(qh, ql)
            got = RT._join32_int(oh, ol) & MASK32
            want = truth.get(q, 0)                 # ZFOD: never-written -> 0
            checks += 1
            if got != want:
                fails.append(f"L14b CAM read addr={q:#x} -> {got:#x} != {want:#x}")
                break
    # final full sweep of the working set
    for a in sorted(truth):
        qh, ql = RT._split32(a, 1, torch.device("cpu"))
        oh, ol = mem.read(qh, ql)
        checks += 1
        if (RT._join32_int(oh, ol) & MASK32) != truth[a]:
            fails.append(f"L14b CAM final addr={a:#x} wrong")
            break
    _record("L14_cam",
            "torch.round identity on all ints < 2^17; adversarial write/read "
            "sequence (latest-write-wins + ZFOD-0) vs a python dict oracle",
            "runtime torch", checks, fails)


# =========================================================================== #
# W — divergence witnesses limb vs fp64 machine (executed, verbatim)
# =========================================================================== #
def _s32(x: int) -> int:
    return x - (1 << 32) if x >= (1 << 31) else x


def lemma_W(limb_vm) -> None:
    fp64 = FullISACleverVM(_limb_vm_code(), B=1, device="cpu", mask=MASK32,
                           neural_stdin=False)

    def limb_ax(v32, ax32, op):
        limb_vm.AXhi, limb_vm.AXlo = RT._split32(ax32, 1, limb_vm.device)
        sp = RT._join32_int(limb_vm.SPhi, limb_vm.SPlo)
        ah, al = RT._split32(sp, 1, limb_vm.device)
        vh, vl = RT._split32(v32, 1, limb_vm.device)
        limb_vm.mem.write(ah, al, vh, vl, torch.ones(1))
        C = limb_vm._candidates(*RT._split32(0, 1, limb_vm.device))
        return (int(C[op]["ax_hi"][0]) << 16) | int(C[op]["ax_lo"][0])

    def fp64_ax(v32, ax32, op):
        fp64.AX = torch.tensor([float(ax32)], dtype=fp64.dtype)
        sp = int(fp64.SP[0])
        fp64.mem.write(torch.tensor([float(sp)], dtype=fp64.dtype),
                       torch.tensor([float(v32)], dtype=fp64.dtype),
                       torch.ones(1, dtype=fp64.dtype))
        op_f, imm_f = fp64.code.fetch(fp64.PC)[:2]
        nPC, nSP, nBP, nAX, wA, wV, wAct = fp64._step_candidates(op_f, imm_f)
        return int(round(float(nAX[op][0].item()))) & MASK32

    # c4_ref = genuine c4/gcc semantics (signed int compare; arithmetic shift
    # with sign-fill for n >= 32; count taken as-is)
    def c4_ref(op, v, ax):
        if op == isa.GE:
            return int(_s32(v) >= _s32(ax))
        if op == isa.LT:
            return int(_s32(v) < _s32(ax))
        if op == isa.SHR:
            return (_s32(v) >> (ax if ax < 64 else 63)) & MASK32
        if op == isa.SHL:
            return (v << (ax if ax < 32 else 31)) & MASK32 if ax < 32 else 0
        if op == isa.MUL:
            return (v * ax) & MASK32
        if op == isa.ADD:
            return (v + ax) & MASK32
        if op == isa.DIV:
            return (v // ax) & MASK32 if ax else 0
        raise ValueError(op)

    cases = [
        ("GE v=0x80000000 ax=1 (sign-cross)", isa.GE, 0x80000000, 1),
        ("GE v=1 ax=0x80000000 (sign-cross)", isa.GE, 1, 0x80000000),
        ("LT v=0xFFFFFFFF ax=0 (sign-cross)", isa.LT, 0xFFFFFFFF, 0),
        ("SHR v=0x80000000 n=40 (neg, n>=32)", isa.SHR, 0x80000000, 40),
        ("SHR v=0xFFFFFFFF n=32 (neg, n>=32)", isa.SHR, 0xFFFFFFFF, 32),
        ("SHR v=0x80000000 n=0x10000 (count>=2^16)", isa.SHR, 0x80000000, 0x10000),
        ("SHR v=0x7FFFFFFF n=0x10000 (count>=2^16)", isa.SHR, 0x7FFFFFFF, 0x10000),
        ("SHL v=0x12345678 n=0x10000 (count>=2^16)", isa.SHL, 0x12345678, 0x10000),
        ("MUL v=0xFFFFFFFF ax=0xFFFFFFFF (wide)", isa.MUL, 0xFFFFFFFF, 0xFFFFFFFF),
        ("SHR v=0x80000000 n=4 (agree)", isa.SHR, 0x80000000, 4),
        ("ADD v=0xFFFFFFFF ax=2 (agree)", isa.ADD, 0xFFFFFFFF, 2),
        ("DIV v=0xFFFFFFFF ax=0x10001 (agree)", isa.DIV, 0xFFFFFFFF, 0x10001),
    ]
    rows = []
    n_div = 0
    for name, op, v, ax in cases:
        l = limb_ax(v, ax, op)
        f = fp64_ax(v, ax, op)
        c4 = c4_ref(op, v, ax)
        div = (l != f) or (l != c4)
        n_div += int(div)
        rows.append({"case": name, "limb": hex(l), "fp64_whole": hex(f),
                     "c4_ref": hex(c4), "limb_matches_c4": l == c4,
                     "fp64_matches_c4": f == c4, "machines_diverge": l != f})
        _log(f"W  {name:42s} limb={l:#010x} fp64={f:#010x} c4={c4:#010x}"
             f"{'  <== DIVERGENCE' if div else ''}")
    _RESULTS["W_witnesses"] = {
        "method": "executed witnesses on both machines + c4/gcc reference",
        "rows": rows, "n_divergent": n_div, "ok": True,
        "note": "witnesses are OUTSIDE the 506-step battery's coverage; see "
                "docs/INTERP_FP32LIMB_PROOF.md gaps"}


def _limb_vm_code():
    class I:
        pass
    i = I()
    i.op = isa.HALT
    i.imm = 0
    return [i]


def make_limb_vm():
    return RT.Fp32LimbFullISAVM(_limb_vm_code(), B=1, device="cpu",
                                mask=MASK32, neural_stdin=False)


# =========================================================================== #
# main
# =========================================================================== #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="shrink the composed batteries (smoke run)")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    quick = args.quick

    _log("building the runtime VM (tiny program, CPU, fp32-limb)")
    limb_vm = make_limb_vm()
    cell = BitSerialBitwise(32, torch.float32)

    lemma_L0(quick)
    lemma_L1(quick)
    lemma_L2(quick)
    lemma_L3(quick)
    lemma_L4(quick)
    lemma_L5(quick)
    lemma_L6(quick)
    lemma_L7(quick, cell)
    lemma_L8(quick)
    lemma_L9(quick)
    lemma_L10(quick)
    lemma_L11(quick)
    lemma_L12(quick)
    lemma_L13(quick, limb_vm)
    lemma_L14(quick)
    lemma_W(limb_vm)

    ok = all(v.get("ok", True) for v in _RESULTS.values())
    print("\n" + "=" * 100)
    print("VERDICT (per-lemma): " + ("ALL PASS" if ok else "FAILURES PRESENT"))
    for k, v in _RESULTS.items():
        if "rows" in v:
            print(f"  {k:14s} {v['n_divergent']} divergent-of-"
                  f"{len(v['rows'])} witnessed cases")
            continue
        print(f"  {k:14s} {'PASS' if v['ok'] else 'FAIL':4s}  "
              f"{v['checks']:>14,} checks  {v['method'][:70]}")
    print("=" * 100)
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump({"ok": ok, "results": _RESULTS,
                       "env": {"torch": torch.__version__,
                               "numpy": np.__version__,
                               "quick": quick}}, f, indent=2, default=str)
        _log(f"wrote {args.json}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
