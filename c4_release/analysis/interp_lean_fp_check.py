#!/usr/bin/env python3
"""interp_lean_fp_check.py — numerical companion to analysis/interp_lean_fp.lean.

The Lean file proves its theorems about a MODEL of IEEE-754 binary64
(nonneg magnitudes as Nats at scale 2^-1074, RNE via `rneRat`/`flRat`).
What Lean cannot certify is that the model's DEFINITIONS agree with the
hardware's rounding.  This script re-implements the model bit-for-bit in
Python integers and checks it against numpy float64 (the same CPU RNE
semantics every committed run uses):

  F1  lane quotients: model laneQ(den, c) == exact dyadic of np.float64(c)/den
      for den in {255, 15}, all c — and the round-trip fl(den*q) == c.
  F2  the kernel-decided hypothesis `NearFp` of the Lean lane theorems
      holds for every lane, and the quarter-ulp-only form does NOT (which
      is why the Lean hypothesis is the half/quarter disjunction).
  F3  magic floor: model == numpy ((x-0.5)+2^52)-2^52 == np.rint(x-0.5) on a
      battery incl. every tie (integer x) and binade edges.
  F4  generic model fidelity: fl of +, -, *, / on random normal AND
      subnormal operands (incl. constructed exact ties) == numpy.

Pure CPU, numpy only.  Writes analysis/interp_sae/results/interp_lean_fp_check.json.
"""
from __future__ import annotations

import json
import os
import random
import time
from fractions import Fraction

import numpy as np

SCALE = 1074                 # Nat n denotes n * 2^-1074
ONE = 1 << SCALE
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "interp_sae", "results")


# ---------------------------------------------------------------- the model
def rne_rat(N: int, D: int) -> int:
    q, r = divmod(N, D)
    if 2 * r < D:
        return q
    if D < 2 * r:
        return q + 1
    return q if q % 2 == 0 else q + 1


def log2(n: int) -> int:
    return n.bit_length() - 1 if n > 0 else 0


def grid_exp(v: int) -> int:
    return max(log2(v) - 52, 0)          # Nat truncating subtraction


def ulp_of(v: int) -> int:
    return 1 << grid_exp(v)


def fl_rat(N: int, D: int) -> int:
    u = ulp_of(N // D)
    return rne_rat(N, D * u) * u


def fl(n: int) -> int:
    return fl_rat(n, 1)


def is_fp(n: int) -> bool:
    return n % ulp_of(n) == 0


def rti(y: int) -> int:
    return rne_rat(y, ONE) * ONE


def near_fp(v: int, r: int) -> bool:
    """The Lean `NearFp v r`: same-binade half-ulp, or any-side quarter-ulp."""
    L = log2(r)
    same = (1 << L) <= v and 2 * r < 2 * v + (1 << (L - 52)) and 2 * v < 2 * r + (1 << (L - 52))
    quarter = r < v + (1 << (L - 54)) and v < r + (1 << (L - 54))
    return same or quarter


def quarter_only(v: int, r: int) -> bool:
    L = log2(r)
    return r < v + (1 << (L - 54)) and v < r + (1 << (L - 54))


# ------------------------------------------------------ float64 <-> model
def to_scaled(x) -> int:
    """exact magnitude of a finite float64 at scale 2^-1074 (always an int)."""
    fr = Fraction(float(abs(x))) * (1 << SCALE)
    assert fr.denominator == 1, x
    return int(fr)


def from_scaled(n: int) -> np.float64:
    # exact when n is representable (checked by the caller)
    return np.float64(Fraction(n, 1 << SCALE))


def f64(x) -> np.float64:
    return np.float64(x)


# ------------------------------------------------------------------ checks
def f1_f2_lanes(out):
    worst = {}
    quarter_fail = {}
    for den in (255, 15):
        n_ok = 0
        qf_list = []
        for c in range(den + 1):
            q_np = f64(c) / f64(den)
            q_model = fl_rat(c * ONE, den)
            assert to_scaled(q_np) == q_model, (den, c, "quotient model != numpy")
            p_np = q_np * f64(den)
            p_model = fl(den * q_model)
            assert to_scaled(p_np) == p_model, (den, c, "product model != numpy")
            assert p_model == c * ONE, (den, c, "round-trip fails in model")
            assert p_np == f64(c), (den, c, "round-trip fails in numpy")
            if c >= 1:
                r = c * ONE
                v = den * q_model
                assert near_fp(v, r), (den, c, "NearFp hypothesis FALSE")
                if not quarter_only(v, r):
                    qf_list.append(c)
                # error relative to half-ulp of c (1.0 = the generic bound would be tight)
                err = abs(v - r)
                half_ulp = 1 << (log2(r) - 53)
                worst[(den, c)] = err / half_ulp
            n_ok += 1
        quarter_fail[den] = qf_list
        out[f"lanes_den{den}"] = {
            "n_cases": n_ok,
            "max_err_over_half_ulp": max(worst[(den, c)] for c in range(1, den + 1)),
            "lanes_where_quarter_ulp_form_fails": qf_list,
            "n_lanes_below_their_power_of_two": sum(
                1 for c in range(1, den + 1) if den * fl_rat(c * ONE, den) < (1 << log2(c * ONE))),
        }
        print(f"[F1/F2] den={den}: {n_ok} lanes model==numpy, round-trip exact; "
              f"NearFp holds on all; max |den*q-c|/(ulp/2) = "
              f"{out[f'lanes_den{den}']['max_err_over_half_ulp']:.4f}; "
              f"quarter-ulp-only form fails on {len(qf_list)} lanes {qf_list[:12]}{'...' if len(qf_list) > 12 else ''}")


def f3_magic_floor(out):
    rng = random.Random(555)
    xs = []
    for k in range(0, 51):
        for d in (0, 1, 2, 3):
            xs.append(float(2 ** k + d))              # integers (ties for x-0.5)
            xs.append(float(2 ** k) + 0.5 + d)         # half-integers
            xs.append(np.nextafter(f64(2 ** k), f64(0)))  # just below a binade edge
            xs.append(np.nextafter(f64(2 ** k), f64(np.inf)))
    for _ in range(20000):
        e = rng.randint(0, 50)
        xs.append(rng.uniform(2.0 ** e, 2.0 ** (e + 1)))
        xs.append(float(rng.randint(1, 2 ** 51 - 1)))          # integer ties
        xs.append(rng.randint(1, 2 ** 51 - 1) + 0.5)
        xs.append(rng.randint(1, 2 ** 51 - 1) + 0.25)
    n = 0
    n_tie = 0
    for x in xs:
        x = f64(x)
        if not (1.0 <= x < 2.0 ** 51):
            continue
        xs_ = to_scaled(x)
        assert is_fp(xs_)
        y_np = x - f64(0.5)
        y = fl(xs_ - (ONE >> 1))
        assert to_scaled(y_np) == y
        assert y == xs_ - (ONE >> 1), "x-0.5 not exact"
        s_np = y_np + f64(2.0 ** 52)
        t_np = s_np - f64(2.0 ** 52)
        s = fl(y + (ONE << 52))
        t = fl(s - (ONE << 52))
        assert to_scaled(s_np) == s and to_scaled(t_np) == t, x
        assert t == rti(y), x
        assert to_scaled(np.rint(y_np)) == t, x
        if float(x).is_integer():
            n_tie += 1
        n += 1
    out["magic_floor"] = {"n_cases": n, "n_tie_cases": n_tie}
    print(f"[F3] magic floor: {n} cases ({n_tie} exact ties) model == numpy == np.rint")


def f4_generic(out):
    rng = random.Random(1074)
    n = {"add": 0, "sub": 0, "mul": 0, "div": 0, "tie": 0, "subnormal": 0}

    def rand_f64(lo_e, hi_e):
        e = rng.randint(lo_e, hi_e)
        m = rng.getrandbits(53)
        return np.ldexp(f64(m), e - 52) if m else f64(2.0) ** e

    def chk(a, b):
        A, B = to_scaled(a), to_scaled(b)
        s = a + b
        if np.isfinite(s):
            assert to_scaled(s) == fl(A + B), ("add", a, b); n["add"] += 1
        if a >= b:
            assert to_scaled(a - b) == fl(A - B), ("sub", a, b); n["sub"] += 1
        p = a * b
        if np.isfinite(p) and p != 0:
            assert to_scaled(p) == fl_rat(A * B, ONE), ("mul", a, b); n["mul"] += 1
        if b != 0:
            q = a / b
            if np.isfinite(q):
                assert to_scaled(q) == fl_rat(A * ONE, B), ("div", a, b); n["div"] += 1

    for _ in range(20000):
        chk(rand_f64(-20, 60), rand_f64(-20, 60))
    # exact ties for addition: a = 2^60 (ulp 2^8), b = 2^7 * odd  -> half-ulp tie
    for _ in range(2000):
        a = np.ldexp(f64(rng.getrandbits(53) | (1 << 52)), 60 - 52)   # ulp 2^8
        b = f64(2.0 ** 7) * (2 * rng.randint(0, 2 ** 20) + 1)       # odd multiple of half-ulp
        chk(a, b); n["tie"] += 1
    # subnormal range: fl grid must be 1 (2^-1074) below 2^-1022
    for _ in range(3000):
        a = np.ldexp(f64(rng.getrandbits(52) + 1), -1074)
        b = np.ldexp(f64(rng.getrandbits(52) + 1), -1074)
        chk(a, b); n["subnormal"] += 1
        c = np.ldexp(f64(rng.getrandbits(53) | (1 << 52)), -1074)   # lowest normal binade
        chk(c, a)
    out["generic_fidelity"] = n
    print(f"[F4] generic fidelity (model == numpy): {n}")


def main():
    t0 = time.time()
    out = {"model": "Nat at scale 2^-1074; rneRat/flRat/fl as in analysis/interp_lean_fp.lean",
           "numpy": np.__version__}
    f1_f2_lanes(out)
    f3_magic_floor(out)
    f4_generic(out)
    out["wall_s"] = round(time.time() - t0, 1)
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, "interp_lean_fp_check.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)
    print(f"[done] all model-vs-float64 checks passed, wall {out['wall_s']}s -> "
          f"interp_sae/results/interp_lean_fp_check.json")


if __name__ == "__main__":
    main()
