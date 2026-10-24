#!/usr/bin/env python3
"""batteries.py — the seeded BROAD batteries for the wave-1/2 verdict re-test.

Every generator is RNG-seeded (numpy default_rng); the seeds are part of the
result record.  Per the task spec: >=1000 uniform-random cases per family PLUS
targeted edge sets (boundary values 0/1/0xFFFF/0xFFFFFFFF, carry-triggering
pairs, overflow pairs, bit-imbalanced buffers, near-duplicate rows, ...).

Buffer families (bytes):
  uniform            iid U{0..255}
  wave1_buf          wave-1 t2's exact test buffer ((0x5A*(i+7)+0x33)&0xFF)
  bit_lane_under     one lane set in exactly 32/64 rows (0.5 < 0.515625 thresh)
  bit_lane_at_thresh one lane set in exactly 33/64 rows (== (N+2)/2N boundary)
  bit_lane_over      one lane set in exactly 34/64 rows (> threshold)
  all_zero           every byte 0x00
  all_ff             every byte 0xFF
  near_dup_2sym      bytes from a 2-symbol alphabet {0x41, 0x42}
  near_dup_4sym      bytes from a 4-symbol alphabet
  correlated_ident   byte == offset & 0xFF
  correlated_mult    byte == (offset * 7) & 0xFF
  anti_correlated    byte == (255 - offset) & 0xFF
"""
from __future__ import annotations

import numpy as np

# Fixed, reported RNG seeds (one per battery family group).
SEEDS = {
    "buf_uniform": 20261024,
    "buf_adversarial": 20261025,
    "buf_structured": 20261026,
    "ops_pairs": 20261027,
    "probing": 20261028,
    "grads": 20261029,
    "scale": 20261030,
    "cam": 20261031,
    "div": 20261101,
    "tiny": 20261102,
    "knockout": 20261103,
    "acdc": 20261104,
}

WAVE1_BUF = [(0x5A * (i + 7) + 0x33) & 0xFF for i in range(64)]   # t2_patching.BUF


# --------------------------------------------------------------------------- #
# byte-buffer families
# --------------------------------------------------------------------------- #
def _lane_target_buf(n: int, lane: int, n_set: int, seed: int) -> list:
    """buffer of n bytes where bit `lane` is set in exactly `n_set` rows and all
    other bits are uniform random."""
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, 256, n).astype(np.int64)
    rows &= ~(1 << lane)                       # clear the target lane
    idx = rng.choice(n, size=n_set, replace=False)
    rows[idx] |= (1 << lane)
    return [int(x) for x in rows]


def byte_buffers(family: str, n: int, size: int, seed: int) -> list:
    """`n` buffers of `size` bytes from `family`."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        if family == "uniform":
            out.append([int(x) for x in rng.integers(0, 256, size)])
        elif family == "wave1_buf":
            assert size == 64
            out.append(list(WAVE1_BUF))
        elif family == "bit_lane_under":
            out.append(_lane_target_buf(size, 3, size // 2, seed + 17 * i))
        elif family == "bit_lane_at_thresh":
            out.append(_lane_target_buf(size, 3, size // 2 + 1, seed + 17 * i))
        elif family == "bit_lane_over":
            out.append(_lane_target_buf(size, 3, size // 2 + 2, seed + 17 * i))
        elif family == "all_zero":
            out.append([0] * size)
        elif family == "all_ff":
            out.append([0xFF] * size)
        elif family == "near_dup_2sym":
            out.append([int(0x41 + x) for x in rng.integers(0, 2, size)])
        elif family == "near_dup_4sym":
            out.append([int(0x41 + x) for x in rng.integers(0, 4, size)])
        elif family == "correlated_ident":
            out.append([o & 0xFF for o in range(size)])
        elif family == "correlated_mult":
            out.append([(7 * o) & 0xFF for o in range(size)])
        elif family == "anti_correlated":
            out.append([(255 - o) & 0xFF for o in range(size)])
        else:
            raise ValueError(family)
    return out


def buf_lane_fractions(buf: list) -> list:
    n = len(buf)
    return [sum((b >> k) & 1 for b in buf) / n for k in range(8)]


# --------------------------------------------------------------------------- #
# 16/32-bit operand-pair families (numpy int64 arrays)
# --------------------------------------------------------------------------- #
BOUNDARY16 = [0, 1, 2, 3, 4, 8, 16, 32, 255, 256, 0x1000, 0x7FFF, 0x8000,
              0xFFFE, 0xFFFF]
BOUNDARY32 = [0, 1, 2, 0xFFFF, 0x10000, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFE,
              0xFFFFFFFF]


def operand_pairs(family: str, n: int, seed: int):
    """-> (a, b) int64 numpy arrays of length n (16-bit families unless named)."""
    rng = np.random.default_rng(seed)
    if family == "uniform16":
        a = rng.integers(0, 1 << 16, n)
        b = rng.integers(0, 1 << 16, n)
    elif family == "uniform32":
        a = rng.integers(0, 1 << 32, n)
        b = rng.integers(0, 1 << 32, n)
    elif family == "tiny16":                     # exhaustive 0..15 x 0..15
        a = np.arange(16).repeat(16)
        b = np.tile(np.arange(16), 16)
    elif family == "small64":                    # exhaustive 0..63 x 0..63
        a = np.arange(64).repeat(64)
        b = np.tile(np.arange(64), 64)
    elif family == "boundary16":
        a = np.array(BOUNDARY16).repeat(len(BOUNDARY16))
        b = np.tile(np.array(BOUNDARY16), len(BOUNDARY16))
    elif family == "boundary32":
        a = np.array(BOUNDARY32).repeat(len(BOUNDARY32))
        b = np.tile(np.array(BOUNDARY32), len(BOUNDARY32))
    elif family == "equal16":
        a = rng.integers(0, 1 << 16, n)
        b = a.copy()
    elif family == "b_zero16":
        a = rng.integers(0, 1 << 16, n)
        b = np.zeros(n, dtype=np.int64)
    elif family == "b_const16":
        a = rng.integers(0, 1 << 16, n)
        b = np.full(n, 0x1234, dtype=np.int64)
    elif family == "zipf16":
        # Zipf(1.2) magnitudes clipped into [1, 65536)
        a = np.clip(rng.zipf(1.2, n), 1, (1 << 16) - 1).astype(np.int64)
        b = np.clip(rng.zipf(1.2, n), 1, (1 << 16) - 1).astype(np.int64)
    else:
        raise ValueError(family)
    return a.astype(np.int64), b.astype(np.int64)


# ---- byte-column batteries for the carry-detector verdict ------------------ #
def byte_pairs(family: str, n: int, seed: int):
    """-> (a0, b0) BYTE columns (int64) exercising the col-0 carry detector."""
    rng = np.random.default_rng(seed)
    if family == "uniform":
        return (rng.integers(0, 256, n), rng.integers(0, 256, n))
    if family == "no_carry":                     # a0+b0 <= 254 always
        a = rng.integers(0, 128, n)
        b = rng.integers(0, 128, n)
        return a, b
    if family == "carry":                        # a0+b0 >= 257 always
        a = rng.integers(129, 256, n)
        b = rng.integers(129, 256, n)
        return a, b
    if family == "exact_boundary":               # a0+b0 == 256 EXACTLY
        a = rng.integers(1, 256, n)
        return a, 256 - a
    if family == "near_boundary":                # sum in {255, 256, 257}
        a = rng.integers(0, 256, n)
        b = np.clip(255 + (rng.integers(0, 3, n) - 1) - a, 0, 255)
        # sums are 255/256/257 where clipping allows; keep only exact rows
        ok = ((a + b) >= 255) & ((a + b) <= 257)
        return a[ok], b[ok]
    if family == "overflow_edge":                # byte-boundary values
        vals = np.array([0, 1, 127, 128, 129, 254, 255], dtype=np.int64)
        a = vals.repeat(len(vals))
        b = np.tile(vals, len(vals))
        return a, b
    raise ValueError(family)


# --------------------------------------------------------------------------- #
# DIV batteries (32-bit a; 32-bit b >= 1 unless stated)
# --------------------------------------------------------------------------- #
def div_pairs(family: str, n: int, seed: int):
    rng = np.random.default_rng(seed)
    if family == "uniform":
        a = rng.integers(0, 1 << 32, n)
        b = rng.integers(1, 1 << 32, n)
    elif family == "exact_quotient":             # a = q*b exactly
        b = rng.integers(1, 1 << 16, n)
        q = rng.integers(0, max(2, (1 << 32) // int(b.max()) + 1), n)
        a = q * b
        a = np.where(a < (1 << 32), a, q * 0)
    elif family == "small_divisor":
        b = rng.integers(1, 4097, n)
        a = rng.integers(0, 1 << 32, n)
    elif family == "byte_boundary":
        b = 256 ** rng.integers(0, 4, n)         # 1, 256, 65536, 2^24
        a = rng.integers(0, 1 << 32, n)
    elif family == "pow2":
        b = (1 << rng.integers(0, 32, n)).astype(np.int64)
        a = rng.integers(0, 1 << 32, n)
    elif family == "boundary32":
        k = len(BOUNDARY32)
        a = np.array(BOUNDARY32).repeat(k)
        b = np.tile(np.array(BOUNDARY32), k)
        b = np.where(b == 0, 1, b)               # keep div defined; b=0 separate
    else:
        raise ValueError(family)
    return a.astype(np.int64), b.astype(np.int64)


# --------------------------------------------------------------------------- #
# CAM address batteries
# --------------------------------------------------------------------------- #
def _unique_addrs(rng, n, hi=1 << 32):
    """n unique addresses in [0, hi) without materializing np.arange(hi)."""
    seen = set()
    while len(seen) < n:
        seen.update(int(x) for x in rng.integers(0, hi, 2 * (n - len(seen))))
    return np.array(sorted(seen)[:n], dtype=np.int64)


def cam_sets(family: str, n: int, seed: int, s=16, q=16):
    """-> list of n (store_addrs, store_vals, query_addrs) int64 arrays."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        if family == "random_unique":
            addrs = _unique_addrs(rng, s)
            vals = rng.integers(0, 1 << 32, s)
            half = q // 2
            qs = np.concatenate([rng.choice(addrs, half, replace=False),
                                 rng.integers(0, 1 << 32, q - half)])
        elif family == "duplicates":
            base = _unique_addrs(rng, s // 2, hi=1 << 20)
            addrs = np.concatenate([base, rng.choice(base, s - s // 2)])
            vals = rng.integers(0, 1 << 32, s)
            qs = rng.choice(base, q)             # every query hits a duplicate
        elif family == "all_miss":
            addrs = rng.integers(0, 1 << 31, s)
            vals = rng.integers(0, 1 << 32, s)
            qs = rng.integers(1 << 31, 1 << 32, q)      # disjoint range
        elif family == "near_collision":
            addrs = _unique_addrs(rng, s)
            vals = rng.integers(0, 1 << 32, s)
            # queries = stored addr with ONE nibble flipped (score 7/8)
            flip = 4 * rng.integers(0, 8, q)
            delta = rng.integers(1, 16, q) << flip
            qs = addrs[rng.integers(0, s, q)] ^ delta.astype(np.int64)
        else:
            raise ValueError(family)
        out.append((addrs.astype(np.int64), vals.astype(np.int64),
                    qs.astype(np.int64)))
    return out
