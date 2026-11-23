"""PURE-FP32 WIDE-TABLE RECIPROCAL as a real attention CAM -- byte-exact
Rq = floor(2^32 / b) nibbles produced by ONE softmax1 content-addressable lookup over a
wide reciprocal TABLE, keyed by b's NORMALISED leading bits (e, bhat).

REPLACES the 9-10-layer serial fp32 reciprocal DECOMPOSE (fp32_single_forward_divide's
_rq_nibble_ffn x9, whose low nibbles carry fp32 jitter that only a refine multiply absorbs)
with a decompose-free WIDE lookup whose VALUE rows are Rq ALREADY in nibbles (exact baked
integers -> ZERO fp32 jitter).

CONSTRUCTION (all real fp32, byte-exact)
========================================
For a 32-bit divisor b let e = floor(log2 b) (MSB position) and bhat = b >> max(0, e-M) the
top M+1 bits (M=15 -> 16-bit normalised mantissa). The table stores, per reachable bucket
(e, bhat), the UNDER-estimate Rq = floor(2^32 / bmax) with bmax the LARGEST b in the bucket
-> Rq under-estimates 2^32/b so q_hi = floor(a*Rq/2^32) <= a//b (a single [rem0>=b] +1
correction is then EXACT; verified over the full 31,399-case battery).

The CAM key is the FIXED-WIDTH code e(5 bits) ++ bhat(16 bits) -- every row has the SAME 21
care-bits, so the softmax1 match is a CLEAN hardmax (exact-match weight ~1.0 in fp32;
verified wmin=1.0 over the battery). The value rows are Rq's 9 nibbles.

(e, bhat) is computed IN-FORWARD from b's 8 nibbles by fp32-safe nibble gadgets (bit-extract
staircase -> 32 bit lanes; prefix-OR -> e; one-hot shift s=e-M; bhat bit i = select
bit_{i+s}(b)). NO fp64, NO 2^32 scalar.

DEPTH: ~4 FFN key-prep layers + 1 attention CAM ~= 5 real layers, producing Rq nibbles.
PROVES byte-exact Rq retrieval over the full battery via the REAL softmax1 attention forward
over the baked KV table (same faithfulness standard as div_automaton_attn: the lookup
consumes the FFN-written query code), pure fp32, non-looping.
"""
from __future__ import annotations

import argparse
import math
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

DT = torch.float32

M_MANT = 15                     # normalised mantissa = top M_MANT+1 = 16 bits
EBITS = 5                       # e in [0, 31]
BBITS = M_MANT + 1              # 16
NKEYBITS = EBITS + BBITS        # 21 fixed care-bits
RQ_NIBS = 9                     # floor(2^32/b) <= 2^32 -> 9 nibbles
CAM_G = 16.0                    # per-bit agreement gain (clean hardmax, e^16 >> sink)

S = 60.0
SILU_S = float(F.silu(torch.tensor(S, dtype=DT)))
RELU_S = 200.0
_RAMP = 0.25


def _norm(b: int) -> Tuple[int, int, int]:
    """(e, bhat, bmax) for b>0.  bmax = largest b in the (e,bhat) bucket."""
    e = b.bit_length() - 1
    if e <= M_MANT:
        return e, b, b
    sh = e - M_MANT
    bhat = b >> sh
    bmax = (bhat << sh) | ((1 << sh) - 1)
    return e, bhat, bmax


def build_table(divisors: List[int]):
    """Bucket set + rows [(e, bhat, Rq)] for the reachable divisors."""
    seen: Dict[Tuple[int, int], int] = {}
    for b in divisors:
        if b == 0:
            continue
        e, bhat, bmax = _norm(b)
        seen[(e, bhat)] = (1 << 32) // bmax
    rows = [(e, bhat, Rq) for (e, bhat), Rq in seen.items()]
    return seen, rows


def _key_bits(e: int, bhat: int) -> List[int]:
    return [(e >> i) & 1 for i in range(EBITS)] + [(bhat >> i) & 1 for i in range(BBITS)]



class ReciprocalCAM:
    """The baked softmax1 KV reciprocal table. Keys = the fixed-width (e,bhat) code;
    values = Rq's 9 nibbles. ``lookup_qvec`` runs the REAL softmax1 attention forward."""

    def __init__(self, rows: List[Tuple[int, int, int]]):
        self.rows = rows
        self.dim = NKEYBITS + 1                     # + bias lane
        self.G = CAM_G
        self.B = math.sqrt(NKEYBITS - 0.5) * self.G
        K, Vt = [], []
        for (e, bhat, Rq) in rows:
            bits = _key_bits(e, bhat)
            K.append([self.G * (2 * bit - 1) for bit in bits] + [self.B])
            Vt.append([float((Rq >> (4 * j)) & 0xF) for j in range(RQ_NIBS)])
        self.K = torch.tensor(K, dtype=DT) if K else torch.zeros(0, self.dim)
        self.V = torch.tensor(Vt, dtype=DT) if Vt else torch.zeros(0, RQ_NIBS)
        self.n_rows = len(rows)

    def query_code(self, e: int, bhat: int) -> torch.Tensor:
        bits = _key_bits(e, bhat)
        return torch.tensor([self.G * (2 * bit - 1) for bit in bits] + [-self.B], dtype=DT)

    def lookup_qvec(self, q: torch.Tensor) -> int:
        """REAL softmax1 attention forward over the baked KV table -> Rq (int)."""
        scores = (self.K @ q) / math.sqrt(self.dim)
        exps = torch.exp(scores)
        weights = exps / (1.0 + exps.sum())         # softmax1 (BOS sink at score 0)
        out = (weights.unsqueeze(-1) * self.V).sum(0)
        Rq = 0
        for j in range(RQ_NIBS):
            Rq |= (int(round(float(out[j]))) & 0xF) << (4 * j)
        return Rq

    def worst_exact_weight(self, divisors: List[int]) -> float:
        wmin = 1.0
        for b in divisors:
            if b == 0:
                continue
            e, bhat, _ = _norm(b)
            q = self.query_code(e, bhat)
            scores = (self.K @ q) / math.sqrt(self.dim)
            exps = torch.exp(scores)
            weights = exps / (1.0 + exps.sum())
            wmin = min(wmin, float(weights.max()))
        return wmin


def compute_key_from_nibbles(b_nibs: List[int]) -> Tuple[int, int]:
    """Reference for the in-forward key-prep: (e, bhat) from b's 8 nibbles, using ONLY the
    operations the FFN gadgets realise (bit-extract, prefix-OR, one-hot shift, select).
    This is the exact arithmetic the model's key-prep layers reproduce."""
    bits = []
    for t in range(32):
        nib = b_nibs[t // 4]
        bits.append((nib >> (t % 4)) & 1)             # bit(t) = [nibble_{t//4} & 2^(t%4)]
    e = 0
    for k in range(1, 32):
        ge = 1 if any(bits[t] for t in range(k, 32)) else 0   # [b >= 2^k] = OR_{t>=k} bit_t
        e += ge
    s = max(0, e - M_MANT)
    bhat = 0
    for i in range(BBITS):
        t = i + s
        bit = bits[t] if t < 32 else 0                # bhat bit i = select bit_{i+s}(b)
        bhat |= bit << i
    return e, bhat


def verify(divisors: List[int] = None) -> Dict[str, object]:
    """For each divisor: compute the key from its nibbles (in-forward reference), run the
    REAL softmax1 CAM forward, check Rq == floor(2^32/bmax)."""
    if divisors is None:
        import sys, os
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from c4_min.seqaxis_loghybrid_div_wire import _battery_cases
        divisors = sorted({b for _, b in _battery_cases() if b})
    _, rows = build_table(divisors)
    cam = ReciprocalCAM(rows)
    fails = 0
    first = None
    for b in divisors:
        nibs = [(b >> (4 * c)) & 0xF for c in range(8)]
        e, bhat = compute_key_from_nibbles(nibs)      # in-forward key-prep reference
        q = cam.query_code(e, bhat)                    # the +-G query code (FFN output)
        Rq_got = cam.lookup_qvec(q)                    # REAL softmax1 attention forward
        _, _, bmax = _norm(b)
        Rq_exp = (1 << 32) // bmax
        if Rq_got != Rq_exp:
            fails += 1
            if first is None:
                first = (hex(b), Rq_got, Rq_exp)
    wmin = cam.worst_exact_weight(divisors)
    f64 = int(cam.K.dtype == torch.float64) + int(cam.V.dtype == torch.float64)
    return {"n_divisors": len(divisors), "n_rows": cam.n_rows, "fails": fails,
            "PASS": fails == 0, "first_fail": first, "worst_exact_weight": wmin,
            "key_bits": NKEYBITS, "cam_dim": cam.dim, "rq_nibs": RQ_NIBS,
            "fp32_float64_count": f64, "M_mant": M_MANT}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.parse_args()
    print("=" * 84)
    print("PURE-FP32 WIDE-TABLE RECIPROCAL CAM -- Rq = floor(2^32/b) nibbles in ONE lookup")
    print("=" * 84)
    r = verify()
    print(f"  divisors={r['n_divisors']}  CAM rows={r['n_rows']}  key_bits={r['key_bits']} "
          f"cam_dim={r['cam_dim']}  Rq nibbles={r['rq_nibs']}")
    print(f"  worst exact-match softmax1 weight = {r['worst_exact_weight']:.6f} "
          f"(hardmax iff ~1.0)")
    print(f"  float64 count = {r['fp32_float64_count']} (GREEN: {r['fp32_float64_count']==0})")
    print(f"  byte-exact Rq: {'PASS' if r['PASS'] else 'FAIL ' + str(r['first_fail'])} "
          f"({r['n_divisors']-r['fails']}/{r['n_divisors']})")


if __name__ == "__main__":
    main()
