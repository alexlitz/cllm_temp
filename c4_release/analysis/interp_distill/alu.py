#!/usr/bin/env python3
"""alu.py — the min-flop ALU op set at width W, as a pure integer target function
+ the DOCUMENTED intermediates (probing/scrubbing ground truth) for the
distillation experiment (docs/INTERP_DISTILL.md).

SEMANTIC REFERENCE (32-bit, the deployed machine, verbatim):
  examples/clever_fp64_blogspec_alu.py  (AddSubCell/MulCell/DivModCell/
  BitExplodeBitwiseCell/ShiftCell/CmpCell, BLOG_SPEC §591/§593/§653/§574/§597)
  and analysis/interp_das/machines.py (byte-exact residual replicas with a
  validate() battery against the deployed cells).
  * ADD  = (a + b) mod 2^W
  * SUB  = (a - b) mod 2^W
  * MUL  = (a * b) mod 2^W
  * DIV  = a // b   (unsigned; b >= 1 in our corpora)
  * MOD  = a % b
  * AND/OR/XOR = bitwise
  * SHL  = (a << imm) mod 2^W
  * SHR  = arithmetic (sign-filling) shift of the signed image, floor, re-mask:
           (a_s >> imm) & (2^W - 1),  a_s = a - 2^W * [a >= 2^(W-1)]
  * EQ   = [a == b]  (§574 zero-detector Z(a-b))
  * LT   = [a_s < b_s]  (signed; sign read of a_s - b_s)
At W=32 this is bit-for-bit the machine's semantics; smaller W are the same ISA
with the sign bit at 2^(W-1) (documented honestly in INTERP_DISTILL.md).

The DOCUMENTED intermediates per op (the machine's per-unit roles):
  ADD  (§591/§600): per nibble k: a_k, b_k, half-add s_k = a_k + b_k,
                    carry-in c_k = [(a mod 16^k) + (b mod 16^k) >= 16^k]
  SUB  (§591 two's complement): borrow-in d_k = [(a mod 16^k) < (b mod 16^k)]
  MUL  (§593 half products): p_ij = a_i * b_j on W/2-bit halves
  DIV/MOD (§653 log-sink): nibbles of (b-1) (the log-key decomposition),
                    qf = a / b (the reciprocal-sink quotient estimate),
                    q0 = floor(qf), dec = [q0*b > a], inc = [q0*b + b <= a]
  EQ   (§574): z = [a == b]
  LT   : sign = sign(a_s - b_s)
Everything here is exact integer numpy; validate() asserts byte-exact agreement
with the interp_das residual replicas (which are themselves validated against the
deployed cells) at W=32.
"""
from __future__ import annotations

import os
import sys

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

OPS = ["ADD", "SUB", "MUL", "DIV", "MOD", "AND", "OR", "XOR", "SHL", "SHR",
       "EQ", "LT"]
OP_IDX = {o: i for i, o in enumerate(OPS)}
NOps = len(OPS)


def mask(W):
    return (1 << W) - 1


def signed(a: np.ndarray, W: int) -> np.ndarray:
    """two's-complement signed image at width W."""
    return a - ((a >> (W - 1)) & 1) * (1 << W)


def alu_result(op: str, a: np.ndarray, b: np.ndarray, imm: np.ndarray,
               W: int) -> np.ndarray:
    M = mask(W)
    a = a.astype(np.int64)
    b = b.astype(np.int64)
    # clamp like minflop_machine.readout does: the shift domain is imm < 32
    # (corpus generates imm < W); unclamped shifts overflow int64 silently
    # (found by analysis/interp_hypothesis_test.py: SHL(1, imm=63) gave 0)
    imm = np.clip(imm.astype(np.int64), 0, 31)
    if op == "ADD":
        return (a + b) & M
    if op == "SUB":
        return (a - b) & M
    if op == "MUL":
        return (a * b) & M
    if op == "DIV":
        return a // np.maximum(b, 1)
    if op == "MOD":
        return a % np.maximum(b, 1)
    if op == "AND":
        return a & b
    if op == "OR":
        return a | b
    if op == "XOR":
        return a ^ b
    if op == "SHL":
        return (a << imm) & M
    if op == "SHR":
        return (signed(a, W) >> imm) & M
    if op == "EQ":
        return (a == b).astype(np.int64)
    if op == "LT":
        return (signed(a, W) < signed(b, W)).astype(np.int64)
    raise ValueError(op)


def alu_results(op_idx: np.ndarray, a, b, imm, W):
    """vectorized over the 12 ops; returns r (N,)."""
    return np.stack([alu_result(OPS[i], a, b, imm, W) for i in range(NOps)],
                    0)[op_idx, np.arange(len(a))]


# --------------------------------------------------------------------------- #
# documented intermediates (all per-row numpy; k = nibble position, LSB = 0)
# --------------------------------------------------------------------------- #
def nib(x: np.ndarray, k: int) -> np.ndarray:
    return (x >> (4 * k)) & 0xF


def carry_in_add(a, b, k) -> np.ndarray:
    """§600 carry INTO nibble k of a+b (c_0 == 0 constant)."""
    m = (1 << (4 * k)) - 1
    return (((a & m) + (b & m)) >> (4 * k)).astype(np.int64)


def borrow_in_sub(a, b, k) -> np.ndarray:
    """borrow INTO nibble k of a-b (two's-complement view; d_0 == 0)."""
    m = (1 << (4 * k)) - 1
    return ((a & m) < (b & m)).astype(np.int64)


def half_products(a, b, W):
    """§593: products of the two W/2-bit halves (h = W // 2)."""
    h = W // 2
    hm = (1 << h) - 1
    al, ah = a & hm, a >> h
    bl, bh = b & hm, b >> h
    return dict(ll=(al * bl).astype(np.int64), lh=(al * bh).astype(np.int64),
                hl=(ah * bl).astype(np.int64), hh=(ah * bh).astype(np.int64))


def div_intermediates(a, b, W):
    """§653: nibbles of (b-1) (log-key decomposition), qf = a/b, q0 = floor,
    and the ±1 correction flags."""
    m = (b - 1) & mask(W)
    nibs = {f"nib{j}": nib(m, j) for j in range(max(1, W // 4))}
    qf = a / np.maximum(b, 1).astype(np.float64)
    q0 = np.floor(qf)
    bi = b.astype(np.int64)
    dec = ((q0 * bi) > a).astype(np.int64)
    inc = (((q0 * bi) + bi) <= a).astype(np.int64)
    out = dict(qf=qf, q0=q0, dec=dec, inc=inc, logb=np.log2(np.maximum(b, 1)))
    out.update(nibs)
    return out


# --------------------------------------------------------------------------- #
# validation vs the byte-exact residual replicas (interp_das/machines.py),
# which are themselves validated against the deployed cells (their validate()).
# --------------------------------------------------------------------------- #
def validate(n=2048, seed=11):
    import torch
    import analysis.interp_das.machines as M
    rng = np.random.default_rng(seed)
    res = {}
    # 1) the reference replicas themselves, vs the deployed cells (small n:
    #    their DIV path is scalar-python).
    v = M.validate(n=512, seed=7)
    res["replica_vs_deployed_max_abs"] = max(
        x for k, x in v.items() if k != "n_cases")
    a = rng.integers(0, 1 << 32, n, dtype=np.int64)
    b = rng.integers(0, 1 << 32, n, dtype=np.int64)
    sb = rng.integers(1, 65537, n, dtype=np.int64)        # small divisors
    A = np.concatenate([a, a])
    B = np.concatenate([b, sb])
    at = torch.from_numpy(A)
    bt = torch.from_numpy(B)
    zero = np.zeros(2 * n, dtype=np.int64)
    res["ADD_vs_ADD_whole"] = int(np.abs(alu_result("ADD", A, B, zero, 32)
                                         - M.build_add_whole().forward(at, bt).numpy()).max())
    res["ADD_vs_ADD_ripple"] = int(np.abs(alu_result("ADD", A, B, zero, 32)
                                          - M.build_add_ripple().forward(at, bt).numpy()).max())
    res["MUL_vs_MUL_half"] = int(np.abs(alu_result("MUL", A, B, zero, 32)
                                        - M.build_mul_half(False).forward(at, bt).numpy()).max())
    q = M.build_div(False).forward(at, bt).numpy()
    res["DIV_vs_DIV_magic"] = int(np.abs(alu_result("DIV", A, B, zero, 32) - q).max())
    res["MOD_from_DIV"] = int(np.abs(
        alu_result("MOD", A, B, zero, 32) - (A - q * B)).max())
    res["XOR_vs_XOR"] = int(np.abs(alu_result("XOR", A, B, zero, 32)
                                   - M.build_xor(False).forward(at, bt).numpy()).max())
    res["EQ_vs_CMP_EQ"] = int(np.abs(alu_result("EQ", A, B, zero, 32)
                                     - M.build_cmp_eq().forward(at, bt)[1].numpy()).max())
    # signed/border lanes for the ops the replicas do not cover
    sb2 = rng.integers(0, 32, n, dtype=np.int64)
    a_s = np.where(a >= (1 << 31), a - (1 << 32), a)
    res["SHR_vs_ref"] = int(np.abs(
        alu_result("SHR", a, b, sb2, 32)
        - (((a_s / 2.0 ** sb2) // 1.0).astype(np.int64) & mask(32))).max())
    res["n_cases"] = int(len(A))
    res["all_zero"] = all(v == 0 for k, v in res.items()
                          if k not in ("n_cases",))
    return res


if __name__ == "__main__":
    torch_ok = True
    try:
        import torch  # noqa: F401
    except ImportError:
        torch_ok = False
    r = validate()
    for k, v in r.items():
        print(f"{k:28s} {v}")
    print("VALIDATION", "PASS (L-inf=0 everywhere)" if r["all_zero"] else "FAIL")
