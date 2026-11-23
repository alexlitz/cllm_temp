"""Verbatim extract from examples/clever_fp32_fullops.py @ 6b6be7ca — ONLY the
limb-MUL primitive the compact cell (CleverDoomVM) imports.  The rest of that module
pulled in unrelated realtime-bench dependencies that are not in the tree."""
import torch

MUL_LIMB_RADIX = 256
MUL_LIMBS = 4                       # 32-bit operand = 4 base-256 limbs
MUL_OUT_LIMBS = 8                   # 64-bit product = 8 base-256 limbs


def limb_mul_from_limbs(a_limbs_f, b_limbs_f):
    """UNSIGNED product of two 4-limb (base-256) operands -> 8 output limbs, fp32-exact.

    ``a_limbs_f`` / ``b_limbs_f``: lists of 4 fp32 tensors, each in [0,256).  Every partial
    a_i*b_j <= 65,025; column sums (<=4 partials + carry) <= ~260,864 << 2^24 -> fp32 exact.
    Carry-resolve each column with the fp32 floor decode (== the production diff-min floor).
    Returns list of 8 fp32 tensors, each an exact byte in [0,256)."""
    r = float(MUL_LIMB_RADIX)
    B = a_limbs_f[0].shape
    dtype, dev = a_limbs_f[0].dtype, a_limbs_f[0].device
    cols = [torch.zeros(B, dtype=dtype, device=dev) for _ in range(MUL_OUT_LIMBS)]
    for i in range(MUL_LIMBS):
        for j in range(MUL_LIMBS):
            cols[i + j] = cols[i + j] + a_limbs_f[i] * b_limbs_f[j]   # <2^24, exact
    # carry-propagate LSB->MSB: byte = col mod 256, carry = floor(col/256), both exact in fp32
    out = []
    carry = torch.zeros(B, dtype=dtype, device=dev)
    for p in range(MUL_OUT_LIMBS):
        v = cols[p] + carry                                          # still < 2^24 + small
        # floor(v/256) exact (v<2^24 so v/256 < 2^16, fp32-exact); byte = v - 256*floor
        carry = torch.floor(v / r)
        byte = v - r * carry
        out.append(byte)
    return out
