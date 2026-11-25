# Vendored subset (tools/vendor.py) — definitions copied verbatim.
from __future__ import annotations

import numpy as np
import torch


MUL_LIMB_RADIX = 256

MUL_LIMBS = 4                       # 32-bit operand = 4 base-256 limbs

MUL_OUT_LIMBS = 8                   # 64-bit product = 8 base-256 limbs

SCALE_593 = 4096.0                  # fp32-safe §593 SiLU-identity scale (power of two)

USE_SWIGLU_MUL_593 = True

def swiglu_mul593(a, b):
    r"""§593 6-weight SwiGLU multiply of two NON-NEGATIVE fp32 operands (bytes/bits):
    ``(SiLU(S·a) + SiLU(-S·a)) · b / S`` == a·b, fp32-exact for a,b in [0,256)."""
    import torch.nn.functional as _Fn
    S = SCALE_593
    return (_Fn.silu(S * a) + _Fn.silu(-S * a)) * b / S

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
    _prod = swiglu_mul593 if USE_SWIGLU_MUL_593 else (lambda x, y: x * y)
    for i in range(MUL_LIMBS):
        for j in range(MUL_LIMBS):
            # §593 direct SwiGLU product (blog-spec) — byte-identical to a bare ``*``
            # on the [0,256) byte limbs, but the mechanism the spec specifies.
            cols[i + j] = cols[i + j] + _prod(a_limbs_f[i], b_limbs_f[j])  # <2^24, exact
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

_H = 65536.0                       # 2^16 limb base

def _u32_to_halves(v_np: np.ndarray):
    """Exact (hi,lo) 16-bit halves of a uint32 array as fp32 tensors."""
    lo = (v_np & 0xFFFF).astype(np.float64)
    hi = ((v_np >> 16) & 0xFFFF).astype(np.float64)
    return (torch.tensor(hi, dtype=torch.float32), torch.tensor(lo, dtype=torch.float32))

def _ge_halves(xhi, xlo, yhi, ylo):
    """UNSIGNED (x >= y) for 32-bit values held as 16-bit halves — every compared value
    < 2^16, so the fp32 compare is exact.  x>=y == xhi>yhi or (xhi==yhi and xlo>=ylo)."""
    return (xhi > yhi) | ((xhi == yhi) & (xlo >= ylo))

def _shl1_or_bit_halves(hi, lo, bit):
    """(hi,lo) = ((hi,lo) << 1) | bit, masked to 32 bits, halves kept < 2^16 (fp32-exact)."""
    lo2 = lo * 2.0 + bit
    carry = torch.floor(lo2 / _H)                  # bit shifted out of lo (0/1)
    lo_new = lo2 - carry * _H
    hi2 = hi * 2.0 + carry
    hi_new = hi2 - torch.floor(hi2 / _H) * _H      # drop bit 32 (mod 2^16 on hi)
    return hi_new, lo_new

def _sub_halves(xhi, xlo, yhi, ylo):
    """(xhi,xlo) - (yhi,ylo) with borrow, 32-bit, halves < 2^16 (only called when x>=y)."""
    lo = xlo - ylo
    borrow = (lo < 0).to(xlo.dtype)
    lo = lo + borrow * _H
    hi = xhi - yhi - borrow
    # hi >= 0 guaranteed since x >= y; keep as-is (< 2^16)
    return hi, lo
