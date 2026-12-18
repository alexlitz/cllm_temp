#!/usr/bin/env python3
"""llmvm-mixed (opt-in, NOT a shipped package): the llmvm-fp32 half-limb machine with fp64
ISLANDS for the wide cells only.  *[draft -- AI-written, pending review]*

Base: hf_release/c4-vm-minflop-fp32  Fp32LimbFullISAVM (every 32-bit value = two fp32 16-bit
halves; every op < 2^17, fp32-exact).  Everything is inherited unchanged -- fetch, decode,
dispatch, the half-limb add/sub/compare/LEA/PSH/LI/LC/SI/SC/ENT/ADJ/LEV/JSR/branches, the
per-half bitwise cells, the shift-count logic, SHL = MUL(v, 2^n) -- EXCEPT the three wide
producers, which become the llmvm-fp64 package's own cells (hf_release/c4-vm-minflop),
evaluated in float64 on the joined value hi*2^16 + lo:

  _mul_halves     -> Fp64WholeFullISAVM._mul_candidate      (mul_direct_halves: 3 half products)
                     (fp32: 16 byte products + an 8-limb carry chain); SHL uses it too
  _divmod_halves  -> Fp64WholeFullISAVM._divmod_candidates  (log-sink reciprocal + one +-1 step)
                     (fp32: 32-round restoring long division)
  _shr_halves     -> FullISACleverVM._shift_candidates SHR  (floor(v_signed / 2^min(n,32)))
                     (fp32: two 32-round long divisions)

Conversions (fp64, exact): join hi*2^16 + lo < 2^32 < 2^53; split hi = floor(x / 2^16),
lo = x - 2^16 hi, both < 2^16, cast to fp32 exactly.  Proofs: docs/DOOM_REALTIME_2.md §C.
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
FP64_PKG = os.environ.get("C4_FP64_PKG", os.path.join(REPO, "hf_release", "c4-vm-minflop"))
FP32_PKG = os.environ.get("C4_FP32_PKG", os.path.join(REPO, "hf_release", "c4-vm-minflop-fp32"))
for p in (FP64_PKG, FP32_PKG):
    if p not in sys.path:
        sys.path.insert(0, p)

from c4vm_minflop_fp32.fp32_limb import Fp32LimbFullISAVM, _mask_halves, _fold16  # noqa: E402
from c4vm_minflop import isa as isa64  # noqa: E402
from c4vm_minflop.fp64_whole import Fp64WholeFullISAVM  # noqa: E402
from c4vm_minflop.vm_fullisa import FullISACleverVM  # noqa: E402

DT64 = torch.float64
FP32 = torch.float32
H = 65536.0


def join64(hi, lo):
    """halves (fp32 integers in [0, 2^16)) -> the fp64 value hi*2^16 + lo (exact)."""
    return hi.to(DT64) * H + lo.to(DT64)


def split32(x):
    """fp64 integer 0 <= x < 2^32 -> fp32 halves (exact)."""
    hi = torch.floor(x / H)
    lo = x - H * hi
    return hi.to(FP32), lo.to(FP32)


class _F64:
    """the attributes the fp64 package's candidate methods read (mask, dtype, device)"""
    def __init__(self, mask, device):
        self.mask, self.dtype, self.device = mask, DT64, device


class MixedFullISAVM(Fp32LimbFullISAVM):
    """fp32 half-limb datapath + fp64 islands (MUL (and so SHL), DIV, MOD, SHR)."""

    # ---- the fp64 islands: the llmvm-fp64 package's own cell code, unchanged ----
    def _mul64(self, a, b):
        return Fp64WholeFullISAVM._mul_candidate(_F64(self.mask, self.device), a, b)

    def _divmod64(self, v, d):
        r = Fp64WholeFullISAVM._divmod_candidates(_F64(self.mask, self.device), v, d)
        return r[isa64.DIV], r[isa64.MOD]

    def _shr64(self, v, n):
        return FullISACleverVM._shift_candidates(_F64(self.mask, self.device), v, n)[isa64.SHR]

    # ---- the limb machine's three wide producers, routed through the islands ----
    def _mul_halves(self, ahi, alo, bhi, blo, m):
        assert m == self.mask
        return split32(self._mul64(join64(_fold16(ahi), _fold16(alo)), join64(_fold16(bhi), _fold16(blo))))

    def _divmod_halves(self, vhi, vlo, dhi, dlo, m):
        assert m == self.mask
        q, r = self._divmod64(join64(_fold16(vhi), _fold16(vlo)), join64(_fold16(dhi), _fold16(dlo)))
        return (*split32(q), *split32(r))

    def _shr_halves(self, vhi, vlo, n, m):
        assert m == self.mask
        return split32(self._shr64(join64(_fold16(vhi), _fold16(vlo)), n.to(DT64)))
