"""llmvm-mixed: the llmvm-fp32 half-limb machine with fp64 ISLANDS for the wide cells only.
*[draft — AI-written, pending review]*

Every 32-bit value is two float32 16-bit halves (as llmvm-fp32); fetch, decode, dispatch, add/sub,
compares, loads/stores, calls, branches and the per-half bitwise cells are the fp32 machine's,
unchanged.  Three producers use the llmvm-fp64 machine's own cells (fp64_cells.py, copied
verbatim from the fp64 package) on the joined value hi*2^16 + lo (exact in float64):
  MUL (and SHL, which the limb machine runs on its MUL cell) -> mul_direct_halves
  DIV / MOD -> the log-sink reciprocal + one +-1 corrector
  SHR       -> the fp64 shift cell
so the machine has neither the fp32 machine's 32-round long division nor its 16 byte products.
Results are split back exactly: hi = floor(x / 2^16), lo = x - 2^16 hi (float64), cast to float32.
Proofs: MIXMUL / MIXDIV / MIXSHR (rt2-mixed-units) + the composed step (rt2-mixed-step-z3-s*of4).
"""
import torch

from . import isa
from . import fp64_cells as F64
from .fp32_limb import Fp32LimbFullISAVM, _fold16

DT64 = torch.float64
FP32 = torch.float32
H = 65536.0


def join64(hi, lo):
    return hi.to(DT64) * H + lo.to(DT64)


def split32(x):
    hi = torch.floor(x / H)
    lo = x - H * hi
    return hi.to(FP32), lo.to(FP32)


class F64Ctx:
    """the attributes the fp64 cell methods read"""
    def __init__(self, mask, device):
        self.mask, self.dtype, self.device = mask, DT64, device


class MixedFullISAVM(Fp32LimbFullISAVM):
    def _mul64(self, a, b):
        return F64.fp64_mul_candidate(F64Ctx(self.mask, self.device), a, b)

    def _divmod64(self, v, d):
        r = F64.fp64_divmod_candidates(F64Ctx(self.mask, self.device), v, d)
        return r[isa.DIV], r[isa.MOD]

    def _shr64(self, v, n):
        return F64.fp64_shift_candidates(F64Ctx(self.mask, self.device), v, n)[isa.SHR]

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
