"""Battery (sanity check, not a proof): the mixed machine's three fp64-island producers vs the
integer specification on edge + random halves.  The proofs are rt2-mixed-units (MIXMUL / MIXDIV /
MIXSHR, all inputs) and rt2-mixed-step-z3-s{0..3}of4.   python tests/test_mixed_cells.py"""
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from c4vm_minflop_mixed.mixed import MixedFullISAVM  # noqa: E402

M = 0xFFFFFFFF


def halves(v):
    v = np.asarray(v, np.int64) & M
    return torch.tensor((v >> 16).astype(np.float32)), torch.tensor((v & 0xFFFF).astype(np.float32))


def join(h, l):
    return (h.to(torch.float64) * 65536 + l.to(torch.float64)).numpy().astype(np.int64)


def test_cells(n=200000, seed=1):
    rng = np.random.default_rng(seed)
    edge = np.array([0, 1, 2, 3, 7, 255, 256, 0x7fff, 0x8000, 0xffff, 0x10000, 0x7fffffff, 0x80000000,
                     0xfffffffe, 0xffffffff], np.int64)
    a = np.concatenate([np.repeat(edge, len(edge)), rng.integers(0, 1 << 32, n, dtype=np.int64)])
    b = np.concatenate([np.tile(edge, len(edge)), rng.integers(0, 1 << 32, n, dtype=np.int64)])
    b[len(edge) ** 2::3] &= 0xFFFF
    vm = MixedFullISAVM.__new__(MixedFullISAVM)
    vm.mask, vm.device = M, "cpu"
    ah, al = halves(a); bh, bl = halves(b)
    mh, ml = vm._mul_halves(ah, al, bh, bl, M)
    assert np.array_equal(join(mh, ml), (a * b) & M) or np.array_equal(join(mh, ml), np.array([(int(x) * int(y)) & M for x, y in zip(a, b)]))
    qh, ql, rh, rl = vm._divmod_halves(ah, al, bh, bl, M)
    q = np.where(b == 0, 0, a // np.maximum(b, 1)); r = np.where(b == 0, 0, a % np.maximum(b, 1))
    assert np.array_equal(join(qh, ql), q) and np.array_equal(join(rh, rl), r)
    n_ = torch.tensor((b % 64).astype(np.float32))
    sh, sl = vm._shr_halves(ah, al, n_, M)
    vs = np.where(a >= 1 << 31, a - (1 << 32), a)
    k = b % 64
    want = np.where(k < 32, (vs >> np.minimum(k, 31)) & M, np.where(vs < 0, M, 0))
    assert np.array_equal(join(sh, sl), want)
    return len(a)


if __name__ == "__main__":
    print("cells battery PASS on", test_cells(), "operand pairs")
