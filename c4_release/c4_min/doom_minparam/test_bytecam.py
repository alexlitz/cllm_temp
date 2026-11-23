"""Property test for the byte-coherent cell model (bytecam.ByteCells): after any
sequence of word / byte / bulk-byte stores at overlapping addresses (including
across 64 KiB page boundaries and at address 0), ONE cell read at any address
equals the little-endian word of an independent flat byte memory.

    PYTHONHASHSEED=0 python -m pytest test_bytecam.py -q     (or run directly)
"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bytecam import ByteCells, FlatBytes, PAGE  # noqa: E402


def _run(seed, n_ops, bases, span):
    rng = random.Random(seed)
    bc, flat = ByteCells(), FlatBytes()
    touched = set()
    for _ in range(n_ops):
        base = rng.choice(bases)
        a = max(0, base + rng.randrange(-span, span))
        kind = rng.randrange(3)
        if kind == 0:
            v = rng.getrandbits(32) if rng.random() < 0.8 else 0
            bc.write_word(a, v)
            flat.ww(a, v)
            touched.update(range(a - 3, a + 4))
        elif kind == 1:
            b = rng.getrandbits(8) if rng.random() < 0.8 else 0
            bc.write_byte(a, b)
            flat.wb(a, b)
            touched.update(range(a - 3, a + 1))
        else:
            data = bytes(rng.getrandbits(8) for _ in range(rng.randrange(1, 40)))
            bc.write_bytes(a, data)
            flat.write_bytes(a, data)
            touched.update(range(a - 3, a + len(data)))
        if rng.random() < 0.05:                      # spot reads mid-sequence
            c = max(0, base + rng.randrange(-span - 8, span + 8))
            assert bc.read(c) == flat.rw(c), (seed, hex(c))
    for c in touched:
        if c >= 0:
            assert bc.read(c) == flat.rw(c), (seed, hex(c))
    for base in bases:                               # untouched neighbours: ZFOD
        for c in range(max(0, base - span - 16), base + span + 16):
            assert bc.read(c) == flat.rw(c), (seed, hex(c))
    bc.check_invariant()
    assert bc.snapshot_nonzero() == flat.snapshot_nonzero()
    return len(touched)


def test_dense_overlap():
    for seed in range(40):
        _run(seed, 600, [0x1000], 24)


def test_page_boundaries_and_zero():
    for seed in range(40):
        _run(100 + seed, 500, [0, PAGE, 5 * PAGE, 0x0FFFFFF0], 12)


def test_scattered():
    for seed in range(10):
        _run(200 + seed, 3000, [0x10000, 0x211728, 0x411708, 0x0FFFFE30], 300)


if __name__ == "__main__":
    test_dense_overlap()
    test_page_boundaries_and_zero()
    test_scattered()
    print("bytecam property tests PASS (90 seeds)")
