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
from bytecam import ByteCells, FlatBytes, MASK, PAGE  # noqa: E402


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


# --------------------------------------------------------------------------- #
# regression: the two 2^32-wrap counterexamples of docs/PROOF_BYTE_MEMORY.md
# (D1 ByteCells._refresh, D2 bulk_load_pages) — fixed in bytecam.py
# --------------------------------------------------------------------------- #
def test_d1_word_store_crossing_2_32_refreshes_cell_0():
    """bytemem-shim-wrap: write_word(0xFFFFFFFD, 0x14131211) writes byte 0x14 at
    address 0; read(0) must see it (was 0 — cell 0 never refreshed)."""
    bc, flat = ByteCells(), FlatBytes()
    bc.write_word(0xFFFFFFFD, 0x14131211)
    flat.ww(0xFFFFFFFD, 0x14131211)
    assert flat.rw(0) == 0x14
    assert bc.read(0) == 0x14
    for c in range(-6, 6):
        assert bc.read(c & MASK) == flat.rw(c & MASK), hex(c & MASK)
    bc.check_invariant()


def test_d1_store_at_0_refreshes_cells_below_2_32():
    """bytemem-z3-shim-wrap: a store at a = 0 must refresh cells 2^32-3..2^32-1
    (their 4-byte windows hold byte 0)."""
    for kind in ("byte", "word", "bulk"):
        bc, flat = ByteCells(), FlatBytes()
        if kind == "byte":
            bc.write_byte(0, 0x7E)
            flat.wb(0, 0x7E)
        elif kind == "word":
            bc.write_word(0, 0xA1B2C3D4)
            flat.ww(0, 0xA1B2C3D4)
        else:
            bc.write_bytes(0xFFFFFFFE, b"\x01\x02\x03\x04\x05")
            flat.write_bytes(0xFFFFFFFE, b"\x01\x02\x03\x04\x05")
        for c in range(-6, 8):
            assert bc.read(c & MASK) == flat.rw(c & MASK), (kind, hex(c & MASK))
        bc.check_invariant()


def test_wrap_window_random():
    """random store sequences straddling 2^32 (the region the old property
    tests clipped away)."""
    for seed in range(40):
        rng = random.Random(900 + seed)
        bc, flat = ByteCells(), FlatBytes()
        for _ in range(200):
            a = (rng.randrange(-8, 8)) & MASK
            k = rng.randrange(3)
            if k == 0:
                v = rng.getrandbits(32)
                bc.write_word(a, v)
                flat.ww(a, v)
            elif k == 1:
                b = rng.getrandbits(8)
                bc.write_byte(a, b)
                flat.wb(a, b)
            else:
                d = bytes(rng.getrandbits(8) for _ in range(rng.randrange(1, 9)))
                bc.write_bytes(a, d)
                flat.write_bytes(a, d)
        for c in range(-16, 16):
            assert bc.read(c & MASK) == flat.rw(c & MASK), (seed, hex(c & MASK))
        bc.check_invariant()


def _torch_classes():
    try:
        sys.path.insert(0, os.path.abspath(os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "..")))
        import run_machine as _RM  # noqa: F401  (sets the package sys.path)
        import run_machine_fp32 as _RM32  # noqa: F401
        import bytecam
        return bytecam.make_machine_classes()[0], bytecam.make_machine_classes_fp32()[0]
    except Exception as e:  # pragma: no cover - package/torch absent
        import pytest
        pytest.skip(f"shipped package not importable: {e}")


def test_d2_bulk_load_pages_byte0_builds_top_cells():
    """bytemem-shim-objects S4b: seeding page 0 with byte 0 = 0x7E must build
    cell 0xFFFFFFFF (window bytes 2^32-1, 0, 1, 2 -> 0x7E00); was 0."""
    import torch
    CAM64, CAM32 = _torch_classes()
    page0 = bytearray(PAGE)
    page0[0] = 0x7E
    pages = {0: bytes(page0)}
    flat = FlatBytes()
    flat.wb(0, 0x7E)
    m = CAM64(1, "cpu", torch.float64)
    m.bulk_load_pages(pages)
    for c in (0xFFFFFFFD, 0xFFFFFFFE, 0xFFFFFFFF, 0, 1):
        got = int(m.read(torch.tensor([float(c)], dtype=torch.float64))[0].item())
        assert got == flat.rw(c), (hex(c), hex(got))
    assert m.core[0].read(0xFFFFFFFF) == 0x7E00
    m.core[0].check_invariant()
    m32 = CAM32(1, "cpu")
    m32.bulk_load_pages(pages)
    for c in (0xFFFFFFFD, 0xFFFFFFFE, 0xFFFFFFFF, 0, 1):
        assert m32.core[0].read(c) == flat.rw(c), hex(c)


if __name__ == "__main__":
    test_dense_overlap()
    test_page_boundaries_and_zero()
    test_scattered()
    test_d1_word_store_crossing_2_32_refreshes_cell_0()
    test_d1_store_at_0_refreshes_cells_below_2_32()
    test_wrap_window_random()
    print("bytecam property tests PASS (90 seeds + wrap regressions)")
