"""bytecam.py — the BYTE-COHERENT CAM VIEW SHIM (coverage checklist item B6).

The problem (docs/DOOM_ON_MINPARAM_SHIPPED.md): the shipped min-param machines
keep memory as ONE value cell per address.  ``SI`` stores a whole 32-bit word
in cell[a]; ``SC`` / file ``READ`` store a byte-valued cell[a]; ``LI`` returns
cell[a].  Real C memory is bytes: ``read(fd, &header, n)`` lays BYTES and
``header[4]`` then loads the 4 little-endian bytes as a WORD (the WAD header
parse, doom_run.c:53470-53472).  The value-per-slot CAM returns the single
byte-valued cell instead.

The shim (DRIVER-SIDE — see "what this is / is not" below):

  * ground truth is a sparse BYTE store;
  * the CAM's cell[c] is maintained as the little-endian word composed of
    bytes c..c+3, for every address c whose 4-byte window was ever written;
  * a WORD store at a (SI / PSH / JSR / ENT / fstat) updates bytes a..a+3 and
    refreshes the 7 overlapping cells a-3..a+3 (mod 2^32);
  * a BYTE store at a (SC / READ / data init) updates byte a and refreshes the
    4 overlapping cells a-3..a (mod 2^32).

With that invariant the machine's UNCHANGED read path is byte-coherent: ``LI``
reads cell[a] = the composed word, ``LC`` reads cell[a] & 0xFF = byte a, a pop
reads the composed stack word.

What this is / is not (must be stated wherever a result using it is quoted):

  * It is a DRIVER-SIDE replacement of the machine's memory object
    (``ByteCoherentCAM`` subclasses the package's ``SortedWholeCAMMemory`` and
    keeps its read method verbatim; only ``write`` fans out) plus ONE extra
    control bit per step — "this store is a byte store" — taken from the
    machine's own decode one-hot (the SC lane) by a ``step`` override.
  * It is NOT one of the machine's designed weight cells: the designed memory
    is a single-cell-per-address CAM with one write per step (its latest-wins /
    zero-on-miss read is the cell's exact-match + last-row hard argmax, not a
    softmax over its weights — docs/PROOF_OPTIMIZATIONS.md O1').  The
    fan-out (up to 7 cell refreshes per store) and the byte ground truth have
    no counterpart in the weight census.  A designed-cell version would store
    one row per BYTE and read 4 rows per LI (4 heads) — not built.

Three classes share the file:
  ByteCells        pure-python shim logic (cells + byte pages), used by the
                   stage-A model replica AND wrapped by the torch CAM, so the
                   logic gated against the native oracle is the logic the
                   machine runs on;
  FlatBytes        an INDEPENDENT plain byte memory (no cells) — the lockstep
                   reference's memory;
  ByteCoherentCAM  the torch-facing memory object installed in the machine.
"""
from __future__ import annotations

import bisect
from typing import Callable, Dict, Optional

MASK = 0xFFFFFFFF
PAGE_BITS = 16
PAGE = 1 << PAGE_BITS
PMASK = PAGE - 1


# --------------------------------------------------------------------------- #
# independent reference memory: plain bytes, no cells
# --------------------------------------------------------------------------- #
class FlatBytes:
    """Sparse flat byte memory (what c4vm32's bytearray is), 64 KiB pages."""

    def __init__(self):
        self.pages: Dict[int, bytearray] = {}

    def rb(self, a: int) -> int:
        a &= MASK
        p = self.pages.get(a >> PAGE_BITS)
        return p[a & PMASK] if p is not None else 0

    def wb(self, a: int, b: int) -> None:
        a &= MASK
        k = a >> PAGE_BITS
        p = self.pages.get(k)
        if p is None:
            p = self.pages[k] = bytearray(PAGE)
        p[a & PMASK] = b & 0xFF

    def rw(self, a: int) -> int:
        a &= MASK
        o = a & PMASK
        if o <= PAGE - 4:
            p = self.pages.get(a >> PAGE_BITS)
            return int.from_bytes(p[o:o + 4], "little") if p is not None else 0
        return (self.rb(a) | (self.rb(a + 1) << 8) | (self.rb(a + 2) << 16)
                | (self.rb(a + 3) << 24))

    def ww(self, a: int, v: int) -> None:
        a &= MASK
        v &= MASK
        o = a & PMASK
        if o <= PAGE - 4:
            k = a >> PAGE_BITS
            p = self.pages.get(k)
            if p is None:
                p = self.pages[k] = bytearray(PAGE)
            p[o:o + 4] = v.to_bytes(4, "little")
        else:
            for i in range(4):
                self.wb(a + i, (v >> (8 * i)) & 0xFF)

    def write_bytes(self, a: int, data: bytes) -> None:
        for i, b in enumerate(data):
            self.wb(a + i, b)

    def snapshot_nonzero(self) -> Dict[int, bytes]:
        """{page_index: bytes} for pages with any nonzero byte."""
        return {k: bytes(p) for k, p in self.pages.items() if any(p)}


# --------------------------------------------------------------------------- #
# the shim logic: byte ground truth + overlapping composed word cells
# --------------------------------------------------------------------------- #
class ByteCells:
    """cells[c] == little-endian word of bytes c..c+3 (for every touched c).

    ``cells`` may be an externally-owned dict (the torch CAM passes its own
    address->value map so the machine's read path sees these cells);
    ``on_new_key(c)`` is called when a cell key is created (the torch CAM keeps
    its sorted key index current with it)."""

    def __init__(self, cells: Optional[Dict[int, int]] = None,
                 on_new_key: Optional[Callable[[int], None]] = None):
        self.pages: Dict[int, bytearray] = {}
        self.cells: Dict[int, int] = cells if cells is not None else {}
        self.on_new_key = on_new_key
        self.n_word_stores = 0
        self.n_byte_stores = 0
        self.n_cell_refreshes = 0

    # -- byte ground truth --
    def _rb(self, a: int) -> int:
        p = self.pages.get(a >> PAGE_BITS)
        return p[a & PMASK] if p is not None else 0

    def _wb(self, a: int, b: int) -> None:
        k = a >> PAGE_BITS
        p = self.pages.get(k)
        if p is None:
            p = self.pages[k] = bytearray(PAGE)
        p[a & PMASK] = b

    def _compose(self, c: int) -> int:
        o = c & PMASK
        if o <= PAGE - 4:
            p = self.pages.get(c >> PAGE_BITS)
            return int.from_bytes(p[o:o + 4], "little") if p is not None else 0
        return (self._rb(c) | (self._rb((c + 1) & MASK) << 8)
                | (self._rb((c + 2) & MASK) << 16)
                | (self._rb((c + 3) & MASK) << 24))

    def _refresh(self, lo: int, hi: int) -> None:
        """Refresh cells lo..hi (lo = a-3, hi = a+n-1) MODULO 2^32.

        The window wraps: a store at a <= 2 refreshes cells 2^32-3..2^32-1
        (whose 4-byte windows hold bytes 0..2), and a store whose bytes cross
        2^32 refreshes cells 0.. .  (Was: integer range clipped at 0 — defect
        D1 in docs/PROOF_BYTE_MEMORY.md; the modular range is the fix proven
        in jobs bytemem-z3-logic (Z3, full domain) and bytemem-shim-wrapfix
        (exhaustive, <= 3 stores at 2^32-4..3).)"""
        cells = self.cells
        for i in range(hi - lo + 1):
            c = (lo + i) & MASK
            v = self._compose(c)
            if c in cells:
                cells[c] = v
            elif v:                       # absent + zero == ZFOD already
                cells[c] = v
                if self.on_new_key is not None:
                    self.on_new_key(c)
        self.n_cell_refreshes += hi - lo + 1

    # -- the two store kinds --
    def write_word(self, a: int, v: int) -> None:
        a &= MASK
        v &= MASK
        o = a & PMASK
        if o <= PAGE - 4:
            k = a >> PAGE_BITS
            p = self.pages.get(k)
            if p is None:
                p = self.pages[k] = bytearray(PAGE)
            p[o:o + 4] = v.to_bytes(4, "little")
        else:
            for i in range(4):
                self._wb((a + i) & MASK, (v >> (8 * i)) & 0xFF)
        self.n_word_stores += 1
        self._refresh(a - 3, a + 3)

    def write_byte(self, a: int, b: int) -> None:
        a &= MASK
        self._wb(a, b & 0xFF)
        self.n_byte_stores += 1
        self._refresh(a - 3, a)

    def write_bytes(self, a: int, data: bytes) -> None:
        """n byte stores (READ / data init), one refresh sweep."""
        a &= MASK
        n = len(data)
        if not n:
            return
        for i, b in enumerate(data):
            self._wb((a + i) & MASK, b)
        self.n_byte_stores += n
        self._refresh(a - 3, a + n - 1)

    # -- the read the machine performs: ONE cell --
    def read(self, a: int) -> int:
        return self.cells.get(a & MASK, 0)

    # -- audits --
    def check_invariant(self) -> int:
        """Every cell equals its composed bytes, and every address whose 4-byte
        window is nonzero has a cell.  Returns the number of cells checked."""
        for c, v in self.cells.items():
            assert v == self._compose(c), (hex(c), hex(v), hex(self._compose(c)))
        for k, p in self.pages.items():
            if not any(p):
                continue
            base = k << PAGE_BITS
            for o in range(PAGE):
                if p[o]:
                    for c in range(base + o - 3, base + o + 1):
                        assert (c & MASK) in self.cells, hex(c & MASK)
        return len(self.cells)

    def snapshot_nonzero(self) -> Dict[int, bytes]:
        return {k: bytes(p) for k, p in self.pages.items() if any(p)}


# --------------------------------------------------------------------------- #
# replica mixins (pure python) — plug a memory model into the m2/m3 replicas
# --------------------------------------------------------------------------- #
class FlatMemMixin:
    """rw/ww/wb over FlatBytes (set ``self.flat`` before the base __init__)."""

    def rw(self, a):
        return self.flat.rw(a)

    def ww(self, a, v):
        self.flat.ww(a, v)

    def wb(self, a, b):
        self.flat.wb(a, b)

    def _load_data(self, base, data):
        self.flat.write_bytes(base, data)


class ShimModelMixin:
    """rw/ww/wb over ByteCells: reads return ONE cell, exactly like the machine
    (set ``self.bc`` before the base __init__)."""

    def rw(self, a):
        return self.bc.read(a)

    def ww(self, a, v):
        self.bc.write_word(a, v)

    def wb(self, a, b):
        self.bc.write_byte(a, b)

    def _load_data(self, base, data):
        self.bc.write_bytes(base, data)


def make_replicas():
    """Build the replica classes lazily (m2_probe imports the native oracle)."""
    import m2_probe
    import m3_translate_check as M3M

    class ShimModelM2(ShimModelMixin, m2_probe.ReplicaSlotVM):
        """doom-ABI interpreter whose memory is the shim's cell model."""

        def __init__(self, code, data, stack_top=None):
            self.bc = ByteCells()
            super().__init__(code, data, stack_top=stack_top)

        def syscall(self, op, argv):
            if op == m2_probe.READ and argv[0] != 0:
                f = self.files.get(argv[0])
                if f is None:
                    return MASK
                chunk = f.read(argv[2])
                self.bc.write_bytes(argv[1], chunk)
                return len(chunk)
            return super().syscall(op, argv)

    class FlatM2(FlatMemMixin, m2_probe.ReplicaSlotVM):
        """doom-ABI interpreter over plain bytes."""

        def __init__(self, code, data, stack_top=None):
            self.flat = FlatBytes()
            super().__init__(code, data, stack_top=stack_top)

    class FlatM3(FlatMemMixin, M3M.MachineABIReplica):
        """machine-ABI interpreter (translated stream) over plain bytes — the
        lockstep reference for the shimmed machine."""

        def __init__(self, tcode, data, stack_top=0x10000000):
            self.flat = FlatBytes()
            super().__init__(tcode, data, stack_top=stack_top)

    return ShimModelM2, FlatM2, FlatM3


# --------------------------------------------------------------------------- #
# the torch-facing memory object + the machine subclass that feeds it the
# store-width bit
# --------------------------------------------------------------------------- #
def make_machine_classes():
    """Import the shipped package lazily and build the shimmed classes."""
    import torch
    from c4vm_minflop import isa as CIS
    from c4vm_minflop.fp64_whole import (Fp64WholeFullISAVM,
                                         SortedWholeCAMMemory)
    from c4vm_minflop.vm_runtime import one_hot_opcode, NUM_OPS

    class ByteCoherentCAM(SortedWholeCAMMemory):
        """``SortedWholeCAMMemory`` whose WRITE fans out to keep every cell the
        composed little-endian word of the byte ground truth.  ``read`` is the
        parent's, verbatim (one bisect over the sorted live keys)."""

        def __init__(self, B, device, dtype):
            super().__init__(B, device, dtype=dtype)
            self.core = []
            for b in range(B):
                keys = self._key[b]
                self.core.append(ByteCells(
                    cells=self._map[b],
                    on_new_key=(lambda c, keys=keys: bisect.insort(keys, c))))
            # per-lane "this step's store is a BYTE store" (set by the VM's
            # step override from its decode one-hot; False = word store)
            self.byte_lane = [False] * B

        def write(self, addr, val, active):
            a32 = addr.round().to(torch.int64) & MASK
            v32 = val.round().to(torch.int64) & MASK
            act = active > 0.5
            for b in range(self.B):
                if not bool(act[b]):
                    continue
                a = int(a32[b].item())
                v = int(v32[b].item())
                if self.byte_lane[b]:
                    self.core[b].write_byte(a, v)
                else:
                    self.core[b].write_word(a, v)

        # I/O-boundary stores (explicit width; the boundary knows it)
        def io_write_bytes(self, addr, data):
            for b in range(self.B):
                self.core[b].write_bytes(addr, bytes(data))

        def io_write_word(self, addr, v):
            for b in range(self.B):
                self.core[b].write_word(addr, v)

        def bulk_load_pages(self, pages):
            """Seed from {page_index: bytes} (checkpoint start): REPLACE the byte
            ground truth, then build every cell whose window is nonzero.

            The CAM is reset first (pages and cells cleared in place), so the result
            does not depend on what was stored before: run_machine_bc --resume calls
            this on a CAM that build() has already loaded with the data image, and
            the old overlay kept stale cells of data-image windows that are zero in
            the checkpoint (proof job ca-verify-shim-resume-cex; regression
            analysis/speculation_all/soundness_regress/shim_resume.py)."""
            for b in range(self.B):
                core = self.core[b]
                cells = self._map[b]
                core.pages.clear()
                cells.clear()
                self._key[b][:] = []
                for k, blob in pages.items():
                    core.pages[k] = bytearray(blob)
                for k, blob in pages.items():
                    base = k << PAGE_BITS
                    # candidate addresses: every nonzero byte and the 3 before
                    last = base - 4          # no clip: page 0 wraps to 2^32-3
                    for o in range(PAGE):
                        if blob[o]:
                            # modular window (defect D2: was clipped at 0,
                            # so byte 0 never built cells 2^32-3..2^32-1)
                            lo = max(base + o - 3, last + 1)
                            for c in range(lo, base + o + 1):
                                c &= MASK
                                cells[c] = core._compose(c)
                            last = base + o
                self._key[b][:] = sorted(cells.keys())
                self._dirty[b] = False

    class ShimmedFp64VM(Fp64WholeFullISAVM):
        """The shipped fp64 machine + the store-width bit for the shim.  The
        ONLY behavioural addition: before the unchanged step runs, the SC lane
        of the machine's own decode one-hot is copied to ``mem.byte_lane``."""

        def step(self):
            op_f, _imm_f, _in_range = self.code.fetch(self.PC)
            onehot = one_hot_opcode(op_f, NUM_OPS)
            sc = onehot[:, CIS.SC] > 0.5
            self.mem.byte_lane = [bool(sc[b]) for b in range(self.B)]
            return super().step()

    return ByteCoherentCAM, ShimmedFp64VM


# --------------------------------------------------------------------------- #
# the fp32 half-limb machine: same shim, stored in the package's sorted
# (key, value-hi, value-lo) lists so the machine's read is unchanged
# --------------------------------------------------------------------------- #
class _HalfCellMap:
    """dict-like view of one lane of ``HalfLimbCAMMemory``'s sorted cell lists
    (addr32 -> 32-bit value kept as two fp32 16-bit halves).  ByteCells writes
    its composed word cells through this, so every cell the fp32 machine's
    UNCHANGED ``read`` bisects is a composed little-endian word."""

    def __init__(self, cam, b):
        self.cam = cam
        self.b = b

    def _pos(self, c):
        keys = self.cam._srt_key[self.b]
        pos = bisect.bisect_left(keys, c)
        return pos, (pos < len(keys) and keys[pos] == c)

    def __contains__(self, c):
        return self._pos(c)[1]

    def __setitem__(self, c, v):
        cam, b = self.cam, self.b
        pos, found = self._pos(c)
        hi, lo = float((v >> 16) & 0xFFFF), float(v & 0xFFFF)
        if found:
            cam._srt_vhi[b][pos] = hi
            cam._srt_vlo[b][pos] = lo
        else:
            cam._srt_key[b].insert(pos, c)
            cam._srt_vhi[b].insert(pos, hi)
            cam._srt_vlo[b].insert(pos, lo)
            cam._key_dirty[b] = True

    def get(self, c, default=0):
        pos, found = self._pos(c)
        if not found:
            return default
        cam, b = self.cam, self.b
        return (int(cam._srt_vhi[b][pos]) << 16) | int(cam._srt_vlo[b][pos])

    def items(self):
        cam, b = self.cam, self.b
        for k, h, l in zip(cam._srt_key[b], cam._srt_vhi[b], cam._srt_vlo[b]):
            yield k, (int(h) << 16) | int(l)

    def __len__(self):
        return len(self.cam._srt_key[self.b])


def make_machine_classes_fp32():
    """Shimmed classes for the shipped fp32 half-limb package."""
    import torch
    from c4vm_minflop_fp32 import isa as CIS
    from c4vm_minflop_fp32.fp32_limb import (Fp32LimbFullISAVM,
                                             HalfLimbCAMMemory)

    class HalfLimbByteCoherentCAM(HalfLimbCAMMemory):
        """``HalfLimbCAMMemory`` whose WRITE fans out (same rule as the fp64
        shim).  ``read`` is the parent's, verbatim (searchsorted over the
        sorted live keys, value halves returned as fp32)."""

        def __init__(self, B, device):
            super().__init__(B, device)
            self.core = [ByteCells(cells=_HalfCellMap(self, b)) for b in range(B)]
            self.byte_lane = [False] * B

        def write(self, ahi, alo, vhi, vlo, active):
            ah = ahi.round().to(torch.int64)
            al = alo.round().to(torch.int64)
            vh = vhi.round().to(torch.int64)
            vl = vlo.round().to(torch.int64)
            act = active > 0.5
            for b in range(self.B):
                if not bool(act[b]):
                    continue
                a = ((int(ah[b].item()) & 0xFFFF) << 16) | (int(al[b].item()) & 0xFFFF)
                v = ((int(vh[b].item()) & 0xFFFF) << 16) | (int(vl[b].item()) & 0xFFFF)
                if self.byte_lane[b]:
                    self.core[b].write_byte(a, v)
                else:
                    self.core[b].write_word(a, v)

        def io_write_bytes(self, addr, data):
            for b in range(self.B):
                self.core[b].write_bytes(addr, bytes(data))

        def io_write_word(self, addr, v):
            for b in range(self.B):
                self.core[b].write_word(addr, v)

        def bulk_load_pages(self, pages):
            """REPLACE the lane state with {page_index: bytes} (see the fp64 shim:
            pages are cleared first, the cell lists are rebuilt from scratch)."""
            for b in range(self.B):
                core = self.core[b]
                cells = {}
                core.pages.clear()
                for k, blob in pages.items():
                    core.pages[k] = bytearray(blob)
                for k, blob in pages.items():
                    base = k << PAGE_BITS
                    last = base - 4          # no clip: page 0 wraps to 2^32-3
                    for o in range(PAGE):
                        if blob[o]:
                            # modular window (defect D2: was clipped at 0,
                            # so byte 0 never built cells 2^32-3..2^32-1)
                            lo = max(base + o - 3, last + 1)
                            for c in range(lo, base + o + 1):
                                c &= MASK
                                cells[c] = core._compose(c)
                            last = base + o
                keys = sorted(cells)
                self._srt_key[b][:] = keys
                self._srt_vhi[b][:] = [float((cells[k] >> 16) & 0xFFFF) for k in keys]
                self._srt_vlo[b][:] = [float(cells[k] & 0xFFFF) for k in keys]
                self._key_dirty[b] = True

    class ShimmedFp32VM(Fp32LimbFullISAVM):
        """The shipped fp32 machine + the store-width bit (SC lane of its own
        decode one-hot) for the shim; nothing else changes."""

        def step(self):
            op, _ih, _il, _in_range = self._fetch()
            sc = self._one_hot(op, self.NUM_OPS)[:, CIS.SC] > 0.5
            self.mem.byte_lane = [bool(sc[b]) for b in range(self.B)]
            return super().step()

    return HalfLimbByteCoherentCAM, ShimmedFp32VM
