"""bytecell.py — BYTE-ADDRESSED memory as a DESIGNED CELL of the fp64 machine.

Variant of the shipped fp64 min-param machine (``hf_release/c4-vm-minflop``,
imported, not modified) whose memory is byte-addressed inside the machine's own
CAM mechanism, replacing the driver-side shim of
``c4_min/doom_minparam/bytecam.py``:

  * the store table holds one row per BYTE: (byte address, byte value);
  * a WORD store (SI / PSH / JSR / ENT) is decomposed by the datapath into its
    4 little-endian bytes and appends 4 rows at a, a+1, a+2, a+3;
  * a BYTE store (SC) appends 1 row; rows 1..3 are switched off by the SC lane
    of the machine's own decode one-hot;
  * a WORD read (LI, the pop, LEV's two frame reads) is 4 CAM reads at
    a..a+3 composed by place value 1, 2^8, 2^16, 2^24; LC uses the low byte;
  * latest-write-wins and zero-fill-on-demand hold PER BYTE.

Three pieces:

  ByteMemoryCAMCell  the designed cell (torch module with Parameters and a
                     ``count_nonzero`` footprint in the census's convention).
                     Its per-byte read IS ``MemoryCAMCell.read`` from the
                     census (nibble-match attention, last-occurrence select).
  ByteRowMemory      the memory object the machine uses.  Runtime shortcut:
                     a sparse byte store (64 KiB pages).  With ``audit=True``
                     it also keeps the append-only row log and evaluates EVERY
                     read and EVERY store decomposition through the cell,
                     raising on any difference from the shortcut.
  make_vm_class()    ``ByteAddrFp64VM``: the shipped ``Fp64WholeFullISAVM`` with
                     this memory, the SC-lane width bit, and a width-aware I/O
                     boundary shim.

Nothing here keeps composed word cells and nothing fans a store out to
neighbouring addresses: the only state is the byte rows.
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
C4R = os.path.abspath(os.path.join(HERE, "..", ".."))
REPO = os.path.abspath(os.path.join(C4R, ".."))
if "c4vm_minflop" not in sys.modules:
    sys.path.insert(0, os.path.join(REPO, "hf_release", "c4-vm-minflop"))
if C4R not in sys.path:
    sys.path.insert(0, C4R)

from examples.clever_realtime_cells import MemoryCAMCell  # noqa: E402

MASK = 0xFFFFFFFF
PAGE_BITS = 16
PAGE = 1 << PAGE_BITS
PMASK = PAGE - 1
DT = torch.float64


# --------------------------------------------------------------------------- #
# the designed cell
# --------------------------------------------------------------------------- #
class ByteMemoryCAMCell(MemoryCAMCell):
    """Byte-addressed CAM cell.

    READ   byte(q)  = MemoryCAMCell.read over the byte rows (8 nibble-match
                      lanes, temperature, last-occurrence select, ZFOD 0).
           word(q)  = sum_k place[k] * byte((q + offset[k]) mod 2^32), k=0..3.
    WRITE  decompose: x_0 = v, x_{k+1} = floor(x_k / 256),
                      byte_k = x_k - 256 * x_{k+1}        (exact in fp64)
           rows k=0..3 at address (a + offset[k]) mod 2^32;
           row_active_0 = wact, row_active_k = wact * (1 - SC) for k=1..3.
    """

    def __init__(self, dtype=DT, temp=40.0):
        super().__init__(dtype=dtype, temp=temp)
        P = lambda v: torch.nn.Parameter(torch.tensor(v, dtype=dtype),  # noqa: E731
                                         requires_grad=False)
        self.place = P([1.0, 256.0, 65536.0, 16777216.0])    # the 4 value heads
        self.offset = P([0.0, 1.0, 2.0, 3.0])                 # query / row address
        self.inv256 = P(1.0 / 256.0)                          # decompose: in
        self.neg256 = P(-256.0)                               # decompose: out
        self.gate = P([1.0, -1.0])                            # (wact, SC lane)

    # -- read --
    def read_bytes4(self, store_addrs, store_vals, q: int) -> torch.Tensor:
        """The 4 byte heads at q..q+3 -> (4,) int64."""
        qs = (torch.tensor(float(q), dtype=self.dtype) + self.offset)
        qs = qs - 4294967296.0 * torch.floor(qs / 4294967296.0)      # mod 2^32
        if store_addrs.shape[0] == 0:
            return torch.zeros(4, dtype=torch.int64)                 # sink only
        return self.read(store_addrs, store_vals, qs)

    def read_word(self, store_addrs, store_vals, q: int) -> int:
        b = self.read_bytes4(store_addrs, store_vals, q).to(self.dtype)
        return int((self.place * b).sum().item())

    # -- write --
    def decompose(self, v: int) -> List[int]:
        x = torch.tensor(float(v & MASK), dtype=self.dtype)
        out = []
        for _ in range(3):
            nx = torch.floor(x * self.inv256)
            out.append(int((x + self.neg256 * nx).item()))
            x = nx
        out.append(int(x.item()))
        return out

    def row_addresses(self, a: int) -> List[int]:
        qs = torch.tensor(float(a & MASK), dtype=self.dtype) + self.offset
        qs = qs - 4294967296.0 * torch.floor(qs / 4294967296.0)
        return [int(x) for x in qs.tolist()]

    def row_active(self, wact: float, sc: float) -> List[float]:
        hi = self.gate[0].item() * wact + self.gate[1].item() * sc   # wact AND NOT sc
        hi = 1.0 if hi > 0.5 else 0.0
        return [float(wact), hi, hi, hi]

    # -- footprint, census convention (one shared head, applied per access) --
    def count_nonzero(self):
        return {
            "match_lanes(8 nibble)": int((self.match_lanes != 0).sum()),
            "match_temp": 1,
            "value_place(4 byte heads)": int((self.place != 0).sum()),
            "query_offset(+1,+2,+3)": int((self.offset != 0).sum()),
            "decompose(1/256 in; +1,-256 out)": 3,
            "width_gate(+wact,-SC)": int((self.gate != 0).sum()),
        }

    def count_nonzero_untied(self):
        """Every instance counted separately (4 read heads, 3 decompose rounds,
        3 gated rows, read and write address offsets)."""
        return {
            "match_lanes+temp x 4 heads": 4 * (int((self.match_lanes != 0).sum()) + 1),
            "value_place": 4,
            "query_offset(read)": 3,
            "row_offset(write)": 3,
            "decompose x 3 rounds": 9,
            "width_gate x 3 rows": 6,
        }


# --------------------------------------------------------------------------- #
# one lane of byte memory: the runtime shortcut (+ optional cell audit)
# --------------------------------------------------------------------------- #
class _Lane:
    def __init__(self, cell: Optional[ByteMemoryCAMCell], audit: bool):
        self.pages: Dict[int, bytearray] = {}
        self.cell = cell
        self.audit = audit
        self.n_word_stores = 0
        self.n_byte_stores = 0
        self.n_rows = 0                 # byte rows appended
        self.n_word_reads = 0
        self.n_audited_reads = 0
        self.n_audited_stores = 0
        # compatibility with the shim harness' result fields
        self.n_cell_refreshes = 0
        if audit:
            self._cap = 1 << 12
            self._ra = torch.zeros(self._cap, dtype=torch.float64)   # row addresses
            self._rv = torch.zeros(self._cap, dtype=torch.float64)   # row byte values

    # -- shortcut --
    def rb(self, a: int) -> int:
        p = self.pages.get(a >> PAGE_BITS)
        return p[a & PMASK] if p is not None else 0

    def _wb(self, a: int, b: int) -> None:
        k = a >> PAGE_BITS
        p = self.pages.get(k)
        if p is None:
            p = self.pages[k] = bytearray(PAGE)
        p[a & PMASK] = b

    def _rw_shortcut(self, a: int) -> int:
        o = a & PMASK
        if o <= PAGE - 4:
            p = self.pages.get(a >> PAGE_BITS)
            return int.from_bytes(p[o:o + 4], "little") if p is not None else 0
        return (self.rb(a) | (self.rb((a + 1) & MASK) << 8)
                | (self.rb((a + 2) & MASK) << 16) | (self.rb((a + 3) & MASK) << 24))

    # -- row log (audit only) --
    def _append_row(self, a: int, b: int) -> None:
        if self.n_rows == self._cap:
            self._cap *= 2
            for name in ("_ra", "_rv"):
                t = torch.zeros(self._cap, dtype=torch.float64)
                t[:self.n_rows] = getattr(self, name)[:self.n_rows]
                setattr(self, name, t)
        self._ra[self.n_rows] = float(a)
        self._rv[self.n_rows] = float(b)

    # -- the read the machine performs: 4 byte heads composed --
    def rw(self, a: int) -> int:
        a &= MASK
        v = self._rw_shortcut(a)
        self.n_word_reads += 1
        if self.audit:
            n = self.n_rows
            c = self.cell.read_word(self._ra[:n], self._rv[:n], a)
            if c != v:
                raise AssertionError(
                    f"cell != shortcut at word read {a:#x}: cell {c:#x} shortcut {v:#x} "
                    f"({n} rows)")
            self.n_audited_reads += 1
        return v

    # -- the two store kinds --
    def ww(self, a: int, v: int) -> None:
        a &= MASK
        v &= MASK
        bs = [(v >> (8 * i)) & 0xFF for i in range(4)]
        addrs = [(a + i) & MASK for i in range(4)]
        if self.audit:
            assert self.cell.decompose(v) == bs, (hex(v), self.cell.decompose(v), bs)
            assert self.cell.row_addresses(a) == addrs
            assert self.cell.row_active(1.0, 0.0) == [1.0, 1.0, 1.0, 1.0]
            for x, b in zip(addrs, bs):
                self._append_row(x, b)
                self.n_rows += 1
            self.n_audited_stores += 1
        else:
            self.n_rows += 4
        for x, b in zip(addrs, bs):
            self._wb(x, b)
        self.n_word_stores += 1

    def wb(self, a: int, b: int) -> None:
        a &= MASK
        b &= 0xFF
        if self.audit:
            assert self.cell.decompose(b)[0] == b
            assert self.cell.row_active(1.0, 1.0) == [1.0, 0.0, 0.0, 0.0]
            self._append_row(a, b)
            self.n_audited_stores += 1
        self.n_rows += 1
        self._wb(a, b)
        self.n_byte_stores += 1

    # -- audits / harness compatibility --
    def snapshot_nonzero(self) -> Dict[int, bytes]:
        return {k: bytes(p) for k, p in self.pages.items() if any(p)}

    def check_invariant(self) -> int:
        """Number of nonzero bytes held.  There is no derived state to check
        (the bytes ARE the store); with audit on, every read was already checked
        against the cell."""
        return sum(sum(1 for x in p if x) for p in self.pages.values())


# --------------------------------------------------------------------------- #
# the torch-facing memory object
# --------------------------------------------------------------------------- #
class ByteRowMemory:
    """Drop-in for the machine's ``self.mem``: ``read(addr)`` returns the word
    composed from 4 byte reads; ``write(addr, val, active)`` appends 4 byte rows
    (or 1 when ``byte_lane[b]`` — the SC decode lane — is set)."""

    def __init__(self, B: int, device, dtype=DT, audit: bool = False):
        self.B = B
        self.device = device
        self.dtype = dtype
        self.cell = ByteMemoryCAMCell(dtype) if audit else None
        self.core = [_Lane(self.cell, audit) for _ in range(B)]
        self.byte_lane = [False] * B

    def read(self, query_addr: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(self.B, dtype=self.dtype, device=self.device)
        q = query_addr.round().to(torch.int64) & MASK
        for b in range(self.B):
            out[b] = float(self.core[b].rw(int(q[b].item())))
        return out

    def write(self, addr: torch.Tensor, val: torch.Tensor, active: torch.Tensor):
        a32 = addr.round().to(torch.int64) & MASK
        v32 = val.round().to(torch.int64) & MASK
        act = active > 0.5
        for b in range(self.B):
            if not bool(act[b]):
                continue
            a = int(a32[b].item())
            v = int(v32[b].item())
            if self.byte_lane[b]:
                self.core[b].wb(a, v)
            else:
                self.core[b].ww(a, v)

    # I/O-boundary stores: the boundary states the width
    def io_write_bytes(self, addr: int, data: bytes) -> None:
        for b in range(self.B):
            for i, x in enumerate(bytes(data)):
                self.core[b].wb(addr + i, x)

    def io_write_word(self, addr: int, v: int) -> None:
        for b in range(self.B):
            self.core[b].ww(addr, v)

    def bulk_load_pages(self, pages: Dict[int, bytes]) -> None:
        """Checkpoint start: seed the byte store (no rows are logged, so this
        is refused under audit)."""
        for b in range(self.B):
            assert not self.core[b].audit, "seeded starts cannot be cell-audited"
            for k, blob in pages.items():
                self.core[b].pages[k] = bytearray(blob)


# --------------------------------------------------------------------------- #
# the machine
# --------------------------------------------------------------------------- #
def make_vm_class():
    import c4vm_minflop.vm_fullisa as VF
    from c4vm_minflop import isa as CIS
    from c4vm_minflop.fp64_whole import Fp64WholeFullISAVM
    from c4vm_minflop.vm_runtime import one_hot_opcode, NUM_OPS

    class _ByteShim:
        """The I/O boundary's view of memory, with explicit store width."""

        def __init__(self, vm):
            self.vm = vm

        def load_int(self, addr, nbytes):
            w = self.vm.mem.core[0].rw(int(addr) & MASK)
            return w & (0xFF if nbytes == 1 else MASK)

        def store_int(self, addr, val, nbytes):
            if nbytes == 1:
                self.vm.mem.io_write_bytes(int(addr) & MASK, bytes([int(val) & 0xFF]))
            else:
                self.vm.mem.io_write_word(int(addr) & MASK, int(val) & MASK)

    class ByteAddrFp64VM(Fp64WholeFullISAVM):
        """The shipped fp64 machine with byte-addressed memory.

        Differences from the parent, all in this class:
          * ``self.mem`` is a ``ByteRowMemory``;
          * each step copies the SC lane of the decode one-hot to the memory's
            row gate (rows 1..3 off for a byte store);
          * the I/O boundary uses a width-aware shim (the parent's shim drops
            the byte/word distinction).
        """

        def __init__(self, code, B=1, device="cpu", mask=MASK, files=None,
                     stdin_bytes=b"", neural_stdin=True, audit=False):
            super().__init__(code, B=B, device=device, mask=mask, files=files,
                             stdin_bytes=stdin_bytes, mem_init=None,
                             neural_stdin=neural_stdin)
            self.mem = ByteRowMemory(B, self.device, self.dtype, audit=audit)

        def step(self):
            op_f, imm_f, in_range = self.code.fetch(self.PC)
            onehot = one_hot_opcode(op_f, NUM_OPS)
            sc = onehot[:, CIS.SC] > 0.5
            self.mem.byte_lane = [bool(sc[b]) for b in range(self.B)]
            op_i = int(op_f[0].round().item())
            if (in_range[0] <= 0.5) or bool(self.halted[0]) \
                    or (op_i not in VF.IO_SYSCALL_OPS):
                return super().step()
            # I/O syscall: the parent's boundary branch with the width-aware shim
            ax = int(self.AX[0].round().item()) & MASK
            imm = int(imm_f[0].round().item()) & MASK
            sp = [int(self.SP[0].round().item())]
            shim = _ByteShim(self)

            def pop():
                v = shim.load_int(sp[0], 4)
                sp[0] += 4
                return v
            new_ax = self.io.dispatch(op_i, ax, imm, shim, pop)
            z = lambda v: torch.full((self.B,), float(v), dtype=self.dtype,  # noqa: E731
                                     device=self.device)
            self.AX = z(new_ax)
            self.SP = z(sp[0])
            self.PC = self.PC + 1.0
            self.syscalls_hit.add(CIS.NAMES[op_i])

    return ByteAddrFp64VM


# --------------------------------------------------------------------------- #
# census delta
# --------------------------------------------------------------------------- #
def census_delta() -> dict:
    """The byte cell's footprint against the shipped census (same script, same
    convention: the CAM is one shared head, stored once)."""
    from examples import clever_fp64_machine_census as CEN
    base = CEN.whole_machine_census()
    old = MemoryCAMCell(DT)
    new = ByteMemoryCAMCell(DT)
    old_pos = sum(old.count_nonzero().values())
    new_pos = sum(new.count_nonzero().values())
    untied = sum(new.count_nonzero_untied().values())
    vals = {round(float(v), 12) for p in new.parameters()
            for v in p.detach().flatten().tolist() if v != 0}
    new_vals = sorted(vals - set(base.distinct_values))
    return dict(
        baseline=dict(distinct=base.distinct, stored=base.looped_positions,
                      unrolled=base.unrolled_positions),
        memory_cell_positions=dict(shipped=old_pos, byte_cell=new_pos,
                                   byte_cell_untied=untied),
        byte_cell_breakdown=new.count_nonzero(),
        byte_cell_untied_breakdown=new.count_nonzero_untied(),
        with_byte_cell=dict(
            stored=base.looped_positions - old_pos + new_pos,
            unrolled=base.unrolled_positions - old_pos + new_pos,
            unrolled_untied=base.unrolled_positions - old_pos + untied,
            distinct=base.distinct + len(new_vals)),
        new_distinct_values=new_vals)


if __name__ == "__main__":
    import json
    print(json.dumps(census_delta(), indent=1))
