"""bytecam_wrapfix.py — PROPOSED fix for the 2^32 address-wrap defect of
``bytecam.ByteCells`` (docs/PROOF_BYTE_MEMORY.md, defect D1).  Not installed
anywhere; ``bytecam.py`` is unchanged.

Defect: ``ByteCells._refresh(a-3, a+n-1)`` iterates INTEGER addresses and clips
``lo`` at 0, so a store whose bytes or whose overlapping 4-byte windows cross
2^32 leaves stale cells: e.g. ``write_word(0xFFFFFFFD, v)`` writes byte 0 but
never refreshes cell 0 (``read(0)`` returns the old cell; flat memory has the
new byte), and ``write_byte(0, b)`` never refreshes cells 2^32-3..2^32-1.

Fix: refresh the n+3 cells (a-3+i) mod 2^32, i = 0..n+2 (Z3 lemma "ZH ... MODULAR
refresh range, full domain" proves this preserves the invariant for every
store size n <= 2^32-6).
"""
from __future__ import annotations

from bytecam import MASK, ByteCells


class ByteCellsWrapFix(ByteCells):
    def _refresh_mod(self, a: int, n: int) -> None:
        cells = self.cells
        for i in range(n + 3):
            c = (a - 3 + i) & MASK
            v = self._compose(c)
            if c in cells:
                cells[c] = v
            elif v:
                cells[c] = v
                if self.on_new_key is not None:
                    self.on_new_key(c)
        self.n_cell_refreshes += n + 3

    def _refresh(self, lo: int, hi: int) -> None:      # lo = a-3, hi = a+n-1
        self._refresh_mod(lo + 3, hi - lo - 2)
