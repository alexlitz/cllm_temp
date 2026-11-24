"""bytecam_wrapfix.py — compatibility alias.

The modular-refresh fix for the 2^32 address-wrap defects of the byte-coherent
CAM view shim (docs/PROOF_BYTE_MEMORY.md, D1 ``ByteCells._refresh`` and D2
``bulk_load_pages``) is now INSTALLED in ``bytecam.py`` itself
(chore/shim-doompage-cleanups): ``ByteCells._refresh`` refreshes the n+3 cells
(a-3+i) mod 2^32, and both ``bulk_load_pages`` build the wrapped windows.

``ByteCellsWrapFix`` is kept as an alias so the proof job that checked the fix
(``analysis/proof_byte_memory.py --part shim-wrapfix``, job
bytemem-shim-wrapfix) still runs — it now checks the installed class.
Regression tests for the two counterexamples: test_bytecam.py.
"""
from __future__ import annotations

from bytecam import ByteCells

ByteCellsWrapFix = ByteCells

__all__ = ["ByteCellsWrapFix"]
