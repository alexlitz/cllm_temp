# Changelog — llmvm-fp32 (`c4vm_minflop_fp32`)

*[draft — AI-written, pending review]*

## Version 2 (prepared 2026-11-25; not uploaded)

**Changed (machine and reference): DIV and MOD are signed** (c4.c semantics; see the
llmvm-fp64 version-3 changelog for the reasoning and the corners: x/0 = x%0 = 0,
INT_MIN/-1 = INT_MIN, INT_MIN%-1 = 0).
* Construction: `Fp32LimbFullISAVM._sdivmod_halves` = `sign_magnitude_halves` (sign = bit 31,
  magnitude by the half-limb borrow subtractor) x2, the unchanged unsigned half-limb long
  division `_divmod_halves`, `sign_restore_halves`.  Every intermediate is a half < 2^17.
  SHR still uses the unsigned `_divmod_halves`.
* References: `isa.sdiv32` / `isa.smod32` (`isa.py`, `abi.py`, `vm_fullisa.py`).
* Files: `isa.py`, `abi.py`, `vm_fullisa.py`, `fp32_limb.py`.

## Version 1 (uploaded as `llmvm-fp32`)

The first release.
