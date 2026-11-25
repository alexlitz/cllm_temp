# Changelog — llmvm-fp64 (`c4vm_minflop`)

*[draft — AI-written, pending review]*

## Version 3 (prepared 2026-11-25; not uploaded)

**Changed (machine and reference): DIV and MOD are signed.**
* c4.c computes `*sp++ / a` and `*sp++ % a` on signed ints (`old/c4_original.c:514-515`,
  `#define int long long`); the compiler has no unsigned type, so every DIV/MOD it emits is a
  signed int division.  Versions 1-2 divided the two's-complement words as unsigned numbers,
  so `-7 / 2` gave 2147483644.  Version 3 gives C's truncating result (`-3`, remainder `-1`).
* Corners: `x / 0 = x % 0 = 0` (unchanged ISA rule); `INT_MIN / -1 = INT_MIN`,
  `INT_MIN % -1 = 0` (two's-complement wrap; undefined in C).
* Construction: three cells around the unchanged version-2 log-sink divider
  (`fp64_whole.signed_divmod_cells`): sign read + magnitude (`sign_magnitude_cell`), the
  unsigned divider on the magnitudes, sign restore (`sign_restore_cell`, quotient sign =
  `sign_xor_cell`, remainder sign = dividend's).  The unsigned divider's source is
  byte-identical to version 2 (DIV64 applies by source hash).
* References: `isa.sdiv32` / `isa.smod32` in `isa.interpret`, `abi.ref_trace_compiler_abi`,
  `vm_fullisa` (both reference traces and the base long-division cell).
* Behaviour change visible to programs: only DIV/MOD with a negative operand.  None of the
  1,096 corpus programs executes one (scan in the research repository,
  `analysis/signed_divmod/corpus_semantics_scan.py`).
* Files: `isa.py`, `abi.py`, `vm_fullisa.py`, `fp64_whole.py`.


## Version 2 (prepared 2026-11-24/25; not uploaded)

**Changed (machine):**
* SP/BP pointer-wrap cell. `Fp64WholeFullISAVM._step_candidates` passes every SP and BP
  candidate through `_wrap_ptr_candidates`, i.e. `fp_mask(x, 0xFFFFFFFF) = x − 2^32·floor(x/2^32)`.
  * It is the same floor fold as the value channels and uses the same base constant.
  * It adds no stored constant.
  * It sits on the step candidates, so every caller of `_step_candidates` gets the
    wrapped next state: `step()`, the fused verify cell and the graphed verifiers.
* Files: `c4vm_minflop/fp64_whole.py`.

**Changed (wording only, no behaviour change):**
* `c4vm_minflop/cells.py` (`MemoryCAMCell` docstrings) and `c4vm_minflop/vm_runtime.py`
  (module header and memory comment). They now state where memory semantics come from:
  * latest-write-wins and zero-on-miss come from the cell's exact address match and its
    hard select of the newest matching row (0 if none);
  * they do not come from a softmax over stored weights. A literal softmax would average
    duplicate writes and return another row's value on a miss.
* `README.md`:
  * version note;
  * a version-1 vs version-2 results table;
  * the census figure corrected to 217 stored / 444 unrolled (21 distinct values); the
    version-1 card's "567" is withdrawn.

**Unchanged:**
* `system_prompt.c` / `system_prompt.json` (the on-machine compiler);
* the tokenizer files;
* every other module (`diff -rq` against version 1: only the three files above and the
  README differ);
* the import name `c4vm_minflop`.

**Fixed:** the step horizon.
* Version 1 is exact only while |SP|, |BP| ≤ 2^53 − 2^35: proven for the first 524,285
  steps of any program. `ADJ -1; JMP 0` diverges at step 4,194,305.
* Version 2 keeps SP and BP in [0, 2^32). The per-step theorem holds under that invariant
  for all 36 opcodes and composes with no step bound. Instruction fetch and the memory CAM
  remain bounded-exhaustive, as in version 1.
* Research: `docs/FIX_FP64_HORIZON.md`.

**Re-verified on version 2:** see the table in `README.md` and
`tests/v2_regate_2026_11_24.txt`.

## Version 1 (uploaded as `llmvm-fp64`)

The first release. Its card and logs are kept in the research repository at
`hf_release/c4-vm-minflop`.
