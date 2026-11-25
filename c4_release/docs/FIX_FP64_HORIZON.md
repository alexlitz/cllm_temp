# Fix: llmvm-fp64 step horizon (SP/BP wrap) and fp64/fp32 memory wording

*[draft — AI-written, pending review]*

Branch `fix/fp64-horizon-and-wording` (off `minflop-canonical` at `8bbfaba0`). Nothing was
pushed; no Hugging Face or GitHub action. The shipped package `hf_release/c4-vm-minflop` is
unchanged; the fix is a new package version `hf_release/c4-vm-minflop-v2`.

## 1. The defect

`docs/PROOF_MINPARAM_COMPOSED_STEP.md`: the fp64 machine kept SP and BP as unbounded fp64
integers (congruent mod 2^32 to the reference, not equal). The reference
(`abi.ref_trace_compiler_abi`, c4.c at 32-bit words) masks every SP/BP update with
`& 0xFFFFFFFF`. So the step theorem held only for |SP|,|BP| <= 2^53 - 2^35, giving a proven
horizon of 524,285 steps from boot, and `ADJ -1; JMP 0` diverged at step 4,194,305 (queue
`minparam-x4-long`, REFUTED). The fp32 machine wraps every register half and has no bound.

## 2. The fix: an SP/BP pointer-wrap cell

`examples/clever_fp64_whole_runtime.py` (vendored to `c4vm_minflop/fp64_whole.py`):
`Fp64WholeFullISAVM._step_candidates` now passes every SP and BP candidate through
`_wrap_ptr_candidates`, which applies `fp_mask(x, 0xFFFFFFFF)` = `x - 2^32*floor(x/2^32)`.
That is the same floor fold every value channel already uses, with the same base constant
(`value_fold_base`, already in the census's 8 framing scalars). It adds no stored constant
and costs one fold per distinct candidate tensor per step.

- With SP, BP in [0, 2^32) before a step, every candidate is in [-2^34-8, 2^32+2^34], so
  the fold is exact and SP, BP stay in [0, 2^32). By induction there is no step bound.
- For every state whose SP/BP stay in [0, 2^32), the fold is the identity. That covers
  every program the gates run, so behaviour there is unchanged (the gates below check this).
- The wrap sits on the candidates, not after the commit. So every caller of
  `_step_candidates` gets the same wrapped next state:
  - `CleverVM.step` (also called directly by the Doom lane verifier);
  - the fused and graphed verify cells: `Fp64FusedVerifyCell`, `tier2_core.GraphFp64VM`,
    `specdecode/graph_verify.py`.
- Base classes `CleverVM` / `FullISACleverVM` are untouched, so the 8-bit runtime and the
  fp32 machine are unchanged.
- I/O steps (`FullISACleverVM.step` intercept) do not change SP under the compiler ABI: the
  arguments are read by index and not popped. The generic `NeuralIO` pop path can leave SP
  at most 4·argc above 2^32 for one step, and the next non-I/O step wraps it. That path is
  not in the theorem's domain, which is the compiler ABI.

Speed: `run_c` on fib(12) (8,379 steps), same loaded host, back to back: v1 238 steps/s, v2
238 steps/s.

## 3. New package version (proposed swap)

`hf_release/c4-vm-minflop-v2` = a copy of `c4-vm-minflop` regenerated with its own
`tools/vendor.py` from the branch's research sources. `diff -rq` against v1: only
`c4vm_minflop/{fp64_whole.py, vm_runtime.py, cells.py}` and `README.md` differ.
`system_prompt.json` and the tokenizer files are byte-identical. The import name is still
`c4vm_minflop`.

**Proposed swap (owner decision):** replace `hf_release/c4-vm-minflop` with `-v2` (directory
rename) and upload as the next revision of `llmvm-fp64`. Until then, the shipped package and
every number quoted for it keep the 524,285-step bound.

PENDING_RESULTS
