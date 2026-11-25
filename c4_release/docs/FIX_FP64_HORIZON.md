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

## 4. Proofs (queue, wrapped invariant)

`proof_step.py` now has a mode `C4_FP64_INV=wrapped`. Its state domain is SP, BP in
[0, 2^32). It checks that SP and BP are EQUAL to the reference's (v1 needed only congruence
mod 2^32) and that SP, BP stay in [0, 2^32) after the step, instead of v1's growth bound.

| job | result |
|---|---|
| `fp64h-op-fp64-<OP>`, all 36 opcodes, `C4_FP64_PKG=…-v2` | **36/36 PROVEN** (I/O ops argc 0..7; PRTF 1,818 s) |
| `fp64h-step-selftest` | **PROVEN 7/7** seeded defects rejected, incl. new M6 "pointer-wrap cell removed" on ADJ and ENT |
| `fp64h-units-fp64` (U-POW2, GATE, ALG, MASK, SHIFT64, MUL64, BIT64 on v2) | **PROVEN** |
| DIV64 | the 8 `minparam-div64-s*` verdicts (PROVEN) carry over: `compose_check_v2.py` checks that every cited unit function's source hash is identical in v1 and v2 |
| `fp64h-compose-v2` (`compose_check_v2.py`: all of the above + shard tiling + base case) | **queued** — expected PROVEN: **no step bound** for llmvm-fp64 v2, like fp32 (modulo FETCH/CAM, which stay bounded as for v1) |

Discrimination checks, run locally:
- v1 under the wrapped invariant: ADJ is REFUTED.
- An unwrapped-SP mutation fails the corpus checker at step 1.
- `fp64_horizon_v2.py` on v1 fails at step 1, as it should: it requires exact equality.

## 5. Re-gates (queue TEST jobs, all on `-v2`; still queued when this was written)

| job | what it checks |
|---|---|
| `fp64h-corpus-perstep-s0..3` (`analysis/fp64_horizon/corpus_perstep.py`) | full 1,096 corpus, 4 shards, compared at every step with the shipped reference loop (AST recorder): raw (PC,AX,SP,BP), step count, stdout, exit == expected, all reference memory cells. Local smoke: 8/8 |
| `fp64h-selfhost-{oneliner,ifelse,loop}` | on-machine compiler == host compiler, program exits right |
| `fp64h-selfemu-d2`, `fp64h-selfemu-d3` | `tests/test_selfemu.py --machine` / `--depth3-machine` |
| `fp64h-doom-boot-halt` | `doom_verify.py --boot` 0→HALT (97.55M steps), B=256, 4 workers. Local smoke: 20,000 steps accepted, package path recorded in the JSON |
| `fp64h-x4-long-v2` | `ADJ -1; JMP 0` from boot for 4.4M steps, exact equality at every step (SP crosses 0 at step 2,097,151; v1 diverged at 4,194,305). Local smoke: 3,000 steps |

Verdicts land in `~/c4_runs/proof_queue/done/fp64h-*.json`. Tooling changes:
- `doom_verify.py` records the package and has_wrap_cell, and prints a PROOF_RESULT line.
- `vendor/run_machine.py` takes its package path from `C4_FP64_PKG`. The old path pointed at
  the removed `speculation-all` worktree.

## 6. Memory wording

Edited:
- `MemoryCAMCell` docstrings and the module header in `examples/clever_realtime_cells.py`;
- `examples/clever_vm_runtime.py` (lines ~51 and ~121);
- both vendored into `-v2` (`cells.py`, `vm_runtime.py`) and its README;
- `examples/CLEVER_MINFLOP_HEAP_SCALE.md`: the softmax1+ALiBi CAM is the harness's comparison
  model, the machine's rule is in the resolver code, and a miss gives 0 because no row matches;
- `hf_release/space/app.py` caption.

0.5B text: not touched.

Not edited:
- STATUS_MAP F20 (shared file). Proposed first cell: "Accel memory reads: exact sorted/dict
  lookup; latest-write-wins and 0-on-miss come from the cell's exact match + hard select (no
  softmax over weights)".
- The fp32 package (`release/llmvm-fp32`, `c4vm_minflop_fp32/cells.py`) has the same
  `MemoryCAMCell` docstring. Re-vendoring it from this branch picks up the fix.

## 7. For the frames agent (feat/minparam-35byte-frames)

The v2 rule is: every SP/BP next-state is folded mod 2^32 (PSH/JSR/ENT −4, pops +4, ADJ
+4·imm, ENT −4·imm, LEV BP+8; BP from ENT = wrapped SP−4).
- Your `c4_min/minparam_frames/fp64.py` already passes the SP candidates through `wrap32`
  (`SPM4/SPP4/SPENT/SPADJ/SPLEV`).
- Please confirm that BP's ENT path takes the wrapped value.
- Please run the wrapped-invariant step proof (`C4_FP64_INV=wrapped`) on your cell version.

## 8. Proposed shared-doc text (not applied)

- FEATURE_MATRIX, fp64 Proofs: "per-step theorem by Z3 symbolic execution modulo unit
  lemmas; **v2 (c4-vm-minflop-v2, SP/BP wrap): no step bound** (36/36 per-op lemmas
  PROVEN under the wrapped invariant); shipped v1: first 524,285 steps."
- STATUS_MAP F14: "FIXED in v2 (fix/fp64-horizon): SP/BP pointer-wrap cell; v1 package
  unchanged until swapped."
