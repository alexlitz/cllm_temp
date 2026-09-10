# MINFLOP_CANONICAL — session consolidation onto ONE post-golden branch

**Branch:** `minflop-canonical` (off `golden-deleted` @ `26970d03`).
**Tip:** `3a037895`. **Date:** 2026-09-10.
**Recoverable, additive-commit only** — no push, no history rewrite, no
`git gc` / prune. The golden stays intact on `hf-release-consolidated`
(`dc59f9d6`) and in this branch's own history (`26970d03`'s parent).

This branch assembles, in ONE place: (a) the surgical golden deletion, and
(b) all keep-worthy session work, then purges dead scratch + stale
golden-only docs.

---

## 1. The DAG that was consolidated

Two independent families fork off old-main `452db860` → golden base
`dc59f9d6` (== `hf-release-consolidated` tip):

```
452db860 (old main)
  │
  ├── 999d38e9  (COREUTILS_ON_MINFLOP_CPU doc)         ← MIN-FLOP family root
  │     ├── coreutils-selfemu-runtime  ddb86322
  │     │     └── coreutils-minflop-cpu 7b0e08e0   (+richer 330L doc)
  │     ├── minflop-lean-alu-fold      c25affa8   (§593 direct-mul + bit-explosion)
  │     │     └── minflop-sorted-kv-read c332a850 (O(log U) sorted-KV read)  ← DEEPEST min-flop tip
  │     └── musl-c4-substrate          987ef271
  │           └── sbase-rollout        d91f92d4   (vendored musl+sbase, pure-stream)  ← DEEPEST sbase tip
  │
  └── dc59f9d6 (golden base = hf-release-consolidated tip)
        ├── golden-deleted             26970d03   (golden surgically removed; base of THIS branch)
        ├── clever-fp64-blogspec-alu   83f0c8b3   (lean BLOG_SPEC fp64 ALU + FP64_MACHINE_FACTS)
        └── fp64-cpu-runtime-u1000     280ed7ba   ← FP64-GPU chain
              └── fp64-gpu-fused       1b31f443   (whole-value datapath, sub-10ms)
                    └── fp64-gpu-sizes 9dc5669e   (== parent of suite tip)
                          └── fp64-gpu-suite 785478c7  (GPU-fused sbase suite + O(n log n) mergesort)
                                ├── census-standard    08aca5e3  (c4_census + census docs)  ← DEEPEST fp64 tip
                                └── c4-transpiler-on-transformer e75de269
                                      └── c4-transpiler-m2 f072fd7e (transpile.c M1-M2)
                                            (c4-transpiler-m4 == f072fd7e — LEFT UNTOUCHED, M4 agent running)
```

Merge-bases verified with `git merge-base` / `--is-ancestor`:
`census-standard` does **not** contain `c4-transpiler-m2` (both fork off
`785478c7`), so the transpiler files were brought in separately.

---

## 2. Route taken — Route A (base off the deleted golden)

`minflop-canonical` was branched off `golden-deleted` (golden already gone,
cleanly, with `GOLDEN_DELETED.md` + import guards). The keep-worthy tips
still each carry the full 301-file golden `neural_vm/`, so a naive
`git merge` would **resurrect** the golden. Instead each family's
**additive** files (docs/ examples/ c4_min/ third_party/ src/) were checked
out by path — never a golden `neural_vm/` / `tools/` / `tests/` file.

### Commit 1 — `1063407d` — assemble keep-worthy work

| Family (tip) | What came in | Latest-best resolution |
|---|---|---|
| fp64-gpu / census (`census-standard`) | fp64 whole-value runtime `clever_fp64_whole_runtime.py`, CPU/GPU-fused coreutils, `c4_census.py`, census/fp64 docs, 2 census tools | census versions win (deployed fp64-whole chain) |
| clever ALU (`clever-fp64-blogspec-alu`) | `CLEVER_FP64_BLOGSPEC_ALU.md` + `FP64_MACHINE_FACTS.md` (clever-only docs) | census's newer `clever_fp64_*.py` win; only the 2 unique docs taken |
| min-flop (`minflop-sorted-kv-read`) | O(log U) sorted-KV read, lean ALU fold, coreutils-on-min-flop-CPU, vanilla/live-head runtime edits, min-flop docs, c4_min runners | brought in EXCEPT `sort.c` + `coreutils_on_minflop_cpu.py` (census's newer versions kept) |
| coreutils-CPU (`coreutils-minflop-cpu`) | richer 330L `COREUTILS_ON_MINFLOP_CPU.md` | this branch's 330L version (vs 179L) |
| sbase/musl (`sbase-rollout`) | vendored **musl 1.2.6** + **sbase** (`third_party/`), `examples/musl_c4`, pure-stream coreutils | `compiler32.py` = census octal/hex-escape fix **+** sbase `__c4_prtf` VARARGS alias (combined by hand — disjoint regions) |
| transpiler (`c4-transpiler-m2`) | `examples/transpiler_m1` + `examples/transpiler_m2` (expr lowerer + `transpile.c` front-end) + M1/M2 docs | additive, no overlap |

**Conflict resolutions.** `clever_minflop_fp32_runtime.py` and
`clever_vm_fullisa.py` were **byte-identical** across census & min-flop (old
main and the fp64 chain had synced the deployed runtime), so no real
conflict. `sort.c` (O(n log n) mergesort, 115L) and
`coreutils_on_minflop_cpu.py` (830L, fp64 CPU-runtime #963) took the census
tip. `compiler32.py` = the golden-base octal/hex-escape lexer (`_read_escape`,
1294L) **plus** the sbase `__c4_prtf` alias, merged by hand.

### Commit 2 — `3a037895` — purge dead scratch + stale docs

---

## 3. Scratch purged (recoverable) — 1,611 files

- **Scratch dirs** (0 kept-work importers; 668 reference the deleted golden):
  `c4_release/{archive,debug_archive,poc,test_archive}/`, root `archive/`,
  `c4_min/archive/`, `docs/archive/`, `tools/archive/` — **1,325 files**.
- **Orphan `_agent_*.py`** (270) + `_agent_*` data sidecars (16) — every
  `_agent_*` **not** in the transitive import-closure of kept work.
- **KEPT** (grep-verified: still imported by kept `c4_min/` tests/runners):
  the 6 `_agent_*` files
  `_agent_cfm_emit_demo`, `_agent_graft_sgd_vm_rl`, `_agent_inline_exact_compose`,
  `_agent_graft_rl_variance_reduction`, `_agent_graft_rl_unprotected`,
  `_agent_sparsevm_qwen05b_fps`; plus **17** `c4_min/_*.py` probe modules that
  are in the kept-test import closure (e.g. `_token_pipeline_*`, `_pf_op_class_progs`,
  `_mandel_src`, `_fp32_blockrun`, `_step_block_skip_*`, `_build_guard`).

Import-closure was computed by BFS over `import` edges from a seed of all
non-scratch, non-`_agent`, non-`_probe` `.py` (863 files → 882 closure). All
534 kept `.py` byte-compile with **0 syntax errors** after the purge.

## 4. Stale golden docs purged (recoverable) — 185 docs

- **71 by filename pattern**: `DERIVE_*`, `PHASE_*`, `L{7,8,9,10,13,14,17,34}_*`,
  `CLEAN_*`, `LAND_*`, `SERECOVER_*`, `STACK0_*`, `OUTPUT_*`, `semantic_spec_*`,
  `PROJECT_*`, `MEMORY_PHASE*`, `SMOKE_MEMORY_*`, `POSITIONAL_INVARIANT_*`,
  `MULTICLUSTER_*`, phase plans, handoffs.
- **114 by content sweep**: ≥3 distinct golden CODE symbols (`vm_step`,
  `unified_compiler`, `compile_full_vm_dynamic`, `FFNRule`,
  `DeclarativeAttentionHeadSpec`, `OUTPUT_LO[` writer-pins, 1096 attribution,
  smoke-cluster, wave-plan) — bug catalogs, campaign summaries, attribution
  reports, DSL/IR design, var/func/expr cluster bugs, dim/slot audits, etc.
- **RESCUED** (mention golden only as an *unchanged tripwire*, describe kept
  min-flop work): `ALL_OPS_MINPARAM`, `MINPARAM_FP32_LIMB_AUDIT`,
  `MINPARAM_HONEST_TOTAL`, and every `CLEVER_*`/`DOOM_*`/`SPARSE_*`/`MINFLOP_*`/
  `CENSUS`/`FP64`/`BLOG`/`STATUS`/`FLAG_REGISTRY`/`RUN_RECIPES`/`PRECISION`/
  `SOLVER`/`PERF_LADDER`/`MANDELBROT`/`CTORTURE`/`TRANSPILER`/`MUSL`/`SBASE`/
  `VANILLA`/`COREUTILS` doc.

### Notes / left-in-place

- **`c4_release/CLAUDE.md` is STALE** — it describes the deleted golden
  declarative compiler (`unified_compiler`, `_isa_golden_hash.py`, the phase
  plan). It is **harness-blocked** from editing and needs the **user's hand**.
- A handful of kept mixed docs (`STATUS.md`, `FLAG_REGISTRY.md`,
  `README_DOCUMENTATION.md`, `DOC_ARCHIVE_MANIFEST_*`) retain **dead links**
  to purged golden docs; left in place (mixed content).
- `examples/golden_0p5b_census.py` + `GOLDEN_0P5B_CENSUS.md` are kept census
  work but are now **dormant** (the tool's one `census()` function builds the
  deleted golden inside its body; the module still imports). Left as named
  census work, like `neural_vm/nibble_bytecode_executor.py` (guarded).

---

## 5. Verification (the post-golden correctness standard) — ALL PASS

Run from the package root `c4_release/`, `PYTHONHASHSEED=0`,
caches on `/media/data`, CPU only (no 108 GB dense load).

1. **Imports resolve** — `c4_min.{isa,oracle,nibble_muldivmod,run_oracle}`,
   `examples.{clever_fp64_whole_runtime,clever_minflop_fp32_runtime,clever_fp32_fullops,clever_vm_runtime}`,
   `src.{compiler32,compiler}`, `import src`, `import neural_vm`
   (`E`/`Opcode`, `verification.symbolic_program`) — all OK.
2. **compiler32 compiles C** — `fib(10)` → **38 code words** via both
   `compile_c` paths; an octal/hex-escape program compiles; the merged
   `__c4_prtf` alias and `_read_escape` lexer both present.
3. **Min-flop byte-exact** —
   `verify_fullisa_limb()` → **`byte_exact=True`, `register_linf=0`,
   `memory_linf=0`**; `echo` and `wc` on the min-flop `Fp32LimbFullISAVM`
   cell are **byte-exact vs `gcc -m32 -std=c90`**; the `c4_min` oracle harness
   **discriminates** MockCorrect (30/30) from MockBuggy (0/30).
4. **`c4_census.py` runs** — exit 0, prints the 5-metric D/R/U/N/K census
   (fp64-whole 21/376/663, fp32-limb 27/453/2391).
5. **Golden gone, shared infra present** — `neural_vm.unified_compiler`,
   `vm_step`, `full_vm_compiler_dynamic`, `src.transformer_vm`,
   `weight_loader` all **absent** (`find_spec = None`; stale `__pycache__`
   removed from the worktree); `neural_vm.{constants,embedding,
   verification.symbolic_program,nibble_bytecode_executor}` all **present**.
6. **Kept test suite** — `tests/test_32bit_exact.py`: **152 passed, 1 failed,
   229 skipped**. The 1 failure (`test_pc_wide_snap_lane_past_2_16`, a
   `nibble_vm._snap_lane` clip assertion) is **PRE-EXISTING** and documented
   in `GOLDEN_DELETED.md` — both the test and `nibble_vm.py` are byte-for-byte
   unchanged from the base branch. No consolidation regression.

---

## 6. Recovery

- Golden: on `hf-release-consolidated` (`dc59f9d6`) and in this branch's
  history at `26970d03`'s parent. E.g.
  `git checkout hf-release-consolidated -- c4_release/neural_vm/vm_step.py`.
- Purged scratch / docs: recoverable from `1063407d`/`26970d03` in history,
  e.g. `git checkout 1063407d -- c4_release/docs/DERIVE_CMP_2026_07_09.md`.
- No push, no history rewrite, no `git gc`/prune, no worktree/branch pruning
  (that is the NEXT task). `c4-transpiler-m4` worktree/branch untouched.
