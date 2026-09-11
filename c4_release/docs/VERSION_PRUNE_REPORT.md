# VERSION_PRUNE_REPORT

Branch `prune-versions` (off `minflop-canonical @ 6e1deb15`). Golden untouched
(no neural-model-build-path file modified). All removals are recoverable in git
history (`git show <sha>:<path>` / `git checkout <sha>~1 -- <path>`).

## What was removed (10 files) and why

Every removal was gated by a repo-wide dependency check: a candidate is removed
ONLY if NO kept `.py`, test, or build file imports / path-loads it (doc-`.md`
mentions and source-comment cross-references do NOT count as a live dependency).

### Exploratory example models (8, `examples/`)

| File | Reason removed |
|------|----------------|
| `clever_minflop_optimized.py` | No Python importer anywhere. Superseded by the canonical `clever_minflop_fp32_runtime.py`. |
| `clever_real_softmax_kv_memory.py` | No Python importer. Isolated real-softmax KV memory microbench. |
| `clever_minflop_heap_scale.py` | No Python importer. Heap-scale harness. |
| `clever_doom_microbench.py` | No Python importer. Doom digit-extract wall-clock microbench. |
| `clever_compiled_nnz_kernel.py` | No Python importer. Superseded by kept `clever_compiled_nnz_kernel_native.py` (the nativized follow-on, which is test-covered). |
| `clever_nonzero_table.py` | Its ONLY Python importer was `clever_compiled_nnz_kernel.py` (also removed, deferred in-function import). No kept file imports it. |
| `clever_minparam_alu.py` | No Python importer. Only doc + source-comment references (incl. `opconfig.py` comment, not an import). |
| `clever_honest_attn_realtime.py` | Only importers were the three removed candidates (`clever_minflop_heap_scale`, `clever_minflop_optimized`, `clever_real_softmax_kv_memory`). Zero kept importers. |

### Unreferenced C ONNX runtimes (2, `c4_min/`)

| File | Reason removed |
|------|----------------|
| `onnx_runtime_nibble_selfcontained.c` | Not path-loaded by ANY `.py`/test/build. Only mentioned in sibling `.c` source comments. |
| `onnx_runtime_nibble_allc.c` | Not path-loaded by ANY `.py`/test/build. Only mentioned in `BLOG_REVISION_NOTES.md` (doc). |

## Candidates KEPT (moved out of the prune set — a kept file/test loads them)

| Candidate | KEPT because imported / path-loaded by |
|-----------|----------------------------------------|
| `examples/clever_realtime_model.py` | `examples/clever_realtime_table.py` (KEEP) — `census_total_nonzero`, `N_LAYERS_UNROLLED`, `_cell_nonzero`, `_framing_nonzero` |
| `examples/clever_optimized_realtime.py` | `examples/clever_fp32_fullops.py` + `examples/clever_minflop_layerspec.py` (KEEP) — `RENDER_STEPS`, `RAW_STEPS`, `NarrowShapeModel` |
| `examples/clever_compact_scoring_realtime.py` | `examples/clever_fp32_fullops.py` + `examples/clever_minflop_layerspec.py` (KEEP) + `tools/hostfit_measure.py` — `compact_inter`, `CompactStepLayer` |
| `examples/clever_shallow_radix_realtime.py` | `examples/clever_fp32_fullops.py` + `examples/clever_minflop_layerspec.py` (KEEP) + `tools/hostfit_measure.py` — `summed_isa_depth`, `RADICES`, `_limbs` |
| `examples/clever_compiled_nnz_kernel_native.py` | `examples/test_nnz_kernel_native.py` (TEST) — `import clever_compiled_nnz_kernel_native as K` |
| `c4_min/onnx_runtime_nibble.c` | `onnx_c_driver.py`, `test_onnx_runtime_compact.py`, `test_onnx_runtime_nibble.py`, `selfhost/run_selfhost_feasibility.py`, `selfhost/test_sparse_whole_forward.py` (as `CSRC`/`DENSE_SRC`/`FLOAT_RUNTIME`) |
| `c4_min/onnx_runtime_nibble_fixedpoint.c` | `selfhost/run_selfhost_feasibility.py` (`FP_RUNTIME`), `measure_self_emulation_wall.py` |
| `c4_min/onnx_runtime_nibble_incremental.c` | `selfhost/measure_incremental_speculative.py`, `selfhost/measure_incremental_windowed.py` (`SRC`) |
| `c4_min/onnx_runtime_nibble_sparse.c` | `selfhost/test_sparse_whole_forward.py` (`SPARSE_SRC`, TEST) |
| `c4_min/selfhost/onnx_runtime_c4subset.c` | `test_runtime_c4subset_compiles.py`, `test_runtime_c4subset_run.py`, `test_runtime_coo_c4subset.py`, `measure_coo_c4subset_selfhost.py` (`_RUNTIME`/`_DENSE_RUNTIME`) |
| `c4_min/selfhost/onnx_runtime_coo_c4subset.c` | `test_runtime_coo_c4subset.py`, `measure_coo_c4subset_selfhost.py` (`_COO_RUNTIME`, TEST) |
| `c4_min/selfhost/onnx_runtime_fixedpoint_coo.c` | `selfhost/run_selfhost_feasibility.py` (`FP_RUNTIME_COO`) |

## Pythia-fit tooling fixes (non-removal edits)

1. `examples/clever_fp64_machine_census.py`: `_UNROLLED_DEPTHS["div"]` 7 -> 6
   (stale pre-`§653`-reduction value) to match `examples/c4_census.py::_FP64_DEPTH`
   (`ALU div/mod (§653 log-sink) = 6`). All op depths now agree between the two
   census tools (verified programmatically): add/sub 2, mul 4, div/mod 6,
   bitwise 3, cmp 2, shift 2.
2. `examples/fp64_vs_fp32_census_and_pythia_fit.py`: fixed the `sys.path`
   bootstrap so `from examples.X import ...` resolves when the script is run
   directly (`python examples/fp64_vs_fp32_census_and_pythia_fit.py`) — the
   parent of `examples/` is now put on `sys.path` at import time. Previously it
   raised `ModuleNotFoundError: examples.clever_fp64_machine_census`. The
   stale "div/mod 7" comments were updated to 6 (the numeric `BIND` is derived
   live from `_UNROLLED_DEPTHS`, so the div reduction now propagates into the
   fit verdict automatically).

## Verification (all real runs, post-prune)

- `clever_fp64_whole_runtime.py --div-battery --n 2000` -> DIV L-inf=0 MOD L-inf=0 BYTE-EXACT
- `clever_minflop_fp32_runtime.py --verify` -> whole 31-op + 39-op runtime FP32 byte-exact (reg/mem L-inf=0)
- `c4_census.py` -> runs (fp64-whole N-unrolled 182,784 @ depth 6)
- `fp64_vs_fp32_census_and_pythia_fit.py` -> runs to completion, prints full fit verdict
- `coreutils_on_minflop_cpu.py --util echo` -> byte-exact (reg/mem L-inf=0, stdout==gcc)
- `python -m c4_min._token_pipeline_whole_isa` -> imports + builds sparse model OK (self-check is slow, capped)
- `import examples.clever_vm_fullisa, clever_forwards_realtime, clever_realtime_table, clever_fp32_fullops, clever_realtime_cells, clever_minflop_layerspec` -> all import OK
- `pytest --collect-only c4_min/ examples/` -> 1944 tests collected, ZERO import/collection errors
- `pytest examples/test_nnz_kernel_native.py` -> 1 passed
- `pytest c4_min/test_onnx_runtime_nibble.py` -> 3 passed
- `pytest c4_min/selfhost/test_runtime_c4subset_compiles.py` -> 2 passed

## Note on `test_golden_174ece66_untouched.py`

This test FAILS on this branch — but it is a **PRE-EXISTING** failure inherited
from the consolidation history, NOT caused by this prune. It diffs the base
marker `8fb362f7` against HEAD and flags any golden-build-path file; at the
pre-prune commit `6e1deb15` (before this branch) there are already 299 flagged
build-path files diffing from that marker. This prune touches ZERO
golden-build-path files (`git diff --name-only HEAD` matched against the golden
regex is empty), so the golden neural weights (`174ece66`) are byte-for-byte
intact by construction.
