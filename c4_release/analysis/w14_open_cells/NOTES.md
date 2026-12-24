# w14 open cells (CPU) — working notes

*[draft — AI-written, pending review]* Not a result doc; the results are in `docs/CHECKLIST_ONNX_BUNDLER_QUINE.md` §11
and in `results/` here. Queue jobs: ids `w14oc-*`, author `wave14-open-cells-cpu`, cwd = frozen worktree
`/home/alexlitz/c4_wt/w14-open-cells-q/c4_release` (`minflop-canonical` ce8a9c65c). Other `w14oc-*` jobs (l5a, isa-depth,
faithful-combat7) belong to another agent: not counted.

## State: COMPLETE (2026-12-24)

All 30 queue records of this task are PROVEN:

| item | jobs | result |
|---|---|---|
| (a) bundlers, whole test_suite_1000, fp64 F + fp32 F | `w14oc-bundlers-{fp64,fp32}-all-{0..7}of8` | 16/16 shards PROVEN; 1,096/1,096 programs on each network |
| (b) mixed bundle on the reference c4 VM | `w14oc-bundle-refvm-mixed-100000` | PROVEN (176/176 tokens, stdout == native, 8,774.8 s) |
| (c) C4-C runtime on the reference c4 VM, sample | `w14oc-c4onnx-refvm-fp64-{100000,100100,100150,100200,101026}` | 5/5 PROVEN (3,141–3,715 s per job) |
| (c) | `w14oc-c4onnx-refvm-mixed-{100100,100150,100200,101026}` | 4/4 PROVEN (7,813–8,807 s) |
| (c) | `w14oc-c4onnx-refvm-fp32-{100100,100150,100200,101026}` | 4/4 PROVEN (8,656–11,211 s) |

The last records landed 2026-12-24 02:38–02:41. Docs: `docs/CHECKLIST_ONNX_BUNDLER_QUINE.md` §11, `docs/COVERAGE_CHECKLIST.md`
§G, `docs/FEATURE_MATRIX.md` (§1 rows 7–8, §3 runtime row, §5, §6 row 40), `docs/TODO_2026_12_21.md` (To do 1–2, the bundler-gate
owner decision). Nothing of this task is running. Regenerate the results with `python3 analysis/w14_open_cells/collect.py --copy`.

Known cosmetic: the reference-VM lines read "None VM steps" (`refvm_run.py` asks `ref_trace_compiler_abi` for a step count it
does not return, `abi.py:274`). The queue was frozen 23:25–23:46:30 on 2026-12-23; wall times of jobs running then include that
pause. Still open after this task: the rest of the corpus on the reference VM (1,091 programs per network; not planned), the 0.5B
C4-C bundler on the reference VM (KILLED_MEMORY at 5 GB; not retried).
