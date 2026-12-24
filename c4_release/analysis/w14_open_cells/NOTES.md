# w14 open cells (CPU) — working notes for resumption

*[draft — AI-written, pending review]* Not a result doc; the results are in `docs/CHECKLIST_ONNX_BUNDLER_QUINE.md` §11
and in `results/` here. Queue jobs: ids `w14oc-*`, author `wave14-open-cells-cpu`, cwd = frozen worktree
`/home/alexlitz/c4_wt/w14-open-cells-q/c4_release` (`minflop-canonical` ce8a9c65c). Other `w14oc-*` jobs (l5a, isa-depth,
faithful-combat7) belong to another agent: not counted.

## State (2026-12-24 01:40)

| item | jobs | state |
|---|---|---|
| (a) bundlers, whole corpus, fp64 + fp32 | `w14oc-bundlers-{fp64,fp32}-all-{0..7}of8` | **done: 16/16 PROVEN**, 1,096/1,096 on each network |
| (b) mixed bundle on the reference VM | `w14oc-bundle-refvm-mixed-100000` | **done: PROVEN** (8,774.8 s) |
| (c) runtime on the reference VM | `w14oc-c4onnx-refvm-fp64-{100000,100100,100150,100200,101026}` | **done: 5/5 PROVEN** |
| (c) | `w14oc-c4onnx-refvm-mixed-{100100,100150,100200,101026}` | **done: 4/4 PROVEN** |
| (c) | `w14oc-c4onnx-refvm-fp32-{100100,100150,100200,101026}` | 100100 **PROVEN** (01:26); 100150 / 100200 / 101026 **running**, expected ~02:45–02:50 |

## To finish

1. `python3 analysis/w14_open_cells/collect.py --copy` (from `c4_release/` of this worktree) — refreshes the raw result
   files, `queue_records.json` and `results/*.json`.
2. Replace the remaining `WAVE14_` placeholders: `docs/CHECKLIST_ONNX_BUNDLER_QUINE.md` §11.3 (`WAVE14_C_FP32`,
   `WAVE14_C_TABLE` = a per-program table with the verbatim `PROOF_RESULT` lines), `docs/COVERAGE_CHECKLIST.md` §G.1 item 7
   (`WAVE14_C_FP32`).
3. `docs/FEATURE_MATRIX.md`: §1 row 7 fp32 F cell; §3 "ONNX runtime in C4 C" row (fp64 F, fp32 F, mixed F: 5 programs each
   on the reference VM); §5 (pending line, fp64 F / fp32 F / mixed F bullets, a "closed since 2026-12-21" paragraph); §6 row 40
   (COVERAGE §G was stale).
4. `docs/TODO_2026_12_21.md`: To do 1 (done), To do 2 first, second and fourth bullets (done / sample), owner decision
   "extend the bundler gates" (done).
5. Commit; final report. Nothing of this task runs outside the queue.

Known cosmetic: the reference-VM lines read "None VM steps" (`refvm_run.py` asks `ref_trace_compiler_abi` for a step count
it does not return, `abi.py:274`). The queue was frozen 23:25–23:46:30 on 2026-12-23; wall times of jobs running then
include that pause.
