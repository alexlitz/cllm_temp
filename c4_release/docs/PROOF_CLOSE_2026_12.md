# Closing the open proof and coverage items (2026-12)

*[draft — AI-written, pending review]*

Branch `proof/close-open-2026-12` (off `minflop-canonical` 35d78334). Queue jobs run from the
frozen snapshot `/home/alexlitz/c4_wt/proof-close-q1` (commit `3643c16bd`). Queue records are in
`~/c4_runs/proof_queue/done/<id>.json`, logs in `logs/<id>.log`. No earlier verdict is relabelled:
a failed job keeps its record, and only a re-run under a new id can pass.

## 1. fp32 frame-network DIV/MOD step core

**Diagnosis.** `fdoom-fp32-stepcore-z3-divmod` (Doom variant `8b5d4fe1`, 2,511 s) and
`sdm-frames-fp32-stepcore-divmod` (signed build `997d312c`, 3,087 s) failed at the same query.
The key cells, the byte cells, the magnitude cells, all 32 long-division rounds and every
float-exactness side obligation had already passed. The failing query was the first assembly
goal, `assembly (signs 0,0)`, which hit Z3's 900 s per-query timeout. The negative controls were
refuted, as they should be. In both logs the status is `unknown`, not a counterexample.

That goal stated the signed result with integer div/mod over the 32-term quotient sum:
`(M − qv) % M`, then `% 65536` and `/ 65536`, even in the sign case with no negation. That made
it nonlinear integer arithmetic over 32 free bits. The unsigned build's goal (`qlo`, `qhi` as
linear sums) never had this problem.

**Fix (the query, not the claim)** in `proofs/check_alu.py::check_div32`, commit `3643c16bd`:

* Each lane's goal is now linear. `neg_halves(lo, hi)` gives the 16-bit halves of
  `(2^32 − (lo + 2^16 hi)) mod 2^32` by cases (`lo == 0`, `hi == 0`).
  `neg_halves_identity` proves once, over all halves, that these equal the div/mod form.
* Each of the 4 lanes (`DIV_lo/hi`, `MOD_lo/hi`) is proven per sign case (4) and per b-case
  (`b == 0` / `b ≠ 0`). Under a fixed b-case the `div_zero` gate is constant.
* There is a new in-proof negative control: in the sign cases with exactly one negative operand,
  `DIV_lo == un-negated quotient` must come back as a counterexample.
* `--div-parts` runs a subset of the sub-proofs for smoke tests. A subset run always prints
  INCONCLUSIVE.

Local smoke, assembly only (all 4 sign cases × 2 b-cases × 4 lanes, plus side obligations,
120 s per-query timeout): signed build 246 s and Doom variant 348 s, all proven.

| job | claim | verdict | date |
|---|---|---|---|
| `fdoom-fp32-stepcore-z3-divmod` | Doom fp32 `8b5d4fe1` DIV, MOD == signed reference, all 32-bit inputs | **INCONCLUSIVE** (assembly timeout) | 2026-12-17 |
| `sdm-frames-fp32-stepcore-divmod` | signed fp32 `997d312c` DIV, MOD == c4.c signed division | **INCONCLUSIVE** (assembly timeout) | 2026-12-17 |
| `fdoom-fp32-stepcore-z3-div-r2` | as above, DIV, with negative controls | **PROVEN** (409 s; DIV 353 s; negative controls refuted) | 2026-12-17 |
| `fdoom-fp32-stepcore-z3-mod-r2` | as above, MOD | **PROVEN** (346 s) | 2026-12-17 |
| `sdm-frames-fp32-stepcore-div-r2` | signed build, DIV, with negative controls | **PROVEN** (959 s; negative controls refuted) | 2026-12-17 |
| `sdm-frames-fp32-stepcore-mod-r2` | signed build, MOD | **PROVEN** (950 s) | 2026-12-17 |
| `fdoom-fp32-stepcore-z3-nodiv` | Doom fp32: the 38 other opcodes | **PROVEN** (3,823 s; timeout lowered 28,800 → 10,800 s in pending to schedule it) | 2026-12-17 |
| `sdm-frames-fp32-stepcore-nodiv` | signed fp32: 28 other opcodes | **PROVEN** (2,381 s) | 2026-12-17 |
| `fdoom-fp64-stepcore-z3` | Doom fp64 `cc937c27`: 40 opcodes, signed DIV/MOD | **PROVEN** (512 s) | 2026-12-17 |
| `sdm-frames-fp64-stepcore` | signed fp64: 30 opcodes | **PROVEN** (388 s) | 2026-12-17 |

The other fdoom/sdm-frames proofs and gates named in the task were already complete:

| job(s) | verdict |
|---|---|
| `fdoom-{fp64,fp32}-embed-unembed-exh`, `-heads`, `-unbounded-check`, `fdoom-fp64-recip-bound` | PROVEN 7/7 |
| `fdoom-{fp64,fp32}-c1096-{0..3}of4` | PASS 1,096/1,096 each (2,819,436 tokens) |
| `fdoom-{fp64,fp32}-battery` | PASS 1,334/1,334 each |
| `fdoom-{fp64,fp32}-c88-row{16773216,2147483653,1099511627783}` | PASS 88/88 each |
| `fdoom-{fp64,fp32}-iosets-tool` | PASS 6/6 each |
| `fdoom-{fp64,fp32}-io-gate-r2` | PASS 1/1 each (the r1 runs were KILLED_MEMORY; records kept) |
| `fdoom-{fp64,fp32}-batchu-c88-{0..3}of4` | PASS 88/88 each |
| `sdm-frames-{fp64,fp32}-{heads,embed-unembed,battery,c1096-*of8}`, `sdm-frames-fp64-recip` | PROVEN / PASS (all) |

## 2. Mixed-precision machine step (`rt2-mixed-step-z3`)

The unsharded job TIMED OUT at 7,200 s. Its record is kept. The four shards all passed:

| job | opcodes | verdict | wall |
|---|---|---|---|
| `rt2-mixed-step-z3-s0of4` | 0,4,8,…,32 | **PROVEN** 43/43 cases | 20 s |
| `rt2-mixed-step-z3-s1of4` | 1,5,9,…,33 | **PROVEN** 43/43 (PRTF argc 7: 1,521 s) | 1,574 s |
| `rt2-mixed-step-z3-s2of4` | 2,6,…,30,38 | **PROVEN** 43/43 | 20 s |
| `rt2-mixed-step-z3-s3of4` | 3,7,…,31,39 | **PROVEN** 43/43 | 20 s |
| `rt2-mixed-units` | MIXMUL, MIXDIV, MIXSHR, FOLD (part (1) of the original claim) | **PROVEN** | 5 s |

Together these cover the original claim: every opcode 0..39 except 34..37, all control cases,
I/O argc 0..7. The proof is modulo the unit lemmas listed in the job lines.

**Summation order.** `symtorch` executes the shipped step source. It gives every
floating-point operation its exact result and discharges a representability obligation for it.
The scope is:

* **Reductions (`.sum`): any order.** `SymV.sum` accepts a reduction only if at most one addend
  is non-zero, or every addend is a proven integer and the sum of absolute values fits in
  2^p. In both cases every partial sum of every order is exact.
* **Explicit chains of binary operations (`a + b + c` in the source): the code's order only.**
  PyTorch eager runs them as written. A graph compiler or exporter that reassociates them
  (`torch.compile`, ONNX fusion) is outside the proof.
* The unit lemmas (MUL64/DIV64/SHIFT64 etc.) have their own order statements in their proofs
  (`ca-mpstep-units`).

## 3. ONNX coverage of the frame networks

Before this work: with the dense graph, fp64 was 896/1,096 at a 3,000-token cap (the `-r2`
jobs). fp32 was 1,032/1,096 at an 8,000-token cap: the first-round fp32 jobs did finish
(`fonnx-fp32-c1096-{0..3}of4`, 64 skipped), and only the first-round fp64 jobs were
KILLED_MEMORY. The dense graph builds N×N attention for the whole stream. The longest corpus
stream has 293,295 tokens, and the 200 skipped streams total 2,464,834 tokens. *(Note 2026-12-18: these two
figures count the whole sequence fed to the graph, prompt + emitted tokens, as `onnx_export.py` does for its
length filter (`len(seq)`, `seq = prompt + want`). The longest is program 100734: a 379-token Doom-variant prompt
(9-token entries, `fetch24`) + 292,916 emitted tokens = 293,295. The per-program `tokens` field in the result files
and the `tokens_checked` totals below count emitted tokens only, so the same program appears there, and in
CLOSEOUT_2026_12_18 §1, as 292,916.)*

**Streaming export** (`onnx_export.export(net, path, kv=True)`, `--stream`):

* The same graph with standard ops. For each head `i` it adds the inputs `pp{i}` (cached row
  positions), `pk{i}` and `pv{i}` (cached keys and values), and the outputs `ko{i}` and `vo{i}`
  (the chunk's own keys and values).
* The chunk's rows attend causally to the cached rows and to each other.
* The host feeds chunks of 512 rows. It **only selects** which earlier rows stay cached
  (`StreamCaches`): the support rows (flag lane == 1 in the graph's own key), minus the
  proven-exact (D) dominance and (Z) zero-word evictions (`batch_u.HC`, `evict.py`). This is the
  same selection the fast evaluator and every queue gate use. Every key and value fed back is a
  graph output.
* Memory is set by the kept cache, not by N: at most 459 rows on a 3,407-token program.

Local checks: 9/9 short programs pass (fp32). Program 100797 (3,407 tokens) passes at 777 tok/s
(fp32) and 621 tok/s (fp64). **Negative control:** a host that keeps no cached rows gives a
token mismatch, for both kinds.

| job | claim | verdict | date |
|---|---|---|---|
| `fonnx-fp64-c1096-{0..3}of4-r2` | fp64 dense graph, streams ≤ 3,000 tokens | PASS 896/896 (200 skipped) | 2026-12-17 |
| `fonnx-fp32-c1096-{0..3}of4` | fp32 dense graph, streams ≤ 8,000 tokens | PASS 1,032/1,032 (64 skipped) | 2026-12-17 |
| `fonnx-fp64-c1096-{0,1}of4` | fp64 dense, 8,000 cap | KILLED_MEMORY (records kept) | 2026-12-17 |
| `pcl-fonnx-fp64-long-{0,1}of2` (2026-12-17/18) | fp64 streaming graph, the 200 streams > 3,000 tokens | **PASS 101/101 + 99/99** (1,235,881 + 1,156,429 tokens; 3,769 s + 3,318 s) | |
| `pcl-fonnx-fp32-long-{0,1}of2` | fp32 streaming graph, the 200 streams > 3,000 tokens | **PASS 101/101 + 99/99** (same tokens; 1,758 s + 2,111 s) | |

**Result: 1,096/1,096 under onnxruntime for fp64 and for fp32** (the Doom-variant frame
networks `cc937c27` / `8b5d4fe1`, optimisations off, every emitted token teacher-forced and
compared). That is 896 programs through the dense graph (`-r2` jobs) plus 200 through the
streaming graph. The kept cache peaked below 1,000 rows on every program, including the
293,295-token stream. Per-program rows are in `analysis/proof_close/onnx_long_{fp64,fp32}_{0,1}of2.json`.
Scope: this is a TEST (corpus), not a proof. The long streams use the evaluator's cache
selection (support rows + proven-exact eviction), not the all-rows dense semantics.

## 4. 0.5B v4+signed L2 signed setup (`sdm-05b-l2-*of32`)

As of 2026-12-17, 18/32 shards are PROVEN. The other 14 records are void.

* **Six REFUTED** (shards 1, 11, 12, 19, 20, 24). All six were recorded at 2026-12-06 11:51:44,
  inside the crash window (suspected bad RAM). Each has the same 51.0 s wall time and a
  one-line log holding only an `AssertionError(('DIV', start))` at the second 2^24 chunk of its
  shard. They are not trustworthy refutations, for three reasons:
  * Shards 0, 10 and 13 ran the identical code and build `c92176ac` on 12-17 and passed the
    same check on every chunk.
  * Neighbouring records from the same crash window show memory corruption.
    `sdm-05b-l2-27of32` died in the deterministic build with
    `IndexError: index 1407374883553843 is out of bounds for dimension 1 with size 896` and
    `timeout: the monitored command dumped core`.
    `sdm-05b-l2-18of32` printed build fingerprint **`33eb8dbf`** instead of `c92176ac` for the
    same deterministic build.
  * Their logs carry no counterexample detail beyond the chunk start.
* **Eight blank** (shards 18, 21, 22, 23, 25, 27, 28, 29). Each has an empty `done/*.json`
  from the 12-05 01:51 crash, and the logs are blank, a core dump, or the wrong-fingerprint line
  above.

All 14 were re-run as `sdm-05b-l2-<i>of32-r2` from the canonical snapshot (same script, code
merged into `minflop-canonical`). The old records are kept. A re-run verdict counts only if its
detail line names build `c92176ac`.

| shards | verdict | date |
|---|---|---|
| 0, 2–10, 13–17, 26, 30, 31 | **PROVEN** (18) | 2026-12-17 |
| 1, 11, 12, 19, 20, 24 (r1) | REFUTED, **void** (crash window; see above) | 2026-12-06 |
| 18, 21, 22, 23, 25, 27, 28, 29 (r1) | no record (blank) | 2026-12-05 |
| 11, 12, 18 `-r2` | **PROVEN** (build `c92176ac`; 10,070 s, 7,923 s, 7,330 s). Shard 11 covers 0x59000000, the chunk its 12-06 record "refuted" | 2026-12-17 |
| 1, 19, 20, 21, 22, 23, 24, 25, 27, 28, 29 `-r2-h{0,1}` (each shard split into its two /64 halves, 10,800 s timeout, after shard 11 needed 10k s on the loaded box) | **PROVEN 22/22** (build `c92176ac` in every detail line; 1,700–1,830 s per half; shard 1 covers 0x9000000, which its 12-06 record had "refuted") | 2026-12-17/18 |

**Result: L2 signed setup PROVEN on 32/32 shards** (18 first-run records, 3 whole-shard `-r2`, 11 shards as /64 halves), the whole 32-bit operand range, build `c92176ac`. All six 12-06 REFUTED records were void: every one of their ranges is PROVEN by a re-run.

## 5. Proposed FEATURE_MATRIX edits

These are proposals only. `FEATURE_MATRIX.md` is not edited on this branch.

1. **Footnote `[^frames]`.** Replace "The fp32 step-core verdict is still running." with:
   "fp32 step core PROVEN: `mpframes-fp32-stepcore-z3-r3` (28 opcodes; its DIV/MOD were
   INCONCLUSIVE) + `mpframes-fp32-stepcore-z3-r5-divmod` (DIV, MOD)."
2. **Footnote `[^sdiv]`, frame builds.** Add: "fp32 signed frames step core PROVEN:
   `sdm-frames-fp32-stepcore-nodiv` + `sdm-frames-fp32-stepcore-{div,mod}-r2` (first run
   INCONCLUSIVE on the signed assembly query, `PROOF_CLOSE_2026_12.md` §1). fp64:
   `sdm-frames-fp64-stepcore` PROVEN."
3. **Doom row, frame builds (fp64 and fp32 columns).** Add: "Doom variant `cc937c27` / `8b5d4fe1`
   (opt-in, design change not approved): step core PROVEN fp64 (`fdoom-fp64-stepcore-z3`, 40
   opcodes); fp32 DIV/MOD PROVEN (`fdoom-fp32-stepcore-z3-{div,mod}-r2`), other 38 opcodes PROVEN
   (`fdoom-fp32-stepcore-z3-nodiv`). Gates PASS: corpus 1,096/1,096, battery 1,334/1,334, I/O gate,
   io05b sets 6/6. Title boot→HALT IN PROGRESS (`FRAMES_DOOM.md` §7)."
4. **New row "ONNX" (frame networks, fp64 and fp32 columns).** "Doom-variant frame network as a
   standard-op ONNX graph, onnxruntime with optimisations off: corpus **1,096/1,096** every
   emitted token (fp64 and fp32). 896 programs run through the dense graph; the 200 streams
   over 3,000 tokens (up to 293,295) run through the streaming KV-cache export, where the host
   selects the kept rows (support + proven-exact eviction) [^pclose]. TEST, not proof."
5. **Footnote `[^p32]` or the mixed-precision row (if `DOOM_REALTIME_2.md` is merged).**
   "`rt2-mixed-step-z3` PROVEN by shards s0..s3of4 (all opcodes except 34..37) +
   `rt2-mixed-units`; fp exactness holds for any reduction order in `.sum`, and only for the
   source order of explicit operation chains."
6. **Footnote `[^sdiv]`, 0.5B v4+signed.** "L2 signed setup: PROVEN 32/32 shards (`sdm-05b-l2-*of32`;
   six 12-06 REFUTED records void, crash window, `PROOF_CLOSE_2026_12.md` §4)."
7. New footnote `[^pclose]`: `PROOF_CLOSE_2026_12.md`.
