# PROOF_LEDGER_2026_11_23 — every construction of the three canonical models × proof status

*[draft — AI-written, pending review]*

One row per construction. Status: **PROVEN** (method, domain — only where a proof-queue
verdict or a completed run says so) · **QUEUED** (submitted, verdict pending) · **STALE**
(the proof artifact predates a change to the code it covers; a re-run is named) ·
**BATTERY** (sampled evidence, size given) · **NONE** · **REFUTED** (counterexample recorded).
Methods: EXH full-domain exhaustion · Z3 · LEAN (local core Lean 4.36.0-rc2) · LEAN-AXLE
(hosted Lean+Mathlib checker; none used by this target) · BMC · static.
Queue ids are files in `~/c4_runs/proof_queue/done/<id>.json`. Maintainer of this file:
target `coverage-gaps` (`docs/PROOF_COVERAGE_GAPS.md` holds the cell-by-cell detail).
The 2026-11-13 campaign's results are cited by doc; "STALE-by-date" means the code changed
after the artifact was generated (the re-run decides whether the verdicts still hold).

## Counts (this ledger's rows, at time of writing)

<!-- BEGIN COUNTS -->
Queue jobs by target × verdict:

| target | verdict | jobs |
|---|---|---|
| 05b-compaction | PENDING | 26 |
| 05b-compaction | PROVEN | 13 |
| 05b-compaction | REFUTED | 1 |
| 05b-compaction | RUNNING | 14 |
| 05b-memory-read-path | PENDING | 13 |
| 05b-memory-read-path | PROVEN | 5 |
| 05b-radix16-divmod | PENDING | 11 |
| 05b-radix16-divmod | PROVEN | 2 |
| 05b-step-opcodes | INCONCLUSIVE | 1 |
| 05b-step-opcodes | PENDING | 56 |
| 05b-step-opcodes | PROVEN | 53 |
| byte-memory (bytecell + bytecam shim) | PENDING | 39 |
| byte-memory (bytecell + bytecam shim) | PROVEN | 24 |
| byte-memory (bytecell + bytecam shim) | REFUTED | 4 |
| coverage-gaps | PENDING | 6 |
| coverage-gaps | PROVEN | 3 |
| fastpath-soundness | NO_RESULT_LINE | 1 |
| fastpath-soundness | PENDING | 13 |
| fastpath-soundness | PROVEN | 7 |
| fastpath-soundness | REFUTED | 1 |
| llmvm-fp32 | PENDING | 6 |
| llmvm-fp64 | PENDING | 9 |
| llmvm-fp64 | PROVEN | 4 |
| llmvm-fp64+fp32 | PROVEN | 1 |
| llmvm-qwen2.5-0.5b | PENDING | 3 |
| minparam-composed-step | PENDING | 21 |
| minparam-composed-step | PROVEN | 65 |
| optimizations | PENDING | 11 |
| optimizations | PROVEN | 3 |
| optimizations | REFUTED | 1 |
| own-forward emulator (fixed generator, 46b0f373) | PENDING | 1 |
| own-forward fp32 helpers gate (fixed generator) | PENDING | 1 |
| own-forward fp64 gate branch (fixed generator) | PENDING | 1 |
| own-forward fp64 gate cmpmix (fixed generator) | PENDING | 1 |
| own-forward fp64 gate divbig (fixed generator) | PENDING | 1 |
| own-forward fp64 gate helpers (fixed generator) | PENDING | 1 |
| own-forward fp64 gate shiftsign (fixed generator) | PENDING | 1 |
| own-forward fp64 gate straightline (fixed generator) | PENDING | 1 |
| tier-2 default acceptance rule (fp32) | PENDING | 1 |
| tier-2 default acceptance rule (fp64) | PROVEN | 1 |
| tier-2 sound rule corpus (GPU graph) + throughput | PENDING | 1 |
| tier-2 sound rule, honest drafts, full 1096 corpus (CPU) | PENDING | 1 |
| tier-2 throughput sound vs unsafe (GPU, fp32 shiftmix) | PENDING | 1 |
| tier-2 throughput sound vs unsafe (GPU, fp64 loop300k) | PENDING | 1 |
<!-- END COUNTS -->

## 1. llmvm-fp64 (`hf_release/c4-vm-minflop`, 217 stored weights; `Fp64WholeFullISAVM`)

| construction | status | method · domain | artifact / queue id |
|---|---|---|---|
| package == research code the proofs are about | **PROVEN** | static: 13 whole modules text-identical after the vendor import rewrite, 2 partial extractions AST-identical per definition (15/15) | `analysis/proof_gaps/verify_vendor_identity.py`, `results/vendor_identity.json` (run here) |
| §591 ADD/SUB byte columns + §600 carry chain | PROVEN 11-13; **STALE-by-date** | EXH full component domains + Z3 (W-Z3FP 22/22) + LEAN carry-chain | INTERP_PROOF / INTERP_DEPLOYED_PROOF; re-run `gaps-stale-deployed-fp64pkg` |
| §593 MUL half products (+ `C4_OPT_MUL_LEAN`) | PROVEN 11-13; **STALE-by-date** | EXH ALL 2^32 half pairs per term; ∀ 2^64 by place-value composition | INTERP_OPT_PROOF ML1–ML4; re-run `gaps-stale-optpasses-fp64pkg`. NB fp64 wide-MUL inexactness (W-A6 G-finding) applies to the non-LEAN path |
| §593 bitwise AND/OR/XOR | PROVEN 11-13 (CPU); **REFUTED on CUDA** pow2 path (fail-closed) | EXH all pairs; LEAN recombine QUEUED (`gaps-lean3-core`) | INTERP_DEPLOYED / INTERP_FUSED (witness OR(0x800,0)→2047 on CUDA) |
| §597 SHL/SHR | PROVEN 11-13 | EXH; Z3 all k (W-Z3R pure-BV); **original Int↔BV form PROVEN Z3 ∀ k∈0..31, ai<2^32** (`gaps-z3-shr-decomp`, 250/250); LEAN QUEUED `gaps-lean3-core` | |
| §574 EQ, LT | PROVEN 11-13 | EXH + Z3 + LEAN (`signed_lt`; EQ skeleton QUEUED) | |
| §653 log-sink reciprocal + ±1 corrector (DIV/MOD) | PROVEN 11-13; **STALE-by-date** | EXH ε_r over ALL 2^32−1 divisors + Z3 margin + LEAN `div_corrector` | re-run `gaps-stale-deployed-fp64pkg`; tier-2 `_recip` bit-identity: `fastpath-recip-shard-*` (fastpath target) |
| §555 magic floor / `C4_OPT_MAGIC_FOLD` | PROVEN 11-13; **STALE-by-date** | EXH ∀ 2^64 (MF1–MF6) + Z3 + LEAN `magic_floor` | `gaps-stale-optpasses-fp64pkg` |
| dispatch / commit / fetch one-hots | PROVEN 11-13; STALE-by-date | EXH all 40 ids + PCs | `gaps-stale-deployed-fp64pkg` |
| A5 default-size lemma set on the SHIPPED package | **PROVEN (default sizes)**: 309/309 verdict leaves identical to the committed artifact (predecessor run via `run_on_package`, not a queue verdict) | EXH+Z3 at default sizes (§653 sampled at 2^24 in that mode) | `results/predecessor_default_rerun_deployed_proof.json` |
| memory: sorted CAM latest-wins (deployed lookup) | PROVEN 11-13 | EXH differential + Z3 (array latest-wins; sorted-KV select 43/43) | INTERP_DEPLOYED / INTERP_FUSED |
| memory: designed softmax CAM as a position-independent mechanism | **REFUTED** (W-C): RoPE lane-14 ordinal bias inverts latest-wins at same-address gap ≳ 400 rows | counterexample recorded; compaction load-bearing | INTERP_RUNTIME_PROOF |
| byte-addressed memory cell (`BYTECELL_MEMORY.md`, +11 weights) | placeholder → **PROOF_BYTE_MEMORY** (`proof/bytecell-and-shim`) | | queue `bytemem-*` |
| READ head (fp32 RoPE sink) | PROVEN 11-13 | EXH every distance 1..65536; leak ≤ 6.5e−4 | INTERP_DEPLOYED_PROOF |
| KV eviction / bounded KV | fp32 PROVEN; **fp64 NONE** (G-A1) | | INTERP_RUNTIME_PROOF |
| composed step (all ops, one machine step) | placeholder → **PROOF_MINPARAM_COMPOSED_STEP** (`proof/minparam-composed-step`) | | queue `minparam-*` |
| nibble (radix-16) carry chain: 8 columns, SUB carry-in, +1 carry iff low nibbles 0xF | **PROVEN** LEAN (local, `gaps-lean4-nibble-local`) + **LEAN-AXLE** (`gaps-lean4-nibble-axle`) | LEAN `interp_lean4_nibble.lean` (5 theorems, symbolic all a,b<2^32); integer semantics only — that the units emit these digits is per-model | `gaps-lean4-nibble-local`, `gaps-lean4-nibble-axle` (LEAN-AXLE) |
| whole-run induction | stated (11-13); LEAN schema `run_induction`/`run_observable` QUEUED (`gaps-lean3-core`); instance bridge NONE | | |
| I/O syscalls, lib-subroutine lowering | **BATTERY** (gate re-runs + 25 fresh random programs, L∞ 0) | | INTERP_DEPLOYED_PROOF |
| compiler-as-system-prompt / self-host | **BATTERY** (20.93M steps, 4-way byte-exact) | | FEATURE_MATRIX |
| own-forward emulation | **BATTERY** 6/6 (2,630,027 steps); emulator translation validation PROVEN Z3 (`fastpath-ownforward-tv`, fastpath target) | | |
| fast path / speculative / tier-2 verify | placeholder → **PROOF_FASTPATH_SOUNDNESS** (`proof/fastpath-soundness`); `fastpath-control-z3` PROVEN, `fastpath-adversarial` REFUTED (expected: unsound for arbitrary drafts) | | queue `fastpath-*` |
| GPU fused verify cell | PROVEN CPU-bitwise 11-13; CUDA pow2 defect fail-closed; STALE-by-date (W-O 14:31), not re-run (GPU) | | INTERP_FUSED_PROOF |
| host placement (Emulation D) | see §4 | | |

## 2. llmvm-fp32 (`hf_release/c4-vm-minflop-fp32`, 332 stored weights; `Fp32LimbFullISAVM`)

| construction | status | method · domain | artifact / queue id |
|---|---|---|---|
| package == research code | **PROVEN** | static, 15/15 identical (pkg-fp32 worktree) | `results/vendor_identity.json` |
| fp32 half-limb ALU, all 12 ops (incl. long-division DIV/MOD) | PROVEN 11-13 (W-A6, ~9.96e10 checks); **STALE-by-date** (artifact 11:44 < W-O `nibble_runtime` 14:31) | EXH ∀ 2^64 pairs per op | INTERP_FP32LIMB_PROOF; re-run on the shipped package `gaps-stale-limbs-fp32pkg` |
| semantic forks G1–G5 | fixed 11-13 (G2 shift count = whole AX) | witnesses recorded | INTERP_FP32LIMB_PROOF |
| GPU fused cell | PROVEN bitwise GPU == CPU on datapath domains (11-13) | EXH | INTERP_FUSED_PROOF |
| 39-op I/O head | **BATTERY** (88/88 package verification) | | release/llmvm-fp32 |
| composed step | placeholder → **PROOF_MINPARAM_COMPOSED_STEP** | | queue `minparam-step-fp32` |
| byte memory / shim (fp32) | placeholder → **PROOF_BYTE_MEMORY** | | queue `bytemem-fp32`, `bytemem-shim-fp32` |
| self-host (on-machine cc, bytecode == host) | **BATTERY** (one-liner 19,815 steps; if/else 45,219; loop 76,657) | | FEATURE_MATRIX |

## 3. llmvm-qwen2.5-0.5b (stock Qwen2.5-0.5B, 881,546 non-zero; END-park build)

Standing caveat (A5, `docs/A5_CANONICAL_05B_BASIN.md`): the weights are exact only at
float32-ulp resolution and results depend on summation order; any float claim must fix the
evaluation order or be a margin bound valid for every order.

| construction | status | method · domain | artifact / queue id |
|---|---|---|---|
| exact Qwen2.5-0.5B config + tied weights; causal `input_ids`-only loop | static check (validator asserts) | static | `validate_autonomous_qwen05b.py` |
| 35-token frame codec / emission | **BATTERY** (27/27 programs, 172 frames, 6,047 forwards; corpus 1,070/1,096 programs, 51,056/80,524 steps before first divergence) | | AUTONOMOUS_QWEN05B_RESUME, FEATURE_MATRIX |
| per-opcode step: ADD/SUB | placeholder → **PROOF_05B_STEP_OPCODES**; GLM `glm/proof-05b_addsub`: worker stopped (Z.ai balance), reassigned (no commits) | | queue `05bstep-*` |
| per-opcode step: MUL | GLM `glm/proof-05b_mul`: worker stopped (Z.ai balance), reassigned (no commits); NONE | | |
| per-opcode step: bitwise / shifts | GLM `glm/proof-05b_bitshift`: worker stopped (Z.ai balance), reassigned (no commits); NONE | | |
| per-opcode step: compare / branch | GLM `glm/proof-05b_cmpbranch`: worker stopped (Z.ai balance), reassigned (no commits); NONE | | |
| per-opcode step: stack / frame (PSH, ENT, ADJ, LEV, JSR) | GLM `glm/proof-05b_stackframe`: worker stopped (Z.ai balance), reassigned (no commits); NONE | | |
| 32-bit memory read path (8 RoPE nibble phase pairs, BOS zero sink, recency) | placeholder → **PROOF_05B_MEMORY_READ_PATH** (`proof/05b-memory-read-path`) | | |
| radix-16 divide (DIV/MOD) | placeholder → **PROOF_05B_RADIX16_DIVIDE** (`proof/05b-radix16-divide`); prototype BATTERY 61/61 traces | | |
| context compaction by frame selection | placeholder → **PROOF_05B_COMPACTION**; queue: `05b-compaction-z3-invariant` **PROVEN** (Z3, unbounded histories, uninterpreted store/read predicates); `05b-compaction-lean-invariant` **REFUTED** verdict (see that target's doc for whether this is a false lemma or a build failure); BMC/EXH jobs re-queued | | queue `05b-compaction-*` |
| SGD stability | **REFUTED/measured**: static basin ~10 one-ulp changes | measured | A5_CANONICAL_05B_BASIN |
| Emulation D in-host execution (carrier inside the 0.5B) | **BATTERY** 14/14 (host outputs destroyed) | | VANILLA_MINPARAM_QWEN2 |

## 4. Host-placement mechanisms (FEATURE_MATRIX "Emulation D"; detail in PROOF_COVERAGE_GAPS §5)

| mechanism | status | method · domain | queue id |
|---|---|---|---|
| H1 depth-zero layers | identity (value-exact ∀ finite float32; bitwise except −0 residual entries) | Z3 FP32 | `gaps-host-placement` |
| H2 MoE → dense, identical experts | exact in reals ∀ top-k; float32-bitwise for the zero-gate top-2 split (\|y\| ≥ 2^−125 or 0); **trained gate: measured tolerance 2.86e−6** | Z3 FP32 / reals + host run | `gaps-host-placement` |
| H3 padded head | identity in reals **only with eps′ = eps·H/D**; float32 to rounding (2.4e−7 on APT3); the published 4.1e−5 is an eps mismatch in the reference, not the mechanism's error | sympy + Z3 + host run | `gaps-host-placement` |
| H4 tied-vocab extension | row-independence exact; decode agreement is a data-dependent condition (BATTERY 14/14 in the real host) | exact on a genuine tiny Qwen2 | `gaps-host-placement` |

## 5. Other proof docs (placeholders; filled from the queue as verdicts arrive)

| doc (owner branch) | constructions | queue verdicts so far |
|---|---|---|
| PROOF_05B_RADIX16_DIVIDE (`proof/05b-radix16-divide`) | 0.5B divide | see table §6 |
| PROOF_05B_MEMORY_READ_PATH (`proof/05b-memory-read-path`) | 0.5B 32-bit CAM read | see §6 |
| PROOF_05B_STEP_OPCODES (`proof/05b-step-opcodes`) | 0.5B per-opcode step | `05bstep-*` |
| PROOF_05B_COMPACTION (`proof/05b-compaction`) | frame-selection compaction | `05b-compaction-*` |
| PROOF_BYTE_MEMORY (`proof/bytecell-and-shim`) | byte cell + driver shim | `bytemem-*` |
| PROOF_MINPARAM_COMPOSED_STEP (`proof/minparam-composed-step`) | fp64/fp32 composed step | `minparam-*` |
| PROOF_FASTPATH_SOUNDNESS (`proof/fastpath-soundness`) | spec-decode / tier-2 verify | `fastpath-*` |
| GLM PROOF_ATTEMPTS_* (`glm/proof-05b_addsub`, `_mul`, `_bitshift`, `_cmpbranch`, `_stackframe`, `glm/proof-fp64_step`, `glm/proof-fp32_step`, `glm/proof-lean_gaps`) | per-opcode attempts | **worker stopped (Z.ai balance), reassigned**: `glm/proof-lean_gaps` left a 13-line stub (5b93dffe) — its Lean lemmas (AND/OR/XOR, SHL/SHR, EQ, stream images, nibble carry chain) are now owned by coverage-gaps (interp_lean3.lean, interp_lean4_nibble.lean); the other seven GLM branches have no commits |

## 6. Proof-queue verdicts (all targets; generated by `analysis/proof_gaps/ledger_queue_table.py`)

<!-- BEGIN QUEUE -->
| job id | target | method | verdict | wall s | detail / claim (truncated) |
|---|---|---|---|---|---|
| `05b-compaction-bmc-traces-mutants` | 05b-compaction | BMC | **PROVEN** | 150.9 | [every weakening (tail=1, -R2, -R3, -R4) refuted at depth<=6] (checker has teeth) |
| `05b-compaction-head-census` | 05b-compaction | other | **PROVEN** | 57.0 | every attention head of the built llmvm-qwen2.5-0.5b weights is one of ['FETCH', 'FIXED', 'MEM', 'NO-OUTPUT', 'UNIFORM'] ({'FIXED': 77, 'UNIFORM': 1, 'FETCH': 2 |
| `05b-compaction-lean-invariant-r2` | 05b-compaction | LEAN | **PROVEN** | 16.0 | Lean (core 4.36.0-rc2): select_preserves, eff_store_eq, store_faithful, last_faithful, read_equiv, append_preserves, base compile with no sorry (7 axiom reports |
| `05b-compaction-lean-invariant` | 05b-compaction | LEAN | **REFUTED** | 15.1 | Lean file failed to compile cleanly (rc=134) |
| `05b-compaction-programs-exh-len4-0of8` | 05b-compaction | EXH | **PROVEN** | 151.6 | [shard 0/8 of the enumeration order] every program of 1..4 instructions over the 19-symbol alphabet (+HALT) that halts within 40 steps (12862 of 17195): real ru |
| `05b-compaction-programs-exh-len4-1of8` | 05b-compaction | EXH | **PROVEN** | 151.6 | [shard 1/8 of the enumeration order] every program of 1..4 instructions over the 19-symbol alphabet (+HALT) that halts within 40 steps (12847 of 17195): real ru |
| `05b-compaction-programs-exh-len4-2of8` | 05b-compaction | EXH | **PROVEN** | 151.6 | [shard 2/8 of the enumeration order] every program of 1..4 instructions over the 19-symbol alphabet (+HALT) that halts within 40 steps (12848 of 17195): real ru |
| `05b-compaction-programs-exh-len4-3of8` | 05b-compaction | EXH | **PROVEN** | 151.6 | [shard 3/8 of the enumeration order] every program of 1..4 instructions over the 19-symbol alphabet (+HALT) that halts within 40 steps (12845 of 17195): real ru |
| `05b-compaction-programs-exh-len4-4of8` | 05b-compaction | EXH | **PROVEN** | 151.6 | [shard 4/8 of the enumeration order] every program of 1..4 instructions over the 19-symbol alphabet (+HALT) that halts within 40 steps (12847 of 17195): real ru |
| `05b-compaction-programs-exh-len4-5of8` | 05b-compaction | EXH | **PROVEN** | 151.6 | [shard 5/8 of the enumeration order] every program of 1..4 instructions over the 19-symbol alphabet (+HALT) that halts within 40 steps (12861 of 17195): real ru |
| `05b-compaction-programs-exh-len4-6of8` | 05b-compaction | EXH | **PROVEN** | 151.6 | [shard 6/8 of the enumeration order] every program of 1..4 instructions over the 19-symbol alphabet (+HALT) that halts within 40 steps (12853 of 17195): real ru |
| `05b-compaction-programs-exh-len4-7of8` | 05b-compaction | EXH | **PROVEN** | 151.6 | [shard 7/8 of the enumeration order] every program of 1..4 instructions over the 19-symbol alphabet (+HALT) that halts within 40 steps (12858 of 17195): real ru |
| `05b-compaction-select-closure-n12` | 05b-compaction | EXH | **PROVEN** | 150.3 | real select_frames satisfies R1(tail>=2),R2,R3,R4,seed closure, never asserts, equals the block characterisation and is idempotent for every context over indice |
| `05b-compaction-z3-invariant` | 05b-compaction | Z3 | **PROVEN** | 5.0 | G0-G5 compaction invariant lemmas unsat for unbounded history (uninterpreted st/wr/lw/inC/inK), sanity sat, necessity of tail>=2,R2,R3,R4,seed sat |
| `05b-memread-dump-provenance` | 05b-memory-read-path | other | **PROVEN** | 72.6 | dump == fresh build (389 arrays, sparse sha256 673e7d9aa41cdf19f506f0e809f47eacf12895f8ba932f44036dab362f3ceb7d, 881546 nonzero) |
| `05b-memread-memcam-real-0of8` | 05b-memory-read-path | EXH | **PROVEN** | 83.5 | {"tier": "real", "pq": [0, 11585], "a_min_fail_age": null, "c_min_fail_sink": 1231, "bos_only_first_fail": 1231, "gap_ok": {"1": false, "11": false, "35": false |
| `05b-memread-memcam-real-1of8` | 05b-memory-read-path | EXH | **PROVEN** | 83.5 | {"tier": "real", "pq": [11585, 16384], "a_min_fail_age": 11958, "c_min_fail_sink": 1231, "bos_only_first_fail": 11585, "gap_ok": {"1": false, "11": false, "35": |
| `05b-memread-memcam-real-2of8` | 05b-memory-read-path | EXH | **PROVEN** | 83.5 | {"tier": "real", "pq": [16384, 20066], "a_min_fail_age": 11952, "c_min_fail_sink": 1230, "bos_only_first_fail": 16384, "gap_ok": {"1": false, "11": false, "35": |
| `05b-memread-parks` | 05b-memory-read-path | EXH | **PROVEN** | 20.8 | {"heads": 63, "end_park_ratio_min": 0.9999912739487441, "bos_only_first_nonpositive": [13603], "nonpositive_full_heads": [[0, 7], [0, 8], [0, 9], [0, 10]]} |
| `05bstep-coo-locate` | 05b-step-opcodes | other | **INCONCLUSIVE** | 413.8 | measurement (not a proof): wrong positions by order {"csr": [0, {}], "coo": [37, {"DIV": 22, "MOD": 15}], "coo_rev": [0, {}]} |
| `05bstep-decode-lemma` | 05b-step-opcodes | EXH | **PROVEN** | 41.3 | decode lemma: 69123 grammar (target, own-token) pairs x 309 reduced competitors (= full 151,936 vocab), box delta=0.25 (anchors 0.001), worst margin after fp32  |
| `05bstep-fetch-lemma-D8192` | 05b-step-opcodes | EXH | **PROVEN** | 20.6 | fetch lemma: L2 heads 0/7, all 65,536 PC values x all index patterns x Delta<=8192 x abs pos<=1048576, box delta=0.01: min score gap 2235.2 (279.4 nats > 104: n |
| `05bstep-fetch-lemma` | 05b-step-opcodes | EXH | **PROVEN** | 30.9 | fetch lemma: L2 heads 0/7, all 65,536 PC values x all index patterns x Delta<=4096 x abs pos<=1048576, box delta=0.01: min score gap 2960.7 (370.1 nats > 104: n |
| `05bstep-unit-cmpbyte-eq-0` | 05b-step-opcodes | EXH | **PROVEN** | 135.2 | unit cmpbyte:eq:0: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpbyte-eq-1` | 05b-step-opcodes | EXH | **PROVEN** | 135.2 | unit cmpbyte:eq:1: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpbyte-eq-2` | 05b-step-opcodes | EXH | **PROVEN** | 140.3 | unit cmpbyte:eq:2: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpbyte-eq-3` | 05b-step-opcodes | EXH | **PROVEN** | 140.3 | unit cmpbyte:eq:3: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpbyte-ge-0` | 05b-step-opcodes | EXH | **PROVEN** | 140.4 | unit cmpbyte:ge:0: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpbyte-ge-1` | 05b-step-opcodes | EXH | **PROVEN** | 139.9 | unit cmpbyte:ge:1: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpbyte-ge-2` | 05b-step-opcodes | EXH | **PROVEN** | 134.5 | unit cmpbyte:ge:2: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpbyte-ge-3` | 05b-step-opcodes | EXH | **PROVEN** | 129.5 | unit cmpbyte:ge:3: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpbyte-gt-0` | 05b-step-opcodes | EXH | **PROVEN** | 129.5 | unit cmpbyte:gt:0: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpbyte-gt-1` | 05b-step-opcodes | EXH | **PROVEN** | 134.2 | unit cmpbyte:gt:1: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpbyte-gt-2` | 05b-step-opcodes | EXH | **PROVEN** | 118.8 | unit cmpbyte:gt:2: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpbyte-gt-3` | 05b-step-opcodes | EXH | **PROVEN** | 118.6 | unit cmpbyte:gt:3: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpbyte-le-0` | 05b-step-opcodes | EXH | **PROVEN** | 124.0 | unit cmpbyte:le:0: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpbyte-le-1` | 05b-step-opcodes | EXH | **PROVEN** | 118.7 | unit cmpbyte:le:1: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpbyte-le-2` | 05b-step-opcodes | EXH | **PROVEN** | 134.3 | unit cmpbyte:le:2: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpbyte-le-3` | 05b-step-opcodes | EXH | **PROVEN** | 118.8 | unit cmpbyte:le:3: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpbyte-lt-0` | 05b-step-opcodes | EXH | **PROVEN** | 113.8 | unit cmpbyte:lt:0: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpbyte-lt-1` | 05b-step-opcodes | EXH | **PROVEN** | 108.8 | unit cmpbyte:lt:1: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpbyte-lt-2` | 05b-step-opcodes | EXH | **PROVEN** | 108.6 | unit cmpbyte:lt:2: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpbyte-lt-3` | 05b-step-opcodes | EXH | **PROVEN** | 108.6 | unit cmpbyte:lt:3: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpbyte-ne-0` | 05b-step-opcodes | EXH | **PROVEN** | 108.3 | unit cmpbyte:ne:0: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpbyte-ne-1` | 05b-step-opcodes | EXH | **PROVEN** | 124.4 | unit cmpbyte:ne:1: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpbyte-ne-2` | 05b-step-opcodes | EXH | **PROVEN** | 119.1 | unit cmpbyte:ne:2: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpbyte-ne-3` | 05b-step-opcodes | EXH | **PROVEN** | 119.0 | unit cmpbyte:ne:3: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpcomb-eq` | 05b-step-opcodes | EXH | **PROVEN** | 15.5 | unit cmpcomb:eq: every point of the operand domain (81) in each of 4 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpcomb-ge` | 05b-step-opcodes | EXH | **PROVEN** | 15.6 | unit cmpcomb:ge: every point of the operand domain (81) in each of 4 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpcomb-gt` | 05b-step-opcodes | EXH | **PROVEN** | 15.3 | unit cmpcomb:gt: every point of the operand domain (81) in each of 4 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpcomb-le` | 05b-step-opcodes | EXH | **PROVEN** | 15.4 | unit cmpcomb:le: every point of the operand domain (81) in each of 4 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpcomb-lt` | 05b-step-opcodes | EXH | **PROVEN** | 10.4 | unit cmpcomb:lt: every point of the operand domain (81) in each of 4 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpcomb-ne` | 05b-step-opcodes | EXH | **PROVEN** | 15.6 | unit cmpcomb:ne: every point of the operand domain (81) in each of 4 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpzero-eq-1` | 05b-step-opcodes | EXH | **PROVEN** | 227.4 | unit cmpzero:eq:1: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpzero-eq-2` | 05b-step-opcodes | EXH | **PROVEN** | 222.3 | unit cmpzero:eq:2: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpzero-eq-3` | 05b-step-opcodes | EXH | **PROVEN** | 211.7 | unit cmpzero:eq:3: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpzero-ge-1` | 05b-step-opcodes | EXH | **PROVEN** | 221.8 | unit cmpzero:ge:1: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpzero-ge-2` | 05b-step-opcodes | EXH | **PROVEN** | 222.0 | unit cmpzero:ge:2: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpzero-ge-3` | 05b-step-opcodes | EXH | **PROVEN** | 221.7 | unit cmpzero:ge:3: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpzero-gt-1` | 05b-step-opcodes | EXH | **PROVEN** | 206.4 | unit cmpzero:gt:1: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpzero-gt-2` | 05b-step-opcodes | EXH | **PROVEN** | 206.3 | unit cmpzero:gt:2: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpzero-gt-3` | 05b-step-opcodes | EXH | **PROVEN** | 216.2 | unit cmpzero:gt:3: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpzero-le-1` | 05b-step-opcodes | EXH | **PROVEN** | 221.3 | unit cmpzero:le:1: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpzero-le-2` | 05b-step-opcodes | EXH | **PROVEN** | 210.7 | unit cmpzero:le:2: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpzero-le-3` | 05b-step-opcodes | EXH | **PROVEN** | 210.7 | unit cmpzero:le:3: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpzero-lt-1` | 05b-step-opcodes | EXH | **PROVEN** | 216.1 | unit cmpzero:lt:1: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpzero-lt-2` | 05b-step-opcodes | EXH | **PROVEN** | 216.1 | unit cmpzero:lt:2: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpzero-lt-3` | 05b-step-opcodes | EXH | **PROVEN** | 216.1 | unit cmpzero:lt:3: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpzero-ne-1` | 05b-step-opcodes | EXH | **PROVEN** | 216.1 | unit cmpzero:ne:1: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpzero-ne-2` | 05b-step-opcodes | EXH | **PROVEN** | 216.1 | unit cmpzero:ne:2: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-unit-cmpzero-ne-3` | 05b-step-opcodes | EXH | **PROVEN** | 216.1 | unit cmpzero:ne:3: every point of the operand domain (65536) in each of 1 reference contexts, conditional on H_ROW/H_NOM |
| `05bstep-z3-bridge` | 05b-step-opcodes | Z3 | **PROVEN** | 5.0 | bridge lemmas B1 (byte ripple = 32-bit add/sub), B2 (model carry rule = true carry), B3 (lexicographic per-byte compare = signed 32-bit compare), B4 (bitwise by |
| `05bstep-zax-lemma` | 05b-step-opcodes | EXH | **PROVEN** | 10.3 | ZAX lemma: for all 2^32 AX (33 popcount classes, any summation order) ZAX at the L2 input = [AX==0] within 2.65e-04 (on) / 2.64e-26 (off) |
| `bytemem-cellseq-page` | byte-memory (bytecell + bytecam shim) | EXH | **PROVEN** | 130.3 | E8 real cell == flat bytes, every sequence of <= 3 stores (24 choices per op) at 0xFFFD..0x10002, word reads at every address within 3 of the window |
| `bytemem-fp32` | byte-memory (bytecell + bytecam shim) | other | **REFUTED** | 21.0 | claim 'the byte cell at float32 refines flat byte memory' is false; counterexample={"ok": true, "counterexamples": {"decompose(0x01000001)": {"got": [0, 0, 0, 1 |
| `bytemem-lean` | byte-memory (bytecell + bytecam shim) | LEAN | **PROVEN** | 21.0 | Lean4 core: cell_byte_refines_flat / cell_refines_flat (last-match over the append-only row log == flat byte memory, byte and LE-word reads, EVERY finite store  |
| `bytemem-local` | byte-memory (bytecell + bytecam shim) | EXH | **PROVEN** | 129.3 | E4 width gate (4/4 cases), E5 nibble lanes (8x16x16), E6 last-match select over every row list of length <= 5 over 9 score classes, fp64 built cell |
| `bytemem-margin` | byte-memory (bytecell + bytecam shim) | Z3 | **PROVEN** | 21.0 | design lemma (ordinal-key softmax, NOT the built select): Z3 margin>=lam for all N when T>=lam(N+1); leak<1/2 with lam=lam_min(N) for the stated ranges (fp64 lo |
| `bytemem-shim-fp32` | byte-memory (bytecell + bytecam shim) | EXH | **PROVEN** | 172.3 | S3 HalfLimbByteCoherentCAM.read (fp32 package object) == flat bytes, every sequence <= 3 stores in 2 windows |
| `bytemem-shim-objects` | byte-memory (bytecell + bytecam shim) | EXH | **PROVEN** | 98.7 | S2 ByteCoherentCAM.read (fp64 torch object, parent read verbatim) == flat bytes, every sequence <= 3 stores in 2 windows; S2b lane selection; S4 bulk_load_pages |
| `bytemem-shim-wrap` | byte-memory (bytecell + bytecam shim) | EXH | **REFUTED** | 16.4 | ByteCells refines flat bytes on the FULL 32-bit domain incl. wrap is false; counterexample={"ok": true, "wrong": 1612, "first": {"len": 1, "seq": [["w", "0xffff |
| `bytemem-shim-wrapfix` | byte-memory (bytecell + bytecam shim) | EXH | **PROVEN** | 20.8 | S5 PROPOSED ByteCellsWrapFix == flat bytes, every sequence of <= 3 word/byte/3-byte-bulk stores at 2^32-4..3 (wrap incl.), reads at every address within -4..+8 |
| `bytemem-sweep-00of16` | byte-memory (bytecell + bytecam shim) | EXH | **PROVEN** | 340.6 | E1 decompose / E2 compose (3 summation orders) / E3 offsets, fp64 built constants, every v in [0,2^32) in 2^22-chunks c with c%16==0 |
| `bytemem-sweep-01of16` | byte-memory (bytecell + bytecam shim) | EXH | **PROVEN** | 346.2 | E1 decompose / E2 compose (3 summation orders) / E3 offsets, fp64 built constants, every v in [0,2^32) in 2^22-chunks c with c%16==1 |
| `bytemem-sweep-02of16` | byte-memory (bytecell + bytecam shim) | EXH | **PROVEN** | 346.2 | E1 decompose / E2 compose (3 summation orders) / E3 offsets, fp64 built constants, every v in [0,2^32) in 2^22-chunks c with c%16==2 |
| `bytemem-sweep-03of16` | byte-memory (bytecell + bytecam shim) | EXH | **PROVEN** | 346.2 | E1 decompose / E2 compose (3 summation orders) / E3 offsets, fp64 built constants, every v in [0,2^32) in 2^22-chunks c with c%16==3 |
| `bytemem-sweep-04of16` | byte-memory (bytecell + bytecam shim) | EXH | **PROVEN** | 345.8 | E1 decompose / E2 compose (3 summation orders) / E3 offsets, fp64 built constants, every v in [0,2^32) in 2^22-chunks c with c%16==4 |
| `bytemem-sweep-05of16` | byte-memory (bytecell + bytecam shim) | EXH | **PROVEN** | 340.8 | E1 decompose / E2 compose (3 summation orders) / E3 offsets, fp64 built constants, every v in [0,2^32) in 2^22-chunks c with c%16==5 |
| `bytemem-sweep-06of16` | byte-memory (bytecell + bytecam shim) | EXH | **PROVEN** | 362.4 | E1 decompose / E2 compose (3 summation orders) / E3 offsets, fp64 built constants, every v in [0,2^32) in 2^22-chunks c with c%16==6 |
| `bytemem-sweep-07of16` | byte-memory (bytecell + bytecam shim) | EXH | **PROVEN** | 367.4 | E1 decompose / E2 compose (3 summation orders) / E3 offsets, fp64 built constants, every v in [0,2^32) in 2^22-chunks c with c%16==7 |
| `bytemem-sweep-08of16` | byte-memory (bytecell + bytecam shim) | EXH | **PROVEN** | 367.4 | E1 decompose / E2 compose (3 summation orders) / E3 offsets, fp64 built constants, every v in [0,2^32) in 2^22-chunks c with c%16==8 |
| `bytemem-sweep-09of16` | byte-memory (bytecell + bytecam shim) | EXH | **PROVEN** | 367.4 | E1 decompose / E2 compose (3 summation orders) / E3 offsets, fp64 built constants, every v in [0,2^32) in 2^22-chunks c with c%16==9 |
| `bytemem-sweep-10of16` | byte-memory (bytecell + bytecam shim) | EXH | **PROVEN** | 362.1 | E1 decompose / E2 compose (3 summation orders) / E3 offsets, fp64 built constants, every v in [0,2^32) in 2^22-chunks c with c%16==10 |
| `bytemem-sweep-11of16` | byte-memory (bytecell + bytecam shim) | EXH | **PROVEN** | 367.1 | E1 decompose / E2 compose (3 summation orders) / E3 offsets, fp64 built constants, every v in [0,2^32) in 2^22-chunks c with c%16==11 |
| `bytemem-sweep-12of16` | byte-memory (bytecell + bytecam shim) | EXH | **PROVEN** | 361.7 | E1 decompose / E2 compose (3 summation orders) / E3 offsets, fp64 built constants, every v in [0,2^32) in 2^22-chunks c with c%16==12 |
| `bytemem-sweep-13of16` | byte-memory (bytecell + bytecam shim) | EXH | **PROVEN** | 356.6 | E1 decompose / E2 compose (3 summation orders) / E3 offsets, fp64 built constants, every v in [0,2^32) in 2^22-chunks c with c%16==13 |
| `bytemem-sweep-14of16` | byte-memory (bytecell + bytecam shim) | EXH | **PROVEN** | 361.6 | E1 decompose / E2 compose (3 summation orders) / E3 offsets, fp64 built constants, every v in [0,2^32) in 2^22-chunks c with c%16==14 |
| `bytemem-sweep-15of16` | byte-memory (bytecell + bytecam shim) | EXH | **PROVEN** | 361.6 | E1 decompose / E2 compose (3 summation orders) / E3 offsets, fp64 built constants, every v in [0,2^32) in 2^22-chunks c with c%16==15 |
| `bytemem-z3-fp32` | byte-memory (bytecell + bytecam shim) | Z3 | **REFUTED** | 26.3 | claim 'the byte cell's decompose/compose/offset are exact in binary32' is false; Z3 models: {"ZF[fp32] decompose byte 0 == v & 255 (EXPECT-SAT: precision counte |
| `bytemem-z3-logic` | byte-memory (bytecell + bytecam shim) | Z3 | **PROVEN** | 36.7 | 9 lemmas unsat: ZA nibble score==8 <=> a==q (all a,q in 2^32); ZG width gate; ZI inductive step + base of last-match-over-rows == flat bytes (any store, any add |
| `bytemem-z3-shim-wrap` | byte-memory (bytecell + bytecam shim) | Z3 | **REFUTED** | 16.4 | claim 'ByteCells (as written) preserves view==LE-bytes on the full 32-bit domain' is false; Z3 models: {"ZH shim step, AS WRITTEN, full domain, word store (EXPE |
| `fastpath-adversarial` | fastpath-soundness | other | **REFUTED** | 85.2 | verify_pack accepts 323/323 steps of draft A1_wrong_store_across_seam (div=0) but draft != stock serial machine at step 321 (serial (33, 5, 4194284, 4194288), d |
| `fastpath-control-z3` | fastpath-soundness | Z3 | **PROVEN** | 5.0 | checkpoint verifier with C0+C1+C2+C3 accepts only drafts equal to the serial trace: unbounded induction (F uninterpreted, any K, S, state space) + bounded model |
| `fastpath-lane-refines` | fastpath-soundness | EXH+Z3 | **PROVEN** | 319.0 | R1 DeviceLog==map semantics on K=4, 3 addr x 2 val, all 2401 write seqs x 37 base tables; R2 tier-2 SHL/SHR copy == shipped (Z3, all 32-bit v,n) and fp64-exact; |
| `fastpath-ownforward-tv` | fastpath-soundness | Z3 | **PROVEN** | 120.2 | own-forward emulator C (whole generated source, 7 programs, step text sha ca567c3cb98f) is a transcription of the fp64 package step for opcodes ['ADD', 'ADJ', ' |
| `fastpath-recip-shard-00of16` | fastpath-soundness | EXH | **PROVEN** | 1358.7 | tier-2 _recip == shipped reciprocal_logsink_batched bitwise for every divisor in [0, 268435456) (268435456 divisors) |
| `fastpath-recip-shard-01of16` | fastpath-soundness | EXH | **PROVEN** | 1337.8 | tier-2 _recip == shipped reciprocal_logsink_batched bitwise for every divisor in [268435456, 536870912) (268435456 divisors) |
| `fastpath-recip-shard-02of16` | fastpath-soundness | EXH | **PROVEN** | 1296.4 | tier-2 _recip == shipped reciprocal_logsink_batched bitwise for every divisor in [536870912, 805306368) (268435456 divisors) |
| `fastpath-recip-shard-03of16` | fastpath-soundness | EXH | **PROVEN** | 1296.4 | tier-2 _recip == shipped reciprocal_logsink_batched bitwise for every divisor in [805306368, 1073741824) (268435456 divisors) |
| `fastpath-recip-shard-07of16` | fastpath-soundness | EXH | **NO_RESULT_LINE** | 150.1 | tier2_core GraphFp64VM._recip is bit-identical (fp64 bit pattern) to shipped fp64_whole.reciprocal_logsink_batched for every divisor in [1879048192, 2147483648) |
| `fixsv-adversarial-fp64` | tier-2 default acceptance rule (fp64) | TEST | **PROVEN** | 56.8 | [fp64] default tier-2 acceptance (verify_pack, C0-C7) rejects all 6 adversarial drafts ['A1_wrong_store_across_seam', 'A2_register_jump_at_seam', 'A3_wrong_boot |
| `gaps-lean4-nibble-axle` | coverage-gaps | LEAN-AXLE | **PROVEN** | 31.8 | all theorems in the file verified on AXLE (env lean-4.36.0), no sorry, standard axioms only |
| `gaps-lean4-nibble-local` | coverage-gaps | LEAN | **PROVEN** | 5.7 | interp_lean4_nibble.lean compiles on core Lean 4.36.0-rc2: 5 theorems, no sorry, standard axioms only |
| `gaps-z3-shr-decomp` | coverage-gaps | Z3 | **PROVEN** | 10.3 | interp_z3 shr[k] equation for ALL k in 0..31 and ALL 0<=ai<2^32 (k=0 direct; k=1..31 by S1/S2/B0-B3 + EUF COMPOSE; 250/250 queries as expected, max 4.72s) |
| `minparam-op-fp32-ADD` | minparam-composed-step | Z3 | **PROVEN** | 31.2 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 3736 fp-exactness obligations discharged; machine=fp32 ops=25 io_argc<= 7; mod |
| `minparam-op-fp32-ADJ` | minparam-composed-step | Z3 | **PROVEN** | 21.1 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 3736 fp-exactness obligations discharged; machine=fp32 ops=7 io_argc<= 7; modu |
| `minparam-op-fp32-AND` | minparam-composed-step | Z3 | **PROVEN** | 10.3 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 3736 fp-exactness obligations discharged; machine=fp32 ops=16 io_argc<= 7; mod |
| `minparam-op-fp32-BNZ` | minparam-composed-step | Z3 | **PROVEN** | 21.0 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 3736 fp-exactness obligations discharged; machine=fp32 ops=5 io_argc<= 7; modu |
| `minparam-op-fp32-BZ` | minparam-composed-step | Z3 | **PROVEN** | 16.0 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 3736 fp-exactness obligations discharged; machine=fp32 ops=4 io_argc<= 7; modu |
| `minparam-op-fp32-DIV` | minparam-composed-step | Z3 | **PROVEN** | 26.0 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 3736 fp-exactness obligations discharged; machine=fp32 ops=28 io_argc<= 7; mod |
| `minparam-op-fp32-ENT` | minparam-composed-step | Z3 | **PROVEN** | 20.8 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 3756 fp-exactness obligations discharged; machine=fp32 ops=6 io_argc<= 7; modu |
| `minparam-op-fp32-EQ` | minparam-composed-step | Z3 | **PROVEN** | 26.1 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 3732 fp-exactness obligations discharged; machine=fp32 ops=17 io_argc<= 7; mod |
| `minparam-op-fp32-GE` | minparam-composed-step | Z3 | **PROVEN** | 20.6 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 3732 fp-exactness obligations discharged; machine=fp32 ops=22 io_argc<= 7; mod |
| `minparam-op-fp32-GT` | minparam-composed-step | Z3 | **PROVEN** | 20.8 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 3732 fp-exactness obligations discharged; machine=fp32 ops=20 io_argc<= 7; mod |
| `minparam-op-fp32-HALT` | minparam-composed-step | Z3 | **PROVEN** | 15.8 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 3736 fp-exactness obligations discharged; machine=fp32 ops=38 io_argc<= 7; mod |
| `minparam-op-fp32-IMM` | minparam-composed-step | Z3 | **PROVEN** | 15.4 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 3736 fp-exactness obligations discharged; machine=fp32 ops=1 io_argc<= 7; modu |
| `minparam-op-fp32-JMP` | minparam-composed-step | Z3 | **PROVEN** | 15.5 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 3736 fp-exactness obligations discharged; machine=fp32 ops=2 io_argc<= 7; modu |
| `minparam-op-fp32-JSR` | minparam-composed-step | Z3 | **PROVEN** | 15.8 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 3756 fp-exactness obligations discharged; machine=fp32 ops=3 io_argc<= 7; modu |
| `minparam-op-fp32-LC` | minparam-composed-step | Z3 | **PROVEN** | 20.7 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 3736 fp-exactness obligations discharged; machine=fp32 ops=10 io_argc<= 7; mod |
| `minparam-op-fp32-LE` | minparam-composed-step | Z3 | **PROVEN** | 26.1 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 3732 fp-exactness obligations discharged; machine=fp32 ops=21 io_argc<= 7; mod |
| `minparam-op-fp32-LEA` | minparam-composed-step | Z3 | **PROVEN** | 21.1 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 3736 fp-exactness obligations discharged; machine=fp32 ops=0 io_argc<= 7; modu |
| `minparam-op-fp32-LEV` | minparam-composed-step | Z3 | **PROVEN** | 20.9 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 3736 fp-exactness obligations discharged; machine=fp32 ops=8 io_argc<= 7; modu |
| `minparam-op-fp32-LI` | minparam-composed-step | Z3 | **PROVEN** | 15.9 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 3736 fp-exactness obligations discharged; machine=fp32 ops=9 io_argc<= 7; modu |
| `minparam-op-fp32-LT` | minparam-composed-step | Z3 | **PROVEN** | 31.4 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 3732 fp-exactness obligations discharged; machine=fp32 ops=19 io_argc<= 7; mod |
| `minparam-op-fp32-MOD` | minparam-composed-step | Z3 | **PROVEN** | 20.9 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 3736 fp-exactness obligations discharged; machine=fp32 ops=29 io_argc<= 7; mod |
| `minparam-op-fp32-MUL` | minparam-composed-step | Z3 | **PROVEN** | 16.2 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 3736 fp-exactness obligations discharged; machine=fp32 ops=27 io_argc<= 7; mod |
| `minparam-op-fp32-NE` | minparam-composed-step | Z3 | **PROVEN** | 31.6 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 3732 fp-exactness obligations discharged; machine=fp32 ops=18 io_argc<= 7; mod |
| `minparam-op-fp32-NOP` | minparam-composed-step | Z3 | **PROVEN** | 20.8 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 3736 fp-exactness obligations discharged; machine=fp32 ops=39 io_argc<= 7; mod |
| `minparam-op-fp32-OR` | minparam-composed-step | Z3 | **PROVEN** | 15.4 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 3736 fp-exactness obligations discharged; machine=fp32 ops=14 io_argc<= 7; mod |
| `minparam-op-fp32-PSH` | minparam-composed-step | Z3 | **PROVEN** | 15.4 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 3756 fp-exactness obligations discharged; machine=fp32 ops=13 io_argc<= 7; mod |
| `minparam-op-fp32-SC` | minparam-composed-step | Z3 | **PROVEN** | 15.8 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 3752 fp-exactness obligations discharged; machine=fp32 ops=12 io_argc<= 7; mod |
| `minparam-op-fp32-SHL` | minparam-composed-step | Z3 | **PROVEN** | 15.8 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 3736 fp-exactness obligations discharged; machine=fp32 ops=23 io_argc<= 7; mod |
| `minparam-op-fp32-SHR` | minparam-composed-step | Z3 | **PROVEN** | 20.7 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 3736 fp-exactness obligations discharged; machine=fp32 ops=24 io_argc<= 7; mod |
| `minparam-op-fp32-SI` | minparam-composed-step | Z3 | **PROVEN** | 15.3 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 3756 fp-exactness obligations discharged; machine=fp32 ops=11 io_argc<= 7; mod |
| `minparam-op-fp32-SUB` | minparam-composed-step | Z3 | **PROVEN** | 20.7 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 3736 fp-exactness obligations discharged; machine=fp32 ops=26 io_argc<= 7; mod |
| `minparam-op-fp32-XOR` | minparam-composed-step | Z3 | **PROVEN** | 10.3 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 3736 fp-exactness obligations discharged; machine=fp32 ops=15 io_argc<= 7; mod |
| `minparam-op-fp64-ADD` | minparam-composed-step | Z3 | **PROVEN** | 10.4 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 1648 fp-exactness obligations discharged; machine=fp64 ops=25 io_argc<= 7; mod |
| `minparam-op-fp64-ADJ` | minparam-composed-step | Z3 | **PROVEN** | 10.5 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 1648 fp-exactness obligations discharged; machine=fp64 ops=7 io_argc<= 7; modu |
| `minparam-op-fp64-AND` | minparam-composed-step | Z3 | **PROVEN** | 10.6 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 1648 fp-exactness obligations discharged; machine=fp64 ops=16 io_argc<= 7; mod |
| `minparam-op-fp64-BNZ` | minparam-composed-step | Z3 | **PROVEN** | 10.6 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 1648 fp-exactness obligations discharged; machine=fp64 ops=5 io_argc<= 7; modu |
| `minparam-op-fp64-BZ` | minparam-composed-step | Z3 | **PROVEN** | 10.8 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 1648 fp-exactness obligations discharged; machine=fp64 ops=4 io_argc<= 7; modu |
| `minparam-op-fp64-DIV` | minparam-composed-step | Z3 | **PROVEN** | 10.8 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 1648 fp-exactness obligations discharged; machine=fp64 ops=28 io_argc<= 7; mod |
| `minparam-op-fp64-ENT` | minparam-composed-step | Z3 | **PROVEN** | 10.4 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 1660 fp-exactness obligations discharged; machine=fp64 ops=6 io_argc<= 7; modu |
| `minparam-op-fp64-EQ` | minparam-composed-step | Z3 | **PROVEN** | 10.4 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 1648 fp-exactness obligations discharged; machine=fp64 ops=17 io_argc<= 7; mod |
| `minparam-op-fp64-GE` | minparam-composed-step | Z3 | **PROVEN** | 10.4 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 1648 fp-exactness obligations discharged; machine=fp64 ops=22 io_argc<= 7; mod |
| `minparam-op-fp64-GT` | minparam-composed-step | Z3 | **PROVEN** | 10.4 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 1648 fp-exactness obligations discharged; machine=fp64 ops=20 io_argc<= 7; mod |
| `minparam-op-fp64-HALT` | minparam-composed-step | Z3 | **PROVEN** | 10.4 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 1648 fp-exactness obligations discharged; machine=fp64 ops=38 io_argc<= 7; mod |
| `minparam-op-fp64-IMM` | minparam-composed-step | Z3 | **PROVEN** | 10.4 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 1648 fp-exactness obligations discharged; machine=fp64 ops=1 io_argc<= 7; modu |
| `minparam-op-fp64-JMP` | minparam-composed-step | Z3 | **PROVEN** | 10.4 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 1648 fp-exactness obligations discharged; machine=fp64 ops=2 io_argc<= 7; modu |
| `minparam-op-fp64-JSR` | minparam-composed-step | Z3 | **PROVEN** | 15.6 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 1660 fp-exactness obligations discharged; machine=fp64 ops=3 io_argc<= 7; modu |
| `minparam-op-fp64-LC` | minparam-composed-step | Z3 | **PROVEN** | 10.3 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 1648 fp-exactness obligations discharged; machine=fp64 ops=10 io_argc<= 7; mod |
| `minparam-op-fp64-LE` | minparam-composed-step | Z3 | **PROVEN** | 10.4 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 1648 fp-exactness obligations discharged; machine=fp64 ops=21 io_argc<= 7; mod |
| `minparam-op-fp64-LEA` | minparam-composed-step | Z3 | **PROVEN** | 15.4 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 1648 fp-exactness obligations discharged; machine=fp64 ops=0 io_argc<= 7; modu |
| `minparam-op-fp64-LEV` | minparam-composed-step | Z3 | **PROVEN** | 10.6 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 1648 fp-exactness obligations discharged; machine=fp64 ops=8 io_argc<= 7; modu |
| `minparam-op-fp64-LI` | minparam-composed-step | Z3 | **PROVEN** | 15.9 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 1648 fp-exactness obligations discharged; machine=fp64 ops=9 io_argc<= 7; modu |
| `minparam-op-fp64-LT` | minparam-composed-step | Z3 | **PROVEN** | 15.3 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 1648 fp-exactness obligations discharged; machine=fp64 ops=19 io_argc<= 7; mod |
| `minparam-op-fp64-MOD` | minparam-composed-step | Z3 | **PROVEN** | 10.4 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 1648 fp-exactness obligations discharged; machine=fp64 ops=29 io_argc<= 7; mod |
| `minparam-op-fp64-MUL` | minparam-composed-step | Z3 | **PROVEN** | 15.8 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 1648 fp-exactness obligations discharged; machine=fp64 ops=27 io_argc<= 7; mod |
| `minparam-op-fp64-NE` | minparam-composed-step | Z3 | **PROVEN** | 15.4 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 1648 fp-exactness obligations discharged; machine=fp64 ops=18 io_argc<= 7; mod |
| `minparam-op-fp64-NOP` | minparam-composed-step | Z3 | **PROVEN** | 15.4 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 1648 fp-exactness obligations discharged; machine=fp64 ops=39 io_argc<= 7; mod |
| `minparam-op-fp64-OR` | minparam-composed-step | Z3 | **PROVEN** | 10.4 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 1648 fp-exactness obligations discharged; machine=fp64 ops=14 io_argc<= 7; mod |
| `minparam-op-fp64-PSH` | minparam-composed-step | Z3 | **PROVEN** | 15.7 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 1660 fp-exactness obligations discharged; machine=fp64 ops=13 io_argc<= 7; mod |
| `minparam-op-fp64-SC` | minparam-composed-step | Z3 | **PROVEN** | 15.7 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 1660 fp-exactness obligations discharged; machine=fp64 ops=12 io_argc<= 7; mod |
| `minparam-op-fp64-SHL` | minparam-composed-step | Z3 | **PROVEN** | 15.4 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 1648 fp-exactness obligations discharged; machine=fp64 ops=23 io_argc<= 7; mod |
| `minparam-op-fp64-SHR` | minparam-composed-step | Z3 | **PROVEN** | 15.3 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 1648 fp-exactness obligations discharged; machine=fp64 ops=24 io_argc<= 7; mod |
| `minparam-op-fp64-SI` | minparam-composed-step | Z3 | **PROVEN** | 16.1 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 1660 fp-exactness obligations discharged; machine=fp64 ops=11 io_argc<= 7; mod |
| `minparam-op-fp64-SUB` | minparam-composed-step | Z3 | **PROVEN** | 16.1 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 1648 fp-exactness obligations discharged; machine=fp64 ops=26 io_argc<= 7; mod |
| `minparam-op-fp64-XOR` | minparam-composed-step | Z3 | **PROVEN** | 15.4 | composed step == reference loop body, 4/4 (op x in_range x halted[x argc]) cases, 1648 fp-exactness obligations discharged; machine=fp64 ops=15 io_argc<= 7; mod |
| `minparam-step-selftest` | minparam-composed-step | other | **PROVEN** | 42.8 | mutation selftest: 5/5 seeded defects rejected by the step-proof method |
| `opt-05b-lane-separation` | optimizations | other | **PROVEN** | 20.7 | LaneStepper.step is lane-separable op by op (B=3,5; eager and graph-mode op sequences; 3 steps each): every lane slice depends only on its own lane state and la |
| `opt-05b-lean-support` | optimizations | EXH | **PROVEN** | 25.8 | S0-S6 on all 24 layers + vocabulary: skipped work multiplies exact zeros; every applied CSR row equals its stored source row bitwise; 151,628 generic rows bit-i |
| `opt-lean-dedup-argmax` | optimizations | LEAN-AXLE | **PROVEN** | 5.0 | all theorems in the file verified on AXLE (env lean-4.36.0), no sorry, standard axioms only |
| `opt-minparam-lockstep-io-cex` | optimizations | other | **REFUTED** | 10.5 | lock-step lanes != independent runs (fp64 shipped step, B=2, lane 1 seeded 1 steps ahead): at batched step 24 lane ops (13, 33): lane0 {'batched': (27, 4194272, |
| `radix16-l2-setup` | 05b-radix16-divmod | EXH | **PROVEN** | 15.3 | L2 DIV/MOD setup (lemmas E any-order exact dot products; F flags for every b class and op/row incl. b=0; P operand packing all values; Z b=0 -> every div unit L |
| `radix16-ses-z3` | 05b-radix16-divmod | Z3 | **PROVEN** | 98.2 | SES digit-step lemmas B1/B2/B3/BA (big, digits 2-7), S1/S2 (small, digits 0-7), INV (radix-16 invariant) -- 776 Z3 unsat queries over the full integer domains,  |
| `test-fp64-corpus1096` | llmvm-fp64 | TEST | **PROVEN** | 226.7 | full corpus 1096/1096 exit+stdout exact vs reference; 217s |
| `test-fp64-corpus88` | llmvm-fp64 | TEST | **PROVEN** | 31.3 | fp64-corpus88 passed (1 passed in 23.34s) |
| `test-fp64-selfhost-ifelse` | llmvm-fp64 | TEST | **PROVEN** | 243.8 | self-host ifelse: 67092 machine steps, bytecode == host (34 words mod 2^32), compiled program exits 10; 236s |
| `test-fp64-selfhost-loop` | llmvm-fp64 | TEST | **PROVEN** | 199.2 | self-host loop: 76478 machine steps, bytecode == host (39 words mod 2^32), compiled program exits 45; 191s |
| `test-minparam-census` | llmvm-fp64+fp32 | TEST | **PROVEN** | 41.6 | census fp64 21/217/444, fp32 26/332/2418 |
| `05b-compaction-programs-exh-len5-00of32` | 05b-compaction | EXH | **RUNNING** |  | Shard 0/32 (bodies with enumeration index = 0 mod 32; enumeration = lengths 1..5 in itertools.product order over the 19-symbol alphabet of check_programs.ALPHAB |
| `05b-compaction-programs-exh-len5-01of32` | 05b-compaction | EXH | **RUNNING** |  | Shard 1/32 (bodies with enumeration index = 1 mod 32; enumeration = lengths 1..5 in itertools.product order over the 19-symbol alphabet of check_programs.ALPHAB |
| `05b-compaction-programs-exh-len5-02of32` | 05b-compaction | EXH | **RUNNING** |  | Shard 2/32 (bodies with enumeration index = 2 mod 32; enumeration = lengths 1..5 in itertools.product order over the 19-symbol alphabet of check_programs.ALPHAB |
| `05b-compaction-programs-exh-len5-03of32` | 05b-compaction | EXH | **RUNNING** |  | Shard 3/32 (bodies with enumeration index = 3 mod 32; enumeration = lengths 1..5 in itertools.product order over the 19-symbol alphabet of check_programs.ALPHAB |
| `05b-compaction-programs-exh-len5-04of32` | 05b-compaction | EXH | **RUNNING** |  | Shard 4/32 (bodies with enumeration index = 4 mod 32; enumeration = lengths 1..5 in itertools.product order over the 19-symbol alphabet of check_programs.ALPHAB |
| `05b-compaction-programs-exh-len5-05of32` | 05b-compaction | EXH | **RUNNING** |  | Shard 5/32 (bodies with enumeration index = 5 mod 32; enumeration = lengths 1..5 in itertools.product order over the 19-symbol alphabet of check_programs.ALPHAB |
| `05b-compaction-programs-exh-len5-06of32` | 05b-compaction | EXH | **RUNNING** |  | Shard 6/32 (bodies with enumeration index = 6 mod 32; enumeration = lengths 1..5 in itertools.product order over the 19-symbol alphabet of check_programs.ALPHAB |
| `05b-compaction-programs-exh-len5-07of32` | 05b-compaction | EXH | **RUNNING** |  | Shard 7/32 (bodies with enumeration index = 7 mod 32; enumeration = lengths 1..5 in itertools.product order over the 19-symbol alphabet of check_programs.ALPHAB |
| `05b-compaction-programs-exh-len5-08of32` | 05b-compaction | EXH | **RUNNING** |  | Shard 8/32 (bodies with enumeration index = 8 mod 32; enumeration = lengths 1..5 in itertools.product order over the 19-symbol alphabet of check_programs.ALPHAB |
| `05b-compaction-programs-exh-len5-09of32` | 05b-compaction | EXH | **RUNNING** |  | Shard 9/32 (bodies with enumeration index = 9 mod 32; enumeration = lengths 1..5 in itertools.product order over the 19-symbol alphabet of check_programs.ALPHAB |
| `05b-compaction-programs-exh-len5-10of32` | 05b-compaction | EXH | **RUNNING** |  | Shard 10/32 (bodies with enumeration index = 10 mod 32; enumeration = lengths 1..5 in itertools.product order over the 19-symbol alphabet of check_programs.ALPH |
| `05b-compaction-programs-exh-len5-11of32` | 05b-compaction | EXH | **RUNNING** |  | Shard 11/32 (bodies with enumeration index = 11 mod 32; enumeration = lengths 1..5 in itertools.product order over the 19-symbol alphabet of check_programs.ALPH |
| `05b-compaction-programs-exh-len5-12of32` | 05b-compaction | EXH | **RUNNING** |  | Shard 12/32 (bodies with enumeration index = 12 mod 32; enumeration = lengths 1..5 in itertools.product order over the 19-symbol alphabet of check_programs.ALPH |
| `05b-compaction-programs-exh-len5-13of32` | 05b-compaction | EXH | **RUNNING** |  | Shard 13/32 (bodies with enumeration index = 13 mod 32; enumeration = lengths 1..5 in itertools.product order over the 19-symbol alphabet of check_programs.ALPH |
| `05b-compaction-bmc-traces-deep9-0of5` | 05b-compaction | BMC | **PENDING** |  | Shard 0/5 (traces whose first frame is symbol #0 of [N0,W0,W2,SI0,SC1]): for every trace of <=9 frames over {N0,W0,W2,SI0,SC1}(+final HALT) and every compaction |
| `05b-compaction-bmc-traces-deep9-1of5` | 05b-compaction | BMC | **PENDING** |  | Shard 1/5 (traces whose first frame is symbol #1 of [N0,W0,W2,SI0,SC1]): for every trace of <=9 frames over {N0,W0,W2,SI0,SC1}(+final HALT) and every compaction |
| `05b-compaction-bmc-traces-deep9-2of5` | 05b-compaction | BMC | **PENDING** |  | Shard 2/5 (traces whose first frame is symbol #2 of [N0,W0,W2,SI0,SC1]): for every trace of <=9 frames over {N0,W0,W2,SI0,SC1}(+final HALT) and every compaction |
| `05b-compaction-bmc-traces-deep9-3of5` | 05b-compaction | BMC | **PENDING** |  | Shard 3/5 (traces whose first frame is symbol #3 of [N0,W0,W2,SI0,SC1]): for every trace of <=9 frames over {N0,W0,W2,SI0,SC1}(+final HALT) and every compaction |
| `05b-compaction-bmc-traces-deep9-4of5` | 05b-compaction | BMC | **PENDING** |  | Shard 4/5 (traces whose first frame is symbol #4 of [N0,W0,W2,SI0,SC1]): for every trace of <=9 frames over {N0,W0,W2,SI0,SC1}(+final HALT) and every compaction |
| `05b-compaction-bmc-traces-full-tail2` | 05b-compaction | BMC | **PENDING** |  | Same as bmc-traces-full-tail3 with tail=2 (shows the third tail frame is not needed). |
| `05b-compaction-bmc-traces-full-tail3` | 05b-compaction | BMC | **PENDING** |  | For every trace of <=7 frames over symbols {N0,N4,W0,W2,W4,SI0,SI2,SC0,SC1,SC5}(+final HALT), for every compaction schedule, the real select_frames(tail=3) keep |
| `05b-compaction-programs-exh-len5-14of32` | 05b-compaction | EXH | **PENDING** |  | Shard 14/32 (bodies with enumeration index = 14 mod 32; enumeration = lengths 1..5 in itertools.product order over the 19-symbol alphabet of check_programs.ALPH |
| `05b-compaction-programs-exh-len5-15of32` | 05b-compaction | EXH | **PENDING** |  | Shard 15/32 (bodies with enumeration index = 15 mod 32; enumeration = lengths 1..5 in itertools.product order over the 19-symbol alphabet of check_programs.ALPH |
| `05b-compaction-programs-exh-len5-16of32` | 05b-compaction | EXH | **PENDING** |  | Shard 16/32 (bodies with enumeration index = 16 mod 32; enumeration = lengths 1..5 in itertools.product order over the 19-symbol alphabet of check_programs.ALPH |
| `05b-compaction-programs-exh-len5-17of32` | 05b-compaction | EXH | **PENDING** |  | Shard 17/32 (bodies with enumeration index = 17 mod 32; enumeration = lengths 1..5 in itertools.product order over the 19-symbol alphabet of check_programs.ALPH |
| `05b-compaction-programs-exh-len5-18of32` | 05b-compaction | EXH | **PENDING** |  | Shard 18/32 (bodies with enumeration index = 18 mod 32; enumeration = lengths 1..5 in itertools.product order over the 19-symbol alphabet of check_programs.ALPH |
| `05b-compaction-programs-exh-len5-19of32` | 05b-compaction | EXH | **PENDING** |  | Shard 19/32 (bodies with enumeration index = 19 mod 32; enumeration = lengths 1..5 in itertools.product order over the 19-symbol alphabet of check_programs.ALPH |
| `05b-compaction-programs-exh-len5-20of32` | 05b-compaction | EXH | **PENDING** |  | Shard 20/32 (bodies with enumeration index = 20 mod 32; enumeration = lengths 1..5 in itertools.product order over the 19-symbol alphabet of check_programs.ALPH |
| `05b-compaction-programs-exh-len5-21of32` | 05b-compaction | EXH | **PENDING** |  | Shard 21/32 (bodies with enumeration index = 21 mod 32; enumeration = lengths 1..5 in itertools.product order over the 19-symbol alphabet of check_programs.ALPH |
| `05b-compaction-programs-exh-len5-22of32` | 05b-compaction | EXH | **PENDING** |  | Shard 22/32 (bodies with enumeration index = 22 mod 32; enumeration = lengths 1..5 in itertools.product order over the 19-symbol alphabet of check_programs.ALPH |
| `05b-compaction-programs-exh-len5-23of32` | 05b-compaction | EXH | **PENDING** |  | Shard 23/32 (bodies with enumeration index = 23 mod 32; enumeration = lengths 1..5 in itertools.product order over the 19-symbol alphabet of check_programs.ALPH |
| `05b-compaction-programs-exh-len5-24of32` | 05b-compaction | EXH | **PENDING** |  | Shard 24/32 (bodies with enumeration index = 24 mod 32; enumeration = lengths 1..5 in itertools.product order over the 19-symbol alphabet of check_programs.ALPH |
| `05b-compaction-programs-exh-len5-25of32` | 05b-compaction | EXH | **PENDING** |  | Shard 25/32 (bodies with enumeration index = 25 mod 32; enumeration = lengths 1..5 in itertools.product order over the 19-symbol alphabet of check_programs.ALPH |
| `05b-compaction-programs-exh-len5-26of32` | 05b-compaction | EXH | **PENDING** |  | Shard 26/32 (bodies with enumeration index = 26 mod 32; enumeration = lengths 1..5 in itertools.product order over the 19-symbol alphabet of check_programs.ALPH |
| `05b-compaction-programs-exh-len5-27of32` | 05b-compaction | EXH | **PENDING** |  | Shard 27/32 (bodies with enumeration index = 27 mod 32; enumeration = lengths 1..5 in itertools.product order over the 19-symbol alphabet of check_programs.ALPH |
| `05b-compaction-programs-exh-len5-28of32` | 05b-compaction | EXH | **PENDING** |  | Shard 28/32 (bodies with enumeration index = 28 mod 32; enumeration = lengths 1..5 in itertools.product order over the 19-symbol alphabet of check_programs.ALPH |
| `05b-compaction-programs-exh-len5-29of32` | 05b-compaction | EXH | **PENDING** |  | Shard 29/32 (bodies with enumeration index = 29 mod 32; enumeration = lengths 1..5 in itertools.product order over the 19-symbol alphabet of check_programs.ALPH |
| `05b-compaction-programs-exh-len5-30of32` | 05b-compaction | EXH | **PENDING** |  | Shard 30/32 (bodies with enumeration index = 30 mod 32; enumeration = lengths 1..5 in itertools.product order over the 19-symbol alphabet of check_programs.ALPH |
| `05b-compaction-programs-exh-len5-31of32` | 05b-compaction | EXH | **PENDING** |  | Shard 31/32 (bodies with enumeration index = 31 mod 32; enumeration = lengths 1..5 in itertools.product order over the 19-symbol alphabet of check_programs.ALPH |
| `05b-compaction-programs-random-search` | 05b-compaction | other | **PENDING** |  | ADVERSARIAL SEARCH (battery, expected INCONCLUSIVE): 20,000 random programs of 5..16 instructions over the 19-symbol alphabet, real driver + real select_frames  |
| `05b-memread-memcam-real-3of8` | 05b-memory-read-path | EXH | **PENDING** |  | L22 head-7 memory CAM (real tier) for query positions [20066,23170): (a) a live exact-match key at age a wins with softmax mass on wrong-valued rows < 1/4 for e |
| `05b-memread-memcam-real-4of8` | 05b-memory-read-path | EXH | **PENDING** |  | L22 head-7 memory CAM (real tier) for query positions [23170,25905): (a) a live exact-match key at age a wins with softmax mass on wrong-valued rows < 1/4 for e |
| `05b-memread-memcam-real-5of8` | 05b-memory-read-path | EXH | **PENDING** |  | L22 head-7 memory CAM (real tier) for query positions [25905,28377): (a) a live exact-match key at age a wins with softmax mass on wrong-valued rows < 1/4 for e |
| `05b-memread-memcam-real-6of8` | 05b-memory-read-path | EXH | **PENDING** |  | L22 head-7 memory CAM (real tier) for query positions [28377,30651): (a) a live exact-match key at age a wins with softmax mass on wrong-valued rows < 1/4 for e |
| `05b-memread-memcam-real-7of8` | 05b-memory-read-path | EXH | **PENDING** |  | L22 head-7 memory CAM (real tier) for query positions [30651,32768): (a) a live exact-match key at age a wins with softmax mass on wrong-valued rows < 1/4 for e |
| `05b-memread-memcam-robust-0of8` | 05b-memory-read-path | EXH | **PENDING** |  | L22 head-7 memory CAM (robust tier) for query positions [0,11585): (a) a live exact-match key at age a wins with softmax mass on wrong-valued rows < 1/4 for eve |
| `05b-memread-memcam-robust-1of8` | 05b-memory-read-path | EXH | **PENDING** |  | L22 head-7 memory CAM (robust tier) for query positions [11585,16384): (a) a live exact-match key at age a wins with softmax mass on wrong-valued rows < 1/4 for |
| `05b-memread-memcam-robust-2of8` | 05b-memory-read-path | EXH | **PENDING** |  | L22 head-7 memory CAM (robust tier) for query positions [16384,20066): (a) a live exact-match key at age a wins with softmax mass on wrong-valued rows < 1/4 for |
| `05b-memread-memcam-robust-3of8` | 05b-memory-read-path | EXH | **PENDING** |  | L22 head-7 memory CAM (robust tier) for query positions [20066,23170): (a) a live exact-match key at age a wins with softmax mass on wrong-valued rows < 1/4 for |
| `05b-memread-memcam-robust-4of8` | 05b-memory-read-path | EXH | **PENDING** |  | L22 head-7 memory CAM (robust tier) for query positions [23170,25905): (a) a live exact-match key at age a wins with softmax mass on wrong-valued rows < 1/4 for |
| `05b-memread-memcam-robust-5of8` | 05b-memory-read-path | EXH | **PENDING** |  | L22 head-7 memory CAM (robust tier) for query positions [25905,28377): (a) a live exact-match key at age a wins with softmax mass on wrong-valued rows < 1/4 for |
| `05b-memread-memcam-robust-6of8` | 05b-memory-read-path | EXH | **PENDING** |  | L22 head-7 memory CAM (robust tier) for query positions [28377,30651): (a) a live exact-match key at age a wins with softmax mass on wrong-valued rows < 1/4 for |
| `05b-memread-memcam-robust-7of8` | 05b-memory-read-path | EXH | **PENDING** |  | L22 head-7 memory CAM (robust tier) for query positions [30651,32768): (a) a live exact-match key at age a wins with softmax mass on wrong-valued rows < 1/4 for |
| `05bstep-coo-attrib` | 05b-step-opcodes | other | **PENDING** |  | MEASUREMENT: for each of the 37 COO-wrong positions, first sublayer where COO departs from CSR at that row and whether the COO residual is still inside the deco |
| `05bstep-hyp-battery` | 05b-step-opcodes | other | **PENDING** |  | BATTERY (not proof): residuals satisfy H_DEC(0.25) at every emitting row and H_F(0.1) at every query/anchor/other row on the 34 gate programs + 300 random wired |
| `05bstep-markers-a` | 05b-step-opcodes | EXH | **PENDING** |  | MARKER units (imm,lea,psh,jmp,jsr,bz,bnz,ent,adj,nop): at offsets 5,10,15,20,25 (MST/MNP),34 the emitted marker is correct for every own byte token 0..255 (laye |
| `05bstep-markers-b` | 05b-step-opcodes | EXH | **PENDING** |  | MARKER units (add,sub,or,xor,and,mul,shl,shr): at offsets 5,10,15,20,25 (MST/MNP),34 the emitted marker is correct for every own byte token 0..255 (layer-0 subs |
| `05bstep-markers-c` | 05b-step-opcodes | EXH | **PENDING** |  | MARKER units (eq,ne,lt,gt,le,ge,si,sc,li,lc,lev): at offsets 5,10,15,20,25 (MST/MNP),34 the emitted marker is correct for every own byte token 0..255 (layer-0 s |
| `05bstep-reg-add-PC` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT ADD PC register bytes 0-3 (conditional on H_ROW/H_NOM, 1 reference context): carry derivation exhaustive over all 2^17 (a',b',c') per byte row 1-3, and byt |
| `05bstep-reg-add-SP` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT ADD SP register bytes 0-3 (conditional on H_ROW/H_NOM, 1 reference context): carry derivation exhaustive over all 2^17 (a',b',c') per byte row 1-3, and byt |
| `05bstep-reg-adj-SP` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT ADJ SP register bytes 0-3 (conditional on H_ROW/H_NOM, 1 reference context): carry derivation exhaustive over all 2^17 (a',b',c') per byte row 1-3, and byt |
| `05bstep-reg-bnz-PC-ax0` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT BNZ PC register bytes 0-3 (conditional on H_ROW/H_NOM, 1 reference context): carry derivation exhaustive over all 2^17 (a',b',c') per byte row 1-3, and byt |
| `05bstep-reg-bnz-PC-axnz` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT BNZ PC register bytes 0-3 (conditional on H_ROW/H_NOM, 1 reference context): carry derivation exhaustive over all 2^17 (a',b',c') per byte row 1-3, and byt |
| `05bstep-reg-bz-PC-ax0` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT BZ PC register bytes 0-3 (conditional on H_ROW/H_NOM, 1 reference context): carry derivation exhaustive over all 2^17 (a',b',c') per byte row 1-3, and byte |
| `05bstep-reg-bz-PC-axnz` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT BZ PC register bytes 0-3 (conditional on H_ROW/H_NOM, 1 reference context): carry derivation exhaustive over all 2^17 (a',b',c') per byte row 1-3, and byte |
| `05bstep-reg-ent-BP` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT ENT BP register bytes 0-3 (conditional on H_ROW/H_NOM, 1 reference context): carry derivation exhaustive over all 2^17 (a',b',c') per byte row 1-3, and byt |
| `05bstep-reg-ent-SP` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT ENT SP register bytes 0-3 (conditional on H_ROW/H_NOM, 1 reference context): carry derivation exhaustive over all 2^17 (a',b',c') per byte row 1-3, and byt |
| `05bstep-reg-imm-AX` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT IMM AX register bytes 0-3 (conditional on H_ROW/H_NOM, 1 reference context): carry derivation exhaustive over all 2^17 (a',b',c') per byte row 1-3, and byt |
| `05bstep-reg-imm-BP` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT IMM BP register bytes 0-3 (conditional on H_ROW/H_NOM, 1 reference context): carry derivation exhaustive over all 2^17 (a',b',c') per byte row 1-3, and byt |
| `05bstep-reg-imm-PC` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT IMM PC register bytes 0-3 (conditional on H_ROW/H_NOM, 1 reference context): carry derivation exhaustive over all 2^17 (a',b',c') per byte row 1-3, and byt |
| `05bstep-reg-imm-SP` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT IMM SP register bytes 0-3 (conditional on H_ROW/H_NOM, 1 reference context): carry derivation exhaustive over all 2^17 (a',b',c') per byte row 1-3, and byt |
| `05bstep-reg-jmp-PC` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT JMP PC register bytes 0-3 (conditional on H_ROW/H_NOM, 1 reference context): carry derivation exhaustive over all 2^17 (a',b',c') per byte row 1-3, and byt |
| `05bstep-reg-jsr-MADDR` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT jsr-MADDR (conditional on H_ROW/H_NOM, 1 context): carry derivation exhaustive over 2^17 per byte row, byte emission exhaustive over all 256 source values  |
| `05bstep-reg-jsr-MVAL` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT jsr-MVAL (conditional on H_ROW/H_NOM, 1 context): carry derivation exhaustive over 2^17 per byte row, byte emission exhaustive over all 256 source values x |
| `05bstep-reg-jsr-PC` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT JSR PC register bytes 0-3 (conditional on H_ROW/H_NOM, 1 reference context): carry derivation exhaustive over all 2^17 (a',b',c') per byte row 1-3, and byt |
| `05bstep-reg-jsr-SP` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT JSR SP register bytes 0-3 (conditional on H_ROW/H_NOM, 1 reference context): carry derivation exhaustive over all 2^17 (a',b',c') per byte row 1-3, and byt |
| `05bstep-reg-lea-AX` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT LEA AX register bytes 0-3 (conditional on H_ROW/H_NOM, 1 reference context): carry derivation exhaustive over all 2^17 (a',b',c') per byte row 1-3, and byt |
| `05bstep-reg-li-PC` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT li-PC (conditional on H_ROW/H_NOM, 1 context): carry derivation exhaustive over 2^17 per byte row, byte emission exhaustive over all 256 source values x re |
| `05bstep-reg-psh-AX` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT PSH AX register bytes 0-3 (conditional on H_ROW/H_NOM, 1 reference context): carry derivation exhaustive over all 2^17 (a',b',c') per byte row 1-3, and byt |
| `05bstep-reg-psh-MADDR` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT psh-MADDR (conditional on H_ROW/H_NOM, 1 context): carry derivation exhaustive over 2^17 per byte row, byte emission exhaustive over all 256 source values  |
| `05bstep-reg-psh-MVAL` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT psh-MVAL (conditional on H_ROW/H_NOM, 1 context): carry derivation exhaustive over 2^17 per byte row, byte emission exhaustive over all 256 source values x |
| `05bstep-reg-psh-PC` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT PSH PC register bytes 0-3 (conditional on H_ROW/H_NOM, 1 reference context): carry derivation exhaustive over all 2^17 (a',b',c') per byte row 1-3, and byt |
| `05bstep-reg-psh-SP` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT PSH SP register bytes 0-3 (conditional on H_ROW/H_NOM, 1 reference context): carry derivation exhaustive over all 2^17 (a',b',c') per byte row 1-3, and byt |
| `05bstep-reg-psh-STK` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT PSH STK register bytes 0-3 (conditional on H_ROW/H_NOM, 1 reference context): carry derivation exhaustive over all 2^17 (a',b',c') per byte row 1-3, and by |
| `05bstep-reg-sc-MADDR` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT sc-MADDR (conditional on H_ROW/H_NOM, 1 context): carry derivation exhaustive over 2^17 per byte row, byte emission exhaustive over all 256 source values x |
| `05bstep-reg-sc-SP` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT sc-SP (conditional on H_ROW/H_NOM, 1 context): carry derivation exhaustive over 2^17 per byte row, byte emission exhaustive over all 256 source values x re |
| `05bstep-reg-si-MADDR` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT si-MADDR (conditional on H_ROW/H_NOM, 1 context): carry derivation exhaustive over 2^17 per byte row, byte emission exhaustive over all 256 source values x |
| `05bstep-reg-si-MVAL` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT si-MVAL (conditional on H_ROW/H_NOM, 1 context): carry derivation exhaustive over 2^17 per byte row, byte emission exhaustive over all 256 source values x  |
| `05bstep-reg-si-SP` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT si-SP (conditional on H_ROW/H_NOM, 1 context): carry derivation exhaustive over 2^17 per byte row, byte emission exhaustive over all 256 source values x re |
| `05bstep-unit-alu-add-0` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT alu:add:0 (conditional on H_ROW/H_NOM, 2 reference contexts): ADD/SUB AX byte j: STKB=pat(a),AXB2=pat(b) all (a,b) x realised carry-in set -> token byte of |
| `05bstep-unit-alu-add-1` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT ADD AX byte 1 (conditional on H_ROW/H_NOM, 2 contexts): carry derivation exhaustive over all 2^17 (a',b',c') -> CIN == true carry, then emission exhaustive |
| `05bstep-unit-alu-add-2` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT ADD AX byte 2 (conditional on H_ROW/H_NOM, 2 contexts): carry derivation exhaustive over all 2^17 (a',b',c') -> CIN == true carry, then emission exhaustive |
| `05bstep-unit-alu-add-3` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT ADD AX byte 3 (conditional on H_ROW/H_NOM, 2 contexts): carry derivation exhaustive over all 2^17 (a',b',c') -> CIN == true carry, then emission exhaustive |
| `05bstep-unit-alu-sub-0` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT alu:sub:0 (conditional on H_ROW/H_NOM, 2 reference contexts): ADD/SUB AX byte j: STKB=pat(a),AXB2=pat(b) all (a,b) x realised carry-in set -> token byte of |
| `05bstep-unit-alu-sub-1` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT SUB AX byte 1 (conditional on H_ROW/H_NOM, 2 contexts): carry derivation exhaustive over all 2^17 (a',b',c') -> CIN == true carry, then emission exhaustive |
| `05bstep-unit-alu-sub-2` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT SUB AX byte 2 (conditional on H_ROW/H_NOM, 2 contexts): carry derivation exhaustive over all 2^17 (a',b',c') -> CIN == true carry, then emission exhaustive |
| `05bstep-unit-alu-sub-3` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT SUB AX byte 3 (conditional on H_ROW/H_NOM, 2 contexts): carry derivation exhaustive over all 2^17 (a',b',c') -> CIN == true carry, then emission exhaustive |
| `05bstep-unit-bw-and-0` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT bw:and:0 (conditional on H_ROW/H_NOM, 2 reference contexts): bitwise OP on AX byte j: L3-attn STKB=pat(a),AXB2=pat(b) all 65,536 (a,b) -> token OP(a,b) + d |
| `05bstep-unit-bw-and-1` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT bw:and:1 (conditional on H_ROW/H_NOM, 2 reference contexts): bitwise OP on AX byte j: L3-attn STKB=pat(a),AXB2=pat(b) all 65,536 (a,b) -> token OP(a,b) + d |
| `05bstep-unit-bw-and-2` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT bw:and:2 (conditional on H_ROW/H_NOM, 2 reference contexts): bitwise OP on AX byte j: L3-attn STKB=pat(a),AXB2=pat(b) all 65,536 (a,b) -> token OP(a,b) + d |
| `05bstep-unit-bw-and-3` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT bw:and:3 (conditional on H_ROW/H_NOM, 2 reference contexts): bitwise OP on AX byte j: L3-attn STKB=pat(a),AXB2=pat(b) all 65,536 (a,b) -> token OP(a,b) + d |
| `05bstep-unit-bw-or-0` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT bw:or:0 (conditional on H_ROW/H_NOM, 2 reference contexts): bitwise OP on AX byte j: L3-attn STKB=pat(a),AXB2=pat(b) all 65,536 (a,b) -> token OP(a,b) + de |
| `05bstep-unit-bw-or-1` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT bw:or:1 (conditional on H_ROW/H_NOM, 2 reference contexts): bitwise OP on AX byte j: L3-attn STKB=pat(a),AXB2=pat(b) all 65,536 (a,b) -> token OP(a,b) + de |
| `05bstep-unit-bw-or-2` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT bw:or:2 (conditional on H_ROW/H_NOM, 2 reference contexts): bitwise OP on AX byte j: L3-attn STKB=pat(a),AXB2=pat(b) all 65,536 (a,b) -> token OP(a,b) + de |
| `05bstep-unit-bw-or-3` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT bw:or:3 (conditional on H_ROW/H_NOM, 2 reference contexts): bitwise OP on AX byte j: L3-attn STKB=pat(a),AXB2=pat(b) all 65,536 (a,b) -> token OP(a,b) + de |
| `05bstep-unit-bw-xor-0` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT bw:xor:0 (conditional on H_ROW/H_NOM, 2 reference contexts): bitwise OP on AX byte j: L3-attn STKB=pat(a),AXB2=pat(b) all 65,536 (a,b) -> token OP(a,b) + d |
| `05bstep-unit-bw-xor-1` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT bw:xor:1 (conditional on H_ROW/H_NOM, 2 reference contexts): bitwise OP on AX byte j: L3-attn STKB=pat(a),AXB2=pat(b) all 65,536 (a,b) -> token OP(a,b) + d |
| `05bstep-unit-bw-xor-2` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT bw:xor:2 (conditional on H_ROW/H_NOM, 2 reference contexts): bitwise OP on AX byte j: L3-attn STKB=pat(a),AXB2=pat(b) all 65,536 (a,b) -> token OP(a,b) + d |
| `05bstep-unit-bw-xor-3` | 05b-step-opcodes | EXH | **PENDING** |  | UNIT bw:xor:3 (conditional on H_ROW/H_NOM, 2 reference contexts): bitwise OP on AX byte j: L3-attn STKB=pat(a),AXB2=pat(b) all 65,536 (a,b) -> token OP(a,b) + d |
| `bytemem-cellseq-wrap-f0of4` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real ByteMemoryCAMCell on the real row log (_Lane audit: cell read_word vs shortcut, both vs independent dict memory): every sequence of <=4 stores (word tagged |
| `bytemem-cellseq-wrap-f1of4` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real ByteMemoryCAMCell on the real row log (_Lane audit: cell read_word vs shortcut, both vs independent dict memory): every sequence of <=4 stores (word tagged |
| `bytemem-cellseq-wrap-f2of4` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real ByteMemoryCAMCell on the real row log (_Lane audit: cell read_word vs shortcut, both vs independent dict memory): every sequence of <=4 stores (word tagged |
| `bytemem-cellseq-wrap-f3of4` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real ByteMemoryCAMCell on the real row log (_Lane audit: cell read_word vs shortcut, both vs independent dict memory): every sequence of <=4 stores (word tagged |
| `bytemem-shim-w0-f0of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 0x10 |
| `bytemem-shim-w0-f1of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 0x10 |
| `bytemem-shim-w0-f2of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 0x10 |
| `bytemem-shim-w0-f3of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 0x10 |
| `bytemem-shim-w0-f4of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 0x10 |
| `bytemem-shim-w0-f5of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 0x10 |
| `bytemem-shim-w0-f6of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 0x10 |
| `bytemem-shim-w0-f7of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 0x10 |
| `bytemem-shim-w1-f0of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 64K  |
| `bytemem-shim-w1-f1of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 64K  |
| `bytemem-shim-w1-f2of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 64K  |
| `bytemem-shim-w1-f3of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 64K  |
| `bytemem-shim-w1-f4of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 64K  |
| `bytemem-shim-w1-f5of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 64K  |
| `bytemem-shim-w1-f6of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 64K  |
| `bytemem-shim-w1-f7of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 64K  |
| `bytemem-shim-w2-f0of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 0..7 |
| `bytemem-shim-w2-f1of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 0..7 |
| `bytemem-shim-w2-f2of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 0..7 |
| `bytemem-shim-w2-f3of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 0..7 |
| `bytemem-shim-w2-f4of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 0..7 |
| `bytemem-shim-w2-f5of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 0..7 |
| `bytemem-shim-w2-f6of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 0..7 |
| `bytemem-shim-w2-f7of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window 0..7 |
| `bytemem-shim-w3-f0of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window top  |
| `bytemem-shim-w3-f1of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window top  |
| `bytemem-shim-w3-f2of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window top  |
| `bytemem-shim-w3-f3of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window top  |
| `bytemem-shim-w3-f4of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window top  |
| `bytemem-shim-w3-f5of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window top  |
| `bytemem-shim-w3-f6of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window top  |
| `bytemem-shim-w3-f7of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in window top  |
| `bytemem-z3-fp64` | byte-memory (bytecell + bytecam shim) | Z3 | **PENDING** |  | Z3 unsat, IEEE binary64 (RNE; floor=RTN), built constants: ZD one decompose round on every 32-bit x (load, x*inv256, floor, -256*nx, x+(-256nx) all exact; byte= |
| `bytemem-z3-seq5` | byte-memory (bytecell + bytecam shim) | BMC | **PENDING** |  | Z3 unsat: for every sequence of 1..5 symbolic word/byte stores at any 32-bit addresses (overlap, unaligned, wrap) and values, last-match 4-byte compose == flat  |
| `bytemem-z3-seq6` | byte-memory (bytecell + bytecam shim) | BMC | **PENDING** |  | Z3 unsat: for every sequence of 1..6 symbolic word/byte stores at any 32-bit addresses (overlap, unaligned, wrap) and values, last-match 4-byte compose == flat  |
| `fastpath-ownforward-cex` | fastpath-soundness | other | **PENDING** |  | EXPECTED REFUTED. Claim under test: the own-forward emulator (c4_min/ownforward/gen_emulator.py, run ON the fp64 machine) reproduces the real machine's per-step |
| `fastpath-recip-shard-04of16` | fastpath-soundness | EXH | **PENDING** |  | tier2_core GraphFp64VM._recip is bit-identical (fp64 bit pattern) to shipped fp64_whole.reciprocal_logsink_batched for every divisor in [1073741824, 1342177280) |
| `fastpath-recip-shard-05of16` | fastpath-soundness | EXH | **PENDING** |  | tier2_core GraphFp64VM._recip is bit-identical (fp64 bit pattern) to shipped fp64_whole.reciprocal_logsink_batched for every divisor in [1342177280, 1610612736) |
| `fastpath-recip-shard-06of16` | fastpath-soundness | EXH | **PENDING** |  | tier2_core GraphFp64VM._recip is bit-identical (fp64 bit pattern) to shipped fp64_whole.reciprocal_logsink_batched for every divisor in [1610612736, 1879048192) |
| `fastpath-recip-shard-07of16` | fastpath-soundness | EXH | **PENDING** |  | tier2_core GraphFp64VM._recip is bit-identical (fp64 bit pattern) to shipped fp64_whole.reciprocal_logsink_batched for every divisor in [1879048192, 2147483648) |
| `fastpath-recip-shard-08of16` | fastpath-soundness | EXH | **PENDING** |  | tier2_core GraphFp64VM._recip is bit-identical (fp64 bit pattern) to shipped fp64_whole.reciprocal_logsink_batched for every divisor in [2147483648, 2415919104) |
| `fastpath-recip-shard-09of16` | fastpath-soundness | EXH | **PENDING** |  | tier2_core GraphFp64VM._recip is bit-identical (fp64 bit pattern) to shipped fp64_whole.reciprocal_logsink_batched for every divisor in [2415919104, 2684354560) |
| `fastpath-recip-shard-10of16` | fastpath-soundness | EXH | **PENDING** |  | tier2_core GraphFp64VM._recip is bit-identical (fp64 bit pattern) to shipped fp64_whole.reciprocal_logsink_batched for every divisor in [2684354560, 2952790016) |
| `fastpath-recip-shard-11of16` | fastpath-soundness | EXH | **PENDING** |  | tier2_core GraphFp64VM._recip is bit-identical (fp64 bit pattern) to shipped fp64_whole.reciprocal_logsink_batched for every divisor in [2952790016, 3221225472) |
| `fastpath-recip-shard-12of16` | fastpath-soundness | EXH | **PENDING** |  | tier2_core GraphFp64VM._recip is bit-identical (fp64 bit pattern) to shipped fp64_whole.reciprocal_logsink_batched for every divisor in [3221225472, 3489660928) |
| `fastpath-recip-shard-13of16` | fastpath-soundness | EXH | **PENDING** |  | tier2_core GraphFp64VM._recip is bit-identical (fp64 bit pattern) to shipped fp64_whole.reciprocal_logsink_batched for every divisor in [3489660928, 3758096384) |
| `fastpath-recip-shard-14of16` | fastpath-soundness | EXH | **PENDING** |  | tier2_core GraphFp64VM._recip is bit-identical (fp64 bit pattern) to shipped fp64_whole.reciprocal_logsink_batched for every divisor in [3758096384, 4026531840) |
| `fastpath-recip-shard-15of16` | fastpath-soundness | EXH | **PENDING** |  | tier2_core GraphFp64VM._recip is bit-identical (fp64 bit pattern) to shipped fp64_whole.reciprocal_logsink_batched for every divisor in [4026531840, 4294967296) |
| `fixsv-adversarial-fp32` | tier-2 default acceptance rule (fp32) | TEST | **PENDING** |  | DEFAULT verify_pack (C0-C7) on the fp32 adapter rejects the adversarial drafts with accepted prefix == stock fp32 serial prefix, and accepts the honest draft in |
| `fixsv-ownforward-gate-branch` | own-forward fp64 gate branch (fixed generator) | TEST | **PENDING** |  | the fixed own-forward emulator run ON the fp64 machine reproduces the real machine's per-step trace and write log for battery program 'branch' |
| `fixsv-ownforward-gate-cmpmix` | own-forward fp64 gate cmpmix (fixed generator) | TEST | **PENDING** |  | the fixed own-forward emulator run ON the fp64 machine reproduces the real machine's per-step trace and write log for battery program 'cmpmix' |
| `fixsv-ownforward-gate-divbig` | own-forward fp64 gate divbig (fixed generator) | TEST | **PENDING** |  | the fixed own-forward emulator run ON the fp64 machine reproduces the real machine's per-step trace and write log for battery program 'divbig' |
| `fixsv-ownforward-gate-helpers-fp32` | own-forward fp32 helpers gate (fixed generator) | TEST | **PENDING** |  | the fixed emulator's shl/shr/divmod, run ON the fp32 machine, equal the machine's native SHL/SHR/DIV/MOD and the ISA spec on 22 edge cases |
| `fixsv-ownforward-gate-helpers` | own-forward fp64 gate helpers (fixed generator) | TEST | **PENDING** |  | the fixed emulator's shl/shr/divmod, run ON the fp64 machine, equal the machine's native SHL/SHR/DIV/MOD and the ISA spec on 22 edge cases incl. -8>>1, 5<<-1, 7 |
| `fixsv-ownforward-gate-shiftsign` | own-forward fp64 gate shiftsign (fixed generator) | TEST | **PENDING** |  | the fixed own-forward emulator run ON the fp64 machine reproduces the real machine's per-step trace and write log for battery program 'shiftsign' |
| `fixsv-ownforward-gate-straightline` | own-forward fp64 gate straightline (fixed generator) | TEST | **PENDING** |  | the fixed own-forward emulator run ON the fp64 machine reproduces the real machine's per-step trace and write log for battery program 'straightline' |
| `fixsv-ownforward-tv` | own-forward emulator (fixed generator, 46b0f373) | Z3 | **PENDING** |  | The whole generated own-forward emulator C (fixed shl/shr/divmod) equals the fp64 package step for every opcode of the emulator op set (29 ops incl. SHL/SHR for |
| `fixsv-sound-corpus-cpu` | tier-2 sound rule, honest drafts, full 1096 corpus (CPU) | TEST | **PENDING** |  | Under the DEFAULT sound rule all 1096 corpus programs (84,908 steps) are accepted complete+halted per step on fp64 and fp32 (CPU, B=512, K=64), plus old-vs-new  |
| `fixsv-throughput-gpu-bench32` | tier-2 throughput sound vs unsafe (GPU, fp32 shiftmix) | TEST | **PENDING** |  | measurement only: fp32 shiftmix graph B=4096 K=100 1 round, sound vs UNSAFE rule back to back |
| `fixsv-throughput-gpu-bench64` | tier-2 throughput sound vs unsafe (GPU, fp64 loop300k) | TEST | **PENDING** |  | measurement only: fp64 loop300k graph+eager B=4096 K=250 2 rounds, sound vs UNSAFE rule back to back, nvidia-smi snapshot per row |
| `fixsv-throughput-gpu-corpus` | tier-2 sound rule corpus (GPU graph) + throughput | TEST | **PENDING** |  | Under the DEFAULT sound rule all 1096 corpus programs are accepted complete+halted on fp64 and fp32 (GPU graph, B=4096, K=64); old-vs-new verify throughput |
| `gaps-a1-interp-proof-rerun-and-div-round` | coverage-gaps | EXH+Z3 | **PENDING** |  | (i) interp_proof.py --full re-run on the CURRENT minflop_machine reproduces every committed verdict leaf of interp_sae/results/interp_proof.json (P1-P11; P9 eps |
| `gaps-host-placement` | coverage-gaps | Z3 | **PENDING** |  | host-placement identities: H1 depth-zero residual identity (float32 value identity for all finite activations; bitwise except -0), H2a reals MoE->dense any top- |
| `gaps-lean3-core` | coverage-gaps | LEAN | **PENDING** |  | analysis/interp_lean3.lean (34 theorems: bitwise_and/or/xor recombine for a,b<2^32, shl_place_value, shr_arith + shr_arith_bitvec all k<32, hat_zero_detect/eq_e |
| `gaps-stale-deployed-fp64pkg` | coverage-gaps | EXH+Z3 | **PENDING** |  | proof_deployed.py --full executed against the SHIPPED fp64 package hf_release/c4-vm-minflop (sys.modules aliased to package modules) reproduces every committed  |
| `gaps-stale-limbs-fp32pkg` | coverage-gaps | EXH | **PENDING** |  | proof_limbs.py (full) executed against the SHIPPED fp32 package (pkg-fp32 worktree, hf_release/c4-vm-minflop-fp32, modules aliased) reproduces every committed v |
| `gaps-stale-optpasses-fp64pkg` | coverage-gaps | EXH+Z3 | **PENDING** |  | proof_passes.py --full (W-B: P1/P2, P3 magic fold MF1-MF6, MUL_LEAN ML1-ML4 incl. all 2^32 half pairs, MEM_ORD MO1-MO3) executed against the SHIPPED fp64 packag |
| `minparam-div64-s0` | minparam-composed-step | EXH | **PENDING** |  | shipped fp64 Fp64WholeFullISAVM._divmod_candidates(v,d) == (v//d, v%d) for all v in [0,2^32) and all d in shard 0/8 of [1,2^32) (C4_OPT_MAGIC_FOLD=1 default) |
| `minparam-div64-s1` | minparam-composed-step | EXH | **PENDING** |  | shipped fp64 Fp64WholeFullISAVM._divmod_candidates(v,d) == (v//d, v%d) for all v in [0,2^32) and all d in shard 1/8 of [1,2^32) (C4_OPT_MAGIC_FOLD=1 default) |
| `minparam-div64-s2` | minparam-composed-step | EXH | **PENDING** |  | shipped fp64 Fp64WholeFullISAVM._divmod_candidates(v,d) == (v//d, v%d) for all v in [0,2^32) and all d in shard 2/8 of [1,2^32) (C4_OPT_MAGIC_FOLD=1 default) |
| `minparam-div64-s3` | minparam-composed-step | EXH | **PENDING** |  | shipped fp64 Fp64WholeFullISAVM._divmod_candidates(v,d) == (v//d, v%d) for all v in [0,2^32) and all d in shard 3/8 of [1,2^32) (C4_OPT_MAGIC_FOLD=1 default) |
| `minparam-div64-s4` | minparam-composed-step | EXH | **PENDING** |  | shipped fp64 Fp64WholeFullISAVM._divmod_candidates(v,d) == (v//d, v%d) for all v in [0,2^32) and all d in shard 4/8 of [1,2^32) (C4_OPT_MAGIC_FOLD=1 default) |
| `minparam-div64-s5` | minparam-composed-step | EXH | **PENDING** |  | shipped fp64 Fp64WholeFullISAVM._divmod_candidates(v,d) == (v//d, v%d) for all v in [0,2^32) and all d in shard 5/8 of [1,2^32) (C4_OPT_MAGIC_FOLD=1 default) |
| `minparam-div64-s6` | minparam-composed-step | EXH | **PENDING** |  | shipped fp64 Fp64WholeFullISAVM._divmod_candidates(v,d) == (v//d, v%d) for all v in [0,2^32) and all d in shard 6/8 of [1,2^32) (C4_OPT_MAGIC_FOLD=1 default) |
| `minparam-div64-s7` | minparam-composed-step | EXH | **PENDING** |  | shipped fp64 Fp64WholeFullISAVM._divmod_candidates(v,d) == (v//d, v%d) for all v in [0,2^32) and all d in shard 7/8 of [1,2^32) (C4_OPT_MAGIC_FOLD=1 default) |
| `minparam-op-fp32-CLOS` | minparam-composed-step | Z3 | **PENDING** |  | Per-opcode step lemma, fp32 CLOS (op 32): for every imm and every state satisfying I_fp32, in each of the 4 control cases (in-range/out-of-range x halted/not),  |
| `minparam-op-fp32-OPEN` | minparam-composed-step | Z3 | **PENDING** |  | Per-opcode step lemma, fp32 OPEN (op 30): for every imm and every state satisfying I_fp32, in each of the 4 control cases (in-range/out-of-range x halted/not),  |
| `minparam-op-fp32-PRTF` | minparam-composed-step | Z3 | **PENDING** |  | Per-opcode step lemma, fp32 PRTF (op 33): for every imm and every state satisfying I_fp32, in each of the 4 control cases (in-range/out-of-range x halted/not),  |
| `minparam-op-fp32-READ` | minparam-composed-step | Z3 | **PENDING** |  | Per-opcode step lemma, fp32 READ (op 31): for every imm and every state satisfying I_fp32, in each of the 4 control cases (in-range/out-of-range x halted/not),  |
| `minparam-op-fp64-CLOS` | minparam-composed-step | Z3 | **PENDING** |  | Per-opcode step lemma, fp64 CLOS (op 32): for every imm and every state satisfying I_fp64, in each of the 4 control cases (in-range/out-of-range x halted/not),  |
| `minparam-op-fp64-OPEN` | minparam-composed-step | Z3 | **PENDING** |  | Per-opcode step lemma, fp64 OPEN (op 30): for every imm and every state satisfying I_fp64, in each of the 4 control cases (in-range/out-of-range x halted/not),  |
| `minparam-op-fp64-PRTF` | minparam-composed-step | Z3 | **PENDING** |  | Per-opcode step lemma, fp64 PRTF (op 33): for every imm and every state satisfying I_fp64, in each of the 4 control cases (in-range/out-of-range x halted/not),  |
| `minparam-op-fp64-READ` | minparam-composed-step | Z3 | **PENDING** |  | Per-opcode step lemma, fp64 READ (op 31): for every imm and every state satisfying I_fp64, in each of the 4 control cases (in-range/out-of-range x halted/not),  |
| `minparam-step-fp32` | minparam-composed-step | Z3 | **PENDING** |  | For every opcode 0..39 except 34..37, every imm, every state satisfying I_fp32, in-range/out-of-range x halted/not: the shipped fp32 step() equals one iteration |
| `minparam-step-fp64` | minparam-composed-step | Z3 | **PENDING** |  | For every opcode 0..39 except 34..37, every imm, every state satisfying I_fp64, in-range/out-of-range x halted/not: the shipped fp64 step() equals one iteration |
| `minparam-units-bounded` | minparam-composed-step | other | **PENDING** |  | U-FETCH and U-CAM bounded checks (expected INCONCLUSIVE: bounded/battery by design) |
| `minparam-units` | minparam-composed-step | Z3 | **PENDING** |  | Unit lemmas U-POW2,U-GATE,U-ALG,U-BRIDGE,U-MASK,U-SHIFT64,U-MUL64,U-BIT64,U-MUL32,U-DIV32,U-SHR32,U-BIT32 hold for the shipped package code on their full stated |
| `minparam-x4-long` | minparam-composed-step | other | **PENDING** |  | Counterexample run: fp64 machine on 'ADJ -1; JMP 0' from boot diverges from the reference first at step 4,194,305 (prints REFUTED for the unbounded-step claim) |
| `opt-05b-decodeshape-cpu-0of8` | optimizations | other | **PENDING** |  | EXPECTED REFUTED-or-INCONCLUSIVE (counterexample search, never PROVEN). Claim under test: on llmvm-qwen2.5-0.5b (stored sparse weights, fp32, CPU, lean runner s |
| `opt-05b-decodeshape-cpu-1of8` | optimizations | other | **PENDING** |  | EXPECTED REFUTED-or-INCONCLUSIVE (counterexample search, never PROVEN). Claim under test: on llmvm-qwen2.5-0.5b (stored sparse weights, fp32, CPU, lean runner s |
| `opt-05b-decodeshape-cpu-2of8` | optimizations | other | **PENDING** |  | EXPECTED REFUTED-or-INCONCLUSIVE (counterexample search, never PROVEN). Claim under test: on llmvm-qwen2.5-0.5b (stored sparse weights, fp32, CPU, lean runner s |
| `opt-05b-decodeshape-cpu-3of8` | optimizations | other | **PENDING** |  | EXPECTED REFUTED-or-INCONCLUSIVE (counterexample search, never PROVEN). Claim under test: on llmvm-qwen2.5-0.5b (stored sparse weights, fp32, CPU, lean runner s |
| `opt-05b-decodeshape-cpu-4of8` | optimizations | other | **PENDING** |  | EXPECTED REFUTED-or-INCONCLUSIVE (counterexample search, never PROVEN). Claim under test: on llmvm-qwen2.5-0.5b (stored sparse weights, fp32, CPU, lean runner s |
| `opt-05b-decodeshape-cpu-5of8` | optimizations | other | **PENDING** |  | EXPECTED REFUTED-or-INCONCLUSIVE (counterexample search, never PROVEN). Claim under test: on llmvm-qwen2.5-0.5b (stored sparse weights, fp32, CPU, lean runner s |
| `opt-05b-decodeshape-cpu-6of8` | optimizations | other | **PENDING** |  | EXPECTED REFUTED-or-INCONCLUSIVE (counterexample search, never PROVEN). Claim under test: on llmvm-qwen2.5-0.5b (stored sparse weights, fp32, CPU, lean runner s |
| `opt-05b-decodeshape-cpu-7of8` | optimizations | other | **PENDING** |  | EXPECTED REFUTED-or-INCONCLUSIVE (counterexample search, never PROVEN). Claim under test: on llmvm-qwen2.5-0.5b (stored sparse weights, fp32, CPU, lean runner s |
| `opt-05b-decodeshape-gpu` | optimizations | other | **PENDING** |  | EXPECTED REFUTED-or-INCONCLUSIVE (counterexample search). Same as opt-05b-decodeshape-cpu-* but on cuda:0 with the dense-submatrix kernel (the runner's GPU conf |
| `opt-camread-fp32-N5` | optimizations | EXH+Z3 | **PENDING** |  | llmvm-fp32 shipped package: runtime sorted/dict CAM read (HalfLimbCAMMemory) == cells.MemoryCAMCell.read (stored-weight attention cell: nibble score, argmax-las |
| `opt-camread-fp64-N5` | optimizations | EXH+Z3 | **PENDING** |  | llmvm-fp64 shipped package: runtime sorted/dict CAM read (SortedWholeCAMMemory) == cells.MemoryCAMCell.read (stored-weight attention cell: nibble score, argmax- |
| `radix16-chain-sample-200k` | 05b-radix16-divmod | other | **PENDING** |  | BATTERY ONLY (sampled, prints INCONCLUSIVE): SEQ32 div-unit chain L2-L23 on 200k (a,b) pairs incl. edges, both ops: limb drift and result bits |
| `radix16-decoders` | 05b-radix16-divmod | EXH | **PENDING** |  | SEQ32 fp32: MOD remainder decoders write every bit within 1e-9 of its ideal value (D-small all 1<=b<=255, r<b; D-big all lo,hi<65536 via weight-checked limb fac |
| `radix16-extract-verify` | 05b-radix16-divmod | other | **PENDING** |  | units.json (the unit lists every radix16 check consumes) is byte-identical to a fresh extraction from the canonical builder autonomous_qwen05b_divmod_endpark.bu |
| `radix16-fp32-small-d0` | 05b-radix16-divmod | EXH | **PENDING** |  | SEQ32 fp32 small-divisor digit 0 (layers 3,4), all units, real L2 flag values: UL'=S*(16(u-qb)+a) (or S*(u-qb) at d=7) and every scratch channel bit-exact; quot |
| `radix16-fp32-small-d1` | 05b-radix16-divmod | EXH | **PENDING** |  | SEQ32 fp32 small-divisor digit 1 (layers 5,6), all units, real L2 flag values: UL'=S*(16(u-qb)+a) (or S*(u-qb) at d=7) and every scratch channel bit-exact; quot |
| `radix16-fp32-small-d2` | 05b-radix16-divmod | EXH | **PENDING** |  | SEQ32 fp32 small-divisor digit 2 (layers 7,8), all units, real L2 flag values: UL'=S*(16(u-qb)+a) (or S*(u-qb) at d=7) and every scratch channel bit-exact; quot |
| `radix16-fp32-small-d3` | 05b-radix16-divmod | EXH | **PENDING** |  | SEQ32 fp32 small-divisor digit 3 (layers 9,10), all units, real L2 flag values: UL'=S*(16(u-qb)+a) (or S*(u-qb) at d=7) and every scratch channel bit-exact; quo |
| `radix16-fp32-small-d4` | 05b-radix16-divmod | EXH | **PENDING** |  | SEQ32 fp32 small-divisor digit 4 (layers 11,12), all units, real L2 flag values: UL'=S*(16(u-qb)+a) (or S*(u-qb) at d=7) and every scratch channel bit-exact; qu |
| `radix16-fp32-small-d5` | 05b-radix16-divmod | EXH | **PENDING** |  | SEQ32 fp32 small-divisor digit 5 (layers 13,14), all units, real L2 flag values: UL'=S*(16(u-qb)+a) (or S*(u-qb) at d=7) and every scratch channel bit-exact; qu |
| `radix16-fp32-small-d6` | 05b-radix16-divmod | EXH | **PENDING** |  | SEQ32 fp32 small-divisor digit 6 (layers 15,16), all units, real L2 flag values: UL'=S*(16(u-qb)+a) (or S*(u-qb) at d=7) and every scratch channel bit-exact; qu |
| `radix16-fp32-small-d7` | 05b-radix16-divmod | EXH | **PENDING** |  | SEQ32 fp32 small-divisor digit 7 (layers 17,18), all units, real L2 flag values: UL'=S*(16(u-qb)+a) (or S*(u-qb) at d=7) and every scratch channel bit-exact; qu |
| `test-fp32-corpus1096` | llmvm-fp32 | TEST | **PENDING** |  | fp32 package: full 1,096 corpus exit+stdout == reference (package log claim) |
| `test-fp32-corpus88` | llmvm-fp32 | TEST | **PENDING** |  | fp32 package tests/test_corpus.py: 88-program sample exit+stdout == reference |
| `test-fp32-doom-100k` | llmvm-fp32 | TEST | **PENDING** |  | fp32 machine vs translated-ABI replica: 100,000 Doom-prefix steps PC/AX/SP/BP/halt/stdout exact |
| `test-fp32-selfemu-depth2` | llmvm-fp32 | TEST | **PENDING** |  | fp32 package tests/test_selfemu.py stages A-D incl. machine self-emulation (depth 2) |
| `test-fp32-selfhost-ifelse` | llmvm-fp32 | TEST | **PENDING** |  | fp32 on-machine cc of an if/else program: bytecode == host mod 2^32, runs to 10 |
| `test-fp32-selfhost-oneliner` | llmvm-fp32 | TEST | **PENDING** |  | fp32 package tests/test_selfhost.py: on-machine cc bytecode == host, exit 42 |
| `test-fp64-ownforward-array` | llmvm-fp64 | TEST | **PENDING** |  | fp64 own-forward gate 'array': emulator-on-machine trace + write log == real machine |
| `test-fp64-ownforward-branch` | llmvm-fp64 | TEST | **PENDING** |  | fp64 own-forward gate 'branch': emulator-on-machine trace + write log == real machine |
| `test-fp64-ownforward-callchain` | llmvm-fp64 | TEST | **PENDING** |  | fp64 own-forward gate 'callchain': emulator-on-machine trace + write log == real machine |
| `test-fp64-ownforward-cmpmix` | llmvm-fp64 | TEST | **PENDING** |  | fp64 own-forward gate 'cmpmix': emulator-on-machine trace + write log == real machine |
| `test-fp64-ownforward-divide` | llmvm-fp64 | TEST | **PENDING** |  | fp64 own-forward gate 'divide': emulator-on-machine trace + write log == real machine |
| `test-fp64-ownforward-loopsum` | llmvm-fp64 | TEST | **PENDING** |  | fp64 own-forward gate 'loopsum': emulator-on-machine trace + write log == real machine |
| `test-fp64-ownforward-straightline` | llmvm-fp64 | TEST | **PENDING** |  | fp64 own-forward gate 'straightline': emulator-on-machine trace + write log == real machine |
| `test-fp64-selfemu-depth2` | llmvm-fp64 | TEST | **PENDING** |  | fp64 package tests/test_selfemu.py stages A-E (depth-2 machine, ALU battery, depth-3 reference) |
| `test-fp64-selfemu-depth3-machine` | llmvm-fp64 | TEST | **PENDING** |  | fp64 depth-3 self-emulation ON the machine exits 15 (1,437,850 steps) |
| `test-q05b-battery-gpu` | llmvm-qwen2.5-0.5b | TEST | **PENDING** |  | 0.5B package build battery (test_slow::test_battery, 11 programs incl DIV/MOD) every frame exact |
| `test-q05b-corpus88-gpu` | llmvm-qwen2.5-0.5b | TEST | **PENDING** |  | 0.5B package 88-program corpus sample (test_slow::test_corpus_sample) every frame + exit exact, 0 skips |
| `test-q05b-smoke` | llmvm-qwen2.5-0.5b | TEST | **PENDING** |  | 0.5B package tests/test_smoke.py (shape+hash, IMM/HALT, 6*7, guards) on CPU |
<!-- END QUEUE -->
