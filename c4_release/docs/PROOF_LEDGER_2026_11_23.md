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
| 05b-compaction | PENDING | 7 |
| 05b-compaction | PROVEN | 2 |
| 05b-compaction | REFUTED | 1 |
| 05b-compaction | RUNNING | 1 |
| 05b-step-opcodes | RUNNING | 1 |
| byte-memory (bytecell + bytecam shim) | PENDING | 16 |
| byte-memory (bytecell + bytecam shim) | PROVEN | 2 |
| byte-memory (bytecell + bytecam shim) | REFUTED | 3 |
| byte-memory (bytecell + bytecam shim) | RUNNING | 1 |
| coverage-gaps | PENDING | 7 |
| fastpath-soundness | NO_RESULT_LINE | 1 |
| fastpath-soundness | PENDING | 15 |
| fastpath-soundness | PROVEN | 2 |
| fastpath-soundness | REFUTED | 1 |
| fastpath-soundness | RUNNING | 3 |
| minparam-composed-step | PENDING | 13 |
| minparam-composed-step | PROVEN | 1 |
<!-- END COUNTS -->

## 1. llmvm-fp64 (`hf_release/c4-vm-minflop`, 217 stored weights; `Fp64WholeFullISAVM`)

| construction | status | method · domain | artifact / queue id |
|---|---|---|---|
| package == research code the proofs are about | **PROVEN** | static: 13 whole modules text-identical after the vendor import rewrite, 2 partial extractions AST-identical per definition (15/15) | `analysis/proof_gaps/verify_vendor_identity.py`, `results/vendor_identity.json` (run here) |
| §591 ADD/SUB byte columns + §600 carry chain | PROVEN 11-13; **STALE-by-date** | EXH full component domains + Z3 (W-Z3FP 22/22) + LEAN carry-chain | INTERP_PROOF / INTERP_DEPLOYED_PROOF; re-run `gaps-stale-deployed-fp64pkg` |
| §593 MUL half products (+ `C4_OPT_MUL_LEAN`) | PROVEN 11-13; **STALE-by-date** | EXH ALL 2^32 half pairs per term; ∀ 2^64 by place-value composition | INTERP_OPT_PROOF ML1–ML4; re-run `gaps-stale-optpasses-fp64pkg`. NB fp64 wide-MUL inexactness (W-A6 G-finding) applies to the non-LEAN path |
| §593 bitwise AND/OR/XOR | PROVEN 11-13 (CPU); **REFUTED on CUDA** pow2 path (fail-closed) | EXH all pairs; LEAN recombine QUEUED (`gaps-lean3-core`) | INTERP_DEPLOYED / INTERP_FUSED (witness OR(0x800,0)→2047 on CUDA) |
| §597 SHL/SHR | PROVEN 11-13 | EXH; Z3 all k (W-Z3R pure-BV); original Int↔BV form QUEUED `gaps-z3-shr-decomp`; LEAN QUEUED `gaps-lean3-core` | |
| §574 EQ, LT | PROVEN 11-13 | EXH + Z3 + LEAN (`signed_lt`; EQ skeleton QUEUED) | |
| §653 log-sink reciprocal + ±1 corrector (DIV/MOD) | PROVEN 11-13; **STALE-by-date** | EXH ε_r over ALL 2^32−1 divisors + Z3 margin + LEAN `div_corrector` | re-run `gaps-stale-deployed-fp64pkg`; tier-2 `_recip` bit-identity: `fastpath-recip-shard-*` (fastpath target) |
| §555 magic floor / `C4_OPT_MAGIC_FOLD` | PROVEN 11-13; **STALE-by-date** | EXH ∀ 2^64 (MF1–MF6) + Z3 + LEAN `magic_floor` | `gaps-stale-optpasses-fp64pkg` |
| dispatch / commit / fetch one-hots | PROVEN 11-13; STALE-by-date | EXH all 40 ids + PCs | `gaps-stale-deployed-fp64pkg` |
| memory: sorted CAM latest-wins (deployed lookup) | PROVEN 11-13 | EXH differential + Z3 (array latest-wins; sorted-KV select 43/43) | INTERP_DEPLOYED / INTERP_FUSED |
| memory: designed softmax CAM as a position-independent mechanism | **REFUTED** (W-C): RoPE lane-14 ordinal bias inverts latest-wins at same-address gap ≳ 400 rows | counterexample recorded; compaction load-bearing | INTERP_RUNTIME_PROOF |
| byte-addressed memory cell (`BYTECELL_MEMORY.md`, +11 weights) | placeholder → **PROOF_BYTE_MEMORY** (`proof/bytecell-and-shim`) | | queue `bytemem-*` |
| READ head (fp32 RoPE sink) | PROVEN 11-13 | EXH every distance 1..65536; leak ≤ 6.5e−4 | INTERP_DEPLOYED_PROOF |
| KV eviction / bounded KV | fp32 PROVEN; **fp64 NONE** (G-A1) | | INTERP_RUNTIME_PROOF |
| composed step (all ops, one machine step) | placeholder → **PROOF_MINPARAM_COMPOSED_STEP** (`proof/minparam-composed-step`) | | queue `minparam-*` |
| nibble (radix-16) carry chain: 8 columns, SUB carry-in, +1 carry iff low nibbles 0xF | **PROVEN** (local compile, this session) + QUEUED | LEAN `interp_lean4_nibble.lean` (5 theorems, symbolic all a,b<2^32); integer semantics only — that the units emit these digits is per-model | `gaps-lean4-nibble-local`, `gaps-lean4-nibble-axle` (LEAN-AXLE) |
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
| `05b-compaction-lean-invariant-r2` | 05b-compaction | LEAN | **PROVEN** | 16.0 | Lean (core 4.36.0-rc2): select_preserves, eff_store_eq, store_faithful, last_faithful, read_equiv, append_preserves, base compile with no sorry (7 axiom reports |
| `05b-compaction-lean-invariant` | 05b-compaction | LEAN | **REFUTED** | 15.1 | Lean file failed to compile cleanly (rc=134) |
| `05b-compaction-z3-invariant` | 05b-compaction | Z3 | **PROVEN** | 5.0 | G0-G5 compaction invariant lemmas unsat for unbounded history (uninterpreted st/wr/lw/inC/inK), sanity sat, necessity of tail>=2,R2,R3,R4,seed sat |
| `bytemem-fp32` | byte-memory (bytecell + bytecam shim) | other | **REFUTED** | 21.0 | claim 'the byte cell at float32 refines flat byte memory' is false; counterexample={"ok": true, "counterexamples": {"decompose(0x01000001)": {"got": [0, 0, 0, 1 |
| `bytemem-lean` | byte-memory (bytecell + bytecam shim) | LEAN | **PROVEN** | 21.0 | Lean4 core: cell_byte_refines_flat / cell_refines_flat (last-match over the append-only row log == flat byte memory, byte and LE-word reads, EVERY finite store  |
| `bytemem-margin` | byte-memory (bytecell + bytecam shim) | Z3 | **PROVEN** | 21.0 | design lemma (ordinal-key softmax, NOT the built select): Z3 margin>=lam for all N when T>=lam(N+1); leak<1/2 with lam=lam_min(N) for the stated ranges (fp64 lo |
| `bytemem-shim-wrap` | byte-memory (bytecell + bytecam shim) | EXH | **REFUTED** | 16.4 | ByteCells refines flat bytes on the FULL 32-bit domain incl. wrap is false; counterexample={"ok": true, "wrong": 1612, "first": {"len": 1, "seq": [["w", "0xffff |
| `bytemem-z3-shim-wrap` | byte-memory (bytecell + bytecam shim) | Z3 | **REFUTED** | 16.4 | claim 'ByteCells (as written) preserves view==LE-bytes on the full 32-bit domain' is false; Z3 models: {"ZH shim step, AS WRITTEN, full domain, word store (EXPE |
| `fastpath-adversarial` | fastpath-soundness | other | **REFUTED** | 85.2 | verify_pack accepts 323/323 steps of draft A1_wrong_store_across_seam (div=0) but draft != stock serial machine at step 321 (serial (33, 5, 4194284, 4194288), d |
| `fastpath-control-z3` | fastpath-soundness | Z3 | **PROVEN** | 5.0 | checkpoint verifier with C0+C1+C2+C3 accepts only drafts equal to the serial trace: unbounded induction (F uninterpreted, any K, S, state space) + bounded model |
| `fastpath-ownforward-tv` | fastpath-soundness | Z3 | **PROVEN** | 120.2 | own-forward emulator C (whole generated source, 7 programs, step text sha ca567c3cb98f) is a transcription of the fp64 package step for opcodes ['ADD', 'ADJ', ' |
| `fastpath-recip-shard-07of16` | fastpath-soundness | EXH | **NO_RESULT_LINE** | 150.1 | tier2_core GraphFp64VM._recip is bit-identical (fp64 bit pattern) to shipped fp64_whole.reciprocal_logsink_batched for every divisor in [1879048192, 2147483648) |
| `minparam-step-selftest` | minparam-composed-step | other | **PROVEN** | 42.8 | mutation selftest: 5/5 seeded defects rejected by the step-proof method |
| `05b-compaction-bmc-traces-mutants` | 05b-compaction | BMC | **RUNNING** |  | Checker teeth: tail=1, dropping R2, dropping R3, dropping R4 each yield a counterexample at depth<=6 (seed clause reported either way). |
| `05bstep-coo-locate` | 05b-step-opcodes | other | **RUNNING** |  | MEASUREMENT (not proof): list every teacher-forced position of the 34 validate_divmod_integrated gate programs whose argmax differs from the reference under CSR |
| `bytemem-local` | byte-memory (bytecell + bytecam shim) | EXH | **RUNNING** |  | built fp64 ByteMemoryCAMCell: E4 width gate on all 4 (wact,SC) pairs; E5 each nibble lane all 16x16 pairs scores 7+[eq] and keys are one-hot; E6 MemoryCAMCell.r |
| `fastpath-lane-refines` | fastpath-soundness | EXH+Z3 | **RUNNING** |  | Tier-2 lane step refinement pieces: R1 real DeviceLog read == map semantics (latest active write, else base table, else 0) for K=4, addresses {0,4,8}, values {1 |
| `fastpath-recip-shard-00of16` | fastpath-soundness | EXH | **RUNNING** |  | tier2_core GraphFp64VM._recip is bit-identical (fp64 bit pattern) to shipped fp64_whole.reciprocal_logsink_batched for every divisor in [0, 268435456) (shard 0/ |
| `fastpath-recip-shard-01of16` | fastpath-soundness | EXH | **RUNNING** |  | tier2_core GraphFp64VM._recip is bit-identical (fp64 bit pattern) to shipped fp64_whole.reciprocal_logsink_batched for every divisor in [268435456, 536870912) ( |
| `05b-compaction-bmc-traces-deep` | 05b-compaction | BMC | **PENDING** |  | Same property for every trace of <=10 frames over {N0,W0,W2,SI0,SC1}(+HALT), tail 3 and 2; plus: dropping R4 gives no counterexample when no store touches bytes |
| `05b-compaction-bmc-traces-full-tail2` | 05b-compaction | BMC | **PENDING** |  | Same as bmc-traces-full-tail3 with tail=2 (shows the third tail frame is not needed). |
| `05b-compaction-bmc-traces-full-tail3` | 05b-compaction | BMC | **PENDING** |  | For every trace of <=7 frames over symbols {N0,N4,W0,W2,W4,SI0,SI2,SC0,SC1,SC5}(+final HALT), for every compaction schedule, the real select_frames(tail=3) keep |
| `05b-compaction-head-census` | 05b-compaction | other | **PENDING** |  | Static read census of the built llmvm-qwen2.5-0.5b weights: every attention head with non-zero o_proj is FIXED (positional selector on the ONE lane at a decoded |
| `05b-compaction-programs-exh-len4` | 05b-compaction | EXH | **PENDING** |  | Every program of 1..4 instructions over the 19-symbol alphabet (IMM 0/1/0xFFF8/0xFFFA, PSH, SI, SC, LI, LC, ADD, LEA, ENT 0/1, ADJ 1, LEV, JSR +1, BZ +2, BNZ 0, |
| `05b-compaction-programs-random-search` | 05b-compaction | other | **PENDING** |  | ADVERSARIAL SEARCH (battery, expected INCONCLUSIVE): 20,000 random programs of 5..16 instructions over the 19-symbol alphabet, real driver + real select_frames  |
| `05b-compaction-select-closure-n12` | 05b-compaction | EXH | **PENDING** |  | The driver's real select_frames(tail=2 and tail=3) on every context over indices 1..n (n<=12) satisfying J0-J2, for every assignment of {absent, non-store, stal |
| `bytemem-cellseq-page` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | same as bytemem-cellseq-wrap at the 64K page boundary 0xFFFD..0x10002, every sequence of <=3 stores (24 choices per op) |
| `bytemem-cellseq-wrap` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real ByteMemoryCAMCell on the real row log (_Lane audit: cell read_word vs shortcut, both vs independent dict memory): every sequence of <=4 stores (word tagged |
| `bytemem-shim-fp32` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | fp32 package HalfLimbByteCoherentCAM (parent HalfLimbCAMMemory.read verbatim): read (two 16-bit halves) == flat LE word, every sequence <=3 stores (30 choices/o |
| `bytemem-shim-objects` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | fp64 ByteCoherentCAM (parent SortedWholeCAMMemory.read verbatim): read == flat LE word, every sequence <=3 stores (30 choices/op) in windows 0x1000..5 and 0xFFF |
| `bytemem-shim-wrapfix` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | PROPOSED bytecam_wrapfix.ByteCellsWrapFix read == flat LE word, every sequence of <=3 stores (40 choices/op) at 2^32-4..3 incl. wrap, reads at every address wit |
| `bytemem-shim` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | real bytecam.ByteCells read == flat LE word, every sequence of <=4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk) in each of 4 windows: 0x1000..7, pag |
| `bytemem-sweep-0of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | built fp64 cell constants: decompose (3 floor rounds, every intermediate exact) == LE bytes, compose (torch sum, l-to-r, r-to-l) == word, row/query address (a+k |
| `bytemem-sweep-1of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | built fp64 cell constants: decompose (3 floor rounds, every intermediate exact) == LE bytes, compose (torch sum, l-to-r, r-to-l) == word, row/query address (a+k |
| `bytemem-sweep-2of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | built fp64 cell constants: decompose (3 floor rounds, every intermediate exact) == LE bytes, compose (torch sum, l-to-r, r-to-l) == word, row/query address (a+k |
| `bytemem-sweep-3of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | built fp64 cell constants: decompose (3 floor rounds, every intermediate exact) == LE bytes, compose (torch sum, l-to-r, r-to-l) == word, row/query address (a+k |
| `bytemem-sweep-4of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | built fp64 cell constants: decompose (3 floor rounds, every intermediate exact) == LE bytes, compose (torch sum, l-to-r, r-to-l) == word, row/query address (a+k |
| `bytemem-sweep-5of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | built fp64 cell constants: decompose (3 floor rounds, every intermediate exact) == LE bytes, compose (torch sum, l-to-r, r-to-l) == word, row/query address (a+k |
| `bytemem-sweep-6of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | built fp64 cell constants: decompose (3 floor rounds, every intermediate exact) == LE bytes, compose (torch sum, l-to-r, r-to-l) == word, row/query address (a+k |
| `bytemem-sweep-7of8` | byte-memory (bytecell + bytecam shim) | EXH | **PENDING** |  | built fp64 cell constants: decompose (3 floor rounds, every intermediate exact) == LE bytes, compose (torch sum, l-to-r, r-to-l) == word, row/query address (a+k |
| `bytemem-z3-logic` | byte-memory (bytecell + bytecam shim) | Z3 | **PENDING** |  | Z3 unsat: ZA nibble-score==8 <=> a==q (BV32, all a,q); ZG gate; ZI one store preserves forall x cellread(x)==flat[x] (any address/value/width, wrap incl.) + bas |
| `bytemem-z3-seq6` | byte-memory (bytecell + bytecam shim) | BMC | **PENDING** |  | Z3 unsat: for every sequence of 1..6 symbolic word/byte stores at any 32-bit addresses (overlap, unaligned, wrap) and values, last-match 4-byte compose == flat  |
| `fastpath-ownforward-cex` | fastpath-soundness | other | **PENDING** |  | EXPECTED REFUTED. Claim under test: the own-forward emulator (c4_min/ownforward/gen_emulator.py, run ON the fp64 machine) reproduces the real machine's per-step |
| `fastpath-recip-shard-02of16` | fastpath-soundness | EXH | **PENDING** |  | tier2_core GraphFp64VM._recip is bit-identical (fp64 bit pattern) to shipped fp64_whole.reciprocal_logsink_batched for every divisor in [536870912, 805306368) ( |
| `fastpath-recip-shard-03of16` | fastpath-soundness | EXH | **PENDING** |  | tier2_core GraphFp64VM._recip is bit-identical (fp64 bit pattern) to shipped fp64_whole.reciprocal_logsink_batched for every divisor in [805306368, 1073741824)  |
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
| `gaps-a1-interp-proof-rerun-and-div-round` | coverage-gaps | EXH+Z3 | **PENDING** |  | (i) interp_proof.py --full re-run on the CURRENT minflop_machine reproduces every committed verdict leaf of interp_sae/results/interp_proof.json (P1-P11; P9 eps |
| `gaps-host-placement` | coverage-gaps | Z3 | **PENDING** |  | host-placement identities: H1 depth-zero residual identity (float32 value identity for all finite activations; bitwise except -0), H2a reals MoE->dense any top- |
| `gaps-lean3-core` | coverage-gaps | LEAN | **PENDING** |  | analysis/interp_lean3.lean (34 theorems: bitwise_and/or/xor recombine for a,b<2^32, shl_place_value, shr_arith + shr_arith_bitvec all k<32, hat_zero_detect/eq_e |
| `gaps-stale-deployed-fp64pkg` | coverage-gaps | EXH+Z3 | **PENDING** |  | proof_deployed.py --full executed against the SHIPPED fp64 package hf_release/c4-vm-minflop (sys.modules aliased to package modules) reproduces every committed  |
| `gaps-stale-limbs-fp32pkg` | coverage-gaps | EXH | **PENDING** |  | proof_limbs.py (full) executed against the SHIPPED fp32 package (pkg-fp32 worktree, hf_release/c4-vm-minflop-fp32, modules aliased) reproduces every committed v |
| `gaps-stale-optpasses-fp64pkg` | coverage-gaps | EXH+Z3 | **PENDING** |  | proof_passes.py --full (W-B: P1/P2, P3 magic fold MF1-MF6, MUL_LEAN ML1-ML4 incl. all 2^32 half pairs, MEM_ORD MO1-MO3) executed against the SHIPPED fp64 packag |
| `gaps-z3-shr-decomp` | coverage-gaps | Z3 | **PENDING** |  | interp_z3 shr[k] equation wrapped(floor-by-magnitude(signed(ai)/2^k)) == BV2Int(Int2BV(ai,32) >>a k) holds for ALL k in 0..31, ALL 0<=ai<2^32 (k=0 direct; k>=1  |
| `minparam-div64-s0` | minparam-composed-step | EXH | **PENDING** |  | shipped fp64 Fp64WholeFullISAVM._divmod_candidates(v,d) == (v//d, v%d) for all v in [0,2^32) and all d in shard 0/8 of [1,2^32) (C4_OPT_MAGIC_FOLD=1 default) |
| `minparam-div64-s1` | minparam-composed-step | EXH | **PENDING** |  | shipped fp64 Fp64WholeFullISAVM._divmod_candidates(v,d) == (v//d, v%d) for all v in [0,2^32) and all d in shard 1/8 of [1,2^32) (C4_OPT_MAGIC_FOLD=1 default) |
| `minparam-div64-s2` | minparam-composed-step | EXH | **PENDING** |  | shipped fp64 Fp64WholeFullISAVM._divmod_candidates(v,d) == (v//d, v%d) for all v in [0,2^32) and all d in shard 2/8 of [1,2^32) (C4_OPT_MAGIC_FOLD=1 default) |
| `minparam-div64-s3` | minparam-composed-step | EXH | **PENDING** |  | shipped fp64 Fp64WholeFullISAVM._divmod_candidates(v,d) == (v//d, v%d) for all v in [0,2^32) and all d in shard 3/8 of [1,2^32) (C4_OPT_MAGIC_FOLD=1 default) |
| `minparam-div64-s4` | minparam-composed-step | EXH | **PENDING** |  | shipped fp64 Fp64WholeFullISAVM._divmod_candidates(v,d) == (v//d, v%d) for all v in [0,2^32) and all d in shard 4/8 of [1,2^32) (C4_OPT_MAGIC_FOLD=1 default) |
| `minparam-div64-s5` | minparam-composed-step | EXH | **PENDING** |  | shipped fp64 Fp64WholeFullISAVM._divmod_candidates(v,d) == (v//d, v%d) for all v in [0,2^32) and all d in shard 5/8 of [1,2^32) (C4_OPT_MAGIC_FOLD=1 default) |
| `minparam-div64-s6` | minparam-composed-step | EXH | **PENDING** |  | shipped fp64 Fp64WholeFullISAVM._divmod_candidates(v,d) == (v//d, v%d) for all v in [0,2^32) and all d in shard 6/8 of [1,2^32) (C4_OPT_MAGIC_FOLD=1 default) |
| `minparam-div64-s7` | minparam-composed-step | EXH | **PENDING** |  | shipped fp64 Fp64WholeFullISAVM._divmod_candidates(v,d) == (v//d, v%d) for all v in [0,2^32) and all d in shard 7/8 of [1,2^32) (C4_OPT_MAGIC_FOLD=1 default) |
| `minparam-step-fp32` | minparam-composed-step | Z3 | **PENDING** |  | For every opcode 0..39 except 34..37, every imm, every state satisfying I_fp32, in-range/out-of-range x halted/not: the shipped fp32 step() equals one iteration |
| `minparam-step-fp64` | minparam-composed-step | Z3 | **PENDING** |  | For every opcode 0..39 except 34..37, every imm, every state satisfying I_fp64, in-range/out-of-range x halted/not: the shipped fp64 step() equals one iteration |
| `minparam-units-bounded` | minparam-composed-step | other | **PENDING** |  | U-FETCH and U-CAM bounded checks (expected INCONCLUSIVE: bounded/battery by design) |
| `minparam-units` | minparam-composed-step | Z3 | **PENDING** |  | Unit lemmas U-POW2,U-GATE,U-ALG,U-BRIDGE,U-MASK,U-SHIFT64,U-MUL64,U-BIT64,U-MUL32,U-DIV32,U-SHR32,U-BIT32 hold for the shipped package code on their full stated |
| `minparam-x4-long` | minparam-composed-step | other | **PENDING** |  | Counterexample run: fp64 machine on 'ADJ -1; JMP 0' from boot diverges from the reference first at step 4,194,305 (prints REFUTED for the unbounded-step claim) |
<!-- END QUEUE -->
