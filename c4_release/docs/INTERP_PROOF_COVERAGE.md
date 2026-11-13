# INTERP_PROOF_COVERAGE — the everything-checklist

Status legend: ✅ done · 🟡 partial/battery-only · ❌ gap · ➖ not applicable
(method cannot apply, reason stated) · 🔄 in flight at time of writing.
Methods: **EXH** full-domain exhaustion (interp_proof-style) · **HYP**
Hypothesis properties · **SUP** Schematic Super · **Z3** · **LEAN**.

## A. Transformer-form machines (§-constructions)

### A1. `analysis/interp_sae/minflop_machine.py` — the 12-op composed machine
| item | EXH | HYP | SUP | Z3 | LEAN |
|---|---|---|---|---|---|
| ADD (§591+§600) | ✅ all pairs | ✅ | ✅ | ✅ carry-chain | ✅ carry-chain+wrap |
| SUB (two's compl.) | ✅ all pairs | ✅ | ✅ | ✅ | ✅ +no-wrap/wrap corollaries |
| MUL (§593 halves) | ✅ all pairs (L7 exhausted) | ✅ | ✅ | ✅ block+vanish (32x32 blast = hard-SAT; L7 exhausts) | ✅ mul_decompose |
| AND/OR/XOR (§593 bits) | ✅ all pairs | ✅ | ✅ | ✅ | ❌ |
| SHL/SHR (§597) | ✅ all pairs | ✅ | ✅ | ✅ SHL all k; SHR k>=17 (k<=16 timeouts, cross-covered) | ❌ |
| EQ (§574) | ✅ all pairs | ✅ | ✅ | ✅ zd premise | ❌ |
| LT | ✅ all pairs | ✅ | ✅ | ✅ | ✅ signed_lt |
| DIV/MOD (§653+§555) | ✅ all pairs (L9 = all 2³² divisors) | ✅ | ❌ blocked (log/exp) | ✅ corrector+margin+magic-floor (A2 bridge exhausted) | ✅ div_corrector |
| component columns (§591/§593/§574) | ✅ full domains | ✅ | ✅ (3 overclaims fixed; recheck pending quota) | ✅ §591 add/sub + §593 mul-half PROVEN by decomposition (W-Z3FP, interp_z3_fp2.py, 22/22 unsat — my rerun confirmed; single-query form closes only under bare fpa2bv→bit-blast→sat, 400-570s idle); §574 zd premise ✅ | 🟡 lane round-trips + §555 via W-LeanFP; SiLU columns need A1 (transcendental boundary) |
| magic floor (§555) | ✅ | ➖ | ➖ | ✅ unconditional IEEE-754 | ✅ `magic_floor` (W-LeanFP, ∀ representable x ∈ [1, 2^51), ties incl.) |
| stream purity + images | ✅ all 2³² | ✅ | ➖ | ➖ (matrix facts) | ❌ |

### A2. `analysis/interp_2mlp/machine2.py` — AM/SA/XA/SS — **W-A2 DONE** (`analysis/interp_2mlp/proof_2mlp.py`, `docs/INTERP_2MLP_PROOF.md`)
| item | EXH | HYP | SUP | Z3 | LEAN |
|---|---|---|---|---|---|
| out == ref, all 4 machines | ✅ **complete-domain enumeration** (proof by exhaustion; nothing sampled) — restated as named lemma E1 vs an INDEPENDENT schematic (validate's n=5096 = full 4096 domain + 1000 redundant draws; SS 512 + 1000) | ✅ | ❌ | ✅ Z1 composition == documented formula (BV4/8/16, ALL inputs; SS both flag values) + Z2 fp64 lanes/bus/products/down (IEEE-754, unsat) | ❌ |
| 45 unit-ablation predicates | ✅ exact (E5, restated per unit) | ➖ | ➖ | ➖ (finite census) | ❌ |
| restated as named lemmas | ✅ E0-E7 per machine (44 lemmas: out, per-dim wiring + r1, edges, predicates, dead/live census, fp dust 0.0) + Z0/Z1/Z2 (20/20 unsat) | | | ✅ | ❌ |
| cross-layer edges (new, W-A2) | ✅ registry == weight support (static); **edge carries info ⟺ both endpoints live** (E4b; edges touching a dead −SCALE half are inert BY CONSTRUCTION — the naive "every edge live" is false, said so) | ➖ | ➖ | ✅ via Z0/Z1 | ❌ |

### A3. `analysis/interp_das/machines.py` — the DAS residual replicas
| item | EXH | HYP | SUP | Z3 | LEAN |
|---|---|---|---|---|---|
| all 11 machines (ADD_ripple/whole, MUL_half/school ×orig/lean, XOR ×2, CMP_EQ, DIV_magic/fold + hidden sites) | ✅ 51/51 lemmas — arithmetic ops ∀ 2^64 pairs; CMP_EQ over the ENTIRE 2^33−1 delta domain; DIV conditional on cited L1/L9/§555 (docs/INTERP_DAS_PROOF.md) | ✅ | ❌ | partial (via shared lemmas) | ❌ |
| **This is the biggest gap** — small domains, machinery ports directly | | | | | |

### A4. `analysis/interpretability/common.py` — wave-1 instrumented substrate — **W-A4 DONE** (`analysis/interpretability/proof_wave1.py`, `docs/INTERP_WAVE1_PROOF.md`)
build_alu_ffn (§591/§593/§574 as W matrices), build_read_head (§653 RoPE sink head):
| item | EXH | HYP | SUP | Z3 | LEAN |
|---|---|---|---|---|---|
| ALU FFN ∀-proofs | ✅ **W1-W7**: add cols / carry step / bit / shift EXACT (dust 0.0) over full component domains; mul half-products EXACT over the FULL 2^32 outer product per unit (neg halves dead ∀ pairs); zd closed form exact + P1 extension to the signed-32-bit difference domain; honest scope: matrix-form down-reassembly divergences + spare1 collision named | ➖ | ❌ | ✅ ZW1-ZW7 (fp64 round-trips exact; recombine mod 2^32; P1 band; see tally for solver-limited entries) | ❌ |
| READ head (incl. the closed-form knockout predictor) | ✅ **R0-R4**: all 256 len-1 + all 65,536 len-2 buffers byte-exact; ALL-buffers theorem per length via the value-independent leak bound (≤6.1e-4 ≪ 0.5, all position pairs, N≤4096); W_v/W_o exactly inert ∀ buffers; knockout blend bitwise-uniform; §8a predictor + constructed ties | ➖ | ❌ | ✅ ZR1 (alpha scale, real arithmetic) + **ZKO1/2/5: the closed form as a biconditional over BV64 lanes ∀ n≤64** + wave-1-BUF ground instance + refuted witness | ❌ |

### A5. Deployed runtimes: `examples/` cells, `Fp64WholeFullISAVM` (567-U / 524 default)
W-A5 LANDED → `analysis/interp_deployed/proof_deployed.py` + `docs/INTERP_DEPLOYED_PROOF.md`.
| item | EXH | HYP | SUP | Z3 | LEAN |
|---|---|---|---|---|---|
| §-cells (shared with A1's components) | ✅ deployed §653 bit-identical to L9 subject + own ε_r sweep (--full: all 2³²−1); §593 half-products ALL 2³² pairs/term; fp_mask ALL 3·2³² reachable ints | ❌ | ❌ | ✅ T1a-T1i + T2a-c (134 lemmas; 3 instances open, each superseded by exhaustion) | ❌ |
| NEW wiring: dispatch/commit/fetch | ✅ all 40 one-hots + all 40 ids + in/out-of-range PCs | ❌ | ❌ | ✅ one-hot select | ❌ |
| NEW wiring: sorted CAM (latest-wins, lazy sort) | ✅ differential vs reverse-scan vs dict + no-dirty existing-key adversarial | ❌ | ❌ | ✅ array latest-wins | ❌ |
| NEW wiring: READ head (fp32 RoPE sink) | ✅ EVERY distance Δ 1..65536 swept; leak ≤ 6.5e−4 → decode margin 0.49 ∀ buffers ≤ 65534 B | ❌ | ❌ | ➖ (fp32 argmax, margin arithmetic) | ❌ |
| whole-machine ∀ byte-exactness | 🟡 per-step lemmas ∀ + STATED induction (not mechanized); 31 neural ops close; I/O syscalls + lib-subroutine lowering battery-only (gates re-run + 25 fresh random programs, all L-inf=0) | ❌ | ❌ | 🟡 | ❌ |

### A6. `Fp32LimbFullISAVM` — limb-split fp32 arithmetic
🟡 byte-identical traces vs fp64 on the syscall program (506 steps); **own dust/rounding analysis unstarted** — different arithmetic path, A1's lemmas do not transfer directly.

### A7. Full 1096-VM (the retired golden) — **W-1096 STARTED** (`analysis/interp_vm1096/`, `docs/INTERP_VM1096_PROOF.md`)
| item | current | ∀-status |
|---|---|---|
| subject recovery + anchors | ✅ golden DELETED from minflop-canonical; read-only `git archive` of `hf-release-consolidated` @ dc59f9d6 (tip) reproduces `1c04c3fd` and @ 16940bec reproduces `e50521f3` bit-exactly, CPU, RSS 2.6 GB; real shape 23 compiler layers / 60 blocks (37 wrappers) / d_model 1221 (the "27/37/872" in CLAUDE.md is June-era) | ➖ `174ece66` not re-derived |
| wiring map (all 35 neural ops × layers × gated-rule counts × heads × 1096-corpus static usage) | ✅ `results/wiring_map.json` (201 ops); 11 opcodes never appear statically in the 1096 corpus (BNZ/LC/SC/OR/XOR/AND/GE/SHL/SHR/PUTCHAR/GETCHAR) — their evidence is smoke+edge suites only | scoping artifact; per-op cost tiers + 4-phase plan in the doc |
| FFN wiring bijection (bake rows ↔ declared FFNRules, bitwise fingerprints) | ✅ 26,760/35,275 active rows (75.8%); 14/18 FFN layers CLOSE with 0 undeclared rows; the 8,515 remaining rows enumerated = composite-ALU inner FFNs (L14), l10 tail wrapper bakes (L21), memory/lev/pc-override fragments (L6/L18/L19/L20/L22) | ❌ imperative composite/tail surface needs fragment proofs or IR migration |
| decode D0 (all 35 opcodes, 256-byte domain, actual weights) | ✅ identity err 1.9e-21 vs DSL semantics; unique winner lane every byte, margin 5.0, non-neural bytes all-lanes ≤ 1e-6 | ✅ complete domain |
| tranche-1 ops NOP/EXIT/PSH/IMM/BZ (silu-snap exhaustion of every OP_X-gated rule, {0,1} products ≤ 2^16, capped rules counted) | ✅ PASS ×5, max dust 9.6e-21 (L1 cited); 39.0M assignments total | 🟡 481/2,039 rules capped at 65,536 seeded assignments |
| step differential (real model vs DSL interpreter vs DraftVM, teacher-forced production tapes) | ✅ real == interpreter at EVERY position (11 programs, 1,680 positions); 8/10 verdict programs 0 PC/AX mismatches vs ISA oracle | ❌ FOUND (verbatim in doc): IMM imm ≥ 0x800000 zero-extends on the model vs ISA sign-extension (out-of-corpus operand class); post-EXIT AX byte2 relay miss; byte-address branch-target resolution ambiguity (info) |
| attention-side wiring (operand gather, memory CAM, JSR/LEV heads) + ALU rule families + induction | ➖ phase 2–4 of the doc's plan | not started (by design this wave) |

### A8. The OPTIMIZED fused execution paths — **W-F DONE** (`analysis/interp_fused/`, `docs/INTERP_FUSED_PROOF.md`)
| item | current | ∀-status |
|---|---|---|
| `Fp64FusedVerifyCell` (coreutils_fp64_gpu_fused) vs parent `Fp64WholeFullISAVM` | ✅ CPU BITWISE: read-order probe (7 reads, addresses exact) + the 3 capture-safe clones (shift 1.08e9 lane-checks; bitwise 566,617 pairs × both MUL_LEAN states; divmod 263,227 pairs × both MAGIC_FOLD states + vs exact int — all 0) + whole-step 3,072 adversarial lanes × 7 channels 0 mismatches; end-to-end echo/wc/seq PASS on GPU | ❌ CUDA: `torch.pow(2,k)` 1-ulp at k∈{11,21,29,31} → SHL −1 for v ≳ 2.2e12 (all sampled lanes at those counts), OR/AND/XOR 36,144/1.7M lanes ±1 (witness OR(0x800,0x0)→2047) — byte-divergent on CUDA, FAIL-CLOSED under the driver's all_matched; DIV/MOD margin-proven exact on GPU (ε_r = 2.1094e−15 over ALL 2^32−1 divisors == CPU bound; 1,049,885 pairs 0 mismatches); MUL exact; silu/16^j bitwise exact |
| `FusedVerifyCell` (coreutils_minflop_gpu_fused) vs parent `Fp32LimbFullISAVM` | ✅ read-order probe (4 reads) + whole-step 3,072 lanes × 13 channels 0 mismatches (CPU); **bitwise GPU == CPU** (silu 4096-saturation exact on CUDA, all 65,536 byte-pair §593 gates bitwise GPU==CPU==exact, pow2 halves exact k∈[0,64), 0/2,048 batch lanes); end-to-end echo/wc/seq PASS | ✅ closes fp32 half of A6's G6 (silu/pow libdevice) for the datapath domains |
| honest sorted-KV read (LEVER S: searchsorted latest-match) | ✅ Z3 43/43 (group-end max-Idx, bracket uniqueness, ZFOD, log→sorted bridge all 6 permutation branches, insert-preserves-sorted incl. duplicates) + exhaustive 2,000,718 abstract logs / 111,150 logs through EACH real CAM (0 wrong + 0 invariant violations) + searchsorted==bisect_left CPU&CUDA + committed gate re-run | ✅ select-equivalence to the §B/MO latest-wins select PROVEN |
| gather/nnz FFN kernels (CooLinear / FusedUpGateSiluFFN / FusedFullFFN / TritonBlockGSChain) | ✅ same-device differentials on structured enumerable slices: COO BITWISE vs dense on 1-read slices; multi-read ≤ 1.1e−5; fused Triton deterministic, ≤ 3.8e−6 ≪ 0.5 decode margin; CUDA-graph == eager BITWISE (8-block slice); CUDA-vs-CPU fp32 silu general-arg last-bit confound measured (G0) | ➖ synthetic slices only (real 242-block chain not loaded — RSS rule; the shipped 9/9 battery cited); CooLinear atomic order measured not proven |

### A9. The REALTIME Doom stack — **W-D DONE** (`analysis/interp_doom_rt/`, `docs/INTERP_DOOM_RT_PROOF.md`)
### A8. The realtime Doom stack — **W-D DONE** (`analysis/interp_doom_rt/`, `docs/INTERP_DOOM_RT_PROOF.md`)
| item | current | ∀-status |
|---|---|---|
| DRAWPATCH render-macro fold (opcode 50; 6.63M→4,796 steps) | ✅ gcc-32 verbatim-oracle differential **765,216/765,216** (clip grid, full x/y sweeps, pixel-pair exhaustion, post-structure + adversarial columnofs, 60k random) + TRUE-branch-text compiled onto pinned c4vm32 **13/13** (incl. runoff/w0h0/negwidth) + title SHA gate re-run baseline==macro==`2e883404` | coordinate-overflow fork bounded + VM-witnessed (unfolded path crashes; unreachable from all 23 call sites); dirtybox proven dead in the port; R5 exhaustion parameterization stated |
| #829 pow2 strength-reduction on the doom bytecode | ✅ A/B trace-equivalence: 92 sites, 76 fired in the prologue window, every one equalizes (DIV==SHR / MOD==AND), 0 divergence | window ends at the stubbed-env exit (site coverage stated) |
| honest sorted-KV read (searchsorted latest-wins) | ✅ Z3 14/14 UNSAT (bisect-found / unique-slot / insert-sortedness under the new-address guard / argmax-latest) + 719,875-case 4-way exhaustion + deployed differentials (HalfLimbCAMMemory 9,898 ops; _genuine_value_at 8,199 reads) | equal-frame tie characterized (impossible in production); realtime path itself uses direct-CAM (W-C's link) |
| fused FFN kernels (C4_FFN_FUSED_HIDDEN @ HEAD vs FUSED_DOUT @ dangling 37908d7d) | ✅ **bitwise** on every case incl. the full-overlap write-after-read hazard | vs scalar CSR-order ref ≤3.1e-5 (tl.sigmoid vs torch.sigmoid ulp; tolerance-stated) |
| composed GPU e2e (60–77 fps harness) | see doc §R2 (attempted at the Aug-8 tree; outcome verbatim in results/e2e_proof.json) | fps numbers themselves NOT re-measured (W-D proves byte-exactness of the levers, not wall-clock) |

### A10. The fits-0.5B / #923 whole-ISA token pipeline — **W-FITS DONE** (`analysis/interp_fits/proof_fits05b.py`, `docs/INTERP_FITS_PROOF.md`)
Subject: the COMPACT whole-value divide (`_token_pipeline_divmod.build_compact_whole_value_divmod_blocks`, 83 fp64 blocks, the pipeline `run_packed_divmod` runs per DIV/MOD) + the same emitters in the single-forward `build_sparse("full")`.
| item | EXH | result |
|---|---|---|
| nibble↔scalar place-value recombine (12 weight-row forms: a/b/Q forms, S-scaled, 16^c·b gates) | ✅ **ALL 2³² nibble tuples × 12 forms** (51.5·10⁹ checks, `results/proof_fits05b_L1_full.json`) | exact (0 inexact) |
| MSB nibble decompose, integer domain (d/m result decomposes) | ✅ stage-separable: stages 5..0 ALL residues; stages 7, 6 (n, binade)-class sweeps (complete by the exact-arithmetic class argument; literal ALL-2³² `--full` exists, 8–36 h on this box, not run); ±E re-sweeps | nibble dust 4.78e−41 at every stage (snap thresholds bit-exact) |
| offset-0 round-to-nearest snap (`N+e → N`) | ✅ 33,296 structured N × 306-point e grid | clean for e ∈ [−0.508, +0.486]; token pipeline ε = 0; single-forward model MEASURED 1−r = 2.05e−8 (not the K_DIV-predicted 2e−15) → QSC2 = q·(1−8.2e−8) → exact only for q ≲ 6·10⁶ (G-D; explains its documented ≤2¹⁶ envelope) |
| one-multiply q·b unit | ✅ ALL M = Q·P < 2³³ (8.6·10⁹) + structured (Q, P) | exact (0 ulp; `60·fl(1/60) = 1` exactly) |
| ±1 flags `[rem≥0]`, `[rem≥b]` | ✅ analytic ∀ \|rem\| < 2³³ (`fl(0.02)` rel. err 2^−55.4 < 2^−54) + 84M-point sweep | exact at B=1; **order-fragile**: B>1 fp64 GEMM leaves ~1e−7 flag dust → `b·dust` in the remainder (56/57 large-b pairs wrong under a B=57 forward; L12 witness) |
| cross-token CAM carry (`kv_gather`) | ✅ gap sweep + all 36,946 gathers of 406 real runs instrumented | bitwise, 0 mismatches (min gap 678 ≥ 60 needed for nonzero values; exact-zero re-store needs ~770 — decode-irrelevant caveat) |
| composed divide vs ISA reference | ✅ ALL a,b < 2¹⁰ (1,048,576) + 1,321 boundary + 524,288 random; scalar-driver cross-check 388/388 | **0 failures outside the FORK class; 4/524,288 random FAIL, all inside it (196 random pairs in class)** |
| **FORK class (new, verbatim)** | mapped: frac(QF) ∈ ~[0.988, 0.992] with ⌊QF⌋ ≡ 0xF mod 16 (b-dependent edges; + a ~1e−6…1e−5-wide c=0 window at f≈0.98983 for any N) | **genuine divergence of the deployed B=1 pipeline AND of the single-forward model** (`1598984/100000 → (16, 47222)`; `30381/1900 → (16, 528)` inside the 916 battery's own envelope; 36/285 in-range single-forward cases); per uniform-random pair ≈ 1e−5 (observed 7.6e−6) → the shipped 2000/2000 and 400/400 random batteries expected ~0.02–0.04 hits: statistically blind to it; schoolbook+refine fallback exact on 8/9 witnesses, fails the three-F-nibble one |
| base-ISA token pipeline (`_token_pipeline_base`) | ➖ not re-proven (42/42 program battery stands) | battery-only |

### A11. The vanilla discrete-token-registers variant on stock Qwen2 — **W-FITS DONE** (`analysis/interp_fits/proof_vanilla.py`)
| item | EXH | result |
|---|---|---|
| frame codec (ints ↔ nibble tokens) | ✅ ALL 2²⁰ × 5 registers (5,246,976) + 4096 random frames | exact |
| per-op single-step transitions through the GENUINE `Qwen2ForCausalLM` forward (spec-decode path) | ✅ IMM/LEA (all 256 imm), PSH (256 × 2 depths), BZ/BNZ (256 AX), JMP (11 targets)+HALT; 🟡 ADD/SUB 1,963 structured rows each (not the full 65,536; 0.5–1.8 s/row here) | **5,474/5,474 op-rows exact on PC/AX/SP/BP**; STACK0 after a pop is a pass-through of the operand (SUBSET_BASE has no operand-stack memory) |
| the "standard AR loop" (`run_program_vanilla`) | 🟡 7 demos × 2 configs (+2 full-recompute) | **BROKEN on the current default build (0/7: AX=0 every step — no code KV frames in its window after the Sept-8 fetch fix)**; 7/7 byte-exact under the legacy code-table config (runtime-injected, 19 layers); loop ≡ iterated step structurally (window = BOS + prior frame) but no single build has both the domain proof and the working loop |
| multi-step / long-program | ➖ demo-only by nature | stated |

## B. Optimizer passes (deployed machine)
| pass | current proof | ∀-status |
|---|---|---|
| P1 §593 neg-half prune | ✅ exhaustive silu(−S·a) ≡ −0.0 (65,536) + bitwise 6w==3w | ✅ effectively |
| P2 decorative params | ✅ static no-read proof | ✅ |
| P3 magic-floor fold | ✅ ∀ all 2^64 pairs (tie-edge characterization + lattices + Z3 corrector chain; docs/INTERP_OPT_PROOF.md) | transcendental axioms only |
| C4_OPT_MUL_LEAN | ✅ ∀ all 2^64 pairs (full 2^32 outer product — upgrades the arc's 65,536 diagonal artifact; ±0.0 lemmas) | none in domain |
| C4_MEM_ORD_CLASSES (latest-wins ordinals) | ✅ exhaustive sequences + 8 Z3 lemmas (monotone, injective below T+1, 42.25-logit margin) | class saturation > T+1 (by design, documented) |
| envelope-rejected items (W_k zero etc.) | ✅ documented rejection (honesty rule) | ➖ |

## C. Runtime-semantics optimizations — **W-C DONE** (`analysis/interp_runtime/proof_runtime{,_model}.py`, `docs/INTERP_RUNTIME_PROOF.md`)
| item | current | ∀-status |
|---|---|---|
| KV eviction / bounded-KV (quine gap closed, 0.33GB byte-exact) | ✅ invariant "dropped row has softmax1 weight exactly 0 (fp32)": local-window (deficit 180 > 104) + content-bound (1.6e9) unconditional; superseded rows iff gap ≥ 4 frames (25 in fp64); schedule exhaustive 459,872 traces / 937,988 reads, 0 violations; quine block-0 unbounded audit 1199×20 heads exactly 0; bounded == unbounded hidden L∞ 0 (P0); gap-2 witness M2 = 7.0e−26 bit-visible, decode-exact | ✅ fp32 on all shipped workloads (min gap 4–5); ❌ fp64 (G-A1); unbounded whole-model reference only ≤ ~700 tokens (G-A2) |
| latest-wins store semantics | ✅ Z3 17/17 (ordinal monotonicity, thermometer `= T−2|o−t|`, score signs, margin ≥ 42.25d−16, one-hot select, unique winner iff ≤ T+1); mechanism enum 299,592 traces; real weights 310/310 margin ≥ 42.8 | ❌ as a POSITION-INDEPENDENT mechanism: RoPE lane 14 (ordinal bias, 2.4e−3 rad/row) inverts latest-wins at same-address gap ≥ ~400 rows (returns 9 for 42), lets a 1-bit near-miss win at ≥ 450, sinks the exact row ≥ 1800; > T+1 writes → 41/25 for 42. Compaction (≤ 256 keyed addrs) keeps production inside the safe domain → compaction IS load-bearing |
| fast-path/speculative decode | ✅ condition: byte-equivalent iff draft `store_log` == reference driver's `(stack-top, AX)` per store step (+ direct-CAM: resolution == latest-wins over it); abstract verifier 7,966 programs / 6 draft classes / 4 verifiers; real model 24 runs, 6/6 theorems | ❌ residual on EVERY path: self-consistent wrong store value/address accepted (softmax + FAITHFUL_ATTN_EVICT too; witnesses AX 99 / 0 for 66); direct-CAM adds self-consistent read-resolution (VERIFY_ADDR closes the address-swap subclass only) |

## D. Tooling/components (already hardened)
interp_common helpers (bit-identity ✅ + HYP ✅ + fp32-NaN fix), C1 checker (selftest 23/23 ✅),
probe semantics (0/0 fixed ✅), distill ALU (validated ✅ + HYP ✅ + imm clamp ✅),
Hypothesis suite 9/9 ✅, interp_proof ✅ complete, Schematic integration ✅ (quota-blocked recheck noted).

## E. The C90 → C4 transpiler (`id_port/c90_e2e/`)
| item | current | target |
|---|---|---|
| per-CASE verification vs gcc | ✅ 281/281 in-subset (transpiler_harness + verify_flash_*) | keep |
| per-CONSTRUCT translation validation | ✅ **W-T DONE** — `analysis/id_port_tv/proof_transpiler.py` (+ `results/transpile_tv.json`, `docs/INTERP_TRANSPILE_PROOF.md`): 53 construct families × exhausted/dense domains (231,086 points; full 256×256 char-pair sweeps for bitwise/cmp/promotion; k=0..31 shift exhaustion), transpiled bytecode on the reference VM (compiler32+c4vm32u, the 281/281 machine) vs BATCHED `gcc -m32 -std=c90` + an independent Python C-semantics oracle (17/17 agreement). **50/53 PASS**; the 3 MISMATCH are root-caused with minimal witnesses, NOT fixed: D1 softint64 ternary corrupts later `(x>>32)`, D2 `&&`/`||` return raw operands (not 0/1), D3 goto-out-of-nested-loops drops loop-carried values. 7 input-shape compile boundaries (two struct values/fnptr tables/varargs-in-printf-args/…) recorded verbatim | keep (re-run after any transpiler change) |
| structural round-trip (bytecode → decompiled C) | ✅ **W-T**: per-construct round-trip through `analysis/decompiler/c4_decompiler.py` on the SAME domains — 43/53 behavioral PASS; 10 gaps are DECOMPILER-side (switch structuring, data-segment address moves on string/global programs, `?`-operand recompiles on softint64/fnptr-helper shapes) — verbatim per row in the JSON | decompiler fix backlog |
| verified-compiler (algorithm-level proof) | ➖ out of scope by design | CompCert-scale; stated boundary |

## F. The IR weight-authoring compiler (`neural_vm/unified_compiler`, pinned `452db860` = `main`) — **W-IR DONE** (`analysis/interp_irproof/proof_lowering.py`, `docs/INTERP_IR_PROOF.md`)
Per-constructor ∀ proofs that LOWERED WEIGHTS ≡ DECLARED SEMANTICS (the repo's CompCert-lite layer):
| item | EXH status |
|---|---|
| every FFNRule form (constant/gated; conditions × thresholds × gates × gate_terms × gate_biases × writes × `+offset`/dup/alias dims; degenerate empty rules) + all 7 building blocks (step/one_hot/band_range/multi_way_and/multi_way_or/cancel/lookup) | ✅ lowered tensor cells == independent cell-algebra oracle EXHAUSTIVELY over enumerated grids (288+432+~90 instances); module forward == independent fp64 silu algebra on 24,098 condition-region probes (0 exact-region violations vs the step idealization); `symbolic_ffn` == independent step oracle (4,408 probes) |
| attention `DeclarativeAttentionHeadSpec` + `AP`/`AO` (slots, dup cells, boundary, slopes, GQA `group_size`, custom `head_dim` cumulative bases, same-head collisions) + `TokenEmbeddingRule` ×3 targets | ✅ weight-level exact vs independent cell algebra (assignment last-wins, kv-head bases, cumulative layouts); behavioral = independent fp64 causal masked-softmax from declared writes (11 sequences/spec); GQA/custom-HD weight-level only (needs the deployed GQA/vision runtime — stated) |
| lowering-level invariants (scope resolution, `dominates_at`, sign-aware contribution algebra, predicate engine) | ✅ INV-P entails/sat/overlaps SOUND vs exhaustive finite-model oracle (1,040 pairs; 0 unsound); INV-E effective_predicate over-approx sound in the strict-conjunction regime (25,248 checks, 0 violations); INV-C sign/dominance + units gap bridged ∀ probes; gaps CHARACTERIZED not hidden: F1 multi_way_and default-thr AND-hold iff max_w<2·min_w (738/780 tuples), F2 52/138 production scope strings in a legacy language `predicates.parse` rejects (scope contract unchecked, fail-loud), F3 contradiction-collapse under-approximates firing set outside strict conjunction (2 minimal witnesses), F4 strength algebra in step-units (ratio 100 vs machine), F6 shipped gate fail-loud on thr≤0/shared-dim shapes |
| full-model lowering (dim layout, allocators, op ordering, band suppressors), runtime softmax1/KV-eviction/GQA-repeat, imperative fragments | ➖ out of scope by design (gated by golden hash + 1096; boundaries stated in the doc) |
## F. The ORACLE foundation layer — **W-O DONE** (`analysis/interp_oracle/proof_oracles.py`, `docs/INTERP_ORACLE_PROOF.md`)

Every ✅ above is relative to reference oracles that were themselves never
cross-verified as a population.  W-O is the foundation check: a 17-row oracle
inventory (every Python VM, the c4 C references, gcc `-m32 -std=c90`, and the
absent `c4vm32u` recorded), a whole-ISA cross-differential on the fork classes
the campaign found (sign-crossing CMP, SHR v<0 counts [0,64), shift counts ≥32
and ≥2^16, JSR past 256 instructions, wide IMM/LEA, signed-char LC, sign-class
DIV/MOD + b=0), exhausted on the enumerable domains + stated-N dense samples,
with BOTH deployed example machines as the anchor tie-in (54 rows / 3,084
cases / 0 divergences).  Pre-fix: 11,233 oracle-vs-anchor divergences across
6 latent forks (compiler-ABI + decompiler-trace shift-count `&31`;
`ref_interpret`@32's IMM/LEA/bitwise/JSR `&0xFF`; `word32_draft_vm`'s logical
SHR / `&31` / C-trunc DIV; `ref_interpret_words`' unsigned LT + unsigned LC;
`pf_speculative` + `coreutil_driver` shift-count `&31`) — ALL FIXED
(compute-path only, zero weight changes), post-fix 0 on every ISA-family
oracle, every gate re-run green (coreutils 12/12 identical, W7 0 violations,
edge-ops 67/67, selfhost PASS).  FX-2's `ref_trace_compiler_abi` CMP claim was
already fixed in this lineage; the live fork at those lines was the shift mask.
Remaining divergences are exactly the two documented families (c4/C-reference
semantics; the ISA's unsigned-floor DIV vs C signed-trunc on negatives —
witnessed verbatim).  Gap: `c4vm32u` absent from every tree (recorded).

## The transcendental boundary (applies to every row above)
σ/log/exp are outside decidable SMT and outside Super's engine. Coverage =
exhaustive evaluation of the actual implementations (A1's L1 + L9 over ALL
2³² divisors) as stated axioms; every higher theorem is machine-checked
modulo them and names the dependence. Removing this boundary = formalizing
libm (Flocq-scale, out of scope by design).

## Wave plan (subagents, machinery now templated)
1. **W-A3**: DONE — 51/51 lemmas, all 11 DAS machines (942631f7; arithmetic ∀ 2^64; CMP_EQ full delta domain; DIV on cited axioms). CAMPAIGN COMPLETE: all waves merged.
2. **W-Lean**: DONE — analysis/interp_lean.lean, 14 theorems, #print axioms clean, merged 2c8a8512.
2b. **W-LeanFP**: DONE — core-only binary64 model, rounding facts, §555 magic_floor, lane round-trips kernel-decided; 0 external hypotheses.
3. **W-A2**: DONE — full-domain exhaustion + Z3 20/20 incl. fp64 lane lemmas; sharp cross-edge biconditional (docs/INTERP_2MLP_PROOF.md).
3b. **W-A4**: DONE — wave-1 substrate: per-component exhaustion through the actual matrices (dust 0.0, full-2^32 half-product sweeps), READ-head all-buffers theorem (leak bound ≤ 6.1e-4 ≪ 0.5 to N=4096), §8a closed form as a GLOBAL Z3 biconditional over BV64 lanes; honest scope: the matrix FFN diverges from the deployed cell in two named ways (docs/INTERP_WAVE1_PROOF.md).
4. **W-B**: DONE — P3 magic-fold ∀ 2^64, MUL_LEAN ∀, MEM_ORD exhaustive+Z3 (docs/INTERP_OPT_PROOF.md). **W-C**: DONE — (i) KV-eviction safety PROVEN with exact domains (weight-zero iff deficit ≥104 fp32; block-0 quine audit L∞ 0.0 over all 37,591 rows); (ii) latest-wins CAM proven in-model BUT REFUTED position-independent on the real machine (ordinal-bias lane on RoPE lane 14: old row wins at gap ≥ ~400 — COMPACTION IS LOAD-BEARING beyond ~350 uncompacted rows); (iii) fast-path exact condition characterized; self-consistent wrong store values accepted-WRONG on every verifier path (docs/INTERP_RUNTIME_PROOF.md).
5. **W-A5**: DONE — per-step ∀ for all 31 neural ops + fabric + READ head, Z3 133/134, stated induction + 39 fresh programs 0 violations; residuals: 4 I/O syscalls + lib-lowering battery-only, induction unmechanized (docs/INTERP_DEPLOYED_PROOF.md). **W-A6**: DONE — all 12 ops exact ∀ 2^64 (fp32-limb); semantic forks G1-G5 incl. the fp64 baseline's own wide-MUL inexactness (docs/INTERP_FP32LIMB_PROOF.md).
5b. **W-T**: DONE — per-construct gcc-oracle TV 50/53, 231,090 domain points, 3 root-caused transpiler bugs (D1 softint64 ternary; D2 &&/|| raw-operand; D3 goto loop-carried), 7 compile-boundary witnesses; round-trip 43/53, failures decompiler-side (docs/INTERP_TRANSPILE_PROOF.md).
6. Z3 layer COMMITTED (interp_z3.py); fp-column timeouts documented above.
7. **W-F**: DONE — fused-kernel faithfulness: both GPU-fused cells (CPU bitwise-exact vs their proven parents; CUDA characterized — the fp64 cell's pow-ladder byte divergence found + fail-closed; the limb cell bitwise-clean and G6's silu/pow half closed), the sorted-KV select-equivalence proven (Z3 43/43 + full enumerations), the gather kernels decode-exact on enumerable slices (docs/INTERP_FUSED_PROOF.md).
8. **W-FITS**: DONE — the two small families (docs/INTERP_FITS_PROOF.md): (a) the
   fits-0.5B compact divide: compositional ∀ outside a characterized FORK class
   (place-value ALL 2³² tuples × 12 forms; decompose ALL residues for stages 5..0 +
   class sweeps for 7, 6; q·b unit ALL M < 2³³; flags analytic ∀ |rem| < 2³³; 1.05M
   structured + 524k random, 0 failures outside FORK) — and the FORK class is a REAL
   divergence (≈1e−5 per random pair; compact pipeline AND the single-forward model;
   the shipped random batteries were statistically blind to it), plus the B>1
   flag-order fragility and the single-forward RMSNorm residue 1−r = 2.05e−8 that
   bounds its envelope; (b) vanilla Qwen2: codec ∀, 5,474/5,474 per-op rows exact on
   stated domains through the genuine forward, AR-loop demo path broken on the default
   build (0/7) / exact under the legacy config (7/7).
7. **W-D**: DONE — the realtime Doom stack: DRAWPATCH fold 765,216/765,216
   gcc-verbatim + true-text on-VM 13/13 + SHA gate re-run; pow2 rewrite
   trace-equivalent; sorted-KV == latest-wins (Z3 14/14 + 719,875 exhaustion +
   deployed diffs); fused FFN kernels bitwise incl. the hazard
   (docs/INTERP_DOOM_RT_PROOF.md).
8. **W-IR**: DONE — per-constructor ∀ proofs that the IR weight-authoring
   compiler lowers declared semantics to weights exactly (cells exhaustive,
   behavior vs independent fp64 algebra on 24k region probes, predicate
   engine sound vs finite-model oracle); 8 characterized gaps reported
   verbatim, none fixed (docs/INTERP_IR_PROOF.md).
7b. **W-SE**: DONE — the fused SELF-EMULATION path (dedup weights + fused MAC
   + fused tail, the 69.8x step collapse): all three levers BITWISE-exact vs
   the unfused runtime over enumerable domains (2.69M-value silu sweep,
   200,806x4-combo add battery, 10-op palette graph, real-model e2e 0/3
   frames, palette boundary fails closed); step-collapse grounding re-run
   (23.23M -> 332,776 = 69.82x); the MAC differential re-run under a cgroup
   memory cap (its build is >100GB RSS — recorded) —
   (docs/INTERP_SELFEEMU_PROOF.md).
7c. **W-SE/GPU**: DONE — the CUDA-vs-CPU divergence census (the G0 confound +
   the pow(2,k) defect made systematic): the pow2 ANCHOR (fp64 pow defective
   at 128/1024 integer k on CUDA, exp2 exact everywhere = the deployed fix
   sound), fp32 silu/sigmoid/exp last-bit rates quantified at 200k scale, the
   limb-saturated silu domain EXACT both dtypes, fp64 GEMM bitwise through
   K=1024 on this stack, log-ladder KEY-stable, NaN-payload-only div/fmod
   edges — the reference table future waves cite
   (docs/INTERP_GPU_CENSUS.md).
8. **W-O**: DONE — the ORACLE foundation layer (§F above): whole-ISA oracle
   cross-differential vs gcc-native + the machines; 6 latent oracle forks
   fixed, every gate re-run green (docs/INTERP_ORACLE_PROOF.md).
