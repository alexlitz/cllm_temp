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
| component columns (§591/§593/§574) | ✅ full domains | ✅ | ✅ (3 overclaims fixed; recheck pending quota) | ❌ solver timeouts (bridge lemma proves; error-bound reasoning is Z3's gap) | ❌ |
| magic floor (§555) | ✅ | ➖ | ➖ | ✅ unconditional IEEE-754 | ❌ |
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
| ADD_ripple / MUL_half_orig / XOR_orig / CMP_EQ / DIV_magic / DIV_fold / XOR_lean + hidden sites | 🟡 battery only (18/18 L-inf 0 vs deployed cells, ~8.3k cases) | ❌ | ❌ | ❌ | ❌ |
| **This is the biggest gap** — small domains, machinery ports directly | | | | | |

### A4. `analysis/interpretability/common.py` — wave-1 instrumented substrate — **W-A4 DONE** (`analysis/interpretability/proof_wave1.py`, `docs/INTERP_WAVE1_PROOF.md`)
build_alu_ffn (§591/§593/§574 as W matrices), build_read_head (§653 RoPE sink head):
| item | EXH | HYP | SUP | Z3 | LEAN |
|---|---|---|---|---|---|
| ALU FFN ∀-proofs | ✅ **W1-W7**: add cols / carry step / bit / shift EXACT (dust 0.0) over full component domains; mul half-products EXACT over the FULL 2^32 outer product per unit (neg halves dead ∀ pairs); zd closed form exact + P1 extension to the signed-32-bit difference domain; honest scope: matrix-form down-reassembly divergences + spare1 collision named | ➖ | ❌ | ✅ ZW1-ZW7 (fp64 round-trips exact; recombine mod 2^32; P1 band; see tally for solver-limited entries) | ❌ |
| READ head (incl. the closed-form knockout predictor) | ✅ **R0-R4**: all 256 len-1 + all 65,536 len-2 buffers byte-exact; ALL-buffers theorem per length via the value-independent leak bound (≤6.1e-4 ≪ 0.5, all position pairs, N≤4096); W_v/W_o exactly inert ∀ buffers; knockout blend bitwise-uniform; §8a predictor + constructed ties | ➖ | ❌ | ✅ ZR1 (alpha scale, real arithmetic) + **ZKO1/2/5: the closed form as a biconditional over BV64 lanes ∀ n≤64** + wave-1-BUF ground instance + refuted witness | ❌ |

### A5. Deployed runtimes: `examples/` cells, `Fp64WholeFullISAVM` (567-U)
| item | EXH | HYP | SUP | Z3 | LEAN |
|---|---|---|---|---|---|
| §-cells (shared with A1's components) | 🟡 per-pass proofs (P1: 65,536 exhaustive) | ❌ | ❌ | ❌ | ❌ |
| whole-machine ∀ byte-exactness | ❌ GAP (wiring argument over the 567-U composition) | ❌ | ❌ | ❌ | ❌ |

### A6. `Fp32LimbFullISAVM` — limb-split fp32 arithmetic
🟡 byte-identical traces vs fp64 on the syscall program (506 steps); **own dust/rounding analysis unstarted** — different arithmetic path, A1's lemmas do not transfer directly.

### A7. Full 1096-layer VM — ➖ out of ALU-proof scope; its gate is the 1096 suite + golden hash.

## B. Optimizer passes (deployed machine)
| pass | current proof | ∀-status |
|---|---|---|
| P1 §593 neg-half prune | ✅ exhaustive silu(−S·a) ≡ −0.0 (65,536) + bitwise 6w==3w | ✅ effectively |
| P2 decorative params | ✅ static no-read proof | ✅ |
| P3 magic-floor fold | 🟡 gates + 6.5k adversarial div battery | ❌ ∀ |
| C4_OPT_MUL_LEAN | 🟡 byte-identity gates | ❌ ∀ |
| C4_MEM_ORD_CLASSES (latest-wins ordinals) | 🟡 impossibility proof + in-battery 6/6 | ❌ ∀ |
| envelope-rejected items (W_k zero etc.) | ✅ documented rejection (honesty rule) | ➖ |

## C. Runtime-semantics optimizations
| item | current | ∀-status |
|---|---|---|
| KV eviction / bounded-KV (quine gap closed, 0.33GB byte-exact) | 🟡 demos | ❌ equivalence proof vs reference VM |
| latest-wins store semantics | 🟡 regression + in-battery | ❌ |
| fast-path/speculative decode | 🟡 faithfulness tests (draft-trusted reads documented) | ❌ |

## D. Tooling/components (already hardened)
interp_common helpers (bit-identity ✅ + HYP ✅ + fp32-NaN fix), C1 checker (selftest 23/23 ✅),
probe semantics (0/0 fixed ✅), distill ALU (validated ✅ + HYP ✅ + imm clamp ✅),
Hypothesis suite 9/9 ✅, interp_proof ✅ complete, Schematic integration ✅ (quota-blocked recheck noted).

## E. The C90 → C4 transpiler (`id_port/c90_e2e/`)
| item | current | target |
|---|---|---|
| per-CASE verification vs gcc | ✅ 281/281 in-subset (transpiler_harness + verify_flash_*) | keep |
| per-CONSTRUCT translation validation | ❌ GAP | W-T: for each C90 construct in the subset, exhaust/parametrize its input domain; transpiled bytecode executed on the reference VM must match gcc reference outputs on ALL of them |
| structural round-trip (bytecode → decompiled C) | 🟡 decompiler exists (14/14 behavioral; echo/cat/seq byte-identical) | W-T: round-trip equivalence per construct |
| verified-compiler (algorithm-level proof) | ➖ out of scope by design | CompCert-scale; stated boundary |

## The transcendental boundary (applies to every row above)
σ/log/exp are outside decidable SMT and outside Super's engine. Coverage =
exhaustive evaluation of the actual implementations (A1's L1 + L9 over ALL
2³² divisors) as stated axioms; every higher theorem is machine-checked
modulo them and names the dependence. Removing this boundary = formalizing
libm (Flocq-scale, out of scope by design).

## Wave plan (subagents, machinery now templated)
1. **W-A3**: proof port to the DAS machines — RUNNING (agent).
2. **W-Lean**: DONE — analysis/interp_lean.lean, 14 theorems, #print axioms clean, merged 2c8a8512.
3. **W-A2**: DONE — analysis/interp_2mlp/proof_2mlp.py (full-domain exhaustion vs independent schematics, 44 lemmas, Z3 20/20 unsat incl. the fp64 lane/down-constants lemmas; sharp biconditional: cross edges carry info IFF both endpoints live; docs/INTERP_2MLP_PROOF.md).
3b. **W-A4**: DONE — analysis/interpretability/proof_wave1.py (wave-1 substrate: per-component exhaustion through the actual matrices, all dust 0.0 incl. the full-2^32 half-product sweeps; the READ-head all-buffers theorem via the value-independent leak bound; the §8a closed form as a Z3 biconditional over BV64 lanes; docs/INTERP_WAVE1_PROOF.md).
4. **W-B**: optimizer-pass equivalences — RUNNING (agent); **W-C**: runtime semantics — queued after W-B.
5. **W-A5/A6**: deployed fp64-whole wiring + fp32-limb dust — RUNNING (agents).
5b. **W-T**: transpiler translation-validation — RUNNING (agent).
6. Z3 layer COMMITTED (interp_z3.py); fp-column timeouts documented above.
