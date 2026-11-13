# INTERP_PROOF_COVERAGE — the everything-checklist

Status legend: ✅ done · 🟡 partial/battery-only · ❌ gap · ➖ not applicable
(method cannot apply, reason stated) · 🔄 in flight at time of writing.
Methods: **EXH** full-domain exhaustion (interp_proof-style) · **HYP**
Hypothesis properties · **SUP** Schematic Super · **Z3** · **LEAN**.

## A. Transformer-form machines (§-constructions)

### A1. `analysis/interp_sae/minflop_machine.py` — the 12-op composed machine
| item | EXH | HYP | SUP | Z3 | LEAN |
|---|---|---|---|---|---|
| ADD (§591+§600) | ✅ all pairs | ✅ | ✅ | ✅ carry-chain | ❌ |
| SUB (two's compl.) | ✅ all pairs | ✅ | ✅ | ✅ | ❌ |
| MUL (§593 halves) | ✅ all pairs (L7 exhausted) | ✅ | ✅ | 🔄 block lemma | ❌ |
| AND/OR/XOR (§593 bits) | ✅ all pairs | ✅ | ✅ | ✅ | ❌ |
| SHL/SHR (§597) | ✅ all pairs | ✅ | ✅ | 🔄 32 concrete-k | ❌ |
| EQ (§574) | ✅ all pairs | ✅ | ✅ | 🔄 premise | ❌ |
| LT | ✅ all pairs | ✅ | ✅ | 🔄 | ❌ |
| DIV/MOD (§653+§555) | ✅ all pairs (L9 = all 2³² divisors) | ✅ | ❌ blocked (log/exp) | 🟡 conditional A2 | ❌ |
| component columns (§591/§593/§574) | ✅ full domains | ✅ | ✅ (3 overclaims fixed; recheck pending quota) | 🔄 T3/A1 | ❌ |
| magic floor (§555) | ✅ | ➖ | ➖ | 🔄 T2 | ❌ |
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

### A4. `analysis/interpretability/common.py` — wave-1 instrumented substrate
build_alu_ffn (§591/§593/§574 as W matrices), build_read_head (§653 RoPE sink head):
| item | EXH | HYP | SUP | Z3 | LEAN |
|---|---|---|---|---|---|
| ALU FFN ∀-proofs | 🟡 broad batteries + battery-retest | ❌ | ❌ | ❌ | ❌ |
| READ head (incl. the closed-form knockout predictor) | 🟡 291+120 buffers | ❌ | ❌ | ❌ | ❌ |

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

## The transcendental boundary (applies to every row above)
σ/log/exp are outside decidable SMT and outside Super's engine. Coverage =
exhaustive evaluation of the actual implementations (A1's L1 + L9 over ALL
2³² divisors) as stated axioms; every higher theorem is machine-checked
modulo them and names the dependence. Removing this boundary = formalizing
libm (Flocq-scale, out of scope by design).

## Wave plan (subagents, machinery now templated)
1. **W-A3**: proof port to the DAS machines (biggest gap).
2. **W-Lean**: T1 lemmas in Lean 4 core (toolchain installed at ~/.elan, v4.36.0-rc2).
3. ~~**W-A2**: restate machine2's exhaustive results as named lemmas + Z3.~~ **DONE** — `analysis/interp_2mlp/proof_2mlp.py` (44 exhaustion lemmas, Z3 20/20 unsat, `docs/INTERP_2MLP_PROOF.md`).
4. **W-B/C**: optimizer-pass + runtime-semantics equivalence layers (needs scoping).
5. **W-A5/A6**: deployed fp64-whole wiring argument; fp32-limb dust analysis.
