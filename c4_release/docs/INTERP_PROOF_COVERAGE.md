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

### A2. `analysis/interp_2mlp/machine2.py` — AM/SA/XA/SS
| item | EXH | HYP | SUP | Z3 | LEAN |
|---|---|---|---|---|---|
| out == ref, all 4 machines | ✅ **complete-domain enumeration** (proof by exhaustion; nothing sampled) | ✅ | ❌ | ❌ | ❌ |
| 45 unit-ablation predicates | ✅ exact | ➖ | ➖ | ❌ | ❌ |
| restated as named lemmas | ❌ GAP (data exists; restate) | | | ❌ | ❌ |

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
3. **W-A2**: restate machine2's exhaustive results as named lemmas + Z3.
4. **W-B/C**: optimizer-pass + runtime-semantics equivalence layers (needs scoping).
5. **W-A5/A6**: ~~deployed fp64-whole wiring argument~~ (W-A5 DONE — see A5);
   fp32-limb dust analysis still open.
