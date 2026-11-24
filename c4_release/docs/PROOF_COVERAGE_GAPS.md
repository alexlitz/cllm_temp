# PROOF_COVERAGE_GAPS — closing the open cells of INTERP_PROOF_COVERAGE (2026-11-23)

*[draft — AI-written, pending review]*

Branch `proof/coverage-gaps-and-ledger` (worktree `.claude/worktrees/proof-coverage-gaps`).
Scope: (a) every ❌ / 🟡 / 🔄 cell of `docs/INTERP_PROOF_COVERAGE.md`, plus a re-run of the
existing proof artifacts against the CURRENT code and the shipped canonical packages to find
STALE proofs; (b) the vanilla-carrier / in-host placement claims
(`docs/VANILLA_MINPARAM_QWEN2.md`, FEATURE_MATRIX "Emulation D"). The per-construction
ledger for all three canonical models is `docs/PROOF_LEDGER_2026_11_23.md`.

Status words: **PROVEN** = a proof-queue verdict (or a run completed here) says PROVEN over the
stated domain; **QUEUED** = script committed, smoke-tested on a slice, full check submitted to
`~/c4_runs/proof_queue` (verdict pending at time of writing); **STALE** = the committed proof
artifact predates a change to the code it is about; **BATTERY** = sampled evidence;
**➖** = the method does not apply / adds nothing (reason stated); **OPEN** = not done, blocker stated.

All heavy checks run through the queue (machine load ~150 on 64 cores). Every queue job
prints exactly one `PROOF_RESULT:` line; the job ids below are the queue ids.

## 1. Queue jobs submitted by this target

| job id | method | claim (short) | domain | status |
|---|---|---|---|---|
| `gaps-z3-shr-decomp` | Z3 | the ORIGINAL interp_z3 `shr[k]` Int↔BV equation, all k | k ∈ 0..31 × ai ∈ [0, 2^32) | **PROVEN** (250/250, max 4.7 s) |
| `gaps-lean3-core` | LEAN (local core 4.36.0-rc2) | `analysis/interp_lean3.lean`, 34 theorems | symbolic | see §6 |
| `gaps-a1-interp-proof-rerun-and-div-round` | EXH+Z3 | interp_proof `--full` re-run on current `minflop_machine` reproduces all committed verdicts, then L10′/L10″ close the CURRENT `q = round(qf)` DIV/MOD readout | P9: all 2^32−1 divisors; L10′: all a < 2^32, 1 ≤ b < 2^32 | see §6 |
| `gaps-stale-deployed-fp64pkg` | EXH+Z3 | `proof_deployed.py --full` on the SHIPPED `hf_release/c4-vm-minflop` reproduces `deployed_proof_full.json` | as INTERP_DEPLOYED_PROOF `--full` | see §6 |
| `gaps-stale-limbs-fp32pkg` | EXH | `proof_limbs.py` (full) on the SHIPPED fp32 package reproduces `proof_limbs.json` | all 12 ops ∀ 2^64 pairs (as INTERP_FP32LIMB_PROOF) | see §6 |
| `gaps-stale-optpasses-fp64pkg` | EXH+Z3 | `proof_passes.py --full` on the shipped fp64 package reproduces `opt_proof_results.json` (MO4 bake not re-run) | as INTERP_OPT_PROOF `--full` minus MO4 | see §6 |
| `gaps-lean4-nibble-local` / `gaps-lean4-nibble-axle` | LEAN / LEAN-AXLE | `analysis/interp_lean4_nibble.lean` (self-contained): radix-16 8-column carry chain, SUB carry-in, increment carry iff low nibbles all 0xF — compiled clean locally in this session | symbolic | **PROVEN** both (local 5.7 s; AXLE 31.8 s) |
| `gaps-host-placement` | Z3 (+ host runs) | placement identities H1–H4 + executions on cached ProtGPT3-MSA / APT3-275M | all finite float32 / reals | see §6 |

Rerun any of them with the `cmd` recorded in `~/c4_runs/proof_queue/done/<id>.json` from the
worktree's `c4_release/` directory.

## 2. Tools added (all in `analysis/proof_gaps/`)

| file | what it does |
|---|---|
| `z3_shr_decomp.py` | per-shift-amount decomposition of the Int↔BV SHR equation (S1 LIA, S2 BV, bridges B0–B4, EUF `COMPOSE[k]` with arithmetic opaque, `SANITY[k]` sat rows proving non-vacuity). `--kmax` for smoke slices. Earlier full run here: 250/250 queries as expected, max 6.8 s. |
| `lean3_check.sh` | compiles `interp_lean.lean`, `interp_lean_fp.lean` to scratch `.olean`, then `interp_lean3.lean`; fails on any `error:`, any `sorry`/`admit`/`native_decide` outside comments, or `sorryAx` in `#print axioms`. |
| `a1_div_round.py` | re-closes A1 DIV/MOD for the current readout (see §3.1). |
| `stale_rerun.py` | reads the committed artifact from git (`minflop-canonical:<path>`), runs the proof script, compares every verdict-bearing leaf (bools, sat/unsat/PASS/FAIL strings, failure-count ints); PROVEN only if rc 0, 0 differ, 0 missing. Self-tested: identical artifact → PROVEN, one flipped `linf` → REFUTED. |
| `run_on_package.py` | runs a research-tree proof script with every vendored module name aliased to the SHIPPED package module (exit check: no alias displaced). |
| `verify_vendor_identity.py` | static check that each package module equals its research source after the vendor import rewrite (whole modules: exact text; partial extractions: AST-identical per definition). Result (run here, `results/vendor_identity.json`): **fp64 15/15 identical, fp32 15/15 identical.** |
| `chain.py` | runs several checks as one job, single final PROOF_RESULT. |
| `ledger_queue_table.py` | renders queue verdicts as the ledger's markdown table. |
| `proof_host_placement.py` | §4. |

## 3. Cell-by-cell: INTERP_PROOF_COVERAGE §A1 (`minflop_machine.py`)

| cell | was | now | evidence |
|---|---|---|---|
| AND/OR/XOR · LEAN | ❌ | QUEUED | `interp_lean3.lean`: `andRec_spec`/`orRec_spec`/`xorRec_spec` (∀ n, a,b < 2^n) → `bitwise_and`/`_or`/`_xor` for a,b < 2^32 (the §593 per-bit products + place-value recombine == Nat `&&&`/`|||`/`^^^`), `or_add_and`. Job `gaps-lean3-core`. The GLM `glm/proof-lean_gaps` worker stopped (Z.ai balance) with a 13-line stub; its lemmas were reassigned to this target. |
| SHL/SHR · Z3 (k ≤ 16 timeouts) | 🟡 | already closed 11-13 by W-Z3R (`82d1e33a`, pure-BV wrap form, the coverage doc was not updated) + QUEUED: the ORIGINAL Int↔BV statement itself by decomposition | `gaps-z3-shr-decomp` |
| SHL/SHR · LEAN | ❌ | QUEUED | `shl_place_value` (a·2^k mod 2^32 == (a <<< k) mod 2^32), `shr_arith` (floor-of-signed/2^k + 2^32 wrap == sign-fill form, all k < 32), `shr_arith_bitvec` (== `BitVec.sshiftRight`) |
| EQ · LEAN | ❌ | QUEUED (skeleton) | `hat_zero_detect` / `eq_via_signed_diff` / `eq_exact`: the piecewise-linear second-difference hat is the indicator of d = 0 and a = b ⇔ signed-image difference = 0. The SiLU instance equals the skeleton only where interp_proof L1/L8 exhausted it (|arg| ≥ 36 or the (+E,0,−E) triple) — transcendental boundary unchanged. |
| DIV/MOD · all methods | ✅ (11-13) | **STALE → re-closure QUEUED** | see §3.1 |
| DIV/MOD · SUP | ❌ blocked | ➖ (unchanged) | Schematic Super has no log/exp; the §653 reciprocal enters every method only as the exhausted axiom L9 (all 2^32−1 divisors). SUP cannot be unblocked without formalised libm; Z3 + Lean already carry the composition over that axiom. |
| component columns · SUP "recheck pending quota" | 🟡 | OPEN | the Schematic Super service is not available to this agent (quota/credentials); nothing re-checked. Z3 (W-Z3FP 22/22) and EXH cover these columns independently. |
| component columns · LEAN | 🟡 | 🟡 (unchanged) | SiLU columns are transcendental; lane round-trips already in W-LeanFP; `fp64_mul16_exact`, `fp64_half_product_exact`, `fp64_sub32_exact` added in interp_lean3 (the two FP instances Z3 left `unknown`). |
| magic floor (§555) | ✅ | ✅ but **no longer on the A1 path** | `fd024cd8` (2026-11-15) removed it from `minflop_machine.readout`. The lemma remains the proof for the deployed fp64 `C4_OPT_MAGIC_FOLD=0` configuration and for A3's `DIV_magic` machine. |
| stream purity + images · LEAN | ❌ | QUEUED (arithmetic content) | `byte_recombine`, `bit_recombine`, `signed_image_roundtrip`, `frame_select` (one-hot dispatch). The support census itself is a finite matrix fact, EXH P4 (➖ for LEAN). |

### 3.1 A1 DIV/MOD is STALE for the current code — re-closure

On 2026-11-15 `fd024cd8` changed the readout from the magic floor
`q = round(((qf − 0.5) + 2^52) − 2^52)` to `q = qf.round()`. `interp_proof.p10_div_margin`
(lemma L10) still spot-checks the OLD form, so the 11-13 DIV/MOD cells describe code that no
longer runs. P9 (the reciprocal ε_r over all divisors) is unaffected (the commit touched only
the readout lines).

Re-closure (job `gaps-a1-interp-proof-rerun-and-div-round`):
1. **L9 (EXH, re-run)**: `interp_proof.py --full` on the current machine; its fresh
   `P9.eps_r` over ALL 2^32−1 divisors (`sampled: false`), plus every other committed verdict
   leaf reproduced (P1–P11, `stale_rerun.py`).
2. **L10′ (Z3, `a1_div_round.py`)**: δ = 2^32·(ε_r + 3·2^−53) < 0.4 (ε_r taken as its exact
   binary value), and ∀ ints 0 ≤ a < 2^32, 1 ≤ b < 2^32, reals qf with |qf·b − a| ≤ δ·b,
   ints n with |n − qf| ≤ ½: a < n·b + b ∧ n·b < a + b. **L10″**: 0 ≤ n ≤ 2^32 and n·b < 2^33
   (so `qf.round()` → int64 and the corrector products are exact). Sanity: δ = 0.6 admits a
   violation (sat). Smoke against the committed 11-13 ε_r (2.109e−15, δ = 1.05e−5): all unsat.
3. **CODE**: the script asserts on the source text that the readout is `round`, then
   `q−1 if q·b > a`, then `q+1 if q·b + b ≤ a` with `hi = q·b` computed once — equal to
   `divCorrector` of `interp_lean.lean` (the `+1` test cannot fire after a `−1`).
4. **LEAN `div_round_exact`** (interp_lean3, job `gaps-lean3-core`): under L10′'s conclusion,
   `divCorrector a b n = a / b` and `a − divCorrector·b = a % b`.

Composition: (1) ∧ (2) ∧ (3) ∧ (4) ⇒ DIV/MOD exact ∀ a < 2^32, 1 ≤ b < 2^32 on the current code.
Assumptions: fp64 round-to-nearest-even CPU evaluation (as L9), b = 0 handled by the dispatch
outside this lemma (unchanged).

## 4. Other sections

| section · cell | was | now |
|---|---|---|
| A2 (`machine2.py`) SUP / LEAN | ❌ | ➖ — every A2 claim is a finite statement already proven by **complete-domain enumeration** (4,096 / 512 inputs, nothing sampled) plus Z3 Z0–Z2. A Lean or Super restatement re-proves the same finite facts with no gain in strength. Source unchanged since 10-24 → not STALE. |
| A3 (DAS machines) SUP / LEAN | ❌ | ➖ for the same reason (∀ 2^64 via exhausted per-term lemmas); not STALE (`machines.py` unchanged since 10-16). |
| A4 (wave-1 substrate) HYP / SUP / LEAN | ❌ | ➖ (EXH over full component domains + Z3); not STALE (`common.py` unchanged since 10-15). |
| A5 (deployed fp64) HYP / SUP / LEAN | ❌ | ➖ for HYP/SUP (EXH + Z3 stronger). **STALE**: `deployed_proof_full.json` (11-13 05:07) predates the G4 JSR-mask fix in `clever_fp64_whole_runtime.py`/`clever_vm_runtime.py` (11-13 10:58) and W-O's `nibble_runtime.py` change (11-13 14:31). Re-run on the SHIPPED package: `gaps-stale-deployed-fp64pkg`. |
| A5 whole-machine ∀ (🟡 induction stated, not mechanized) | 🟡 | 🟡 improved: `run_induction` / `run_observable` (interp_lean3) mechanize the induction SCHEMA (per-step agreement under an invariant ⇒ whole-run and observable agreement); instantiating its hypotheses with the per-step lemmas of the actual machine remains a stated (unmechanized) bridge. The fp64 composed-step target (`proof/minparam-composed-step`) owns that bridge. |
| A6 (fp32-limb) | 🟡 "unstarted" | the coverage doc is outdated: W-A6 is DONE (`docs/INTERP_FP32LIMB_PROOF.md`, all 12 ops ∀ 2^64). **STALE-by-date**: artifact 11:35 / 11:44 vs `nibble_runtime.py` 14:31. Re-run on the shipped fp32 package: `gaps-stale-limbs-fp32pkg`. |
| A7 (1096-VM) | ❌ items | out of scope: retired, not canonical. Unchanged. |
| A8 fused GPU cells | ❌ CUDA pow2 / ➖ atomic order | findings, not gaps; GPU re-run not possible under the CPU-only queue. **STALE-by-date** (artifacts 11:42 < W-O 14:31); CPU-side rerun not attempted here. |
| A10 / A11 (fits-0.5B token pipeline, vanilla discrete-token variant) | 🟡 / ➖ | not canonical models (FEATURE_MATRIX: #923 is a per-token fit, not a runnable model); unchanged. |
| B optimizer passes | ✅ | **STALE-by-date** (artifact 11-13 05:03 < G4/W-O changes). Re-run on the shipped fp64 package: `gaps-stale-optpasses-fp64pkg` (MO4 bake excluded — it rebuilds a model). A predecessor run of the default-size passes against the package (`results/rerun_opt_passes_fp64pkg.json`, not via the queue, wall 1,308 s) reproduced ML1 over ALL 2^32 half pairs (0 mismatches), MF1–MF6, MO1–MO3; its `P1_P2` entry is `null` (the function returns nothing; its cites are under `P1_P2_cites`). |
| C runtime (KV eviction fp64 ❌; latest-wins position-independence ❌; fast-path residual ❌) | ❌ | these are REFUTATIONS already recorded (counterexamples), not open proofs; fast-path soundness is owned by `proof/fastpath-soundness`. Unchanged. |

## 5. (b) Vanilla carrier / in-host placement claims

Script `proof_host_placement.py` (job `gaps-host-placement`; predecessor run 25/25 rows PASS,
`results/host_placement_proof.json`; smoke `--no-hosts` re-run here 21/21).

| mechanism (claim as published) | result | method / domain |
|---|---|---|
| **H1 depth-zero layers** ("exact") | **identity, value-exact**: fl(±0·y) = ±0 (H1a), ±0 + ±0 = ±0 (H1b), fl(x + ±0) = x for every finite x (H1c); BIT-identical unless the residual entry is −0 (H1d; witness H1e: −0 + +0 = +0). Premise "finite activations" is necessary (H1f: 0·∞ = NaN). Real hosts: ProtGPT3-MSA layers ≥ 6 and APT3-275M layers ≥ 6 bitwise identical (4 / 52 comparisons, bias-free tail projections). | Z3 FP32 over all finite floats; host runs confirm the HF forward has that structure |
| **H2 MoE → dense** ("3.1e-6") | identical experts: **exact in reals** for any top-k (H2a, k = 2,3,4,8). In float32 the general softmax-weighted sum is NOT exact (H2b: 66,235 / 200,000 inexact, max rel 1.8e-7). **Exact float32 construction**: zero gate → softmax(0^8) → top-2 → (0.5, 0.5) exactly (H2e) and fl(fl(y·½) + fl(y·½)) = y for all finite y with \|y\| ≥ 2^−125 or y = 0 (H2c; H2d witness for the subnormal premise). Real host: zero gate == dense expert BITWISE on 416 rows (min \|output\| 6.5e-8 ≫ 2^−125); the trained gate is a **measured tolerance 2.86e-6** (the published 3.1e-6 is this class). | Z3 FP32 / reals |
| **H3 padded head** ("4.1e-5") | reals: zero-padded q/k with W_q·√(hd/d) gives q·k/√d (H3a); host RMSNorm (width H, weight √(D/H)) == D-dim RMSNorm **with eps′ = eps·H/D** (H3b, sympy); with the same eps it is NOT equal (H3c). float32: √8 irrational so the scale is exact only to rounding (H3d; d ∈ {4, 16} gives exact power-of-two scales). **Correction**: the published 4.1e-5 is the reference's eps mismatch (eps 1e-5 vs host 1e-6); against the eps′ formula the APT3 residual is **2.4e-7 (fp32) / 1.3e-7 (fp64 run; HF RMSNorm computes in float32)**. | sympy (reals) + Z3 FP32 (H3e) + measured |
| **H4 vocabulary extension** (carrier rows inside a larger tied vocab) | row-independence of the tied head: hidden states bitwise, carrier logits Δ = 0, zeroed extra rows give logits exactly 0; decode agreement holds iff the max carrier logit ≥ 0 — a data-dependent CONDITION (0 negative positions here; in the real 0.5B host it is BATTERY 14/14) | tiny genuine `Qwen2ForCausalLM`, exact |
| carrier executing inside Qwen2.5-0.5B (14/14) | **BATTERY** only; host outputs destroyed by construction (stated in FEATURE_MATRIX) | — |

## 6. Verdicts (filled from `~/c4_runs/proof_queue/done/`)

_Snapshot at the end of this session (queue backlog ~200 jobs; the long re-runs were still pending). Refresh with `python analysis/proof_gaps/fill_docs.py`._

<!-- BEGIN VERDICTS -->
| job id | target | method | verdict | wall s | detail / claim (truncated) |
|---|---|---|---|---|---|
| `gaps-lean4-nibble-axle` | coverage-gaps | LEAN-AXLE | **PROVEN** | 31.8 | all theorems in the file verified on AXLE (env lean-4.36.0), no sorry, standard axioms only |
| `gaps-lean4-nibble-local` | coverage-gaps | LEAN | **PROVEN** | 5.7 | interp_lean4_nibble.lean compiles on core Lean 4.36.0-rc2: 5 theorems, no sorry, standard axioms only |
| `gaps-z3-shr-decomp` | coverage-gaps | Z3 | **PROVEN** | 10.3 | interp_z3 shr[k] equation for ALL k in 0..31 and ALL 0<=ai<2^32 (k=0 direct; k=1..31 by S1/S2/B0-B3 + EUF COMPOSE; 250/250 queries as expected, max 4.72s) |
| `gaps-a1-interp-proof-rerun-and-div-round` | coverage-gaps | EXH+Z3 | **PENDING** |  | (i) interp_proof.py --full re-run on the CURRENT minflop_machine reproduces every committed verdict leaf of interp_sae/results/interp_proof.json (P1-P11; P9 eps |
| `gaps-host-placement` | coverage-gaps | Z3 | **PENDING** |  | host-placement identities: H1 depth-zero residual identity (float32 value identity for all finite activations; bitwise except -0), H2a reals MoE->dense any top- |
| `gaps-lean3-core` | coverage-gaps | LEAN | **PENDING** |  | analysis/interp_lean3.lean (34 theorems: bitwise_and/or/xor recombine for a,b<2^32, shl_place_value, shr_arith + shr_arith_bitvec all k<32, hat_zero_detect/eq_e |
| `gaps-stale-deployed-fp64pkg` | coverage-gaps | EXH+Z3 | **PENDING** |  | proof_deployed.py --full executed against the SHIPPED fp64 package hf_release/c4-vm-minflop (sys.modules aliased to package modules) reproduces every committed  |
| `gaps-stale-limbs-fp32pkg` | coverage-gaps | EXH | **PENDING** |  | proof_limbs.py (full) executed against the SHIPPED fp32 package (pkg-fp32 worktree, hf_release/c4-vm-minflop-fp32, modules aliased) reproduces every committed v |
| `gaps-stale-optpasses-fp64pkg` | coverage-gaps | EXH+Z3 | **PENDING** |  | proof_passes.py --full (W-B: P1/P2, P3 magic fold MF1-MF6, MUL_LEAN ML1-ML4 incl. all 2^32 half pairs, MEM_ORD MO1-MO3) executed against the SHIPPED fp64 packag |
<!-- END VERDICTS -->


### 6a. Default-size re-runs left by the predecessor agent (not queue verdicts)

Two background runs started 17:12 by the earlier (cut-off) agent finished at 18:08–18:11 and
overwrote the committed artifacts in this worktree; they are saved as
`analysis/proof_gaps/results/predecessor_default_rerun_{interp_proof,deployed_proof}.json` and
the committed artifacts restored. Compared with `stale_rerun.py`'s leaf comparator:
`interp_proof.py` (default sizes, current `minflop_machine`): all 7 gated verdict leaves equal
except `P9.sampled` (true — default size, expected), P11 battery byte-exact;
`proof_deployed.py` (default sizes, 3,533 s) **run through `run_on_package.py --pkg fp64` on the
SHIPPED package** (log `results/predecessor_default_rerun_deployed_fp64pkg.log`: 12 aliases, 0
displaced): **309/309 gated verdict leaves identical** to the committed default-size
`deployed_proof.json` — i.e. the default-size A5 lemmas hold on the shipped fp64 package (in that
mode the §653 sweep covers 2^24 + adversarial divisors, so that one lemma is sampled there; the
ALL-2^32 form is the queued `gaps-stale-deployed-fp64pkg`). The interp_proof run's provenance is
the research tree (current `minflop_machine`). A third predecessor run (`proof_limbs` on the
shipped fp32 package, outside the queue, log `/tmp/pg_logs/limbs_fp32pkg.log`) was still running
at hand-off (L0, L1 split/join 8.59e9 checks, L2 PASS so far).

## 7. Proposed text for shared files (not edited here)

**Rows to add to `docs/INTERP_PROOF_COVERAGE.md` §A1** (replace the cells named):

```
| AND/OR/XOR (§593 bits) | ... | LEAN: ✅ bitwise_and/or/xor (interp_lean3, queue gaps-lean3-core) |
| SHL/SHR (§597) | ... | Z3: ✅ all k (W-Z3R pure-BV 82d1e33a; ORIGINAL Int↔BV form by decomposition, gaps-z3-shr-decomp) | LEAN: ✅ shl_place_value, shr_arith, shr_arith_bitvec |
| EQ (§574) | ... | LEAN: ✅ hat_zero_detect/eq_exact (piecewise-linear skeleton; SiLU instance via EXH L1/L8) |
| DIV/MOD | STALE 11-15 (fd024cd8 round readout) → re-closed: EXH L9 re-run + Z3 L10′/L10″ (a1_div_round.py) + LEAN div_round_exact (gaps-a1-interp-proof-rerun-and-div-round, gaps-lean3-core); SUP ➖ (log/exp) |
| stream purity + images | ... | LEAN: ✅ byte/bit/signed-image round trips + frame_select (arithmetic content; support census stays EXH) |
| magic floor (§555) | note: no longer on the A1 readout since fd024cd8; still the lemma for fp64 MAGIC_FOLD=0 and A3 DIV_magic |
| A5 whole-machine | 🟡 induction schema mechanized (run_induction/run_observable); instance bridge stated |
| A6 | W-A6 DONE (INTERP_FP32LIMB_PROOF); re-run on shipped fp32 package: gaps-stale-limbs-fp32pkg |
| A2/A3/A4 SUP+LEAN, A5 HYP/SUP | ➖ subsumed by complete-domain EXH + Z3 (finite statements) |
```

**`docs/FEATURE_MATRIX.md` "Proofs" row** (proposed):

```
| Proofs | per-construction ledger docs/PROOF_LEDGER_2026_11_23.md; 0.5B: see PROOF_05B_* rows there (battery-dominated) | 11-13 campaign re-run against the SHIPPED package (vendor modules text-identical 15/15; deployed + opt-pass proofs re-run: <verdicts>); exhaustive divide + Z3/Lean | proof_limbs re-run on the shipped fp32 package (<verdict>); vendor modules 15/15 identical |
```
