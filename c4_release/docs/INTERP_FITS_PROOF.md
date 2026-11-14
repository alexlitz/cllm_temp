# INTERP_FITS_PROOF — named lemmas for the two SMALL model families (wave W-FITS)

Artifacts: `analysis/interp_fits/proof_fits05b.py` → `results/proof_fits05b.json` and
`analysis/interp_fits/proof_vanilla.py` → `results/proof_vanilla.json`.
Coverage-sheet rows: **A10** (fits-0.5B / #923 token pipeline) and **A11** (vanilla
discrete-token registers on stock Qwen2) in `INTERP_PROOF_COVERAGE.md`.  Method
templates: `INTERP_PROOF.md`, `INTERP_FP32LIMB_PROOF.md` (same honest scope:
numerical-analysis standard; every enumerable domain exhausted through the ACTUAL
blocks; compositions proven component-wise; the transcendental touchpoint — `silu`
as relu/identity — exhausted on its finite domains and tabulated).  Analysis-only:
nothing under `c4_min/` was modified; the pipeline builders are imported.  CPU,
fp64, one thread, RSS-watchdogged at 3.8 GB.

**FX-6 amendment (2026-11-13).**  W-FITS's one open c4_min item is now FIXED:
`run_program_vanilla` carries the code KV frames + the fetch@PC query under the
default (`code_from_memory=True`) build — see V4 below.  All V1–V4 lemmas were
re-run green on the fixed tree (`results/proof_vanilla.json`, refreshed); the
`c4_min/qwen_vanilla_vm.py` change is DRIVER-ONLY (no weight change; the vanilla
variant is demo-only and off the neural golden path).

Known REMAINING gap (pre-existing, verbatim): the vanilla MEMORY-subset AR loop
(LI/SI) under the default build — `test_memory_store_load_vanilla` fails with
`ax=[5, 5, 35, 35, 5, 0, 0]` want `[5, 5, 35, 35, 5, 35, 35]` (the LI load
returns 0; probed: the `mem-prep` block's QRY_BIN re-expand from the recomposed
AX_VAL loses bit 0 at the integer boundary once the code frames join the
read-CAM softmax).  Pre-FX-6 the same test failed HARDER (`ax=[0,0,0,0,0,0,0]`
on the default build — the wholesale breakage above), so this is NOT a
regression; the fix needs the nibble-sourced query expand
(`lib_neural.compile_mem_prep_addr32`) in the vanilla memory build and is left
as follow-up scope.  The slow suite otherwise passes: 16/17 (cmp ×7, zfod,
bitwise ×5, muldiv ×3, stock-check).

**FX-8 amendment (2026-11-14) — the vanilla LI/SI gap is FIXED, and the FX-6
root-cause note is CORRECTED.**  The recorded mechanism (the mem-prep QRY_BIN
re-expand losing bit 0) was a mis-diagnosis: a per-layer tap of the LI step's
compute row shows the query and every decode/flag lane CORRECT entering the
memory CAM (`OP_VAL=9`, `OP_IS[LI]=1`, `IS_LOAD=1`, `QRY_BIN=101₂`, AX
nibble band exactly `5.0`); the mem-cam simply writes NOTHING into the cleared
AX band.  The real mechanism: the vanilla `build()` baked
`_bake_memory_cam`'s **write-ordinal exact-match extension** (active only
under `code_from_memory=True`; `T=_mem_ord_resolved(...)=6` on this arch) but
— unlike `build_sparse`, which bakes `_bake_mem_ord_probes` on the code-cam
layer right after `_bake_code_cam` — the vanilla build baked NO stage-1 probe
heads.  With `MEM_FLAG_t` never set, the `mem-ord-select` FFN leaves
`MEM_TSTAR` all-zero ("ordinal lanes silent") on a genuine LOAD, but the
ordinal BIAS lane (`q=-Bt·IS_LOAD`, `k=+Bt·IS_STORE`) is NOT silent: every
store row scores `-(T-0.5)·GT²/√hd ≈ -50` logits below the BOS sink, so the
exact-address store loses to the sink and the load returns 0 — which is also
why the LEGACY code-table build (cfm=False → `T=0`, no ordinal lanes at all)
passed the same test (A/B measured: default `ax=[5,5,35,35,5,0,0]` vs legacy
`[5,5,35,35,5,35,35]`).  Monkeypatch-baking the probes on a built VM flips the
test green in isolation (hypothesis proven before landing), and the landed fix
mirrors `build_sparse` exactly: `qwen_vanilla_vm.build()` now bakes
`_bake_mem_ord_probes` on the code-cam layer's group-1, and the store-frame
overlay writes the per-address `MEM_ORD` write-ordinal thermometer (a no-op
today — the runner's python store-log dedup keeps every ordinal 0 — but
correct-by-construction if the log ever carries duplicates uncompacted).
Gates: `test_memory_store_load_vanilla` +
`test_memory_zfod_unwritten_reads_zero_vanilla` PASS; slow suite **17/17**
(was 16/17); the V3/V4 lemmas re-run green (V3 5,474/5,474 op-rows 0
failures, V4 7/7 default + 7/7 legacy + full-recompute 2/2 — results JSON
refreshed).

**FX-8 amendment (2026-11-14) — the fits-family XOR top edge is FIXED (the
full32 battery's one failing row).**  `0xFFFFFFFE ^ 0xFFFFFFFF = 1` decoded 0:
NOT the XOR cell (the per-layer tap shows the raw residual's AX nibble0
EXACTLY `+0.999984` at the final layer — the per-bit §593 arithmetic is
exact), and NOT the 16-value carry-band class (IMM-B, a different family).
The mechanism is the final-RMSNorm recompose envelope: the unconditional
log-sink divide leaves `QF = −2.13e13` (NEGATIVE on this operand class) in
the residual, inflating the RMS ~2.4× past the K=1e13 anchor; the minimum-
granularity nibble write (nibble0 = 1.0) attenuates to 0.420 < the
`argmax_n(2nx−n²)` snap boundary 0.5 → decodes 0.  The `C4_FULL32_DIVSCRUB`
escape was built for exactly this class but was silently DEAD: its SET-clear
read `silu(S·lane)`, which is exactly −0.0 for NEGATIVE lanes (the escape was
authored against the lean-era POSITIVE `QF ~ +4.5e11`).  Fix (compute-path
only, off the neural golden — `c4_min/nibble_logsink_blocks.py` +
`c4_min/qwen_full_vm.py`, no `neural_vm/` contact): the scrub is now
SIGN-AGNOSTIC (two units per lane: `up=+S·lane, down=−lane·g/SILU_S` cancels a
positive lane, `up=−S·lane, down=+|lane|·g/SILU_S` cancels a negative one;
`S == SILU_S` exactly) and DEFAULT ON (escape `C4_FULL32_DIVSCRUB=0`).
Gates: `_full32_battery` ALL ops L-inf=0 (XOR 1660/1660 incl the exact edge,
nibble0 = +1.000); `_e2e_battery_916` 42/42 programs, 246/246 steps, wide
10/10 + random 400/400, ALL BYTE-EXACT.

---

## Family (a) — the fits-0.5B (#923) token-pipeline COMPACT DIVIDE

**Subject.** `c4_min/_token_pipeline_divmod.py::build_compact_whole_value_divmod_blocks`
on `TPLayout(896)` (D = 296 used dims, 83 fp64 SwiGLU blocks, ≤ 66 hidden units each)
— the block list `_token_pipeline_whole_isa.run_program_pipelined` runs for every
DIV/MOD through `run_packed_divmod` (4 tokens of ≤ 23 blocks, every live scratch dim
carried across each token boundary by the softmax1+ALiBi `kv_gather` CAM).  Chain:
`bm1 → recip-seed (host fl(1/b)) → recip2-copy → qf → q-seed(QF−0.5) → 8-stage MSB
decompose (ext/snap/reduce) → qsc → qb (one SiLU multiply per quotient nibble) → rem
(+flags) → correct (±1) → d-seed(offset 0) → d-decompose → m-seed(offset 0) →
m-decompose → finalize(b==0)`.  Reference: `nibble_muldivmod.div32/mod32` (b = 0 →
(0, 0)).  The same emitters (`nibble_logsink_blocks`) build the single-forward fp64
log-sink model `build_sparse("full")` (the `_e2e_battery_916` subject) — covered by W2.

### The two mechanisms the lemmas turn on

* **Ramps are smooth steps, not steps.** `_step_ge_sharp` is relu-via-silu with
  `RELU_S = 200` and half-width `w = 0.02`: the unit pair computes
  `g(u) = (silu(u+4) − silu(u))/4`, `u = 200·(x − thr)`.  L6 tabulates it through the
  real emitter: centre `x = thr − 0.01`, undershoot/overshoot **∓0.063** at
  `x = thr ∓ 0.0275`, and the leak `|g|, |1−g|` falls below 1e−6 / 1e−9 / 1e−12 / 1e−15 only
  at `|x − centre| ≳ 0.086 / 0.122 / 0.158 / 0.194`.  Integers sit ≥ 0.5 from every
  threshold → the leak there is `e^{−96}`-small (measured 4.8e−41), which is why the
  INTEGER-domain decompose (L4) is clean to 1e−40 while a FRACTIONAL input near a
  threshold is not.
* **The ±1 correction multiplies a flag by b.** `REM2 = REM + b·REM_NEG − b·REM_GEB`
  and `QB = Σ_c silu(S·Q_c)·(16^c·b)/S`: any dust `ε` on a flag or on a quotient nibble
  `Q_c` becomes `ε·b` resp. `ε·16^c·b/2` (silu(x) ≈ x/2 for small x) in the remainder —
  up to 2³¹·ε.  Two independent dust sources are characterized below: a mid-transition
  q-decompose ramp (L11, the FORK class — a genuine fp64 divergence of the deployed
  B = 1 driver) and a fused/reordered flag accumulation (L12 — a fragility that the
  B = 1 GEMV path avoids and any batched execution hits).

### Lemma table — family (a)

| # | lemma (through the ACTUAL blocks) | method / domain | result |
|---|---|---|---|
| L0 | constants + silu axioms | S = 60, SILU_S = silu(60) = 60.0 exactly, RELU_S = 200; silu(x)=x ∀ x ≥ 37 (dense grid to 4096); silu(S·n)=S·n ∀ n ≤ 2²⁴; silu(0)=0; silu(−z) = −0.0 ∀ z ≥ 745 | **PASS**, 16.8M checks |
| L6 | ramp + snap primitives tabulated | real `_step_ge_sharp` / `_step_ge` / `compile_snap_nibbles` emitters on 1e−4 grids | **PASS** — sharp ramp centre thr−0.01, min/max −0.0632/+1.0632; clean (1e−12) only ≥0.168 below / ≥0.148 above thr; snap dirty set t ∈ [0.332, 0.648] (1e−12) / [0.368, 0.612] (1e−9); 3-pass snap dirty set = one 1e−4 grid point (t = 0.4898) |
| L1 | place-value recombine `Σ 16^c·n_c` (and `S·16^c`) on the actual weight rows: qf.up, rem.gate (a-form), qsc.gate (Q-form), correct.up (b-form), qb.gate[c=0..7] (16^c·b) | **ALL 2³² nibble tuples × 12 forms** (standalone run, `results/proof_fits05b_L1_full.json`, 51,539,607,552 checks; the main run's 2²⁶ + top-2²⁰ slice: 817.9M); qb gates c=6,7 conditional on 16^c·b < 2⁵³ (always true when Q_c ≠ 0, by L7's range) | **PASS — 0 inexact tuples in 12 × 2³²** (every term and partial sum is an integer < 2⁵³, so exact regardless of GEMM order) |
| L2 | BZ = [b == 0] (ls-bm1) + finalize gating | structure (equal AX coefficients → BZ depends on b only via Σ b_c ∈ [0,120]) + all 121 sum classes + all 2¹⁶ low halves + all 2¹⁶ high halves + 2²⁰ random; b = 0 → (0,0) for 64 a | **PASS**, 1.18M checks, BZ dust exactly 0.0 |
| L3 | QF = a·fl(1/b) via recip2-copy + qf | all a < 2¹² × 25 named b + 2¹⁸ random pairs; exact-rational (Fraction) subsample | **PASS**: max \|QF − a/b\| = 1.16e−10 (rel 5.4e−16); RECIP2 within 1 ulp of fl(1/b) (the `_ident` copy `silu(60)·r·fl(1/60)`); Fraction subsample max 8.9e−14 |
| L4 | MSB decompose on the INTEGER domain (the d/m result decomposes; stage-separable: stage c's input is the residue mod 16^(c+1)) | stages 5..0: **ALL 16^(c+1) residues**; stages 7, 6 (2³² / 2²⁸ residues): the **(n, binade)-class sweep** — 2²⁴ low + 2²⁴ high + ±2¹⁴ around every k·16^c + 2²² random — which is complete by the exact-arithmetic class argument (for an integer R each ramp output is a per-(k, binade) constant: `fl(200R + b_up)` exact or binade-rounded, silu = identity above 37, ×0.25 exact, Sterbenz cancellation; unsaturated ramps leak ≤ 5e−41); every stage re-swept at ±E (the measured input-error band of the previous stage); m-chain ≡ d-chain weights modulo band renaming.  (`--full` = literal ALL 2³² for stage 7 exists but costs 8–36 h on this loaded box; not run.) | **PASS**, 42.6M rows; nibble dust **4.78e−41 at every stage** (= 15·\|silu(−96)\|/4: the snap thresholds are bit-exact, only the far-tail silu leak remains); the ±E sweeps pass E straight through to the next stage's rem (removed by the stage-0 round), never into a nibble |
| L5 | the OFFSET-0 round-to-nearest snap: `N + e → N` | 33,296 structured N (all N < 2¹⁴, every k·16^c ± {0,1,2}, 2³²−1, …, 2¹⁴ random) × 306-point e grid in [−0.6, 0.6] (10.2M checks) | **clean for e ∈ [−0.508, +0.486]** (dust < 1e−9, every N; e = −0.510 → 5541/5648, e = +0.488 → dust 2e−3, beyond → N∓1 cleanly); analytic RMSNorm bound at K_DIV = 1e18: ε ≤ 1.2e−5 at N = 2³²; **MEASURED in the single-forward model (W2): 1 − r = 2.05e−8** (constant across rows — the ls-* layers do NOT run at the K_DIV = 1e18 the analysis assumed), each SET block scales a carried scalar by r², so QSC2 = q·(1 − 8.2e−8) (60000/7: ε = −7.0e−4; 65535/2: −2.68e−3; max on clean rows 8.7e−3) → the snap margin bounds that model's exact-quotient envelope to q ≲ 6·10⁶ (consistent with its documented ≤2¹⁶ envelope).  In the token pipeline ε = 0 exactly (no RMSNorm) |
| L7 | the one-multiply q·b unit `silu(S·Q)·P·fl(1/S)` vs `Q·P` | (a) `silu(S·Q) = S·Q` and `fl(S·Q·P) = S·(Q·P)` exactly, Q ∈ 1..15 × structured P; (b) the output is `fl(60·M·fl(1/60))` with M = Q·P the only input: **ALL M ∈ [1, 2³³)** exhausted (covers every reachable (Q, 16^c·b) pair) | **PASS — exact, 0 ulps on all 8.6·10⁹ M** (`60·fl(1/60) − 1 = 0.0` exactly) |
| L8 | the cross-token CAM carry (`kv_gather`) | direct same-address gap sweep (G = 1..1500, 9 value pairs) + the REAL driver instrumented (every gather vs the latest same-address store) | **PASS**: 406 real runs / 36,946 gathers, **0 non-bitwise**, min same-address gap 678; direct: bitwise for a nonzero new value from G ≥ 60, for an exact-zero new value only from G ≥ 770 (caveat G-C) |
| L9 | driver equivalence: projected batched == real scalar (B = 1) driver | 265 pairs (random + named, 2 in FORK), gated on non-fork pairs; full-width B > 1 GEMM recorded | **PASS: scalar == projected on 265/265 (q, r)**; the full-width B = 265 forward disagrees on **247/265** (REM2 dust up to 1346 — the L12 fragility), QF bitwise-identical on all |
| L12 | ±1 flag formation `[rem ≥ 0]`, `[rem ≥ b]`: round-after-multiply exactness | analytic: `fl(0.02) = 0.02(1+d)`, **\|d\| = 2^−55.4 < 2^−54** (exact Fraction) ⇒ `fl((200·rem+150)·w) = 4rem+3`, `fl((200·rem+100)·w) = 4rem+2` for every \|rem\| < 2³³; sweep 2²⁴ low + 2²² below 2³² + 2²² below 2³³ + 2²⁴ random, both signs (83.9M) + the B > 1 GEMM fragility witness (57 random pairs, b ≥ 2²⁸) | **PASS** (0 inexact); fragility witnessed: full-width B = 57 → flag dust 3.2e−7, \|REM2 − r\| up to 1316, **56/57 wrong**; projected / B = 1: flag dust 0.0, \|REM2 − r\| ≤ 7.6e−6, 0 wrong |
| L10 | the composed 83-block divide vs the ISA reference | **ALL a, b < 2¹⁰** (1,048,576 pairs incl. b = 0) + 1,321 boundary classes + **2¹⁹ = 524,288 random full-32-bit pairs**; scalar-driver cross-check on 384 random + every failing pair | **FAIL (verbatim): 4 / 524,288 random pairs wrong — all 4 inside FORK (196 random pairs fall in the characterized class, 4 of them fail, 0 failures outside it)**; structured 0 / 1,048,576; boundary 0 / 1,321; scalar == projected 388/388; dust on passing pairs: \|QB − q₀b\| ≤ 1.5e−9, \|QSC2 − q\| ≤ 3.0e−12, \|REM2 − r\| ≤ 1.5e−9, QSC ∈ {q, q+1} always |
| L11 | the FORK window | frac(a/b) grid (step 1e−4 over [0.9, 1)) × b ∈ {7, 100, 1900, 10⁶} × floor classes N ∈ {15, 255, 4095, 14, 16, 3}; c=0 three-snap fine grid (step 1e−6) | **PASS as a map**: controls N ∈ {14, 16, 3} never fail; N = 15/255/4095 fail on f ∈ [0.98895, 0.99053] / [0.98895, 0.99105] / [0.98842, 0.99105] at b = 1900, [0.9882, 0.9915] / [0.9879, 0.9918] / [0.9877, 0.9920] at b = 10⁶, exactly f = 0.99 at b = 100, never at b = 7 (no k/7 lands in the window); c=0 window: 1 hit at f = 0.989828 (b = 10⁶) |
| W | witnesses through the REAL `run_packed_divmod` (+ the schoolbook+refine fallback) | 13 cases | **9 of 13 diverge** (compact); schoolbook+refine exact on 8 of those 9, wrong on `4095989500/10⁶` |
| W2 | the single-forward fp64 log-sink model `build_sparse("full")` (real sink reciprocal + Newton + RMSNorm) | 7 named in-range controls + 278 in-range fork candidates (a ≤ 50000, b ∈ {777, 1024, 1234, 1500, 1900, 1990, 1999, 2000}); QSC2/REM2/QSC/QB/Q/flags/QF tapped after `ls-correct` | **36 of 285 diverge, all inside FORK**, controls exact; measured 1 − r = 2.05e−8 (see L5) |

### Theorem (family (a)), stated honestly

**Clean domain.** For every operand pair `(a, b) ∈ [0, 2³²) × [1, 2³²)` whose
quotient estimate `QF = a·fl(1/b)` has `(N, f) = (⌊QF⌋, frac QF)` OUTSIDE the fork
class

  FORK = { low nibble of N is 0xF ∧ f ∈ (0.98, 1) } ∪ { |f − 0.9898| < 2e−4 }

the compact divide is decode-exact: `(q, r) = (a // b, a % b)` with every nibble an
integer plus |dust| ≤ 1e−12, under the B = 1 (GEMV, round-after-multiply) execution the
deployed driver uses.  Proof by composition: L3 bounds |QF − a/b| ≤ 9.1e−13 (so the
q-decompose sees `N + f − 0.5` with every ramp ≥ 0.48 from its centre outside FORK),
L6+L4 give integer nibbles `Q_c` with dust ≤ 5e−41, L1+L7 give `QB = q₀·b` exactly
(q₀ ∈ {q, q+1}; measured |QB − q₀b| ≤ 1.5e−9 on the battery — the only dust is the
~1e−13 snap residue on a nonzero nibble times 16^c·b), L12 gives exact 0/1 flags, hence
`QSC2 = q`, `REM2 = r` up to ≤ 3e−12 / 1.5e−9, and L5 (offset-0 snap, margin ≥ 0.486) + L4
give the result nibbles; L8 makes every token-boundary carry the identity; L10/L11
confirm on 1,049,897 structured + 524,288 random pairs with **zero failures outside FORK**
(scalar B = 1 driver == the batched proxy on all 653 cross-checked pairs).
Also: `b = 0 → (0, 0)` (L2).

**Fork class — the compact divide IS NOT byte-exact on it (verbatim).**  Inside FORK
a q-decompose ramp is mid-transition; after the single snap pass (c ≥ 1) the quotient
nibble is fractional or leaky, and `ls-qb` amplifies the leak by `16^c·b/2`.  Observed
error kinds: `q` off by +1 with `r` garbage, or `q` right with `r` off by +1 … +10⁶.
Window map (L11): for ⌊QF⌋ ≡ 15 mod 16 the failing f-interval is [0.98895, 0.99053] at
b = 1900 and [0.9882, 0.9915] at b = 10⁶ (wider for more F nibbles: [0.9877, 0.9920] for
N = 4095 at b = 10⁶; the lower edge moves down with b because the leak tolerance is
~1/(8b)); exactly f = 0.99 at b = 100; never at b = 7 (no k/7 falls inside); plus the
c = 0 three-snap window at f ≈ 0.98983 of width ~1e−6…1e−5 for ANY N.  **Probability
for uniform random 32-bit operands: observed 4 / 524,288 = 7.6e−6 (95% CI ≈ [2e−6,
2e−5])**; structurally ≈ P(⌊a/b⌋ ≡ 15 mod 16) · width ≈ 0.0065 · 0.003 ≈ 2e−5 plus the
c = 0 window (⌊a/b⌋ for uniform a, b is 0 half the time, so the naive 1/16 over-counts
by ~10×; the JSON's `predicted_random_pair_fail_prob_from_N15_windows = 1.0e−4` is that
naive figure).  At ~1e−5 per pair the shipped 2000/2000 and 400/400 random batteries had
an expected hit count of ~0.02–0.04: they were **statistically blind to the class**, not
unlucky.  Minimal witnesses (W): `1598984 / 100000 → (16, 47222)` want `(15, 98984)`; in
the single-forward battery's own envelope `30381 / 1900 → DIV 16, MOD 528` want
`(15, 1881)`; the c = 0 three-snap window `3989828 / 10⁶ → (3, 985642)` want
`(3, 989828)`; random-battery hits e.g. `2164316350 / 33822517 → (63, 28006535)` want
`(63, 33497779)` and the c = 0-class `3102136964 / 3134018729 → (0, 3102136965)` want
`(0, 3102136964)`.  The schoolbook+refine fallback (`C4_DIVMOD_SCHOOLBOOK=1`) is exact
on 8 of the 9 diverging witnesses — it fails the three-F-nibble case
`4095989500 / 10⁶ → (3638, 457989500)` want `(4095, 989500)`.  W2: the single-forward
fp64 model (`_e2e_battery_916`) carries the same class: **36 of 285 in-range cases
diverge (all inside FORK; every named control exact)**, e.g. `MOD 31979/2000 → 36` want
1979, `DIV 23984/1500 → 16` want 15.

**Fragility (L12, not reachable by the deployed B = 1 driver).**  The flags are formed by
cancelling two `≈ 200·rem`-scale relu terms.  With a separate rounded multiply each term
is EXACTLY `4·rem + 3` / `4·rem + 2` (proven for every |rem| < 2³³), so the flag is exact.
A fused/reordered accumulation (torch fp64 GEMM at B > 1 on the 296-wide residual)
keeps the product's low bits: measured `REM_NEG = 2.9e−8` instead of 0 on a non-fork pair,
and `ls-correct` adds `b·REM_NEG = 14.2` to the remainder (**56 of 57 random large-b pairs
wrong under the B = 57 full-width forward, flag dust up to 3.2e−7, |REM2 − r| up to 1316;
0 wrong under B = 1 / projected**, flag dust exactly 0.0; L9: 247/265 disagreements).  Any
batched, fused or GPU execution of these blocks inherits this (cf. W-F's CUDA
pow-ladder finding); the whole-ISA token pipeline runs B = 1 and is safe only for that
reason.

### Residual gaps (family (a))

* **G-A — the fork class is a real divergence**, ≈ 1e−5 per uniform random pair
  (observed 7.6e−6), reachable with ≥ 16-bit operands (8-bit IMM programs cannot reach it:
  `k/b` must land in a ~3e−3 window, impossible for b ≤ 17).  Fix candidates (NOT applied — analysis
  only): 3 snap passes on every q-decompose stage (shrinks the c ≥ 1 window to the c = 0
  width ~1e−5), or a wider `_SHARP_W`, or reading `QB` from the ±1-corrected integer
  rather than the raw nibbles.  The schoolbook+refine escape hatch is exact on the
  single-F-nibble witnesses but not on the three-F-nibble one.
* **G-B — order fragility of the ±1 flags** (L12): exact only under round-after-multiply.
* **G-C — the CAM carry of an exact zero**: a dim re-stored as 0.0 after a nonzero value
  gathers as ≤ e^{−G}·v_old (G ≥ 678 measured ≥ the 60 needed for nonzero values but
  < the ~770 needed for an exact 0.0 to underflow) — decode-irrelevant (every consumer
  is a ramp/silu with |leak| < 1e−40 at that scale); 0 of 36,946 real gathers were
  affected.
* **G-D — the single-forward model's RMSNorm residue is 1 − r = 2.05e−8, not the 2e−15
  the K_DIV = 1e18 analysis predicts** (measured on the `ONE` lane after the norm feeding
  `ls-d-seed`, identical on every tapped row; the W2 attribution columns show the Q-nibble
  dust ≤ 1e−13 and the flags ≤ 1e−11 — the ε is entirely the r² per SET block: QSC = q·r²,
  QSC2 = q·r⁴, read as q·r⁵ → 60000/7: −7.0e−4, 65535/2: −2.68e−3, max 8.7e−3 on the
  clean rows).  It is inside the offset-0 snap margin [−0.508, 0.486] only for
  q ≲ 6·10⁶ — the quantitative reason that model's byte-exact envelope is the documented
  ≤2¹⁶ one.  The token pipeline has no RMSNorm: ε = 0 there (L4: 5e−41).
* **G-E — scope**: fp64 CPU torch; the whole-ISA program driver (`run_program_pipelined`)
  reads `(q, r)` as Python ints from the divide pipeline, so these lemmas are exactly
  what the program-level battery inherits; the base-ISA token pipeline (`_token_pipeline_base`)
  is not re-proven here (its 42/42 program battery stands as battery-only).

---

## Family (b) — the VANILLA discrete-token-registers variant on stock Qwen2

**Inventory (V0).** `c4_min/qwen_vanilla_vm.py::build(code_size=12, SUBSET_BASE)` builds a
stock `transformers.Qwen2ForCausalLM` (isinstance True; `Qwen2Attention` / `Qwen2MLP`
modules; 14 q / 2 kv heads, head_dim 64, silu, RMSNorm 1e−6, RoPE θ = 1e6): **18 layers,
hidden 896, intermediate 1660**, vocab 267, real `embed_tokens` + `lm_head`; Linear weight
density 9.9e−5 (11,238 nnz / 113,347,584).  Registers PC/AX/SP/BP/STACK0 are W = 5
discrete nibble tokens each (frame = 31 tokens incl. 5 markers + STEP_END).  **The one
assist**: a program- and step-invariant positional template (6 SLOT_ADDR bits +
IS_NIB_TOK + IS_STEP_END) added to every row's embedding, plus the program supplied as
data (CODE bands / code KV frames).  Two execution paths exist: (i) the **spec-decode
verify** `vanilla_specverify.verify_ops_batched` — `[BOS] + one code KV frame per
instruction + the input register frame`, fetch@PC query on the STEP_END row, FL = 31
incremental KV-cache emits, decode PC/AX/SP/BP (the Sept-8 bug-fix path, byte-exact 36
CLI ops in the docs); (ii) the **autoregressive loop** `run_program_vanilla` — a WINDOWED
loop whose per-step window is `[BOS] + the previously emitted frame` with the program as
a CODE_OP/CODE_IMM overlay on every row (the June "standard AR loop" of the memory note).
Artifacts present (all 11 checked): `qwen_vanilla_vm.py`, `vanilla_specverify.py`,
`vanilla_verify_cli.py`, `vanilla_verify_doom.py`, `_vanilla_sparse_gate.py` (+ its
result JSON), `test_qwen_vanilla_vm.py`, and the four `docs/VANILLA_*.md` reports.

### Lemma table — family (b)

| # | lemma | method / domain | result |
|---|---|---|---|
| V0 | stock-ness + geometry + assist | static | **PASS** (isinstance, stock modules, 18 L / 896 / 1660, density 9.9e−5) |
| V1 | frame codec `seed_frame_ids → _decode_frame` | **ALL 2²⁰ values × 5 register slots** + 4096 random full frames | **PASS**, 5,246,976 round trips exact |
| V2 | embed/lm_head nibble consistency | 16 nibble ids: `embed[n, CUR_NIB] = n`, high nibble 0; lm_head populated | **PASS** |
| V3 | per-op single-step transitions through the GENUINE `Qwen2ForCausalLM` forward (path i) vs an independent one-step oracle (validated against `draft_trace` on the CLI programs: 36/36 transitions agree) | ADD, SUB: 16×16 low + 16×16 high corners + 6 diagonals over all 256 x (**1,963 rows each**); IMM, LEA: **ALL 256 immediates**; PSH: all 256 AX × 2 depths (512); BZ, BNZ: all 256 AX; JMP: 11 targets covering 0..11; HALT | **PASS — 5,474 / 5,474 op-rows exact on PC/AX/SP/BP** (ADD 1963, SUB 1963, IMM 256, LEA 256, PSH 512, BZ 256, BNZ 256, JMP+HALT 12); STACK0 also exact on PSH 512/512, IMM/LEA/BZ/BNZ/JMP all; ADD/SUB 18/1963 (pass-through, see below); wall 2.0 h on this CPU |
| V4 | the AR loop `run_program_vanilla` | 7 demos × {default build, legacy code-table build (runtime-injected `code_from_memory=False`, 19 layers)} + 2 full-recompute | **7 / 7 exact on BOTH builds** (KV-cache path; default build fixed in wave FX-6 — the AR window now carries one CODE KV frame per instruction + the fetch@PC query on the STEP_END compute row, the same geometry as `verify_ops_batched`), full-recompute 2 / 2 exact — PASS |

### What is proven, what is not (family (b))

* **Per-op exactness on stated structured domains (V3)** — through the real stock
  forward, gated on the shipped criterion (PC/AX/SP/BP integer-decode-exact).  NOT a
  full 65,536-pair exhaustion for ADD/SUB (1,963 of 65,536 each; 0.5–1.8 s per verified
  op-row on this loaded CPU); IMM/LEA/PSH/BZ/BNZ/JMP ARE exhausted over their 8-bit
  operand domains.  The emitted **STACK0 after a pop (ADD/SUB) is a PASS-THROUGH of the
  input STACK0** (probed: `{AX:3, STACK0:5} → ADD → {AX:8, STACK0:5}`), not the oracle's
  popped `mem[SP]` (18 of 1,963 agree — exactly the rows whose operand was 0):
  SUBSET_BASE has no operand-stack memory, so STACK0 is meaningful only right after a
  PSH (PSH: 512 / 512 agree) — nested stack depth > 1 is outside the demonstrated domain
  (the shipped gate excludes STACK0 for this reason, and the demos only ever pop what
  the immediately preceding PSH pushed).
* **The AR-loop path is FIXED on the current default build (V4; FX-6, 2026-11-13).**
  The W-FITS gap is closed: `run_program_vanilla`'s window is now
  `[BOS] + [store frames] + [one CODE KV frame per instruction] + [prior emitted frame]`
  with the fetch@PC query (`IS_FETCH` + `CODE_QRY_BIN = bits(PC)`, PC read off the prior
  frame's emitted PC tokens) on the STEP_END compute row — the SAME frame geometry the
  spec-decode verify path proved per-op.  **All 7 demos are byte-exact on the default
  build AND the legacy code-table config** (KV-cache and full-recompute paths);
  `test_qwen_vanilla_vm.py` passes on the current tree.  (Pre-FX-6 the default build
  decoded AX = 0 on every step: the window had no code frames and a 1-slot CODE_OP
  overlay — recorded verbatim in the W-FITS results JSON.)
* **The vanilla MEMORY subset is FIXED too (FX-8, 2026-11-14).**
  `test_memory_store_load_vanilla` (the LI/SI store-load round trip) now passes
  on the default build — the slow suite is 17/17 — and the root cause is the
  missing mem-ordinal probe bake, NOT the FX-6 note's QRY re-expand story (see
  the FX-8 amendment above for the corrected mechanism + the A/B).
* **Loop ≡ iterated step (structural).**  Because the window is exactly
  `[BOS] + [code frames] + prior frame`, the AR loop is the per-step function iterated —
  no multi-frame history, no recency selection.  Since FX-6 the per-op evidence (V3) and
  the loop evidence (V4) live on the SAME default build and fetch wiring, so the
  composition loop-≡-iterated-V3-step holds on one build for the stated domains.
* **Demo-only by nature beyond that**: the multi-step byte-exactness is the 7 demos
  (≤ 10 steps); there is no position-horizon or long-program argument (RoPE/ALiBi
  coherence is not exercised: the window is 32 tokens).

---

## FX-5 POSTSCRIPT (2026-11-13) — both W-FITS findings FIXED and re-proven

The two gaps above are closed by wave FX-5 (commits `a21c9082` + `13a2cecf`;
compute-path only — `C4_LOGSINK_DIV` is DEFAULT OFF and `_token_pipeline_divmod`
is off every build path, so no golden build reaches the changed code — verified:
zero `neural_vm` → `c4_min` code imports, `qwen_full_vm._div_logsink()` is False
under the bare env, and the pre/post-fix `_e2e_battery_916` out-of-range section
is identical).

* **G-A (the FORK class) — FIXED** by `DECOMPOSE_SNAP_PASSES = 6` snap passes at
  EVERY stage of the fractional-input decomposes (`ls-q`/`ls-r`) in both builders;
  the integer-domain offset-0 result decomposes keep one pass.  Mechanism
  confirmed by block trace (e.g. `30381/1900`: `ls-q-ext1` emits `Q_1 = 0.5`
  exactly at the ramp centre, the single snap pass leaves `0.982014`, `QSC =
  15.712`, flags `(0,0)` → no correction).  The snap map is repelling at
  `t* ≈ 0.4898`, so convergence is geometric in the PASS COUNT; the surviving
  frac(QF) window was measured on the real chain over the **exhaustive k/b pair
  grid** (the finest grid any 32-bit pair can land on): 1.6e−3…4.5e−3 (1 pass,
  pre-fix) → 1.29e−6 (3) → 1.86e−8 (4) → 3.19e−10 (5 — still 2 failing k-points
  at `b = 3134018729`, right at the 1/b grid quantum) → **0 hits at every tested
  (b, N) at 6** (window ~5e−12, ≈ 46× below the finest reachable grid quantum
  1/b = 2.3e−10 at b → 2³²).  Worst witness `3989828/10⁶` converges at pass 4.
* **G-B (the ±1 flag order fragility) — FIXED** by a dedicated dyadic flag ramp
  (`_step_ge_flag`): integer biases `{132, 100}` (bias step 200·0.16 = 32 exact)
  and down weights exactly ±2⁻⁵, so every product and partial sum is exact —
  the flag is bit-exact 0/1 under ANY GEMM accumulation order.  Pre-fix dust
  source confirmed exactly: `15398477791 · 2.08e−17 = 3.205e−7` (the fl(0.02)
  low bits kept by fused accumulation).  B=57 (the L12 methodology): flag dust
  **0.0** both paths, flags bitwise-equal to B=1, **0/57 wrong** (was 56/57);
  0/256 wrong at B=256.

**Post-fix proof (`analysis/interp_fits/results/proof_fits05b.json`, ALL PASS):**
L1–L12 all PASS (9.8e9 checks); **L10: 1,048,576 structured + 1,321 boundary +
524,288 random → 0 failures** (the 196 random pairs inside the old FORK class all
pass; scalar crosscheck 384/388 equal); dust on passing pairs \|REM2−r\| ≤ 3.5e−11
(was 1.5e−9); **L11 residual-window gate: 0 failures** on the exhaustive k-grids
at the worst-case b per mid class (N=15 @ b≈2²⁸, N=0 @ b≈2³², N=4095 @ 10⁶;
~980k pairs); **W: 0/13 divergent** (was 9/13); **W2: 0/285 divergent** (was
36/285).  Batteries: `_e2e_battery_916` 42/42 + 246/246 + 10/10 wide + 400/400
random (out-of-range section identical to the pre-fix baseline); whole-ISA token
pipeline 42/42 + 31/31 + **16/16 full-32-bit + 400/400 random**, fit intact
(per-token d_model 474 ≤ 896, FFN-hidden 1052 ≤ 4864, ≤ 24 layers/token); the
standalone compact divmod 46/46 named + 2000/2000 random through the REAL
`run_packed_divmod`; the `C4_DIVMOD_SCHOOLBOOK=1` escape hatch byte-exact
including the three-F-nibble witness `4095989500/10⁶` (wrong under schoolbook
pre-fix).

**Cost (the nnz/block delta):** compact divmod 83 → **121 blocks** (4 → 6
tokens/DIV @cap23), 7,115 → **12,093 nnz** (+4,978, +70%; 3006 units); the
schoolbook escape hatch 126 → 202 blocks / 50,393 → 60,349 nnz; the
single-forward `build_sparse("full")` 113 → 178 physical layers (125 inline
divmod).  Still 4.2× leaner than the schoolbook divide it replaced.

## Per-family verdict (short form)

| family | ∀-exact on | NOT exact / unproven | witnesses |
|---|---|---|---|
| (a) fits-0.5B compact divide | all `(a,b)` outside FORK (compositional: 12 forms × ALL 2³² tuples, decompose stages 5..0 ALL residues + (n, binade)-class sweeps for 7, 6, qb unit ALL M < 2³³, flags analytic ∀ \|rem\| < 2³³, 1.05M structured + 524k random, 0 failures outside FORK), b = 0 | **FORK** (≈ 1e−5 per random pair, observed 7.6e−6): real divergence in both the token pipeline and the single-forward model; L12 order fragility for any B > 1 execution; single-forward ε = 8e−8·q bounds its envelope to q ≲ 6·10⁶ | 9 of 13 (W), 36 of 285 (W2), 4 of 524,288 (L10) verbatim |
| (b) vanilla Qwen2 base ISA | codec ALL 2²⁰×5; IMM/LEA/PSH/BZ/BNZ/JMP full 8-bit domains; ADD/SUB 1,963 structured rows each (5,474/5,474 op-rows exact through the genuine forward); AR loop 7/7 demos on BOTH configs (default build fixed FX-6; +2 full-recompute) | ADD/SUB full 65,536 not exhausted; STACK0-after-pop is pass-through (unmodelled); demo-only multi-step (≤ 10 steps, no position-horizon argument) | (pre-FX-6 default-build 0/7 recorded verbatim in the W-FITS results JSON) |

## Reproduce

```bash
cd c4_release
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONHASHSEED=0 \
  python analysis/interp_fits/proof_fits05b.py --json analysis/interp_fits/results/proof_fits05b.json      # ~1 h
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONHASHSEED=0 \
  python analysis/interp_fits/proof_fits05b.py --only L4 --full --no-single-forward --json ...        # stage 7 literal ALL 2^32 (8-36 h here; not run)
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONHASHSEED=0 C4_HIER_BYTESPLIT=1 \
  python analysis/interp_fits/proof_vanilla.py --json analysis/interp_fits/results/proof_vanilla.json        # ~80 min
# --quick on either script = smoke (~3 / ~9 min)
```
Failures are reported verbatim and make the run exit non-zero; nothing is weakened to pass.
The W / W2 witness tables are kept as executable regression evidence.
