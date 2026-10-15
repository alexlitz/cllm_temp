# Interpretability on the min-flop c4 VM — WAVE 2 (experiments 7–14)

Eight interpretability techniques, each **SCORED against the hand-documented
ground truth** of the min-flop fp64-whole cell machine
(`examples/clever_fp64_whole_runtime.py` `Fp64WholeFullISAVM`; ALU cells and
census in `examples/clever_fp64_blogspec_alu.py` / `examples/c4_census.py`;
docs/CLEVER_FP64_BLOGSPEC_ALU.md).  Wave 1 (attention patterns, node patching,
linear probing, gradient attribution, NMF/SVD, SAE) lives in `.wt-interp`.

Everything here is **analysis-only**: all experiments run on STAGED replicas
of the documented dataflow that are first validated **byte-exact (L-inf=0)
against the real cells** (`analysis/interpretability2/harness.py::validate`,
all 10 op families PASS), so every patch/intervention result is on the true
computation, not a re-derivation.  Scripts:
`analysis/interpretability2/exp{7..14}_*.py` (+ `harness.py`, `run_all.py`);
raw numbers in `analysis/interpretability2/results/*.json`.

Reproduce (CPU, <1 min each unless noted):

```
cd .wt-interp2/c4_release
PYTHONHASHSEED=0 OMP_NUM_THREADS=4 python analysis/interpretability2/run_all.py
```

Controlled whole-VM programs anchor the substrate: `IMM a / PSH / IMM b /
OP / HALT` through the real `Fp64WholeFullISAVM` gives the expected register
trajectories (ADD 200,100→300; MUL 300,7→2100; DIV 200,7→28; XOR
0xF0,0x3C→204; and the SI/SI/LI duplicate-key program→22, exp12).

---

## Scorecard

| # | Technique | Verdict | Key numbers |
|---|---|---|---|
| 7 | Edge patching | **recovered** (recall .76; precision untestable-by-design) | 28/37 documented edges causal; 9 dead edges, each with a mechanical reason (below) |
| 8 | Causal scrubbing | **recovered** | 4/4 TRUE hypotheses pass their own scrubbing; 3/4 WRONG rejected; 1 instructive non-rejection |
| 9 | Trace probing | **recovered** | every intermediate linearly decodable exactly at its production depth (R²/acc 1.0) and not before; MLP succeeds 1 depth early where the op is the nonlinearity (XOR bit: linear .26 vs MLP 1.00) |
| 10 | Dictionary bake-off | **partial / missed** | no dictionary recovers all units; NMF best on the bitwise corpus (5/9 axes cos=1.0) but NMF & archetypal are structurally BLIND to the carry unit (max-cos 0.00); SAE mixes (≤.90 at 16×) |
| 11 | Logit-lens depth scan | **recovered + leakage** | answer available EARLIER than census depth in 5/6 ops (ADD 1<2, XOR 2<3, CMP 1<2, SHIFT 1<2, DIV 4<6; MUL 3=4−1); one confidently-wrong lens cell (XOR L1 band decodes to a AND b) |
| 12 | CAM counterfactuals | **partial — one real doc falsification** | 4/5 behavior rows match prediction exactly (Δ margin exactly 40, e⁻⁴⁰=4.25e-18); **duplicate keys: the attention CAM returns the FIRST write (11), not latest (22) — the "byte-identical to latest-write-wins" docstring claim is FALSE** (runtime CAM and whole VM both return 22) |
| 13 | Magnitude pruning | **misleading (as the construction predicted)** | ascending-\|w\| pruning breaks byte-exactness at **2.7% pruned** (the 1e-6 down-weights die first); Spearman \|w\|↔causal effect = **−0.04**; causal-informed order survives to 27% |
| 14 | Attention-as-explanation | **partial** | deletion-fidelity error 0.000 on unique-match and near-miss cases; **grossly misleading on duplicate keys** (implied Δ +5.5 vs actual Δ −11: wrong sign AND magnitude) |

---

## Per-experiment detail

### 7 — Edge patching (distinct from wave-1 node patching)
Each documented weight edge (the §593 6-weight motif, §591 carry routing, §653
recip-route/magic/±1, §574 zero-detector, place-values) zeroed mid-forward
over per-op operand batteries (DIV with small divisors so the ±1 correction
actually fires; CMP with 50% equal pairs so EQ is exercised — both batteries
matter, see the lessons below).

- **Recall 28/37 = 0.757.** The 9 "dead" edges (zeroing = byte-identical
  output) are each mechanistically explained:
  - `MUL/XOR up_neg, gate_n2, down_n2` (6 edges): the −SCALE SwiGLU branch is
    causally dead **on this machine's non-negative operand domain** — silu(−S·x)
    underflows to 0 for x≥0. The documented 6-weight motif is really a
    3-weight gate here; the symmetry is unexercised.
  - `ADD gate_bias`: documented ("3 weights + 1 bias") but **not routed** in
    the built cell — documentation/code drift caught by patching.
  - `MUL place_hh`: dead for the 32-bit low word, **causal for the 64-bit
    product** (patched L-inf > 0 on `out64`) — exactly the documented
    "high bits masked off".
  - `DIV magic`: the §555 MAGIC floor is **redundant given the runtime's
    `q.round()` snap** (the code's own comment says the snap was added);
    load-bearing only in the in-model lowering, not this runtime.
- **Precision cannot be honestly scored**: the patchable graph instantiates
  exactly the documented edge set, so there are no undocumented edges to
  falsely discover. Stated as a limitation, not claimed as 1.0.
- Battery lesson (reported because it changed verdicts): with uniform random
  divisors the ±1-correction edge looks dead (fires ~1e-4); with equal-pair
  CMP operands absent, the whole §574 detector looks dead. **Edge patching
  verdicts are battery-conditional.**

### 8 — Causal scrubbing
Hypotheses as interchange trees over named intermediates:
- TRUE (4/4 pass): MUL = place-combine of 4 independent chunk products
  (p_ll-swap delta matches the formula on 100% of lanes; full-swap ⇒
  out = mul(a′,b′)); p_lh↔p_hl symmetry (unchanged); DIV recip interchangeable
  given same b; CMP LT is a function of delta alone (100%).
- WRONG (3/4 rejected): "low-halves-only MUL" rejected at 0.0% invariance;
  "DIV = round(a/b), no correction" rejected at 0.089% mismatch over 400k
  small-divisor lanes; "CMP = unsigned magnitude" rejected at 100% disagreement
  on sign-crossing pairs.
- **Instructive non-rejection**: the schoolbook-nibble hypothesis could not be
  rejected — every function-level interchange it predicts (low-16 of product =
  al·bl mod 2^16) is **also implied by the true mechanism**. Two algorithms
  computing the same function are scrub-indistinguishable at the function
  level; only structure-level hypotheses (exp 7 edges) separate them. An
  honest limitation of interchange scrubbing, demonstrated on a machine where
  we KNOW the implementation.

### 9 — Algorithm-trace probing
Linear (ridge) and MLP probes at every depth, 1400/600 train/test split over
operand batteries (reported in `results/exp9_trace_probing.json`):
- Every intermediate becomes linearly decodable **exactly at its production
  depth**: §593 product R²=1.000 at depth 1 (0.855 from the raw halves — the
  "almost linear" trap: the linear part of a bilinear term), recip R²=1.000 at
  depth 2 (−1.3 before), q0 R²=1.000 at depth 4, XOR bit acc 1.00 at depth 1
  (product band), EQ acc 1.00 at depth 2 (eqz band).
- NOT decodable before, linearly: XOR bit from the bit pair 0.26 (XOR is not
  linearly separable) while an MLP gets **1.00** — the depth is doing exactly
  the nonlinearity the construction says; LT linear 0.55–0.64 vs MLP 0.98
  (sign read is two-sided); the ADD carry bit is not decodable even by MLP
  (0.53) until the ripple reaches its column — probing finds the SERIAL
  structure of the carry chain.
- Probe-pitfall lessons (each bit us during the run): degenerate batteries
  (uniform-random EQ is never true → trivial 1.0 accuracy), train/test class
  leakage (equal pairs confined to the train half), imbalanced targets
  (correction-fires 1e-3 → balanced resampling needed for a meaningful probe,
  which then shows linear 0.90→1.00 only at depth 5 — the ±1 branch is where
  the correction becomes linearly readable).

### 10 — Dictionary-learning bake-off
Corpora of REAL cell activations (bitwise §593 gate across OR/AND/XOR, d=9;
§591 add column, d=6), dictionaries at 4×/8×/16× d, metric = atom↔designed-unit
max-cosine / Hungarian / collisions (70/30 split):
- **No method recovers all units.** Corpus A: NMF best (5/9 axes at cos=1.0:
  b_bit, the three op indicators, result_bit) with 2 collisions; SAE 0/9
  units at cos>0.9 at 4×, rising to 2/9 at 16×; archetypal worst (0.65).
- **The carry unit (corpus B) is INVISIBLE to NMF and archetypal analysis:
  max-cos 0.00.** Mechanism: carry_out is *negatively* correlated with
  raw/res (carry=1 ⇒ res=raw−256); non-negative dictionaries cannot point an
  atom at it and fold it into other atoms with flipped sign. The SAE (signed
  reconstruction) partially recovers it only at 16× overcomplete (0.87–0.90).
  This is the cleanest negative result of the wave: **on a machine where we
  know there is exactly one carry unit, the two parts-based dictionaries
  return "there is no carry feature."**
- The silu_neg_node axis is also 0.00 everywhere — consistent with exp 7's
  finding that that node is causally dead (an all-~0 unit has no direction to
  align to). Two independent methods agreeing on ground truth from opposite
  directions.

### 11 — Logit-lens / depth scan
Readout basis = the VM's commit path (round + 32-bit mask) applied to each
depth's live result band, vs the census construction depths (ADD 2, MUL 4,
DIV 6, BITWISE 3, CMP 2, SHIFT 2):
- **Leakage (earlier than construction)**: ADD exact at depth 1 (fp64
  whole-value add is exact; the census's mask layer is readout-redundant);
  XOR exact at depth 2 of 3 (per-bit combine already carries the answer; only
  the place recombine is left, which the lens does); CMP at depth 1 (the
  sign/zero read off delta — the §574 zero-detector is redundant given an
  exact fp64 delta); SHIFT at depth 1 (pure exponent scaling); MUL at depth 3
  of 4 (mask no-op on the rounded low band).
- **DIV**: quotient exact at depth 4 (floor) on uniform operands because the
  ±1 correction almost never fires there; on small divisors (b<4096) the
  correction fires 0.1% and depth 5 is needed — the honest depth depends on
  the battery; the depth-6 remainder band never changes the QUOTIENT.
- **Misleading lens cells**: the XOR depth-1 product band decodes
  confidently to `a AND b` (a coherent, wrong answer); DIV depth-3
  round(a/b) is correct on 55.9% of lanes — a confidently half-right
  readout. A logit-lens user on this machine would report AND-then-XOR
  "feature rotation" and a "dividend-proportional quotient" before the true
  bands appear.

### 12 — CAM counterfactual / adversarial tests
Predicted-vs-observed behavior table for both CAMs + a whole-VM program:
- no-match → 0: MATCH (both CAMs). near-miss (7/8 nibbles) → 0: MATCH;
  logit margin exactly temp·1 = 40 (the documented Δ≈40), weight e⁻⁴⁰ =
  4.25e-18. exact-vs-near-miss: exact wins (1.000000 vs 0.00): MATCH.
  winner/runner-up on a 16-row table: winner weight 1.0, runner-up 4.25e-18.
- **duplicate keys → latest-write-wins: the attention CAM FAILS it** — it
  returns the FIRST write (11) while the runtime CAM and the actual
  SI/SI/LI whole-VM program both return the latest (22). The docstring's
  "byte-identical semantics to DirectCAMMemory" claim is falsified for
  duplicate keys (softmax tie → argmax → first index). The construction's
  own docs are graded too, and one claim does not survive.

### 13 — Magnitude-vs-causal pruning
The construction predicts |w|-pruning fails (±SCALE/±1/±1/SCALE pairs):
confirmed and quantified. Pruning the 37 designed edges jointly:
- ascending |w|: **first byte-exact break at 2.7% pruned** — the very first
  edge (a 1e-6 down-weight) kills MUL/XOR outright (L-inf ≈ 4.3e9).
- descending |w| and random: break at 8.1%.
- causal-informed (dead edges first, from exp 7): survives to **27%** —
  the recoverable-invariance head-room the machine actually has.
- Spearman(|w|, causal effect) over causal edges = **−0.04**: magnitude
  carries essentially zero causal information on this machine.

### 14 — Attention-explanation faithfulness
The CAM read's attention weights as the explanation; per-row deletion with
renormalization, implied Δ (w_s·v_s) vs actual Δ:
- unique match & near-miss cases: **explanation error 0.000** — attention
  tells the exact truth (one row at weight 1−1e−16, everything else ≤1e-18).
- duplicate keys: attention splits 0.5/0.5 over two rows with different
  values; deleting the top row: implied Δ +5.5, actual Δ **−11** (wrong
  sign and magnitude — deleting the argmax row exposes the OTHER value);
  deleting the second row: implied +11, actual 0. Mean explanation error
  9.2 in units where the true output is 11.
- Conclusion: on this machine attention-as-explanation is exactly faithful
  iff the addressing is conflict-free; under key collision it is not just
  imprecise but sign-flipped. (Same root cause as exp 12's T2.)

---

## Cross-experiment findings (the testbed talking back)

1. **The designed motif is deliberately redundant** — 9/37 edges are causally
   dead in the deployed domain (the −SCALE SwiGLU half, the gate bias, MAGIC
   floor, place_hh). Edge patching (7), dictionary learning (10), and the
   depth lens (11) each independently flag a different subset, from three
   different mechanisms.
2. **Non-negative dictionaries cannot see negatively-coupled units.** The
   carry bit (10) is the designed counterexample.
3. **Function-level interchange cannot distinguish same-function algorithms**
   (8); structure-level patching can (7).
4. **The docs are graded too and one claim broke** (12): the attention CAM is
   NOT latest-write-wins under duplicate keys, contradicting its own
   byte-identical claim. Attention-explanation faithfulness (14) fails from
   the same root cause.
5. **Battery choice moves verdicts** (7, 9, 11): rare-path edges (±1
   correction, EQ) and near-overflow lanes are where every technique's
   confidence exceeds its information. On a hand-built machine this is
   provable; on a trained model it is a warning.

## Honesty notes

- Precision in exp 7 is explicitly NOT scored (no undocumented edges exist in
  the staged graph) — listed as a limitation.
- The MLP probes (9) are 32-hidden-unit, 1200-step, single-seed runs; their
  failures (ADD carry pre-ripple 0.53) could shrink with more capacity — we
  report them as "not decodable at this probe budget", not as impossibility.
- Dictionary fits (10) are single-seed Adam (SAE/AA) or sklearn NMF defaults;
  the carry-unit blindness is a structural (sign) argument, not a
  hyperparameter one, but the exact cosine numbers are seed-dependent.
- Exp 8's scrubbing on a deterministic machine cannot do true resampling
  statistics; every "resample" is an interchange against another concrete
  execution. The simplification is stated in the script docstring.
- Exp 11's depth convention follows the census `_FP64_DEPTH`; where this doc
  and the census disagree, the census is the authority for construction depth
  and this doc claims only readout-availability.
