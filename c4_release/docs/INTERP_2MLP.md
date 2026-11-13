# INTERP_2MLP: cross-layer transcoders on a TWO-MLP min-flop substrate

> **Proof layer (W-A2):** the four machines' complete-domain exhaustion is
> restated as named lemmas + Z3 BV/fp64 proofs in
> [`docs/INTERP_2MLP_PROOF.md`](INTERP_2MLP_PROOF.md)
> (`analysis/interp_2mlp/proof_2mlp.py`).

Wave 4 of the interpretability-on-ground-truth arc. Closes the gap wave 3 had to
skip: `docs/INTERP_TRANSCODERS.md` §1.3 could not build a cross-layer transcoder
because the d=64 substrate has ONE MLP layer (the whole-value 32-bit wrap is not
an exact fp64 SiLU step, measured there). This wave supplies a second MLP layer
that respects the same exactness constraint by construction, and scores
per-layer transcoders (TC1, TC2), a cross-layer transcoder (CLT: residual input
→ MLP2 output, spanning both MLPs) and skip variants against a registry that
records the CROSS-LAYER ground truth (which layer-1 units feed which layer-2
units).

Code: `analysis/interp_2mlp/` (CPU-only, RSS ≪ 2 GB, PYTHONHASHSEED=0,
OMP_NUM_THREADS=4). Analysis-only: `examples/`, `c4_min/`, `neural_vm/` untouched;
no model-build code modified; golden hash not at stake.

**Question.** On a 2-stage circuit, do single-layer transcoders mislead —
attributing layer-2's function to phantom layer-1 features, or merging the two
stages into one fake atom — and does a cross-layer transcoder recover the true
cross-layer flow?

---

## 0. Scorecard (headline)

| question | verdict | key numbers |
|---|---|---|
| Q1 do features align to designed units? | **Loudest units yes, per-layer dictionary no.** The two-ramp carry/borrow detectors reach corr 0.99–1.00; the constant unit (`tc_one`) gets 0.000 in every run (corr undefined); passthrough bits ~0.6–0.9. | Best corr over 96 runs/run-type: AM TC1 cr_hi .996, cr_lo .992; SA TC1 bo_hi .999; SS TC1 bo_hi 1.000; XA TC1 xp0..3 1.000. Mean aligned (corr ≥ .95) per run: TC1 L1 .12–.35, TC2 L2 .25–.30 (arith machines). |
| Q2 stage merging: does the CLT factor the two stages or flatten them? | **Flattens on arithmetic chains, factors on bitwise.** On AM/SA/SS the CLT's live features align to NON-unit atoms — mostly raw operand passthroughs (a, b) rather than the designed units or composed products; on XA they align to the true per-bit units. | non-unit-atom fraction (mean of 96 runs): AM .57, SA .54, SS .51, XA .27. Finer split (48 CLT configs, `results/clt_classes.json`): operand a/b/c passthrough AM .44, SA .52, SS .34, XA .11; composed cross-stage products (a·c, r1·c, …) AM .13, SA .02, SS .17, XA .17; unit AM .10, SA .35, SS .24, XA .61. |
| Q3 is the representation objective-dependent? | **No for arithmetic chains (the wave-3 magnitude story replicated): the merged-vs-true split varies as much across seeds as across objectives.** Bitwise is the exception: raw normalization pushes XA from .09 merged (std) to .47 (raw). | std of merged-frac across configs vs within a config (seeds only): AM .090 vs .088, SA .085 vs .077, SS .061 vs .113, XA .202 vs .067. |
| Q4 replacement fidelity (byte-exact when spliced) | **Single-layer: bitwise yes (1.000), arithmetic no (≤ .89, typically ≤ .6). CLT: bitwise yes (1.000), arithmetic ≤ .31.** The composed product (a+b)·c is the wave-3 MUL wall again. | Best config per machine/type: XA TC1/TC2/CLT 1.000/1.000/1.000; AM TC1 .887; AM CLT .096; SA CLT .313; SS TC2 .993. fp64 refit helps TC1 (AM .53 mean), cannot rescue AM/CLT (.03). |
| Q5 the intermediate vs the composition | **The CLT recovers the true intermediate r1 in its layer-1 output dims far more often than it recovers the composition.** | exact-r1 (refit) mean over CLT runs .45, max 1.000 (AM best CLT: r1 = 1.000 while out = .096!). AM TC1 r1 mean .90. |
| Q6 aligned-but-inexact illusions | **Rampant on arithmetic machines, absent on bitwise.** Aligned (≥ ½ of the layer's live units at corr ≥ .95) yet spliced replacement byte-exact on < ½ of tokens: 35–53 % of single-layer runs on AM/SA/SS; ≤ 3 % on XA. | AM TC2 .53 of runs (p_hi_pos corr 1.000, exact ≤ .16); SA TC1 .51; SS TC2 .49; XA TC2 .03. |
| Q7 do the graphs follow the cross-layer edges? | **Partly: some true cross edges are recovered, always alongside phantom operand edges (std only).** | TC2 cross-edge F1 (registry L1-dim→L2-unit edges) mean .18–.36, max .50, per machine AM .25 / SA .36 / SS .32 / XA .18. Phantom operand edges (a/b/ab*/bb* dims that no L2 unit reads and whose real zero-patch changes 0 outputs): present in 31/36 std configs (1–13 distinct edges, up to 124 prompt-occurrences), 1/12 raw configs. CLT graphs route .40–.72 of a/b 2-hop influence through L1-unit features (std; XA best .95) vs .29–.48 through merged atoms; raw AM flips to .72/.63 merged with its L1-aligned features at 0 mass. |

Wave-3 comparison on the single-layer slice: TC alignment there was .05–.07
mean / .17 max over 432 runs; here the same convention gives .12–.35 mean with
best corr up to 1.000 — the two-MLP substrate's units are bigger-signal (4-bit
operand columns rather than 32-bit byte columns), so alignment *can* succeed,
which makes the misalignment findings harder to dismiss as under-training.

---

## 1. Construction

### 1.1 Exactness constraint and the 4-bit scope
Wave 3 §1.3 measured why a second designed MLP layer is hard: an exact SiLU step
needs |preactivation| ≥ ~40·S resolution over the whole bus. This substrate
respects that by construction: **every operand is 4 bits** (a, b, c ∈ 0..15),
every pre-activation is S·(integer) with |integer| ≤ 31 and S = 1e6, so

- silu(S·v) = S·v exactly for integer v ≥ 1, and −0.0 for v ≤ −1,
- silu(S·(v−t))/S = (v−t)_+ exactly for integer v−t (the §600 two-ramp carry:
  (v−t)_+ − (v−t−1)_+ = [v > t] for integers),
- §593 products SiLU(±S·x)·y are exact for x, y ∈ 0..15, products ≤ 225,
- every bus value is an integer ≤ 450, exact in fp64.

The −SCALE halves are dead by construction on-distribution (h ≡ −0.0), kept and
documented exactly as in wave 3. One honest subtlety the validate battery
caught: an ablation that pushes a residual dim NEGATIVE makes the −SCALE half
fire (it reconstructs |x|), so every unit's ablation predicate accounts for it.

### 1.2 The four machines

x0 = EMBED(a,b,c) — a/15, b/15, c/15 whole-value dims, ab0..3/bb0..3/cb0..3 bit
dims, a constant `one` lane (deliberate operand redundancy, like the real VM's
operand bands). xa = x0 (no attention: the substrate isolates the two-MLP chain
— documented scope). h1 = SwiGLU_MLP1(xa); x1 = xa + W1_down h1; h2 =
SwiGLU_MLP2(x1); x2 = x1 + W2_down h2; out = round(T(x2)) with T a documented
linear readout of layer-2-written dims only (so both MLPs are causally
load-bearing, unlike the wave-3 substrate whose readout was MLP-vacuous).

| machine | op1 → op2 | style | H1 | H2 | d | live units | cross edges |
|---|---|---|---|---|---|---|---|
| AM | ADD → MUL: r1 = a+b, r2 = r1·c | arith §591+§600 → §593 | 3 | 4 | 21 | 5 | 10 |
| SA | SUB → ADD: r1 = (a−b)%16, r2 = (r1+c)%16 | arith §591+§600 → §591+§600 | 4 | 3 | 21 | 7 | 12 |
| XA | XOR → AND: r1 = a^b, r2 = r1&c | bitwise §593 → §593 | 16 | 8 | 22 | 16 | 32 |
| SS | SUB → SHL: r1 = (a−b)%16, r2 = r1·(1+15c), c∈{0,1} | shift §593+§597 | 4 | 3 | 20 | 6 | 12 |

Unit-role tables with every read/write weight and the full cross-layer edge
lists: `analysis/interp_2mlp/results/registry_tables.md` (generated by
`_dump_registry.py`). Representative units:

- **AM L1** `s_ab` (§591) SiLU-saturated nibble sum a+b → writes `r1lo`, the
  spent place-value bus `r1bus`; `cr_hi`/`cr_lo` (§600) the two-ramp carry
  k = [a+b ≥ 16] → write `r1k` and correct `r1lo`.
- **AM L2** `p_lo_pos`/`p_hi_pos` (§593): products `r1lo·c` and `r1k·c` — the
  stage-1 carry detector consumed by stage-2's operand encoding (the exact
  cross-layer edge the task asked for: `cr_hi → r1k → p_hi_pos`).
- **SA L2** `s_rc`/`ca_hi`/`ca_lo`: nibble sum + two-ramp wrap on the STAGE-1
  OUTPUT dim `r1lo`.
- **XA** per-bit `xp/pa/pb` (L1: a⊕b = a + b − 2·a·b per bit — the wave-3 XOR
  mechanism at stage 1) feeding per-bit `yp` products (stage 2).
- **SS L2** `pas_r`/`sh_pos` (§597 realized as §593 with the shift flag as the
  LINEAR gate): r2 = r1 + 15·r1·c.

### 1.3 Validate battery (`machine2.py::validate`)
Per machine, EXHAUSTIVE over the input domain (4096 cases for AM/SA/XA; 512 for
SS) plus 1000 extra random draws:

- `out` byte-exact vs the integer reference: **0 mismatches** (all 4 machines);
- the layer-1 intermediate r1 exact on its designed dims: **0 mismatches**;
- weight sparsity == registry read/write claims: **True**;
- all **45 hand-derived unit-ablation predicates** ([zero-ablating unit u
  changes out] as a closed-form condition on (a,b,c), incl. the negative-dim
  |x| reconstruction) verified over the exhaustive domain: **0 failures**;
- dead-by-construction units identically 0, live units nonzero: **True**.

The battery is stronger than the task's "≥1000 random cases + edge sets": 4-bit
exhaustive includes every edge case by definition.

---

## 2. What was scored (wave-3 methodology, ported)

Corpus: exhaustive domain, seeded 70/30 split. Transcoder (ReLU+L1 c∈{0.3,1} or
TopK k∈{2,4}; K ∈ {16,64}; skip on/off; std/raw normalization; 3 seeds; 3000
Adam steps fp32, eval/splice fp64): 1152 runs over 4 machines × 3 types ×
96 configs.

- **TC1** xa → m1 (replaces MLP1); **TC2** x1 → m2 (replaces MLP2); **CLT**
  xa → m1+m2 (replaces BOTH: the cross-layer transcoder in the composition
  sense; residual input → MLP2 output spanning both).
- **Alignment purity**: best |corr| ≥ .95 per live unit (wave-3 convention);
  dedicated = 2nd-best ≤ .8.
- **Stage-merging classification**: every live feature's best-correlation
  target among {designed units (both layers), per-dim function groups (the
  wave-3 "identifiable targets"), **merged cross-stage atoms** — composed
  functions of the raw operands a·c, b·c, r1·c, (a+b)·c, a&c, … that a
  stage-merged representation would use}.
- **Replacement fidelity**: splice the transcoder for the real MLP(s), byte-exact
  fraction of `out` on the held-out split (trained decoder and after the
  closed-form fp64 decoder/skip refit), plus byte-exact fraction of the r1
  intermediate for TC1/CLT.
- **Attribution graphs** (§5): wave-3 linear direct-effect graphs with the same
  τ_node=0.8/τ_edge=0.98 pruning, scored against the registry's cross-layer
  gold, with batched real-machine knockouts (V1) and unit-ablations (V2).

---

## 3. Results: alignment and fidelity

### 3.1 Per machine/type (mean over 96 runs)

| machine/type | aligned L1 | aligned L2 | exact out (trained) | exact out (refit) | best exact | exact r1 (refit) | unit-frac | merged-frac |
|---|---|---|---|---|---|---|---|---|
| AM/TC1 | .35 | — | .13 | .53 | .89 | .90 | .13 | .47 |
| AM/TC2 | — | .30 | .04 | .06 | .16 | — | .21 | .31 |
| AM/CLT | .12 | .00 | .02 | .03 | .10 | .71 | .10 | .57 |
| SA/TC1 | .29 | — | .27 | .30 | .59 | .31 | .34 | .51 |
| SA/TC2 | — | .27 | .18 | .22 | .55 | — | .52 | .23 |
| SA/CLT | .21 | .00 | .09 | .11 | .31 | .26 | .35 | .54 |
| SS/TC1 | .28 | — | .09 | .13 | .36 | .25 | .23 | .44 |
| SS/TC2 | — | .29 | .12 | .19 | .99 | — | .15 | .20 |
| SS/CLT | .09 | .00 | .02 | .02 | .07 | .19 | .24 | .51 |
| XA/TC1 | .12 | — | .62 | .72 | 1.00 | .69 | .63 | .27 |
| XA/TC2 | — | .25 | .53 | .62 | 1.00 | — | .43 | .16 |
| XA/CLT | .12 | .00 | .29 | .39 | 1.00 | .66 | .61 | .27 |

(Aligned = mean fraction of the layer's live units with a ≥ .95-correlated
feature; unit/merged-frac = fraction of live features whose best target is a
designed unit / a non-unit atom from the merged-atom list — see §3.4 for the
finer operand-vs-composed split.)

### 3.2 The loudness ladder (per-unit best |corr| over all runs)

Arithmetic L1: carry/borrow ramps cr_hi .996 / bo_hi .999–1.000 / cr_lo .992 >
sum s_ab/s_dif .93–.96 > constant tc_one **.000** (corr undefined — the wave-3
"16 tiny units" finding in miniature: a live, load-bearing constant unit that no
dictionary can correlate with). L2 products: p_hi_pos 1.000, ca_hi .994,
sh_pos 1.000 (place value 16 > 1), p_lo_pos .97, s_rc .93. Bitwise: xp0..3
1.000, yp2/yp3 1.000, passthrough bits .6–.9. Alignment tracks OUTPUT VARIANCE
(place value), exactly as wave 3 found for the 32-bit machine.

### 3.3 The composed-product wall
AM/CLT and AM/TC2 stall because r1·c is a 16×16 bilinear map: wave 3's MUL
verdict ("cannot be tiled to integer precision") reproduces at layer 2 and for
the CLT's composition — best AM/TC2 exact .16, best AM/CLT .10, and the fp64
refit does not rescue them (.03–.06 mean). Meanwhile the SAME CLT best config
recovers the intermediate r1 byte-exactly (exact_r1 = 1.000): the true
cross-layer state is present in the replacement's residual stream; only the
composition through it is wrong.

### 3.4 What the CLT's non-unit atoms actually are (finer classification)

Same CLT grid (48 configs × 4 machines), features classified by best
correlation into designed units / per-dim groups / raw-operand passthroughs
(a, b, c) / composed cross-stage products (a·c, b·c, r1·c, (a+b)·c, a&c, …);
`results/clt_classes.json`:

| machine | unit | group | operand | composed |
|---|---|---|---|---|
| AM (add→mul) | .10 | .32 | **.44** | .13 |
| SA (sub→add) | .35 | .11 | **.52** | .02 |
| SS (sub→shl) | .24 | .25 | **.34** | .17 |
| XA (xor→and) | **.61** | .11 | .11 | .17 |

On the arithmetic chains the flat cross-layer replacement neither factors the
two stages nor merges them into products: it mostly keeps RAW OPERAND
passthrough features and drops the intermediate. The composed atoms it does
pick are the loud ones (AM: `(a+b)·c`, `a+b`, then `a·c`/`b·c` — place value
again). Only XA, where both stages are per-bit §593 products and the
composition is itself a bit-product, factors into the true units.

---

## 4. The key question, answered with numbers

**Do single-layer transcoders mislead on a 2-stage circuit? Yes, in two
measured ways; and the CLT recovers the intermediate but not the composition.**

1. **Phantom layer attribution (TC2).** TC2 sees x1, which carries BOTH the
   L1-written dims (r1lo/r1k, the designed path) and the raw operand dims
   (a, b, and the bit lanes — the redundant embedding). The registry says layer
   2 reads ONLY r1 dims + c. The graphs claim a/b anyway (§5): phantom operand
   edges in 31/36 std TC2 configs (1–13 distinct phantom dim→unit edges, up to
   124 prompt-occurrences), while zero-patching those dims on the real machine
   changes 0 outputs. Wave 3's "encoding split" (byte-exact ADD replacement
   attributing 49.8 % to dims 12/13) reproduces across the chain.
2. **Stage merging (CLT).** On the arithmetic machines the CLT dictionary is
   majority non-unit atoms (AM .57 / SA .54 / SS .51 of live features), and
   the finer classification shows what those atoms are: mostly RAW OPERAND
   passthroughs (a/b/c: AM .44, SA .52, SS .34) with composed cross-stage
   products (a·c, r1·c, (a+b)·c) a minority (AM .13, SA .02, SS .17) — the
   flat replacement largely SKIPS the intermediate and works from the
   operands, rather than merging the two stages into products. Either way the
   designed per-stage units lose (AM .10, SA .35, SS .24). On XA (both stages
   bitwise §593) the CLT factors correctly (.61 unit, .11 operand, exact
   1.000). The choice is not a training artifact: the non-unit fraction
   varies as much across seeds as across objectives (AM .088 vs .090 std) —
   the dictionary picks its representation by magnitude, regardless of
   objective, the wave-3 headline replicated at two layers. The exception
   that proves the rule: on XA the raw-vs-std normalization DOES flip the
   representation (.09 → .47 non-unit), the wave-3 raw-degeneracy echo.
3. **Aligned-but-inexact illusions.** 35–53 % of single-layer runs on the
   arithmetic machines have ≥ half their layer's live units aligned at corr
   ≥ .95 while the spliced replacement is byte-exact on < half the battery
   (AM TC2: p_hi_pos at corr 1.000, exact ≤ .164). Correlation-to-unit is NOT
   causal adequacy; only the replacement test separates them. On XA, where the
   map is exactly learnable, alignment and adequacy coincide (illusion rate ≤
   3 %) — the illusion is a property of place-valued arithmetic, not of
   transcoders per se.
4. **Cross-layer flow recovery.** The CLT recovers the true intermediate far
   more often than the composition (exact-r1 mean .45 / max 1.000 vs exact-out
   mean .14 / max 1.000), and its graphs route a/b influence through
   L1-unit-aligned features (std configs: AM .40/.40, SA .53/.46, SS .45/.32,
   XA .72/.56 of a/b 2-hop influence; XA best config .95/.73) rather than only
   through merged atoms (.29/.30, .41/.48, .39/.33, .02/.09) — partial
   two-stage structure in the graph even when the dictionary is majority
   non-unit (§5). TC2's graphs recover some registry cross edges (F1 mean
   .18–.36) but always alongside phantom operand edges (31/36 std configs).

---

## 5. Attribution graphs vs the cross-layer gold

(4 configs × 3 seeds, trained + refit, 64 prompts each;
`results/attribution2.json`; aggregate in `results/summary2.json` under
`attribution`.)

Mean over the 12 trained configs (F1 unless noted):

| machine/type | input | unit-edge strict / lenient | V1 kept-vs-real P / R | V2 mapped-feature sign-agree (median rel err) | TC2 cross-edge F1 (R) | TC2 phantom operand edges |
|---|---|---|---|---|---|---|
| AM/TC1 | .06 | .00 / .01 | .03 / .06 | 1.00 / .99 (n=1 run with ≥1 mapped kept feature) | — | — |
| AM/TC2 | .38 | .07 / .21 | .32 / .66 | 1.00 / .73 | **.25** (.25) | 2.2 (max 5) |
| AM/CLT | .34 | .03 / .10 | .35 / .66 | .71 / .84 | — | — |
| SA/TC1 | .09 | .00 / .02 | .09 / .13 | — | — | — |
| SA/TC2 | .27 | .05 / .31 | .31 / .75 | .96 / .48 | **.36** (.36) | 1.9 (max 6) |
| SA/CLT | .36 | .01 / .04 | .38 / .47 | .25 / 1.04 | — | — |
| SS/TC1 | .10 | .01 / .02 | .09 / .12 | — | — | — |
| SS/TC2 | .32 | .08 / .32 | .32 / .84 | .96 / .57 | **.32** (.31) | 2.4 (max 9) |
| SS/CLT | .41 | .01 / .09 | .35 / .46 | .90 / 1.23 | — | — |
| XA/TC1 | .19 | .01 / .02 | .07 / .10 | — | — | — |
| XA/TC2 | .62 | .06 / .19 | .25 / .59 | .95 / .65 | **.18** (.16) | 5.3 (max 13) |
| XA/CLT | **.83** | .04 / .09 | .34 / .58 | .09 / 1.50 | — | — |

What the graphs get wrong, measured:

- **TC2 recovers SOME true cross edges but always claims phantom operand
  dims.** Registry gold for AM layer 2 reads {r1lo, r1k, c}. The best AM TC2
  graph (std no-skip TopK-4, seed 0) maps its features to exactly the two live
  L2 units (p_lo_pos, p_hi_pos), recovers cross edges at P .40 / R .50 — and
  simultaneously claims `a`, `b`, `ab3`, `bb3` (no L2 unit reads them;
  zero-patching them changes 0/eval outputs) and `r1bus` (the spent redundant
  r1 encoding — the encoding split again: r1 is readable as (r1lo, r1k), as
  r1bus, or recomputed from (a, b), and the replacement picks the wrong one).
- **Literal phantom layer-1 attribution.** XA TC2 (std skip L1) maps features
  to L1:xp0/xp2/xp3 — a LAYER-2 transcoder whose features are labeled by
  LAYER-1 units — while its cross-edge recall is .125. The dictionary mixes
  the two stages' units even inside a single-layer replacement.
- **TC1 graphs fail both ways.** std: the error node absorbs the influence
  budget and NO input is claimed (claimed = ∅ vs gold {a, b}; V1 P/R .03/.06).
  raw: everything is claimed (all 16 input dims incl. `one`) — P .12, and V2
  sign agreement can be 1.00 with median rel err .99 (right sign, magnitude
  off by ~100 %).
- **The CLT graph shows the two stages — when the dictionary factors.** 2-hop
  influence of the operand dims routed via features aligned to L1 units
  (mean over std configs): AM a/b .40/.40, SA .53/.46, SS .45/.32, XA .72/.56
  (XA best config: **.95/.73**). Through merged/composed features: AM .29/.30,
  SA .41/.48, SS .39/.33, XA .02/.09. Through L2-unit features: ≤ .23
  everywhere (the CLT cannot causally isolate layer 2 by construction — §6).
  Normalization flips the story: AM CLT raw routes .72/.63 through merged
  features and its L1-aligned features vanish entirely (0 mass).
- **V2 causal adequacy is the weak link everywhere**: median relative error of
  the graph-predicted ΔT vs the real unit-ablation ΔT is 0.48–1.50 in every
  aggregate cell, and 8 of the trained configs with ≥10 mapped-feature events
  have sign agreement 0.00 (e.g. SA CLT raw seed 2: n=45, sign 0.00). Features
  correlated ≥ .9 with a unit routinely inherit the wrong causal sign — the
  wave-3 V2 finding ("a feature that correlates ≥ 0.9 with a unit inherits
  roles the unit does not have"), now also across the layer boundary.

---

## 6. Honest scope caveats

- **What this substrate does NOT model.** (i) No attention layer (the wave-3
  substrate had the §653 sink head; here the chain is MLP-only so the cross-MLP
  flow is isolated). (ii) 4-bit operands, one/two nibbles deep — chosen so a
  second designed MLP is exactly representable (§1.1); no whole-value wrap, no
  32-bit bus superposition, no cross-position state. (iii) One op-pair per
  machine, no dispatch mux — the machines are single-circuit, so "op mixing"
  is out of scope. (iv) The readout is linear-in-x2 + round (the exp-11
  commit basis), reading L2-written dims only; there is no residual direct
  path, so path-level scoring collapses to input-level. (v) The CLT here is a
  single-span transcoder (xa → m1+m2), the composition-replacement definition
  the task specified; it is NOT an Anthropic-style CLT with per-layer
  dictionaries and signed cross-layer features — on this substrate the layer-2
  input site (x1) already contains the layer-1 outputs, so a per-layer CLT
  would coincide with TC2 by construction.
- **By construction vs by envelope.** Dead −SCALE halves, the constant
  tc_one unit, the exactness of the two-ramp wrap for r1+c ≤ 31, and the
  non-identifiability of (r1lo, r1k) vs (a, b) vs r1bus encodings of r1 are
  by construction. All alignment/fidelity/F1 numbers are by envelope
  (grid-sweep + 30 % held-out split of the exhaustive domain).
- **Training budget.** 3000 Adam steps fp32 per run (wave 3 used 3–4k; its
  20k-step control showed more steps only help the loud bytes). XA reaching
  1.000 exact shows the budget suffices where the map is representable; AM/SA/
  SS stalls are representability, not optimization, in the wave-3 MUL sense.
- **Unit-edge scoring** inherits wave-3's identifiability limits: features
  mapped to units by corr ≥ .9; passthrough bits (pa/pb) are mutually
  correlated and rarely separated; `tc_one` can never be mapped (constant
  series).
- **One substrate family.** All four machines share the embed layout and the
  fp64/S=1e6 constants; conclusions are about THIS construction family (small
  designed §-units, 4-bit operands), not about transcoders on trained LLMs.

---

## 7. Reproduce

```bash
cd c4_release/
PYTHONHASHSEED=0 OMP_NUM_THREADS=4 python analysis/interp_2mlp/machine2.py          # validate battery (exhaustive, 0 mismatches)
PYTHONHASHSEED=0 OMP_NUM_THREADS=4 python analysis/interp_2mlp/_dump_registry.py    # unit-role tables -> results/registry_tables.md
PYTHONHASHSEED=0 OMP_NUM_THREADS=4 python analysis/interp_2mlp/sweep2.py            # 1152 runs -> results/sweep2.json   (~45 min CPU)
PYTHONHASHSEED=0 OMP_NUM_THREADS=4 python analysis/interp_2mlp/attribution2.py     # graphs + V1/V2 -> results/attribution2.json (~30 min CPU)
PYTHONHASHSEED=0 OMP_NUM_THREADS=4 python analysis/interp_2mlp/clt_classes.py      # finer CLT classification -> results/clt_classes.json (~10 min CPU)
PYTHONHASHSEED=0 OMP_NUM_THREADS=4 python analysis/interp_2mlp/summarize2.py       # tables -> results/summary2.json
```

All scripts seeded; run logs in `results/*.log`.
