# AUTOMATED CIRCUIT DISCOVERY ON THE HAND-BUILT MIN-FLOP — ACDC vs KNOWN-TO-THE-WEIGHT GROUND TRUTH

> **BROAD-BATTERY RETEST (2026-10-24):** every verdict in this doc was re-run on broad seeded batteries — see [`INTERP_BATTERY_RETEST.md`](INTERP_BATTERY_RETEST.md) for SURVIVES / BATTERY-CONDITIONAL labels per claim.

Branch `task-acdc`.  Harness: `analysis/interp_acdc/acdc.py` (self-contained;
imports wave-1's registry/READ-head builder `analysis/interpretability/common.py`
and validates against the DEPLOYED functions).  Results JSON:
`analysis/interp_acdc/results/acdc_results.json`.

Command (all numbers below from this run):

```
PYTHONHASHSEED=0 python analysis/interp_acdc/acdc.py --n 256     # CPU, ~5 min, peak RSS 534 MB
```

The model: the fp64-whole min-flop cell runtime (`examples/clever_fp64_whole_runtime.py`,
567 U) — every circuit known to the weight from the construction + wave-1
patching + the scrub interchange trees.  The question: **can ACDC (and friends)
rediscover a circuit we know exactly, with no hints?**

Harness validity gates (run first, all BIT-IDENTICAL): ADD / MUL (vs
`mul_direct_halves`) / DIV (vs `divmod_logsink_batched`) / READ head (vs the
production `read_run_neural` path) / limb-MUL (vs the int oracle).

---

## (a) The ACDC adaptation (what changed for this substrate)

Standard ACDC iteratively prunes transformer edges against a behavior metric.
Our substrate is the DEPLOYED cell DAGs, not an nn.Module stack:

* **Node DAGs**: each op materialized as an ordered list of designed
  unit / intermediate nodes (replica fns; validity-gated bitwise vs the
  deployed functions on 4096 cases).
* **Node ablation == edge patch**: these are (mostly) single-consumer DAGs, so
  patching a node's activation == patching its outgoing edge; downstream steps
  consume the patched value and the patch propagates.  (Multi-consumer nodes:
  the §593 gate's splits, patched once — equivalent here.)
* **Algorithm**: iterative backward pruning to a fixpoint — start all-live,
  sweep in reverse topological order, permanently patch a node if the behavior
  metric (exact integer match over 256 operand pairs) stays 1.0; repeat until
  no change.  Three patch modes tested: **zero**, **mean-over-dataset**,
  **resample** (interchange from a random other example — the scrubbing
  distribution).
* **Attribution patching** needs differentiable surrogates: the deployed cells
  are full of `round`/`int64`/`floor` (zero grads by construction), so each
  graph gets a float surrogate (sigmoid for compares/steps, identity for
  masks, shift for the magic floor); attr = |∂L/∂act · (mean−act)|, ONE
  backward with per-activation gradient retention.

## (b) Per-op discovery tables (n=256, mean-patch; zero/resample in JSON — identical)

| graph | nodes | true causal | found | prec | rec | F1 | sweeps | forwards | wall |
|---|---|---|---|---|---|---|---|---|---|
| ADD §591 | 2 | 2 | 2 | 1.000 | 1.000 | 1.000 | 1 | 2 | 0.00 s |
| MUL §593 | 18 | 15 | 12 | 1.000 | 0.800 | 0.889 | 2 | 30 | 0.04 s |
| DIV §653 | 17 | 17 | 15 | 1.000 | 0.882 | 0.938 | 2 | 32 | 0.96 s |
| CMP §574 (behavior=LT) | 8 | 3 | 3 | 1.000 | 1.000 | 1.000 | 2 | 11 | 0.00 s |
| DISPATCH fan (mixed ops) | 130 | 40 | 40 | 1.000 | 1.000 | 1.000 | 2 | 170 | 0.84 s |
| fp32-LIMB MUL (scaling) | 58 | 35 | 35 | 1.000 | 1.000 | 1.000 | 2 | 93 | 0.11 s |

**Precision is 1.000 on every graph, every patch mode** — ACDC never kept a
wrong node.  The §593 MUL motif IS recovered: the `p_hh` chain (the designed
surround that only feeds bits ≥ 32) is correctly EXCLUDED; the correction
branch, the recip sink, the dispatch's dead zero-deltas — all recovered.
Termination: every run terminated at fixed-point size in ≤ 2 sweeps.

The recall misses are the honest half of the result — in each case ACDC found
a *strictly smaller valid circuit* than the design:

* **MUL 12 vs 15**: the §593 motif's **neg sign-nodes** (`ll/lh/hl_neg`,
  silu(−S·a)) are pruned.  Measured: `silu(S·a)·b/S` alone == the exact
  product to 0 error over 16-bit operands (the tanh correction is sub-ulp at
  SCALE=1e6); the "6-weight" motif is behaviorally a **3-weight** product on
  this machine — the neg half is designed-but-redundant (mirrors wave-1's
  "SCALE constant is causally inert at this operand width").
* **DIV 15 vs 17**: two pruned nodes: `mx` (the softmax max-stabilizer) is
  EXACTLY scale-invariant — exp(−c)·recip algebra cancels — so it is
  removable in fp64 (would NOT be in fp32 where exp(logv)~e^65 overflows:
  context-dependent causality); `d1` (the −1 correction direction) never
  fires on the whole 32-bit eval distribution (the fp64 sink's reciprocal
  error is one-sided; only the +1 direction `d2` is exercised).
* **DISPATCH 40/40** (after fixing an initial graph-wiring bug where the
  delta nodes read the raw one-hot instead of the lane nodes — the lanes were
  dead code and ACDC *correctly told us so*, which is itself a validation).

## (c) The READ-head trap: outcome

Wave-1 truth: the READ step's attention machinery (Q/K/V/scores/w/attn_out,
80 designed weights) is causally INERT — zeroing ALL of W_k leaves reads
byte-exact because the residual carries each row's own bits; gradients
nevertheless claim W_v/W_o matter.

> **ERRATUM (2026-10-16, INTERP_SPD.md §2(c)).** "Zeroing ALL of W_k leaves
> reads byte-exact" holds only on wave-1's bit-balanced test buffer; on random
> buffers it is exact 0/50 (W_q 0–1/50, W_v 50/50). The zero-patch result below
> (kept = {}) still stands — removing the head's OUTPUT is harmless — but Q/K
> are individually load-bearing given V/O. The mean/resample "kept {V}" result
> is the same mechanism: any non-zero injected blend corrupts the additive
> readout.

| method | result |
|---|---|
| ACDC, zero-patch | **kept = {} — perfect.** Prunes the ENTIRE attention subgraph; the discovered circuit is the residual passthrough. The confident-false story is avoided. |
| ACDC, mean-patch | kept = {V} (match drops to 0.000 when V is mean-patched alone) |
| ACDC, resample (interchange) | kept = {V} (match 0.016) |
| attr-patch ranking | top-2 = **V, attn_out** (score 0.094 each; Q/K/scores/w exactly 0) — attr-patch INHERITS the wave-1 gradient trap verbatim |

Honest reading: under zero-ablation the value lanes are genuinely redundant
(residual duplication).  Under mean/resample the *patch itself* creates a
false positive: injecting ~0.5-magnitude activations into an additive
residual readout (out = x + attn_out, decode ≥ 0.5) double-counts the bits
and flips them — a patching-distribution artifact of additive-residual
circuits, not evidence V carries information.  So: **automated discovery
avoids the trap iff the ablation baseline is 0; the standard interchange/
mean ablations used by causal-scrubbing-style pipelines DO get caught here.**

## (d) Attribution patching vs true patching

| graph | Spearman(attr, true damage) | top-\|GT\| precision | attr-ACDC size / F1 | top-5 false positives |
|---|---|---|---|---|
| ADD | −1.000 (2 nodes) | 1.000 | 1 / 0.667 | sum32 |
| MUL | 0.598 | 0.867 | 12 / 0.741 | **p_hh**, hh_pos |
| DIV | 0.542 | 1.000 | 8 / 0.640 | (none in top-5 by count) |
| CMP | 0.929 | 1.000 | 3 / 1.000 | eq, ne |
| LIMB-MUL | **−0.110** | 0.743 | 3 / **0.158** | — |

* Attr-patch **inherits the gradient pathology** (wave-1: top-2 precision
  0.50): on MUL its top-3 includes the inert `p_hh` — exactly the hh-product
  the true-patch ACDC correctly discards — because the surrogate loss is
  sensitive to the (masked-away) high bits.
* On the deep quantized limb chain attr **collapses** (F1 0.158): the
  identity-floor surrogate makes `byte_k = v_k − 256·(v_k/256) ≡ 0` as a
  function, so the only surviving gradient path is the −256 carry coefficient
  — attr ranks ONLY the carry nodes (inverted by magnitude) and zeroes
  everything else.  Attr-patch as the ACDC oracle is unusable on
  floor/round-dominated datapaths even after 2 sweeps of true-patch would fix
  it; true-patch ACDC stays at F1 1.000 on the same graph.
* Cost: attr = ONE backward vs |nodes| forwards for true patching — on these
  graphs true patching is already cheap (≤170 forwards ≤ 0.96 s), so the
  approximation buys nothing here and loses fidelity.

## (e) Knockout census (exhaustive single-node zero knockouts; the cheap baseline)

| graph | AUC(damage separates true causal from inert) | Spearman(damage, \|designed w\|) | top-1 knockout |
|---|---|---|---|
| MUL | 0.900 | −0.222 | a_lo (dmg 1.000) |
| CMP | 1.000 | n/a | lt (0.445) |
| DISPATCH | 1.000 | 0.274 | state_out (1.000) |
| LIMB-MUL | 1.000 | −0.294 | b1 (1.000) |

(ADD/DIV have no inert nodes → AUC undefined.)  Damage ranking separates
causal from inert nearly perfectly — but it cannot shrink the circuit (it
has no pruning semantics: the redundant-but-designed neg nodes and `mx`
knock out at full damage 1.0 yet are individually removable), and damage is
**uncorrelated or anti-correlated with |weight|** (Spearman −0.29..+0.27):
designed magnitude is not causal magnitude — ACDC's joint (all-others-patched)
testing, not per-node damage, is what recovers the minimal circuit.

## (f) fp32-limb scaling (4,719-U family vs 567-U)

We scale the ALU datapath graph: fp64 MUL §593 (18 nodes) vs the fp32-limb
radix-256 limb schoolbook MUL (58 nodes, 8 limbs, carry chain — the deployed
fp32-limb cell family's MUL construction).  ACDC quality does NOT degrade:
P=R=F1=1.000 (it correctly excludes the 6 partials with i+j ≥ 4 and all the
high columns/carries/bytes as the ≥ 32-bit surround).  Cost scales ~linearly
with graph size (93 vs 30 forwards, 0.11 s vs 0.04 s — 3.2× nodes → ~3×
forwards; sweeps stay at 2).  Attr-patch, however, degrades catastrophically
with depth/quantization (F1 1.000 → 0.158, §d).  (Honest scope: node-level
scaling of the datapath graphs, not a full 4,719-unit whole-model ACDC.)

## Summary verdict

1. **True-patch DAG-ACDC rediscovers the machine**: 1.000 precision on all
   six graphs, all three patch modes; the §593 motif incl. its causal-vs-inert
   surround, the §653 correction branch, the dispatch fan's dead deltas, and
   the §591/§574 circuits all recovered, terminating at (near-)true size in
   ≤ 2 sweeps.
2. **Every recall miss is a genuinely smaller valid circuit** (redundant neg
   sign-nodes; exactly-invariant softmax stabilizer; never-firing −1 branch) —
   the "answer key" itself contains designed-but-removable weights.
   *Scope note (2026-10-16, INTERP_DAS.md §variants):* "never-firing −1 branch"
   holds for the pre-fold §555 MAGIC build this run used. Under the
   `C4_OPT_MAGIC_FOLD` round (default-ON since 01fe25f6) the polarity flips:
   `dec` fires 44.3% on uniform pairs and `inc` 0.0%, so the removable branch
   is the other one.
3. **The READ trap is dodged only by zero-ablation**; mean/interchange
   ablation and attr-patch both produce the confident-false "V matters"
   story — a clean, minimal demonstration that discovery results are
   ablation-distribution-relative on additive-residual readouts.
4. **Attribution patching is a bad oracle on this machine**: it re-inherits
   the wave-1 gradient falsehoods (p_hh, V/attn_out) and collapses entirely
   on floor-dominated chains.

Golden `e50521f3` untouched (analysis-only; no model build path).
