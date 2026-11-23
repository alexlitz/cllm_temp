# RL with byte-exact circuits — the three-extension campaign (2026-11-20)

Extends the measured #910/#914/#922 arc. Every number below is from a run in this
worktree (`rl/byteexact-use-extension`); scripts: `c4_min/_agent_rl_phrasing_gap.py`,
`c4_min/_agent_rl_stateful_circuit.py`, plus the #922 harness rerun
(`c4_min/_agent_graft_rl_variance_reduction.py`). Results JSONs sit beside the scripts.

> **Superseded in part by the 2026-11-23 follow-up at the end of this file (E3).** Three
> statements below did not survive more seeds, more probes and longer horizons:
> (1) "holds at lr 1e-2" — with a genuine gradient, 3 seeds and a probe every 10 steps the
> unlevered graft holds every probe in 1 of 3 seeds at 1e-2; the all-seed ceiling is 3e-3.
> (2) "agnostic holds at every lr" — only for 120 steps; decoupled weight decay alone
> breaks it at step ~200 at lr 1e-1. (3) Experiment 3's hold was SATURATION by this file's
> own standard (sharp fixed emission head, gradient into the graft 1e-17, fully supervised
> routing); E3.3 redoes it with a stochastic readout.

## Experiment 1 — the #922 lr ceiling (the cut-short arm), split architecture

Full 120-step protocol, `split` arch, GRPO, genuine reward gradient (no stop-grad;
`W_key.requires_grad` true throughout; max RL-grad-into-graft logged per run):

| config | lr | byte-exact | min margin | reward | max grad→graft | verdict |
|---|---|---|---|---|---|---|
| agnostic | 3e-2 | 100%→100% | 1.00 | — | 0 | holds (no reward grad by design) |
| reward-G8-base | 3e-2 | 100%→52% | −374.6 | 0.52 | 4.6e+01 | **breaks** |
| reward-G8-advnorm | 3e-2 | 100%→52% | −457.8 | 0.52 | 7.1e+01 | **breaks** |
| reward-G8-advnorm-lowtemp | 3e-2 | 100%→48% | −4421.2 | 0.49 | 3.4e+02 | **breaks** |
| reward-FULL(+KL) | 3e-2 | 100%→50% | −1511.0 | 0.51 | 2.3e+02 | **breaks** |
| agnostic | 1e-1 | 100%→100% | 1.00 | — | 0 | holds |
| reward-G8-advnorm-lowtemp | 1e-1 | 100%→100% | 1.00 | 1.00 | **0.0** | *saturation, see below* |
| (all other reward cfgs) | 1e-1 | 100%→33–50% | ≪0 | ~0.5 | 1e+01–8e+01 | break |

**Verdict 1: the split architecture does NOT hold arbitrarily high.** With genuine
reward gradient the break lr sits between 1e-2 (held, #922) and 3e-2 (every reward
config breaks; margins collapse to −374…−4,421). The one 1e-1 "survivor"
(advnorm-lowtemp) has **max grad into the graft = 0.0** — the policy saturates
instantly at temp 0.3 so the reward gradient never reaches `W_key`: a
**protection-in-disguise**, reported as such per the protocol's own honesty rule, not
counted as a win. Agnostic (no reward gradient) holds at every lr — consistent with
the established mechanism (reward-gradient variance breaks the saddle; the split
removes the LM-coupling initiator, not the variance amplifier). A 20-step smoke at
3e-2 *appeared* to hold; the full 120 steps breaks it — transient, not a hold.

## Experiment 2 — the phrasing gap (op-classification on unseen phrasings)

Disjoint-magnitude + unseen-phrasing test (120 episodes; the prior 265/600-class
regime; operand path fed TRUE values to isolate the op head; oracle-op control):

| arm | full-inline | op-exact | oracle-op full | note |
|---|---|---|---|---|
| baseline (original 2–3 phrasings/op) | **58/120 (48.3%)** | 58/120 | **120/120** | reproduces the gap (SUB/CMP_EQ/CMP_GT collapse) |
| ARM 1: paraphrase augmentation (6–8/op) | **77/120 (64.2%)** | 77/120 | 120/120 | +15.9pp; CMP_EQ 0→20/20, SUB 0→7/20, CMP_GT still 0/20, DIV 18→10 |
| ARM 2: + unfreeze last-2 host layers (lr 1e-5) | **83/120 (69.2%)** | 83/120 | 120/120 | +5.0pp more; **language drift measured**: mean token log-prob −4.476→−4.622 (NLL +0.146) |

**Verdict 2: augmentation alone is partial (+16pp); unfreezing buys +5pp at a real,
measured language cost.** The gap narrows 48→69% but does not close; with the correct
op supplied everything is 120/120 — the residual is entirely op-from-phrasing, an
NL-generalization limit, not an exact-circuit limit.

## Experiment 3 — RL-use of a STATEFUL exact circuit (ALU + scratchpad)

Two-turn episodes ("remember n" → "add m to what you remembered"): turn-1 STORE into a
single-slot exact scratchpad, turn-2 LOAD+ADD through the #910 bounded LUT, emitted via
a bounded-LUT byte head (the differentiable path that carries reward gradient into
`W_key`). Router reads frozen-host hidden states; supervised warm-start on routing
only (the #914-lineage pattern); GRPO G=8 + advnorm + temp 0.3 + private result lane,
lr 1e-2, 120 steps, 320 episodes.

- **Circuit exactness: 272/272 at the LUT level** (verified directly on every episode).
- End-to-end: **270/272** before RL (the 2 misses are router mis-routes, not the
  circuit) and **270/272 held through all 120 RL steps**; reward 0.97–1.00; routing
  stable; max grad into the ALU 1.1e-17 — nonzero (genuine path) but on-plateau, the
  #922 attractor signature at the optimum.
- **Verdict 3: routing learns to USE a stateful exact circuit across turns, and the
  split architecture holds it byte-exact at lr 1e-2.**

Honest scope labels: single-slot scratchpad (statefulness proven, capacity not
scaled); the memory read is an exact integer gather (no gradient through the read, as
with the digit-CAM); exp3's estimator is a compact reimplementation of the #922
score-function recipe (full-episode REINFORCE over every sampled decision), not the
shared harness.

## Files

- `c4_min/_agent_rl_phrasing_gap.py` + `_agent_rl_phrasing_gap_results.json`
- `c4_min/_agent_rl_stateful_circuit.py` + `_agent_rl_stateful_results.json`
- `c4_min/_agent_graft_rl_variance_reduction_results.json` (the exp-1 rerun; the
  harness itself is the prior #922 file, copied in for the rerun)


---

# E3 follow-up (2026-11-23): what raises the ceiling, the phrasing gap, bigger stateful circuits

Coverage-checklist item E3. Every number is from a run in this worktree; result JSONs sit
beside the scripts. GPU budget for this lane was capped at 6 GB on one shared card part-way
through, which forced one protocol change (stated in E3.1) — peak VRAM of everything
below is 3.0 GB.

| question | answer (measured) |
|---|---|
| E3.1 highest lr holding 320/320 with a nonzero graft gradient | **baseline 3e-3** (AdamW; SGD 1e-3). With the graft **re-parameterised** (operand lanes and output gain scaled so no parameter moves a byte by more than 1 per unit) **and no weight decay on it: 3e-1**, 3/3 seeds, every probe, 600 steps, uniform lr, no clip. Clip / per-group lr / hinge: see table — two of them work only by shrinking the graft's step, one does nothing |
| E3.2 full-inline on unseen phrasings | **91.1%** in leave-templates-out CV (frozen host, mean-pooled layer-8 read; NLL drift 0), from 75.6% for the last-layer last-token read; **120/120** on the original 9 held-out templates. Two layers unfrozen: **94.0%** in CV at host NLL drift −0.005 (range −0.009 … +0.0001), uneven across folds |
| E3.3 two-slot scratchpad + load-modify-store loop | **280/280 episode-exact and state-exact, LUT battery 320/320 at every probe, 3/3 seeds**, under stochastic-readout GRPO with a nonzero graft gradient on 115–120 of 120 steps — provided the router has its own small lr. One lr for everything collapses the router |

## E3.1 — does anything raise the genuine-gradient lr ceiling?

Script `c4_min/_agent_rl_lr_ceiling_levers.py`, results
`c4_min/_agent_rl_lr_ceiling_levers_results/` (431 runs + 13 pre-cap runs).

**Protocol.** The #922 `split` architecture and estimator: GRPO G=8 over the 320-row
battery (8 ops x 40), readout `w_read*(2vR - v^2)/temp` with `temp = 1.0` so wrong bytes
are really sampled (reward 0.96 at the start), `W_key`/`out_gain` trainable, no stop-grad,
global grad-norm clip 1.0, weight decay 1e-4 unless stated. Probe every 10 steps.

- **HOLDS** = 320/320 at every probe and at the end. **RECOVERS** = 320/320 at the end
  but not at every probe. **BREAKS** = not 320/320 at the end. Cells read
  `<H>H<R>R<B>B` over 3 seeds, worst final count in brackets.
- **Genuine** = some step with reward < 1, pre-clip gradient into the graft > 1e-8 on at
  least 10 steps, and the graft actually moved. Cells failing this are marked `sat`.

**The one protocol change (GPU cap).** The #922 harness trains the whole 494M host with
an LM loss alongside the graft (~14 GB with AdamW). Here the host is frozen. In the split
architecture the graft's result is computed from pinned operand lanes on a private lane,
so host weights and the LM loss cannot reach it; the only remaining coupling in the
harness is the shared clip norm. Checked two ways: (a) with the last two host layers
trainable under AdamW + LM loss and the clip **split** between host and {graft, readout},
the graft results are identical to the frozen-host runs, seed for seed (1e-2: 1H1R1B(312);
3e-2: 0H1R2B(200)); with the clip **shared** they are 0H2R1B(297) and 0H2R1B(289) — the
same band, no measurable effect of the shared norm in 12 runs. (b) The 13 full-protocol
AdamW runs made before the cap (kept in `fullproto_adamw_partial_*.json`) agree on which
cells hold; they were run with early stopping, which the frozen runs show can cut off a
run that would have recovered, so their breaks are not all comparable. Not checked: a fully trainable host at these lrs under the
split clip.

### 120 steps, 3 seeds (372 runs)

| lever | 1e-3 | 3e-3 | 1e-2 | 3e-2 | 1e-1 | 3e-1 | 1.0 |
|---|---|---|---|---|---|---|---|
| **none** / AdamW | 3H | 3H | 1H1R1B(312) | 0H1R2B(200) | 0H1R2B(177) | 3B(156) | 3B(106) sat |
| **none** / SGD | 3H | 2H1B(315) | 3B(191) | 3B(183) | 3B(166) | 3B(162) | 3B(104) |
| graft clip 1e-3 / AdamW | 3H | 3H | 2H1R | 0H1R2B(272) | 3B(194) | 3B(160) | 3B(159) |
| graft clip 1e-1 / SGD | – | – | 3H | 3H | 3B(233) | 3B(161) | 3B(156) |
| graft clip 1e-3 / SGD | – | – | 3H | 3H | 3H | 1H2R | 3B(305) |
| graft lr x0.1 / AdamW | – | – | 3H | 3H | 0H2R1B(303) | 3R | 3B(167) |
| graft lr x0.01 / AdamW | – | – | 3H | 3H | 3H | 3H | 2H1R |
| graft lr x0.01 / SGD | – | – | 3H | 3H | 3H | 3H | 1H2B(224) |
| hinge x10, m=0.9 / AdamW | 3H | 3H | 2H1B(277) | 0H1R2B(183) | 0H1R2B(173) | 3B(152) | 3B(105) |
| hinge x10, m=0.9 / SGD | 3H | 2H1B(315) | 3B(191) | 3B(173) | 3B(166) | 3B(160) | 3B(153) |
| LUT temperature 200 / AdamW | – | – | 1H1R1B(312) | 0H1R2B(200) | 0H1R2B(177) | 3B(156) | 3B(106) sat |
| normalised operand lanes / AdamW | – | – | 1H1R1B(312) | 0H1R2B(200) | 0H1R2B(177) | 3B(156) | 3B(106) sat |
| normalised output gain / AdamW | – | – | 3H | 3H | 3B(240) | 3B(160) | 3B(161) |
| **normalised lanes + gain** / AdamW | – | – | 3H | 3H | 3H | 3B(161) | 3B(160) |
| normalised lanes + gain / SGD | – | – | 3H | 3H | 3H | 1H2R | 3B(229) |

(Rows not shown — clip 1e-1/AdamW, hinge x1, the lever combinations — add nothing; they
are in `summary.json`.)

### 600 steps, 3 seeds (47 runs)

| lever | 3e-3 | 1e-2 | 3e-2 | 1e-1 | 3e-1 | 1.0 | 3.0 |
|---|---|---|---|---|---|---|---|
| none / AdamW | 3H | 0H2R1B(305) | – | – | – | – | – |
| graft lr x0.01 / AdamW | – | – | 3H | 3H | – | – | – |
| normalised gain, wd 1e-4 | – | – | 3B(201), first bad probe at step 360–440 | 3B(162), at step 120 | – | – | – |
| normalised lanes + gain, wd 1e-4 | – | – | 0H2R1B(281), at step 490–590 | 3B(165), at step 160 | – | – | – |
| normalised lanes + gain, wd 1e-4, hinge x10 | – | – | 3R (min 299) | 3R (min 293) | – | – | – |
| **normalised lanes + gain, wd 0** | – | – | 3H | 3H | 3H | 3H (near-sat) | 3B(236) sat |
| agnostic (no reward gradient), wd 1e-4 | – | – | – | 1B(208), at step 200 | – | – | – |
| agnostic, wd 0 | – | – | – | holds, nothing moves | – | – | – |

Nonzero-gradient steps for the bold row: 509 / 265 / 96 of 600 at 3e-2 / 1e-1 / 3e-1, and
13–28 of 600 at 1.0 (the readout sharpens at that lr and stops sampling wrong bytes, so
1.0 is counted as near-saturation, not as a hold).

### What the tables say

1. **The #922 baseline is not seed-robust at 1e-2.** With a genuine gradient its all-seed
   hold ceiling is 3e-3 under AdamW (gradient nonzero on all 600 steps) and 1e-3 under
   SGD. At 1e-2 it holds every probe in 1 of 3 seeds. The earlier "holds at 1e-2" was one
   seed probed every 20–30 steps.
2. **A graft-only gradient clip does nothing under AdamW** (Adam normalises the scale
   away) and under SGD works exactly as a step bound: the graft moves at most `lr x clip`
   per step, so clip 1e-3 holds to nominal 1e-1.
3. **A per-group graft lr holds to nominal 3e-1 at x0.01** — i.e. while the graft's own
   lr is at or below 3e-3, the baseline ceiling. It moves the label on the axis, not the
   ceiling. (The #922 protocol classes this as a protection; reported under that label.)
4. **The #910 hinge as an auxiliary loss and the LUT temperature do nothing** at 120
   steps. The hinge does one thing at 600: against weight-decay drift it pulls the graft
   back (final 320/320 in 6/6) but not before probes dip to 293–318.
5. **The fragile direction is the output gain, not the LUT keys.** `result = LUT(key) x
   (1 + tanh(g))` — one Adam step of size lr on `g` moves a byte result near 255 by
   `255 x lr`, i.e. 2.5 at lr 1e-2, against a tolerance of 0.5. Scaling the gain to
   `1 + tanh(g)/255` (same function at g = 0) lifts the 120-step ceiling from 3e-3 to
   3e-2 on its own; additionally feeding operand lanes as byte/255 (with `W_key x 255`)
   lifts it to 1e-1. Normalising the lanes without the gain changes nothing. In the raw
   parameterisation the outcome tracks the size of the graft's parameter step against the
   basin half-width `0.5/255 = 2e-3`: of the genuine runs, 57/57 with a mean step <= 2e-4
   hold every probe and 0/54 with a mean step > 3e-2 end exact.
6. **Decoupled weight decay is a slow deterministic drift off the exact point**, and on
   the plateau nothing opposes it. It shrinks `W_key` by `lr x wd` per step, so the key
   for a sum near 255 is off by 0.5 after `0.5 / (255 x lr x wd)` steps: 196 steps at
   lr 1e-1. Measured with no reward gradient at all: first non-exact probe at step 200.
   With the reward gradient on (normalised parameterisation) the break still comes at
   `step x lr` between 11 and 18, and with weight decay set to 0 it does not come at all. Every 120-step "hold" above 1e-1 in the first table is inside
   that horizon, not past it. Decoupled weight decay is one of #910's three load-bearing
   ingredients; #910 ran 400 steps at lr <= 1e-3, where this drift is 50x too small to see.
7. **Both together raise the ceiling 100x.** Normalised lanes + gain with weight decay 0
   on the graft: 320/320 at every probe, 3/3 seeds, 600 steps, at 3e-2, 1e-1 and 3e-1,
   one lr for everything, no clip beyond the harness's global 1.0, gradient into the graft
   nonzero throughout. Baseline under the same test: 3e-3.

**Not established.** Horizons beyond 600 steps. Whether the normalised parameterisation
holds with the host fully trainable. The raw parameterisation with weight decay 0 (the
run was cut for time). Whether 3e-1 is limited by the graft or by the readout — at 1.0
the readout saturates before the graft is tested.

## E3.2 — the phrasing gap

Scripts `c4_min/_agent_rl_phrasing_gap2.py` (+ `_cv.py`), results
`_agent_rl_phrasing_gap2_results.json` (+ `_cv_results.json`). Operands are fed true
values throughout; with the correct op supplied the result is exact wherever the trigger
fires (120/120 for every mean-pooled read), so every miss below is the op/trigger head.

**Two corrections to the 64.2% run.** (a) Its augmentation set shared content words with
the held-out templates ("take ... away", "combined", "totals", "the same as", "exceed",
"below"). The new pool (130 templates, 20–24 per op) is a strict lexical hold-out: none of
the held-out templates' content words appears in it (asserted in the script). (b) The
held-out test has only **9 templates** (20 operand pairs each), so its score moves in
steps of a whole template. The leave-templates-out cross-validation over the pool
(6 folds; test templates and test magnitudes both unseen) is the number to trust.

**More paraphrase diversity, last-layer last-token read (what the earlier runs used):**
53/120 (2–3 per op) -> 99/120 (6–8 per op, lexical overlap) -> 99/120 (pool, strict
hold-out); 75.6% in CV.

**The read is the lever.** Mean over 3 seeds, held-out test (of 120) / CV full-inline %:

| read layer | last-token: held-out | last-token: CV | mean-pool: held-out | mean-pool: CV |
|---|---|---|---|---|
| 4 | 55.0 | 38.5 | **120.0** | 82.9 |
| 8 | 83.7 | 50.7 | 109.0 | **91.1** |
| 12 | 79.3 | 56.1 | 109.0 | 85.4 |
| 16 | 112.7 | 66.0 | 109.0 | 88.3 |
| 20 | 99.3 | 62.1 | 109.0 | 89.8 |
| 24 (last) | 99.0 | 75.6 | 89.0 | 81.0 |

Mean-pooling the tokens of a mid layer beats the last token of any layer by 15–50 points
in CV. Even the original 2–3-phrasings-per-op corpus reaches 89–98/120 with a mean-pooled
read at layers 4–20 (53/120 with the last-layer last-token read). Trigger recall is 120/120 and false triggers 0/40
for every mean-pooled read. The host is frozen: NLL drift is exactly 0.

**What is left in the CV (layer-8 mean-pool, 711/780 pooled = 91.2%, false triggers
0/132).** Per op: ADD 126/144, SUB 125/144, DIV 129/132, CMP_LT 109/120, CMP_EQ 114/120,
CMP_GT 108/120. 13 of the 130 templates account for all 69 misses, and 10 of those fail
on every held-out sample. They are the ones whose operative word has no close relative
left in training — "Raise {a} by {b}" (read as DIV), "Lower {a} by {b}" (as
CMP_LT), "outranks"/"undercuts" (as CMP_EQ), "comes after" (as CMP_LT) — and the two
story-form templates ("I had {a} apples and got {b} more", "I had {a} coins and spent
{b}"), which are mistaken for each other's op. Concatenating a second mean-pooled layer
(8 + 16) gives 717/780 (91.9%); adding the last-layer last-token state lowers it (88.3%).

**Unfrozen variants (number + host NLL drift on 40 native sentences, baseline NLL
3.7359).**

| variant | result | host NLL drift |
|---|---|---|
| frozen host, any read | as above | 0 (exact) |
| held-out test: layer-4 mean read, layers 2–3 unfrozen, lr 1e-5, 150 steps, 3 seeds | 120/120 -> 120/120 (already at ceiling) | −0.0010, +0.0002, +0.0001 |
| held-out test: last-layer last-token read, layers 22–23 unfrozen, lr 1e-5, 150 steps, 3 seeds | 99/120 -> 99/120 (no change) | +0.0041, +0.0030, +0.0018 |
| **CV: layer-8 mean read, layers 6–7 unfrozen, lr 5e-5, 150 steps, 6 folds** | **91.1% -> 94.0%** fold mean (732/780 pooled); per fold 132->132, 132->128, 120->125, 117->126, 97->113, 113->108 | mean −0.0046, range −0.0088 … +0.0001 |

Unfreezing the two layers under the read buys about 3 points in CV at a host NLL change
below 0.01 nats, but not uniformly: three folds improve, two get worse, one is unchanged
(one seed per fold). The earlier "+5 points at +0.146 NLL" used an 8-sentence NLL probe
and one 9-template test; it is not reproduced here (99 -> 99 at drift +0.002 to +0.004).

**Not closed.** 91% (frozen) to 94% (two layers unfrozen) on unseen templates, against
100% with the op supplied. All 130 + 9 templates were written by one author in one
sitting; the CV holds out templates, not authors or styles. Operand extraction (measured
closed in the earlier work) is not re-run under the mean-pooled read.

## E3.3 — stateful circuits beyond STORE -> LOAD+ADD

Script `c4_min/_agent_rl_stateful_circuit2.py`, results `_agent_rl_stateful2_results.json`
(19 runs).

**What the first stateful experiment did not test.** Its emission head was sharp and
fixed, so wrong bytes were never sampled and the gradient into the graft was 1e-17; and
routing was fully supervised before RL began. Both are removed here: every circuit
operation emits its byte through the #922 stochastic readout (3.3% wrong bytes per
evaluation at the start), **the sampled byte is what is written to the scratchpad**, so
one wrong sample mid-chain costs the episode, and two arms leave routing for RL to learn.

**The circuit.** Two exact byte slots; all arithmetic through the #910 LUT, one LUT
evaluation per operation: `STORE(slot,v)` (ALU SI), `ADDM(slot,v)` = load-modify-store
(ALU ADD, written back), `ADDQ(slot,v)` (ALU ADD, answered), `READ(slot)` (ALU LI).
320 episodes: 40 single-slot (the prior task), 80 two-slot with a named slot, 80
single-slot loops (STORE, 2–4 x ADDM, READ), 80 two-slot loops (two STOREs, 2–3 x ADDM on
named slots, READ of a named slot), 40 native multi-turn (never trigger). Up to 6 turns.
With oracle routing the circuit is 280/280 episode-exact and state-exact (greedy), and
sampled reward is 0.91. GRPO G=8 over 128 episodes per step, score function over every
sampled decision and byte, AdamW, weight decay 1e-4, global clip 1.0. Greedy probes on
all 320 episodes every 20 steps: final byte, **both slots after every turn**, the 320-row
LUT battery, routing.

| arm (3 seeds unless noted) | episode-exact | state-exact | LUT battery, min over probes | routing episodes | nonzero-grad steps |
|---|---|---|---|---|---|
| raw graft, one lr 1e-2 for everything (2 seeds) | 280 -> 169, 59 | -> 120, 28 | 271, 257 | 320 -> 153, 80 | 120/120 |
| raw graft lr 1e-2, router lr 1e-4 | 280 -> 280 (dips to 115, –, 212) | 280 | 252, 320, 277 | 320 | 120/120 |
| raw graft lr 3e-3, router lr 1e-4 | **280 at every probe** | 280 | **320** | 320 | 120/120 |
| normalised graft lr 1e-2, router lr 1e-4 | **280 at every probe** | 280 | **320** | 320 | 120/120 |
| normalised graft lr 1e-1, router lr 1e-4 | **280 at every probe** | 280 | **320** | 320 | 115–117/120 |
| normalised, router lr 1e-3, WEAK warm-start (3 supervised steps), 400 steps | 205/200/215 -> 280, **180**, 280 | -> 280, 120, 280 | 320 | 238/238/248 -> 320, **160**, 320 | 400/400 |
| normalised, router lr 1e-3, NO warm-start, 600 steps (2 seeds) | 0 -> 91, 91 | -> 40, 40 | 320 | 22/4 -> 40, 80 | 548–553/600 |

1. **The stateful circuit stays exact under RL with a genuine gradient**, including
   through 6-turn chains where sampled bytes are written back to memory: 280/280
   episode-exact and state-exact, LUT battery 320/320 at every probe, 9/9 runs across the
   three arms that put the graft at or below its E3.1 ceiling for its parameterisation
   (raw 3e-3; normalised 1e-2 and 1e-1).
2. **E3.1's ceiling carries over unchanged.** Raw graft at 1e-2: ends exact but the LUT
   battery dips to 252–277 and episodes to 115–212 mid-run in 2 of 3 seeds.
3. **One lr for everything breaks the router, not the circuit.** At 1e-2 on the router
   the routing policy collapses within 120 steps (320 -> 80–153 episodes routed
   correctly). The binding constraint in a stateful task is the routing policy's own
   stability.
4. **RL finishes a partly learned routing policy in 2 of 3 seeds, and does not learn it
   from scratch.** From 238–248/320 routed episodes, two seeds reach 320/320 and 280/280
   exact; one falls back to 160/320. With no warm-start, 600 steps reach only the
   single-slot task (40/40) and about half of the two-slot one (42/80), 0/80 on loops.
   The circuit itself is 320/320 at every probe in all five of these runs.

**Not tested.** More than two slots, chains longer than 6 turns, horizons past 600
steps, and routing from unseen phrasings (the routing texts here are templated and seen;
E3.2 is the phrasing test). The slot address is an exact integer gather with no gradient.
