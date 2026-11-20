# RL with byte-exact circuits — the three-extension campaign (2026-11-20)

Extends the measured #910/#914/#922 arc. Every number below is from a run in this
worktree (`rl/byteexact-use-extension`); scripts: `c4_min/_agent_rl_phrasing_gap.py`,
`c4_min/_agent_rl_stateful_circuit.py`, plus the #922 harness rerun
(`c4_min/_agent_graft_rl_variance_reduction.py`). Results JSONs sit beside the scripts.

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
