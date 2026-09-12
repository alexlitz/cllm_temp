# GRAFT + UNPROTECTED RL on the UPDATED (post-RoPE) min-flop construction

Branch `task-rl` (off `2c791e92`). Harness: `c4_min/_agent_graft_rope_rl.py`.
Host: stock **Qwen2.5-0.5B-Instruct** (494.03M params), fp32, cuda:0.
Every number below is from a real run logged in `_logs_rl/` (full run:
`full_run2.log`, 519.5 s, PEAK RSS 6.76 GB; quick smoke: `quick.log`).

## What was grafted

The #914 op set (ADD/SUB/CMP_LT/CMP_EQ/CMP_GT/LI/SI/DIV, same feature
lanes, same `construct_byte_exact` W_key rows), whose RESULT read-out is
the **current canonical min-flop READ head** — the thing the model was
converted onto after softmax1+ALiBi was retired:

* NORMAL softmax (not softmax1) with a BOS 0-logit sink,
* RoPE binary-distance keys (`c4_min/nibble_rope.rope_encoding(v+1)`,
  theta_k = 2^k; self-score == SCALE exactly; SCALE=60, select gap >= 31),
* the compact 8-bit value band (8 lanes, hard-select reads at weight ~1),
* a differentiable GAMMA=200 k->rotary-query bridge (W_key -> query ->
  W_q (identity-init) -> softmax READ -> 8 bits -> byte).

Wiring ablations (unchanged from #914): **shared** (RESULT spliced into
host residual dim H-1), **decoupled** (private RESULT capture, SCALE=60),
**split** (private lane + SCALE=120 wider basin). n_freqs=13 (split: 9).

## Pre-RL gate: byte-exact BEFORE any RL

| arch | construction byte-exact | min bit margin | host graft-off vs stock |
|---|---|---|---|
| shared    | **320/320** (per-op 40/40 x 8) | 0.5000 | max\|diff\| = 0.00e+00 |
| decoupled | **320/320** | 0.5000 | 0.00e+00 |
| split     | **320/320** | 0.5000 | 0.00e+00 |

## UNPROTECTED RL (GRPO, group_n=8, reward BS=320, AdamW, no freeze /
no lr-cap / no mask / no stop-grad; `requires_grad` asserted True; host
chat LM loss always present; 120 steps; byte-exact probed DURING updates)

| regime | lr | byte-exact after | reward | routing acc | graft drift | max RL grad->graft |
|---|---|---|---|---|---|---|
| shared/agnostic    | 3e-3 | 320/320 | – | 1.000 | 2.1e-04 | ~0 |
| shared/**reward**  | 3e-3 | **320/320** | 0.978 | 1.000 | 2.1e-04 | 2.5e-09 |
| shared/agnostic    | 1e-2 | **72/320** | – | 0.225 | 5.3e-01 | ~1e2 |
| shared/reward      | 1e-2 | **59/320** | 0.179 | 0.184 | 9.8e-01 | 1.2e18 |
| shared/agnostic    | 3e-2 | **91/320** | – | 0.284 | 1.3e+00 | inf |
| shared/reward      | 3e-2 | **106/320 (NaN blowup)** | 0.154 | 0.153 | nan | inf |
| decoupled/agnostic | 3e-3–3e-2 | 320/320 x3 | – | 1.000 | 0.0 | 0.0 |
| decoupled/reward   | 3e-3 | **320/320** | 0.978 | 1.000 | 2.1e-04 | ~1e-9 |
| decoupled/reward   | 1e-2 | **320/320** | 0.991 | 1.000 | 7.3e-04 | |
| decoupled/reward   | 3e-2 | **320/320** | 0.996 | 1.000 | 2.1e-03 | |
| split/agnostic     | 3e-3–3e-2 | 320/320 x3 | – | 1.000 | 0.0 | 0.0 |
| split/reward       | 3e-3 | **320/320** | 0.978 | 1.000 | 1.9e-04 | |
| split/reward       | 1e-2 | **320/320** | 0.988 | 1.000 | 6.4e-04 | |
| split/reward       | 3e-2 | **320/320** | 0.999 | 1.000 | 1.9e-03 | |

**Survival verdict** — identical shape to #914 on the NEW construction:
SHARED survives only at lr 3e-3 and breaks (320 -> 59-106) at 1e-2/3e-2
(the lr3e-2 reward arm explodes to NaN — inf PG grad -> Adam NaN); DECOUPLED
and SPLIT hold 320/320 at every lr tested, with reward climbing to
0.996-0.999 and graft drift <= 2.1e-3.

## Plateau mechanism on the RoPE construction

PG gradient into the graft evaluated AT the byte-exact optimum
(9 measurements across archs x lrs):

* total max = **1.9e-11**, `W_key` = **exactly 0.0**, `W_q` max 1.9e-11
  (split, SCALE=120: 1.3e-17–1.8e-17).

Same saturated plateau as #914's temp-T LUT (~1e-10): at the optimum the
policy is fully concentrated, advantage ~0, and the softmax READ is
saturated, so RL has essentially no signal into the graft weights. The
RoPE re-parameterization (SCALE instead of LUT temperature) did NOT
change the mechanism.

## Useful-training probes (decoupled)

**P1 — can reward MOVE an off-plateau component?** `w_read` init 0.5
(unconcentrated policy), lr 1e-4, 120 steps: `w_read` 0.500 -> **0.513**,
reward ~0.45-0.47 (weakly rising then flat), routing acc 1.000 throughout
(argmax is already right), byte-exact **holds 320/320**. So reward CAN
nudge a live readout parameter without breaking byte-exactness — but the
movement is tiny (the plateau pulls everything to a stop once the policy
concentrates).

**P2 — W_q perturbed inside vs outside the plateau** (reward RL, lr 1e-3):

| sigma | post-perturb | after RL | recovered | drift |
|---|---|---|---|---|
| 0.01  | 320/320 | 320/320 | yes (never left) | 2.7e-01 |
| 0.05  | 320/320 | 320/320 | yes (never left) | 1.3e+00 |
| 0.20  | 306/320 (95.6%) | 306/320, reward 0.92 flat | **NO** | 5.2e+00 |

Inside the basin (sigma <= 0.05) the READ head's saturation absorbs the
perturbation and RL changes nothing. Outside it (sigma 0.2) reward RL
does NOT recover byte-exactness — the 14 broken samples stay broken, drift
only creeps 5.29 -> 5.24. The plateau is a one-way ratchet: it protects
byte-exactness but also blocks repair.

## Harness fixes made over the dead agent's file

1. `self.grid` plain tensor -> `register_buffer` (CUDA device bug).
2. `W_q.T.to(q.dtype)` self-reference UnboundLocalError -> `q_rot.dtype`.
3. host0 tempfiles `/tmp` -> `_logs_rl` (the /tmp quota hazard).
4. NaN/inf logits detection: bails the regime with `exploded=True`
   (a measured UNPROTECTED failure, not a crash).
5. **pristine-host restore per arch + P1/P2** — the first full run showed
   the lr3e-2 shared explosion NaN-ing the shared `host` object and
   silently poisoning every later arch (all decoupled/split reward arms
   "NaN at step 2" was that artifact, not a real result; the clean rerun
   in `full_run2.log` is authoritative).

## Comparison to the #914 baseline

#914 (temp-T softmax-LUT graft): shared broke 320 -> 32-92 under RL,
decoupled/split held 320/320, PG grad at optimum ~1e-10, variance
reduction not the lever. The updated RoPE-era construction reproduces
every one of those findings (survival shape, plateau magnitude, probe
behavior) — the conversion off softmax1+ALiBi changed the parameterization
but not the RL phenomenology.

Baseline RE-RUN (cheap quick check of the old harness on the same host,
`_logs_rl/old_unprotected_quick.log`, 45 s): construction 128/128, its
verdict = decoupled/reward + decoupled/agnostic hold at 3e-3, shared
breaks already at 3e-3 in that quick config ("B_more_robust", reward
alignment does not lift the break). Same ordering; the updated graft is
strictly more robust on the shared arm (holds 3e-3 at full 120 steps).
