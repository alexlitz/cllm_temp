# INTERP_PROBING.md — probing for machine state across the three canonical min-flop models

**Analysis-only** (worktree `task-probe`). Golden `174ece66 / e50521f3 / 1c04c3fd`
untouched — every tool here is off the build path. Code: `analysis/interp_probe/`.
All accuracies are from real runs; splits are stated per record (rows AND programs).

## The three substrates and their DEPTH axes

| model | U (whole-model) | real "depth" axis probed | state encoding |
|---|---|---|---|
| **fp64-whole** (`Fp64WholeFullISAVM`) | 2,991 (663 datapath + 2,328 READ head; the brief's "567" is the core-only figure per `docs/FITS05B_WHOLEVAL_REPORT.md`) | per-op CELL construction depths (add 2 / mul 4 / div 7 / bitwise 3 / cmp 2 / shift 2) — one ladder per op family; depth d feature = the CUMULATIVE live-datapath state (all stage tensors at depths ≤ d) | ONE fp64 scalar per 32-bit value; DIV internally decomposes the divisor into 8 nibble dims; bitwise explodes to 32 bit dims |
| **fp32-limb** (`Fp32LimbFullISAVM`) | 4,719 | per-op cell depths (add 4 / mul 6 / div 2+32 rounds / bitwise 4 / cmp 3 / shift 3) | 2×16-bit half-scalars; div = MSB-first 32-round long division with running (q,rem) halves; NO nibble/bit decompose of the divisor |
| **fits-0.5B** (`_e2e_inline_bake_916.build_sparse('full')`, the #923 whole-ISA stack) | 28,265 (139-block sparse stack at hidden 2560) | the REAL residual stream: 139 blocks + final norm (depths 0..139), state token h[0,-1] per VM step, hooked byte-identical forward | NIBBLE-encoded registers (per-nibble value dims in a dedicated AX band; PC/SP/BP scalar value dims; op one-hot from `opcode-decode`); construction block map: opcode-decode 2, cmp 5-9, shifts 12-28, ALU add/sub 32-39, mul 40-47, log-sink div 48-134, ax-mux 135, dispatch 136, branch 137, fold 138 |

## State inventory (from the constructions)

* **fp64-whole**: PC/SP/BP/AX whole-scalar registers; opcode one-hot (40) after
  decode; per-op intermediates: ADD sum→mask; MUL 16-bit halves→3 half-products→
  low word; DIV (b−1) nibbles → log-keys → softmax1 reciprocal → q=a·recip →
  magic floor → ±1 correction; bitwise 32 operand bits + per-bit §593 products →
  recombine; CMP signed forms → 6 verdicts; SHL/SHR place-value scale → mask.
* **fp32-limb**: same registers as half-pairs; ADD lo-sum+carry→hi-fold→mask;
  MUL 4+4 byte limbs → 16 partials → 8 columns → 8 out-limbs → halves; DIV 32
  MSB-first rounds, each: dividend bit → rem shl1|bit → q shl1 → ge-compare →
  conditional subtract + q-bit; bitwise per-bit rounds; CMP eq/ge verdicts.
* **fits-0.5B**: residual dims carry PC_VAL/AX_VAL/SP_VAL/BP_VAL/HALTED value
  dims (read out by the driver via the `argmax_v 2·v·x−v²` requant), the AX
  nibble band (8 per-nibble value dims) written by the ALU/ax-mux blocks for the
  nibble-routed ops, opcode one-hot from block 2, and the KV/attention CAMs
  (register / code / mem / recip) that reconstruct state at the attention
  layers (blocks 1, code-cam, mem-cam, ls-recip-attn).

## Protocol

* **Linear probe** = multinomial logistic regression (sklearn lbfgs for the limb
  machines; full-batch Adam softmax-regression on GPU for fits — same estimator,
  140 depths × 8 vars × 2560 dims does not fit lbfgs' wall-clock).  Features are
  z-scored on train stats.  Two measured probe-training pitfalls are documented
  below (they change CONCLUSIONS if missed).
* **MLP probe** = 2-layer (in→512→K), minibatch Adam, early stop on an internal
  val split.
* **Splits**: PRIMARY = BY PROGRAM (train on programs A, test on disjoint
  programs B — a probe that memorizes one trajectory fails); CONTROL = random
  (same-program) split, reported so the generalization gap is explicit.
* **Baselines per record**: chance (1/K), test majority class, untrained linear
  readout (frozen random weights).
* **Deterministic construction-readout probe** (where the construction's own
  readout basis is known analytically, e.g. `argmax_v 2·v·x−v²`): fixed weights,
  no training — used to separate "information absent" from "probe training
  failed" (it does fail; see Misleading cases).
* Datasets: per-machine **operand sweeps** (40 groups × 200 random structured
  32-bit operand pairs; group = "program") and **mixed programs** (60 random
  straight-line programs run on the ACTUAL VM classes, 1,560 steps); fits = 118
  programs / 3,642 steps (16 op families × 6 sweeps + control-flow + random).
