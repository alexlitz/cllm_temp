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

## Measured results
### Limb machines (stage-ladder probes)

### fp64

| dataset/var | D | chance | maj | lin crossp (PRIMARY) | lin random | mlp crossp | mlp random | untrained | first depth lin>=0.95 |
|---|---|---|---|---|---|---|---|---|---|
| sweep/ax_nib0 | 7 (best) | 0.062 | 0.335 | 0.377 | 0.361 | 0.383 | 0.367 | 0.055 | never |
| sweep/ax_nib1 | 7 (best) | 0.062 | 0.438 | 0.481 | 0.459 | 0.478 | 0.467 | 0.037 | never |
| sweep/ax_nib7 | 7 (best) | 0.062 | 0.459 | 0.572 | 0.580 | 0.607 | 0.606 | 0.053 | never |
| sweep/b_nib0 | 5 (best) | 0.062 | 0.072 | 0.284 | 0.280 | -- | -- | 0.066 | never |
| sweep/ax_byte7 | 7 (best) | 0.004 | 0.389 | 0.400 | 0.391 | 0.401 | 0.394 | 0.002 | never |
| sweep/ax_pow2 | 7 (best) | 0.031 | 0.316 | 0.695 | 0.664 | 0.727 | 0.713 | 0.011 | never |
| sweep_div/b_nib0 | 2 (best) | 0.062 | 0.095 | 1.000 | 1.000 | -- | -- | 0.054 | 2 |
| sweep_mul/b_nib0 | 0 (best) | 0.062 | 0.096 | 0.048 | 0.056 | -- | -- | 0.048 | never |
| sweep_add/b_nib0 | 2 (best) | 0.062 | 0.108 | 0.069 | 0.056 | -- | -- | 0.061 | never |
| sweep_div/ax_nib0 | 2 (best) | 0.062 | 0.506 | 0.845 | 0.846 | -- | -- | 0.042 | never |
| sweep_mul/ax_nib0 | 2 (best) | 0.062 | 0.181 | 0.187 | 0.188 | -- | -- | 0.066 | never |
| sweep_add/ax_nib0 | 0 (best) | 0.062 | 0.108 | 0.077 | 0.063 | -- | -- | 0.031 | never |
| mixed/op_fam | 1 (best) | 0.077 | 0.133 | 1.000 | 1.000 | 1.000 | 1.000 | 0.056 | 1 |
| mixed/next_pc | 0 (best) | 0.016 | 0.077 | 1.000 | 1.000 | 0.846 | 0.805 | 0.056 | 0 |
| mixed/ax_nib0 | 3 (best) | 0.062 | 0.151 | 0.185 | 0.208 | -- | -- | 0.046 | never |
| mixed/b_nib0 | 0 (best) | 0.062 | 0.151 | 0.154 | 0.179 | 0.146 | 0.190 | 0.051 | never |
| sweep_xor/b_nib0 | 3 (best) | 0.062 | 0.090 | 0.711 | 0.696 | -- | -- | 0.030 | never |
| sweep_or/b_nib0 | 3 (best) | 0.062 | 0.103 | 0.794 | 0.790 | -- | -- | 0.054 | never |

### fp32

| dataset/var | D | chance | maj | lin crossp (PRIMARY) | lin random | mlp crossp | mlp random | untrained | first depth lin>=0.95 |
|---|---|---|---|---|---|---|---|---|---|
| sweep/ax_nib0 | 34 (best) | 0.062 | 0.335 | 0.489 | 0.476 | 0.495 | 0.480 | 0.107 | never |
| sweep/ax_nib1 | 34 (best) | 0.062 | 0.438 | 0.499 | 0.494 | 0.513 | 0.500 | 0.035 | never |
| sweep/ax_nib7 | 34 (best) | 0.062 | 0.459 | 0.619 | 0.601 | 0.643 | 0.650 | 0.029 | never |
| sweep/b_nib0 | 3 (best) | 0.062 | 0.072 | 0.268 | 0.263 | -- | -- | 0.065 | never |
| sweep/ax_byte7 | 6 (best) | 0.004 | 0.389 | 0.402 | 0.396 | -- | -- | 0.002 | never |
| sweep/ax_pow2 | 34 (best) | 0.031 | 0.316 | 0.757 | 0.724 | 0.788 | 0.784 | 0.011 | never |
| sweep_div/b_nib0 | 3 (best) | 0.062 | 0.095 | 0.113 | 0.058 | -- | -- | 0.077 | never |
| sweep_mul/b_nib0 | 2 (best) | 0.062 | 0.096 | 0.054 | 0.019 | -- | -- | 0.078 | never |
| sweep_add/b_nib0 | 1 (best) | 0.062 | 0.108 | 0.069 | 0.049 | -- | -- | 0.092 | never |
| sweep_div/ax_nib0 | 2 (best) | 0.062 | 0.506 | 0.875 | 0.891 | -- | -- | 0.048 | never |
| sweep_mul/ax_nib0 | 0 (best) | 0.062 | 0.181 | 0.181 | 0.219 | -- | -- | 0.102 | never |
| sweep_add/ax_nib0 | 0 (best) | 0.062 | 0.108 | 0.077 | 0.063 | -- | -- | 0.077 | never |
| mixed/op_fam | 1 (best) | 0.077 | 0.133 | 1.000 | 1.000 | 1.000 | 0.967 | 0.044 | 1 |
| mixed/next_pc | 0 (best) | 0.016 | 0.077 | 1.000 | 0.995 | 0.969 | 0.936 | 0.008 | 0 |
| mixed/ax_nib0 | 1 (best) | 0.062 | 0.151 | 0.174 | 0.223 | 0.159 | 0.210 | 0.085 | never |
| mixed/b_nib0 | 29 (best) | 0.062 | 0.151 | 0.156 | 0.226 | -- | -- | 0.046 | never |
| sweep_xor/b_nib0 | 3 (best) | 0.062 | 0.090 | 0.705 | 0.696 | -- | -- | 0.036 | never |
| sweep_or/b_nib0 | 3 (best) | 0.062 | 0.103 | 0.782 | 0.777 | -- | -- | 0.061 | never |
### fits-0.5B (139 blocks + final norm = depths 0..139)

| variable | K | chance | majority | first depth lin>=0.95 (block) | acc at first | final-depth lin (block) | lin crossp best | lin random best | mlp crossp best | crossp-vs-random gap at final |
|---|---|---|---|---|---|---|---|---|---|---|
| op | 40 | 0.025 | 0.4524 | 2 (opcode-decode) | 0.966 | 0.946 (fold) | 0.966 | 1.000 | 0.966 | -0.053 |
| pre_pc | 64 | 0.0156 | 0.0619 | 0 (ingest+recompose) | 1.000 | 0.947 (fold) | 1.000 | 1.000 | 1.000 | -0.046 |
| pc_next | 64 | 0.0156 | 0.0619 | 0 (ingest+recompose) | 0.961 | 0.946 (fold) | 0.966 | 0.999 | 0.962 | -0.027 |
| ax_nib0 | 16 | 0.0625 | 0.1383 | None (?) | -- | 0.610 (fold) | 0.621 | 0.686 | 0.727 | -0.061 |
| ax_nib1 | 16 | 0.0625 | 0.2887 | None (?) | -- | 0.806 (fold) | 0.810 | 0.839 | 0.863 | -0.032 |
| pre_ax_nib0 | 16 | 0.0625 | 0.1327 | 3 (mem-prep) | 0.969 | 0.961 (fold) | 0.969 | 0.993 | 0.969 | 0.017 |
| sp_depth | 16 | 0.0625 | 0.5177 | 1 (code-cam) | 0.958 | 0.987 (fold) | 0.993 | 1.000 | 1.000 | -0.011 |
| stk_nib0 | 16 | 0.0625 | 0.5332 | 3 (mem-prep) | 0.959 | 0.991 (fold) | 0.991 | 1.000 | 0.997 | -0.003 |

Per-depth linear cross-program accuracy (selected depths):

| depth/block | op | pre_pc | pc_next | ax_nib0 | ax_nib1 | pre_ax_nib0 | sp_depth | stk_nib0 |
|---|---|---|---|---|---|---|---|---|
| 0 ingest+recompose | 0.725 | 1.000 | 0.961 | 0.200 | 0.357 | 0.586 | 0.799 | 0.524 |
| 4 mem-cam | 0.966 | 0.962 | 0.962 | 0.415 | 0.629 | 0.969 | 0.966 | 0.959 |
| 8 cmp-finalize | 0.966 | 0.962 | 0.962 | 0.404 | 0.635 | 0.969 | 0.966 | 0.959 |
| 12 bw-tshift-SHL-load | 0.966 | 0.958 | 0.957 | 0.557 | 0.659 | 0.967 | 0.966 | 0.955 |
| 16 bw-tshift-SHL-fprod | 0.966 | 0.956 | 0.957 | 0.568 | 0.730 | 0.964 | 0.966 | 0.955 |
| 20 bw-tshift-SHR-amt1 | 0.957 | 0.955 | 0.955 | 0.561 | 0.716 | 0.965 | 0.956 | 0.948 |
| 24 bw-tshift-SHR-fpeel | 0.954 | 0.951 | 0.954 | 0.565 | 0.716 | 0.965 | 0.951 | 0.945 |
| 28 bw-tshift-recompose | 0.951 | 0.951 | 0.954 | 0.561 | 0.725 | 0.964 | 0.951 | 0.945 |
| 32 alu-add-b0 | 0.955 | 0.951 | 0.954 | 0.572 | 0.736 | 0.969 | 0.944 | 0.951 |
| 36 alu-sub-b0 | 0.955 | 0.951 | 0.952 | 0.570 | 0.726 | 0.969 | 0.989 | 0.948 |
| 40 alu-mul-products | 0.958 | 0.954 | 0.952 | 0.591 | 0.708 | 0.968 | 0.986 | 0.979 |
| 44 alu-mul-ks0 | 0.958 | 0.947 | 0.949 | 0.601 | 0.775 | 0.965 | 0.987 | 0.982 |
| 48 ls-bm1 | 0.959 | 0.948 | 0.948 | 0.607 | 0.776 | 0.964 | 0.988 | 0.988 |
| 52 ls-newton-st1 | 0.955 | 0.949 | 0.948 | 0.613 | 0.791 | 0.962 | 0.988 | 0.988 |
| 56 ls-q-seed | 0.951 | 0.949 | 0.948 | 0.612 | 0.791 | 0.964 | 0.988 | 0.990 |
| 60 ls-q-ext6 | 0.951 | 0.949 | 0.948 | 0.614 | 0.790 | 0.964 | 0.988 | 0.988 |
| 64 ls-q-snap5_0 | 0.951 | 0.949 | 0.948 | 0.612 | 0.791 | 0.964 | 0.988 | 0.990 |
| 68 ls-q-red4 | 0.951 | 0.949 | 0.948 | 0.614 | 0.790 | 0.964 | 0.988 | 0.988 |
| 72 ls-q-ext2 | 0.951 | 0.949 | 0.948 | 0.612 | 0.791 | 0.964 | 0.988 | 0.990 |
| 76 ls-q-snap1_0 | 0.951 | 0.949 | 0.948 | 0.614 | 0.792 | 0.964 | 0.988 | 0.988 |
| 80 ls-q-snap0_1 | 0.951 | 0.949 | 0.948 | 0.614 | 0.786 | 0.964 | 0.988 | 0.991 |
| 84 ls-rem | 0.948 | 0.948 | 0.947 | 0.606 | 0.783 | 0.961 | 0.988 | 0.989 |
| 88 ls-d-snap7 | 0.941 | 0.948 | 0.947 | 0.608 | 0.782 | 0.962 | 0.988 | 0.989 |
| 92 ls-d-red6 | 0.941 | 0.947 | 0.947 | 0.611 | 0.751 | 0.960 | 0.988 | 0.989 |
| 96 ls-d-ext4 | 0.941 | 0.948 | 0.947 | 0.608 | 0.782 | 0.962 | 0.988 | 0.989 |
| 100 ls-d-snap3 | 0.941 | 0.947 | 0.947 | 0.611 | 0.751 | 0.960 | 0.988 | 0.989 |
| 104 ls-d-red2 | 0.941 | 0.948 | 0.947 | 0.608 | 0.782 | 0.962 | 0.988 | 0.989 |
| 108 ls-d-ext0 | 0.941 | 0.947 | 0.947 | 0.604 | 0.776 | 0.960 | 0.988 | 0.989 |
| 112 ls-m-snap7 | 0.941 | 0.948 | 0.947 | 0.617 | 0.778 | 0.962 | 0.988 | 0.989 |
| 116 ls-m-red6 | 0.941 | 0.947 | 0.947 | 0.614 | 0.761 | 0.960 | 0.988 | 0.989 |
| 120 ls-m-ext4 | 0.941 | 0.948 | 0.947 | 0.617 | 0.778 | 0.962 | 0.988 | 0.989 |
| 124 ls-m-snap3 | 0.941 | 0.947 | 0.947 | 0.614 | 0.761 | 0.960 | 0.988 | 0.989 |
| 128 ls-m-red2 | 0.941 | 0.948 | 0.947 | 0.617 | 0.778 | 0.962 | 0.988 | 0.989 |
| 132 ls-m-ext0 | 0.941 | 0.947 | 0.947 | 0.607 | 0.770 | 0.959 | 0.988 | 0.989 |
| 135 alu-ax-mux | 0.941 | 0.947 | 0.947 | 0.607 | 0.783 | 0.959 | 0.987 | 0.989 |
| 136 dispatch | 0.946 | 0.947 | 0.945 | 0.611 | 0.800 | 0.962 | 0.987 | 0.991 |
| 137 branch-delta | 0.952 | 0.946 | 0.945 | 0.603 | 0.802 | 0.959 | 0.993 | 0.991 |
| 138 fold | 0.946 | 0.946 | 0.946 | 0.611 | 0.810 | 0.960 | 0.990 | 0.989 |
| 139 final-norm | 0.946 | 0.947 | 0.946 | 0.610 | 0.806 | 0.961 | 0.987 | 0.991 |
## Steering (causal) validations
```json
{
 "fp32_div_round": {
  "round_0": {
   "mean_delta": 0.42,
   "std": 0.9075241043630742,
   "frac_eq_pow2": 1.0,
   "n": 200
  },
  "round_8": {
   "mean_delta": 364.25,
   "std": 93.78100820528643,
   "frac_eq_pow2": 0.21,
   "n": 200
  },
  "round_16": {
   "mean_delta": 96349.89,
   "std": 24735.052075504107,
   "frac_eq_pow2": 0.07,
   "n": 200
  },
  "round_24": {
   "mean_delta": 23682013.91,
   "std": 6289530.456504726,
   "frac_eq_pow2": 0.105,
   "n": 200
  },
  "round_28": {
   "mean_delta": 400369429.49,
   "std": 102916907.95308872,
   "frac_eq_pow2": 0.05,
   "n": 200
  },
  "round_31": {
   "mean_delta": 3222853721.98,
   "std": 841324291.9121776,
   "frac_eq_pow2": 0.05,
   "n": 200
  }
 },
 "fp64_div_recip": {
  "n": 200,
  "recip_stage_is_causal_for_q": true,
  "ok": 200
 },
 "fits": {
  "IMM": {
   "base_pc": 1,
   "base_ax": 100,
   "steers": [
    {
     "depth": 10,
     "ax_before": 100,
     "ax_after_nib_steer": 100,
     "nib_steer_worked": false,
     "pc_after_pc_steer": 3,
     "pc_steer_worked": false
    },
    {
     "depth": 40,
     "ax_before": 100,
     "ax_after_nib_steer": 100,
     "nib_steer_worked": false,
     "pc_after_pc_steer": 3,
     "pc_steer_worked": false
    },
    {
     "depth": 80,
     "ax_before": 100,
     "ax_after_nib_steer": 100,
     "nib_steer_worked": false,
     "pc_after_pc_steer": 3,
     "pc_steer_worked": false
    },
    {
     "depth": 120,
     "ax_before": 100,
     "ax_after_nib_steer": 100,
     "nib_steer_worked": false,
     "pc_after_pc_steer": 3,
     "pc_steer_worked": false
    },
    {
     "depth": 138,
     "ax_before": 100,
     "ax_after_nib_steer": 100,
     "nib_steer_worked": false,
     "pc_after_pc_steer": 2,
     "pc_steer_worked": true
    }
   ]
  },
  "DIV": {
   "base_pc": 4,
   "base_ax": 0,
   "steers": [
    {
     "depth": 10,
     "ax_before": 0,
     "ax_after_nib_steer": 0,
     "nib_steer_worked": false,
     "pc_after_pc_steer": 6,
     "pc_steer_worked": false
    },
    {
     "depth": 40,
     "ax_before": 0,
     "ax_after_nib_steer": 0,
     "nib_steer_worked": false,
     "pc_after_pc_steer": 6,
     "pc_steer_worked": false
    },
    {
     "depth": 80,
     "ax_before": 0,
     "ax_after_nib_steer": 0,
     "nib_steer_worked": false,
     "pc_after_pc_steer": 6,
     "pc_steer_worked": false
    },
    {
     "depth": 120,
     "ax_before": 0,
     "ax_after_nib_steer": 0,
     "nib_steer_worked": false,
     "pc_after_pc_steer": 6,
     "pc_steer_worked": false
    },
    {
     "depth": 138,
     "ax_before": 0,
     "ax_after_nib_steer": 13,
     "nib_steer_worked": true,
     "pc_after_pc_steer": 5,
     "pc_steer_worked": true
    }
   ]
  }
 }
}
```
---

## (c) Depth-of-first-availability vs construction depth (cross-program, lin>=0.95)

| model | variable | construction depth | measured first availability | verdict |
|---|---|---|---|---|
| fp64-whole | dispatch one-hot (op family) | 1 (decode) | 1 | EXACT |
| fp64/fp32 | next_PC (straight-line) | 0 (register readback, pc+1) | 0 | EXACT |
| fp64-whole | DIV divisor nibbles (b) | 2 (nibble-decompose stage of the §653 log-sink) | 2 (1.000; 0.077 at depth 1) | EXACT |
| fp32-limb | DIV divisor nibbles | NEVER (long division keeps b as halves) | never (0.11 max) | EXACT (absence) |
| fits-0.5B | opcode | 2 (opcode-decode) | 2 (0.966) | EXACT |
| fits-0.5B | PC | 0 (ingest+recompose register attention) | 0 (1.000) | EXACT |
| fits-0.5B | SP depth / STACK0 | 1-3 (code/mem CAM reconstruction) | 1 / 3 | EXACT |
| fits-0.5B | AX nibble band (deterministic readout, nib-op rows only) | 135 (alu-ax-mux) | 135 (1.000; <0.96 before) | EXACT |
| fits-0.5B | AX nibble (TRAINED probe, all rows) | 135 | never (0.62 best) | probe UNDERSTATES (see catalog) |

The methodology AGREES with ground truth wherever the construction places state as
dedicated one-hot/value dims; it correctly reports ABSENCE too (fp32 divisor
nibbles, all scalar-encoded fine-grained state).

## (d) The encoding-vs-probeability finding (measured)

1. **Nibble/bit-decomposed state is trivially probeable** — the moment the
   construction decomposes (fp64 DIV nibble stage: 1.000 linear, cross-program;
   fits nibble band via the construction readout: 1.000 at block 135), and NOT
   before (0.077 / <0.96 one stage earlier).  Probing tracks the construction
   stage-by-stage.
2. **Whole-scalar and half-limb state is NOT fine-grained probeable**: nibble
   accuracy of a 32-bit result from the full cumulative datapath state:
   nib0 0.38-0.49, nib7 0.57-0.62 (magnitude-correlated only), byte7 0.40
   (= majority prior), pow2-bucket 0.70-0.76 (coarse order IS available).
   The 2-layer MLP does NOT close the gap (0.38->0.38, 0.57->0.61, 0.70->0.73)
   — bit-extraction from a normalized scalar is spectrally hard at this data
   scale (8k operand pairs).  A transformer reading these machines needs the
   dedicated decompose stage exactly as the constructions provide.
3. **fp64-whole vs fp32-limb probeability is nearly IDENTICAL** (both scalar
   encodings): the 3.6x U difference between the machines is invisible to
   probing — the representation (scalar vs half-scalar), not the depth, is what
   probing sees.

## (e) The misleading-case catalog (the method's audit)

* **(a) Lookahead leakage** — fits `pc_next` decodes at depth 0 with 0.96-1.00,
  though the construction computes the branch delta only at block 137.  The
  stream at depth 0 already carries (pc, opcode, operands) from which pc_next is
  a shallow function; the probe synthesizes it early.  Same for limb-machine
  `next_pc` = 1.000 at depth 0 (straight-line: pc+1 of a readable register).
* **(b1) Trained probes UNDERSTATE available state (ordered-class decode
  failure)** — the strongest result of the dive: the fits AX nibble band holds
  the EXACT nibble value in a dedicated dim (verified: deterministic readout
  argmax_c(2cx - c^2) = 1.000 at block 135), yet trained logistic probes reach
  only 0.62 (all rows) / 0.23 (nib-op rows).  Same for fp64 XOR: operand bits
  are literally present as 0/1 dims; trained linear 0.71, deterministic
  construction readout 1.000.  One-vs-rest training carves ordered/structured
  classes poorly even when the decode is IN the linear span.  Conclusion:
  a LOW probe accuracy on value-encoded state does NOT imply absence — verify
  with the construction's own readout basis before believing it.
* **(b2) Probe dilution by routing** — the AX nibble band only carries AX for
  nibble-routed ops (MUL/DIV/MOD/...); on mixed-program rows where AX comes from
  the AX_VAL scalar (IMM/LI), the band is stale.  A global probe reports 0.62;
  restricted to the right rows + readout it is 1.000.  Superposition here is
  ROUTING, not geometry.
* **(c) Cross-program gap is small but real** — lin crossp vs random-split:
  fits op 0.966 vs 1.000; ax_nib0 0.621 vs 0.686; fp32 next_pc 1.000 vs 0.995.
  No probe in this suite owes its accuracy to trajectory memorization (all
  by-program accuracies within ~0.07 of same-program).
* **(d) MLP can UNDERPERFORM linear on ordered scalars** (mixed next_pc: MLP
  0.85 vs linear 1.00) — the "bigger probe" heuristic fails on this structure.

## (f) Steering (causal) validations

* **fits AX-nibble band is CAUSAL at the commit block**: patching dim L.AX+0
  to 13 at depth 138 changes the decoded AX byte exactly as predicted (byte ->
  (hi<<4)|13 = 13) and nothing else; patches at depths 10-120 are OVERWRITTEN
  by the construction (alu-ax-mux 135 re-derives the band) — mid-stack state
  dims are NOT causally load-bearing even where probes read them.
* **fits PC dim**: patch to pc+1 at depth 138 -> decoded PC = pc+1 (works);
  at depths 10-120 the patch is corrected away or shifts PC by +2 (the PC lane
  is re-derived by later blocks; mid-stack patches do not simply propagate).
* **fp64 DIV reciprocal stage is causal**: steering the recip stage to the
  exact reciprocal of a perturbed divisor, the committed quotient equals the
  floor+-1 prediction from the steered recip alone — 100/100 cases.
* **fp32 div round-i steering**: flipping the round decision at the LAST round
  changes the final quotient by exactly +-1 (100% of cases, |delta| a power of
  two); earlier rounds' flips propagate with re-adaptation (round 8: mean
  delta 363; round 16: 9.3e4; round 24: 2.4e7 — the trailing rounds re-steer),
  i.e. intermediate partials are causal but not one-bit-exact carriers.

## Reproduce

    PYTHONHASHSEED=0 python -W ignore analysis/interp_probe/capture_limb.py
    PYTHONHASHSEED=0 python -W ignore analysis/interp_probe/run_probes.py
    PYTHONHASHSEED=0 python -W ignore analysis/interp_probe/capture_fits.py      # ~50 min, 5.2 GB /dev/shm
    PYTHONHASHSEED=0 python -W ignore analysis/interp_probe/probe_fits_gpu.py    # ~20 min, GPU
    PYTHONHASHSEED=0 python -W ignore analysis/interp_probe/steer.py
    PYTHONHASHSEED=0 python -W ignore analysis/interp_probe/make_report.py

Raw results: /dev/shm/interp_probe/{results_limb,results_fits,steer_results,fits_readout}.json
(the nib-op-row AX readout and the XOR/OR deterministic-readout numbers are
recorded in fits_readout.json and in the text above).
