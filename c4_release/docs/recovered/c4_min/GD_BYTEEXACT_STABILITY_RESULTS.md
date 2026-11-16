# Is the hand-authored byte-exact transformer VM a GD attractor or a knife-edge?

**Experiment:** does low-LR gradient descent, aimed at "compute the correct
traces," PRESERVE or BREAK the byte-exactness of the hand-authored min-param
transformer VM?

**Verdict (measured): FRAGILE — a knife-edge, not a trainable attractor.** Every
realistic GD step (Adam or SGD, LR 1e-4 / 1e-5 / 1e-6, either loss) breaks
byte-exactness on the FIRST update, and in the un-clipped case diverges the
recurrent forward to NaN on step 1. Byte-exactness survives only when the
effective per-step weight update is driven down to **~1e-15 relative**, at which
point GD makes essentially zero progress (the loss is frozen). The stable-LR
threshold is therefore astronomically small — GD walks off the byte-exact
solution immediately.

All numbers below are **MEASURED** unless explicitly labelled *(analytic)* or
*(projected)*. Script: `c4_min/_agent_gd_byteexact_stability.py`. Raw log +
`_agent_gd_byteexact_stability_results.json`. Golden `174ece66` untouched
(in-memory weight copy only; nothing on disk written). Peak RSS 1.47 GB.

---

## 1. Setup

* **Model (lean / OOM-safe):** `c4_min` `LoopCompilerMachine`
  (`nibble_fetch_dedup.py`) — a transformer whose **weights ARE a C compiler +
  VM**. `D=384`, `22 blocks`, **26,058,325 params (~104 MB fp32)**, peak RSS
  1.47 GB. It genuinely computes the trace: one recurrent forward per VM step, a
  per-band requantize snap between steps, a per-step head decode of the OUT/AX
  value. Built in memory from the weight-baking code — **no saved model file
  exists to overwrite**, so the golden is untouched by construction.
* **Trace dataset:** 5 C expressions, teacher-forced against the GOLDEN per-step
  decoded value (so the target is exactly "reproduce the authored byte-exact
  trace"). `7+8+9→24` (142 steps), `2+3+4+5→14` (196), `2*3*4*5→120` (193),
  `1+2+3+4+5+6→21` (304), `9*1*1*1→9` (193). **Total 1,028 teacher-forced decode
  steps.** Each step: (golden requantized input state) → block stack → head
  decode.
* **Head decode (the decision surface):** `logit[v] = 2·v·x − v²` over
  `v ∈ {0..255}`, `argmax = round(x)` where `x` is the OUT-band residual.
  Differentiable in the weights; this is what GD trains on.
* **Two losses.** (1) **Cross-entropy** on the head decode — the natural
  "correct traces" proxy, POSITIVE at W0. (2) **Margin/hinge**
  `mean · max(0, m − (correct − best_wrong))`, `m=2`.
* **Optimizers / LR:** Adam & SGD; LR 1e-4 / 1e-5 / 1e-6 (Phase A); a clipped
  effective-step probe (Phase B). Up to 200 GD steps/run.

---

## 2. The honest starting point at W0 (MEASURED — NOT "loss ≈ 0")

| quantity | value |
|---|---|
| byte-exact decode accuracy at W0 | **100.0000%** (== 100% by construction) |
| **cross-entropy loss at W0** | **0.497896  (POSITIVE, not ~0)** |
| margin/hinge(m=2) loss at W0 | 1.001366 |
| head-decode margin (correct − best_wrong): min | **0.916504** |
| … p1 / mean / max | 0.942871 / 0.998634 / **1.000015** |
| worst requant-snap band residue (dist to the 0.5 snap tie) | 0.151 (→ safety margin 0.349) |
| **max \|weight\| in the authored model** | **1.671e7** |

**Why W0 is NOT a loss minimum (the crux the user flagged):** the head wins the
argmax byte-exactly, but with a FINITE margin. At a clean integer OUT band `x=c`
the margin to `c±1` is *(analytic)* exactly **1.0**, yet a softmax over 256 tokens
with a top-margin of 1 gives `p_correct = 0.564`, so `CE = −log p = 0.573 > 0`
*(analytic)*. Empirically over the whole trace set the CE is **0.498 > 0**.
**GD therefore actively DESCENDS from W0** (it can always sharpen the finite
margins) — this is a "does descending the positive loss break byte-exactness?"
test, NOT a "stability at a minimum" test.

---

## 3. Phase A — the requested LR sweep (Adam + SGD, LR 1e-4/1e-5/1e-6, no clip)

**Every one of the 12 runs breaks byte-exactness on GD step 1 AND diverges the
recurrent forward to NaN on step 1** — CE and margin, Adam and SGD, all three LRs:

```
A:ce/adam    lr1e-04/-05/-06 : first break@GDstep 1 ; NaN@1
A:ce/sgd     lr1e-04/-05/-06 : first break@GDstep 1 ; NaN@1
A:margin/adam lr1e-04/-05/-06: first break@GDstep 1 ; NaN@1
A:margin/sgd  lr1e-04/-05/-06: first break@GDstep 1 ; NaN@1
```

* **Gradient norm at W0** = **2.01e9 (CE)** and **6.23e10 (margin)**. That is not
  a mis-scaled loss — it is the giant-magnitude authored weights (max `|w|`
  ~1.67e7) feeding the silu/exp gadgets, so ∂loss/∂w is enormous.
* **Why even SGD @ 1e-6 → NaN on step 1 (verified separately):** at W0 the
  recurrent residual is held to a constant `max|x| = 1.229e4` through all 22
  blocks (the gadgets keep it bounded). The gadgets implement exact-integer
  one-hots via `silu(1.6e7·x)` / large SwiGLU products — they sit at the silu/exp
  **saturation edge**. Any weight perturbation (even ε with lr=1e-6, even in
  **float64** — separately verified) tips a `silu(huge)·gate(huge)` product past
  the fp range; the inf then compounds multiplicatively across the 22 recurrent
  blocks → NaN. This is a genuine property of the authored solution's weight
  geometry, not a numeric artifact of fp32.

So under any *normal* GD step the byte-exact solution does not merely lose a
decision — the whole recurrent machine explodes.

---

## 4. Phase B — how small must the step be? (SGD + grad-norm clip)

To locate WHERE (if anywhere) byte-exactness survives, we drive the **effective
per-step update `≈ lr · clip`** down and watch accuracy / loss / margins. (CE
loss; margin loss is qualitatively identical, table omitted for brevity — see
JSON.)

| effective step (lr·clip) | byte-exact acc (final) | first break | loss (final) | interpretation |
|---|---|---|---|---|
| 1e-9  | **75.68%** | GDstep 1 | 144.2 (↑ from 0.498) | catastrophic; loss *rises* |
| 1e-11 | 90.08%     | GDstep 1 | 64.1  | many decodes flipped |
| 1e-12 | 91.44%     | GDstep 1 | 151.0 | still broken step 1 |
| 1e-13 | 99.12%     | GDstep 1 | 49.3  | 1 fragile decode flips (a near-tie) |
| **1e-15** | **100.00%** | **never** | **0.49790 (unchanged)** | **held — but FROZEN** |

**The stable-LR threshold is ~1e-15 effective per-step update** (e.g. SGD
lr=1e-12 with grad clipped to 1e-3). In that surviving regime the weight drift is
~1e-22 relative and **the loss does not move at all** (0.49790 → 0.49790). GD is
not "descending while staying byte-exact" — it is *frozen*: the only step small
enough to preserve byte-exactness is too small to do any learning.

---

## 5. The key questions, answered

**Does CE-GD sharpen-and-preserve, or break?** BREAK. GD never gets to sharpen the
bulk margins: the very first non-trivial step flips a decode (and, un-clipped,
NaNs the forward). Even at eff-step 1e-13 the loss goes UP, not down, because the
giant-weight gradient direction destroys many decisions at once.

**First-break location — a low-margin tie, as hypothesized?** YES at the boundary.
At the *smallest* breaking step (eff 1e-13, CE) the FIRST decode to flip is
`expr1.step185`, whose margin crosses from positive to **−0.06** — a genuine
near-tie, exactly the predicted fp-instability floor. At larger steps a
*hard*-margin decode also flips (`expr0.step10`, margin → −1.4e4), and the worst
requant-snap residue jumps from 0.15 toward **0.47** (the internal band snap is
destabilized toward its 0.5 tie too). So the crack STARTS at a tie but the
giant-weight coupling quickly breaks hard-margin decisions as well.

**Does weight-SHARING couple ops so improving one breaks another?** YES, and it is
the dominant effect. The 22-block stack is applied *recurrently* — the SAME
weights serve every VM step / opcode. A single shared-weight update simultaneously
perturbs all 1,028 teacher-forced decisions; the measured result is a global
collapse (75–91% accuracy) from one step, not a clean local improvement. The
coupling is so strong that no LR both (a) improves the aggregate loss and (b)
preserves byte-exactness — the two objectives are in direct opposition here.

---

## 6. Stability verdict

* **Byte-exactness is FRAGILE — a knife-edge, not a benign basin.** W0 has a
  positive CE (0.498) so GD wants to leave it, and every practical step does,
  breaking byte-exactness immediately.
* **Two compounding fragilities:** (1) a **decision-margin** knife-edge — the
  authored margins are ~1.0 and the tightest are ~0.92, so the first flip is a
  near-tie (margin → −0.06); (2) a **weight-magnitude / saturation** knife-edge —
  max `|w|` = 1.67e7 gadget weights at the silu/exp saturation edge make the
  gradient norm ~1e9–1e10 and blow the recurrent forward to NaN under any normal
  step. (2) dominates: it makes even hard-margin decodes and the whole machine
  fragile, well before margin ties matter.
* **Stable-LR threshold (MEASURED):** effective per-step update **~1e-15**
  (e.g. SGD lr≈1e-12 + grad-clip 1e-3) holds 100% byte-exact for ≥200 steps — but
  there the loss is frozen (no learning). Anything ≥ ~1e-13 breaks a decode on
  step 1; anything at a normal LR (≥1e-6, unclipped) NaNs on step 1.
* **Honest interpretation:** the hand-authored byte-exact solution is a
  **measure-zero knife-edge that GD walks off immediately**, not a trainable
  attractor. It is byte-exact by *construction* (argmax + saturating gadgets),
  and that same construction (finite margins + giant saturated weights) makes it
  maximally hostile to gradient descent. "Compute correct traces" via GD does not
  reinforce it; the only GD that keeps it is a null GD.
```

Caveats / scope: measured on the LoopCompilerMachine (D=384, 22-block recurrent
compiler-in-weights) over 5 chain expressions (1,028 decode steps), teacher-forced
per step, requantize treated as a fixed measurement. The two failure mechanisms
(margin ties + giant-weight saturation) are properties of the authored min-param
construction and are *(projected)* to hold for the other c4_min VM builds and the
full-ISA model, which share the exact-integer-gadget + giant-one-hot-weight design;
that projection was not measured here (the full-ISA model is OOM-unsafe to load).
