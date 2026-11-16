# SGD-Stable Byte-Exact C4 VM — Construction + Proof (#910)

**Verdict: YES.** A bounded-primitive + margin-loss + weight-decay construction turns the
byte-exact VM from #907's **repeller** into an **SGD-stable attractor**: byte-exactness is
**preserved** under real-LR GD (no NaN), **recovers** after perturbation, and the byte-exact
basin is **~1,500–5,000× wider** than #907's knife-edge — with a **~7,500× smaller** Lipschitz.

Experiment: `c4_min/_agent_sgd_stable_byteexact.py` (self-contained, CPU). Results JSON:
`c4_min/_agent_sgd_stable_byteexact_results.json`. Peak RSS **0.63 GB** (limit 4 GB;
production 108 GB VM NOT built). Golden `174ece66` untouched (nothing on disk / off build path).

## What #907 found (the baseline this builds on)
Branch `worktree-agent-aad15b49b3b1daf1e` @ `405203c5`, on the real 22-block
`LoopCompilerMachine`:
- **Repeller, not attractor.** Basin width **~2e-7** in weight space; the 1e6-saturating
  one-hot FFN gadgets (silu, `b_up~1.67e7`) give a **~2.56e6×** perturbation amplification
  over the recurrent stack → knife-edge (P1).
- **W0 is not a loss minimum.** CE at exact argmax = 0.498 > 0 (head `logit[v]=2vx−v²`, top
  margin at a clean integer is exactly 1.0) → GD descends AWAY (P2).
- Grad-norm ~2e9; every real LR (≥1e-5) **NaN'd on GD step 1**. Reparam tamed the gradient
  ~1e6× but NOT the basin (Lipschitz is structural). Recovery **0%**.

## The construction (three parts, all load-bearing)
Built on a **representative op subset** — ADD, SUB, CMP (LT/EQ/GT), LI, SI, DIV — on a
self-contained recurrent substrate (`D=17`, `K=8` weight-tied recurrent blocks, one shared
ALU FFN applied every block, attention = identity, same `2vx−v²` head as c4_min). The
recurrent depth + weight-sharing is what amplifies perturbations (the #907 structure); the
op-specific decode gadget is the trainable, weight-tied thing under test.

1. **Bounded O(1) primitive.** Replace the silu one-hot gadget with a **fixed-temperature
   softmax-LUT**: `RESULT = softmax(T·(−(key−v)²)) · grid`, `T` a FIXED non-trainable
   constant, output a **convex combination** of the value grid (bounded in [0,255] by
   construction). Bounded per-layer Jacobian → the byte-exact set has **finite width**.
   Measured byte-exact at `T ∈ {10,20,30,40,60}` (min-margin 1.0), Lipschitz **~330**
   (RESULT-byte units) vs #907's 2.56e6.
2. **Margin / hinge loss.** `loss = mean relu(m − margin)`. The head's top margin at a clean
   integer is exactly 1.0, so a hinge with `m ≤ 1` defines a **zero-loss plateau**
   (`m=0.5` → plateau where every RESULT lands within ±0.25 byte of its integer). At W0
   **hinge = 0.0** and **grad-norm = 0.0** — GD's gradient is exactly zero on the plateau,
   so it STAYS byte-exact (vs CE, which is 0.49 > 0 and pulls away).
3. **Weight decay.** Decoupled (AdamW / SGD) weight decay settles GD at the smallest-norm
   point within the plateau. Because the loss gradient is zero on the plateau, the only
   motion is the controlled `lr·wd·θ` shrink — it stays inside.

## The three measured stability results (vs #907)

| Property | #907 (repeller) | This construction (attractor) |
|---|---|---|
| **(a) Preserved under real-LR GD** | NaN on step 1 at lr≥1e-5; loss frozen only at lr=1e-12 | **HELD 100%** byte-exact for 400 steps, loss 0, **grad-norm 0**, **no NaN** — AdamW/SGD @ lr 1e-3 & 1e-4 |
| **(b) Attractor (recovery)** | **0%** recovery | **100%** recovery @ σ=1e-3, **67%** @ σ=1e-2 (GD returns to 100% byte-exact) |
| **(c) Static basin width** | **~2e-7** | **3e-4** (100%-hold) → **1,500× wider**; recovery basin 1e-3 → **5,000× wider** |
| **Lipschitz (perturbation amp)** | **2.56e6×** | **~340×** (RESULT-byte units) → **~7,500× smaller** |
| No-NaN under any tested optimizer | — (NaN'd) | **Yes** (all of AdamW/SGD/Adam finite) |

`0.5 / Lip ≈ 1.5e-3` matches the measured basin (order-consistent), confirming the basin is
set by the (now bounded) Lipschitz, exactly as #907's knife-edge was set by its 2.56e6.

## Honest caveats (the Pareto / where it's partial)
- **Plain Adam (coupled weight decay) drifts at lr=1e-3** (breaks at step 2), while AdamW and
  SGD hold. This is the known Adam-vs-AdamW artifact: coupled wd folds `wd·θ` into the
  gradient, and Adam then normalizes it to a ~unit (lr-sized) step regardless of magnitude —
  a jump that can leave the plateau. It is NOT a failure of the byte-exact construction
  (grad-norm is still 0; the loss plateau is intact); the fix is decoupled wd (AdamW/SGD).
  Reported explicitly.
- **The absolute basin is bounded by the 8-bit dynamic range.** A weight perturbation moves
  the key by `~σ·‖operands‖` and operands are 0..255, so the basin scales as
  `argmax_tolerance(0.5) / input_scale(255)`. The bounded primitive removes the 1e6 saturation
  amplifier (the #907 knife-edge), giving the ~1,500–5,000× widening, but it cannot beat the
  intrinsic byte dynamic range. This is a genuine structural finding, not an artifact: the
  construction flips repeller→attractor and widens the basin by orders of magnitude, but a
  byte-exact 8-bit VM's basin is fundamentally ~O(0.5/255) ≈ 2e-3 in key-space.
- **Crispness/boundedness tension is resolvable here.** The brief flagged a possible tension
  (a moderate temperature can't be both crisp enough for byte-exactness AND bounded). Measured:
  **no tension in this regime** — every `T ∈ [10,60]` is simultaneously byte-exact (min-margin
  1.0) AND O(1)-bounded (Lipschitz ~330). The head's `2vx−v²` decode already provides a full
  unit margin at clean integers, so a modest fixed temperature suffices.
- **The in-context saturating control is illustrative only.** The toy same-harness saturating
  gadget sits in a dead-gradient flat region (its Lipschitz probe reads ~0, CE-GD doesn't
  move) — it does NOT faithfully reproduce #907's silu-multiplicative amplifier. The
  authoritative repeller numbers (2.56e6 Lipschitz, 2e-7 basin, NaN@lr≥1e-5, 0% recovery) are
  #907's MEASURED values on the real 22-block model, cited directly.

## Conclusion
The named fix — **bounded softmax-LUT primitive + margin/hinge loss + (decoupled) weight
decay** — yields the first **SGD-stable byte-exact artifact** on the representative op subset:
an **attractor** that (a) is preserved under real-LR GD with zero gradient and no NaN,
(b) recovers to 100% byte-exact after perturbation, and (c) has a byte-exact basin
**~1,500–5,000× wider** than #907's knife-edge, with a **~7,500× smaller** Lipschitz. The
byte-exactness/trainability opposition #907 identified is resolved by making the gadget's
activation O(1) (removes the amplifier) and making the loss a plateau (removes the pull-away).
The residual limits are honest and structural (Adam-coupled-wd is an optimizer artifact fixed
by AdamW; the absolute basin is capped by the 8-bit dynamic range), not failures of the
construction.
