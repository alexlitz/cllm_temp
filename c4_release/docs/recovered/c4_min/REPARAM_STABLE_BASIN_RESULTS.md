# Can reparameterization + regularization turn the byte-exact VM knife-edge into an SGD-stable basin? (#907)

**Follow-up to** `GD_BYTEEXACT_STABILITY_RESULTS.md` (branch `gd-stability-byteexact`
@`67cdd5a7`), which MEASURED the hand-authored byte-exact `LoopCompilerMachine` weights to
be a fragile knife-edge: byte-exact acc 100% but CE 0.498 > 0, grad-norm ~3e9 at W0, and
every practical LR/optimizer NaN'd the 22-block recurrent forward on GD step 1.

**Verdict (measured): reparameterization + regularization TAMES THE GRADIENT (grad-norm
2.0e9 → 2.4e3, a 6-orders-of-magnitude drop, byte-exactness preserved) and widens the
stable-LR window ~1000× and removes the immediate low-LR NaN — but it does NOT create a
trainable byte-exact basin.** A *deeper, structural* obstruction survives the reparam: the
recurrent forward AMPLIFIES any weight/input perturbation by ~**2.56e6×** (measured), so
the byte-exact region is a ~**2e-7-wide** knife-edge in weight space INDEPENDENT of the
gradient. The only LR that stays byte-exact (≤ 1e-12) is still too small to lower the loss
(frozen). SGD is neither stably-trainable-from-W0 nor able to recover from any perturbation
(basin < 1e-9; every perturbation tested breaks byte-exactness on GD step 1).

Script: `c4_min/_agent_reparam_stable_basin.py`. Raw JSON:
`_agent_reparam_stable_basin_results.json`. All numbers MEASURED unless labelled
*(analytic)*. Golden `174ece66` untouched (in-memory weight copy; nothing on disk written).
**Peak RSS 1.54 GB** (lean `LoopCompilerMachine`, ~26M params). Model / dataset identical to
the prior harness (D=384, 22 blocks; 5 exprs → 1,028 teacher-forced decode steps).

---

## 1. Diagnosis: where the giant weight vs. the giant gradient actually live (MEASURED)

| quantity | value |
|---|---|
| max \|weight\| in the model | **1.671e7** (in `b_up` — saturates silu → hard one-hot gate) |
| attention `W_q/k/v/o` | **all 0** (attention is a pass-through; ALL compute is in the FFN) |
| params with \|w\|>1e5 | 510 / 26,058,325 (0.002%) |
| **grad-norm @W0 (CE)** | **2.015e9** |
| grad-norm carried by `W_gate` | **2.948e9** (dominant) |
| … by `W_down` | 4.528e8 |
| … by `b_up` (where the giant WEIGHT is) | **9.4** (negligible) |

**The giant WEIGHT (`b_up`) and the giant GRADIENT (`W_gate`/`W_down`) are in DIFFERENT
places.** Mechanism: `hidden = silu(up) · gate`; the giant `b_up` saturates `silu(up)` to
~5.4e6, so `∂loss/∂W_gate ∝ silu(up)·x ~ 5e6·x` and `∂loss/∂W_down ∝ hidden ~ 5e6·x` are
enormous. So the instability is a **preconditioning** problem (giant activations → giant
trainable-weight gradients), NOT a giant-weight problem — and shrinking the load-bearing
giant `b_up` is the wrong move.

---

## 2. Reparameterize + regularize  `W = W0 + s·dW`  (Prong 1) — the GRADIENT is tamed

* **Reparameterization:** every FFN weight becomes `W = W0 + s·dW`, with `W0` a FROZEN
  buffer (the authored weight, not trained), `dW` the trainable part init **0**, and `s` a
  FIXED per-tensor **damping** scale `s = min(1, target / rms(grad@W0))`. Then
  `∂loss/∂dW = s·∂loss/∂W` is O(target) and an optimizer step of size `u` on `dW` moves the
  effective weight by `s·u` — i.e. the giant-gradient tensors (`W_gate`, `W_down`) get
  `s ≪ 1` (their effective step is preconditioned by 1/\|grad\|) while small-gradient
  tensors keep `s = 1`. `s ≤ 1` is load-bearing: an un-clamped `s = target/rms` gave a
  near-zero-grad tensor `s ~ 1e8`, and then any `dW` blew the forward to inf.
  Attention weights (all zero) are frozen. **The function at `dW=0` equals W0 exactly.**
* **Byte-exactness preserved (verified):** acc after reparam **= 100.0000%**, min head
  margin unchanged at 0.9165 — same function.
* **Grad-norm before/after reparam (the requested number):**

  | | grad-norm (CE) |
  |---|---|
  | RAW / reparam with `s=1` | **2.015e9** |
  | **reparam with `s = min(1, 1/rms(grad))`** | **2.442e3** |

  → a **~10⁶× reduction**, exactly as targeted. `s` range: min **2.29e-7** (the
  `W_gate`/`W_down` tensors), max **1.0**.

* **Regularization:** weight decay λ ∈ {0, 1e-3} and grad-clip = 1.0 swept. Weight decay is
  a **no-op here** (λ=0 and λ=1e-3 give byte-identical trajectories — `dW` never grows
  enough for decay to matter).

* **Stability sweep from reparam-W0 (Adam & SGD, CE & margin, clip=1.0):**

  | lr (Adam, clip 1) | byte-exact acc after 100 steps | NaN? |
  |---|---|---|
  | 1e-1 / 1e-3 / 1e-5 | 100% for 0 steps, then | **NaN @ step 1–5** |
  | 1e-7 | 68.5% | no NaN, break@1 |
  | 1e-9 | 89.2% | no NaN, break@1 |
  | 1e-10 | 99.4% | no NaN, break@1 |
  | **1e-11** | 99.5% | break@1 |
  | **1e-12** | **100.00%** | **HELD (no break, no NaN)** — but loss FROZEN (0.49790→0.49790) |
  | 1e-13 / 1e-14 | 100.00% | HELD, frozen |

  Margin loss is qualitatively identical (grad-norm 9.17e4; same break/NaN pattern). SGD
  same. **Reparam stable-LR threshold ≈ 1e-12.**

**Prong-1 partial win (honest):** the reparam DID buy two measurable things vs. the raw
knife-edge — (1) it removed the immediate NaN at low LR (raw NaN'd at *every* lr ≥ 1e-6;
reparam stays FINITE through lr 1e-7…1e-10), and (2) it widened the byte-exact-holding
window from the raw effective-step ~1e-15 up to lr ~1e-12 (~**1000× wider**). But at every
LR that holds, **the loss does not move** — the surviving regime is still a frozen null-GD.

---

## 3. Why it still isn't a basin: the FORWARD is the knife-edge (the deeper obstruction)

The reparam tames the *gradient*, but the *forward* remains explosive, and that is what
breaks byte-exactness. MEASURED:

* **W0 forward is perfectly bounded:** `|residual|max = 2.125e4` at EVERY block 0–21 (the
  authored gadgets self-stabilise it).
* **Forward amplification of a tiny perturbation = 2.56e6×** (measured: a 1e-4 input
  perturbation → 2.56e6·1e-4 = 256 change at the OUTPUT band; dominated by the giant-gate
  blocks 2 & 4 where `silu(up) ~ 5e6`, then it saturates rather than compounding further).
* Combined with the head-decode margin ~1.0, the **structural byte-exact basin is
  ~ 0.5 / 2.56e6 = 1.95e-7** wide — a property of the one-hot-gadget construction, NOT of
  the loss or the gradient. The reparam cannot touch it: `s` rescales the *step*, but any
  effective weight change of order > ~2e-7 that the giant gate sees is amplified past the
  0.5 decode margin.
* A *weight* perturbation is worse than an input one: perturbing every `W_gate` by only
  **1e-6 absolute** (raw weights) makes `|residual|` grow to **7.5e36** by block 21 (fp32
  edge) — the giant residual feeds a giant `up`, and it compounds recurrently to inf. This
  is the mechanism behind the low-LR NaNs: even the reparam's clipped step, applied to the
  `W_gate`/`W_down` tensors that the giant `silu(up)` multiplies, is enough to tip the
  22-block recurrent forward over.

---

## 4. Prong 2 — can SGD REACH / RECOVER byte-exact? (basin width) — NO

**(a) From reparam-W0, does GD lower the loss while staying byte-exact?** **No.** No swept
config both descends the (positive, 0.498) loss and preserves 100% byte-exact — the only
LR that stays byte-exact (≤1e-12) leaves the loss frozen; any larger LR breaks a decode on
step 1 (and, ≥1e-5, NaNs).

**(b) From a PERTURBED init `dW = σ·noise`, does GD recover 100%?** **No — the basin is <
1e-9 and W0 is not an attractor.** Even the smallest perturbation tested breaks byte-exact
immediately and GD never recovers:

| perturb σ (on `dW`) | byte-exact acc right after perturb | after 300 GD steps | NaN@ |
|---|---|---|---|
| **1e-9** | **97.28%** (already broken) | 97.28% | 1 |
| 1e-8 | 92.12% | 92.12% | 2 |
| 1e-7 | 84.92% | 84.92% | 1 |
| 1e-6 | 69.26% | 69.26% | 1 |
| 1e-5 | 46.79% | 46.79% (NaN@0) | 0 |
| 1e-3 | 27.43% | 27.43% (NaN@0) | 0 |
| 1e-1 | 29.67% | 29.67% (NaN@0) | 0 |

Every perturbation NaNs the forward on GD step 1 (or immediately) and GD makes **zero**
recovery progress. **W0 is a repeller, not an attractor.** (`dW`-space σ is unit-normalised;
the giant-weight tensors have `s≈1`, the giant-gradient tensors `s≈2e-7`, so σ is a
comparable per-coordinate perturbation.)

---

## 5. Honest verdict

* **Does reparam + regularization tame the gradient?** **YES, measured** — grad-norm
  2.015e9 → 2.442e3 (~10⁶×), byte-exactness preserved exactly, and it removes the immediate
  low-LR NaN + widens the byte-exact-holding LR window ~1000× (raw eff-step ~1e-15 → reparam
  lr ~1e-12).
* **Does it turn the knife-edge into an SGD-STABLE, TRAINABLE basin?** **NO.** A deeper
  structural obstruction survives: the recurrent forward amplifies any perturbation by
  ~2.56e6×, so the byte-exact region is a ~2e-7-wide knife-edge in weight space, independent
  of the gradient. The only LR that holds byte-exact is too small to learn (frozen), and no
  perturbation (down to σ=1e-9) is recoverable.
* **Can SGD TRAIN to byte-exact (reach/stay 100% from a perturbed init)?** **NO** on this
  substrate — W0 is a repeller. GD from any perturbation diverges (NaN on step 1) rather
  than descending back.
* **Is there a deeper obstruction?** **YES — forward-conditioning, not weight-sharing per
  se.** The giant `silu(up) ~ 5e6` one-hot gates (the very thing that makes the weights
  byte-exact by construction) are also a ~2.56e6× perturbation amplifier over the 22-block
  recurrent stack. Byte-exactness and gradient-trainability are in *direct structural
  opposition* here: the gadget magnitude that guarantees exact integer one-hots is exactly
  what forbids a smooth trainable neighbourhood. (Weight-sharing across the 22 recurrent
  blocks compounds it — the same `W_gate`/`W_down` are amplified at every block — but the
  amplification is the primary wall.)

**Bottom line:** reparameterization solves the *gradient-magnitude* half of the knife-edge
(the part the brief hypothesised was dominant) and is a genuine, measured improvement — but
the byte-exact solution's *forward* geometry (giant saturating one-hot gates) is a second,
deeper knife-edge that reparam + weight-decay + clipping cannot dissolve. To make byte-exact
SGD-reachable one would have to re-found the VM on **bounded-magnitude gadgets** (O(1)
activations instead of 1e6-scale one-hots) so the forward amplification is O(1) — a
construction change, not a reparameterization of these weights.

---

*Scope/caveats:* measured on the lean `LoopCompilerMachine` (D=384, 22-block recurrent
compiler-in-weights) over 5 chain expressions (1,028 teacher-forced decode steps),
requantize treated as a fixed measurement. The forward-amplification / giant-gate mechanism
is a property of the min-param one-hot-gadget construction and is *(projected)* to hold for
the other c4_min VM builds and the full-ISA model (same design), which were not measured
here (OOM-unsafe to load). Peak RSS 1.54 GB; golden `174ece66` untouched.
