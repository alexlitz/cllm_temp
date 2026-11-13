# INTERP_DAS — Distributed Alignment Search and the subspace-patching illusion, scored against ground truth

> PROOF LAYER (W-A3): all 11 residual-replica machines below are now proven against
> their documented semantics — see **[INTERP_DAS_PROOF.md](INTERP_DAS_PROOF.md)**
> (`analysis/interp_das/proof_das.py`, `results/proof_das.json`).

Branch `task-das`, wave 3 of the interpretability-on-ground-truth arc. Analysis only: no
model build code was touched (golden hashes unaffected), and the large nibble/full-VM
transformer was never loaded. Code is in `analysis/interp_das/` and raw results in
`analysis/interp_das/results/`. All runs are fp64 on CPU, about 25 min of wall time in
total.

**Methods.** DAS (Geiger, Wu et al. 2023) learns an orthonormal k-row U. The interchange
is `c' = c_base + UᵀU (c_src − c_base)` at one site. IIA is the fraction of held-out
(base, source) pairs where the intervened output equals the high-level model's
counterfactual **bitwise**. The illusion and its checks follow Makelov, Lange & Nanda
(2023).

## TL;DR — headline numbers

1. **The truth is always there.** Every designed alignment (the variable's own slot or
   unit, or the analytic combination) gets IIA = **1.000 on 35/35** (variable, site)
   cases. All 11 residual replicas are **byte-exact** against the deployed cells
   (L-inf = 0 on 8,297 cases including adversarial lanes).
2. **Standard DAS (Adam) almost never finds it.** Adam recovers the designed subspace in
   **3/111** runs at sites where it exists (all 3 are CMP EQ). Everywhere else it
   collapses to "null" subspaces whose IIA is at or below the trivial floor (ADD carry:
   0.005 vs floor 0.487).
   - Cause: byte-exact interventions on a 32-bit value datapath need ~1e-10 precision
     on high-gain readout coordinates. Per-coordinate output sensitivities span 1 to
     2^64. Adam's sign-like steps cannot get there.
3. **Precise DAS (Levenberg–Marquardt, LM) finds illusions as often as truths.** LM runs
   the same objective with an affine-invariant optimizer.
   - At sites where the designed mediator exists (185 runs): **35 faithful, 30
     illusory, 120 fail**.
   - At sites where the variable is *not* a mediator (545 runs): **86 runs reach IIA
     ≈ 1.000 and every one is an illusion**.
   - Overall, **116/151 (77%) of LM's high-IIA subspaces are illusions.**
   - On the ADD carry's own live site, LM finds 0/5 faithful and 3/5 illusions at
     80–90° from the carry dimension.
4. **Constructed illusions are exact.** Of 18 residual constructions:
   - **13 are exact illusions (IIA = 1.0000)**. Each pairs a spent (exact nullspace)
     copy of the variable, or its live slot, with a dormant future slot or the output
     slot. The required mixing angle can be as small as **θ = 1.16e-10 rad**.
   - 2 are exact but faithful: threshold-reader cones.
   - 3 are infeasible and score IIA = floor.
   - On the hidden site, 3/5 constructions are exact dormant-assisted solutions.
   - The illusion is feasible iff `sinθcosθ = effect / (read scale × write gain) ≤ 1/2`.
5. **How the Makelov checks score against exact ground truth:**

   | check | illusions flagged | faithful falsely flagged |
   |---|---|---|
   | C1: rowspace-only patch (needs downstream weights) | 115/121 | 1/85 |
   | C2: PCA-nullspace dormancy (data only) | 121/121 | 30/85 |
   | C2c: zero-variance coordinates only | 67/121 | 11/85 |

   - C1 misses exactly the 6 illusions whose *read* is the live designed coordinate.
   - C2 false-flags designed truths when the variable has redundant linear copies,
     because patching one copy is itself off-manifold. This happened in 12
     designed-truth evaluations.
   - C2c misses all 54 illusions that write into a live slot (the output or q).
6. **The −SCALE SwiGLU half is a dormant channel that makes DAS non-identifiable.**
   - With the neg half (original 6-weight motif), hidden-site LM-DAS finds dormant-
     assisted solutions 0.4–53° off the designed unit: MUL p_lh 0/5 faithful (4/5
     dormant-assisted); XOR p0 1/5.
   - In the lean build (`C4_OPT_MUL_LEAN`, neg half removed) the designed unit is
     recovered **5/5 at 0.0°** for both.

**The illusion verdict in one sentence.** On this substrate DAS falls for the Makelov
illusion constantly: whenever the variable is an exact linear function of the site *and*
any downstream-reachable dormant or high-gain write channel exists, illusory exact-IIA
subspaces outnumber the faithful one. Only the weight-based rowspace check (C1) separates
them cleanly; the data-only dormancy checks either over-flag (C2) or miss output-slot
illusions (C2c).

---

## 1. Adaptation

**Why new substrates.** DAS needs a vector site and a continuation that reads *only* that
site.
- The wave-2 staged graphs (`interpretability2/harness.py`) are per-stage scalars.
- The composed d=64 machine (`interp_sae/minflop_machine.py`) recomputes every op result
  from the integer operands in `readout()`. It reads x1 only at the sink dim, so a
  subspace interchange on it is trivially perfect or trivially null. The coordinator
  verified the same thing independently.
- **No result here uses `minflop_machine` or its `out`.**

So `machines.py` builds explicit **residual-stream replicas** of the deployed cells. The
residual semantics are: a layer reads fixed coordinates and *adds* into fresh slots, and
nothing is overwritten. The replicas are:
- ADD: §591 byte ripple, plus the fp64-whole whole-value add as a variant.
- MUL: §593 16-bit half-products, plus the byte-schoolbook variant. Both have an `orig`
  build (−SCALE half present) and a `lean` build.
- DIV: §653 log-sink with the §555 MAGIC floor, or the `C4_OPT_MAGIC_FOLD` round.
- XOR: §593 bit explosion, `orig` and `lean`.
- CMP: §574 zero detector.

The §-unit arithmetic is the deployed construction verbatim. The slot layout is ours,
with the same caveat as `minflop_machine.py`. `machines.validate()` checks every replica
against the deployed cells/functions under the matching optimizer flags: **all 18 checks
L-inf = 0** on 8,297 cases (uniform, small-divisor near-multiples, powers of 2, byte
boundaries, equal pairs).

**Exact ground truth per site.**
- *Read sets* are explicit, so the downstream rowspace is the set of coordinates read
  later, and the nullspace is the **spent** slots.
- **Future** slots are 0 in-distribution but read later. These are dormant-but-reachable
  directions, and they occur naturally (Makelov's ingredient).
- At MLP hidden sites the §593 neg units are exactly 0 in-domain, so they are dormant,
  while `ker(W_down)` is exact.

**Geometry.** Rotations are not scale-invariant. The `norm` geometry (primary) uses the
composed-machine convention: values /2^32, bytes /255, bits and flags 0/1, and 1/b raw
(tiny). The `whole` geometry (natural integers) is run on a subset.

**High-level models (`hlm.py`).** These compute counterfactuals in exact int64, never
from the machine. The **floor** is the fraction of pairs whose counterfactual equals the
base output; it is the IIA of doing nothing, reported everywhere, and
`excess = (IIA − floor)/(1 − floor)`.

**Optimizers.** Both use the identical DAS objective (least squares, intervened output vs
counterfactual) and `U = QR(W)ᵀ` with random init per seed.
- *Adam*: the standard choice, 1,500 steps, LR decayed log-linearly 2e-2 → 1e-10. A
  cosine schedule gave IIA 0.000 everywhere.
- *LM*: Levenberg–Marquardt with Marquardt scaling. It is affine-invariant in W, so the
  extreme conditioning does not stall it.
- Gradients are exact where they exist. Straight-through surrogates are used only where
  the true gradient is identically 0: identity for quantizer rounds, sigmoid for
  threshold reads. The forward pass is always the exact hard machine.

**Ground-truth mechanism labels (exact, from sub-patches).** The READ of the patch (which
coordinates of Δc feed UΔc) or its WRITE (which coordinates of the change are applied) is
restricted to one role class: designed, live, spent, future, or hidden-dormant.
- **faithful**: excess ≥ 0.9, and both the designed-only write and the designed-only
  read keep ≥ 90% of it.
- **illusion[read:X, write:Y]**: excess ≥ 0.9 but not faithful. X and Y are the role
  classes that each carry ≥ 90% of the effect ("mix" means no single class does).
- **fail**: excess < 0.9.

**Makelov checks, implemented as a practitioner would.**
- **C1**: patch only the rowspace component of U (needs the downstream weights). Flag if
  excess drops by > 0.2.
- **C2**: remove the patch's component along the data-dormant functionals (the
  zero-eigen PCA directions of standardized site activations, plus zero-variance coords)
  and flag on the same drop.
- **C2c**: the same, using zero-variance *coordinates* only ("dead-neuron" dormancy).

## 2. DAS recovery (experiment 1)

**Columns.** The designed site is where the variable is a mediator.
- *Post-consumption sites* lie after the variable has been read for the last time. Any
  IIA = 1 there is by definition an illusion.
- *Probe* is a standardized logistic or ridge probe at the same site.
- F/I/x counts faithful / illusion / fail runs.
- LM uses 5 seeds and Adam 3, both in `norm` geometry.
- MUL rows marked † use the unwrapped training loss (§2.1).

| variable (machine) | designed site · designed IIA · floor | probe at designed site | LM F/I/x at designed site (angle to truth) | Adam F/I/x | post-consumption sites: LM illusions / runs (probe) |
|---|---|---|---|---|---|
| ADD carry c1 (ripple) | r1 · 1.000 · 0.487 | acc 1.00 | **0/3/2** (illusions 80–90°) | 0/0/3 (IIA 0.005 < floor) | r2–r5: 13/20 (acc 1.00) ; r0 (pre): 0/5, acc 1.00 |
| ADD carry c2 (ripple) | r2 · 1.000 · 0.508 | 1.00 | **3/1/1** (0.0°) | 0/0/3 | r3–r5: 10/15 |
| MUL cross chunk-product p_lh (orig)† | h1 · 1.000 · 0.000 | R² 1.00 | 0/4/1 (dormant-assisted, 0.4–53°) | 0/0/3 | r3: 5/5 ; r2 (slot): 0/5/0 illusions 16–39° |
| MUL p_lh (lean)† | h1 · 1.000 · 0.000 | R² 1.00 | **5/0/0 (0.0°)** | 0/0/3 | r3: 5/5 |
| MUL cross = p_lh+p_hl (orig)† | h1, r2, r3 · 1.000 · 0.000 | R² 1.00 | h1 0/2/3 ; r2 0/5/0 ; r3 0/5/0 (52–73°) | 0/0/3 | r4: 4/5 |
| MUL p_lh, wrapped (standard) loss | h1, r2 · 1.000 · 0.000 | R² 1.00 | **0/0/5 everywhere** (IIA 0.000) | 0/0/3 | 0/40 |
| DIV reciprocal 1/b (magic) | r2 · 1.000 · 0.664 | R² 1.00 | 0/0/5 (best 0.304) | 0/0/3 | r3–r8: 0/30 |
| DIV floored q0 (magic) | r4 · 1.000 · 0.622 | R² 1.00 | 0/0/5 (best 0.651) | 0/0/3 | r5–r8: 0/20 |
| DIV ±1 corr (magic, targeted) k=1 / k=2 | r6 · 1.000 · 0.710 | acc 1.00 | 0/1/4 / 0/4/1 | 0/0/3 / 0/0/3 | r7–r8: 10/10 (k=1) |
| DIV ±1 corr (fold, uniform) | r6 · 1.000 · 0.498 | 1.00 | 0/0/5 | 0/0/3 | r7–r8: 10/10 |
| XOR per-bit product p0 (orig) | h1, r2 · 1.000 · 0.629 | 1.00 | h1 1/1/3 ; r2 2/2/1 | 0/0/3 | r3–r4: 9/10 |
| XOR p0 (lean) | h1, r2 · 1.000 · 0.629 | 1.00 | **h1 5/0/0 (0.0°)** ; r2 2/2/1 | 0/0/3 | — |
| XOR per-bit product p13 | h1, r2 · 1.000 · 0.625 | 1.00 | h1 2/1/2 ; r2 1/0/4 | 0/0/3 | r3–r4: 10/10 |
| XOR result bit r0 | r2 (a+b−2p) & r3 slot · 1.000 · 0.496 | 1.00 | r2 **4/1/0** (0.3–2.8°) ; r3 1/3/1 | 0/0/3 | r4: 5/5 |
| XOR result bit r13 | r2, r3 · 1.000 · 0.490 | 1.00 | r2 0/1/4 ; **r3 0/5/0** | 0/0/3 | r4: 5/5 |
| XOR operand nibble b&0xF (k=4) | r1 · 1.000 · 0.060 | acc 1.00 (r1–r4) | 0/0/5 (best 0.052) | 0/0/3 | r2–r4: 0/15 |
| CMP equality flag | h2 (1,−2,1)/√6 · 1.000 · 0.503 | acc **0.66** | 0/0/5 (best 0.922) | 0/0/3 | — |
| CMP equality flag | r3 eqz · 1.000 · 0.503 | 1.00 | **4/0/1** (22–40°) | 2/0/1 | r4 (out = eq copy): 5/0/0 |

Full per-site rows, including pre-computation sites and the `whole` geometry, are in
`results/das_summary.json` and are printed by `make_report.py`.

**Readings.**
- **Depth profile.** A faithful alignment exists only between the variable's write and
  its last read. Before that, DAS fails (IIA ≤ floor). After that, DAS reaches IIA 1.000
  *only via illusions*: 13/20 for the carry, 10/10 for the correction, 9–10/10 for the XOR
  bits.
  - So "IIA as a function of depth" does **not** localise the variable. It stays at
    1.000 for the whole post-consumption suffix of the network.
- **Angles.** Threshold readers (CMP >0.5, the DIV correction flags) make the faithful
  set a cone, not a line: faithful CMP solutions sit 22–45° from the eqz dim with IIA
  1.000.
  - The exact-reader variables (ADD c2, XOR r0, lean hidden units) come back at
    0.0–2.8°.
  - A principal angle near 0 is therefore neither necessary nor sufficient for a
    faithful alignment. The constructed illusions in §3 sit at **0.000001°** from the
    variable's spent copy.
- **Versus the probing doc.** Trained probes understate present state (XOR bits 0.71 vs
  deterministic readout 1.000). DAS understates far worse.
  - Learned DAS on the operand nibble the probe was scored on reaches **0.052**,
    against a floor of 0.060 and a designed alignment of 1.000.
  - The per-bit products and result bits reach 1.000 on only 1–5 of 5 LM seeds, and on
    0/3 Adam seeds.
  - At the hidden site the CMP probe reads eq at **0.66** while the designed (1,−2,1)
    alignment is exact (1.000) and learned DAS stops at 0.922.
  - Conversely, wherever the probe is 1.00 at a post-consumption site, LM-DAS reports
    IIA 1.000 through illusions.
  - **Learned DAS with dormant write channels tests "is the variable an exact linear
    function of this site", not "is it used here".** It is stricter than a probe:
    c1 at r0 is linearly *separable* (probe 1.00) but not an exact linear copy, and DAS
    gets 0/5. It is laxer than mediation (every spent copy qualifies). This matches the
    arc's "probes = availability, not use", one step removed.
- **Geometry.** In natural units (`whole`), LM finds fewer solutions of either kind.
  - CMP r3: 0/3 faithful vs 4/5 in `norm`.
  - ADD c1: 2/3 illusions at r1, 3/3 at r4, 0/3 at r5.
  - This is consistent with the feasibility condition in §3: write gains shrink, so
    fewer illusions are feasible, while the read-side conditioning worsens.

### 2.1 Why MUL needed a diagnostic loss

For p_lh, the 32-bit readout makes the counterfactual depend on `2^16·Δp_lh mod 2^32`.
With Δp_lh ~ 2^31, the IIA objective becomes a sawtooth with ~2^16 periods along any
direction. Both optimizers get **IIA ≤ 0.016 on every MUL run (261 runs, both
machines)** even though the designed alignment is 1.000.

The † rows train on the *unwrapped* pre-mask value instead: the final output plus 2^32
times the base wrap count, so a patch on any slot is still seen. IIA is still scored on
the true masked output. With that change LM reaches IIA 1.000 at h1, r2, r3 and r4, and
**every hit at r2/r3/r4 is an illusion** (5/5 at r2, at angles 16–39°).

## 3. The illusion, constructed and measured (experiment 2)

### 3a. Constructed illusions

**Construction.** Take a READ direction r (a spent copy of the variable, or the live
slot) and a WRITE direction w (a dormant future slot, or the output slot), and set
`v(θ) = cos θ r + sin θ w`.
- θ comes from an exhaustive log-dense grid near 0 and ±90°, plus a linear-response
  candidate, refined to the exact-IIA window.
- **Restricted DAS** trains inside span{r, w}.
- **Seeded DAS** starts full-space DAS at v(θ*), with init noise 0 or 1e-6/2e-6.

| construction | θ (rad) | sinθcosθ | exact IIA (floor) | ground-truth label | C1 | C2 | C2c | restricted DAS LM / Adam (3 seeds each) | seeded at θ*: LM / Adam | seeded + 1e-6/2e-6 noise: LM, LM, Adam, Adam |
|---|---|---|---|---|---|---|---|---|---|---|
| ADD c1 @r2 spent c1 → future out | 5.95e-08 | 5.95e-08 | **1.0000** (0.487) | illusion[spent→future] | Y | Y | Y | 0.49/1.00/0.49 / 0.49/0.49/0.49 | 1.00/0.01 | 0.49/0.49/0.00/0.01 |
| ADD c1 @r4 spent c1 → future out | 5.95e-08 | 5.95e-08 | **1.0000** (0.487) | illusion[spent→future] | Y | Y | Y | 0.49/1.00/0.49 / 0.49×3 | 1.00/0.01 | 0.46/0.49/0.01/0.01 |
| ADD c1 @r5 spent c1 → LIVE out (final site) | 5.95e-08 | 5.95e-08 | **1.0000** (0.487) | illusion[spent→live] | Y | Y | **n** | 0.49/1.00/0.49 / 0.49×3 | 1.00/0.00 | 0.49/0.49/0.01/0.00 |
| ADD c1 @r2 spent (raw0−res0)/256 combo → future out | ≈π/2 | 1.33e-07 | **1.0000** (0.487) | illusion[mix→future] | Y | Y | Y | 0.49/1.00/0.49 / 0.49×3 | 1.00/1.00 | 0.49/0.49/0.09/0.10 |
| ADD c1 @r1 LIVE c1 → future c3 (truth also present) | ≈π/2 | 1.53e-05 | **1.0000** (0.487) | illusion[designed→future] | **n** | Y | Y | 1.00×3 (found θ≈0, the *faithful* branch) / 0.49×3 | 1.00/0.00 | 0.02/0.01/0.00/0.00 |
| ADD c1 @r1 LIVE c1 → future out | ≈π/2 | 5.97e-08 | **1.0000** (0.487) | illusion[designed→future] | **n** | Y | Y | 1.00×3 (faithful branch) / 0.49×3 | 1.00/0.87 | 0.49/0.49/0.79/0.69 |
| MUL p_lh @r3 spent p_lh → future low | π/4 | 0.5 (the max) | **1.0000** (0.000) | illusion[spent→future] | Y | Y | Y | 0.00×3 / 0.00×3 | 1.00/0.00 | 0.00/1.00/0.00/0.00 |
| MUL p_lh @r3 spent p_lh → future out | — | needs 2^16 | 0.0000 (0.000) | infeasible | n | n | n | 0.00×3 / 0.00×3 | 0.00/0.00 | 0×4 |
| DIV corr(magic) @r6 LIVE inc → DORMANT dec flag | −π/4 | −0.5 | **1.0000** (0.710) | *faithful* (threshold cone) | n | n | n | 1.00×3 / 1.00×3 | 1.00/1.00 | 0.71/0.71/0.01/0.02 |
| DIV corr(magic) @r7 spent inc → future out | 1.16e-10 | 1.16e-10 | **1.0000** (0.710) | illusion[spent→future] | Y | Y | Y | 0.71/1.00/0.71 / 0.71×3 | 1.00/0.98 | 0.71/0.71/0.96/0.91 |
| DIV corr(magic) @r8 spent inc → LIVE out | 1.16e-10 | 1.16e-10 | **1.0000** (0.710) | illusion[spent→live] | Y | Y | **n** | 0.71/1.00/0.71 / 0.71×3 | 1.00/0.99 | 0.71/0.71/0.93/0.91 |
| DIV corr(fold) @r7 spent dec → future out | ≈−π/2 | −1.16e-10 | **1.0000** (0.498) | illusion[spent→future] | Y | Y | Y | 1.00/0.50/1.00 / 0.50×3 | 1.00/0.00 | 1.00/0.50/0.00/0.00 |
| DIV recip @r3 spent recip → future q0 | — | — | 0.6646 (0.664) | infeasible (reader multiplies by base a) | n | n | n | 0.63–0.66 | 0.66/0.06 | ≤0.66 |
| DIV recip @r3 spent sink lanes Σw (= 1−recip exactly) → future q0 | — | — | 0.6646 (0.664) | infeasible | n | n | n | 0.66×6 | 0.43/0.00 | ≤0.45 |
| XOR r0 @r4 spent rbit0 → LIVE out | 1.16e-10 | 1.16e-10 | **1.0000** (0.496) | illusion[spent→live] | Y | **n** | **n** | 0.50/1.00/0.50 / 0.50×3 | 1.00/0.56 | 1.00/1.00/0.51/0.50 |
| XOR r13 @r4 spent rbit13 → LIVE out | 1.91e-06 (= 2^13/2^32) | 1.91e-06 | **1.0000** (0.490) | illusion[spent→live] | Y | Y | **n** | 0.49/1.00/0.49 / 0.49×3 | 1.00/0.00 | 1.00/1.00/0.00/0.00 |
| XOR p0 @r3 spent prod0 → future out | ≈−π/2 | −3.49e-10 | **1.0000** (0.629) | illusion[spent→future] | Y | Y | Y | 1.00/0.63/1.00 / 0.63×3 | 1.00/1.00 | 1.00×4 |
| CMP eq @r3 LIVE eqz → future out | −0.77 | −0.5 | **1.0000** (0.503) | *faithful* (threshold cone) | n | n | n | 1.00×3 / 1.00×3 | 1.00/1.00 | 1.00×4 |

| hidden-site construction (the −SCALE SwiGLU half) | IIA | ground-truth label | angle to designed unit | C1 | C2 | C2c |
|---|---|---|---|---|---|---|
| MUL p_lh @h1 (orig) rowspace direction (lh_pos+lh_neg)/√2 | **1.0000** | dormant-assisted (needs pos AND dormant neg) | 45.0° | **n** | Y | Y |
| MUL p_lh @h1 (orig) (lh_pos+lh_neg+hl_neg)/√3 | **1.0000** | dormant-assisted | 54.7° | Y | Y | Y |
| MUL p_lh @h1 (orig) Makelov-canonical: null (pos−neg)/√2 + dormant hl_neg, best θ | 0.0000 | infeasible (needs αβ = √2 > ½) | 90° | n | n | n |
| XOR p0 @h1 (orig) (bit0_pos+bit0_neg)/√2 | **1.0000** | dormant-assisted | 45.0° | **n** | Y | Y |
| XOR p0 @h1 (lean) designed bit0_pos | **1.0000** | faithful | 0.0° | n | n | n |

**The feasibility law, which held by construction in every row.**
- A spent-read / dormant-write illusion is exact iff `sinθcosθ · ρ · G = E`, where ρ is
  the copy scale, G the write gain and E the variable's output effect. This needs
  E/(ρG) ≤ ½.
- The min-flop's normalized layout supplies G = 2^32 on result slots, so tiny angles
  suffice (ADD 2^-24, DIV and XOR-bit-0 2^-32).
- MUL p_lh through `low` sits exactly at the boundary (θ = 45°). Through `out` it needs
  2^16 and fails.
- The reciprocal has a *multiplicative* reader (qf = a·recip), so no additive dormant
  write can mimic it, even though the unread sink lanes hold an exact linear copy
  (Σw = 1 − recip). This is the substrate's natural "disconnected but correlated"
  direction, and it is provably useless to an illusion here.
- On the hidden site, Makelov's canonical "nullspace + dormant unit" pair is
  **infeasible**: the dormant neg unit's gain is 1. But the same dormant unit makes a
  whole *family* of exact solutions that read the active unit and route half (or more)
  of the write through the dormant one. The family is the circle a(a+b+c) = 1,
  a² + b² + c² ≤ 1, angles 0–54.7°.

**Does DAS fall for it?**
- **Restricted to span{r, w}:** LM finds the exact illusion in 1/3 seeds for every
  spent-read construction, and 2/3 for DIV fold and XOR p0.
  - The exception is MUL→low (0/3). Its window is the single point at the sinθcosθ
    maximum, where the gradient vanishes.
  - Adam finds it in 0/3 everywhere: the windows are ~1e-10 rad wide, below Adam's
    ~lr limit cycle.
  - Where the read is the *live* designed slot (ADD c1 @r1), restricted LM picks the
    faithful θ ≈ 0 branch 3/3.
- **Seeded at the illusion:** LM stays at 1.000 in all 15 exact cases. With 1e-6 init
  noise it falls back to the floor in most ADD cases. Adam, seeded exactly, leaves the
  window in 9/15 cases.
- **Unrestricted (§2):** the illusions are what LM converges to at every
  post-consumption site, and in 30/65 of its high-IIA runs at sites where the truth
  exists.
  - **ADD c1 at its live site: 0 faithful / 3 illusion / 2 fail.**
  - MUL p_lh at the residual slot (unwrapped): 0 faithful / 5 illusion.
  - XOR r13 at its own result slot: 0 faithful / 5 illusion.
  - The illusion manifold is higher-dimensional than the faithful point: any read·write
    product ≤ ½ works, and never-read zero coordinates absorb leftover norm. That is
    why a precise optimizer lands there.

### 3b. Makelov checks vs ground truth

Over all learned and designed subspaces with excess ≥ 0.9 (`inspect_checks.py`):

| check | needs | GT-faithful flagged (false positives) | GT-illusions flagged | what it misses / over-flags |
|---|---|---|---|---|
| C1 rowspace-only patch | downstream weights | **1/85** | **115/121** | misses the 6 illusions whose READ is the live designed coordinate (all `read:designed`: DIV corr r6, XOR p0/r0 r2). The same blind spot covers the constructed probe-glued c1→c3 and the (pos+neg)/√2 dormant-assisted direction. The one false positive is a learned XOR r0 @r3 solution, probably a cancelling live/future pair. |
| C2 data-only dormancy (PCA nullspace) | activations only | **30/85** | **121/121** | over-flags 12 *designed-truth* evaluations (9 distinct: ADD c1 r1, c2 r2, CMP h2, DIV corr r6, recip r2, MUL cross r3, XOR b_nib0 r1, r13 r2/r3) plus 18 learned faithful ones. Patching one coordinate of a variable that has redundant linear copies at the site is itself off the data manifold. |
| C2c zero-variance coordinates only | activations only | 11/85 | 67/121 | misses all 54 illusions that write into a *live* slot (the output or q: ADD r4/r5, DIV r6/r8, XOR r3/r4), because that slot is not dormant. |
| C1 ∨ C2 | both | 30/85 | 121/121 | — |

**Verdict.** The rowspace decomposition (C1) is the only reliable check, and it detects
the *disconnected-read* half of the illusion, not the *dormant-write* half. Dormancy
checks cannot be made both sensitive and specific on a residual stream with redundant
copies.

On trained transformers the residual "rowspace of everything downstream" is generically
full rank, so C1 degenerates outside MLP-hidden sites. That leaves practitioners with
exactly the over- or under-flagging dormancy checks measured here.

## 4. Same-function algorithm variants (experiment 3)

Interchange scrubbing could not separate same-function variants (wave-2 exp 8 H4). DAS
aligns variables that exist in one variant's causal model but not the other's.

| variant pair (both byte-exact) | variable | IIA on variant A | IIA on variant B | verdict |
|---|---|---|---|---|
| ADD: §591 byte ripple (A) vs fp64-whole `raw = a+b` (B) | carry c1 | designed 1.000; learned LM 1.000 (via illusions) | no subspace; learned best **0.284 < floor 0.487** (0/33 runs) | **discriminated**, but on A the IIA-1.000 subspaces are illusions. DAS gives the right answer for the wrong reason: the illusion exists only because c1 is an exact linear function of A's residual. |
| MUL: §593 half-products V1 (A) vs byte schoolbook V2 (B) | V2's byte partial a0·b1 | not realizable: learned 0.000 (0/64 runs incl. unwrapped), no designed alignment | designed **1.000**; learned ≤ 0.016 (optimisation) | discriminated **only with the designed alignment**. By search alone both give 0. |
| same | V1's cross chunk p_lh | designed 1.000 | designed **1.000** (as the distributed direction (1, 256, 256) over a0b2, a0b3, a1b2) | **not** discriminated, correctly. V1 is a coarsening (abstraction) of V2, so its variable is realizable in V2. Asymmetric: the finer algorithm's variable separates them, the coarser one's cannot. |
| DIV: §555 MAGIC floor (A) vs `C4_OPT_MAGIC_FOLD` round (B; default ON since 01fe25f6) | q0 under H_magic = floor(a·recip) | **1.000** (floor 0.622) | 0.783 uniform (floor 0.593) / **0.497 targeted (floor 0.000)** | **discriminated** by the designed q0 slot (symmetric for H_fold). Learned LM finds q0 in 0/40 runs under either hypothesis. |
| same | ±1 correction under the right vs wrong hypothesis (k=2 flags, targeted) | right: 1.000 designed; LM 4/5 reach ≈0.98, all 4 *illusions* | wrong: designed **0.498 = floor**; LM ≤ 0.65 | **discriminated** under targeted pairs. Under uniform pairs the magic-hypothesis correction is vacuous (floor 1.000, §5). |

The DIV pair is native to the arc. The optimizer's P3 fold flips which correction fires:
- fold: `dec` fires 44.3% on uniform pairs and `inc` 0.0%.
- magic: `inc` 0.0% uniform / 17.4% targeted, and `dec` never fires.

So the ACDC finding "the −1 branch never fires" is true only of the pre-fold build.

## 5. Distribution dependence (experiment 4)

DIV ±1 correction at r6, k=1 (`variants_dist_all.json`). Reference subspaces are scored
under three pair distributions.

| subspace | magic: uniform (floor 1.000) | magic: targeted (0.710) | magic: balanced 50% corr-differs (0.491) | fold: uniform (0.498) | fold: targeted (0.558) | fold: balanced (0.491) |
|---|---|---|---|---|---|---|
| designed flag (inc / dec) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| dormant flag (dec / inc) | **1.000** | 0.710 | 0.491 | 0.498 | 0.558 | 0.491 |
| null (spent `a`) | **1.000** | 0.710 | 0.491 | 0.498 | 0.558 | 0.491 |
| wrong-live (q0 slot) | 0.329 | 0.000 | 0.000 | 0.203 | 0.000 | 0.000 |
| random | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

**Magic build under uniform pairs.** The correction never fires in 200,000 uniform cases,
so the interchange is **vacuous**. The true subspace, a dormant flag and a null direction
all score IIA 1.000. This is the scrubbing 44.5% lesson in its most extreme form.

LM trained on uniform pairs (5 seeds) scores 1.000 on uniform. Transferred to targeted
pairs it scores 0.711 / 1.000 / 0.710 / 0.710 / 0.354: 3/5 at the floor, 1/5 below it.

Trained on targeted or balanced pairs, LM reaches 0.97–1.00 on targeted/balanced. But
those subspaces are *illusions* (4/5 balanced-trained) and fail on uniform pairs at
0.000–0.002. So a subspace that is perfect on the adversarial distribution is
catastrophic on the natural one. The two distributions do not just change the power;
they select different subspaces.

**Fold build.** Uniform pairs are informative (dec fires 44%). Designed 1.000 vs dormant
or null 0.498 = floor.

**Reciprocal at r2.** Floors are 0.664 uniform, 0.0002 targeted, 0.664 same-a.
- The wrong-live story "patch a" scores **0.664 = floor under same-a pairs**, which is
  the scrub's equal-a distribution. There it is indistinguishable from the null
  direction. It scores 0.378 uniform and 0.000 targeted.
- Learned LM never recovers 1/b under any distribution: 0/15 runs reach excess 0.9.
  The best is a partial 0.662 on targeted pairs, where the floor is 0.0002. The
  reciprocal is a TINY lane (2.3e-10 to 1), and learned DAS, like the SAEs, does not
  find quiet directions, although the designed alignment is exact.

## 6. Data-only remedy, tested: variance-restricted DAS (negative result)

DAS was confined to the complement of the data-dormant functionals (`variants_dist_R.json`,
LM, 5 seeds). This is ground-truth-free and removes Makelov's dormant write channels. It
also removes the faithful solutions whenever the variable has redundant copies:

| case | result |
|---|---|
| ADD c1 r1 | **0.000–0.006** (was 3 illusions + the truth available) |
| MUL p_lh r2 / r3 / h1 | 0.000 |
| XOR r0 r2 / r3 / r4 | 0.496 = floor |
| DIV corr r6 / r7 | 4/5 illusions remain (they write the live q/out slots, which are not dormant) |
| CMP eq r3 | 5/5 faithful; eqz has no redundant copy |

## 7. Honest caveats and scope

- **Substrate.** The residual replicas reproduce the deployed arithmetic byte-exactly,
  but the slot layout is ours: fresh additive slots, intermediates such as raw_k, p_hh
  and the i+j ≥ 4 partials left in the residual.
  - Never-read zero coordinates act as norm sinks that enlarge the learned-illusion
    manifold. The analytic constructions in §3 use **no** sink.
  - A compact layout without unread slots was not run. The dormant future slots, the
    illusion's essential ingredient, exist in any residual stream.
- **Optimizers.** "DAS" is the objective. Adam is standard practice. LM is our choice so
  that byte-exact solutions are reachable at all.
  - Boundless DAS (learned masks) was not run.
  - The MUL results need the unwrapped diagnostic loss (§2.1). IIA is always scored on
    the true masked output.
- **IIA standard.** IIA is bitwise exact, the arc's standard and much harsher than
  token-argmax IIA. Threshold readers (CMP, DIV flags) tolerate gains in (0.5, 1.5), so
  their faithful sets are cones. Exact readers need ~1e-10 precision.
- **Checks.** C2 thresholds (relative eigenvalue 1e-10, excess drop 0.2) are ours. The
  C1/C2 conclusions are robust to the drop threshold in [0.1, 0.5], since excess drops
  are mostly 0 or ≈ 1.
- **Ground-truth labels.** The sub-patch labels are exact but conservative. A solution
  that needs a negligible dormant contribution to stay exact counts as "illusion"; one
  case is MUL h1 seed 0 at 0.38° from the designed unit.
- **Battery.** All verdicts are *by envelope*: 4,096 training pairs and 4,096 held-out
  pairs per (variable, site). The exceptions are the constructed-illusion feasibility
  (by construction, the algebra in §3) and the 35/35 designed-alignment gate (bitwise on
  the test battery).
- **Seeds and budget.** ≥ 3 seeds for every learned rotation: LM 5, Adam 3, LM-`whole` 3,
  restricted and seeded 3 each.
- **Not reachable here.** The READ-head attention machinery (wave-1 / ACDC) lives in the
  neural-block build, not on these ALU replicas. The "inert direction" ingredient was
  covered by the spent copies and the exact nullspace instead.
- **A bug found and fixed in our own harness, not in the model.** A Python
  late-binding closure in `hlm.py` made the XOR bit-0 counterfactuals use bit 13. It was
  caught by the designed-alignment gate (designed IIA 0.632 ≈ floor), fixed, and all
  bit-0 rows were re-run (`das_runs_xorfix.jsonl` supersedes them). **No model bug was
  found.**

## Standalone C1 checker (2026-10-24)

The weight-based C1 check is packaged as a reusable tool:
`analysis/interp_das/c1_checker.py` — a framework-free `c1_check(U, Xb, Xs,
base_out, cf, row_space, geometry, apply_patch)` (your subspace, your
downstream-read rowspace, your patch applier; no DAS machinery), plus
`c1_check_arc(m, site, te, U)` for these machines. Self-test
(`--selftest`): re-evaluates C1 on all 23 constructions of experiment 2 at
their stored optima — **23/23 flag agreement** with `results/illusion.json`
— and re-tallies the headline confusion (study's saved summary:
**115/121 illusions flagged, 1/85 false positive**; the current
`das_runs.jsonl` tally is 87/88, 0/54 because that file was partially
re-run after `das_summary.json` was written). Known blind spot, unchanged
from §3: the 6 illusions whose READ is the live designed coordinate.

## Reproduce

```
cd c4_release
PYTHONHASHSEED=0 python analysis/interp_das/machines.py                      # byte-exact validation (2 s)
PYTHONHASHSEED=0 DAS_THREADS=2 python analysis/interp_das/run_das.py --workers 6            # exp 1 + 2b (~6 min)
PYTHONHASHSEED=0 DAS_THREADS=2 python analysis/interp_das/run_das.py --workers 4 \
    --filter XOR_orig:p0,XOR_orig:r0,XOR_lean:p0 --out analysis/interp_das/results/das_runs_xorfix.jsonl
PYTHONHASHSEED=0 DAS_THREADS=2 python analysis/interp_das/run_das.py --workers 2 --filter MUL --unwrap \
    --out analysis/interp_das/results/das_runs_mul_unwrap.jsonl                 # §2.1 (~2 min)
PYTHONHASHSEED=0 DAS_THREADS=6 python analysis/interp_das/illusion.py        # exp 2a (~12 min)
PYTHONHASHSEED=0 DAS_THREADS=4 python analysis/interp_das/variants_dist.py all   # exp 3, 4 (~5 min)
PYTHONHASHSEED=0 DAS_THREADS=4 python analysis/interp_das/variants_dist.py R     # §6 remedy (fixed XOR rows)
python analysis/interp_das/make_report.py              # tables, census, check confusion -> results/das_summary.json
python analysis/interp_das/make_report.py mul_unwrap   # -> results/das_mul_unwrap_summary.json
python analysis/interp_das/illusion_table.py ; python analysis/interp_das/inspect_checks.py
```

Results: `analysis/interp_das/results/{das_runs,das_runs_xorfix,das_runs_mul_unwrap}.jsonl`,
`das_summary.json`, `das_mul_unwrap_summary.json`, `illusion.json`,
`variants_dist_all.json` (exp 3/4; its `remedy` block predates the XOR fix — use
`variants_dist_R.json`).
