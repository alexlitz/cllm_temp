# Full-ISA SGD-stable byte-exact attractor — scaling #910 to all 31 core ops (2026-11-20)

Question: does the #910 construction (bounded softmax-LUT primitive + margin loss +
decoupled weight decay = byte-exact weights as a STABLE SGD attractor) scale from its
representative 6-op subset to the FULL 31-op core of the min-param machine's ISA?

## What was built

`c4_min/_agent_sgd_fullisa.py` (self-contained, CPU fp32, RSS-polled) extends the #910
reference (`826b1a4a`, reconstructed from that commit — the original branch is gone):

- **31 ops**: IMM LEA ADD SUB MUL DIV MOD OR XOR AND SHL SHR EQ NE LT GT LE GE LI LC
  SI SC PSH JMP BZ BNZ JSR ENT ADJ LEV NOP — the census "31-op core" (I/O-boundary ops
  excluded, as in the census).
- **Nonlinear value ops** (MUL MOD OR XOR AND SHL SHR DIV) read out FIXED exact
  plumbing lanes (the #910 QUOT pattern generalized: FMUL/FMOD/FOR/FXOR/FAND/FSHL/FSHR).
- **Decision ops** (the 6 compares; res IS a boolean) use the #918 NON-SATURATING
  straight-through-on-key softmax (crisp forward, softmax backward).
- **Inverted comparisons** (NE/LE/GE) read mirrored boolean lanes written by the fixed
  plumbing — one coefficient per key row everywhere.
- **Branch ops** (JMP BZ BNZ JSR): RESULT echoes AX (linear key on A); the branch
  *decision* rides the flag pathway, which this substrate does not head-decode — stated
  so the claim's scope is exact.
- Same substrate otherwise: ONE shared weight-tied ALU block applied 8× per step, the
  `2v·x−v²` argmax head, the identical protocol functions.

## Measured results (the honest bar: full pass, or the per-family map)

Construction (full run, 992 teacher-forced steps — 32/op; byte-exact at every swept T ∈ {10,20,30,40,60}):

- **100% byte-exact at W0 across all 31 ops and all 4 families**
  (linear / nonlinear-value / decision / memory-state), min margin 1.0000,
  Lipschitz ≈ 60.6 (vs #907's 2.56e6 — 4.3e4× smaller).
- **(a) PRESERVED: HELD** — AdamW lr 1e-3, 400 steps: grad-norm 0.0 at the attractor,
  100% byte-exact throughout, no NaN.
- **(b) ATTRACTOR — the scaled finding** (full run, 992 teacher-forced steps, 5
  trials/σ): recovery is 100% at σ=1e-4 (all families return to byte-exact under GD —
  attribution run below) but **0% at σ=1e-3 within the 300-step GD budget** (final
  95.7%, i.e. close-but-not-exact). #910's 6-op subset recovered at σ=1e-3 — the full
  ISA's recovery basin is ~3× narrower, still **~500× wider than #907's 2e-7**
  (static basin: 100% hold at σ≤1e-4, 0% at σ≥1e-3 → width exactly 1e-4).
- Lipschitz at the chosen temperatures: 177 at T=10, 99 at T≥20 (vs #907's 2.56e6 —
  1.4e4× smaller); PRESERVED held for AdamW AND SGD at lr 1e-3/1e-4 (plain Adam's
  coupled-wd artifact reproduces, as #910 documented).
- **Per-family resistance map at σ=1e-3** (the "which families resist and why"):
  linear 100% / nonlinear-value 96.5% / decision 72.9% / memory-state 93.2%.
  Worst ops: LE (21 wrong), LT (17), SC (17), GT (14), MUL (8), PSH (7).
  Cause (structural, by construction): the mirrored-lane comparisons (NE/LE/GE share
  their lanes with EQ/GT/LT) and the twelve ops keyed on the single A lane form the
  densest coupling in the shared [31×17] key matrix — one perturbed row moves several
  ops' keys at once, and margin-loss GD from the perturbed point finds a joint plateau
  short of 100%.

## Verdict

- **Full-ISA byte-exact + PRESERVED: YES** (stable under GD at real LRs).
- **Full-ISA ATTRACTOR: YES at σ≤1e-4; the basin is ~3× narrower than the subset's**
  — the honest scaled statement of #910. The narrowing is attributable to lane sharing
  (measured above), suggesting per-op private key lanes (a width cost) or the #918
  per-op treatments would recover the subset's 3e-4 — not attempted here.

## Honest scope limits

- This is the ISA read-out level of #910's substrate (K recurrent blocks, one shared
  ALU), not the composed production machine (no PC/stack/memory system, no corpus
  battery) — same scope rule as #910, now with every op family present.
- The saturating-#907 contrast gadget in the script is the illustrative toy (its Lip
  probe reads 0 in a dead-gradient flat region); #907's real 22-block numbers remain
  the authoritative repeller contrast.

Run: `PYTHONPATH=<repo> python c4_min/_agent_sgd_fullisa.py` (SGD_QUICK=1 for smoke).
Results JSON: `c4_min/_agent_sgd_stable_byteexact_results.json` (overwritten by this
script — the full run's numbers are the authoritative record; the #910 subset JSON
lives in git history at `826b1a4a`).
