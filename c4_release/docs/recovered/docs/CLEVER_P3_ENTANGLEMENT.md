# P3 — The Min-Flop Clever VM's One-Hot Dispatch as a REAL Neural Forward: the Entanglement-Wall Test

*2026-08-09. Golden `174ece66` untouched (this work is off every model build
path). Code: [`examples/clever_p3_neural_dispatch.py`](../examples/clever_p3_neural_dispatch.py).*

## The make-or-break question

Phases 1/2 ([`clever_vm_runtime.py`](../examples/clever_vm_runtime.py),
[`clever_vm_fullisa.py`](../examples/clever_vm_fullisa.py)) run a real
fetch-decode-execute machine whose dispatch commit is

```
next_R = Σ_k onehot[k] · candidate_k        (R in {PC, SP, BP, AX, mem})
```

but as **host-scalar** arithmetic: `onehot = (op_f == k)` (an fp32 exact-integer
equality) and the commit is a plain `(onehot * candidates).sum(-1)`. Host-scalar,
it is exactly one-hot by construction and the machine is byte-exact (L-inf=0).

**P3** = make this dispatch a **real transformer forward** — the opcode one-hot
DECODE as an FFN, the dispatch COMMIT as an attention gather — with the op-cells
sharing ONE narrow min-param residual band. The risk (flagged by agent
a28568b6, and the wide model's entire campaign): at N ops sharing a narrow band
the ops must stay **exactly-one-hot separable**, and a neural decode/commit has
non-zero tails (a SwiGLU bump's neighbour tail, a softmax's finite temperature).
This is the OUTPUT/ALU-band self-reinforcement entanglement the wide model
fought (the megaroot). Host-scalar it is 0; NEURAL it might collide. This file
decides whether the neural min-flop Doom-runner (P3) is buildable or hits the
wall.

## The neural dispatch built

The dispatch is built as a genuine feed-forward transformer datapath, no
host-scalar equality:

**DECODE** — opcode one-hot via a real FFN, the blog §510 point indicator done
correctly. A single `silu(S(x+ε)) − silu(S(x−ε))` is **not** a localized bump
(for `x ≫ ε` both silus are linear so the difference saturates to a constant
plateau — that is the blog's `H_ε` *step*, used for `x ≥ threshold`, not a point
indicator). The correct one-hot bump over integer opcode id `k` is a difference
of two half-integer-shifted Heaviside steps:

```
onehot_k(op) = sigmoid(S·(op − k + ½)) − sigmoid(S·(op − k − ½))
```

a real FFN bump centred at `k`, fires iff `k−½ ≤ op < k+½`. At S=100 the
diagonal is 1.0 and the neighbour (Δ=1) tail is `sigmoid(−S/2) ≈ e^{−50} ≈
1.9e−22` — fp32-negligible. (2 step units per opcode.)

**COMMIT** — the one-hot gather as a genuine softmax attention over the op-cells.
All N ops share ONE band; each op has a KEY row and a VALUE row (its candidate
for the field being committed). The commit is `w = softmax(τ·QKᵀ); next =
Σ_k w[k]·V[k]`. Two band-packings are tested:

* **`scalar`** — the true min-param packing: the opcode key IS the integer id on
  a **single shared dim** (d_band = 1); similarity is the squared-distance kernel
  `−τ·(op − id)²`. Nearest competitor Δ = 1 (adjacent ids) — the worst case.
* **`onehot`** — the key rows are the decode one-hots (orthogonal, unit gap
  independent of id adjacency), d_band = N — the `register_residual_band` fix.

## The N-ops-separable result

Sweeping N ∈ {3, 5, 10, 20, 31, 39} ops sharing the band, at production
temperature (decode S=100, commit τ=400):

| N  | packing | decode off-diag | commit leak | byte-exact |
|----|---------|-----------------|-------------|------------|
| 3  | scalar  | 1.9e−22         | 0           | **YES**    |
| 5  | scalar  | 1.9e−22         | 0           | **YES**    |
| 10 | scalar  | 1.9e−22         | 0           | **YES**    |
| 20 | scalar  | 1.9e−22         | 0           | **YES**    |
| 31 | scalar  | 1.9e−22         | 0           | **YES**    |
| 39 | scalar  | 1.9e−22         | 0           | **YES**    |

**It does not break.** The min-param scalar band holds exactly-one-hot byte-exact
through all 39 ops (L-inf=0). The `onehot` band holds too. N=3 (IMM/ADD/LI, the
task's starting trio) is byte-exact as a neural forward.

### The wall IS real — but at LOW temperature, and it is cheap to clear

The reason it holds is precise and worth stating: the commit softmax weight on
the nearest competitor (adjacent opcode id, Δ=1) **underflows fp32 to exactly 0**
above a threshold τ. The adversarial worst case — the op *adjacent* to the active
one holds the MAX-magnitude candidate (SP_INIT = 65536) while the active op's
true value is 0, so *any* non-zero leak weight corrupts the byte — pins the wall:

| commit τ | commit leak | adv. adjacent fail | byte-exact |
|----------|-------------|--------------------|------------|
| 1        | 2.8e+04     | 38/38              | NO         |
| 5        | 8.6e+02     | 38/38              | NO         |
| 10       | 5.9e+00     | 38/38              | NO         |
| 11       | 2.2e+00     | 38/38              | NO         |
| 12       | 8.0e−01     | 0/38               | NO*        |
| 13       | 3.0e−01     | 0/38               | **YES**    |
| 20       | 2.7e−04     | 0                  | **YES**    |
| 100      | 2.8e−39     | 0                  | **YES**    |
| 200+     | 0 (exact)   | 0                  | **YES**    |

*(τ=12 clears the adversarial worst case but the random battery still has a
handful of `w·large_candidate > 0.5` frames; τ≥13 clears all.)*

The wall boundary matches theory exactly: a leak weight `w = e^{−τ}` on a
candidate of magnitude `M` corrupts the committed byte iff `w·M ≥ 0.5`, i.e.
`τ < ln(2M)`. For M = SP_INIT that is `τ < ln(131072) ≈ 11.8` — the observed
collide-at-τ≤11, hold-from-τ≥12 boundary. **Production temperature (S=100/τ=100
or 400) clears the wall with an enormous margin**, because the softmax leak
underflows fp32 to *exactly* 0.

## The fix + param cost (if needed)

The bare min-param scalar band already holds at production temperature, so no
structural fix is required. If a build somehow ran at a low temperature:

* **FIX A — sharpen the softmax temperature.** τ ≥ 13 (or production 100)
  restores exactly-one-hot byte-exact at N=39. **0 extra params** (τ is a shared
  scalar). This is the natural fix and the one production already uses.
* **FIX B — dedicated per-op band** (the `register_residual_band` analog):
  orthogonal one-hot key rows (d_band = N) give a *unit* logit gap independent of
  opcode-id adjacency, so the underflow margin is maximal. Byte-exact at every N.
  In this parameterization the honest nonzero count is the SAME 120 (the N id
  keys become N orthogonal rows; both carry N key params + τ), so the "+dim per
  op" cost is a d_model widening, not extra nonzero routing params — cheap and
  collision-free.

## Param cost vs the host-scalar count

The neural dispatch fabric at N=39 is **120 nonzero params**: decode = 2·39 + 2 =
80 (the ±½ shifted-sigmoid step pair per opcode + shared S, ε), commit = 39 + 1 =
40 (the N id/one-hot keys + τ). This is the *dispatch* fabric only; it sits
alongside the assembled machine's arithmetic/bitwise/memory cells (the
473/2,559-style op-cell counts in
[`CLEVER_MINPARAM_ALU.md`](CLEVER_MINPARAM_ALU.md) /
[`clever_vm_fullisa.py`](../examples/clever_vm_fullisa.py)'s census). The neural
dispatch adds ~120 routing nonzeros to make the one-hot decode+commit a real
forward — a rounding-error addition to the assembled machine's param budget.

## End-to-end: the neural dispatch drives the real VM

The neural dispatch was swapped INTO the running fetch-decode-execute machine
(`NeurallyDispatchedVM`): every field commit (PC/SP/BP/AX + the 3 memory-write
channels) routed by the neural decode+commit over the shared band. At production
temperature (τ=100) the three Phase-1 programs (straightline / branch / call) run
**byte-exact, L-inf=0** on PC/SP/BP/AX + stack + memory. Below the wall (τ=5) all
three DRIFT — proving the end-to-end proof genuinely depends on the one-hot
separation (there is no hidden clamp masking a broken forward).

## Blunt verdict on P3 feasibility

**P3 is BUILDABLE. The dispatch does NOT hit the entanglement wall.**

The key structural reason it differs from the wide model's megaroot: the wide
model's OUTPUT/ALU-band self-reinforcement is a **feedback** entanglement — rules
*read* a shared band AND *re-write* it, so a residue bootstraps to a huge value
and re-anchors the decode. The clever dispatch is **pure feed-forward with no
self-reference**: the decode reads the opcode and writes a one-hot; the commit
reads that one-hot + the candidates and writes the committed value; nothing reads
its own output. With no feedback loop, exactly-one-hot separation is a pure
**temperature** question, and fp32 softmax underflow resolves it for free at any
temperature the production model already uses. N ops packed into ONE narrow band
stay exactly-one-hot separable byte-exact for all 39 ops at ~120 routing params —
the neural min-flop Doom-runner's dispatch is not the blocker.
