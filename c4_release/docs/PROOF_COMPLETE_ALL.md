# PROOF_COMPLETE_ALL — closing the BATTERY-only and open items of the proof ledger

*[draft — AI-written, pending review]*

Branch `proof/complete-all` (worktree `.claude/worktrees/proof-complete-all`). Base: `rebuild/05b-v2`
a37dbec4 merged with `minflop-canonical` 33b9847f, then re-merged with `minflop-canonical` after v2
landed (a07f1a1f / 90a17fa0). The 0.5B weights under proof are the **final v2 package**,
state-dict sha `8306321d…` (915,996 non-zeros). Every 0.5B script asserts that hash.

Four sub-agents worked on their own branches. Their docs are merged here and summarised in §3–§6:

| sub-agent | branch | doc |
|---|---|---|
| `units05b`: 0.5B unit lift, MUL/SHL/SHR, markers | `proof/complete-all-units05b` | `PROOF_CA_UNITS05B.md` |
| `mem05b`: compaction hole H1, latest-wins at short gaps | `proof/complete-all-mem05b` | `PROOF_CA_mem05b.md` |
| `mpstep`: fp64/fp32 composed step, unit lemmas, CAM/fetch invariants | `proof/complete-all-mpstep` | `PROOF_CA_MPSTEP.md` |
| `verify`: pipelined sound verify, lane memory, Doom shim, E1M1 seam | `proof/complete-all-verify` | `PROOF_CA_VERIFY.md` |

The coordinator's own work is the **certified interval forward (CIF)** for the 0.5B (§2). It proves
order invariance and per-trace step correctness, and so the equivalence of every 0.5B optimization
with the plain loop. The coordinator also ran the stale re-runs (§7).

Every verdict below is a queue job in `~/c4_runs/proof_queue/done/<id>.json`.

<!-- RESULTS-TABLE -->

## 2. Order invariance of llmvm-qwen2.5-0.5b: the certified interval forward

### 2.1 Statement

**Family F (assumptions A1–A8).** F is the set of fp32 executions of the stock Qwen2 forward on the
stored weights that satisfy:

- **A1 (sums).** Every matrix product, dot product and reduction is any binary tree of fp32
  additions of its terms. Products are rounded separately or fused (FMA), or the whole sum is
  computed at ≥ fp32 precision and rounded once. Zero weights add exact zeros, so sparse and dense
  kernels are both covered. No TF32.
- **A2 (two-operand ops).** RoPE products/sums, SiLU·up, residual adds, the RMS scale and the
  norm weight are each correctly rounded. `mean` is fl(S/896), fl(S·fl32(1/896)) or fl(S·fl64(1/896)).
- **A3 (rsqrt).** Relative error ≤ 2^-22, and exact on powers of 4.
- **A4 (exp / softmax).**
  - exp(0) = 1 exactly; otherwise relative error ≤ 2^-22 plus 2^-149 absolute.
  - Softmax subtracts the computed maximum, or uses an online rescale with factors ≤ 1 over key
    blocks of ≥ 16.
  - The exponent may be formed as s·c − m·c.
- **A5 (silu).** silu(x) = x for x ≥ 32; silu(x) ∈ [−2^-148, 0] for x ≤ −104; otherwise relative
  error ≤ 2^-20 plus 2^-149 absolute.
- **A6 (RoPE).** inv_freq is HF's CPU fp32 table. The angle is fl(pos·inv_freq). cos/sin
  absolute error ≤ 2^-22.
- **A7 (scores).** q·k in any order, optionally with q and k each pre-multiplied by fl(√(1/8))
  (SDPA math path, lean runner).
- **A8 (masks).** Masked keys contribute exactly 0 (−inf mask). Lanes never read each other
  (O3, PROVEN `opt-05b-lane-separation`).

**Theorem CIF(τ).** Let τ be a token stream: a program's prompt plus its reference-VM trace. If
`cif_run.py` certifies τ, then **every** execution in F of the greedy loop on that prompt emits
exactly τ's trace, HALT included. Certification means that at every prediction position, the
lower bound of the target logit exceeds the upper bound of every other reduced-vocabulary logit.

**Proof.**

1. Each operation rule in `cif05b.py` maps boxes (center C, radius R) to a box that contains the
   value computed by every execution in F. So by composition, every value any execution computes
   for row t lies in CIF's box.
2. Induction on positions. Every execution's input at position t+1 is τ[t+1], because the
   previous argmax was forced. The vocabulary reduction is lemma V, PROVEN `05bstep-decode-lemma`.
3. R = 0 means "every execution computes exactly C". Exactness is carried by lemma SNAP below,
   not assumed.

**Lemma SNAP** (`snap_reduce`, used for every linear map and for the RMSNorm sum of squares).

- **Setup.** Split the terms: good terms are multiples of 2^e (e = ⌈log2 Σ|t|⌉ − 24) with exact
  centers. Everything else is a perturbation: the bad terms plus the input radii.
- **Claim.** Suppose (1+u)^(n+1)·perturbation + 2n·2^-149 < 2^(gg−25), where gg is the lowest
  good lsb (or ⌊log2 min|good|⌋ if all good terms share a sign). Then in every summation tree,
  fused or not, every node whose good part is non-zero rounds back to exactly that good part.
- **Why.** That good part is an fp32 number of magnitude ≥ 2^gg, so its half-gap is ≥ 2^(gg−25).
- **Consequence.** The result is exactly Σgood if that is non-zero, and ≤ (1+u)^n·perturbation
  otherwise.
- **Role.** This lemma lets the 2^40 RMS variance, the ±1.5 bit lanes and the divide's grid
  arithmetic stay exact under every order. It generalises lemma E/E-FMA of the radix-16 divide.

**Attention** (`CIF.attention`).

- **Relative scores.** Scores are bounded relative to the best key j*. The query radius enters a
  difference as Σ qr·|k_j* − k_j|, which is correlated between the two scores. Each score's own
  rounding is γ(n_big + 1)·Σ|q||k|, with n_big ≤ the number of significant dims of q and of k.
  Each node error is ≤ min(u|node|, |smaller child|), so insignificant terms cost only their own
  mass.
- **Hard rows** (non-target mass < 2^-26).
  - The target weight is exactly 1, since exp(0) = 1, and the denominator is exactly 1.
  - The output is v_j* exactly if v_j* is exact and the tiny mass times |v| is below its half-gap.
  - Online softmax is covered: the target's block has m = s_j*, and later rescale factors are
    exp(0) = 1.
- **Soft rows.** Weights get interval bounds. The output is a + Σp_j(v_j − a), with a = v_j*,
  using Σp = 1 in reals. A |a|·γ term covers the rounding of Σp̂ − 1.

### 2.2 Implementation assumptions checked on the real libraries

| item | job | status |
|---|---|---|
| A3/A4/A5 on every finite fp32 input, A6 on all 32,768×32 RoPE angles, torch CPU | `ca-cif-impl-cpu-{0..7}of8` | <!-- impl-cpu --> |
| same on CUDA (plus hard-softmax/SDPA one-hot TEST) | `ca-cif-impl-cuda` | <!-- impl-cuda --> |
| every aten op of 11 runner configurations is in an A1–A8 class (lean csr/dense × compact/grouped/stock-SDPA, LaneStepper B=3, SpecLanes S=35 × rowblock 0/35 × bmm/SDPA) | `ca-cif-op-inventory` | **PROVEN** |

What is **not** covered:

- **Fused GPU attention kernels.** A fused kernel's internal exp formula is covered only by A4's
  clauses. The one-hot property is a TEST, not a proof of the kernel.
- **FlashAttention-2 style FMA exponent.** A kernel that forms the exponent with an FMA,
  fma(s, c, −fl(m·c)), would violate "exp(0) = 1 for the max key". PyTorch's fp32 SDPA does not
  use FA2.
- **HF's own Python on GPU.** Not op-traced: tracing it needs the dense 494M model, which this
  machine must not build. It runs the same op classes as the stock path.

### 2.3 Results

<!-- CIF-RESULTS -->

### 2.4 Optimization equivalence theorems (0.5B)

Each theorem has the form "runner X on program p emits the plain greedy loop's tokens". Each
follows from CIF(τ_p) and the membership of both runners in F:

| optimization | theorem | status |
|---|---|---|
| incremental KV cache vs full / chunked recompute (any chunk) | both in F (A1, A8) ⇒ both emit τ_p | PROVEN for every certified p |
| lean runner: exact-zero support, dedup head, √(1/8) pre-scale | in F (O4 PROVEN exact-zero skipping; A7 pre-scale) | PROVEN for every certified p |
| CSR vs dense vs COO kernels, CPU vs GPU, any GEMM shape | A1 (order, FMA, split-K) | PROVEN for every certified p (with ca-cif-impl-cuda for GPU elementwise) |
| `--rowblock S` | GEMM row-blocking is a summation-order choice (A1) | PROVEN for every certified p. On certified programs rowblock is **not needed** for correctness. The v1 GPU flips are v1-only: the negative control below rejects them on v1 |
| LaneStepper / lane batching | O3 lane separation (PROVEN) + masked padding (A8) | PROVEN for every certified p |
| CUDA graphs | replay executes the captured op sequence (same op classes) | PROVEN for every certified p, given that capture semantics replay the same kernels |
| chunked speculative verify (SpecLanes) | verify argmax = τ_p at every chunk position for every draft (any execution in F), acceptance = longest prefix with draft == argmax ⇒ accepted stream = τ_p | PROVEN for every certified p |
| bf16 / fp16 | not in F | UNSOUND (measured 4/11, 0/11) |
| compaction | changes the context (not a re-ordering) | owned by the compaction proofs (§4) |

<!-- REST -->
