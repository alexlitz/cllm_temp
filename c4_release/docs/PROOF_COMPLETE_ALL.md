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

## 1. Summary (snapshot 2026-11-24 ~23:00)

| target in the brief | outcome |
|---|---|
| (1) 0.5B unit lemmas lifted to all admissible contexts | H_NOM **PROVEN** for every context (75 FIXED heads, MSEL). H_ROW for all contexts **OPEN**; it is **PROVEN per trace** by CIF. |
| (1) MUL/SHL/SHR decompositions | SHL/SHR **PROVEN**, all 2^64 operands, cond. N, H_ISO, H_ROW(emission). MUL bit-products and column sums **PROVEN**; column-digit thresholds **OPEN** |
| (2) order-robust margins / optimization equivalences | New certified interval forward (CIF, §2). Under A1–A8, **every** fp32 execution emits the reference tokens on each certified program. Under the original A5: battery 11/11 (`ca-cif-battery-r2`), 19/31 divide-gate and 59/87 edge-grid programs. **But torch violates that A5** (silu flushes to −0.0 on [−104, −88.72]). A5 has been widened, and every CIF claim is being re-run as `-r3` (**QUEUED**). Corpus88 is **QUEUED**. Runner membership in F **PROVEN** (`ca-cif-op-inventory`). So KV cache, chunking, lanes, CUDA graphs, `--rowblock`, chunked speculative verify and the lean runner equal the plain loop on every certified program. **Counterexample at the value level**: the divide pipeline's L3 accumulator is order-dependent (`ca-cif-internal-order-cex`, 15 vs 22.5 grid units); no token flip found |
| (3) composition "next frame = reference step" | 0.5B: **PROVEN per certified trace** (CIF is exactly this composition, machine-checked); for all programs **OPEN** (needs H_ROW). fp64/fp32: **PROVEN** (`ca-mpstep-compose`) |
| (4) compaction hole H1; latest-wins 1/11/35 | H1 **PROVEN** (≥ 25,367 nats, corrects the 1.09M hand figure). Gap 1 is **impossible** by grammar (minimum feasible gap 8). Gap 35 is **PROVEN** (≥ 24). Gap 11 (8–14) is **OPEN** with BATTERY 10/10 exact; it is proven per trace where CIF certifies |
| (5) fp64/fp32 composition, fetch/CAM unbounded, PRTF, lane memory log, pipelined verify, Doom shim, E1M1 seam | all **PROVEN** on stated domains. Defects found along the way: pipelined chunk-label replay (fixed), I/O-hybrid stdout (fixed), Doom `--resume` stale cells, E1M1 short-round / fd / non-hex seams (open) |
| (6) STALE re-runs | deployed fp64 + fp32 limbs **PROVEN** (earlier), lean-support on v2 **PROVEN** (`ca-opt-05b-lean-support-v2`), gather-FFN **PROVEN**. A1 interp_proof (memory-fixed), opt passes, fused cells, sorted-KV are **QUEUED** |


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
- **A5 (silu), widened 2026-11-25.**
  - silu(x) = x for x ≥ 32.
  - For x ≤ −80, any value in [silu(x)(1+2^-20) − 2^-149, 0]: flush to zero is allowed.
  - Otherwise relative error ≤ 2^-20 plus 2^-149 absolute.
  - Why it was widened: the original A5 (relative error down to −104) is **REFUTED for torch CPU and CUDA**
    (`ca-cif-impl-cpu-2of8`, `ca-cif-impl-cuda`). silu(x) returns −0.0 for x ∈ [−104, −88.72], because
    exp(−x) overflows in x/(1+exp(−x)); there are 2,002,408 such inputs.
  - The box rule now contains 0 there (commit 9e3c2aed).
  - The impl-check shards that passed under the old A5 also satisfy the wider one, since the old bound is
    the stronger one. Shard 2 and CUDA are re-checked as `-r2`.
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
| A3/A4/A5 on every finite fp32 input, A6 on all 32,768×32 RoPE angles, torch CPU | `ca-cif-impl-cpu-{0..7}of8`; `-2of8-r2` | 7/8 shards **PROVEN**. Shard 2 **REFUTED** the original A5 (silu flushes to −0.0 on [−104, −88.72]). A5 has been widened; `-2of8-r2` is **QUEUED** |
| same on CUDA (plus hard-softmax/SDPA one-hot TEST) | `ca-cif-impl-cuda`; `-cuda-r2` | the original A5 is **REFUTED** (same silu flush); `-cuda-r2` (widened A5) is **QUEUED** |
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

**Queue verdicts (snapshot 2026-11-24 ~23:00; `analysis/proof_complete_all/cif_report.py` regenerates
this from the queue).**

| job | verdict | what it says |
|---|---|---|
| `ca-cif-battery-r2` | PROVEN, **but under the original A5, which torch violates**, so it is superseded | 11/11 programs, 1,831 tokens |
| `ca-cif-battery-r3`, `ca-cif-divgate-{0..3}of4-r3`, `ca-cif-divmod-{0..7}of8-r3`, `ca-cif-c88-*` (incl. `-r3`) | **QUEUED** | the same claims under the widened A5. Every earlier CIF run used the old silu rule; corpus88 runs started before the fix were killed and resubmitted as `-r3` |
| local smoke (`cif_run.py --set smoke`; not a queue job) | PROVEN (in-session) | psh_add, si_li (a store then a load, i.e. a short-gap memory read), func (JSR/ENT/LEV): 563 tokens |
| `ca-cif-box-check` | **PASS** (TEST) | every residual at all 24 layer inputs, and every logit, of the real sparse fp32 forward lies inside the CIF box. Orders: CSR, COO, reversed COO. Programs: 3. This is an empirical check of the interval rules |
| `ca-cif-op-inventory` | **PROVEN** | every op of 11 runner configurations is in an A1–A8 class |
| `ca-cif-v1-negative-control` | **PROVEN** | on v1 (5bccf8bb) the certifier rejects the known COO-flip positions of `div_small3`. It rejects the whole program, so this is a weak control: no position-level discrimination |
| `ca-cif-divgate-{0..3}of4-r2` | INCONCLUSIVE (per program below) | the 34-program divide gate. Shard verdicts are INCONCLUSIVE because some programs are not fully certified. Per-program results are in the job logs |
| `ca-cif-divmod-{0..7}of8` | running / INCONCLUSIVE | the DIV/MOD edge grid, 128 programs |
| `ca-cif-c88-short-*`, `ca-cif-c88-long-*` | **QUEUED** | corpus88 (88 programs, 145,890 tokens) |
| `ca-cif-impl-cpu-*`, `ca-cif-impl-cuda` | 7/8 CPU shards PROVEN; shard 2 and CUDA **REFUTED** the original A5 → widened; `-r2` **QUEUED** | worst errors elsewhere: rsqrt 8.9e-8, exp 6.3e-8, silu 1.5e-7, cos/sin 3.6e-8 |
| `ca-cif-internal-order-cex` | **REFUTED** | the divide pipeline is **not value-exact in every order** (details below) |
| `ca-cif-ordercex-divgate-{posfirst,negfirst}` | **QUEUED** | token-level counterexample search over all matrices. In-session on `div_below`, both orders gave 0 changed tokens |
| `ca-test-gpu-norowblock-v2` | **QUEUED** (GPU TEST) | spec lanes without `--rowblock` on v2. v1 flipped 189/1,053 |

**Per-program certification (all CIF runs so far, latest run of each program).** These were all made under the original A5. They stand only for executions whose silu meets that rule, which torch's does not. The `-r3` re-runs decide them under the widened A5.

| set | fully certified | not fully certified |
|---|---|---|
| battery | **11 / 11** | — |
| smoke | 3 / 3 | — |
| divide gate | 19 / 31 logged (3 more queued) | 12 |
| DIV/MOD edge grid | 59 / 87 logged (41 queued) | 28 |

Certified divide programs include `div_small3`, `div_seventeen`, `div_sixteen` and `div_small255`. These are the very programs whose AX bytes the COO order flipped on v1. **On v2 their tokens are now proven identical for every summation order.**

**Why the rest are not certified.** There are two classes:

1. **Divide-row failures** (positions 111…, the DIV/MOD step's AX bytes onward). Examples: `div_below`, `div_equal`, `mod_below`, `mod_carry`, and DIV with b ∈ {0x7fffffff, 0xffffffff}.
   - At the DIV row, layer 3's down-projection writes an accumulator: lane 141, a sum of about 30 paired terms ±2^-28·s_i on a 2^-20 grid. Layer 4 reads it with gate weight 2^45.
   - That accumulator is **not exact in every summation order**. In `div_below` it is 15·2^-20 in CSR and reversed order, and 22.5·2^-20 with the positive terms first. **REFUTED: `ca-cif-internal-order-cex`.**
   - So v2's "exact in every order, with or without FMA" (lemma E-FMA) holds for the L2 operand setup but **not** for the whole divide pipeline.
   - The tokens did not change under the orders tried. Positive-first and negative-first on every matrix were run in-session on `div_below`; the queue jobs cover the gate.
   - So token-level order invariance of these programs is **OPEN**: no counterexample, and no proof.
   - The interval bound cannot track the cancellation between paired units. Closing this would need affine (correlated) arithmetic, or a redesign that makes the accumulator grid-exact.
2. **Failures from position 0** (operand a = 7 or 0x7fffffff, and the pre-fix runs of `div_carry`, `div_near_third`, `mod_equal`).
   - A prompt row (the record holding the immediate) takes divide-unit gates of scale 2^45 into an unbounded interval by layer 7–8.
   - An unbounded key row then cannot be excluded by later queries.
   - This is a **limitation of the certifier**, not evidence of order sensitivity. Bounding |v| by FLT_MAX would remove it, but only under an extra "no overflow in any execution" assumption, which was not adopted.

**Update 2026-11-25: verdicts under the widened A5.**
- **Implementation checks.** `ca-cif-impl-cpu-2of8-r2` and `ca-cif-impl-cuda-r2` are **PROVEN**, so A3–A6 now hold for every finite fp32 input on torch CPU (8/8 shards) and on CUDA.
- **Battery.** `ca-cif-battery-r3` is **PROVEN**: 11/11 programs, 1,831 tokens.
- **Divide gate.** 21/34 programs fully certified (`-r3` shards; shard verdicts INCONCLUSIVE).
- **DIV/MOD edge grid.** 78/128 fully certified.
- **corpus88, ≤ 5,000 tokens.** 31 of 48 programs logged so far are certified (9,775/11,388 positions); the shards are still running.
- **corpus88, the nine programs over 5,000 tokens: not attempted.**
  - 475 and 776 were KILLED_MEMORY under the 8 GB cap, because the certifier holds whole-trace interval state.
  - The six longer ones were withdrawn because they would hit the same cap.
  - 900-r3 is still running.
- **Failure classes** are unchanged: the divide-row accumulator, and prompt-row interval divergence.

**Update 2026-12-23 (wave 14, `REBUILD_05B_V5_MUL.md` §8).** The nine long corpus88 programs are no longer
"not attempted": the certifier has a streamed form (`analysis/proof_complete_all/cif_stream.py`, segments of 256
rows, only the rows a later row can still see held per (layer, kv group), checkpoint/resume) that evaluates the same
rules as `cif05b.CIF.forward` (theorem CIF(τ) above; `--compare` checks per-position margins against the whole-stream
path, 5 TEST records `w14-cifs-compare-*` PROVEN). On v5i+mul+cmp `7621d7b1` with bounded-KV visibility and lemma RDO:
corpus88 84/88 (incl. 450 at 15,786 emitted tokens, `w14-cifs-c88-450` PROVEN), divide gate 9/34, memory set 10/11;
the open classes and their traces are in that section.

**Earlier certifier bug, fixed.** `0·∞ = NaN` from masked keys whose rows were unbounded made every position of a program fail. It is fixed in commit 265eb45b. All runs started before the fix were re-run as `-r2`; the superseded jobs show NO_RESULT_LINE because they were killed. Certification failures are never unsound, so the earlier PROVEN per-program results stay valid.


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

## 3. 0.5B unit lemmas: lift to all contexts, MUL/SHL/SHR, markers (`units05b`, PROOF_CA_UNITS05B.md)

| item | status | job(s) |
|---|---|---|
| H_NOM: every enabled operand-gathering FIXED head (75 heads, layers 0–6, 23) copies its designed row bit-exactly, every context ∈ C, every distance, positions ≤ 32,767 (903 roles SELECT, 670 ZERO) | **PROVEN** | `ca-units05b-selector-all-r3` |
| enable lanes (MSEL one-hot ±1.63e-5, G_INSTRE ≈ 0 on generated rows) from layer 0 | **PROVEN** | `ca-units05b-msel-lemma` |
| SHL / SHR datapath, all 2^64 operands (per-count exhaustion + Z3 SH1), result bits ±0.0019 | **PROVEN** cond. N, H_ISO(1e-4) | `ca-units05b-arith-shl(-r3)`, `-shr(-r3)`, `ca-units05b-arith-z3` |
| MUL: 528 bit-products → column sums (\|MUL_COL − S_c/128\| ≤ 1.4e-3, all 2^64) + Z3 column recurrence ⇒ A·B mod 2^32 | **PROVEN** up to the column-digit stage | `ca-units05b-arith-mul-p01(-r3)`, `ca-units05b-arith-z3` |
| MUL column-digit thresholds (P2) | **OPEN**: needs near-grid inputs (sum of ~1,000 cancelling terms); adversarial-order search found no flip (max 0.014) | `ca-units05b-mul-order-search` (INCONCLUSIVE, test) |
| MUL/SHL/SHR AX-byte emission (12 units) | **PROVEN** cond. H_ROW | `ca-units05b-arith-emit-*` |
| H_ROW, the last link of the context lift: other lanes of the row cannot change the token | **OPEN** for all contexts (needs a per-row interval forward). Closed **per trace** by CIF (§2). | — |
| 251 no-claim roles (L0 min7/gidx on generated rows, prevb at marker targets, iop beyond the first record), L1 h0/h1 ROLE keys, dead-query BOS parking past 12.8k–13.5k | **OPEN** | — |
| markers batches | the earlier failures were environment faults; **PROVEN** on v2 as `05bstep-markers-{a,b,c}-v2d` | — |

## 4. 0.5B memory CAM and compaction (`mem05b`, PROOF_CA_mem05b.md)

| item | status | job |
|---|---|---|
| Hole H1: gated-off non-key rows (worst-case ADRB, all positions ≤ 32,767, any fp32 order) score ≥ 25,367 nats below the worst END sink; mass vs a live key ≤ e^-100 for every age < 18,810. The census claim "with hole H1" is now PROVEN (under S1/S3/E1) | **PROVEN** | `ca-mem05b-h1-nonkey-margin` + `05b-compaction-head-census-v2d` |
| the hand-computed 1.09M margin | **corrected**: it is only the zero-distance case. The true worst case is at the farthest offset (recency term turns positive); the margin is still large | same |
| short-gap grammar: a different-valued same-address key is ≥ 8 tokens behind the newest. Gaps 1–7 are impossible; feasible gaps < 70 are 8–14, 32–38, 43–49, 67–69 | derived from the census | — |
| latest-wins, gaps ≥ 24 (correlated bound), every position, every age < 11,956 | **PROVEN** (real-arithmetic tier, not order-robust) | `ca-mem05b-latestwins-real-{0..3}of4` |
| latest-wins, gaps 8–14 (so the requested 11 is open; 1 is impossible; 35 is proven) | **OPEN** (E_RAW-limited) · BATTERY 10/10 exact | `ca-mem05b-short-dupgap-battery` |
| short gaps under any summation order | **OPEN** in general (uncorrelated rounding ~1,000 nats at those score magnitudes). **PROVEN per trace** by CIF where certified (e.g. `si_li`: a store/load pair, all 246 tokens) | §2 |
| live reads older than ~12K tokens | **design limit** (REBUILD_05B_V2 §3; PROOF_05B_MEMORY_READ_PATH): (a) frontier 11,956 real tier / 11,121 robust tier | — |

> **Erratum (2026-11-25, docs/REBUILD_05B_V3.md §4):** `prove_latest_wins.py` and `prove_memcam.py` normalised the far-duplicate suffix log-sum-exp by the global maximum, which underflowed and counted duplicates older than ~770 tokens as zero mass. Both are fixed. Re-run on v2 (`ca-mem05b-latestwins-real-{0..3}of4-fix`): the correlated **gaps ≥ 24** result stands (smallest proven gap 23–24 per shard). prove_memcam's independent-bound robust-tier gap is corrected from 1,400 to 7,000 (`-v2fix`).


## 5. fp64 / fp32 composed step, units, fetch and CAM (`mpstep`, PROOF_CA_mpstep.md)

| item | status | job(s) |
|---|---|---|
| **composition theorem** (compose_check.py): the composed min-param machine equals the reference trace under α (registers mod 2^32, halted flag, memory as latest-write-wins Z_2^32 → [0,2^32), zero fill). **fp32: for every number of steps** from any I_fp32 state. **fp64: for the first 524,285 steps** from boot (524,286 is not covered by the argument). Lean 4 core induction (`MinParamCompose.sim_all`, `fp64_trace`); constants are checked against the shipped STACK_TOP, growth and bound; every cited verdict must be PROVEN | **PROVEN** | `ca-mpstep-compose` |
| per-step lemma fp64 / fp32: 36 opcodes × {in range, out} × {halted, not} × I/O argc 0..7; every fp op exact | **PROVEN** (172/172 each; 83,218 / 189,734 exactness obligations) | `ca-mpstep-step-fp64`, `ca-mpstep-step-fp32`, `ca-mpstep-step-selftest` (5/5 mutants rejected) |
| fp32 PRTF (Z3 unknown before) | **PROVEN** inside `-step-fp32`: argc 7 = 729 paths. The earlier REFUTED was a harness fault (fresh memory symbols per path in one solver); the printf `strings` payload is now compared too | `ca-mpstep-step-fp32` |
| unit lemmas incl. U-BIT32 (earlier "REFUTED" was Z3 unknown): decomposed per bit round (real-tensor exhaustion of `_peel_bit` over 2^16×32, plus Z3 per round and recombination) | **PROVEN** (12 lemmas) | `ca-mpstep-units` |
| fetch and key-value memory beyond the bounded scopes: `CodeCAM.fetch` / `_fetch` for every code length ≥ 1; `SortedWholeCAMMemory` / `HalfLimbCAMMemory` inductive invariant (construction, every write, every read): every read = latest active write to the key (fp64 key mod 2^32), else 0, for every finite op sequence; `MemoryCAMCell.read` over logs of every length = last matching row | **PROVEN** (Z3 over the shipped code on symbolic state) | `ca-mpstep-camfetch-r3` (+ `-mut`: 5/8 mutants refuted concretely, 3/8 only via "unknown") |
| O1 "≤ 5 symbols covers every address" argument | **replaced** by the unbounded CAM invariant + cell lemma above | same |
| fp64 step horizon `ADJ -1; JMP 0` | **REFUTED (expected, real limit)**: first divergence at step 4,194,305 | `minparam-x4-long` |
| empty program (n = 0) | out of domain: `CodeCAM.fetch` raises IndexError (fails loudly) | — |
| U-BIT64 lane independence; programs with bounded SP/BP beyond 524,285 steps (fp64) | **OPEN** (argument only / needs a program-class invariant) | — |

## 6. Verification machinery: pipelined sound verify, lane memory, Doom shim, E1M1 seam (`verify`, PROOF_CA_verify.md)

| item | status | job(s) |
|---|---|---|
| **Defect V1**: pipelined `Packer` took the chunk index from the draft. A replay of chunk 0 labelled 0 passed C0 instead of C0′, giving 1,035 accepted steps and `halted_verified` for a 987-step program (serial-chunks and python modes) | **REFUTED → fixed** (Packer counts chunks itself, cd336041) | `ca-verify-pipe-label-cex` |
| pipelined sound verify, control **and** data: every accepted row = serial row, and its memory write and I/O request are the serial ones (any F, G, K, SB, C, any draft). Also proven: relabel-replay unsoundness | **PROVEN** (Lean core) | `ca-verify-pipe-lean` |
| real code path vs the Lean model: every draft of a 14-lie family (16,384 drafts) | **PROVEN** (finite family). For arbitrary drafts this step rests on code reading of `verify_pack`'s prefix reduction | `ca-verify-pipe-exh` |
| C3 seam-memory check = memory equality (symbolic K, M, N, B) | **PROVEN** (Z3). The padding trim before the core is argued, not machine-checked | `ca-verify-lane-c3-z3` |
| **Defect V5**: the I/O hybrid returned stdout of I/O steps it never accepted | **REFUTED → fixed** (accepted output only) | `ca-verify-io-stdout-cex` |
| lane-batching memory log: `DeviceLog` / `HalfDeviceLog` give every lane exactly its own serial memory, every K, B, M (unbounded) | **PROVEN** (Z3 on the real code objects) | `ca-verify-lane-devicelog-z3` |
| read memo never stale; no cross-lane op in the whole lane step | PASS (TEST; fp64 all inputs by value-independence, fp32 traced paths) | `ca-verify-lane-memo`, `ca-verify-lane-ops` |
| fp32 lane datapath (`Fp32Adapter`) = `Fp32LimbFullISAVM.step` | **BATTERY** (84,908 corpus steps) | — |
| Doom shim: "a 4-byte cell is stored as the word composed from its bytes" = INV(c): word view = LE word of the flat bytes and key index = cell set, for unbounded store sequences | **PROVEN** on the verifier's address domain: vendored shim no-wrap (⊇ C6 domain), fixed shim full 32-bit | `ca-verify-shim-symexec`, `-bulkload`, `-c6cover`, `-provenance` |
| **Defect D5**: `--resume` keeps stale shim cells (0 on the real Doom checkpoint, no completed run affected) | **REFUTED** (fix proposed, not applied) | `ca-verify-shim-resume-cex` |
| E1M1 interactive seam state: host equivalence | **PROVEN** for event sequences ≤ 6 with reduced frame constants (4 configurations + negative control) | `ca-verify-e1m1-hostequiv-{T1P1,T2P1,T3P2,T4P2,neg}` |
| E1M1 seam soundness (Lean) | **PROVEN** | `ca-verify-e1m1-lean-seam` |
| **Defects** in the shared Doom/E1M1 lane verifier: (a) short rounds (length not a multiple of K) let the last lane's extra stores enter the draft (AX 7 vs 0); (b) the fd seam state keeps only the basename; (c) a non-hex frame line aborts the serial host but counts as a frame on the lanes | **REFUTED** (not fixed; fix proposals in the doc). The recorded boot→HALT and 12-frame runs used only full rounds | `ca-verify-e1m1-shortround-cex`, `-fdext-cex`, `-fromhex-cex` |

## 7. Stale re-runs

| artifact | status | job |
|---|---|---|
| A1 `interp_proof.py --full` + round-DIV premise. Memory fix: P7 chunked, P9 divisor range lazy (it was a 32 GB `np.arange`); value-neutral | **QUEUED** (running) | `ca-stale-a1-interp-proof-rerun-and-div-round` |
| opt passes MF1–MF6, ML1–ML4, MEM_ORD on the fp64 package (r3 timed out at 18,000 s inside ML-1) | **QUEUED** (running; r2, own worktree) | `ca-stale-optpasses-fp64pkg-r2` |
| GPU fused verify cells, sorted-KV CUDA arm, gather-FFN (STALE since W-O) | gather-FFN **PROVEN** (64/64 leaves); fused cells: r1 GPU OOM under contention → **QUEUED** r2; sorted-KV **QUEUED** | `ca-stale-fused-cells-gpu`, `ca-stale-sorted-kv-gpu`, `ca-stale-gather-ffn-gpu` |
| `gaps-stale-deployed-fp64pkg`, `gaps-stale-limbs-fp32pkg`, `gaps-host-placement-r3` | **PROVEN** (earlier) | — |

## 8. Proposed FEATURE_MATRIX / STATUS_MAP text

Proposed only; the shared files are not edited.

**FEATURE_MATRIX, "Proofs" row:**

- **fp64:** `; composed step PROVEN for the first 524,285 steps from boot (Lean induction + Z3 per-step lemma, 172/172 cases; ca-mpstep-compose). Fetch and key-value CAM PROVEN for every code length and op sequence (inductive invariants). A real divergence exists at step 4,194,305 for ADJ -1; JMP 0. Pipelined sound verify PROVEN (Lean, any draft; two harness defects found and fixed). Doom shim word-cell invariant PROVEN on the verifier's domain. E1M1 seam PROVEN for event sequences ≤ 6; 3 lane-verifier defects open (docs/PROOF_COMPLETE_ALL.md)`
- **fp32:** `; composed step PROVEN for every number of steps (incl. PRTF argc ≤ 7, U-BIT32); fetch/CAM unbounded PROVEN; tier-2 lane memory PROVEN; lane datapath vs machine still battery`
- **0.5B:**
  - `; per-trace order invariance PROVEN by a certified interval forward on the v2 weights: <N> programs, every token emitted by every fp32 execution in F (any summation order/FMA/kernel/chunking/KV/lanes/graphs/speculative verify).`
  - `Hence the lean runner, LaneStepper, CUDA graphs, --rowblock and chunked speculative verify are proven equal to the plain loop on those programs.`
  - `The divide pipeline is NOT value-exact in every order (L3 accumulator 15 vs 22.5 units on div_below), but no token flip was found.`
  - `H_NOM proven for all contexts; H_ROW per trace only; SHL/SHR proven for all 2^64 operands; MUL column digits and latest-wins at gaps 8–14 open; hole H1 PROVEN`

**STATUS_MAP rows:**

- Q3/Q19/Q21: spec-decode and sparse kernels are now proven equal to the plain loop on CIF-certified programs.
- Q22: the memory read path. H1 PROVEN, latest-wins gaps ≥ 24 PROVEN; gaps 8–14 open, but certified per trace where CIF passes.
- F2/F13/S2: composed step PROVEN (`ca-mpstep-compose`).
- F23/S18: the pipelined verify is proven sound after the Packer fix. The 6-draft unsoundness of `verify_pack` (item 6) is superseded by `sound_verify` plus `pipeline_sound`.
- F11/F12: the Doom shim is PROVEN on its domain. `--resume` stale cells are a latent defect.
- New FAIL-class items:
  - the E1M1/Doom lane verifier's short-round seam hole (`ca-verify-e1m1-shortround-cex`);
  - the 0.5B divide is not value-exact under every summation order (`ca-cif-internal-order-cex`).


