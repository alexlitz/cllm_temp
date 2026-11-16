# Big-K / K-batch on the exact-stock-0.5B full-ISA Doom forward — the amortizability verdict

**Branch** `doom-05b-bigk-opus48` (off `doom-05b-opgate-opus48`) · modules
`c4_min/fp32_kbatch_monolith.py` (K-batch forward + driver) + `c4_min/_kbatch_bench.py`
(byte-exact verify + eff/step-vs-K sweep). Runtime compute path over the already-built
`fp32_fullisa_monolith` model — **golden `e50521f3` / `174ece66` untouched**, no
stored-weight change. LEAN load, never dense, `PYTHONHASHSEED=0`. Exact stock
Qwen2.5-0.5B (d896 / 24L / 14q / 2KV / hd64, intermediate 17534), non-looping.

## The question

The per-op op-gating floor doc named the ONE untested lever: *"a macro-step-fold that
batches many VM ops per forward."* Doom is DETERMINISTIC (fixed bytecode) → the next K
VM states are predictable, so we can DRAFT K steps on CPU and VERIFY all K in ONE
forward (teacher-forced), amortizing the fixed ~0.79-1.23 ms/step over K. **Does the
effective per-step drop ~K× toward the ~6 µs realtime title threshold (weight/launch-bound
→ amortizable → realtime reachable) or stay flat (activation-scatter-bound → substrate
truly blocked)?**

## What was built (byte-exact)

`kbatch_forward` packs K VM steps into one sequence:

    [BOS] + [shared code CFM rows] + K × [frame(46) + div_cols(17) + mem(8)]

with a **block-diagonal attention mask**: step-s's positions attend to exactly
{BOS, all shared code rows, step-s's own block} — the SAME attended SET (same content
AND same count) as the K=1 single-step forward. Because `rope_theta=1e30` makes RoPE
identity and every monolith head is either a CONTENT-keyed CAM (reg-read / code-CFM /
mem-CAM / emit-broadcast) or a UNIFORM transpose (bridge-in / bridge-out) whose softmax
denominator equals the per-query attended count, masking each step to its own block
reproduces the K=1 result of that step BYTE-FOR-BYTE. The count is preserved
(`1 + ncode + FRAME_LEN + NCOL + MEM_SLOTS == the K=1 npos`), so the baked bridge-out
`o_proj *= npos` uniform denominator is exact under the mask — **the same golden model
runs, no re-bake.** The perfect draft (`draft_all_seeds`) mirrors `ref_full` exactly;
the model VERIFIES.

**BYTE-EXACT (verified BEFORE timing):** `python -m c4_min._kbatch_bench --verify` —
for `doom_mix` / `combined` (nested JSR/ENT/LEV/ADJ/LEA + MUL/SUB + BNZ) / `cfm_large`
(op fetched @ PC beyond the frame), the K-batched decode of every step is **identical to
the K=1 single-step decode** AND the model AX/PC trace is **byte-exact vs `ref_full`
(./c4)**. `frame(K-batch==K1)=True, ax==ref=True, pc==ref=True` — L-inf=0.

## Effective per-step vs K (pure GPU forward, A5000, byte-exact)

The CPU overlay-build is a µs/step CPU cost (parallelisable, excluded from the GPU
timing). Op-gated + K-batched, the GPU-forward eff/step for the CHEAPEST op (IMM, the
minimal 5-layer path — Doom's ~60% IMM/PSH):

| K | seq n | gpu-fwd | eff/step | note |
|---|---|---|---|---|
| 1 | 136 | 3.89 ms | **3894 µs** | K=1 fixed cost |
| 6 | 491 | 4.14 ms | 690 µs | amortizing |
| **10** | **775** | **4.23 ms** | **423 µs** | **sweet spot (9.2× vs K=1)** |
| 16 | 1201 | 8.36 ms | 522 µs | O(K²) attn re-inflates |
| 48 | 3473 | 54.7 ms | 1140 µs | O(K²) attn dominates |
| 256 | 18241 | — | OOM (17 GB attn score matrix) |

**Two competing effects.** (a) The FIXED per-forward cost (weight-read + launch of the
emit tail) **does** amortize at low K — IMM K=1→10 is 9.2×. (b) The **eager dense-mask
attention is O(K²)** (Qwen2's `[1,n,n]` score matrix is computed densely then masked, so
it does NOT exploit the block-diagonal sparsity) — past K≈10 it re-inflates eff/step and
OOMs. CUDA-graphing the fixed-K forward gives **1.00×** (no launch left to amortize at
K≥8 → the forward is COMPUTE-bound, not launch-bound).

## The binding factor — ACTIVATION-bound (the decisive diagnostic)

Removing attention entirely (`_ZeroAttn` on the live layers) isolates the FFN+lm_head
floor. **GPU-forward-only, attention FREE, K→∞:**

| op-class | live layers | FFN-only eff/step (K→∞) | why |
|---|---|---|---|
| **IMM / PSH** | 0,1,21,22,23 (5) | **~78 µs** | 1122 live FFN rows over 71 tok/step |
| **LEA** | +shallow (6) | ~100 µs | shallow expert |
| **LI** | +L13,L19 (7) | **~538 µs** | L19 = 15,794 live rows |
| **MUL** | +L18,L19 (7) | **~571 µs** | L19 = 15,794 live rows |
| **ADD/SUB** | +L7 (6) | **~564 µs** | L7 = 17,534 live rows (FULLY dense) |
| lm_head share | | 2.7 µs (3%) | VOCAB=267, small — integer-CAM emit saves ~nothing |

The FFN eff/step is **FLAT in K** (amortizes the K=1 launch overhead, then plateaus).
It plateaus because **each added VM step adds 71 token-rows that ALL pass through the
FFN GEMMs** — the FFN FLOPs are LINEAR in tokens (= linear in K), so eff/step → the
per-step FFN floor and cannot be amortized below it. The compute ops (ADD/MUL/LI, ~28%
of Doom) hit a ~550 µs/step floor from their **dense ~17.5k-live-row FFN GEMM**, which
data-driven sparsity genuinely cannot thin (the arith/scatter experts touch nearly all
17,534 intermediate rows) and K-batching cannot amortize (it is per-token compute).

## Doom title fps at the honest best K

**Op-gate + K-batch, per-op best-K, pure GPU forward, weighted over Doom's real
op-mix** (IMM 32.5% / PSH 27.7% / MUL 10.2% / ADD 9.2% / LI 8.6% / SI 6.4% / LEA 2.2%):

| config | weighted eff/step | title (4796) fps | gap-to-35 |
|---|---|---|---|
| prior opgate K=1 (floor doc) | 1230 µs | 0.17 | 207× |
| **opgate + K-batch best-K (this work)** | **645 µs** | **0.32** | **108×** |
| ceiling: opgate + K-batch + attn FREE, K→∞ | 218 µs | 0.96 | 37× |

**Multi-GPU 2×:** two independent K-batches (one/GPU) run concurrently → ~1.2× measured
(≤2× ideal); halving the wall cannot close a 108× gap. **Integer-CAM emit:** the lm_head
is only 3% (VOCAB=267) — bypassing the emit GEMMs saves ~3 µs, not the wall.

## THE VERDICT — ACTIVATION-BOUND, K-batching CANNOT reach realtime

- **K-batching is byte-exact** (K-batch decode == single-step == ./c4, L-inf=0) and a
  real **~1.9× per-step win** at the sweet-spot K (weighted 1.23 ms → 0.645 ms/step),
  moving title-fps 0.17 → 0.32.
- **But the exact-0.5B per-step is ACTIVATION-bound, NOT weight/launch-bound.** The
  K=1→~10 amortization (9.2× on IMM) only recovers the fixed launch overhead; past that,
  (a) the eager dense-mask attention is O(K²), and (b) the FFN is per-token (linear in K)
  so eff/step is FLAT at the FFN floor. Even in the most optimistic case — op-gate +
  K-batch + attention ENTIRELY FREE + K→∞ — the weighted floor is **~218 µs/step
  (0.96 fps title, 37× short of 35 fps, 36× over the 6 µs threshold)**, and it is
  DOMINATED by the compute ops' dense ~17.5k-live-row FFN GEMMs (~550 µs/step each,
  ~28% of Doom's op-mix), which neither data-driven sparsity nor K-batching can remove.
- **The self-emu big-K result (2.62 ms → 55.5 µs, 47×) does NOT transfer.** Self-emu
  amortized because its per-step was FIXED weight-read/launch over a TINY bounded-KV
  activation. The exact-0.5B monolith's per-step is DOMINATED by ~17.5k-live-row FFN
  activation-scatter that MUST process every token → linear in K → not amortizable.

**Conclusion:** the goal (Doom title realtime on the ACTUAL exact stock Qwen-0.5B) is
**NOT reachable via K-batching on the stock d896/24L/17534-intermediate geometry.** The
substrate is activation-scatter-bound: the honest best is ~0.32 fps (108× short), the
theoretical ceiling ~0.96 fps (37× short). Realtime needs a **different substrate**
(fewer/narrower layers, or a genuinely sparse arith/scatter expert that isn't ~17.5k
dense rows) — not a macro-step batch. This closes the last named lever: K-batching is
byte-exact and helps ~1.9×, but the exact-0.5B Doom per-step is **substrate-blocked**.

## Files

- `c4_min/fp32_kbatch_monolith.py` — `kbatch_forward` (block-diagonal K-batch, byte-exact),
  `draft_all_seeds` (perfect deterministic draft mirroring `ref_full`), `KBatchDriver`
  (K-at-a-time whole-run driver == K=1 `run_fullisa_program`).
- `c4_min/_kbatch_bench.py` — `--verify` (byte-exact K-batch==single-step==./c4),
  `--bench` (eager eff/step vs K), `--prof` (K-scaling), `--opgate` (op-gate + K-batch
  per-op best-K sweep + Doom-mix weighted floor).
