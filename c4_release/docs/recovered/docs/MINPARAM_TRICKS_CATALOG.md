# MINPARAM TRICKS CATALOG — the single reference for every min-param lever

*Consolidated catalog of every parameter/FLOP-saving trick in the byte-exact
clever min-param transformer VM. Each entry is: **what** it is, **why** it saves
params/FLOPs, the **MEASURED** number (or a labelled projection), a **caveat**, and
a **see-also** cross-reference. This gathers material previously scattered across
~8 docs so each trick is complete in one place.*

*Golden `174ece66` is untouched — every source is off the model-build path (under
`examples/`, `c4_min/*.py` analysis modules). All "measured" numbers are reproduced
by the standalone scripts named in each entry. Numbers are **MEASURED** unless
explicitly labelled a projection/idealization.*

**The one-line thesis:** replace stored arithmetic tables with a float's own
precision + attention's own positional structure + one shared digit-extractor, and a
**210,018-nonzero** 8-bit ISA collapses to **~2,801 looped / ~4,887–5,043 unrolled**
nonzeros — paying for it in **depth** (as distinct layers, a genuine loop, or
forwards-per-step in the autoregressive loop) and in a **bitwise-LUT floor** that
floats cannot dissolve.

---

## Headline nonzero census (the numbers every entry refers back to)

| convention | full-ISA total nonzero | source |
|---|--:|---|
| production **nibble** build (all ops) | **210,018** | golden `174ece66`; of which DIV/MOD alone = 163,591 |
| clever **Family-A LUT op-cell** census (blog headline) | **3,183 looped / 26,119 unrolled** | `BLOG_NOTE_CLEVER_MINPARAM_VM.md` §6 |
| assembled **31-op** (compact) | **473 looped / 2,559 unrolled** | `assembled_machine_census()` |
| assembled **39-op** (+ I/O head) | **2,801 looped / 4,887 unrolled** (idealized, whole-value + direct-CAM) | `syscall_param_account()` |
| **HONEST 39-op** (byte-exact limb + real softmax-KV attn) | **2,957 looped / 5,043 unrolled** | `MINPARAM_HONEST_TOTAL.md` |
| **DENSE realizable** (d=896, 51-layer Qwen2-0.5B shape) | **~216.9 M** tensor params (0.0023 % nonzero) | `CleverShapeModel` numel |

The gap between **~5,043 nonzero signal** and **~217 M dense tensor** (~43,000×) is
the "sparse-but-wide" reality: the information is a few thousand numbers; the
*realized matmul* multiplies zeros across full 896-wide blocks. Both are real —
"how many params" depends on whether you mean the information or the checkpoint
tensor the GEMM runs. See-also: `MINPARAM_HONEST_TOTAL.md` §4.

---

## 1. Adder → shared-cell whole-ISA reuse (one cell, 0 unique per op)

- **What:** ONE ~42-nonzero difference-min cell (place-value ingest + `logit_d =
  −|value − (d+0.5)|` digit decode, `argmax = floor`) serves ADD, SUB, MUL, DIV,
  MOD, all six compares, the shifts, and every branch/frame address-add. An op that
  reuses the shared ingest + decode adds **zero** new stored weights — only the
  whole-value expression feeding the decode changes.
- **Why it saves params:** arithmetic stops being stored *data* (per-nibble
  lookup/carry/borrow/corrector tables) and becomes stored *function*. The bulk of
  the nibble build's 210,018 nonzeros is the nibble-decomposition apparatus; hold
  the value in a float and it all disappears into one float add + the shared decode.
- **MEASURED:** DIV/MOD goes from **163,591 nonzeros → sharing that one cell (0 new
  stored weights)**. Per-op unique-weight reductions vs the nibble build: ADD/SUB
  6,459 → 4 (**1,615×**), MUL 7,911 → 4 (**1,978×**), DIV/MOD 163,591 → 4
  (**40,898×**). 25 ops collapse to the same 4 shared scalars (`ln(radix)` slope,
  `+1` softmax1, `+0.5` floor shift, `radix` base). Arithmetic collapses to **2,091
  unrolled / 153 looped** for the whole arith family.
- **Caveat:** the cost doesn't vanish — it **moves from width (huge tables) to
  depth** (one cheap layer per output digit). "4 scalars" is the distinct-*value*
  count; the *stored* cell is 42 nonzeros (16 identity-diagonal entries all `1.0`
  count as 16 positions, not one). Two op classes do NOT collapse — see #2 (bitwise)
  and #4 (memory).
- **See-also:** `ALL_OPS_MINPARAM.md` (per-op collapse table); `BLOG_NOTE…` §1–§2;
  `examples/clever_minparam_alu.py --op allops`.

## 2. Bitwise LUT floor — the one class floats can't dissolve (OR/XOR/AND)

- **What:** floats have no bit operations, so OR/XOR/AND need an explicit per-nibble
  16×16 lookup, applied 8× (depth 8). This does **not** collapse to the shared 4.
- **Why it matters:** after arithmetic collapses, the bitwise LUTs become the
  **dominant nonzero chunk** of the whole ISA. The realistic byte-exact machine
  instead uses a **bit-serial radix-2 peel** (coefficients `AND=(0,0,1)`,
  `OR=(1,1,−1)`, `XOR=(1,1,−2)`, peel base `2.0`) — only **8 nonzeros total** vs the
  LUT form's 23,792 unrolled.
- **MEASURED:** LUT floor per binary op = **256 entries** (136 by symmetry for
  OR/AND; XOR needs the full 256). The LUT bitwise triple = 2,974/layer → **23,792
  unrolled**; the bit-serial form = **8 nonzeros** (both byte-exact; the honest
  assembled census uses the bit-serial 8, the blog Family-A headline uses the LUT).
- **Caveat:** the blog's 26,119-unrolled headline is dominated by the LUT bitwise
  (23,792); the *honest* assembled 5,043 uses the 8-nonzero bit-serial peel. A
  bit-serial fallback trades the 256-table for depth 32.
- **See-also:** `ALL_OPS_MINPARAM.md` (bitwise floor); `MINPARAM_FP32_LIMB_AUDIT.md`
  §1c (bit-serial caveat); `BLOG_NOTE…` §2.

## 3. Sparse d=4 cells, not dense d=64 (the "true width" narrowing)

- **What:** the per-digit difference-min cell only needs a handful of active
  residual dims (the 10-wide candidate vector + a couple of scalars), not the full
  896-wide Qwen block. The dense-eager 896-wide realization multiplies zeros; the
  cell's *true* state width is ~23 concurrent live dims (→ pow2 32).
- **Why it saves FLOPs:** walltime is dominated by the 896²-dense tensors the block
  carries, not by the 3,183 nonzeros of signal. Narrowing to the true width stops
  multiplying zeros.
- **MEASURED:** narrowing hidden **896 → d_model 32** = **19.3×** speedup alone;
  `torch.compile` fusion +1.77×; shallower 42-layer +1.22× → net **34–49×** over
  dense-eager (byte-exact, 9/9 op families at d=32), reaching **8.3–10.2 render
  fps**. The dense realizable model carries the ~5,043 nonzero signal inside **~217 M**
  tensor params = **0.0023 % nonzero**.
- **Caveat:** narrowing is a *realization* lever (closes the "sparse-but-wide" gap),
  not a param-count change — the nonzero census is identical. After narrowing the
  wall is **depth** (42–51 blocks/step), not width. int8 (`torch._int_mm`) is
  **0.55× — SLOWER**, not realized at saturating batch; CUDA-graph 1.01× (not
  launch-bound at this width).
- **See-also:** `BLOG_NOTE…` §6 "Optimized"; `MINPARAM_HONEST_TOTAL.md` §4;
  `examples/clever_optimized_realtime.py`.

## 4. Shared content-addressed memory (LI/LC/SI/SC, per-op marginal ≈ 0)

- **What:** all four memory ops reuse ONE content-addressed attention head keyed on
  the 32-bit binary address. Address arithmetic is nil (an address is already a whole
  value); the real cost is the single shared CAM.
- **Why it saves params:** the per-op marginal is 0 — the four ops share one head.
- **MEASURED (two honest counts):** the **direct-CAM shortcut** = **10 nonzeros** (8
  nibble-match key lanes + match sharpness + value read) — but that is a host-side
  pointer/dict resolver + O(1) gather, **not** a GPU softmax over the store. The
  **honest real softmax1-KV head** = **166 nonzeros** (W_q 66 / W_k 67 / W_v 16 /
  W_o 16 / alibi_slope 1), a genuine `softmax1(Q·Kᵀ·scale + alibi)·V` over the whole
  store, byte-exact (L∞=0) vs the direct-CAM gather at S ∈ {8K, 65K, 262K}.
- **Caveat:** the blog §2 calls the 10-weight cell an "attention (CAM)" — misleading;
  it's a resolver. The honest 166-param head is the real one. The +156 delta
  (166 − 10) is the *entire* difference between the idealized 4,887 and the honest
  5,043. The O(S) softmax read is a *time* cost (thousands× the O(1) gather at
  S=262K) — see PERF_TRICKS_CATALOG "direct-CAM O(1)".
- **See-also:** `MINPARAM_HONEST_TOTAL.md` §1; `BLOG_SPEC.md` §Memory (binary-address
  key, ALiBi-recency); `c4_min/blogspec_memory.py:bake_memory_head`.

## 5. Nibble values — 16×4-bit, not scalar (the representation choice)

- **What:** every 32-bit value is broken into 16 four-bit nibbles and operated on per
  nibble. This is the production build's representation (and the fp32-clever fallback,
  #7).
- **Why it matters:** it makes bitwise lookup tables small (16×16 per nibble) while
  still letting arithmetic use the transformer's own compute; and it keeps every
  per-nibble value < 16 → trivially exact in any float dtype, robust to quantization.
- **MEASURED:** MUL schoolbook on 4 nibbles/byte reduces partial products from 36
  (nibble) to **10** (byte-level, 3.6× fewer); carry rounds 7 (nibble) → 3 (byte).
  fp32-clever ADD/DIV verified byte-exact over 32-bit with a per-nibble reused cell
  (all-nonzero = 28 = 4 scalars + 16 candidates + 8 embed lanes).
- **Caveat:** nibbles are the *base* granularity; the clever whole-value trick (#1)
  works in a *coarser* radix (decimal / 256 / 4096) on top of a value already held in
  a float. Nibbles ≠ the whole-value hold — they are the fallback when precision
  can't hold the whole value (#7).
- **See-also:** `BLOG_SPEC.md` §Tokenization/§Arithmetic; `ALL_OPS_MINPARAM.md`
  (fp32-clever variant).

## 6. 30-token register emission per VM step (the autoregressive frame)

*(Under-covered by the blog note — documented here from `BLOG_SPEC.md`.)*

- **What:** each VM step writes all live register values back into the token stream
  auto-regressively — 5 registers × ~4 tokens + framing ≈ **30 tokens per VM step**
  (BLOG_SPEC §"we end up writing 30 tokens for each VM step"). Each token is one
  forward pass.
- **Why it matters (three ways):** (a) it keeps the machine a *vanilla*
  autoregressive transformer — registers are threaded through the KV cache/token
  stream, not a driver overlay; (b) it is the substrate for the forwards-per-step
  depth lever (#9) — the ~30 forwards/step already exist to spread digit-extraction
  across; (c) it is why "many passes are just outputting registers, not doing
  meaningful computation" — the emission is structural framing cost.
- **MEASURED:** 30 tokens/step (BLOG_SPEC, structural). The self-emulation variant's
  narrower window measured **7.0 tokens/step** (BOS + 5-register frame + STEP_END, +1
  per live store) — invariant `min=max=7` across runs.
- **Caveat:** the multi-token store must correspond to ONE KV-cache entry with the
  full value — the value may be at a higher layer than where it's needed, so it must
  route *through* the tokens (a "kludge" the blog notes may explain looped
  transformers' effectiveness). The emission is a per-step tax orthogonal to the
  arithmetic.
- **See-also:** `BLOG_SPEC.md` §"keep track of register values"; `FORWARDS_PER_STEP.md`
  (uses the AR loop); `SELF_EMULATION_WALL_2026_07_21.md` (7 tokens/step measured).

## 7. fp32-LIMB byte-exactness — 32-bit as 2×16 / 4×8 limbs, NO fp64/fp128

- **What:** the "whole value in one fp scalar" idealization is exact only up to
  **2²⁴** in fp32 (24-bit mantissa). Byte-exact fp32 therefore carries every 32-bit
  quantity as **two 16-bit half-limbs** (ADD/SUB/address/CMP/DIV) or **four 8-bit
  limbs** (MUL, radix-256), each < 2¹⁶ ≪ 2²⁴ — so no fp32 op ever exceeds 2²⁴. **No
  fp64 tensor is ever created** (asserted by a tripwire, 0 hits).
- **Why it matters:** GPUs have no fp128 and fp64 is ~42× slower than fp32 (measured
  GEMM). The limb form gets the entire Doom op set byte-exact in GPU-native fp32.
- **MEASURED:** MUL in 8-bit limbs → worst column accumulator = **260,864** (exact
  worst-case schoolbook column from `opconfig._mul_peak_column(256)`), a **64× margin**
  under 2²⁴. Full 64-bit MUL **20,000/20,000 byte-exact**; FixedMul/FixedDiv over
  Doom's 16.16 ranges **1,618/1,618 byte-exact**; whole 39-op syscall program L∞=0,
  0 fp64-tripwire hits. Whole-value fp32 MUL by contrast **100,000/100,000 mismatch**
  the exact product above 2²⁴.
- **Why fp32-whole fails above 2²⁴, and why 8-bit is required for MUL:** a 32-bit
  value ≈ 4.29e9 in one fp32 scalar has already lost its low ~8 bits (fp32 quantizes
  in steps of 256 near 2³²) — any difference-min read of a low digit reads rounding
  noise. At radix 4096 the MUL column peak is `_mul_peak_column(4096) = 50,315,264 >
  2²⁴` → forces fp64+; only 8-bit limbs keep every MUL column under 2²⁴. ADD/SUB
  (`2r`), CMP (`r`), DIV/MOD (`r²` = 2²⁴ at radix 4096) still fit fp32 at radix 4096,
  so **only MUL needs to drop to 8-bit**.
- **Param cost of going byte-exact: +0.** The limb carry-resolve is the *same*
  difference-min floor decode (identical 51-nonzero ArithCell, fp32==fp64). Limbs
  spend **DEPTH** (more carry rounds), not width. Booked at census parity the delta
  is **+2 looped / +57 unrolled** (31-op); the runtime-faithful lean form is ~330
  looped.
- **Caveat:** SHL/SHR transiently reconstruct a <2³² scalar then re-split to halves
  (the one place a <2³² value appears, immediately floored). The bit-serial bitwise
  peel needs the whole operand held exactly — inside the limb VM it peels the
  reconstructed <2³² value, forming only {0,1,2} intermediates.
- **See-also:** `MINPARAM_FP32_LIMB_AUDIT.md` (authoritative); `BLOG_NOTE…` §7 (the
  four fp32 tricks); `MINPARAM_HONEST_TOTAL.md` §2; `examples/clever_fp32_fullops.py`.

## 8. Depth ↔ radix tradeoff — bigger steps trade depth for width, net MORE nonzeros

- **What:** depth = one digit per layer = `ceil(bits / log₂ radix)`. Bigger radix →
  fewer layers, but the difference-min decode needs a `radix`-entry candidate table,
  replicated per layer in an unrolled stack. So decode nonzeros ≈ **depth × radix =
  (bits / log₂ radix) × radix**.
- **Why min-nonzeros is at SMALL radix + deep:** the table grows *linearly* in radix
  while depth only falls *logarithmically*, so the product **grows** with radix.
- **MEASURED (32-bit):** radix 2 → depth 32, table 2, product **64**; radix 16 →
  depth 8, table 16, product **128**; radix 256 → depth 4, table 256, product
  **1,024**; radix 65,536 → depth 2, table 65,536, product **131,072**.
- **Caveat / two binding limits:** (a) the **precision ceiling** — the accumulator
  must stay exactly representable (add ~2r, cmp ~r+1, div ~r², mul ~r²·L), so DIV
  can't push radix as high as ADD and int8 caps at radix 2, bf16 at radix 4 for a
  single-precision whole ISA; (b) `radix = 2³²` is absurd (depth 1, a four-billion-
  entry table). **Practical sweet spot = radix 16–256** (depth ~4–8). For *realtime*
  (latency, not param count), radix-256 roughly quarters the layers for a modest
  nonzero increase — a good realtime trade, NOT the min-param corner.
- **See-also:** `BLOG_NOTE…` §3; `PRECISION_RADIX_SURFACE.md` (the full precision ×
  radix × depth surface); `CLEVER_MINFLOP_LAYERSPEC.md` (radix 4096 depth 15).

## 9. Looped-recurrence legitimacy + forwards-per-step (three ways to place depth)

- **What:** the digit-chain wants ~D depth (~51 layers full ISA). That depth can live
  in three places: **distinct layers** (unrolled, D layers, 1 forward); **looped/UT**
  (one tied cell applied ×D per forward); or **forwards-per-step** (shallow network of
  `ceil(D/F)` layers, F forwards per step, one digit per emitted token, threading the
  remainder through the KV cache).
- **Why the distinction is load-bearing:** weight-tying to "count the cell once" is
  **only honest for a looped / Universal Transformer** — a stock feed-forward Qwen2
  (24 distinct layers, each applied once) **cannot tie**, it must UNROLL. So the
  clever param-win as a *stock-checkpoint* claim requires either unrolling (too deep)
  or forwards-per-step (fits stock 24, genuinely vanilla). Recurrence reduces
  *storage*, not *information* — the distinct cells are the same either way.
- **MEASURED:** unrolled full-ISA = **51 distinct layers** (arith 11 + div 10 + mul 20
  + bitwise 8 + mem 1 + trivial 1); looped stores ~6 reused cells; `L × F ≥ D` with
  `F = ceil(D/L)`. The 51-layer stack fits a 24-layer budget at **F=3** →
  `ceil(51/3) = 17` (KV-neutral). Compute is conserved (`D ≤ L·F ≤ D + (L−1)` — the
  only slack is `ceil` rounding), verified for every split.
- **KV impact (corrects an earlier draft):** at an exact-divisor split (`L·F = D`)
  deep and shallow **tie** on full-frame KV (`D·base_seq` either way). Deep wins
  `launch_count` (~F); shallow wins `n_layers` (the vanilla-fit corner). Under a
  **bounded eviction window** only the layer ratio survives → SHALLOW resident KV is
  **16× smaller** — so windowed, the vanilla-fit config is the KV *winner*.
- **Caveat:** forwards-per-step does **not** cut FLOPs — it re-books the same ~D
  layer-applications from physical-depth into sequence-length. It fits a real vanilla
  model but pays the depth back in per-step forward count. Realtime latency of the
  shallow-vs-deep choice is a small tax (measured 1.01× fp32 / 1.07× bf16 at D=48) —
  see PERF_TRICKS_CATALOG.
- **See-also:** `BLOG_NOTE…` §4–§5; `FORWARDS_PER_STEP.md` (the `(L,F)` split math,
  21 tests); `ALL_OPS_MINPARAM.md` §Fitter geometry; `CLEVER_FORWARDS_REALTIME.md`
  (shallow-vs-deep measured).

## 10. SwiGLU-MoE vanilla structure (opcode-routed experts)

*(Under-covered by the blog note — documented here from `BLOG_SPEC.md`.)*

- **What:** the FFNs are standard SwiGLU (up/gate/down), the most common form in
  contemporary LLMs, combined into MoEs routed by **opcode** — each opcode only needs
  a small subset of FFN ops, so route to that expert to avoid redundant computation
  and cross-op interference. Attention is standard softmax1 + ALiBi. The only
  deviations from vanilla Qwen2 are softmax1 (the `+1` in the denominator, gives ZFOD
  free) and ALiBi (both "taste" — softmax1 simulable via a BOS sink, ALiBi via RoPE).
- **Why it matters for params/FLOPs:** opcode-MoE routing avoids computing values not
  used for the given opcode (a FLOP save) and lets the same residual dims be reused
  across different opcodes/experts (a param/interference save) — at the cost of some
  weight redundancy that could theoretically be shared between experts.
- **MEASURED:** the SwiGLU FFNs are extremely sparse — typically <2% nonzero, often
  <1% (per-block sparsity table). Range checks / indicators compose natively: a
  range check is two hidden units with opposing down-projection signs; multiplying two
  `[0,1]` indicators is the SwiGLU gate's native multiply. Zero-detection uses 11
  params (9 weights + 2 biases), packing 4 nibbles into one detector.
- **Caveat:** the MoE redundancy (experts don't share weights) is a deliberate
  clean-logical-separation choice, not a minimum; the softmax1/ALiBi choices are the
  only real deviations from a fully vanilla transformer.
- **See-also:** `BLOG_SPEC.md` §"Vanilla transformer"/§MoE/§SwiGLU; `SPARSE_FFN_PERF_PROBE.md`
  (measured <2% FFN sparsity).

## 11. softmax1-KV binary-address memory + ALiBi-recency (the free primitives)

*(Structural; folds into #4's memory head but is a distinct set of tricks.)*

- **What:** program memory is a store instruction that attends to its registers for
  address + value, represents the **address in binary** (key = +scale for 1s, −scale
  for 0s), and retrieves by attending with a query identical to the key. **ALiBi
  recency** heavily up-weights recent writes so it strictly prioritizes exact address
  match, then most-recent store — exactly latest-write-wins, no cache rewrite needed.
  **softmax1** gives **ZFOD** (zero-fill-on-demand): zero is the default attention
  value, so an unwritten address reads 0 for free, and evicting a KV entry ==
  overwriting with zero.
- **Why it saves params/complexity:** positional structure (place value) is *computed*
  by ALiBi (slope `ln(radix)`) as a fixed bias — one scalar generates the descending
  radix powers, no stored positional tables. softmax1's `+1` turns attention's *mean*
  into a *sum* (division-by-log-sink: value `e^B` at BOS, key `N−B` → the accumulated
  value is `1/n`, exactly what division wants). Position is encoded by ALiBi distance
  from a marker, not by KV slot — so non-I/O eviction doesn't perturb positions.
- **MEASURED:** division-by-attention log-sink gives weight `1/(1+(n−1)) = 1/n`; the
  nibble version uses 8 lookup positions (one per nibble) to reconstruct 32 bits in 8
  layers instead of 32. The ZFOD/eviction equivalence is exact (evict == overwrite
  with zero, nil effect on the attention sum).
- **Caveat:** the log-sink divide needs inactive tokens suppressed with a large
  negative bias/mask (else a score of 0 contributes `e⁰=1` and corrupts the
  denominator); the first-8-token case can't divide cleanly, so long-division is the
  default. Precision of the nibble cascade: an error at high-order digit `j` perturbs
  by up to `15·16^j` (errors propagate), and the highest nibble compares against
  thresholds up to `15·16⁷ ≈ 4×10⁹` — large thresholds force smaller step sharpness.
- **See-also:** `BLOG_SPEC.md` §Memory/§Division/§softmax1/§Positional; #4 (memory
  head param count).

## 12. The joint precision × depth × width × KV solver

- **What:** the network-size solver takes **joint** hard constraints — precision, max
  depth (layers), max width (hidden), and a **KV-cache byte budget** — and reports the
  binding one. It models the §9 trade: required depth D met by **layers** or by
  **forwards/tokens**, costing each.
- **Why it matters:** the constraints are coupled — you cannot optimize precision, KV,
  and depth independently.
- **MEASURED (worked table, caps: 24 layers, hidden 896, KV 256 MiB, seq 2048):**
  nibble-fp32 default = 123 layers / 3008 hidden / 257.9M KV → **doesn't fit** (depth
  + width bind); clever-fp64 looped/UT = 6 layers / 167.8M KV → **fits**; clever-fp64
  std-FF unrolled = 51 layers → **doesn't fit** (depth binds); the same **+
  forwards_per_step=3** → 17 layers → **fits** KV-neutrally. The looped and unrolled
  twins pay *identical* KV (167.8M, applied depth 20) but 26M vs 217M params —
  weight-tying cuts params, not KV.
- **The precision ↔ KV ↔ depth coupling:** lower precision shrinks KV bytes/element
  but lowers the radix ceiling → more digits → more depth → *more* layers → *more* KV.
  So the KV-minimizing precision is a frontier, not "the smallest one":
  `min_kv_precision` finds **fp64 wins at tiny seq/batch** (KV negligible, depth
  dominates) but **int8 wins at huge seq/batch** (KV dominates — 1 byte/elem beats
  fp64's 8 despite int8's lower radix ceiling forcing more depth).
- **KV formula:** `KV_bytes = 2 (K+V) × n_layers × n_heads × head_dim × seq_len ×
  batch × bytes(precision)`. A looped/UT model still pays KV for its *applied* depth
  (the loop unrolls into the cache at inference) — looping saves params, not KV.
- **Caveat:** this is an accounting of what the op-set implies, not a baked model.
- **See-also:** `BLOG_NOTE…` §8; `c4_min/qwen_fit_solver.py`
  (`FitConstraints`/`solve_opconfig`); `FORWARDS_PER_STEP.md` §Integration;
  `docs/SOLVER_CONSTRAINTS.md`.

## 13. Layerwise speculation — parallelize the sequential digit-depth (weight-tie exploit)

- **What:** because the min-flop cell is weight-tied (one cell applied 15× per step at
  radix 4096, MSB-serial), running it on 15 *different* input states is **ONE matmul
  at 15× the batch**, not 15 matmuls. Speculate the 15 intermediate digit-states with
  a cheap draft, verify all 15 in one batched forward, accept the longest matching
  prefix, re-run serially from the first mismatch. Sound (a bad draft only triggers
  re-runs, never a wrong output).
- **Why it saves time:** turns 15 SEQUENTIAL dependent digit-layers (latency-bound) +
  dim-64 occupancy-starvation into one parallel verify.
- **MEASURED (single-stream, CUDA-graph, byte-exact):** serial 15-layer chain 286.3 µs
  → layerwise-spec verify **20.99 µs** = **13.6× depth-parallelism win**. Adding the
  2D steps×layers combine (K steps × 15 layers) fills the dim-64 occupancy: plateaus
  at **0.149 µs/step** from K=1024 (15,360 rows) onward — recovering the saturated-
  batch regime from ONE stream. Render-reduced single stream: 18.77 fps 1-GPU (misses
  35), folded 60.5 fps clears; ~37.5 fps 2-GPU (projected).
- **Caveat:** entirely **draft-quality bound** — a draft correct through layer m costs
  `21 + 17.3·(15−m)` µs, degrading linearly to the serial cost in the worst case
  (never wrong, only slower). The 0.11 µs saturated-batch reference is a *different*
  operating point (many streams); the honest single-stream figure is 21 µs.
- **See-also:** `CLEVER_MINFLOP_LAYERSPEC.md` (authoritative);
  `examples/clever_minflop_layerspec.py`.

---

## Two Pareto corners (they are genuinely opposite)

| corner | dtype | params/op | depth | wall-clock | Doom realtime? |
|---|---|--:|--:|---|---|
| **MIN-PARAMS** | fp64/fp128 | ~4 scalars | 1–20 | slow (fp64 = 0.02× fp32; MUL 603 ns, DIV 302 ns/lane) | render: marginal · raw: no |
| **MIN-WALLTIME** | bf16 radix-16 | 5–8 scalars | 8–16 (deeper) | fast (bf16 = 5.4× fp32; MUL 46 ns, DIV 23 ns/lane) | render: YES (35–105 fps) · raw: no (~5.5 fps) |

- Min-params trades **precision up** for **params down** — smallest weight count on
  the card's *slowest* datapath (fp64 = 1/42 of fp32, MEASURED GEMM).
- Min-walltime trades **depth up + params slightly up** for **wall-clock down** — every
  layer runs on the tensor cores. **bf16 is the fastest realized dtype (5.4× fp32);
  int8's theoretical 4× is NOT realized** (`torch._int_mm` tops out ~2.7×, occupancy-
  bound) — an honest measured correction to the "int8 = 4×" assumption.
- The full 64-row `precision × radix × extraction × mode` census is in
  `CLEVER_NONZERO_CONFIG_TABLE.md`; the min-walltime surface is `PRECISION_RADIX_SURFACE.md`.

---

## Honest scope caveats (carried across every realtime claim)

1. **The clever cells are the ALU *datapath* at a Doom *step-count*, not the Doom
   *program*.** A full byte-exact Doom-running clever VM does not exist — that is a
   re-architecture (fetch/decode/opcode-select + PC/SP/BP writeback + memory/stack +
   spec-decode integration), not a flag. The actual byte-exact Doom runs on the wider
   production **nibble** VM (~1.3–2.6 fps, a separate realtime track — see
   PERF_TRICKS_CATALOG).
2. **"Nonzero" vs "dense" differ ~43,000×.** ~5,043 nonzero signal vs ~217 M dense
   tensor. Both are legitimate senses of "params."
3. **The whole-value idealization is fp64/fp128; the byte-exact machine is fp32-LIMB**
   (#7). The blog headline census (3,183/26,119) is the Family-A LUT op-cell census —
   *neither* the assembled 4,887 idealization *nor* the honest 5,043; the honest total
   is stated in `MINPARAM_HONEST_TOTAL.md`, not the blog note.

## Reproduce

```bash
python examples/clever_minparam_alu.py --n 200000      # byte-exact cells + census
python examples/clever_minparam_alu.py --op allops     # per-op collapse table
python examples/clever_fp32_fullops.py --verify        # limb MUL/DIV byte-exact, no fp64
python examples/clever_minflop_fp32_runtime.py --verify # fp32-limb runtime, 0 fp64-tripwire
python examples/clever_minflop_layerspec.py --verify    # layerwise-spec byte-exact
python -c "import examples.clever_vm_fullisa as FI; c=FI.assembled_machine_census(); \
  print(c['looped']['TOTAL'], c['unrolled']['TOTAL'])"  # 473/2559 (31-op)
CUDA_VISIBLE_DEVICES="" PYTHONPATH=<repo>/c4_release python -m c4_min._fingerprint_build
# -> FINGERPRINT 174ece66... (unchanged; all sources off the build path)
```
