# REBUILD_05B_V5_UNBOUNDED — llmvm-qwen2.5-0.5b v5 candidate: no position counter, bounded KV cache

*[draft — AI-written, pending review]*

Branch `rebuild/05b-v5-unbounded` (rebased on `minflop-canonical` c96acb6d = v4). Opt-in build:
`autonomous_qwen05b_divmod_endpark.build(version=5)` = v4 (v3 + v4b divide) + the v5 patches in
`c4_min/autonomous_qwen05b_v5_fixes.py`. The default build and the package are unchanged.

Status: all gates below complete except the stock-HF GPU run of corpus id 743 (68k tokens; it was still running at hand-off). Proofs: readout 8/8 PROVEN, memcam PROVEN, Lean eviction PROVEN, selector bank PROVEN for N < 12,582,912 and REFUTED from 12,917,856.

## Short answer

* **Every position dependency in the 82-head census is removed or bounded by the stock fp32 RoPE
  itself.** v5 has no 1/N head, no spline, no recency lane and no RoPE-alias exposure. Each item is
  in §2.
* **The KV cache is bounded by the live state.** The host keeps, per (layer, kv group), only:
  * the tail (the current and previous frame);
  * the 32 anchor tokens, in the two readout groups;
  * the instruction-entry rows, in the two fetch groups;
  * the latest key of every written byte, in the memory CAM's group.

  Everything else is dropped after every frame. Cached rows: constant 1,302 rows (46,867 floats) from 18k to 1,007,826 tokens on `loop_sum:1200`, against 576.7M floats for a plain cache (572 floats per position); at most 1,510 rows over the whole 1,096 corpus.
* **What replaces the counter.** A readout head reads cos/sin(θ·N) of its own row from RoPE. It
  attends to 32 constant anchor tokens placed after BOS in every prompt (§3). Two heads do this: L0
  for the fetch CAM, L9 for the memory CAM. Readout residual: ≤ 4.6e-5 measured and ≤ 2.75e-4 in the any-order fp32 tier, for every query position in [33, 2^24): EXH, 8 queue jobs.
* **Latest-write-wins has no recency term.** The memory CAM scores content and the zero sink only.
  Eviction keeps exactly one key per byte: the latest writer, from the emitted tokens and the
  program. Superseded keys go at the frame end, or right after the early-key rows of an SI/SC frame,
  because that frame's own STK rows read memory. Margins: ≥ 13,168 nats at every position < 2^24, every key age and every cache that satisfies the invariant (analytic bound on the real weights, PROVEN).
* **What cannot be removed: the stock fp32 RoPE.** HF computes the angle as
  fl32(inv_freq · fl32(position)).
  * From 2^24 = 16,777,216 on, consecutive positions round to the same float. No weight can
    separate them.
  * Below that, the fast selector pairs (1..3) lose up to ~0.5 rad of angle accuracy per side as
    N grows.
  * The FIXED selector bank keeps its design margin for every N < 12,917,856. That is proven
    exhaustively; the margin turns negative at 12,917,953.
  * Jump runs: exact at 10M (182/182), 12M (91/91) and 14M (182/182); 61/91 at 16M.
  * **v5's position range: proven [0, 12.9M), measured exact to 14M.** The limit is set by fp32,
    not by the construction. A tried selector re-weighting reaches 2^24 in jump tests but breaks
    one prompt relay (§7).
* **Gates.** Every emitted token was compared with the reference VM; eviction and speculation were
  on: 1,096/1,096 corpus (2,819,436 tokens, no compaction); 1,007,826-token and 1,024,066-token runs; 10M-token runs 2/2 exact (10,079,826 and 10,247,266 tokens); DIV/MOD 464/464, 5,200/5,200, edge 20,402/20,402; the stock-HF literal loop at positions 0, 10M and 14M (jump emulation).
* **Owner-rule changes, both explicit:**
  * the prompt gains a fixed 33-token header (BOS + 32 anchor tokens); the frame format is
    unchanged;
  * eviction is part of the model's protocol. Without it, a byte that is written twice has two equal
    keys, and the read returns their average (`loop_sum:3` fails at token 301 with plain decoding).

## 1. Weights

| | v4 (package 29530e9a) | v5c candidate |
|---|---|---|
| builder | `endpark.build(version=4)` | `endpark.build(version=5)` |
| state-dict sha256 | `3528187f…` | `b64acf40789165190e9e093013d205599c72e652a89fb7abd145e243317163dd` |
| sparse export | — | `~/c4_runs/v5_unbounded/v5c.sparse.npz` |
| non-zeros | 913,351 | 863,971 (both 1/N splines and the uniform head are gone) |
| shape / config | stock Qwen2.5-0.5B | unchanged (`max_position_embeddings` stays 32,768: metadata only, §2.0) |
| vocab use | — | 32 new token ids `T_ANCH(j)` = VBASE + 308 + j |

## 2. The position dependencies and what v5 does with each

### 2.0 Does the stock model compute RoPE past 32,768?

Yes; checked in transformers 4.57.6, `modeling_qwen2.py`.

* `Qwen2RotaryEmbedding.forward` computes `freqs = inv_freq @ position_ids.float()` for whatever
  `position_ids` it is given.
* `max_position_embeddings` is only read into `max_seq_len_cached` / `original_max_seq_len`. Only
  the `dynamic_rope_update` decorator uses those, and only for dynamic rope types. This config has
  `rope_scaling = None`, so `rope_type = 'default'`.
* `use_sliding_window = False`, so every layer is full attention.

What does limit positions is the float32 product: positions p ≥ 2^24 collide (fl32(2^24 + 1) = 2^24).

### 2.1 Table

| dependency (v4) | where | v5 | status |
|---|---|---|---|
| 1/N uniform head (L0 h4); the count of cached entries drives the phase compensation | L0 g0 → L0 FFN spline (fetch), L9 FFN spline (memory) | head's o_proj entry zeroed; both splines removed (2 × 1,305 units); nothing reads ch 893 (asserted) | **removed** |
| spline horizon 32,767 | same | no spline | **removed** |
| query/key phase of the content CAMs | L1 FFN (PCB, IDXB), L10 FFN (MQB, ADRB) | rotation units unchanged; their cos/sin come from the anchor readouts (§3), valid at every N | **position-free** (EXH proof §4) |
| memory-CAM recency (pair 23/55) for latest-wins | L22 h7 | zeroed; sink re-centred σ = (15 + cos π/8)/2 | **removed**; latest-wins by eviction |
| zero-on-miss | END sink (v2), BOS | END sinks plus a new T_SEED sink (frame 1); always within 68 tokens | position-free |
| park keys on BOS (pair 21: anti-park past 13.6k) | 6+ groups | END parks (v2) plus T_SEED parks (new, frame 1); BOS evicted from every group after frame 2 | position-free |
| RoPE selector aliases (12,114, 28,727, …; ≥ 4.49M: deficit 0.0032 of the bank, §5) | every FIXED group | FIXED groups hold only the tail (≤ 104 tokens). The few far rows left anywhere cannot reach a selector: anchors have ONE = 0, so their L0 keys are exactly 0 on every other head's lanes; entry rows have their L2 selector key vetoed (K[0..3, G_INSTRE] = −K[0..3, ONE]); live memory keys sit in a group whose only head has no selector lanes | **no exposure** |
| fp32 RoPE angle rounding | every head | — | **bounded: N < 2^24 hard; measured exact to 14M** |
| prompt length | anchors' shift suppression | non-anchor rows stay ≥ 103 nats down for ages ≤ 955k (θ₃₁), and ≤ 900,000 is proven | prompt ≤ 900k tokens (the 16-bit fetch already limits it to 524k) |

## 3. The anchor readout (construction)

*Readout: L0 q-head 5 (kv group 0) and L9 q-head 0. Patch: `_token_anchor_readout`.*

**The anchors.** 32 tokens T_ANCH(j) follow BOS in every v5 prompt. Their embedding rows:

* have **no ONE lane**. Every key built from ONE or marker lanes is therefore exactly 0 on them at
  L0;
* carry an exact code e^{iφ_j} on one content pair's two AK lanes (16 lanes in total). No layer
  before L9 writes those lanes (asserted);
* are grouped four per pair, with φ = 0, π/2, 3π/2, π at positions j, j+1, j+2, j+3.

**Keys, values and query.**

* K is the identity from the AK lanes onto pair p; V is the identity onto two value dims per pair.
* The query is the constant 1/8 on the real dim of each content pair.
* Every row that has ONE (all non-anchors, BOS included) gets a key of −2^16 on pair 31:
  * that is −1,024·cos(θ₃₁·age) nats;
  * so its fp32 softmax weight is exactly 0 for every age ≤ 955k.

**What the head computes.** Each anchor scores β·cos(θ_n(N − j) − φ_j), with β = 1/64. So

    w(0) − w(π)       = 2 sinh(β cos(x − a)) / D
    w(π/2) − w(3π/2)  = 2 sinh(β sin(x − a)) / D,      x = θ_n N,  a = θ_n (j_n + 1.5),  D = 32 I₀(β).

o_proj applies R(a) and the gain D/(2β), so the head writes cos/sin(θ_n N):

* the relative error is (βc)²/6 ≤ 4.1e-5;
* the result does not depend on N, the cache size or the row type;
* the only rows it needs are the 32 anchors.

**Uses.**

* L0 readout, feeding L1 FFN: the 128 PCB/IDXB product units read it. The fetch query and the
  prompt keys therefore use the same phase source, and IDXB no longer needs 1/N.
* L9 readout writes QAXB[0:16]; the L10 MQB/ADRB rotation is unchanged.

**Other v5 patches.**

* `apply_seed_park_and_sink`: T_SEED gets END's park keys and memcam sink, so frame 1 has a target
  ≤ 35 tokens back.
* `apply_l2_entry_selector_veto`: see the table in §2.1.
* `apply_memcam_no_recency`: see the table in §2.1.

## 4. Proofs (queue; real built weights v5c)

| job | method | statement | verdict |
|---|---|---|---|
| `05b-v5c-readout-{fetch,memory}-{0..3}of4` | EXH | for every query position N in [33, 2^24) (4 shards), the readout's cos/sin residual against e^{i fl32(θ_n fl32(N))} (the angle RoPE actually applies) is ≤ 1e-3 in the robust tier (any fp32 summation order after RoPE: scores, max subtraction, exp, softmax sum, value sums, o_proj); every non-anchor row of age ≤ 900,000 scores ≤ −103.4 nats | **PROVEN 8/8** (r2 ids; E_real ≤ 4.53e-5, E_robust ≤ 2.742e-4 in every shard). The first submission (`-0of4` … without `-r2`) counted BOS as an anchor row and was REFUTED at N ≈ 1.045M: BOS's shift turns positive past 1.02M. The policy evicts BOS, and the proof now treats BOS as a non-anchor row (bounded by the shift check) |
| `05b-v5c-memcam` | analytic interval bound on the real weights | hit and zero sink win by ≥ 13,168 nats, at every N < 2^24, every key age and every cache of ≤ 2^40 rows satisfying the eviction invariant. Inputs: E_comp ≤ 1e-3 from the readout jobs; E_RAW ≤ 2e-6, an assumption carried over from v3 | **PROVEN** (5 s) |
| `05b-v5-selbank-{00..15}of16` | EXH | FIXED selector bank (pairs 0..3, the real fp32 inv_freq), every absolute query position N < 2^24, every distance d in 0..68 and every tail competitor δ' ≤ 104: the target beats every competitor by ≥ 0.0968 G² (the base design's class-gate swing) | **PROVEN for N < 12,582,912** (shards 00–11; min margin 0.2796 G²). Shard 12 is REFUTED: below the need first at N = 12,917,856, negative first at N = 12,917,953 (fp32 angle rounding of pairs 1–3). Shards 13–15 are REFUTED from their first positions (min −0.19 G²) |
| `05b-v5-evict-invariant-lean` | LEAN (core 4.36.0-rc2) | the incremental eviction step for memory keys never caches two keys of one address, and caches (a, r) iff r is a's last write | **PROVEN** (queue; compiles locally, no sorry; axioms propext, Classical.choice, Quot.sound) |
| HF RoPE / position collision | code + arithmetic | fl32(2^24 + 1) = 2^24; any two positions in [2^24, 2^25) that differ by 1 share the same RoPE | trivially true (stated) |

**Not machine-checked:**

* the link from emitted tokens to the abstract events of the Lean lemma. This covers the
  MEM-marker / MADDR / width parsing and the SI/SC early-key address = predecessor STK. It is
  checked at run time by the fail-stop monitor and by every gate, not proven;
* that a sink is always within 68 tokens. This is structural: the previous frame's END, or
  T_SEED for frame 1, is in the tail;
* FIXED-head margins at large N under fp32 rounding (measured: §5);
* the census assumptions S1/S3/E1 (unchanged from v1).

## 5. Gates (every emitted token vs the reference VM; eviction on)

Runner: `c4_min/unbounded_qwen05b.py`, the lean sparse arithmetic with per-group caches. A
speculation round never crosses an eviction point.

The HF literal loop is `c4_min/unbounded_hf.py`: stock `Qwen2ForCausalLM` plus transformers'
`DynamicCache`, with rows removed per layer and explicit `position_ids`. It feeds one token per
forward once rows are cached: HF builds one mask for all layers, so multi-token chunks would not be
causal in layers whose caches are shorter.

| gate | runner | result |
|---|---|---|
| full 1,096 corpus, no compaction, every program to HALT (incl. the 8 programs of 68k–293k tokens and the six rec_fib programs that needed compaction before v3) | lean bounded-KV, speculation, 6 shards | **1,096/1,096 exact**, 2,819,436 tokens; max cached rows 1,510; 293k-token program (id 734) max 1,436 rows, 160 live bytes |
| `src:loop_sum:1200` (≥ 1M tokens) | lean, speculation, no compaction | **exact, 1,007,826 tokens**, last position 1,008,206, 1,384 s (728 tok/s, 1 CPU thread, contended machine) |
| `src:loop_mix:610` (≥ 1M tokens; MUL, MOD every iteration) | same | **exact, 1,024,066 tokens**, last position 1,024,702, 712 tok/s |
| `src:loop_sum:12000` (≥ 10M tokens) | same | **exact, 10,079,826 tokens**, last position 10,080,206, 12,006 s (840 tok/s, 1 CPU thread); cached rows 1,298–1,302 over 575 timeline points |
| `src:loop_mix:6100` (≥ 10M tokens, MUL/MOD) | same | **exact, 10,247,266 tokens**, last position 10,247,902, 12,747 s (804 tok/s); cached rows 1,370–1,378; invariant monitor on, 0 stops |
| DIV/MOD, 464 former step-2 failures | lean, speculation | **464/464** |
| DIV/MOD fresh battery, seed 20261125 (2,000 uniform + 600 log-uniform pairs × DIV, MOD) | same | **5,200/5,200** |
| DIV/MOD edge cross product (10,201 pairs × 2) | same | 20,402/20,402 |
| stock HF literal loop (`Qwen2ForCausalLM` + evicting `DynamicCache`), CPU | `unbounded_hf.py` | `base:si_li`, `func`, `loop`, `pshgap35`: **4/4 at jump 0, 4/4 at jump 10M, 4/4 at jump 14M** (last position 14,000,537) |
| stock HF literal loop, GPU 0 | same | **3/3 at jump 10M** (`loop_sum:3`, `loop_mix:2`, `pshgap100`; last position 10,002,726…); jump 0 with `loop_sum:37`: **3/3** (`loop_sum:37`: 30,906 tokens, last position 31,286) |
| eviction-invariant monitor (fail-stop if two cached store keys share an address) | runs on code ≥ ca6e5066 (11:48): the corpus re-run (`c1096_r2`, commit bb3d5389) and `loop_mix:6100` | corpus re-run **1,096/1,096 exact, 0 stops** (2,819,436 tokens); `loop_mix:6100`: **exact, 10,247,266 tokens, 0 stops** |
| without eviction (`--no-evict`, control) | lean | `loop_sum:3` **wrong at token 301**: two equal keys of an overwritten variable tie |

**Jump emulation** (`--jump J`):

* The program part of the prompt stays at positions 0..P−37. The seed frame and everything after
  it start J positions later.
* Before the seed is prefilled, the prompt rows are evicted as they would be in a long run.
* This is the cache geometry of a run at absolute position ~J. It tests position dependence without
  running J tokens; it is not counted as a long run.

| jump (absolute position of the run) | programs | exact |
|---|---|---|
| 0 / 1e5 / 1e6 / 4.49e6 (the strongest selector alias) | 7 short programs incl. `loop_sum:3`, `loop_mix:2`, `pshgap35` | 7/7 each |
| 10,000,000 | corpus1096 shards 0 and 2 of 12 (≤ 40k tokens): 182 programs | **182/182** |
| 12,000,000 | corpus1096 shard 0/12: 91 | **91/91** |
| 12,500,000 (inside the proven bank range) | corpus1096 shards 3 and 4 of 12: 182 | **182/182** |
| 14,000,000 | corpus1096 shards 0 and 1 of 12: 182 | **182/182** |
| 16,000,000 | corpus1096 shard 0/12 | 61/91 (30 wrong) (fp32 regime, §7) |

**RoPE selector aliases over [70, 2^24)**, measured with the bank's real frequencies:

* the four-pair bank Σ_j cos(θ_j δ) comes within 0.0032 of its peak at δ = 4,486,741, i.e. 32
  logits;
* also 0.0036 at 16,375,514 and 0.0036 at 6,019,392.

So in a cache that kept far rows, a far row of the target's class would come within ~4 nats of the
target. v5 keeps no such row (§2.1).

## 6. Cache size vs tokens

Cached rows, summed over every (layer, kv group) that has a head. Timeline every 500 frames;
plain = 572 floats per position (the v5c compact layout).

| run | tokens | cached rows (min–max over the run) | cached floats at the end | plain cache at the end |
|---|---|---|---|---|
| `loop_sum:1200` | 1,007,826 | 1,298–1,302 (constant from 17,881 tokens on) | 46,867 | 576.7 M floats |
| `loop_mix:610` | 1,024,066 | 1,370–1,378 | 51,319 | 586.1 M floats |
| corpus id 734 | 292,916 | ≤ 1,436 (160 live bytes) | — | 167.8 M floats |
| `loop_sum:12000` | 10,079,826 | 1,298–1,302 (constant) | | |

Composition of the ~1,300 rows (loop_sum):

* 16 attention-bearing groups × ≤ 71 tail rows;
* the 32 anchors in L0 g0 and in L9 g0;
* the 39 instruction-entry rows in L2 g0 and L2 g1;
* 24 live bytes in L22 g1.

The total depends on the program, not on the run length. It grows only with the live state
(written bytes) and the program size.

## 7. What remains, and why

* **Positions ≥ 2^24 are impossible on stock fp32 RoPE.** HF computes `position_ids.float()`, and
  consecutive positions above 2^24 are identical floats. Going further would need a different
  position datatype, which is an architecture change.
* **Positions between 12.9M and 2^24 are not proven, and fail from ~16M.**
  * The exhaustive bank proof holds the design margin up to N = 12,917,855.
  * Jump runs are exact at 14M (182/182) and break at 16M (61/91 (30 wrong)). In the diagnosed case
    (`loop_mix:2`, token 5) the FIXED heads pick the row one position off: fp32 rounding of pairs
    1–3 (up to ~0.5 rad per angle near 2^24) shifts the bank's peak.
  * **Tried (v5d, not adopted):** w = (4, ¼, 1, 1) on pairs 0..3 (`apply_selector_reweight`,
    exact power-of-two rescale of 77 FIXED queries).
    * Benefit: margin ≥ 0.087 G² up to 2^24 (EXH on 20k-position windows); jump runs 7/7 at 14M,
      16M and 16.7M.
    * Failure: it raises pair 0's near-return at Δ = ±6 (cos 6 = 0.96), so a prompt relay of
      instruction 0, sitting next to the anchor block (anchors carry no keys), picks a T_MIN at the
      wrong distance. `base:imm` is wrong at token 1 at position 0.
    * Not built: a reweight that keeps Δ ≤ 8 sidelobes low, or a padding block between the
      anchors and instruction 0. Either would extend the range to 2^24.
* **Eviction is required, not optional.** Latest-wins and the readouts' suppression of old rows
  both assume it.
* **The HF literal loop** has no multi-token speculation here (see §5), so its long runs are slow.
* **I/O, self-host and Doom are not gated on v5: the I/O wrapper does not compose with v5 as
  built.** `feat/05b-io` (`autonomous_qwen05b_io.build_io`) and the self-host runs on top of it
  (the L1 if/else/loop with the original compiler, `feat/selfhost-05b-levels`) were requested as
  gates. They need READ/PRTF and an input section. Applying the wrapper to `build(version=5)`
  collides in three places (checked against the code):
  1. **Token ids.** The wrapper's T_IB = VBASE + 320 … 575 overlaps v5's anchor tokens
     VBASE + 308 … 339.
  2. **Attention head.** Its counting head is L0 q-head 5, which is v5's fetch readout head.
  3. **Input-row addressing is a count.** Each input row's address is IN_BASE + its index. The
     wrapper computes that index from a uniform-attention reciprocal (CH_IN_RECIP) decoded by
     threshold banks that resolve only N_MAX = 1,024 rows. This count runs over prompt rows only, so
     it does not limit run length. It does limit input size, and v5 does not lift it.

  **What lifting 1,024 would take (derived, not built).**
  * Address input rows by position instead of by count. Every prompt row already gets cos/sin(θN)
    from the L0 readout, so a row can know its own position.
  * Turning that into an exact integer row index needs a fine-phase readout: the 8 content pairs
    resolve a position only to ~9 tokens (θ₂₄ · 2.7e-4 residual), so pairs 0–7 would be needed.
  * It also needs an FFN decoder from phases to the 16 address nibbles, i.e. extra layers.
  * The alternative is to leave input addressing count-based with wider threshold banks. Then the
    limit only moves.

  **What v5 does give the self-host working sets you measured.**
  * Run length and kept frames are unbounded: no compaction, no window, ≤ 14M positions.
  * The cache holds about 1,300 rows plus one row per live byte plus the program. Superseded store
    keys are evicted (on v3 they could not be).
  * So 73,127 frames' worth of history at L2 costs nothing. 3,507 live words = 14,028 byte keys
    in L22 g1, well inside the memcam proof's 2^40 rows.
  * The binding limits for those levels are then the I/O port (above) and the 14M-position fp32
    range.
* **Doom prefix: not run.** It needs the I/O build (above).

## 8. Proposed FEATURE_MATRIX / STATUS_MAP text (not applied)

FEATURE_MATRIX, 0.5B column, new row "Unbounded positions / bounded KV (v5 candidate)":

> **v5 candidate (opt-in, `build(version=5)`, sha256 `b64acf40…`; docs/REBUILD_05B_V5_UNBOUNDED.md).**
>
> * **What changed.** The phase compensation reads cos/sin(θN) from RoPE itself, through 32 constant
>   anchor tokens after BOS and two readout heads (L0, L9). The 1/N uniform head and both
>   32,767-position splines are removed. The memory CAM has no recency term.
> * **KV cache.** The host keeps, per (layer, kv group), only:
>   * the tail;
>   * the anchors, in the readout groups;
>   * the program's instruction-entry rows, in the fetch groups;
>   * the latest key of every written byte.
>
>   Cache size is constant in the run length: ~1,300 rows at 1M tokens against 577M floats for a
>   plain cache.
> * **Gates (every token vs the reference, no compaction):**
>   * 1,096/1,096 corpus;
>   * 1.0M-token `loop_sum` and `loop_mix` runs;
>   * 10M-token runs 2/2 exact (10,079,826 and 10,247,266 tokens);
>   * DIV/MOD 464, 5,200, edge 20,402/20,402;
>   * the stock HF loop at positions up to 14M.
> * **Proofs:**
>   * readout residual ≤ 2.75e-4 for every position < 2^24 (EXH);
>   * memory reads win by ≥ 13k nats at every position < 2^24 and every key age, given the eviction
>     invariant;
>   * FIXED selector bank ≥ design margin for every position < 12.9M (EXH).
> * **Limit.** Stock fp32 RoPE cannot separate positions ≥ 2^24. Selectors are proven to 12.9M,
>   exact in tests to 14M, and fail from ~16M.
> * **Protocol changes.** A 33-token prompt header; eviction is required.

STATUS_MAP, 0.5B section:

> | V5-1 | anchor readouts (fetch L0 h5, memory L9 h0), every N in [33, 2^24) | PROVEN EXH `05b-v5c-readout-{fetch,memory}-{0..3}of4-r2` |
> | V5-2 | memory CAM without recency: hit / zero sink at every N < 2^24, every age | PROVEN `05b-v5c-memcam` (given V5-1, E_RAW, eviction invariant) |
> | V5-3 | FIXED selector bank under fp32 RoPE | PROVEN N < 12,582,912 (`05b-v5-selbank-00..11of16`); REFUTED from 12,917,856 (shard 12) |
> | V5-4 | gates | 1,096/1,096; 1M ×2; 10M 2/2 exact (10,079,826 and 10,247,266 tokens); DIV/MOD 464 / 5,200 / edge 20,402/20,402; jump 10M 182/182, 14M 182/182; HF loop to 14M |
> | V5-5 | eviction invariant (≤ 1 key per byte, a sink within 68) | runtime monitor, 0 stops; not machine-checked |

Package (proposed, not done): ship `build_prompt` (the 33-token header), `unbounded_hf.HFBounded`
(evicting `DynamicCache` with explicit positions) and the v5 weights as a new package version, next
to v4. The package default stays v4 until the owner decides on the two protocol changes.

## 9. Files and rerun

* `c4_min/autonomous_qwen05b_v5_fixes.py`: the patches (`apply_v5`), `build_prompt` (the v5
  header), `T_ANCH`.
* `c4_min/autonomous_qwen05b_divmod_endpark.py`: `build(version=5)`.
* `c4_min/unbounded_qwen05b.py`: the bounded-KV lean runner (eviction policy, latest-writer map,
  early-key point, speculation, jump emulation).
* `c4_min/unbounded_hf.py`: the stock-HF literal loop with an evicting `DynamicCache`.
* `c4_min/run_v5_gate.py`: the gate. It takes program specs, `--set corpus1096`, `--div edge|battery|pairs`,
  `--jump`, `--spec`, `--hf`.
* `analysis/rebuild_05b_v5/`:
  * `build_v5.py`;
  * `prove_readout.py`, `prove_memcam_v5.py`;
  * `diag_jump.py` (per-head attention diff between two geometries);
  * `liveness.py`, `sparse_load.py`.

```
PYTHONPATH=. python analysis/rebuild_05b_v5/build_v5.py OUT.sparse.npz
python -m c4_min.run_v5_gate --npz OUT.sparse.npz --spec src:loop_sum:1200
python -m c4_min.run_v5_gate --npz OUT.sparse.npz --spec --jump 10000000 base:si_li
python -m c4_min.run_v5_gate --npz OUT.sparse.npz --spec --set corpus1096 --shard 0 6
python -m c4_min.run_v5_gate --npz OUT.sparse.npz --spec --div battery --seed 20261125
python -m c4_min.run_v5_gate --npz OUT.sparse.npz --hf --jump 10000000 base:si_li
python analysis/rebuild_05b_v5/prove_readout.py --npz OUT.sparse.npz --which memory --range 33:16777216
python analysis/rebuild_05b_v5/prove_memcam_v5.py --npz OUT.sparse.npz
```

## 10. v5b (second round): I/O composition, full fp32 range, signed DIV/MOD, rebasing, self-host

*[draft — AI-written, pending review]*

### 10.1 Builds

| build | what | sha256 |
|---|---|---|
| v5e | v5c + selector-bank weights (2, ½, 1, 2) on pairs 0..3 (77 FIXED queries, power-of-two rescale) | `8f33c583…` |
| v5f | v5e + anchors moved to VBASE+900 + an exact anchor flag lane + fetch readout moved to L1 q-head 6 | `cc06df19…` (no I/O), `0937a158…` (+ I/O neural) |
| v5g | v5f + signed DIV/MOD (`signed_divmod=True`, feat/signed-divmod) | `41bcf9b6…` (no I/O), `32636db8…` (+ I/O neural) |
| **v5h (candidate)** | v5g + I/O + the wrapper's own FIXED head (L7 char route) on the same bank weights | **`04b4999c…`** |

Build: `LLMVM_SIGNED_DIVMOD=1 LLMVM_05B_SELW=2,0.5,1,2 PYTHONPATH=. python analysis/rebuild_05b_v5/build_v5_io.py OUT --io neural`.
The two research switches select the v5b options; with neither set, `build(version=5)` is still v5c.

### 10.2 Making the I/O wrapper compose with v5 (`autonomous_qwen05b_io.build_io(version=5)`)

* **Token ids.** The anchors moved from VBASE+308… to VBASE+900…, clear of the wrapper's
  VBASE+320–855.
* **Attention head.** The fetch readout moved from L0 q-head 5 to L1 q-head 6 (kv group 0). L0
  q-head 5 and L0 g0's pair-31 lane are left to the wrapper's input counter.
  * At L1 the anchors' AK lanes are still exact: no layer before L9 writes them.
  * The L1 FFN that rotates PCB/IDXB is the same layer, so the readout feeds it directly.
* **The counter must not count anchors.** The wrapper's counter keys every row without ONE as
  "in class", and anchors have no ONE. So the anchors carry an exact flag lane, and the counter's
  K gets −16 on it.
* **Signed DIV/MOD channels.** Signed DIV/MOD takes channels 86/87, which are inside the
  wrapper's CH_IO = 86..93. When they are taken, the wrapper uses the first eight free channels.
  The v2–v4 I/O builds are unchanged, because the condition never triggers there.
* **Prompt.** `build_prompt_io(code, input, v5=True)` lays out BOS, 32 anchors, program, input
  section, SEED, seed frame.
* **Eviction.** The runner registers every input row as a one-byte store key in the
  latest-writer map, at 0x10000 + i, 0xC00000 + i or 0xE00000 + i. Later stores supersede them.
* **Long prompts** use a chunked prefill, with eviction between chunks. During the prefill L0 g0
  keeps the input rows for the counter.

**Not done: mid-run input requests (T_TOOL_CALL).** The v1–v4 host answers a request by
appending input rows and re-prefilling. v5 has no re-prefill, and the wrapper's index counter
only sees rows present in L0 g0. Appending rows mid-run would need the input rows kept in L0 g0
forever and a counter whose out-of-class suppression holds at any distance; neither is built.
Interactive programs, tool mode and Doom (which reads its WAD through tool calls) are therefore
not run.

**The 1,024-row input limit is not lifted.** The wrapper's fine bank costs 2 FFN units per index
step at L2: 1,920 units for 1,024 rows. The bank cannot leave L2: coarse bank at L0, sharpen at
L1, fine bank at L2, phase stage at L3, and ADRB is first read at L4. So the same design stops at
roughly (4,864 − 427) / 2 ≈ 2,200 rows.

The position-based addressing derived in §7 needs two pieces, both unbuilt:
* a fine-phase readout on the fast pairs;
* a phase-to-nibble decoder.

Neither the design nor its proof were done in this round.

### 10.3 Full fp32 range (< 2^24): selector weights (2, ½, 1, 2)

* **How the weights were chosen.** I searched weight vectors with the exhaustive bank script
  (20k-position windows), then ran the instruction-0 relay check (`base:imm` at position 0).
* **Why the earlier v5d weights failed.** v5d used (4, ¼, 1, 1). Its pair-0 near-return at
  Δ = ±6 scored 2.77 against v5c's −0.65, which broke the relay. With (2, ½, 1, 2) the bank keeps
  0.18 G² at 16.7M and 1.18 G² at small N.
* **Proof.** `05b-v5e-selbank-{00..15}of16` is **PROVEN 16/16**. The margin is ≥ 0.0968 G² for
  every N < 2^24, every d ≤ 68 and every δ' ≤ 104, with the bank weights read from the real
  weights.
* **Jump gates at 16.7M:** v5e 182/182, v5h 182/182.
  * v5c failed 30/91 at 16M.
  * Compare v5c (bank weights 1,1,1,1): proven only below 12.58M.
* **So positions are now proven and measured exact over the whole stock-fp32 range
  [0, 2^24).**

### 10.4 Past 2^24: what limits it, and rebasing

**The limit.** HF computes `position_ids.float()`. Positions p ≥ 2^24 round to even, so two
consecutive tokens get the same RoPE angle. No weight can separate them, and this is a property
of the stock fp32 path.

**Rebasing** (`BoundedVM.rebase`, `--rebase-above P --rebase-to P0`).
* The runner keeps every cached row's pre-RoPE key next to its rotated key. At an eviction point
  it subtracts Δ from every row's position and re-rotates all cached keys from their pre-RoPE
  values at the new positions.
* This is what the stock forward would have produced for a run started Δ positions earlier.
  The pre-RoPE key of a row does not depend on its absolute position: the hidden states depend
  on positions only through relative angles.
* Relative distances are unchanged; only the fp32 magnitudes shrink.
* It is a host-side RoPE application to the model's own keys. Under the owner's "no host-computed
  values" rule this needs a ruling. It is not re-prefill: no hidden state is recomputed.
* With HF's `DynamicCache`, which stores only rotated keys, the host would rotate the cached keys
  by −θΔ directly. That is equal to rebasing only up to fp32 rounding, and was not tested.

**Measured (lean runner):**

| run | result |
|---|---|
| `loop_mix:610` (1,024,066 tokens), rebasing whenever a frame ends above position 200,000 | exact, 6 rebases, last position 124,621 |
| jump emulation to absolute 1.6·10^7, 10^8, 10^9, 4·10^9 (past 2^32), rebased to 10^5 before the seed | 7/7 short programs at each |
| corpus sample, absolute 1.6·10^7 and 10^9 | 91/91 and 91/91 |

**What remains with rebasing.**
* The oldest rows (anchors, prompt, old live keys) drift to large negative positions. Their
  angles on the slow content pairs then carry fp32 error θ_n·|p|·2^-24.
* This reaches the readout's 1e-3 tolerance at |p| ≈ 10^9 on pair 24. That is an estimate, not
  measured.
* With rebasing, the run length is limited by that error rather than by 2^24.

### 10.5 Signed DIV/MOD

* **Composition.** `build(version=5, signed_divmod=True)` composes. Every v5 structure assert
  passes. The only collision, channels 86/87 with the I/O wrapper, is resolved as in §10.2.
* **Control.** Signed pairs (negative dividends and divisors, INT_MIN/−1) are exact 10/10 against
  the signed reference (`LLMVM_SIGNED_DIVMOD=1`) and 2/10 against the unsigned one.
* **Gates on v5h** (signed reference): 464 464/464, fresh 5,200 5,200/5,200, edge
  20,402/20,402.

### 10.6 Gates on v5h (every token vs the reference; eviction + speculation; no compaction, no re-prefill)

| gate | result |
|---|---|
| 1,096 corpus (signed reference) | **1,096/1,096** |
| asm I/O battery (data, flag, stdin loads, PRTF) | **4/4** (the request case is skipped, §10.2) |
| C stdout set (hello, print_ints, print_chars, print_loop_sum, print_strings, print_widths): stdout vs reference and gcc | **5/6**: hello, print_chars, print_loop_sum, print_widths and print_strings are exact (stdout == reference == gcc). print_ints differs at step 1,696 (MOD with INT_MIN). The neural libc (`io05b_libc_neural.c`: "Digits use the VM's unsigned DIV/MOD") and the I/O oracle (`io05b_oracle`) both assume UNSIGNED DIV/MOD; the signed build computes c4.c's signed MOD (−8, not 8), so the unsigned reference and the libc's digit loop no longer agree. On the unsigned v5f+io build print_ints is exact. Fixing this needs a signed-safe libc digit path plus a signed I/O oracle (not done) |
| C stdin set (echo, upper, read_buffer, sum_numbers, count_lines; interactive skipped) | **5/5** (interactive skipped) |
| argv | **1/1** |
| **self-host L1, original READ/PRTF compiler, one-liner** | v5f+io: **exact, 929,741 tokens / 26,564 steps, stdout == reference, listing == host compiler (5 words, data equal)**. The whole 7,125-instruction compiler is the prompt (57,560 tokens): no code paging, no compaction, no rebuilds. Max 16,980 cached rows, 1,459 live bytes; 2,442 s at 381 tok/s on 1 CPU thread. v5h: **exact**, 929,741 tokens, listing == host, 2,106 s (441 tok/s) |
| **self-host L1, if/else** (working set 1,018 kept frames, which did not fit any window before) | v5f+io: **exact, 3,533,706 tokens / 100,963 steps, stdout == reference, listing == host compiler (34 code words, data equal)**, 549 input rows; max 17,419 cached rows, 1,898 live bytes; 6,868 s (514 tok/s, 1 CPU thread). On v5h: running at hand-off |
| Doom boot | not run: needs mid-run tool-call input (§10.2) |

On v5f+io the stdout C programs also matched: hello, print_ints and more exact; stdout equal to
the reference and to gcc; argv 1/1; stdin echo, upper, sum_numbers exact.

### 10.7 Proofs on v5h (queue)

| job | verdict |
|---|---|
| `05b-v5hio-readout-{fetch,memory}-{0..3}of4` | **PROVEN 8/8** (residual ≤ 2.74e-4, robust tier, N ∈ [33, 2^24)) |
| `05b-v5hio-selbank-{00..15}of16` | **PROVEN 16/16** (bank (2,½,1,2), margin ≥ 0.0968 G² for every N < 2^24) |
| `05b-v5hio-memcam` | **PROVEN** |
| `05b-v5-evict-invariant-lean` | PROVEN (weight-independent) |

The `05b-v5gio-selbank-*` jobs ended NO_RESULT_LINE: v5g had two bank-weight classes, because the I/O char head was not re-weighted. v5h fixes the build.

## 11. Third round: mid-run input, signed-safe libc, v5h if/else

*[draft — AI-written, pending review]*

### 11.1 Self-host if/else on the v5h candidate

* **Exact**: 3,533,706 tokens / 100,963 steps.
* Listing == host compiler (34 words, data equal).
* Max 17,419 cached rows. Same result as on v5f+io.

### 11.2 Signed-safe libc and signed I/O oracle

**The libc fix** (`io05b_libc_neural.c`, both `__pf_num` and `__pf_u`):
* A word ≥ 2^31 is negative under signed DIV/MOD. For such a word the digit loop takes one
  unsigned step: q = ((v >> 1) & INT_MAX) / (base / 2), d = v − q·base.
* Under unsigned DIV/MOD this gives the same results, so one libc serves both builds.

**The oracle fix.** `io05b_oracle` takes DIV/MOD from `byte_memory_oracle_divmod.divmod_word`,
which honours `LLMVM_SIGNED_DIVMOD`.

**Result.** print_ints is exact on signed v5h and unsigned v5f, with stdout equal to gcc. hello
and print_chars are also exact on both. On v5i the whole print set is exact (§11.3 table).

### 11.3 Mid-run input without re-prefill (v5i = v5h + one L0 change)

**Host** (`BoundedVM.append_input`, `_maybe_answer`).
* When a frame ends in T_TOOL_CALL (neural READ request), the host appends the next stdin block,
  or [T_IEOF], as input rows. It does this before feeding the END row.
* The rows get the positions a re-prefill would have given them: `input_start + n_input + j`, the
  end of the input section. Those positions are behind every frame.
* Attention is causal **by position**: a row sees cached rows with a smaller position, so the
  appended rows see the program and the earlier input rows and no frame.
* The rows become store keys at index n_input + j and supersede older keys for the same address.
* Speculation rounds stop before a request END, so it is answered before it is fed.
* Every cached row carries its own position. The tail rule uses positions, and generated-frame
  bookkeeping skips appended rows.

**The counter at any distance.**
* The wrapper's L0 counter keys in-class rows (input rows, BOS) at exactly 0. A cached in-class
  row therefore scores 0 at every distance.
* L0 g0 now keeps BOS and every input row for the whole run. This is bounded by the input
  size.
* So that the group's FIXED heads can never alias onto those far rows, the rows lose their
  selector-bank key in L0 g0 (`io_l0g0_selector_veto`, the same construction as the L2 entry-row
  veto). v5i sha256 `b5c793ba…`.
* Out-of-class rows present at append time are tail frame rows. They are hidden by the
  position-causal mask, because their positions are larger.

**Gates (v5i, signed reference, eviction + speculation, no re-prefill)**

| gate | result |
|---|---|
| asm battery including the READ request | **5/5** |
| C stdin set including `interactive` (2 requests answered mid-run) | **6/6**, stdout == reference == gcc |
| argv | 1/1 |
| C print set (hello, print_ints, print_chars, print_loop_sum, print_widths, print_strings) | **6/6**, stdout == reference == gcc (print_widths 249,096 tokens; `~/c4_runs/v5_unbounded/gates/v5i/io_print.json`) |
| self-host L1 one-liner with the source in 2 stdin blocks (1 READ request mid-compile) | **exact**: 935,796 tokens / 26,737 steps, 1 request answered mid-run, stdout == reference, listing == host compiler (5 words, data equal); max 17,560 cached rows. Run on 2026-12-17 with checkpoints (killed three times by machine crashes, resumed at token 429,731; the resumed segment ran at 808 tok/s after the runner speed fix of §12.5). `~/c4_runs/v5c_input/gates/selfhost_l1_oneliner_2blocks_v5i.json` |

**Proven (§12.2).** `05b-v5iio-l0g0-veto` PROVEN: the veto is the only difference from v5h, and no far
BOS/input row can win a role head of L0 g0 at any distance or position < 2^24.

### 11.4 Still open

* **The 1,024-row input limit** (§10.2: fine-bank unit budget). With mid-run input, the index
  keeps growing, so this limit, not the protocol, now blocks long interactive input.
* **Doom.** It reads its WAD through tool calls, i.e. thousands of input rows; tool mode on v5 is
  also not wired. Doom needs the position-based input decoder first.

## 12. Fourth round: delivery-relative input, tool mode, code paging, Doom boot on v5

*[draft — AI-written, pending review]*

Branch `rebuild/05b-v5c-input`. No canonical package weight was changed.

### 12.1 Builds and the anchor-layout fix

* **The fix.** `build(version=5)` had silently become the v5f layout (commit e92c3261). The layout is now
  a build parameter: `build(version=5, v5_layout='v5c'|'v5f')`, default `'v5c'`.
  * `build_io(version=5)` asks for `'v5f'` (anchors at VBASE+900, fetch readout on L1 q-head 6, anchor
    flag lane).
  * Prompts take `anchor_base`; `anchor_base_for(meta)` reads it from an export's metadata.
* **Rebuilt hashes** (`analysis/rebuild_05b_v5c/build_hash.py`): v2 `8306321d`, v4 `3528187f`, v5c
  `b64acf40`, v5h `04b4999c`, v5i `b5c793ba`, all equal to the recorded ones.
* **New build: v5i-tool** = v5i's construction with `build_io('tool', version=5)`, sha256 `ea314623…`
  (`~/c4_runs/v5c_input/builds/v5i_io_tool.sparse.npz`). Every weight mechanism is v5i's; only the I/O
  mode differs (OPEN/READ/CLOS/PRTF are requests, no neural stdout route).

### 12.2 Proof: the v5i L0 g0 veto

`analysis/rebuild_05b_v5c/prove_l0g0_veto.py`, job `05b-v5iio-l0g0-veto`: **PROVEN** (analytic interval
bound on the real exported weights, any fp32 summation order). It checks:

* **Structure.** v5i differs from v5h in exactly one tensor: L0 `k_proj`, kv group 0, selector lanes
  0..3 / 32..35, on the four in-class flag columns. Every entry there is −K[lane, ONE]. So no key of any
  other token changed, and the v5h selector-bank proof still covers every tail competitor.
* **Margin.** For each of the 453 live query tokens and the four role heads (q-heads 0..3), the design
  target in the tail beats every one of the 515 far tokens (BOS, T_IB, T_IS, T_IE, T_IEOF).
  * This holds at every distance and every query position < 2^24.
  * The margin is ≥ 40,926 nats; 388 logits are needed for 2^40 far rows to weigh < 2^-30.
  * The angle-error bound is deliberately crude: 2 rad on pair 0, 1 on pair 1, 0.5 on pairs 2–3.
* **Values.** The far rows carry 0 on every value lane those heads read, so they can only dilute.
* **Counter.** The counter head (q-head 5) reads only lane 31. There the veto changed nothing, and every
  far key is exactly 0.

### 12.3 Lifting the 1,024-row input limit: delivery-relative input (no weight change)

**The position-based decoder was not built.** It is not buildable to 2^24 on these weights within any
budget I could justify (*derived*, from the RoPE table and fp32, not from a build):

* **Slow pairs are ambiguous.** Qwen2.5's slowest pair (θ₃₁ = 1.54·10⁻⁶) has a period of 4.08M positions,
  shorter than 2^24. So no single pair identifies a position in [0, 2^24). Combining pairs means
  composing rotations, i.e. products of phasors in the FFN, an inexact operation whose error compounds.
* **Fast pairs are lost to fp32.** The fast pairs that would resolve the low bits lose up to 0.5–1 rad of
  angle near 2^24 (fl32(θ·N); §10.3).
* **Readout resolution.** The anchor readout's 2.7·10⁻⁴ residual resolves a slow-pair position only to
  ~9 tokens (§7).

An exact integer decoder therefore needs a multi-stage unwrap whose error budget I could not close.

**What replaces it: delivery-relative input.** The limit was only a limit because every delivery got a
fresh, ever-growing index. Opt-in: `LLMVM_IO_DELIVERY=relative`, or `relative=True` in
`io05b_oracle.Machine`, `io05b_link.compile_io` and `BoundedVM`.

* **Rule.** Every delivery (the next stdin block, or a tool result) replaces the previous one. Its rows
  are input rows DLEN.. (DLEN = the data-segment rows, which stay). The reference clears the previous
  delivery's stdin/flag bytes.
* **Libc.** The cursor rewinds to DLEN after every request. `compile_io(relative=True)` rewrites
  `__raw_inreq();` (neural) and the head of `__lib_tres` (tool).
* **Host** (selection only):
  * The previous delivery's rows leave the counter's group (L0 g0) and the latest-writer map, so their
    memory-CAM keys are evicted.
  * The new rows are forwarded at **positions input_start + DLEN + j**, exactly where that delivery
    would sit in a prompt that carried it.
  * The seed frame and every later row are moved behind the whole N_MAX window (`seed_gap`).
  * So a delivery's rows see BOS, the anchors, the program's entry rows and the data rows: what a
    re-prefill would show them, and no frame.
* **The model computes the index itself**, as before: the counter (exact 0 key for in-class rows, any
  distance) plus the proven 1,024-row bank.

What is and is not lifted:
* **Per delivery:** still ≤ N_MAX − DLEN rows (the bank).
* **Total input:** unbounded.
* **Positions:** the input rows always sit at the same low positions, while frames run anywhere below
  2^24. The memory CAM is proven at every key age (`05b-v5hio-memcam`), and the veto proof (§12.2)
  covers the far rows.

The weights are unchanged (v5i), so the v5h/v5i proofs apply as they are.

### 12.4 Past 2^24 without host rotation: re-origin by token routing (proposal, with a feasibility estimate)

Rebasing (§10.4) re-rotates the cached keys on the host. The owner has not ruled on it, so the Doom run
in §12.6 uses it only as a labelled opt-in mode. The alternative below needs no host arithmetic: the host
only routes tokens the model already emitted, or program tokens, to new positions, and the model
recomputes every key itself.

**Re-origin R** (every ~16M positions). The host starts a fresh cache epoch at origin 0 and prefills, by
token routing only:

1. BOS and the 32 anchors (constants);
2. the resident code pages, verbatim program entries at their natural slots (§12.5);
3. the current input delivery, verbatim, at its usual rows;
4. **the memory image:** for every live word, the latest frame that stored it, re-fed verbatim. These
   are the model's own emitted tokens: the MST marker, the address bytes and the value bytes. Frames
   that stored only zero bytes can be dropped, because the zero sink answers 0 (rule R_Z of
   `paged_longrun`);
5. the last two frames verbatim, then generation continues.

This is the v1–v4 compaction re-prefill (frame selection, already accepted host power) applied once per
2^24 positions instead of every few thousand.

**What has to hold.**

* **(E1) Store keys depend only on the frame's own tokens.** A re-fed store frame must produce the
  same L22 g1 key and value rows whatever frame precedes it. The key comes from the MEM section's
  address phases (ADRB, built from the MADDR tokens through the L6/L7 carry and the L10 rotation) and the
  value bytes. The heads that feed those rows select within ≤ 68 tokens, i.e. possibly into the
  preceding frame. So E1 needs an attention-dependency audit of the rows that build ADRB/MBYTE at O_V0..
  If the audit fails, each stored word costs its own frame plus its predecessor (2 × 35 tokens), as in
  the v2 compaction rules.
* **(E2) Every replayed key carries the latest value.** This holds by construction: one frame per live
  word, chosen from the latest-writer map the runner already keeps.
* **(E3) Gate.** The model's argmax at each replayed position equals the replayed token (the v2
  `replay_inconsistent` check), and every later token matches the reference.

**Cost (measured inputs, derived total).**

* About 35 tokens per live non-zero word (70 without E1) per re-origin, plus 8 per resident instruction.
* Doom's live set, measured on the reference at step 800,000 (just past the first WAD open at step 728,686): 143,038 bytes written, of which 78,068 non-zero, in 29,222 non-zero words. One re-origin then costs ~1.02M tokens (29,222 × 35; ~2.05M without E1) plus ≤ 524k for the resident code, against ~16M positions per epoch: about 10–16% overhead (*derived*).
* The total is derived, not measured. No weight change is needed.
* Not built: the dependency audit (E1) and the re-origin driver. Both are bounded work. The driver is the
  existing `autonomous_longrun.select_frames` with a selection rule of "latest writer of every live word".

### 12.5 Gates: long input, tool mode, code paging (every token vs the reference; eviction + speculation; no re-prefill)

| gate | build | result |
|---|---|---|
| **long input** (`run_v5_long_input`): a straight-line reader LIs every word of a 1,020-byte delivery (the LI frames' AX tokens are the bytes), reads the flag row, issues a READ request; 100 deliveries | v5i | **exact: 102,000 input bytes, 100 deliveries, 99 requests answered mid-run, 3,608,501 tokens / 103,100 steps**, exit = the 32-bit word sum; input rows always at positions 8,313–9,333 while frames reach 3,617,872; max 5,400 cached rows. Resumed once from its checkpoint (a runner speed fix, below); 1,118 tok/s on GPU 0 after the fix. `~/c4_runs/v5c_input/gates/long_input_100.json` |
| asm I/O battery, relative deliveries | v5i | 5/5 exact (the asm `request` program now reads its delivery at row 0, as the relative reference does) |
| tool mode, relative deliveries: tool_hello, tool_missing, tool_cat_file (22 tool calls), tool_stdin (+ asm flag_read) | **v5i-tool** `ea314623` | **5/5 exact**; tool-call logs equal the reference's; stdout == reference == gcc. `gates/v5itool_rel_tool.json` |
| code paging smoke (`run_v5_gate --page 8`): base:func, loop_sum:3 with only page 0 in the prompt, pages loaded on demand, frames from position ~525k | v5i | 2/2 exact (4 page loads) |
| Doom (§12.6) | v5i-tool | first run diverged at the first slot replacement — a paging-host bug, fixed |

**Code paging on v5** (`BoundedVM.paging`). The fetch CAM is keyed by the low 16 index bits, so a program
larger than 65,536 instructions is paged.
* Slot j (= index & 0xFFFF) always sits at positions 33 + 8j…, the place `build_prompt` gives instruction j.
  The code region therefore spans positions 33…524,320, the input window comes after it, and frames start
  behind both.
* At every frame END the host checks the slot of the next PC. If another instruction occupies it, the host
  forwards that page's 8-token entries, verbatim, at their natural slots. The replaced entry rows leave L2
  before the forward.
* The host decodes PC tokens and selects pages; it computes no value.
* Bug found and fixed: the tail rule is positional, and a new page reuses its predecessor's positions. So
  without the pre-eviction the old entry stayed cached as "recent", and the slot had two entries. Doom run 1
  diverged at exactly the first slot replacement (frame 19,844, a JSR whose imm came from the doubled slot).

**Runner speed fix.** `row_pos` was a Python list, converted with `np.asarray` in every eviction and every
multi-token forward. That made the runner quadratic in run length. It is now a growable int64 array.
Long-input throughput went from ~140 to ~1,100 tok/s on GPU 0; Doom on CPU runs at ~330 tok/s.

### 12.6 Doom boot on v5 (tool mode, code paging, relative deliveries)

**Setup** (`c4_min/run_v5_doom.py`).
* **Program.** The 0.5B Doom image (`doom_image_05b`: translated Doom + start stub + initial-memory section,
  880,217 instructions).
* **Syscalls.** Its 86 syscall sites are linked to 13 appended stubs. Each stub issues one tool request:
  carrier op OPEN, imm = kind << 8 | argc. It reads the result word (and, for READ and FSTAT, the data)
  back from the delivery.
  * READ is chunked by ≤ 1,016 bytes per delivery. It loops while it gets full chunks, and copies words,
    then bytes.
  * The host (`DoomHost`) is DoomIO's service set: open/read/close/lseek/fstat/printf/putchar/getchar,
    with DoomIO's printf formatter copied verbatim. It reads arguments from the memory the model's own
    tokens wrote.
  * The reference is `io05b_oracle` in tool mode with relative deliveries and its own DoomHost.
* **DIV/MOD.** The reference uses Doom's semantics (unsigned c4vm32 DIV/MOD); the v5i-tool weights are
  signed. They agree whenever both operands are < 2^31, and a mismatch would show up as a divergence.
* **Run.** Every emitted token is compared with the reference. Speculation is on (draft = the reference
  stream). The run stops at the first divergence and checkpoints every 20 minutes.

**Reference facts (measured, `--ref-only`).**
* The first syscall is at step 728,686: the OPEN of `./doom1.wad`, after probes of six other WAD names.
* Stdout so far: "DOOM Shareware Startup v1.10 / V_Init: allocate screens."
* By step 800,000 there are 10 tool calls; the live set is 29,222 non-zero words.
* So the first WAD read lies at ~25.5M positions. That is past 2^24, and the no-rebase run is capped at
  ~463k steps.

**Rebasing (opt-in, labelled).** "rebase: host re-rotates cached keys; pending owner ruling".
`--rebase-above 16,000,000 --rebase-to 600,000`. Pages and deliveries are placed at the current origin. The
no-rebase control is the same run up to its first rebase: until then the computation is identical.

**Runs.** Each failure below was a host bug found by the per-token comparison and then fixed.

| run | result |
|---|---|
| 1 | diverged at frame 19,844 (first replacement of a code slot). The page was loaded at frame END, and the tail rule kept the replaced entry, so the slot had two entries |
| 2 | (pre-evicting replaced entries) same frame 19,844. The fetch of code[PC(f)] happens inside frame f, right after its PC bytes, so the page must be loaded at offset 4, not at frame END |
| 3 | (mid-frame loading) diverged at frame 17,701, offset 6. The eviction tail was measured from the last row, which was the page, so the page rows lingered in the FIXED groups. Fixed: the tail is measured from the newest generated row |
| 4 | (+ fix 4: the page of the next instruction is loaded at offset 4 of frame f, but frame f's later rows still fetch the CURRENT instruction; a page that aliases the current instruction's slot replaced it mid-frame. Found by the regression program `pagealias:6`, which diverged at token 711. Fix: a load never replaces the current instruction's slot. If consecutive instructions share one slot exactly, the runner fail-stops) resumed from its checkpoint with the fix |

**Final record of run 4. Stopped by owner decision, not a failure.**

The owner decided the 0.5B Doom boot is not needed, and the run was stopped on 2026-12-18 at 17:44. It
had not diverged. Measured at its last checkpoint (17:31; `~/c4_runs/v5c_input/doom/doom_v5_rebase.ck`
and `.log`, inspected with the runner's own classes):

| quantity | value |
|---|---|
| frames (VM steps) executed, every emitted token equal to the reference | **756,742 steps, 26,485,971 emitted tokens exact** (stop-on-first-divergence was on and never fired) |
| WAD open | reached: `open("./doom1.wad")` returned fd 3 at step **728,686**, as in the reference |
| tool calls | **10, all identical to the reference's** (six failed probes for other WAD names, the open of ./doom1.wad, a close, two printfs) |
| stdout | `DOOM Shareware Startup v1.10` / `V_Init: allocate screens.`, equal to the reference |
| rebasing | **1 rebase** (opt-in "host re-rotates cached keys; pending owner ruling"), base 15,400,035; final absolute positions ~27M, so the run crossed 2^24 only because of the rebase |
| code paging | 22,313 page loads; 880,415 linked instructions over the 65,536 fetch slots |
| state | ~142,000 live byte keys; ~274,000 cached rows at the end |
| rate | ≈ 320 generated tokens/s late in the run (cuda:0, speculation; 70,000 positions per ~220 s), ≈ 600 tok/s early on |

**Not reached:** the first READ of the WAD. The reference makes only these 10 calls through step 800,000, and the
step of its first READ was not determined before the stop. So nothing above shows WAD data flowing through the
model. The no-rebase control is the same run up to its first rebase at position 16.0M, about 442k steps: it was
exact and stops short of the WAD open by construction.

### 12.7 Regression gates for the paging / eviction fixes (runner code at this branch's head)

| gate | result |
|---|---|
| `05b-v5c-paging-regress` (`analysis/rebuild_05b_v5c/paging_regress.sh`): `pagealias:6`, `pagealias:3:128`, `pagealias:4:20000`, base:func, base:si_li, loop_sum:3 with `--page 32 --check-host-rows` | **PASS** 6/6 exact. The host-row monitor raises if a page or delivery row lingers outside its policy group, or if L2 caches a replaced entry row |
| `05b-v5c-tool-gate-r2`: tool set + asm in tool mode, relative deliveries | **PASS** 5/5 |

The regression programs pin the bugs as follows:
* `pagealias:R[:A]`: region A at instruction A (default 64) and region B at 65,600 share code slot 64, and
  the program bounces between them R times.
  * It fails on fix 4's bug (measured: token 711).
  * It exercises fixes 1 and 2 on every bounce.
* Fix 3 (eviction tail) is pinned by the monitor, not by a divergence.
* I did not re-introduce fixes 1–3 one by one to watch the gate fail.

| long input r2 (100 deliveries, final runner code, CPU 4 threads, one uninterrupted run) | **exact**: 102,000 bytes, 99 requests, 3,608,501 tokens, 884 tok/s. `gates/long_input_100_r2.json` |
| self-host one-liner, 2 stdin blocks, r2 (final runner code, CPU, one uninterrupted run) | **exact**: 935,796 tokens, 1 request, listing == host compiler (5 words, data equal), 592 tok/s. `gates/selfhost_l1_oneliner_2blocks_v5i_r2.json` |

