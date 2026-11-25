# REBUILD_05B_V5_UNBOUNDED — llmvm-qwen2.5-0.5b v5 candidate: no position counter, bounded KV cache

*[draft — AI-written, pending review]*

Branch `rebuild/05b-v5-unbounded` (rebased on `minflop-canonical` c96acb6d = v4). Opt-in build:
`autonomous_qwen05b_divmod_endpark.build(version=5)` = v4 (v3 + v4b divide) + the v5 patches in
`c4_min/autonomous_qwen05b_v5_fixes.py`. The default build and the package are unchanged.

__STATUS__

## Short answer

* **Every position dependency in the 82-head census is removed or bounded by the stock fp32 RoPE
  itself.** v5 has no 1/N head, no spline, no recency lane and no RoPE-alias exposure. Each item is
  in §2.
* **The KV cache is bounded by the live state.** The host keeps, per (layer, kv group), only:
  * the tail (the current and previous frame);
  * the 32 anchor tokens, in the two readout groups;
  * the instruction-entry rows, in the two fetch groups;
  * the latest key of every written byte, in the memory CAM's group.

  Everything else is dropped after every frame. Cached rows: __CACHE__.
* **What replaces the counter.** A readout head reads cos/sin(θ·N) of its own row from RoPE. It
  attends to 32 constant anchor tokens placed after BOS in every prompt (§3). Two heads do this: L0
  for the fetch CAM, L9 for the memory CAM. Readout residual: __EREAD__.
* **Latest-write-wins has no recency term.** The memory CAM scores content and the zero sink only.
  Eviction keeps exactly one key per byte: the latest writer, from the emitted tokens and the
  program. Superseded keys go at the frame end, or right after the early-key rows of an SI/SC frame,
  because that frame's own STK rows read memory. Margins: __MEMCAM__.
* **What cannot be removed: the stock fp32 RoPE.** HF computes the angle as
  fl32(inv_freq · fl32(position)).
  * From 2^24 = 16,777,216 on, consecutive positions round to the same float. No weight can
    separate them.
  * Below that, the fast selector pairs lose up to ~1 rad of angle accuracy as N grows. Measured:
    exact through N = 14M, and 2 of 7 programs fail at N = 16M (§5).
  * **v5's position range is therefore [0, ~1.4·10^7].** The end of that range is set by fp32,
    not by the construction.
* **Gates.** Every emitted token was compared with the reference VM; eviction and speculation were
  on: __GATES__.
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
| `05b-v5c-readout-{fetch,memory}-{0..3}of4` | EXH | for every query position N in [33, 2^24) (4 shards), the readout's cos/sin residual against e^{i fl32(θ_n fl32(N))} (the angle RoPE actually applies) is ≤ 1e-3 in the robust tier (any fp32 summation order after RoPE: scores, max subtraction, exp, softmax sum, value sums, o_proj); every non-anchor row of age ≤ 900,000 scores ≤ −103.4 nats | __PROOF_READOUT__ |
| `05b-v5c-memcam` | analytic interval bound on the real weights | hit and zero sink win by ≥ 13,168 nats, at every N < 2^24, every key age and every cache of ≤ 2^40 rows satisfying the eviction invariant. Inputs: E_comp ≤ 1e-3 from the readout jobs; E_RAW ≤ 2e-6, an assumption carried over from v3 | __PROOF_MEMCAM__ |
| HF RoPE / position collision | code + arithmetic | fl32(2^24 + 1) = 2^24; any two positions in [2^24, 2^25) that differ by 1 share the same RoPE | trivially true (stated) |

**Not machine-checked:**

* the eviction invariant (≤ 1 key per byte, a sink within 68) as an algebraic property of the
  host code. It is derived from the emitted tokens and the program, the same bookkeeping as
  compaction's PROOF_05B_COMPACTION; the gates exercise it;
* FIXED-head margins at large N under fp32 rounding (measured: §5);
* the census assumptions S1/S3/E1 (unchanged from v1).

## 5. Gates (every emitted token vs the reference VM; eviction on)

Runner: `c4_min/unbounded_qwen05b.py`, the lean sparse arithmetic with per-group caches. A
speculation round never crosses an eviction point.

The HF literal loop is `c4_min/unbounded_hf.py`: stock `Qwen2ForCausalLM` plus transformers'
`DynamicCache`, with rows removed per layer and explicit `position_ids`. It feeds one token per
forward once rows are cached: HF builds one mask for all layers, so multi-token chunks would not be
causal in layers whose caches are shorter.

__GATES_TABLE__

**Jump emulation** (`--jump J`):

* The program part of the prompt stays at positions 0..P−37. The seed frame and everything after
  it start J positions later.
* Before the seed is prefilled, the prompt rows are evicted as they would be in a long run.
* This is the cache geometry of a run at absolute position ~J. It tests position dependence without
  running J tokens; it is not counted as a long run.

__JUMP_TABLE__

**RoPE selector aliases over [70, 2^24)**, measured with the bank's real frequencies:

* the four-pair bank Σ_j cos(θ_j δ) comes within 0.0032 of its peak at δ = 4,486,741, i.e. 32
  logits;
* also 0.0036 at 16,375,514 and 0.0036 at 6,019,392.

So in a cache that kept far rows, a far row of the target's class would come within ~4 nats of the
target. v5 keeps no such row (§2.1).

## 6. Cache size vs tokens

__CACHE_TABLE__

## 7. What remains, and why

* **Positions ≥ 2^24 are impossible on stock fp32 RoPE.** HF computes `position_ids.float()`, and
  consecutive positions above 2^24 are identical floats. Going further would need a different
  position datatype, which is an architecture change.
* **Positions between 14M and 2^24.** At 16M, 2/7 jump programs fail:
  * fp32 rounding of the fast selector pairs (up to ~0.5 rad per angle at 16M) lets an END/SEED
    park outscore a FIXED head's own target;
  * a selector re-derivation that relies on pair 0 (θ = 1, exact for N < 2^24) with slow pairs
    only for anti-aliasing could extend this toward 2^24. It is derived only, not built: it would
    re-wire every FIXED head.
* **Eviction is required, not optional.** Latest-wins and the readouts' suppression of old rows
  both assume it.
* **The HF literal loop** has no multi-token speculation here (see §5), so its long runs are slow.
* **Doom prefix: not run** (time).

## 8. Proposed FEATURE_MATRIX / STATUS_MAP text (not applied)

__PROPOSED__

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
