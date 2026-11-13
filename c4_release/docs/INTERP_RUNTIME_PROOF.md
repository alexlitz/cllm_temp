# INTERP_RUNTIME_PROOF — runtime-semantics equivalence for the neural-VM runtimes (W-C)

`analysis/interp_runtime/proof_runtime.py` (model-free: Z3 lemmas, exhaustive
enumerations, workload-draft audits) and `analysis/interp_runtime/proof_runtime_model.py`
(the same invariants verified on the REAL built runtimes + the constructed
witnesses); results in `analysis/interp_runtime/results/*.json`
(`proof_runtime.json` is the merge).  Coverage sheet: `docs/INTERP_PROOF_COVERAGE.md` §C.

**Subjects.**  Three runtime-SEMANTICS optimizations — distinct from the arithmetic
layer (`docs/INTERP_PROOF.md`) and from the optimizer-pass flag equivalences (W-B):

| § | optimization | code under proof |
|---|---|---|
| A | KV eviction / bounded-KV (the "quine gap" closure) | `c4_min/local_attention.py` (DROP-KV sliding window), `c4_min/nibble_pure_forward_cached.py::BlockKVCacheBatched` (split + content-bound global), `c4_min/nibble_evict_schedule.py` (supersession / exact last-read+1 liveness) |
| B | latest-wins store semantics (write-ordinal CAM) | `c4_min/qwen_full_vm.py::_bake_memory_cam / _bake_mem_ord_probes / _mem_ord_select_spec` + the overlay ordinal counter |
| C | fast-path / speculative decode faithfulness | `c4_min/pf_speculative.py::verify_blocks`, `c4_min/direct_cam_batched.py` (draft-trusted reads) |

**What "proof" means here** (the `INTERP_PROOF.md` standard): every claim is stated
as an explicit invariant with its parameter/dtype domain; integer/real lemmas are
Z3 validity-by-UNSAT; everything enumerable is exhausted (small KV traces through the
REAL schedule code, mechanism models vs a reference-dict oracle, an abstract verifier
over a tiny VM); the invariants are then re-measured on the real built runtimes
(CPU, fp32, lean — the streaming pure-forward VM, 264 blocks, 23 heads, HD=127;
the #923 lean fits-0.5B machine, head_dim 64 RoPE θ=1e6) on the actual workloads
(the 1199-step / 37,591-token PRTF quine; the fast-path battery).  Divergences are
reported verbatim with witnesses.  The 1096-layer VM is never loaded.

---

## A. KV eviction / bounded-KV

### A.0  The unit of "unobservable" — the dtype exactly-zero boundary (measured)

A dropped KV row is **bit-unobservable** iff its softmax1 weight is exactly `0.0`
in the compute dtype for every later query (then the attention output, the
residual, and every downstream bit are identical to the unbounded reference).  It
is **decode-unobservable** iff `weight × |ΔV| ≪` the nibble decode margin (0.5).
`softmax1` computes `exp(s − m) / (e^{−m} + Σ exp(s − m))` with `m = max(0, max s)`,
so the weight is exactly 0 iff `exp(−δ)` underflows, δ = deficit vs the max
(`a0.json`, torch CPU, denormals kept):

| dtype | `exp(x) == 0` for `x <` | softmax1 weight at δ = 30 / 60 / 90 / 120 | first δ with weight exactly 0 |
|---|---|---|---|
| fp32 | −103.972 | 9.36e−14 / 8.76e−27 / 8.19e−40 (subnormal) / **0.0** | **104** |
| fp64 | −745.133 | 9.36e−14 / 8.76e−27 / 8.19e−40 / 7.67e−53 | **746** |

The runtime constants the invariants are stated against (`blogspec_memory`,
`nibble_pure_forward`, `blogspec_vocab`): `EFF = 5e5`, `MEM_ALIBI_SLOPE = 1.0`,
`PEN_GATE = 1.6e9`, `INGEST_RECENCY = 6.0`, `INGEST_EFF = 4000`, `FRAME_LEN = 30`.

### A.1  The eviction-safety invariant (three dropped-row classes)

The bounded-KV runtime drops rows by exactly three mechanisms.  For each, the
invariant is: *every dropped row has softmax1 weight exactly 0 (fp32) at every
later query row of every head that could read it.*

| class | what is dropped | deficit of a dropped row at any later query | exactly 0? |
|---|---|---|---|
| **E1** local window (`install_local_attention(window=64, drop_local_kv=True)`) | LOCAL-head rows older than W=64 tokens | ≥ `INGEST_RECENCY·FRAME_LEN = 180` (one full frame) | fp32 **yes** (180 > 104); fp64 **no** (180 < 746) |
| **E2** content-bound global (`content_bound_global=True`, `_global_content_keep`) | non-store rows on the memory/stack/LEV heads | `PEN_GATE = 1.6e9` (the store-role gate `−p·ONE + p·IS_STORE` against the armed query `+p`) | **yes, any dtype** |
| **E3** liveness schedule (`C4_EVICT_SCHEDULE` supersession / `C4_EXACT_EVICT` last-read+1) | a store row superseded by a same-address store `k` frames later; a never-read row | `MEM_ALIBI_SLOPE·FRAME_LEN·k = 30k` (same-address rows have IDENTICAL keys — `W_k` reads only `ADDR_BIN/ONE/IS_STORE`, not the value) | fp32 **iff k ≥ 4**; fp64 iff k ≥ 25 |

**E1 proof.**  *Structure (from the baked weights, `bake_frame_ingest*`):* an ingest
head keys role-`h` frame bytes at `smag² · scale = INGEST_EFF = 4000` exactly, any
other role's byte at 0, every non-frame-byte row (incl. the query row itself) at
`−100·INGEST_EFF`; recency slope 6.0.  Every frame re-emits every role, so the
latest role-`h` byte is within the last 30 tokens (score `4000 − 6·d₀`, `d₀ ≤ 30`) and
is the max; the next-older same-role byte sits one frame further (deficit exactly
`6·30 = 180`), a different-role byte has deficit ≥ `4000 − 180`, a non-frame-byte row
≥ 4e5.  So every key outside the latest frame has deficit ≥ 180 > 104 → weight
exactly 0 in fp32, for any stream length.  *Measured on the real block 0 over the
WHOLE quine stream with an UNBOUNDED block-0 KV* (`a_model_block0_quine.json`:
37,591 rows, 1199 query rows × 20 live local heads, exact verifier input =
`model.embed + apply_overlay_window`): max weight on any key ≥ 30 tokens back
**= 0.0 exactly**; min deficit beyond one frame **= 180.0** (the analytic value);
max argmax distance **28** (< one frame); min winner weight **1.000000**;
windowed(W=64) vs full output L∞ **= 0.0**.  → PASS.  The DROP-KV window could be as
small as 30 and stay bit-exact; W=64 is 2× margin.

**E2 proof.**  A non-store row keys `−p` on the gate channel `cR = ADDR_BITS+1`
(`_bake_cam_head`); an armed load/pop/lev query keys `+p`; the product is
`−p²·hs = −PEN_GATE = −1.6e9`, the address channels can add at most
`32·EFF = 1.6e7`, so the deficit vs the (≥ 0) sink is ≥ 1.58e9 → exactly 0 in any
dtype.  Code frames and the BOS row are handled identically.  `_global_content_keep`
keeps a row iff its gate value `> −p/2` (p inferred as the span's max gate
magnitude; a span with no non-store row keeps everything — conservative).  *Measured
on every row projected by blocks 7 (mem-cam) and 11 (stack-pop-cam) in the bounded
runs* (gate audit in `a_model_verify.json`, P0 + M2: 211 + 183 rows): the gate channel
is exactly bimodal — store rows **0.0**, non-store rows **−146309.75** (= −p) — and
`keep ≠ IS_STORE` on **0** rows.  The threshold `−p/2` sits 73k away from either mode.

**E3 — the sharp finding.**  A superseded same-address row is **not** exactly inert
in general: its weight is `e^{−30k}` (k = frames to the superseding store); it is
exactly 0 in fp32 **iff k ≥ 4** (25 in fp64).  For k ∈ {1,2,3} the eviction IS
bit-observable: the unbounded reference computes `a_win·V_win + e^{−30k}·V_old` where
`a_win` rounds to exactly 1.0 (e^{−30} < 2⁻²⁴), so the output lane differs from the
bounded run by `e^{−30k}·V_old` **whenever the winner's nibble is 0 and the older
row's nibble is not** (otherwise the addend is below half an ulp of the winner
nibble and rounds away).  Bound: ≤ `15·e^{−30} = 1.4e−12 ≪ 0.5` → **decode-exact
always**.  Constructed witness `M2 = IMM 8; PSH; ADD; PSH; ADD; HALT` (PSH@A at
step 1, ADD pops A, PSH@A again at step 3 → gap 2 frames = 60 tokens; the pop at
step 4 reads A: older row weight `e^{−60} = 8.8e−27`, its nibble-0 (8) lands on the
winner's nibble-0 (16 → 0)), run on the real model, unbounded vs bounded (K=2,
exact-evict; `a_model_verify.json`): the unbounded stack-pop head's weights at the
step-4 query row are **`[(row 81, 8.7565e−27), (row 141, 1.0)]`** — the older row's
weight is `e^{−60}` to the digit of A0 — and the hidden state differs from the bounded
run by **7.005e−26 = 8·e^{−60}** at block 11, dim 1626 (the STACK0 nibble-0 lane),
propagating unchanged to the last block (7.005e−26); decode identical (final AX 32 on
both, `all_matched` both).  So E3 eviction is **bit-observable and decode-invisible**
exactly when k ≤ 3, as derived.  (P0, whose two stores hit distinct addresses: hidden
L∞ = 0.0 at blocks 7, 11 and the last block.)

*On the actual workloads* (draft-level audit, `a_drafts_*.json`, slope 1.0,
FRAME_LEN 30 → fp32 zero-gap 4 frames, fp64 25 frames):

| workload | steps | tokens | stores | reads | superseded rows | min gap (frames) | gaps < 4 (fp32 bit-visible) | gaps < 25 (fp64 bit-visible) | reads exposed to a bit-visible superseded row |
|---|---|---|---|---|---|---|---|---|---|
| quine_prtf (54 B self-output, draft output == source) | 1199 | 37,591 | 327 | 435 | 270 | 5 | **0** | 270 | 0 |
| loop_countdown_10 | 165 | 4,951 | 45 | 54 | 40 | 5 | 0 | 40 | 0 |
| nested_3x12 | 658 | 19,741 | 181 | 218 | 174 | 4 | 0 | 164 | 0 |
| malloc_16 | 402 | 12,061 | 122 | 139 | 101 | 4 | 0 | 100 | 0 |
| malloc_free_12 | 310 | 9,301 | 94 | 107 | 77 | 4 | 0 | 76 | 0 |

So on every shipped workload the bounded-KV runtime is **bit-exact in fp32** (the
compute dtype) — and would **not** be bit-exact in fp64 (every superseded row is
within 25 frames).  The compiled-code minimum gap is 4 (a `PSH; op; PSH`-shaped
re-store needs ≥ 4 steps on the stack and `LEA;PSH;IMM;SI` for a local); gap ≤ 3
needs a hand-written stack pattern like M2.

### A.2  The liveness-schedule invariant (exhaustive, through the REAL code)

`resolve_load_rows` must equal latest-wins dict semantics, and the exact schedule
must never drop a row before its last resolving read.  Invariant: *for every read
at frame r resolving to store row s, `evict_frame(s) ≥ r + 1`*; the verifier drops
rows with `evict_frame ≤ end` only after the span `[step, end)` is committed, so the
row is present at the read for every span size K.  Exhausted over small traces
(`a_sched.json`; op alphabet store(a,v)/load(a) over 3 addresses × 3 values incl. the
0 tombstone, lengths ≤ 5 = 271,452 traces; plus an SI-like store+read-same-frame
alphabet over 2 addresses, lengths ≤ 4 = 168,420; plus 20,000 random traces of
length 6–14):

| metric | result |
|---|---|
| traces / resolved reads | 459,872 / 937,988 |
| `resolve_load_rows` ≠ reference dict (value, store frame, address) | **0** |
| exact schedule `n_read_after_free ≠ 0` | **0** |
| exact schedule: read finds its row absent, for EVERY K ∈ 1..n | **0** |
| supersession-only schedule: same | **0** |
| any `evict_frame ≤ resolving read frame` | **0** |
| exact cache rows ≤ (#rows with a future read) + K + 1 | holds (slack ≤ 1) |

On the actual workloads (table above): `read_after_free = 0` for all five drafts;
the quine's exact-live store-row count peaks at **56** (57 distinct addresses: the
54 seed bytes + counter + stack slots) while the stream is 37,591 rows — store rows
are 0.87 % of the stream, which is the whole bounded-KV win (`max_cache 1199 → 67`
in the memory note = 54 seeds + a handful of live stack/counter rows + the K=16
span).

### A.3  Bounded vs UNBOUNDED on the real model (`a_model_verify.json`)

Bounded = `install_local_attention(window=64, drop_local_kv=True,
content_bound_global=True)` + `verify_blocks(evict=True, evict_schedule=True,
exact_evict=True)`; unbounded = plain `verify_blocks(evict=False)` with the global
forward.  Hidden rows captured at every query row (block output hook).

| program | steps | K | decode identical | max cache rows (unbounded → bounded) | hidden L∞ block 7 / 11 / last | witness class |
|---|---|---|---|---|---|---|
| P0 `IMM 200;PSH;IMM 66;SI;IMM 200;LI;HALT` | 7 | 8 | yes (66) | 204 → 2 | 0.0 / 0.0 / 0.0 | none (all gaps ≥ 4 or distinct addresses) → **bit-exact** |
| M2 `IMM 8;PSH;ADD;PSH;ADD;HALT` | 6 | 2 | yes (32) | 177 → 1 | 0.0 / **7.005e−26** / 7.005e−26 | E3 with k = 2 → bit-visible, decode-exact |

The bounded cache for the global heads holds only the live store rows (2 and 1); the
local heads hold ≤ W rows; `sched_read_after_free = 0` in both.

*Longer (compiled) battery programs — an out-of-scope divergence, reported
verbatim.*  `loop_countdown_10` (165 steps; `JSR 3; …; ENT 1; LEA −1; PSH; IMM 10;
SI; …`) fails the decode gate at **step 6** on this CPU fp32 build on EVERY path
alike — bounded exact-evict (K=16 and K=4), bounded content-path, and the UNBOUNDED
run on a 12-step prefix — with the identical first mismatch `got {pc 9, ax 239, sp
240, bp 244}` vs draft `ax 240`: the model's `LEA −1` from `BP = 244` yields 0xEF
instead of 0xF0 (a nibble borrow).  It occurs inside the first span before any
eviction round, bounded == unbounded byte-for-byte up to it, and the block-0 window
audit on the same stream is exact (max weight beyond one frame 0.0, deficit 180,
windowed-vs-full L∞ 0.0 over 165 queries) — so it is a model-vs-draft disagreement
on compiled `LEA` under CPU fp32 (the `test_exact_evict` gate for these programs is
GPU-validated), **not** a bounded-KV effect.  It bounds what this doc can claim for
compiled programs on CPU to the draft-level invariants (§A.1 table) plus the block-0
audit.

*Not completed here (G-A5).*  The bounded whole-model verifies of `malloc_16` (402
steps) and of the full 1199-step quine were started on CPU and stopped: a 480-row
span forward costs ~140 s in the bit-identical `dense_kernel` mode (the quine's 75
spans ≈ 3 h), and the fast `sparse_mm` mode grew to 13.8 GB RSS on the 160-step
prefix — both outside the memory/time discipline of this analysis.  The
`a-verify-long` / `a-quine-verify` parts remain in `proof_runtime_model.py` for a GPU
or a longer-budget run; the quine's bounded-KV bit-exactness rests on §A.1–A.2 (the
block-0 unbounded audit over all 37,591 rows, the E2 gate audit, and the E3 gap
analysis: min gap 5 frames ≥ 4) rather than on a completed CPU whole-model run.

### A verdict

**PROVEN with a precise domain.**  Eviction is unobservable (bit-exact vs the
unbounded reference) under the invariant *"every dropped row has softmax1 weight
exactly 0.0 in the compute dtype"*, which holds **unconditionally for E1 and E2**
(deficits 180 and 1.6e9 vs the fp32 boundary 104) and **for E3 iff the superseding
store is ≥ 4 frames later** (fp32; 25 in fp64).  On every shipped workload the
condition holds (min gap 4–5 frames) → the "0.33 GB byte-exact quine" claim is a
*bit-exact* claim in fp32, not merely a decode-exact one.  The liveness schedule is
exact (459,872 traces, 0 violations; 0 read-after-free on the workloads).

**Gaps (named).**
- **G-A1 (dtype).**  In fp64 (or any wider accumulation) E1 and E3 drops are NOT
  bit-exact (weights 1e−79 / 1e−13 survive); they stay decode-exact (≤ 1.4e−12 ≪ 0.5).
  "Byte-exact" for the bounded-KV runtime means fp32.
- **G-A2 (reference scale).**  The unbounded full-model reference costs 6.2 MB/token
  of KV (264 blocks × 23 heads × 127 × 2 × fp32) → infeasible beyond ~700 tokens on a
  6 GB budget; the bounded quine run is therefore compared to the interpreter draft
  (decode-level) plus the block-0 unbounded audit (bit-level, all 37.6k rows), not to
  an unbounded whole-model run.  Blocks 7/11 are covered by the gate audit (E2) and
  the E3 gap analysis, not by an unbounded run over the quine.
- **G-A3 (content-path identity).**  The identity "schedule survivor set == content-path
  (`evict_all_blocks_fused`) survivor set" is the `test_evict_schedule` /
  `test_exact_evict` gate; it is not re-proved here (this doc proves equivalence to
  the UNBOUNDED reference, which is what byte-exactness needs).
- **G-A5 (CPU whole-model runs on long programs).**  `malloc_16` and the full
  quine bounded verifies were not completed (cost / RSS, §A.3); `loop_countdown_10`
  diverges from the draft at step 6 on every path (a model `LEA` issue, §A.3).
- **G-A4 (the quine-bundle slope).**  `quine_bundle` / `test_quine_prtf` build with
  `MEM_ALIBI_SLOPE = 0.05` (a horizon fix from the `EFF=666` era).  At that slope a
  superseded row's weight is `e^{−1.5k}` = 0.22 at k=1, 5.5e−4 at the quine's k=5 →
  the UNBOUNDED reference blends (decode-exact only because 5.5e−4·15 < 0.5) and
  eviction is **load-bearing for bit-identity**, not unobservable.  Stated as a
  computed consequence of the invariant — that configuration was not run here.

---

## B. Latest-wins store semantics — the write-ordinal CAM

### B.1  Mechanism (what is proved about)

Each store row carries its per-address write ordinal `o = min(#prior same-address
stores, T)` as a T-lane thermometer (`MEM_ORD`, T = 6 at 8 keyed address bits); T+1
probe heads flag `MEM_FLAG_t = ∃ row (addr == A ∧ o == t)`; a 7-unit priority FFN
collapses them to `MEM_TSTAR = onehot(max t with FLAG_t)`; the memory-CAM head keys
`thermometer(o)` on lanes 20..15 with an ordinal-bias lane 14 (`±GT`, GT = 13), on top
of the address CAM (lanes 31..24, bias 23, G = 16) and the recency lane 3
(`MEM_RECENCY = 8`).  Score (per `1/√64`): exact address + exact class
`= (½G² + ½GT²)/8 = 26.56`; any 1-bit address mismatch `< 0`; same address, wrong
class `≤ 26.56 − 42.25·|o − t*|`.

### B.2  Z3 lemmas (validity by UNSAT, `b_z3.json`) — 17/17 PROVEN

| lemma | statement |
|---|---|
| B1 / B1' / B1'' | ordinal counter over 8 symbolic addresses: `i<j ∧ aᵢ=aⱼ → oᵢ<oⱼ`; consecutive same-address stores `oⱼ = oᵢ+1`; the latest store has the strictly maximal ordinal |
| B2 / B2' | thermometer agreement `Σ_b (2[o>b]−1)(2[t>b]−1) = T − 2|o−t|`; `= T ⟺ o = t` |
| B2'' / B2''' | cap: counts `c₁<c₂` with `c₁ ≥ T` share a code (saturation tie); below the cap codes are distinct |
| B3 … B3v | un-rotated score, ∀ recency phase `|r| ≤ 8`: exact row `> 0`; any address mismatch `< 0`; same address wrong class `< 0`; margin exact-vs-wrong-class `≥ 42.25·d − 16 ≥ 26.25`; `TSTAR = 0 → every store row < 0` (ZFOD); the address-CAM sign structure is unchanged by the ordinal sub-CAM |
| B4 / B4' | the select FFN yields exactly one `TSTAR` = the max flagged class (none if no flag); its silu-gate sign is robust to flag noise `ε < 1/(2(T+1)) = 0.0714` |
| B5 / B5' | `m ≤ T+1` stores → the class-`t*` row is exactly the latest; `m > T+1` → all rows `i ≥ T` tie (`m−T` rows) → recency tiebreak |

Note the honest margin: the design's "≥ 40 discipline" is the per-lane 42.25; the
recency lane (`8·8/8 = ±8` per row, position-dependent) can shave up to 16 → the
worst-case un-rotated margin is **26.25** (still decisive, `e^{−26}`).

### B.3  Enumeration (mechanism model vs reference dict, `b_enum.json`)

All store/load sequences over 2 addresses × 3 values, lengths ≤ 6 (299,592 traces,
438,690 reads) for T ∈ {1, 2, 6}: **0 wrong reads without a tie**; a class tie occurs
**iff** `#stores to the address > T+1` (0 violations; 33,156 / 5,994 / 0 ties for
T = 1 / 2 / 6); under the recency tiebreak the latest still wins.

### B.4  Real weights (#923 lean machine, `b_model.json`)

*Structure check:* the mem-CAM head-0 query / group-0 key use lanes
{3, 14..31} only; the upper rotary half (32..63) is all-zero → the rotated score is
exactly `Σ_l q_l k_l cos(ω_l Δ)` (no sin cross terms), so the position model below is
the real one.

*Exhaustive small uncompacted logs through the real forward:* all logs of length ≤ 3
over {9@3, 21@3, 42@3, 77@5, 22@7} × load ∈ {3, 5} — **310 cases, 0 wrong**, min
`p(latest duplicate) = 1.000000`, min margin latest-vs-superseded **42.82** (≈ 42.25 +
recency).  → PASS in the near regime.

*Class saturation (B5', predicted; W4 measured):*

| writes to one address | got (want 42) | softmax over the tied class-6 rows |
|---|---|---|
| 7 (= T+1) | **42** | [.., 0, 1.0] (no tie) |
| 8 | **41** | [.., 0.2465, 0.7535] — the pre-fix blend numbers |
| 9 | **25** | [.., 0.1225, 0.2163, 0.6613] |
| 11 | **25** | 5 tied rows, max 0.487 |

The regression test's "7 writes (1 past class cap)" case is exactly AT the cap, not
past it; **8 writes fail**.  The documented residual ("class saturation") is real and
is a wrong-value failure, not a tiebreak-to-the-latest.

### B.5  The position dependence the lemmas do NOT cover — RoPE (predicted, then measured)

The Z3 lemmas are about the un-rotated score.  In the lean machine every key lane
rotates by `ω_l·Δ` (Δ = query − store distance in rows): `ω₃₁ = 1.5e−6` (slowest
address bit) … `ω₂₄ = 3.2e−5`, address bias `ω₂₃ = 4.9e−5`, ordinal lanes
`ω₂₀..ω₁₅ = 1.8e−4 … 1.5e−3`, **ordinal-bias lane `ω₁₄ = 2.37e−3` rad/row**, recency
`ω₃ = 0.274`.  The ordinal sub-CAM's `−(T−½)GT² = −116`-logit bias therefore flips sign
at Δ ≈ 1325 rows and already differs by ~28 logits between two rows 300 apart —
while the margin it is supposed to protect is 42.25.  Two same-address rows at
different distances get *different* bias terms, so "position-independent" holds only
while both are within a few hundred rows of each other.  Model-free sweep
(`b_rope.json`, exact row at Δe = 30, competitor older by `gap`): margin ≤ 0 at gap
290–334 (per ordinal bit), < 20 at ~175; the plain exact-vs-1-bit-near-miss address
margin (also carrying the ordinal-bias lane on every store row) ≤ 0 at gap **429**;
the exact row itself ≤ 0 (sink) at Δ **2119**.

**Measured on the real weights** (uncompacted log = older row, `gap` padding stores
to other addresses, newer row, then one LI):

| W1 same address: 9@3 … gap … 42@3, load 3 | 0 | 100 | 200 | 300 | **350** | **400** | 500 | 1000 |
|---|---|---|---|---|---|---|---|---|
| got (want 42) | 42 | 42 | 42 | 42 | 42 | **9** | 9 | 9 |
| margin latest − older (logits) | +43.4 | +30.4 | +19.2 | +18.0 | +4.5 | **−13.2** | −30.7 | −211.7 |
| p(older row) | 0 | 0 | 0 | 0 | 0.0108 | 1.0 | 0.997 | 1.0 |

| W2 cross-address: 77@2 (1-bit near-miss of 3) … gap … 42@3, load 3 | ≤ 350 | 400 | **450** | 500 | 600 | 1000 |
|---|---|---|---|---|---|---|
| got (want 42) | 42 | 42 | **76** | 4 | 12 | 77 |
| argmax row | 42@3 | 42@3 (p .9998) | 77@2 (p .92) | 4@11 | 12@19 | 77@2 |

| W3 exact row alone: 42@3 … gap … load 3 | 0 | 500 | 1000 | 1500 | **1800** | 2000 | 2500 |
|---|---|---|---|---|---|---|---|
| got (want 42) | 42 | 42 | 42 | 42 | **102** | 148 | 0 (ZFOD) |
| exact-row score | +20.4 | +9.5 | +20.6 | +67.4 | +31.6 (beaten by a padding row) | −23.7 | −325.7 |

Prediction vs measurement: ordinal failure predicted at gap 290–334, measured
350–400; cross-address predicted 429, measured 400–450; exact-row sink predicted
2119, measured 1800–2000 (a padding row overtakes it first).  The witnesses are
exact-arithmetic consequences of lane 14's frequency, not noise.

### B verdict

**PROVEN in the un-rotated model and in the near regime; REFUTED as a
position-independent mechanism.**  Ordinal monotonicity, exact thermometer
comparison, the one-hot class select and latest-wins selection for `≤ T+1` writes are
machine-proved (17/17 UNSAT) and hold on the real weights for every small
uncompacted log (310/310, margin ≥ 42.8).  The claims "position-independent
(adjacent == far-apart)" and "compaction is NO LONGER load-bearing" hold only while
all same-address rows lie within ~350 rows of each other and every store row within
~1500 rows of the query: beyond that the ordinal-bias lane (RoPE lane 14) inverts
latest-wins (W1: value 9 returned for 42 at gap 400), lets a 1-bit near-miss address
win (W2: 76/77 for 42 at gap 450), and sinks the exact row (W3).  In the production
driver the compacted log holds ≤ 256 keyed addresses + 24 code rows + 6 → the stream
never leaves the safe domain — so **compaction (or an equivalent cap on the
uncompacted window) remains load-bearing for correctness**.

**Gaps (named).**
- **G-B1 (saturation).**  `> T+1 = 7` writes to one address inside the window →
  wrong value (41 / 25 for 42).  Compaction removes the duplicates; without it the
  mechanism is wrong, not merely tie-broken.
- **G-B2 (RoPE horizon).**  Latest-wins is position-dependent beyond ~350 rows
  (same-address gap) / ~450 rows (near-miss) / ~1500 rows (exact row) in the
  uncompacted stream; a fix is to move the ordinal-bias lane to a slow lane (≥ 23)
  or re-key it by `ONE`-free structure — an authoring change, out of scope here.
- **G-B3 (normalization).**  The Z3 lemmas use the raw bake gains; the RMSNorm
  compensator's effective gain ≈ 1 is a measured fact (margin 42.8 vs 42.25), not a
  lemma.

---

## C. Fast-path / speculative-decode faithfulness

### C.1  What the verifier checks, exactly

`verify_blocks` decodes the model's registers at every step-query row and accepts a
causal prefix while `(PC, AX & mask, SP, BP)` equal the draft's frame (halt rows: AX
only; file rows: never bad) — `pf_speculative.py:2583-2604` / `:2415-2420`.  Nothing
else is compared.  Two draft-authored inputs feed the model and are **never
compared** to the model's own computation:

1. **Store content.**  Every KV store row's `IS_STORE / ADDR_BIN / VAL_NIB` is written
   by the overlay from the draft's `store_log` (`pf_speculative.py:400-411`), on
   EVERY path (softmax, direct-CAM, faithful).  In the autoregressive reference
   driver the same row is formed from the model's decoded AX and the driver's own
   stack bookkeeping (`nibble_pure_forward_cached.py:1565-1578`); the verifier
   substitutes the draft for that bookkeeping and never recomputes it.
2. **Read resolution** (direct-CAM only).  With `C4_DIRECT_CAM_BATCHED` the memory /
   stack / LEV / code heads' output is the draft-resolved row (`resolve_load_rows`),
   the model's own query is discarded (`direct_cam_batched.py:372, 484`).
   `C4_DIRECT_CAM_VERIFY_ADDR` adds an O(1) sign-decode check of the model's queried
   address vs the draft's; `C4_FAITHFUL_ATTN_EVICT` turns direct-CAM off (real
   softmax over the evicted cache).

**The faithfulness condition.**  The fast path is byte-equivalent to the reference
decode on a draft `D` **iff** (i) `D.store_log` equals the store log the reference
driver would form from the verified register trace (`(stack-top address, AX)` at
each store step), and — on the direct-CAM path — (ii) `D`'s read resolution equals
latest-wins over `D.store_log` for the model's own queried address.  (ii) is a
proven identity for a perfect draft (§B's selection lemmas + §A's exactly-zero
weights), so for the perfect draft (the only one the runtime produces) all paths are
byte-equivalent.  The **residual class** = drafts violating (i) or (ii) while keeping
the register trace self-consistent.

### C.2  Abstract verifier, exhaustive (`c_enum.json`)

A tiny VM (`IMM v / ST a / LD a`, 2 addresses, 2 values), every program of length ≤ 5
with a load (7,966 programs); drafts = the clean trace, every single-register
corruption (38,418), every self-consistent wrong store VALUE / ADDRESS (11,744 each:
the store is wrong and every later frame follows from it), every self-consistent
wrong read RESOLUTION (value / address-swapped row; 14,930 each).  Four verifiers:
`softmax` (model resolves reads over the KV = draft `store_log`), `dcam` (reads =
draft's resolution), `dcam+addr` (+ model-query-address check), `store_check`
(softmax + recompute `(addr, val)` of each store from the verified registers — the
check the runtime does NOT have).  Accepted-WRONG counts:

| draft class | softmax | dcam | dcam+addr | store_check |
|---|---|---|---|---|
| clean (always accepted, 7,966) | 0 | 0 | 0 | 0 |
| register corruption | 0 | 0 | 0 | 0 |
| store VALUE self-consistent | **2,156** | 2,156 | 2,156 | 0 |
| store ADDRESS self-consistent | **1,192** | 1,192 | 1,192 | 0 |
| read-resolution VALUE self-consistent | 0 | **5,294** | **5,294** | 0 |
| read-resolution ADDRESS-swapped | 0 | **1,040** | 0 | 0 |

Theorems (all hold): `store_check` never accepts a wrong draft; the softmax path
accepts wrong drafts ONLY in the two store-content classes; direct-CAM adds the two
read-resolution classes; `VERIFY_ADDR` closes exactly the address-swapped resolution
class and not the value class; register corruption is always caught.

### C.3  Real model (streaming VM, `c_model.json`)

Program `IMM 200; PSH; IMM 66; SI; IMM 200; LI; HALT` (store_log `{2: (248,200), 4:
(200,66)}`, reads `{4: pop 248, 6: mem 200}`, true final AX 66).  Drafts are mutated
copies with the token stream regenerated from frames + store_log (the regeneration
reproduces the clean draft's tokens exactly).

| draft (what is corrupted; everything downstream consistent) | softmax | direct_cam | direct_cam + VERIFY_ADDR | FAITHFUL_ATTN_EVICT |
|---|---|---|---|---|
| clean | 7/7, 66 | 7/7, 66 | 7/7, 66 | 7/7, 66 |
| R1: register token (frame AX 66 → 67 at step 2) | caught @2 (`got ax 66 want 67`) | caught @2 | caught @2 | caught @2 |
| E_log: store VALUE in `store_log`/MEM token (66 → 99), LI frame 99 | **7/7 ACCEPTED, final 99 (wrong)** | **7/7, 99** | **7/7, 99** | **7/7, 99** |
| E_log: store ADDRESS (200 → 201), LI frame 0 (ZFOD) | **7/7 ACCEPTED, final 0 (wrong)** | **7/7, 0** | **7/7, 0** | **7/7, 0** |
| E_tbl: read RESOLUTION value (`store_log` intact = 66; table says 99; LI frame 99) — the audit's scenario E | caught @5 (`got ax 66 want 99`) | **7/7, 99** | **7/7, 99** | caught @5 (`got ax 66`) |
| E_tbl: read RESOLUTION address-swapped (table claims row @201 = 99; LI frame 99) | caught @5 | **7/7, 99** | caught @5, `kind=cam_addr` (`model 200 ≠ draft 201`) | caught @5 |

All six theorems of the abstract model hold on the real weights (`c_model.json`,
`theorems`): clean accepted everywhere; register corruption caught everywhere;
self-consistent store VALUE and store ADDRESS corruption accepted-WRONG on **every**
path (including `FAITHFUL_ATTN_EVICT`); a resolution-VALUE corruption accepted-wrong
on the two direct-CAM paths only (softmax / faithful reject at the LI step with the
model's own `ax 66`); a resolution-ADDRESS swap caught by `VERIFY_ADDR` (`cam_addr`
divergence, 0/7 accepted) but accepted by plain direct-CAM.

### C verdict

**CHARACTERIZED, with a residual class on every path.**  The fast path (any lever
set) is byte-equivalent to the reference decode exactly on drafts whose `store_log`
is the reference driver's `(stack-top address, AX)` at each store step and (direct-CAM
only) whose read resolution is latest-wins over that log for the model's queried
address — which the runtime's own perfect draft satisfies by construction, so the
shipped runs are faithful.  The documented caveat "memory reads are draft-trusted
(direct-CAM)" is correct but **incomplete**: store CONTENT is draft-authored on every
path, and a self-consistent wrong store value/address is accepted by the softmax path
and by `C4_FAITHFUL_ATTN_EVICT` too (constructed witnesses: final AX 99 and 0 for a
true 66; abstract model: 2,156 + 1,192 accepted-wrong drafts of 23,488).  Verification
is genuinely independent for the register transition and token ingest; it is NOT
independent for the draft's store rows on any path, nor for read resolution with
direct-CAM on.  `VERIFY_ADDR` closes exactly the address-swapped-resolution subclass;
`FAITHFUL_ATTN_EVICT` closes the resolution class; nothing shipped closes the store
class (an O(1) recompute of each store's `(addr, val)` from the verified registers
would — see G-C1).

**Gaps (named).**
- **G-C1 (store content, every path).**  The draft's `store_log` is the KV; a
  self-consistent wrong store value/address is accepted on the softmax and faithful
  paths too (abstract: 2,156 + 1,192 of 23,488; real model: 8/8 accepted-wrong runs across the
  four lever sets, final AX 99 / 0 for a true 66).
  The audit's statement that the softmax path "has no such gap" is true only for the
  read-resolution class.  Closing it is an O(1) recompute per store step (value = the
  verified AX at an SI/PSH/JSR/ENT row; address = the verified SP/BP-derived slot) —
  the `store_check` verifier above — not implemented here (analysis-only).
- **G-C2 (read value, direct-CAM).**  A self-consistent value swap at the correct
  address is accepted with `VERIFY_ADDR` on; only `FAITHFUL_ATTN_EVICT` (genuine
  softmax over the bounded cache, ~1.2–3.6× cost) closes it.
- **G-C3 (routing).**  Block routing (`draft.frames[s]["op"]` → DIV-free carry /
  divmod skip) is draft-trusted but a static superset of the live blocks; not modelled
  here (it cannot change an accepted value, only waste work — the audit's finding).
- **G-C4 (STACK0).**  The frame's `stk` (STACK0 mirror) is neither compared nor
  consumed by the transition; a draft can corrupt it freely — harmless by
  construction, noted for completeness.

---

## Reproduce

```bash
cd c4_release
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 PYTHONHASHSEED=0 PYTHONPATH=$PWD
python analysis/interp_runtime/proof_runtime.py --part all                 # ~2 min: a0 a-sched b-z3 b-enum b-rope c-enum
python analysis/interp_runtime/proof_runtime.py --part a-drafts-quine      # SP_INIT 0xF0 (quine)
python analysis/interp_runtime/proof_runtime.py --part a-drafts-battery    # SP_INIT 0xFC
python analysis/interp_runtime/proof_runtime_model.py --part b-model       # lean machine, ~2 min, 2.4 GB
python analysis/interp_runtime/proof_runtime_model.py --part a-block0-quine  # ~3 min, 2.1 GB
python analysis/interp_runtime/proof_runtime_model.py --part a-verify      # ~7 min, 4.5 GB
python analysis/interp_runtime/proof_runtime_model.py --part c-model       # ~25 min, 3.6 GB
python analysis/interp_runtime/proof_runtime.py --part merge
# NOT completed on CPU here (G-A5; ~140 s per 480-row span in dense_kernel; sparse_mm RSS 13.8 GB):
#   python analysis/interp_runtime/proof_runtime_model.py --part a-verify-long
#   python analysis/interp_runtime/proof_runtime_model.py --part a-quine-verify [--max-steps N]
```
