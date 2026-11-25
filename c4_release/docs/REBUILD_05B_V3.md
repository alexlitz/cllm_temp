# REBUILD_05B_V3 — llmvm-qwen2.5-0.5b, v3 candidate: memory-CAM age limit and prompt-reach limit removed

*[draft — AI-written, pending review]*

Branch `rebuild/05b-v3-memhead` (off `minflop-canonical` 78cc1448, which contains v2 8306321d and
the KV-eviction merge). One new build, **v3** = v2 + one construction change in the memory-read
head. Opt-in: `autonomous_qwen05b_divmod_endpark.build(version=3)` (default stays 2;
`LLMVM_05B_VERSION=3` switches the default for tools that call `build()` with no argument).

## Short answer

* **The age limit is gone, by construction and by proof.** v3 changes 16 weights of the L22
  memory-CAM head: the recency lane's quadrature, its gain and the sink level. All three are
  derived from G, θ₂₃ and the 32,767 horizon (§2). A live exact-match key now wins at **every age
  and every query position up to 32,767**. This is PROVEN exhaustively in both the real-arithmetic
  and the fp32 any-summation-order tiers (16 shards each). v2 stopped at age 11,956 / 11,121.
  Zero reads stay guaranteed through the per-frame END sink.
* **The six rec_fib programs that needed compaction run exact without it** on the CPU lean
  runner. 727/730/735/741/749 reach position 26,136; v2 was wrong at 16,086 and 15,596. GPU gate
  rows are in §5.
* **Latest-write-wins at small gaps.**
  * Proven for gaps ≥ 50 (real) and ≥ 7,000 (any order), the same as v2 once v2 is measured
    correctly.
  * A **proof-model impossibility** (§4): no recency construction on this head can certify
    gaps below 29 (real) or 3,277 (any order) together with full-horizon reads.
  * The 11-token gaps that occur therefore stay battery-only.
* **A soundness bug in the v2 latest-wins proof** was found and fixed. The suffix log-sum-exp
  underflowed, which made (b) vacuous past ~770 tokens. v2's robust "≥ 1,400" is really ≥ 7,000.
* **KV eviction** was re-proven on v3. Store keys are no longer age-droppable, which is the
  correctness change itself.
* **The I/O wrapper** builds and gates on v3.
* **Package**: swapped to v3 in the pkg-05b worktree (`release/llmvm-qwen05b` db038496). v2 stays recoverable (tag `llmvm-qwen05b-v2`, manifest + weights copies). Not uploaded.
* **Still open, not caused by v3:** the divide's L21 decoder bank is not exact under adversarial
  summation orders (proof/complete-all counterexample, localised in §5). Fixing it needs a
  divide redesign.

## 1. Weights

| | v2 (canonical) | v3 candidate |
|---|---|---|
| builder | `endpark.build()` | `endpark.build(version=3)` |
| state-dict sha256 | `8306321db10eae869dd5949cd1482ee8e5a7c337b8c014b584edd81c8bcec6e4` | **`e7aad23703918b036c9097ab8801593958a43eb4c1770527ce26703fcb373900`** (fix 1 + fix 2). Fix 1 alone: `664819cd…` (§3–§5 gates labelled 664819cd/8cbf4668) |
| non-zeros | 915,996 | 915,992: fix 1 changes 16 values (L22 q/k), fix 2 zeroes 4 (L0 q-heads 11–13, L1 q-head 9, lane 22) |
| channels, heads, FFN units, frame, vocab | — | unchanged |

**One label to note.** The first v3 build (commit d81407ce) wrote the k-55 row as −c × row 23. That
turned the row's zero entries into −0.0, so its state-dict hash, `8cbf4668…`, covered those signed
zeros. A sparse export keeps non-zeros only, so its arrays were the +0.0 model. Commit dbfaf2ca adds
`+ 0.0` and asserts there are no negative zeros. The state dict is now `664819cd…` and equals its
sparse export. Every runner (lean, package loop) and the memread dump load the sparse arrays. Those
arrays are **bit-identical** between the two labels; checked array by array, only the `meta` hash
string differs. Gate files written before the swap carry the label `8cbf4668`, those written after
it carry `664819cd`. They are the same weights.

Changed entries, all in L22 (query head 7 = the memory CAM, kv group 1):

| lane | v2 | v3 |
|---|---|---|
| q 22 (ONE), k 22 (BOS, G_MNPE, END) — sink level | √7.96·G = 6,206.96 | √σ·G = 6,194.80 |
| q 23 (ONE, LMQ), k 23 (ONE, BOS, G_MNPE, G_MEME, END) — recency | ±R, 2R with R = 800 | same pattern with R = 400.33 |
| k 55 (quadrature of 23) | −0.25 × k 23 | −c × k 23, c = 0.97545 |

`c4_min/autonomous_qwen05b_v3_fixes.py` asserts the v2 structure of exactly these entries before
patching, and that no other query head of the group reads lanes 22/23/54/55, so no other head's
output changes.

## 2. The construction (derived, nothing fitted)

On a load row the memory CAM's logits (before the 1/8 scale) are:

| key | score |
|---|---|
| exact hit, age a | 8 G² + R² r(a) |
| worst mismatch (one nibble off by one) | (7 + cos π/8) G² + R² r(a) |
| zero sink (END row of the previous frame, ≤ 24 tokens back) | σ G² cos(θ₂₂ s) + R² r(s) |

with r(d) = cos(θ₂₃ d) − c sin(θ₂₃ d) and G = 2,200.

**Why v2 fails past ~12k tokens.** v2 has R = 800, c = 1/4, σ = 7.96. Over 32,767 tokens r falls
from 1 to −0.275, a drop of 1.275 R² = 816,000 logits. The hit-over-sink margin is only
0.04 G² = 193,600 logits, so an exact hit older than ~12k tokens loses to the newest sink
(PROOF_05B_MEMORY_READ_PATH (a), KV_EVICTION_05B §5 bracket [11,956, 12,070], rec_fib).

**v3.** Everything follows from G, the fp32 θ₂₃ the model rotates with, and the horizon
H = max_position_embeddings − 1 = 32,767:

1. **c = cot(X/2), X = θ₂₃·H = 1.5956.** Then r(0) = 1 and r(H) = −1 exactly, and r is strictly
   decreasing on [0, H]. Its slope magnitude θ₂₃R²(sin x + c cos x) is smallest at both ends,
   where it equals cθ₂₃R². This is the most uniform recency one RoPE pair gives over the horizon:
   the latest-wins step per token is the same at age 1 and at age 32,767.
2. **2R² = κ·(1 − cos π/8)G², κ = 0.87.** The whole recency range is 87 % of the content gap
   between a hit and the worst mismatch (368,423 logits). R = 400.33, min slope 7.61 logits/token
   (v2: 7.79 at age 0).
3. **σ in the middle of what is left:** (8 − σ)G² − 2R² = (σ − 7 − cos π/8)G², σ = 7.92883. A hit
   of any age then beats the freshest sink, and the freshest sink beats every mismatch, by the same
   nominal 23,947 logits (2,993 nats). The remaining 13 % is the room the proof's slack needs
   (robust tier: ~20k logits per key, §3).

The v2 note "R_REC ≲ 430" (KV_EVICTION_05B §5) is the same idea with c = 1/4 and σ fixed; with
c = 1/4 the recency would have to shrink to R ≈ 390 and the per-token step to ~1.9 logits.
Choosing c = cot(X/2) and re-centring σ keeps the step at v2's level.

## 2b. Fix 2: the prompt-reach limit (fetch keys past prompt row ~12.1K)

The emulation branch found that an instruction whose prompt entry sits past ~12.1K tokens is
fetched wrong, even when the query is close (`probe_prompt_reach`: `JMP N+1; NOP×N; IMM; …`;
v2 and fix-1-only v3 are exact at N = 1,500, prompt 12,077, and wrong from N = 1,550, prompt
12,477).

**Root cause (localised from captures, `analysis/rebuild_05b_v3/reach_localize.py`).** It is not
recency. The entry's key row (offset 7) is built by fixed-distance relays: L1 `iop` (q-head 9)
copies the opcode from the OP token 4 back. At N = 1,550 that head attends to position 298 instead
of 12,412, with weight 1.0. Two things combine:

* The selector bank (RoPE pairs 0–3) aliases at relative offset 12,114: Σcos = 3.9577 of 4, a
  370-nat deficit. It aliases again at 28,727 (3.9513).
* Each relay also reads the class-gate lane 22. That K lane is shared by all seven q-heads of L1
  kv-group 1, so it is the sum of all their kflags: −154·ONE + 264·ISBYTE + 44·ISMARK. It favours
  bytes, so `iop` (which wants a marker) scores its true key −302 nats while a byte 12,118 back
  gets +186. The alias wins from prompt row 12,120.

The proof below found the same defect in L0 `min7` / `gidx5` / `gidx6`, which build G_INSTRE.
There the 28,727 alias wins from prompt row 28,734. The probe does not reach that far.

**Fix (`apply_prompt_relay_gate_fix`, 4 weights).** These four heads stop reading lane 22. Their
query entry on lane 22 is set to 0. The selector alone separates the true key from every other key
by its deficit: ≥ 370 nats at the aliases and ≥ 5,670 at near sidelobes. No other head changes.

**Proof (`analysis/rebuild_05b_v3/prove_prompt_relays.py`, EXH).**
* Coverage: all ten prompt relays (L0 min7/gidx5/gidx6 at every entry row; L1 idx0/idx1/iop/
  imm0..3 at every key row), every query position ≤ 32,767, and every visible key. Key vectors
  are evaluated for every token of each class: all 256 bytes, all 40 ops, MIN and BOS. They are
  exact because the relays' K and Q read only embedding channels that no L0 component writes
  (asserted).
* Result: the target beats every other key by ≥ 104.5 nats, so every other fp32 softmax weight is
  exactly 0 and the relay is exact.
* G_INSTRE = 1 on key rows is discharged: one unit, inputs exact, and ROLE = 0 on every
  prompt-prefix row is structural.

| | worst margin (robust tier) |
|---|---|
| min7 / gidx5 / gidx6 | 420.6 nats |
| idx0 / idx1 | 314.1 / 334.6 |
| iop | 198.0 |
| imm0..3 | 314.0–334.5 |

Negative control on the fix-1-only weights (664819cd): REFUTED. iop fails from 12,120 and
min7/gidx from 28,734 (`05b-prompt-relays-negctl-v3a`).

## 3. Proofs (queue, real built weights)

All on the v3 memread dump `~/c4_runs/v3_memhead/memread_weights_v3`, weights.npz sha256
`7eb2d7c4…`, sparse sha256 `cd76aeea…`. Job ids are in `~/c4_runs/proof_queue/done/`.

| job | verdict | what |
|---|---|---|
| `05b-memread-dump-provenance-v3` | PROVEN (84 s) | dump == a fresh `build(version=3)`, array for array |
| `05b-memread-parks-v3` | PROVEN | END-park lemma, 63 heads, END score ≥ 0.99999 of full at every position (unchanged from v2) |
| `05b-memread-memcam-real-{0..7}of8-v3` | PROVEN ×8 | real-arithmetic tier, pq ∈ [0, 32768) |
| `05b-memread-memcam-robust-{0..7}of8-v3` | PROVEN ×8 | fp32 tier valid for every summation order, pq ∈ [0, 32768) |
| `05b-memread-dupgap-bound-v3`, `-v2d` | PROVEN | §4 lower bound |
| `05b-memread-memcam-{real,robust}-{0..7}of8-v2fix` | PROVEN ×16 | v2 re-run with the fixed script (§4), for comparison |

**Re-proven on the final e7aad237 dump** (`~/c4_runs/v3_memhead/memread_weights_v3b`, weights.npz `231f0571…`), all PROVEN:
* `05b-memread-memcam-{real,robust}-{0..7}of8-v3b` (16), with identical frontiers to the table below;
* `05b-memread-dump-provenance-v3b`, `05b-memread-parks-v3b`, `05b-memread-dupgap-bound-v3b`;
* `ca-mem05b-latestwins-real-{0..7}of8-v3b`: correlated latest-wins ≥ 25 at every age (§4);
* `05b-prompt-relays-{robust,real}-v3b` (§2b);
* `kvevict05b-dominance-policy-tol-v3b` (§6);
* `io05b-p1-offset-bank-{neural,tool}-v3b-r2`, `io05b-p2-putc-route-neural-v3b`, `io05b-p3-token-decode-{neural,tool}-v3b-r2` (§7).

Merged frontiers (`merge_memcam.py`; shards contiguous over 0..32,767):

| quantity | v2 real | v2 robust | **v3 real** | **v3 robust** |
|---|---|---|---|---|
| (a) live hit wins at every age | age < 11,956 | age < 11,121 | **every age 1..pq, every pq ≤ 32,767** | **every age 1..pq, every pq ≤ 32,767** |
| smallest hit margin in the proven region | 1.8 nats (at the frontier) | 1.8 | **2,973 nats** | **605 nats** |
| (c) zero read: the nearest sink wins up to distance | 1,230 | 1,156 | 434 | 156 |
| (c) with the v2 END sink (≤ 24 tokens before every load row) | guaranteed | guaranteed | **guaranteed** | **guaranteed** |
| (b) latest-wins, smallest proven gap (list 1, 11, 15 … 50, 60, 70 … 3500, 7000) | 50 | 7,000 | **50** | **7,000** |
| phase-compensation residual max E | 3.0e-6 | 3.4e-4 | 3.0e-6 | 3.4e-4 |

* (a) is the target and holds in both tiers for every query position and every age. This is the
  first memory-read proof on the 0.5B with no age frontier.
* (c) The sink now sits lower (σ = 7.929 instead of 7.96), so the distance at which a lone sink
  still beats every mismatch shrinks from ~1.2k to 434 / 156 tokens. That bound is not used:
  v2's END sink is never more than 24 tokens before a load row (asserted in
  `prove_memcam.structure`, assumption END_SINK), and 24 < 156.
* (b) No worse than v2 once v2 is measured with the fixed script; see §4 for why small gaps cannot
  be certified.

Assumptions: unchanged from PROOF_05B_MEMORY_READ_PATH (E_RAW, FLAGS, RMSNorm identity, decode by
sign, END_SINK). The input envelope E_RAW = 2e-6 stays a battery-measured assumption.

## 4. Latest-wins at small gaps: what can and cannot be proven

**A bug in the v2 (b) proof.** `prove_memcam.py` computed the suffix log-sum-exp of older
duplicate scores as `log(cumsum(exp(hit_ub − max)))+max`, normalised by the GLOBAL max. Once the
older keys sit more than ~745 nats below the age-0 score (v2: older than ~770 tokens), `exp`
underflows to 0, the suffix becomes −inf, and the duplicate mass counts as **zero**. So (b) was
vacuous for every duplicate older than ~770 tokens. Commit 3483def1 replaces it with
`np.logaddexp.accumulate`. Effect on v2: the published "latest-wins gaps ≥ 1,400 (robust)" becomes
**≥ 7,000** (3,500 fails). The real-tier claim, gaps ≥ 70, holds (in fact ≥ 50). The `-v2fix` jobs
above are the corrected v2 record. PROOF_05B_MEMORY_READ_PATH and REBUILD_05B_V2 §4 should be
amended (proposed text in §9).

**Lower bound for any recency** (`analysis/rebuild_05b_v3/dupgap_bound.py`, jobs
`05b-memread-dupgap-bound-v3` / `-v2d`, PROVEN). In prove_memcam's model a hit and a one-nibble
mismatch are both store-class keys. Their non-content score is therefore the same function f(δ),
whatever weights the non-content lanes carry. Each key's content term is known only to within
±P, with P ≥ 2G²·min_p Esum(p). A certificate (W < 1/4) at query position 32,767 needs:

* (a) f(1) − f(a) < (1 − cos π/8)G² − 2P − 8 ln 4 for every age a;
* (b) f(a) − f(a + g) > 2P + 8 ln 4 for every age a.

Chaining (b) ⌊32,766/g⌋ times and closing with (a) gives the condition
⌊32,766/g⌋·(2P + 8 ln 4) + 2P + 8 ln 4 < (1 − cos π/8)G². G cancels. On the real E tables the
**smallest certifiable gap is 29 tokens (real tier) and 3,277 (robust tier), for any f**.

* The duplicate gaps that actually occur go down to 11 tokens: a MEM key at frame offset 33,
  then the next frame's SI early key at offset 9. **Latest-wins at gap 11 cannot be proven
  together with full-horizon live reads by any recency construction on this head, under this
  slack model.**
* In the real tier the slack P is dominated by the assumed raw-phasor envelope E_RAW
  (8 × 2e-6 per key).
* What would be needed:
  * a proven E_RAW below ~0.8e-6 (measured 1.13e-6, so even the measured value is not enough);
  * or a correlated-error proof showing that two keys with the same address carry the same raw
    phasor. That needs exact L5–L8 address-copy inputs, which is the unfinished `prove_heads.py`
    competitor analysis;
  * or a wider content code with a larger hit-vs-mismatch gap. That needs more residual channels,
    and 895 of 896 are used.
* v3 is at 50 against the bound of 29 in the real tier, and at ≤ 7,000 against 3,277 in the
  robust tier.
* **The bound is a statement about the independent-error model, and the correlated model gets
  below it.** `analysis/proof_05b_h1/prove_latest_wins.py` (proof/complete-all-mem05b) bounds the
  content *difference* of two same-address keys directly. Their ideal phasors are equal, so only
  the compensation residual difference |ĝ(p_D) − ĝ(p_T)| and 2·E_RAW enter.
  * On v3 (e7aad237), every query position and every target age up to 32,767, real tier: latest-wins
    is **proven for every duplicate gap ≥ 25** (`ca-mem05b-latestwins-real-{0..7}of8-v3b`, 8/8
    PROVEN, after the same suffix-LSE fix).
  * On v2 the same script proves ≥ 24, but only below the age-11,956 frontier
    (`ca-mem05b-latestwins-real-{0..3}of4-fix`; v2's figure is unchanged by the fix).
  * Grammar makes gaps 1–7 impossible (PROOF_COMPLETE_ALL), so **gaps 8–24, which include the
    11-token SI-after-MEM case, remain battery-only.** Under E_RAW = 2e-6 the correlated bound is
    limited by the 2·E_RAW term.
* Gaps of 11–49 tokens remain covered by batteries only, as in v1/v2: rec_fib, the 1,096 corpus,
  and the real-dupgap battery.

## 4b. v3 against v2-reach (the self-host branch's memory-reach weights)

`feat/05b-selfhost-paging` (merged into minflop-canonical, docs/SELFHOST_05B.md) independently
proposed **v2-reach** (`a822f1a4`). It scales the three memcam query entries on pair 23 by
0.4 (R_q·R_k = 0.4·R², c = 1/4 and σ = 7.96 unchanged). v3 touches the same lanes. Both use the
same prove_memcam, with the (b) fix, and the same gap list. v2-reach was re-proven as jobs
`05b-memread-memcam-{real,robust}-{0..7}of8-v2reachfix`.

| | v2 (8306321d) | v2-reach (a822f1a4) | **v3 (664819cd)** |
|---|---|---|---|
| live read proven, every pq ≤ 32,767, real tier | age < 11,956 | age < 26,123 | **every age** |
| same, fp32 any-order tier | age < 11,121 | age < 24,638 | **every age** |
| zero-on-miss with the ≤ 24-token END sink | ✅ | ✅ (sink frontier 1,065 / 976) | ✅ (434 / 156) |
| latest-wins, smallest proven gap, real | 50 | 140 | **50** |
| same, any-order | 7,000 (v2 doc said 1,400: underflow bug) | **none ≤ 7,000** (v2-reach doc said 3,500: same bug) | 7,000 |
| rec_fib six without compaction | 0/6 | not run | **6/6 (CPU)** |
| self-host one-liner (paging + compaction + spec, frames ≤ 22,000) | — | exact, 543,831 tokens | **exact, 543,831 tokens, bytecode == host, exit 42** |

**Read pattern of the self-host compiles.** With compaction the oldest live store frame is at most
one kept context back: max context 32,490, max 469 kept frames, about 16.5K tokens of frames for
the one-liner and 21.9K–22.6K for if/else and loop. v2-reach covers this with 24,638 of proven
reach, i.e. 2K of headroom. v3 covers any age the context can hold (32,767), so the compiles'
frame budgets could grow up to the window.

**Decision: v3 is the single candidate.** It is at least as good as v2-reach on every row and
strictly better on reach and real-tier latest-wins. v2-reach's idea (a smaller recency) is part
of v3, which additionally re-shapes the quadrature (c = cot(X/2)) and re-centres the sink. The
two cannot be combined further: both edit the same three lanes.

## 5. Gates (every emitted token compared with the reference VM; every emitted token compared with the reference VM)

### 5a. Final v3 candidate, e7aad237 (fix 1 + fix 2). Outputs: `~/c4_runs/v3_memhead/gates_v3b/`

| gate | CPU | GPU |
|---|---|---|
| **prompt-reach probe** `JMP N+1; NOP×N; IMM; PSH; IMM; HALT`, N = 1,500 … 4,000 (prompts 12,077 … 32,077) | **9/9 exact** (v2 and 664819cd fail from N = 1,550) | — |
| 1,096 corpus, prompt+trace ≤ 32,768, **no compaction** (lean) | **1,088/1,088** (8 shards) | **1,053/1,053** (≤ 9k tokens) + **35/35** (long, including the 6 rec_fib) = 1,088/1,088 |
| package literal loop (`run_ar`): pshgap 35/100/500, rec_fib 746/727/730/735/741/749 without compaction, loop_sum:37/38 and loop_mix:19 past 30K | — | **12/12 exact** (to position 32,094) |
| pshgap 35/100/500 and loop_sum:37/38, loop_mix:19 (lean) | **6/6 exact** | — |
| corpus88 (lean lanes) | — | **88/88** |
| 464 former step-2 DIV/MOD failures | **464/464** | **464/464** |
| fresh DIV/MOD battery, seed 20261125, 5,200 | **5,200/5,200** | **5,200/5,200** |
| package `test_smoke` + `test_slow` (staged v3 package) | **6 passed** (corpus sample deselected) | **7 passed** |
| self-host one-liner compile (paging + compaction + spec) | — | **exact, 543,831 tokens, bytecode == host, exit 42** |
| I/O wrapper on v3: `build_io('neural'/'tool')` | builds (all capacity asserts pass); asm battery **5/5 lean, 5/5 stock HF** | — |

Programs beyond 32,768 positions (8 of the 1,096, need compaction for the window, not the age):
not re-run on e7aad237. On v2, 6/8 were exact, and the long two were unfinished.

### 5b. Fix-1-only build 664819cd (labels 8cbf4668/664819cd), for the record

Weights label: runs before the −0.0 fix report `8cbf4668`; the sparse arrays are identical to
`664819cd` (§1). Outputs are in `~/c4_runs/v3_memhead/gates/`.

| gate | CPU | GPU |
|---|---|---|
| **the 6 age-limit programs, no compaction** (lean runner) | **6/6 exact**: 727, 730, 735, 741, 749 to position 26,136 (25,796 tokens each); 746 to 16,056 (15,716 tokens). v2 was wrong at 16,086 / 15,596 | see 5a (e7aad237: 6/6 literal loop + long lanes) |
| 464 former step-2 failures (`run_vm_divmod_battery`) | **464/464** | **464/464** |
| fresh DIV/MOD battery, seed 20261125, 5,200 | **5,200/5,200** | **5,200/5,200** |
| `pshgap` 35 / 100 / 500 | **exact / exact / exact** (lean) | exact / exact / exact (package literal loop) |
| > 30,000 tokens, no compaction: `loop_sum:37` (31,254), `loop_mix:19` (31,790), `loop_sum:38` (32,094) | **3/3 exact** (lean) | **3/3 exact** (package literal loop); also rec_fib 746/727/730 exact |
| corpus88 (lean lanes) | — | **88/88**, 130,218 tokens (CUDA graph) |
| 1,096 corpus, prompt+trace ≤ 32,768, no compaction | **1,088/1,088** (1,789,028 tokens; v2: 1,082/1,088) | **1,053/1,053** (≤ 9k-token programs); long lanes died in CUDA-graph capture under contention (re-run on e7aad237, 5a) |
| package `test_smoke` + `test_slow` (staged v3 package, literal loop) | **6 passed** (corpus sample deselected, as for v2) | superseded by 5a |
| A5 summation order (34-program divmod gate, teacher-forced; `05bstep-coo-locate-v3`) | **CSR 0, COO 0, reversed COO 0 of 6,089** | — |
| real-model dupgap battery (`05b-compaction-real-dupgap-v3`) | pass | — |
| KV eviction: rec_fib 727, drop mode, no compaction | exact (§6) | — |
| I/O wrapper on v3 | see §7 | — |

**Known open, unchanged from v2: adversarial summation order inside the divide.**
proof/complete-all found `mod_below` / `mod_high` emit a wrong token at trace position 111 when
every matrix is summed sequentially with the positive terms first, or the negative terms first
(`ca-cif-ordercex-divgate-{posfirst,negfirst}`, on v2).

* Localised with `analysis/rebuild_05b_v3/order_localize.py`: **L21.down_proj alone** reproduces
  it, on v2 and on v3. That matrix is decoder_big's `high` bank: floor(limb/256) via 255 paired-SiLU
  steps.
* Derived cause: every ON unit outputs a multiple of the gate's quarter-offset grid. Σ|unit
  outputs| per row reaches 6.7e7 grid units at limb 65,535, 3.98 × 2^24, so an adversarial
  partial sum leaves the fp32 grid. The big-divisor stage-1 borrow rows reach 3.75 × 2^24; that
  is CIF's L3 lane-141 value difference.
* CSR, COO, reversed-COO and the GPU orders pass (row above).
* A fix needs Σ|outputs| ≤ 2^24 grid on every divide down-projection row: split rows across ≥ 4
  channels, or a hierarchical nibble decode (+1 layer). That redesigns the divide's channel and
  layer plan, so it is not part of v3 (a separate candidate).
* Neither v3 fix touches the divide, and L21.down_proj alone reproduces the flip on v2 and v3 alike.

## 6. KV eviction on v3

**Final e7aad237:** `policy_tol_v3b.json` was regenerated from real forwards and proven in one chained job, `kvevict05b-dominance-policy-tol-v3b` (dominance check + runner-code check, PROVEN, 453 s). The tables below are from the fix-1 build 664819cd. Fix 2 changes only four prompt-relay queries.

The eviction policies are generated from real forwards and depend on the weights. They were
regenerated for v3 (`analysis/kv_evict_05b/results/policy_v3.json`, `policy_tol_v3.json`; queue
jobs `kvevict05b-v3-generate-policy-{exact,tol}`) and proven again:

| job | verdict |
|---|---|
| `kvevict05b-dominance-policy-exact-v3` | PROVEN (152 s) |
| `kvevict05b-dominance-policy-tol-v3` | PROVEN (147 s) |
| `kvevict05b-policy-code-exact-v3`, `-tol-v3` | PROVEN |
| `kvevict05b-compose-lean-v3` | PROVEN (weight-independent; re-run in this tree) |
| `kvevict05b-softmax-underflow-cpu` | not re-run: weight-independent (an fp32 exp/softmax fact) |

What changed in the tables (only L22 g1 = the memory CAM; every other group's table is the same
function of identical weights):

| L22 g1 class | v2 | v3 |
|---|---|---|
| store keys (rows 6–9, 30–33), TAIL rule | droppable from age **12,070** (the age limit, proven from above) | **never droppable by age within 32,767**: a live store key is never provably dead |
| store keys, PAIR rule (superseded by a newer same-address key) | gap ≥ 136 | gap ≥ 162 |
| sinks (rows 33/34) | 144 | 149 |
| plain rows | 70 | 70 |

So on v3 eviction can no longer drop old, un-superseded store keys. That is exactly the
correctness change: under v2 those entries had weight exactly 0 *because* the read was broken.
Measured (lean CPU, drop mode, `policy_tol_v3.json`, every token vs reference):

* `rec_fib` id 727 **without compaction**, 26,137 positions: exact, 0 monitor stops.
  * v2 could not run it this way: wrong at token 16,086.
  * End-of-run cache: 2.72 M floats with eviction against 13.36 M plain (4.9×). v2's long loops
    reached ~10× because their old store keys were provably dead.
* Mask mode + hidden-state bit check against plain decoding on `base:func`, `base:si_li` and
  `src:loop_sum:3`: 3/3 bit-identical and exact.

## 7. I/O wrapper

`feat/05b-io` hard-codes `EP.build(version=2)`. I checked it on a throwaway detached worktree
(`~/c4_wt/io-v3-check`): feat/05b-io merged with this branch, plus a two-line, local-only change
that takes the base version from `LLMVM_05B_VERSION` and writes the exports to
`~/c4_runs/v3_memhead/io05b`. Nothing was committed to feat/05b-io.

* `build_io('neural')` and `build_io('tool')` build on v3 with all of the wrapper's structure
  asserts passing. That includes the ADRB / G_MEME reader checks, which touch the memory CAM
  inputs.
* Gates (lean CPU, every token vs the I/O reference VM, stdout vs reference and gcc):
  asm I/O battery (neural build `c4bd9031…`, 935,907 non-zeros): **5/5 lean** and **5/5 on the
  stock-HF loop**; C `hello` (neural, 16,836 tokens, 1 compaction) **pass**; `tool_hello` (tool
  build `9869f5f6…`) **pass**, stdout equal to the reference and to gcc. `hello` and `tool_hello` ran
  on exports built before the −0.0 fix. The lean runner loads only non-zeros, so the arrays it ran
  are identical to the fixed ones.
* **On the final e7aad237** (this branch, `build_io` now builds on `EP.DEFAULT_VERSION`, exports in `~/c4_runs/v3_memhead/io05b_v3b`): both builds succeed, so the 4 channels and the L0–L3/L7/L23 FFN capacity are still free. The asm battery passes **5/5 lean and 5/5 stock HF**. P1–P3 are re-proven on the v3 exports: `io05b-p1-offset-bank-{neural,tool}-v3b-r2`, `io05b-p2-putc-route-neural-v3b`, `io05b-p3-token-decode-{neural,tool}-v3b-r2`, all PROVEN (`IO05B_BASE_NPZ`/`IO05B_BASE_SHA` select the v3 base).
* For the I/O branch (now applied on this branch; default unchanged = v2): replace `EP.build(version=2); assert vm.version == 2`
  with `EP.build(version=version)` (default `EP.DEFAULT_VERSION`). With the package on v3, input
  rows read more than 12k tokens after the prompt also stop hitting the age limit, since stdin
  rows are prompt-position store keys.

## 8. Package

All gates in §5a passed, so the package was swapped. This is the pkg-05b worktree, branch
`release/llmvm-qwen05b`, commit db038496, not pushed or uploaded.

* **v2 kept recoverable:**
  * local tag `llmvm-qwen05b-v2` on 906e88d1;
  * `build_manifest.v2.json`;
  * `weights/v2/llmvm_qwen05b.v2.sparse.npz` (loads with hash 8306321d);
  * `api.build(version=2)` rebuilds 8306321d byte for byte (checked).
* **v3:**
  * `autonomous_qwen05b_v3_fixes.py` re-vendored; `tools/vendor.py` gains the file and a rewrite
    that pins the package default to `DEFAULT_VERSION = 3`;
  * the sparse weights are e7aad237 and `api.build()` reproduces the hash;
  * the README card covers what changed, the measured results and the remaining limits.
* **Package tests on e7aad237:** smoke + slow 7 passed on GPU and 6 passed on CPU (staged copy);
  `test_smoke` 5 passed in pkg-05b after the swap.
* The research builder's default stays v2 (`build(version=3)` is opt-in). Proposed: flip
  `DEFAULT_VERSION` to 3 when this branch merges.

## 9. Proposed FEATURE_MATRIX / STATUS_MAP text (not applied)

FEATURE_MATRIX, 0.5B column (replaces the v2 "Remaining limit" sentence):

> v3 weights (sha256 e7aad237…, 915,992 non-zeros; v2 8306321d… kept recoverable). The memory CAM's recency lane is
> re-derived (docs/REBUILD_05B_V3.md). A stored value is now proven readable at **every age up to
> 32,767 tokens**, at every query position, in both the real and the fp32 any-order tier. The
> six deep-recursion corpus programs that needed compaction under v1/v2 (rec_fib 727/730/735/741/
> 746/749) run exact without it (CPU lean 6/6 and the package literal loop on GPU 6/6). Full 1,096 without compaction 1,088/1,088 on CPU and GPU. Instructions anywhere in a ≤ 32,767-token prompt are fetched correctly (prompt-entry relays proven exact; v2 failed from prompt 12,477). Latest-write-wins is proven for duplicate gaps ≥ 25 tokens
> (real tier, correlated bound) / ≥ 7,000 (any order). Gaps of 11–49 tokens remain battery-only, and a proof-model
> bound shows no recency construction on this head can certify them together with full-horizon
> reads.

STATUS_MAP, 0.5B section:

> | V3-1 | memcam (a) live hit, every age ≤ pq, every pq < 32,768 | PROVEN EXH `05b-memread-memcam-{real,robust}-{0..7}of8-v3` |
> | V3-2 | memcam (c) zero read with the END sink | PROVEN (same jobs; sink frontier 434 real / 156 robust ≥ 24) |
> | V3-3 | memcam (b) latest-wins | PROVEN gap ≥ 50 (real) / ≥ 7,000 (robust); 11–49 BATTERY; certifiable-gap lower bound 29 / 3,277 for any recency (`05b-memread-dupgap-bound-v3`) |
> | V3-4 | KV eviction on v3 | PROVEN `kvevict05b-*-v3`; store keys no longer age-droppable |
> | V3-5 | gates | see REBUILD_05B_V3 §5 |

Corrections to existing text (the suffix-LSE bug, §4):

* PROOF_05B_MEMORY_READ_PATH, results table, row "(b) gaps proven on the whole (a) region":
  robust "≥ 1,400" → "≥ 7,000 (corrected 2026-11-24: the original computation under-counted
  duplicates older than ~770 tokens; `-v2fix` jobs)".
* REBUILD_05B_V2 §4 memread bullet: "latest-wins proven for gaps ≥ 70 real / ≥ 1,400 robust" →
  "≥ 50 real / ≥ 7,000 robust (corrected; see REBUILD_05B_V3 §4)".

## 10. Files and rerun

* `c4_min/autonomous_qwen05b_v3_fixes.py`: `derive_memcam_v3` (the derivation in §2) and
  `apply_memcam_recency_v3` (asserts v2 structure, patches 16 entries, asserts no −0.0).
* `c4_min/autonomous_qwen05b_divmod_endpark.py`: `build(version=3)`; `LLMVM_05B_VERSION` default
  switch (research tree only).
* `analysis/rebuild_05b_v3/build_v3.py`: build + hash + sparse export.
* `analysis/rebuild_05b_v3/dupgap_bound.py`: §4 lower bound.
* `analysis/proof_05b_memread/prove_memcam.py`: (b) suffix-LSE fix.
* `analysis/proof_05b_memread/extract_weights.py`: honours `LLMVM_05B_VERSION`.
* `analysis/proof_05b_step/p05b_model.py`: `LLMVM_05B_PKG_DIR`.
* `analysis/kv_evict_05b/results/policy_v3.json`, `policy_tol_v3.json`.
* Outputs:
  * sparse weights: `~/c4_runs/v3_memhead/v3.sparse.npz` (664819cd);
  * memread dump: `~/c4_runs/v3_memhead/memread_weights_v3`;
  * proof outputs: `memread_out{,_v2fix}/`;
  * gates: `gates/` (status: `python3 ~/c4_runs/v3_memhead/status.py`);
  * eviction: `kvevict/`;
  * I/O: `io05b/`;
  * staged package: `pkg_stage/`.

Rerun (from `c4_release/`):
```
PYTHONPATH=. python analysis/rebuild_05b_v3/build_v3.py OUT.sparse.npz
LLMVM_05B_VERSION=3 PYTHONPATH=. python analysis/proof_05b_memread/extract_weights.py DUMP
python analysis/proof_05b_memread/prove_memcam.py --weights DUMP --tier real --pq 0:11585 --gaps 1,11,...,7000
python analysis/rebuild_05b_v3/dupgap_bound.py --weights DUMP
LLMVM_05B_NPZ=OUT.sparse.npz python -m c4_min.run_v2_program_gate --path lean --max-steps 20000 c1096:727
```
