# KV_EVICTION_05B — exact KV-cache eviction for llmvm-qwen2.5-0.5b

*[draft — AI-written, pending review]*

Branch `feat/05b-kv-eviction` (off `minflop-canonical` 5ddb8078, which contains the v2 merge
a07f1a1f). Weights: the v2 package, state-dict sha256 `8306321d…`. Nothing in the weights or the
package changes; eviction is an opt-in decode path.

## Short answer

* **What it is.** The host drops entries directly from the per-(layer, kv-group) KV caches. It does
  not re-prefill. Cached keys are already RoPE-rotated, so kept entries keep their positions, and
  each new token is still rotated at its true position. Which entries go is decided only from:
  * the model's own cached keys (their pre-RoPE class, and for the memory CAM the cached
    content lanes);
  * the position each key was written at;
  * proof tables computed offline from the real weights.

  The host computes no value that enters the model.
* **What is proven.** Every entry the policy drops has fp32 softmax weight **exactly +0.0** for every
  later query of every head that reads its group. So masking it changes no bit of any head
  output. Dropping it physically changes only the length of the reduction. Queue jobs:
  `kvevict05b-softmax-underflow-cpu`, `kvevict05b-dominance-policy(-tol)`,
  `kvevict05b-policy-code`, `kvevict05b-compose-lean` (§4).
* **What it buys.** About half of the per-token cache, and none of the asymptotics: the cache
  still grows linearly. Five kv groups can never be shown droppable (§3).
  * L0 g0 holds the uniform head that counts positions for the phase compensation. Dropping
    anything there changes 1/N.
  * Four selector groups have RoPE aliases: a far row comes back within 104 nats of the
    target at a handful of distances, e.g. 12,114 and 28,727 tokens.
* **What it cannot do (and why).**
  * Eviction preserves positions, so it cannot run past 32,768 positions. That needs compaction,
    and the two compose (§6).
  * It cannot fix the >12k-token live-read limit (rec_fib, §5). The competitor that wins there
    is the newest END zero sink, which is itself the dominator of everything else and is never
    dropped. An output-preserving eviction is, by its proof, bit-identical to plain decoding,
    so it cannot change a failing token.
  * As a by-product, the tail rule proves the limit **from above**: on these weights, every
    store key older than **12,070** tokens has weight exactly 0 for every query. Together with
    PROOF_05B_MEMORY_READ_PATH's guaranteed hits below age 11,956, the age frontier is
    bracketed to [11,956, 12,070].

## 1. The criterion

Fix a kv group (L, g) and an entry e at position p_e. Let q be any later query of any head of that
group whose o_proj block is non-zero. If some entry d that is **present** when q is evaluated
satisfies

    s_fp32(q, d) - s_fp32(q, e) >= 104.5 nats                                  (D)

then the softmax row max m is at least s(q, d), so the kernel's argument s(q, e) - m is at most
-104.5. `softmax_underflow.py` checks every float32 x ≤ -104 down to -FLT_MAX (1,018,953,729
values): torch.softmax (rows of 2 and 37, along both dims) and exp give exactly +0.0. A zero
weight multiplies its value row into +0 and adds +0 to the denominator. So:

* **mask mode** (`-inf` in place of the entry) gives bit-identical head outputs, hence bit-identical
  hidden states and tokens, given the same kernel and shapes;
* **drop mode** (the entry removed) changes only the reduction length, i.e. the summation order
  of the remaining non-zero terms (A5: these weights pass CSR/COO/reversed orders 0/6,089; that is a
  battery, not a proof).

Two dominators are used:

* **TAIL.** The query's own tail is never dropped. The tail is the current frame up to the query
  plus the whole previous frame, so δ ≤ 69. Entries younger than A_MIN = 70 are never dropped.
  The bound is a lower bound on the best tail entry: for each tail distance, the minimum over
  the key classes that can sit at that frame offset; then the maximum over distances.
  * A dropped generated row is ≥ 70 tokens old. So any query that can see it sits in the third
    generated frame or later, and its previous frame is a generated frame, never the seed.
  * For the two fetch heads (L2 h0, h7) the best entry is the matching instruction key in the
    prompt. The prompt is never dropped. The bound used there is the monitored hypothesis H_P
    (§2): best prompt score ≥ 1,000 nats. Measured: 4,110 and 8,220 on every generated row.
* **PAIR** (memory CAM, L22 g1 only). An older entry is dominated by the newest entry of the same
  class and the same content bucket, i.e. the same address decoded from its own cached content
  lanes, if it is G tokens newer and margin[G] − charge ≥ 104.5.
  * margin[G] is the proven minimum, over every query class and every distance, of
    s_new − s_old − slack. Query classes and distances where the old entry is already
    tail-dominated are excluded.
  * charge bounds the query's content term on the two keys' measured content difference.

**Composition (Lean).** A pair dominator may itself be dropped later. `evict_compose.lean` proves,
by strong induction over positions, that every dropped entry is then still beaten by T by a
*present* entry. The proof needs two facts: each drop was justified by a present tail entry or a
strictly newer entry, and positions are bounded.

**Scores and slack.** A score is evaluated in float64 as a function of δ = p_q − p_k, with the
runner's exact float32 inverse frequencies. To it is added an fp32 slack valid for **any**
summation order of the cached-lane dot product. Per RoPE pair p it is
`(4·e_tab(p) + 12u + γ_n)·|q_p||k_p|`, plus the admitted class-match deviation (§2).
e_tab(p) is the larger of two values: the measured CPU table error over all 32,768 positions,
and an analytic, device-independent bound (half an ulp of the argument plus 4 ulp of cos/sin).
Content lanes enter through rotation-invariant bounds |q_p||k_p|.

## 2. Classes, hypotheses and the runtime monitors

From real forwards (14 programs: the 11-program battery, `loop_sum:3`, `loop_mix:2`, `pshgap3`)
the generated-row keys and queries take only a few float32 vectors per frame offset, except in the
CAM content lanes. FIXED kv groups have 1–12 key classes and 1–35 query classes per head. Two
examples:

* L1 g0: 12 key classes, one per register byte position.
* L22 g1 (memory CAM): three non-content key classes — plain rows, sinks (rows 33/34) and store
  keys (rows 6–9 and 30–33). The content lanes carry the address.

The proof is a statement over these tables. The tables are the hypothesis, and they are checked
on every run:

| hypothesis | checked where | on violation |
|---|---|---|
| H_K every generated row's pre-RoPE key (non-content lanes) equals a table class allowed at its frame offset; content-lane pair norms ≤ the stored bound | at insertion (lean: `EvictVM.forward`; package: `EvictingCache.update` via a k_proj hook) | fail-stop (`EvictionMonitorError`) |
| H_Q every query of every output head of an evicting group equals a table class allowed at its frame offset; content norms ≤ bound | every decode forward | fail-stop |
| H_P a fetch head's best prompt score ≥ 1,000 nats (fp32, as computed) | every decode forward | fail-stop |

* `policy.json` matches classes **bit-exactly**, with ε = 0. This is the lean CPU runner, whose
  classes are reproducible to the bit (within-class spread measured 0).
* `policy_tol.json` admits a per-lane deviation of 1e-6·|class| + 1e-4 on both sides. The
  deviation is charged in the slack. This is for other kernels and devices. The package's dense
  GPU loop differs from the CPU tables in the last bits: L1 h2's queries miss the exact table.
* Content-norm bounds are the observed maximum × (1 + 2⁻¹⁶) + 1e-6, used identically by the
  analysis and by the monitor.

So no emitted token ever comes from a context the proof does not cover. A run either completes
under the hypotheses or stops; no gate run has stopped (§7).

## 3. What the proof allows, per kv group

Dims are the cached floats per entry (K + V lanes the runner keeps). Ages are for an entry written
early in a run; an entry written at position p_k only has to clear the bad distances ≤ 32,767 − p_k,
so late entries clear sooner. Policy sha256 and the per-class bad-distance lists are in
`analysis/kv_evict_05b/results/policy.json`.

| kv group | output heads | floats / entry | markers (rows 0,5,…,25) | byte rows | END (row 34) | kind |
|---|---|---|---|---|---|---|
| L0 g0 | 0–4 (h4 = uniform 1/N) | 25 | never | never | never | position count |
| L0 g1 | 7–13 | 29 | 28,736 | 28,736 | 28,736 | selector aliases (8–12 bad distances) |
| L1 g0 | 0–5 | 28 | 70 | 70 | 70 | FIXED |
| L1 g1 | 7–13 | 61 | 70 | 70 | 6,217 | FIXED + park |
| L2 g0 | 0 (fetch op), 1,2,4–6 | 79 | 70 | 70 | 1,604 | fetch (H_P) + FIXED |
| L2 g1 | 7 (fetch imm) | 50 | 70 | 70 | 70 | fetch (H_P) |
| L3 g0 | 0–6 | 21 | 28,762 | 28,762 | 28,762 | selector aliases (3–5 bad distances) |
| L3 g1, L4 g0/g1, L5 g0/g1 | all 7 each | 20 each | 70 | 70 | 1,355 | FIXED + park |
| L6 g0 | 4 | 20 | 28,737 | 12,124 | 28,737 | selector aliases |
| L6 g1 | 11 | 26 | 28,729 | 28,729 | 28,729 | selector aliases |
| L22 g1 | 7 (memory CAM) | 29 | 70 (plain rows 0–32) | store keys rows 6–9, 30–33: superseded ≥ 136 tokens (PAIR) or age 12,070 | sinks rows 33/34: 144 | CAM |
| L23 g0 | 0–3 | 43 | 12,118 | 12,118 | 12,118 | selector aliases |

Of the 511 cached floats per position, entries worth **347** (L1, L2, L3 g1–L5, L22 plain/sink rows) become droppable within ≤ 70 tokens (END rows within 1,355–6,217); **121** (L0 g0, L0 g1, L3 g0, L6) are effectively never droppable inside a 32,768-position run; **43** (L23 g0) after 12,118. So the cache still grows linearly, at roughly a quarter of the plain rate (121 of 511 floats per position) once a run is past ~12k positions; that rate is *derived* from the table, the measured curves are in §6.

Notes:
* **L0 g0 can never be evicted.** L0 h4 (Q = 0, V = BOS bit) computes 1/N by attending uniformly
  over all N cached entries. The phase compensation (L9 spline → L10 rotation → memory and fetch
  CAMs) is a function of N. Dropping any entry changes N. No exact eviction exists for this group
  as built.
* **Aliases.** Selectors on RoPE pairs 0–3 (G_SEL = 100) score Σ_j cos(θ_j(δ − d)), which returns
  to within 0.04–0.09 of its peak at δ − d = 12,114, 28,727, 10,072, 16,613 and 2,042. There a
  far row of the right class loses by only ~53–110 nats. Its weight is around e⁻⁵³ … e⁻¹¹⁰:
  negligible, but not zero, so the rows are kept. Groups affected: L0 g1, L3 g0, L6 g0/g1, L23 g0.
* **END rows** of park heads decay only through the slow pair-21/22 lanes. They become droppable
  at 1,355 (L3–L5), 1,604 (L2 g0) and 6,217 (L1 g1).
* **Memory CAM (L22 g1)**:
  * plain rows at 70;
  * sinks at 144, dominated by the newer END in the tail;
  * a store key superseded by a same-address key ≥ 136 tokens newer (PAIR);
  * any store key at age 12,070 (TAIL: from then on, the nearest END sink beats a full
    exact-address match by ≥ 104.5 nats for every query class).

## 4. Proof jobs (queue `~/c4_runs/proof_queue/done/<id>.json`)

PROOF_JOBS

What is **not** machine-checked:

* The class tables are complete only for the runs that were monitored. That gap is closed per run
  by the monitors, not by a proof over all programs.
* `capture.py` re-implements the stock forward chunked. It is the same function as
  `LeanVM.forward`, and the teacher-forced argmax equals the reference on all 14 programs.
* Drop mode's reordering of non-zero terms (A5 battery).

## 5. Zero sinks, END parks and the age frontier

* **Per-frame zero sinks (v2 fix 3).** They are the dominators. The END row of the previous frame is
  in every query's tail, at distance ≤ 35. It beats every plain memory-CAM row, and every store key
  older than 12,070 tokens, by ≥ 104.5 nats. Older sinks are dominated by newer ones after 144
  tokens, so only about 8 sinks stay cached.
* **END-park re-anchor.** Park heads read END/BOS through pairs 21/22. The newest END is the park
  target; older ENDs are dropped once the slow pair has separated them by 104.5 nats (1,355–6,217
  tokens, §3). BOS (position 0) is a prompt row and is never dropped.
* **The >12k live-read limit (rec_fib, ids 727/730/735/741/749 at token 16,086 and 746 at 15,596).**
  Eviction cannot fix it, for three reasons:
  * The failing read is a saved BP written 15,390 tokens earlier. It loses to the newest END
    sink, which scores like a fresh key. That sink is in the tail and is never dropped: it is the
    dominator that justifies everything else.
  * The proven policy only removes zero-weight entries, so mask mode is bit-identical to plain
    decoding, and a token that fails in plain decoding fails identically with eviction. Run:
    `rec_fib` id 746 in mask mode with the bit check, RECFIB_RESULT.
  * Positions are kept, so ages do not shrink. Shrinking them means re-indexing positions, i.e.
    compaction's re-prefill, or the host re-rotating cached keys (computing values: not allowed).

  What eviction contributes is the upper end of the frontier: by the TAIL rule, store keys are
  provably unreadable from age 12,070. A construction fix would have to reduce the recency span
  below the exact-match advantage. With 2·R_REC² < (1 − cos π/8)·G_MEM², i.e. R_REC ≲ 430 at
  G_MEM = 2,200, an exact match beats a fresh sink at every age. The price is longer gaps for
  latest-wins between duplicate keys: about 4× the 136-token PAIR gap. *Derived, not built or
  measured.*

## 6. Measurements

CPU, contended machine (load average 150–230 from other jobs during these runs); 1 Torch thread
per process; lean sparse runner. Every emitted token compared with the reference VM.

MEASUREMENTS

## 7. Gates and adversarial runs

GATES

## 8. Proposed shared-file text (not applied)

PROPOSED

## 9. Files and rerun

FILES
