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
* **What it buys (measured).**
  * At ~31k positions without compaction: about 10× fewer cached floats (1.68 M against 15.97 M on
    `loop_sum:37`) and about 2× the tokens/s on a contended CPU.
  * Composed with compaction: 2.8× smaller peak cache.
  * Asymptotics unchanged: the cache still grows linearly, at roughly a quarter of the plain rate. Five
    kv groups can never be shown droppable inside a run (§3):
    * L0 g0 holds the uniform head that counts positions for the phase compensation; dropping
      anything there changes 1/N.
    * Four selector groups have RoPE aliases: a far row comes back to within 104 nats of the target at
      a few distances (e.g. 12,114 and 28,727 tokens).
* **Gates.**
  * Full 1,096 corpus without compaction: 1,082/1,088. The 6 others are the known age-limit programs,
    wrong at the same tokens as plain decoding.
  * Long runs to 31.8k positions: exact.
  * Package literal loop + `EvictingCache` on GPU: 3/3 exact, equal to plain.
  * Mask mode: bit-identical hidden states to plain.
  * Two mis-evicting mutants are caught (§7).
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

| job id | method | statement | verdict |
|---|---|---|---|
| `kvevict05b-softmax-underflow-cpu` | EXH | every float32 x ∈ [−FLT_MAX, −104] (1,018,953,729 values): torch.softmax (rows of 2/37, dim 0/1) and exp give exactly +0.0, CPU, torch 2.10 | PROVEN (1,046 s) |
| `kvevict05b-dominance-policy-exact` | EXH | `policy.json` (sha256 `03e58039…`) is implied by the real weights: class tables equal real forwards; every droppable (group, class, distance 0..32,767) is ≥ 104.5 nats below the tail bound for every query class of every output head (fetch heads: below the monitored prompt bound); pair margins ≤ recomputed | PROVEN (272 s) |
| `kvevict05b-dominance-policy-tol` | EXH | same for `policy_tol.json` (sha256 `0031f194…`, the runner default) with per-lane class deviation 1e-6·|v| + 1e-4 charged in the slack | PROVEN (209 s) |
| `kvevict05b-policy-code` / `-tol` | EXH | the runner's `GroupPolicy`/`group_drops`/`pair_drops` drop only at ages with no bad distance up to 32,767 − p_k (every group × class × position, 1,736,704 triples per policy); never drop prompt/unknown/young/dead entries; pair decision = margin rule at every gap | PROVEN (27 s) / PROVEN (16 s) |
| `kvevict05b-compose-lean` | LEAN (local core 4.36.0-rc2) | dropped entries justified by a present tail entry or a strictly newer entry are beaten by T ≥ 0 by a present entry (strong induction); axioms propext, Quot.sound | PROVEN (17 s) |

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
    `rec_fib` id 746 in mask mode with the bit check, **every hidden state of all 15,786 forwards bit-identical to plain decoding (0 bit differences), first wrong token 15,596 — the same token plain decoding gets wrong** (`~/c4_runs/kv_evict_05b/adv/recfib746_mask_bitcheck.json`, 164,800 entries masked).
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

Floats = cached K+V floats summed over all kv groups that have heads (511 per position when nothing is
dropped). "off" is the same runner with eviction disabled (= LeanVM decode).

**Cache size vs program length, no compaction (drop mode, default tolerant policy).** Timeline every
4,000 positions, `src:loop_sum:37` (prompt 349, 30,906 emitted tokens):

| position | 4,349 | 8,349 | 12,349 | 16,349 | 20,349 | 24,349 | 28,349 | end (31,255) |
|---|---|---|---|---|---|---|---|---|
| cached floats, eviction | 0.89 M | 1.55 M | 2.20 M | 2.58 M | 2.87 M | 2.84 M | 2.41 M | 1.68 M |
| cached floats, plain (511 × positions) | 2.22 M | 4.27 M | 6.31 M | 8.35 M | 10.40 M | 12.44 M | 14.49 M | 15.97 M |

`loop_mix:19` (31,791 positions) has the same shape: peak 2.99 M at ~20.6k positions, 1.64 M at the end,
against 16.25 M plain (9.9×). The curve rises linearly at roughly a quarter of the plain rate. It turns
down past ~20k positions because the alias groups' bad distances run out of lifetime: an entry written
at p_k only has to clear distances ≤ 32,767 − p_k. *That reason is derived from the policy tables; the
curve is measured.*

**Speed.** All runs are CPU, 1 thread, on a machine at load 150–230. These are wall-clock rates under
contention, so the ratios are indicative only.

| run | tokens | off (plain) | eviction (drop) | compaction only | eviction + compaction |
|---|---|---|---|---|---|
| `loop_sum:37`, 31,255 positions, no compaction | 30,906 | 12.1 tok/s, exact | **24.0 tok/s, exact** | — | — |
| `loop_mix:19`, 31,791 positions | 31,186 | 12.0 tok/s, exact | **24.8 tok/s, exact** | — | — |
| `loop_sum:38`, 32,095 positions | 31,746 | 11.8 tok/s, exact | (exact policy: fail-stop at 28,733, see §7) | — | — |
| rec_fib 727 (fails at 16,086 without compaction) | 25,796 | — | — | 22.8 tok/s, exact, 3 compactions, max cache 4.59 M floats | **24.9 tok/s, exact**, max cache **1.66 M** |
| rec_fib 738 (42,517 positions, beyond the window) | 42,176 | — | — | 24.8 tok/s, exact, 5 compactions, 4.59 M | **26.6 tok/s, exact**, **1.66 M** |

Summary:
* On its own, eviction roughly doubles throughput at ~30k positions. Attention there is most of the
  cost, and the evicting runner pays a Python monitor on every forward.
* Compaction alone is about as fast, because it keeps contexts ≤ 9k.
* The two compose: same tokens, 2.8× smaller peak cache, ~1.07× faster than compaction alone.
* The package's literal loop with an `EvictingCache` (GPU, dense stock forward) is exact and equal to
  plain `run_ar` on 3/3 programs. It is ~2.7× *slower*: the hooks copy every layer's keys and queries
  to the host for the monitors. Per-layer rows at the end of `loop_sum:3` (2,695 positions):
  * no-head layers 7–21 keep 66;
  * L1/L2/L4/L5/L22 keep 520–546;
  * L0/L3/L6/L23 keep everything.

## 7. Gates and adversarial runs

| gate | policy | result |
|---|---|---|
| full 1,096 corpus, every program with prompt + trace ≤ 32,768, lean runner, drop mode, every token vs reference | `policy.json` (exact classes) | **1,082/1,088 exact** (1,789,448 tokens; 0 monitor stops; cached floats at the end of each program 42.6 % of plain, summed). The 6 non-exact are exactly the documented age-limit programs at the same tokens as plain decoding (727/730/735/741/749 at 16,086; 746 at 15,596). The 8 programs beyond 32,768 positions need compaction (§6: 727, 738 exact with eviction + compaction; with eviction + compaction also the 6 age-limit programs 727/730/735/741/746/749 exact. Programs 728, 732, 734, 737, 743, 745 and 747, which have 68k–293k tokens, were not run with eviction: CPU time, machine at load ~200. Together, 1,089 of the 1,096 programs reproduced with eviction) |
| corpus88 (88 programs, 130,218 tokens), drop mode | `policy.json` sha `ebf027bc` (the first exact policy) | **88/88**, 0 monitor stops |
| `loop_sum:37`, `loop_mix:19` without compaction (31,255 / 31,791 positions) | `policy_tol.json` | **2/2 exact** |
| same + `loop_sum:38` | `policy.json` (exact) | **fail-stop** (monitor H_Q) at position 28,733/28,735, no wrong token emitted: past ~28,380 positions the L1 prompt-only heads' dead queries carry 1e-7 / 1e-24 residues that no capture contained. This is why the tolerant policy is the default |
| rec_fib 727, 738 with compaction | `policy_tol.json` | **2/2 exact** (above) |
| rec_fib 746, mask mode, hidden-state bit check vs plain | `policy.json` | bit-identical at all 15,786 forwards; wrong token 15,596, identical to plain (the age limit, §5) |
| mask mode + bit check, battery `loop_sum:3`, `func`, `si_li` | first exact policy | bit-identical, 3/3 exact |
| mask mode + bit check, corpus88 programs ≤ 3,000 tokens | `policy_tol.json` | **76/76 programs** (38,716 tokens): every hidden state bit-identical to plain, every token exact |
| package literal loop + `EvictingCache`, GPU 1 | `policy_tol.json` | **3/3 exact**, equal to plain `run_ar` (`func`, `si_li`, `loop_sum:3`) |

**Adversarial: a mis-evicting policy is caught.**

| mutant | what it does | caught by |
|---|---|---|
| `age70` | drops every generated row ≥ 70 tokens old in every evicting group (ignores the tables) | **bit check: 3/3 programs, first differing hidden state at forward 121** (the first eviction). Token gate: only 1/3 (`loop_sum:3`, wrong at token 511). `func` and `si_li` still emit the right tokens with wrong bits |
| `keys0` | drops memory-CAM store keys at age 70 | **token gate 2/2**: `loop_sum:3` wrong at 511, `loop_mix:2` at 671 |

So the token gate alone can miss a wrong eviction whose damage stays below the decode thresholds.
The bit check (mask mode against plain, same kernel) catches every mis-eviction that changes a weight.

## 8. Proposed shared-file text (not applied)

FEATURE_MATRIX, 0.5B column, new row "Acceleration: KV eviction" (and a clause in "Acceleration: long runs"):

> **Exact KV eviction (opt-in, 2026-11-24, `feat/05b-kv-eviction`).** The host drops cache entries in
> place, without re-prefill, using only the model's own cached keys and proof tables. Every dropped
> entry has fp32 softmax weight exactly 0 for every later query: dominance tables over all 32,768
> positions, an exhaustive fp32 underflow check, the runner's code, and a Lean composition lemma —
> all PROVEN on weights 8306321d. Mask mode is bit-identical to plain decoding.
> * Measured: about 10× fewer cached floats at 31k positions and ~2× tokens/s (contended CPU).
> * Gate: 1,096 corpus 1,082/1,088 without compaction (the 6 others are the known >12k age-limit programs, failing at the same tokens as plain).
> * Limits: the cache still grows linearly, at about a quarter of the plain rate. The position
>   counter (L0 g0) and four selector-alias groups can never be dropped.
> * It does not extend the 32,768-position window; it composes with compaction.
> * It cannot fix the >12k live-read limit. Instead it proves the limit from above: store keys
>   older than 12,070 tokens have weight exactly 0. `docs/KV_EVICTION_05B.md`

STATUS_MAP, 0.5B section, new rows:

> | KV-E1 | exact eviction, dominance tables (exact / tolerant) | PROVEN EXH `kvevict05b-dominance-policy-exact`, `-tol` |
> | KV-E2 | runner decision == rule; Lean composition; fp32 underflow | PROVEN `kvevict05b-policy-code(-tol)`, `kvevict05b-compose-lean`, `kvevict05b-softmax-underflow-cpu` |
> | KV-E3 | gates | 1,082/1,088 without compaction (the 6 others are the known >12k age-limit programs, failing at the same tokens as plain); long runs 2/2; HF loop 3/3; bit check (mask) 76/76 corpus88 programs ≤ 3k tokens + rec_fib 746 (15.8k forwards); mutants caught |
> | KV-E4 | age frontier bracketed | [11,956 (PROOF_05B_MEMORY_READ_PATH), 12,070 (this TAIL rule)] |

Package (proposed, not done): ship `c4_min/evict_hf.py` and `policy_tol.json` as an optional
`llmvm_qwen05b.evict` module, with `run(..., evict=True)`. Only after the monitor hooks are made
device-side, because today the hooks make the package loop ~2.7× slower.

## 9. Files and rerun

* `c4_min/evict_qwen05b.py` — `EvictVM` (modes off/mask/drop, monitors, `group_drops`, `pair_drops`),
  `EvictAsHF` (composition with `autonomous_longrun.run_longrun`).
* `c4_min/evict_hf.py` — `EvictingCache` and `run_ar_evict` for the package's literal loop.
* `c4_min/run_evict_gate.py` (lean gate: `--mode`, `--bitcheck`, `--mutant`, `--longrun`),
  `c4_min/run_evict_hf_gate.py` (package loop).
* `analysis/kv_evict_05b/`:
  * `capture.py`, `dominance.py`, `analyze.py` (tables, rules, `--check` proof mode);
  * `softmax_underflow.py`, `check_policy_code.py`, `evict_compose.lean` + `run_lean.sh`;
  * `results/policy.json` (exact, sha256 `03e58039…`), `results/policy_tol.json` (default, `0031f194…`).
* Gate outputs: `~/c4_runs/kv_evict_05b/`:
  * `c1096/`, `c1096_policy_ebf027bc/` (first exact policy, 455 exact before it was superseded);
  * `c88/`, `long/`, `longrun/`, `adv/`, `bitcheck/`, `hf_gpu1_3prog.json`.

Rerun (from `c4_release/`):
```
python3 analysis/kv_evict_05b/analyze.py --eps-rel 1e-6 --eps-abs 1e-4 --out analysis/kv_evict_05b/results/policy_tol.json   # ~15 min
python3 analysis/kv_evict_05b/analyze.py --eps-rel 1e-6 --eps-abs 1e-4 --check analysis/kv_evict_05b/results/policy_tol.json
python3 analysis/kv_evict_05b/softmax_underflow.py --thresh 104
python3 analysis/kv_evict_05b/check_policy_code.py --policy analysis/kv_evict_05b/results/policy_tol.json
bash analysis/kv_evict_05b/run_lean.sh
python3 -m c4_min.run_evict_gate --set corpus1096 --mode drop --shard 0 10
python3 -m c4_min.run_evict_gate --specs base:func --mode mask --bitcheck --mutant age70   # must report bit diffs
```
