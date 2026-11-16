# Self-emu per-step vs doom per-step — reconciliation + static-weight bake-out

Task: reconcile self-emu (~0.13-0.36 ms/step) with doom (~2 us/step) — SAME outer
transformer, so the FFN forward is program-independent. Hypothesis: self-emu holds the
emulated transformer's ~262k STATIC weights as LIVE attention KV (SI-store rows in the
stream), when they should be baked as a read-only FIXED KV prefix (doom's CFM code seg).

## THE DIAGNOSIS (cuda:0/1, A5000-class, lean streaming build dim=1840, K=64)
Per-step cost split (forward_span; whole_OFF = dcam softmax over stores, whole_ON =
#831 O(1) direct-CAM read):

    n_store   whole_OFF  whole_ON   attn(OFF-ON)  FFN(S-indep)  stream([1,S,D])  us/step_ON  us/st_FFN
    256         6.04ms    5.52ms      0.51ms        1.49ms         0.27ms          86.3        23.2
    1024        6.92ms    5.42ms      1.50ms        1.24ms         0.77ms          84.7        19.3
    4096       13.62ms    7.49ms      6.14ms        1.24ms         2.78ms         116.9        19.4
    8192       23.94ms   10.72ms     13.21ms        1.44ms         5.51ms         167.5        22.4
    16384        OOM     16.57ms       -            1.31ms        10.81ms         258.8        20.5

TWO costs SCALE with the live-KV size (n_store), one is FLAT:
  * attn-over-stores (the O(n_store) global-CAM softmax1): 0.5 -> 13.2 ms (26x),
  * stream/residual ([1,S,D] clone + nonzero(IS_STORE)): 0.27 -> 10.8 ms (40x),
  * FFN block-chain (S-INDEPENDENT, the DOOM-PARITY FLOOR): ~1.3 ms, 19-23 us/step FLAT.
The full 262k live-KV stream is ~27 GB (S~7.9M rows x D=1840) — LARGER THAN THE GPU; it
OOMs to allocate at n_store>=32k. HYPOTHESIS CONFIRMED: the per-step cost is dominated by
the live-KV (softmax + stream tensor), NOT the FFN; the static weights in the live
store-log ARE the wall. #831 (C4_SELFEMU_DIRECT_CAM) removes the softmax (whole_OFF ->
whole_ON) but the rows still SIT in [1,S,D], so the stream cost + local-head indexing
remain — only baking removes those.

## STATIC vs DYNAMIC split of the 262k
The 262k = the inner transformer's weights (STATIC, read-only, known at bake) written as
SI stores. A real self-emu's DYNAMIC activation writes are a tiny fraction (doom's heap
evicts to ~1-10K live). So ~98%+ of the 262k is bakeable.

## THE FIX (C4_SELFEMU_BAKE_WEIGHTS, default OFF)
selfemu_bake_weights.py: partition the store-log into STATIC (fold into a fixed
(addr->value) table + remove from [1,S,D] stream + all_store; latest-write-wins == the
CAM+ALiBi winner) and DYNAMIC (kept live). Same mechanism as _agent_attn_tables. A static
read is answered by the table (draft resolver already knows it) + O(1) direct-CAM gather.

BAKE MEASURED (static_frac 0.98 — weights dominate, dynamic tiny):
    n_store   kv live -> kv baked   live us/step -> baked   speedup
    16384     16385 -> 329          250.9u -> 86.5u         2.90x
    65536     65536 -> 1312         OOM    -> 93.7u         (live OOMs; baked runs)
    262144    262144 -> 5244        OOM    -> 129.5u        (live OOMs; baked runs)
Live-KV collapses ~50x (262144 -> 5244); the live path OOMs at n_store>=32k while baked
runs to 262k (the "OFF OOMs / ON runs" pattern #831 hit for the SCORE matrix, now for the
STREAM tensor). Per-step 250.9u -> 86.5u = 2.90x where both run; 262k -> 129.5 us/step.

## BYTE-EXACT
  * value round-trip: 0x0/0x1/0x7/0xff/0x1234/0xdeadbeef/0xffffffff all-match (L-inf=0
    on the value nibbles); ZFOD (unwritten addr) -> 0 correct.
  * REAL forward_span, live-stream vs baked-out: residual L-inf = 0.000e+00, AX match
    True. A baked static read == the live-KV softmax1 read.

## DOOM FAST-PATH KERNELS (task 3) — ALREADY WIRED
pf_kbatch.forward_span_graphed already routes the tail FFN chain through
GraphedTritonBlockGSChain (#758 fused gather-scatter) when C4_FFN_FUSED* is on, else
GraphedFFNChain. Same forward, faster FFN kernels. These attack the FFN FLOOR (19-23
us/step). They do NOT touch the live-KV (attn+stream) — that is what baking removes. So
the composition is bake (kills live-KV) x fused FFN kernels (lowers FFN floor) x
K-batching (fewer forwards) x native-arithmetic step-count (agent ad8eca47, orthogonal).

## HONEST RECONCILIATION
  * doom ~2 us/step is BUILD-bound with a TINY live cache (code CFM-baked, heap evicted).
  * self-emu FFN floor = 19-23 us/step (S-independent, the true program-independent part).
    That is ALREADY ~10x doom because the self-emu build is muldiv+efficient_alu (154+
    applied blocks) with dense per-row SwiGLU, vs doom's evicted/fused dispatch.
  * BAKING takes self-emu from ~250us (or OOM) -> 87-130 us/step: removes the O(n_store)
    softmax AND the 27 GB live-KV stream, collapsing live-KV 262k -> ~5k. This is the
    single biggest per-step lever (the wall was the live weights, exactly as hypothesized).
  * RESIDUAL gap (baked 87-130us vs 19-23us FFN floor vs 2us doom): the DYNAMIC stream is
    still O(30 x n_dynamic) rows (each store = a 30-token frame), so at 5243 dynamic stores
    S~158K and the [1,S,D] clone + local-ingest indexing still cost. Closing this needs
    EVICTION of the dynamic store-log too (bound n_dynamic to a small live window, like
    doom's heap eviction) + the fused kernels on the FFN floor. Baking is necessary but
    the dynamic-heap eviction is the complementary lever to reach the FFN floor.

## WHAT STILL DOESN'T FULLY RECONCILE
Even with all weights baked, self-emu != doom's 2us because (a) the self-emu build's FFN
floor is ~10x doom's fused/evicted dispatch, and (b) the dynamic activation stream still
grows O(S). Baking is the DOMINANT lever (kills the 262k/27GB live-KV wall) but reaching
literal 2us-parity also needs dynamic-heap eviction + the fused FFN kernels composed on.

## GOLDEN UNCHANGED (flags-OFF)
069cc32f (verified via `python -m c4_min._fingerprint_build`). CFM 7d19cdc3 unchanged —
selfemu_bake_weights.py is imported ONLY by the _agent_ harness, on NO build path.

## FILES / COMMIT
  * c4_min/selfemu_bake_weights.py           (the bake mechanism, C4_SELFEMU_BAKE_WEIGHTS)
  * c4_min/_agent_selfemu_bake_weights.py    (diagnose + bake + byte-exact harness)
  commit c202bc63 (+ this checkpoint). Peak VRAM 22.8 GB (cuda:1) / 21.9 GB (cuda:0).
