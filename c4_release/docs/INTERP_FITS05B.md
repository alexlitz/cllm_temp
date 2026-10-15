# INTERP @ fits-0.5B whole-ISA — attention/circuit analysis at the real-geometry machine

Branch `task-fits` @ 3bed8790. ANALYSIS-ONLY (no build-path change; golden
174ece66 untouched; nothing pushed). Code: `analysis/interp_fits05b/`
(`common.py`, `cam_anatomy.py`, `cam_margin_probes.py`, `circuits.py`,
`heads_and_probes.py`), result JSONs alongside.

Machines analyzed (both rebuilt fresh, CPU, RSS ~1.2 GB, build ~2-53 s):
 * **#923 lean machine** (`_e2e_floor_r16lean_916.build_sparse_r16lean`, the
   `WholeISATokenPipeline` substrate): 133 physical layers, FFN nnz 284,873
   (~28K units), fp32, **3 baked attention CAMs** (register @ `ingest+recompose`
   L0, code-fetch @ L1, memory @ L4; 14 heads × 64 dim, GQA n_kv=2).
 * **fp64 log-sink build** (`_e2e_inline_bake_916.build_sparse("full")`): the
   4th CAM (`ls-recip-attn` L50 recip-sink head).
 * **Token-slice transient CAM** (`kv_gather`, softmax1+ALiBi): the carry used
   at every token boundary of both token pipelines.

All programs below run through the REAL constructed forwards
(`Q._build_stream_and_overlay` streams + the actual block stacks); the #916
battery passes 42/42 byte-exact before and after this analysis.

---

## (a) CAM runtime anatomy

Query-row (STEP_END) softmax, measured during real program steps
(`/dev/shm`→`fits05b_cam_anatomy.json`, `fits05b_cam_probes2.json`):

| CAM (head) | intent | measured at runtime |
|---|---|---|
| register h0–h4 | one-hot per register role | **exact one-hot**: p1 = 1.0, entropy 0, top logit ≈ 84 (5 heads, every step) |
| code-fetch h0 | exact-PC one-hot, Δ = +G² = 16 logits | p1 = 0.99999917, entropy 1.3e-5, top logit 16.00 ± 0.02 for programs of length 3–200 (no RoPE decay cliff) |
| memory h0 (exact match) | exact-addr one-hot above sink | p_target ≥ 0.9988, top logit 8.6–23.9 over store logs of 1–129 frames; near-miss (hamming-1 addr) fully suppressed (−G²/8 ≈ −32 below match, −450 gate on non-load/non-store/code rows); ZFOD (never-stored addr) → all rows at logit 0, gathered value exactly 0 |
| recip-sink h1 | **distributed softmax BY DESIGN**: sink weight = 1/(1+Σ16^j d_j) = 1/b | measured sink weight 0.142857 = **1/7 exactly** for b=7 (entropy 0.41 is the computation, not mush) |
| kv_gather (transient carry) | softmax1 exact-match | margins vs sink ≥ 490,189; vs 2nd-best ≥ 678; **gather abs error 0.0 over 2,640 ADD + 91 DIV carries** (up to 528 rows/gather) |

> **FIXED (task-fixlw)** — see `docs/LATEST_WINS_FIX.md`: the bake now carries
> latest-wins BY DESIGN (per-address write-ordinal exact-match classes; the
> compaction below is belts-and-braces only, no longer load-bearing). The
> duplicated-frame margin is 43.4-86.2 logits (was ~1.1); cross-address margins,
> ZFOD and the code/register CAMs are unchanged (the mem exact-match logit
> shifts uniformly by +10.6).

**The honest gap — latest-write-wins is NOT carried by the bake alone.** With
TWO same-address store frames present (the driver normally COMPACTS the log, so
this never occurs in a stock run), the RoPE-recency margin between them is only
~1.1 logits → softmax split 0.754/0.245 → blended value 33.9 instead of 42.
The qwen_full_vm store-log **compaction is load-bearing** for latest-write-wins;
MEM_RECENCY=8 alone does not resolve a same-address tie at these gains.

Secondary note: the mem-CAM exact-match logit runs 8.6–15.5 vs the nominal +16 —
RoPE slow-lane rotation + gate-lane cross-talk eat ~0.5–7.5 logits depending on
address pattern and window; safe at current windows (worst observed p_target
0.9988) but it is the first thing to watch if store logs grow much larger.

Score: **baked behavior matches bake intent quantitatively** at runtime for all
5 CAMs — with the one designed exception (recip = distributed) and the one
structural caveat (rewrite relies on compaction).

## (b) ADD + DIV cross-slice circuit traces (fast ablation: zero the block delta)

**ADD 65535 + 33229 → 98764, exact** (reconstruction span on the full stream +
3 compute tokens, compact residual). Causally live units — 6 of 57 ablated:
`opcode-decode` (recon; op-gating), then compute span: `alu-expand`,
`alu-add-b0/b1/b2`, `alu-ax-mux`. Every other block (cmp cascade, bitwise,
both shift families, alu-sub-*, all 8 alu-mul-* blocks, dispatch, branch-delta,
fold) is **byte-identically dead for this input** (relative residual drift
0.0e+00 — ablation changes nothing at all). Attention-off → AX=0 (the CAMs are
causally necessary), but ablating any single recon-layer FFN except
opcode-decode is also a no-op.

**DIV 60000/7 → q=8571 r=3, exact**, 4 tokens × ≤23 blocks, 83 blocks: 24 live,
59 dead-for-this-input. Per token: t0 7/23 live (recip copy, qf, q-seed,
q-ext3..2), t1 8/23 (q-ext1..0, qsc, qb, rem, correct, d-seed), t2 8/23
(d-ext3..0, m-seed), t3 1/14 (m-ext0). The dead set is exactly the **high-digit
ext/red/snap blocks (digits 4–7)** — 60000 fits in 4 nibbles, so the digit
recurrence is input-conditionally sparse (the #923 "conditional sparsity"
design, visible directly in the ablation census). The intended slicing is
confirmed: each live block sits in the token its construction assigns, and the
cross-token kv_gather carries (b) survive with 0.0 error.

## (c) Head-role census

42 attention heads total on the lean machine (3 CAM layers × 14):
 * **7 designed** (register h0–h4, code h0, mem h0): each has baked q/k/v/o
   (register h1–h4 share the KV group-0 values via GQA — that is the design),
   stable role targets across all 5 input classes (4 distinct targets = the 4
   stream layouts in the battery), and are the only heads with nonzero o_proj.
 * **35 inert**: o_proj exactly zero → zero residual contribution. Of these,
   ~13 show *parasitic internal activity* (zero q → uniform attention over
   value lanes carrying TOK_NIB means ≈ 3.0 pre-o_proj) which the zero o_proj
   projects out — worth knowing for future head-reuse, but inert at the output.
 * No spurious/incidental heads: every nonzero-o_proj head is a baked CAM.

So 7/42 = **17% of the attention capacity does designed work**; the model is
attention-head-rich but the unused heads are cleanly dead, not noisy.

## (d) Wave-1 methods at 28K U vs the 567-U cell

Measured costs on this machine (CPU, 4 threads): lean build 53 s (2.3 s for the
fp64 build — the lean divmod specs are the slow part), one full sparse forward
(S≈12) 0.7 s, ADD ablation sweep (53 runs) 228 s (4.3 s/unit — the recon span
re-runs the full-stream attention each time), DIV sweep (84 runs) 57 s
(0.7 s/unit, compact 896-dim fp64). CAM instrumentation is nearly free
(scores are [14, S] per layer).

Conclusions: **the methods do NOT degrade into mush at this scale — they get
cleaner**, for a structural reason: every unit is op-gated, so the ablation
census returns exact-0 drifts and crisp live sets (6/57 for ADD) instead of the
distributed small effects typical of trained models. The price is that
"causally live" is input-conditional (59/83 DIV blocks dead for a 4-nibble
dividend but live for a 32-bit one), so a census must be read per-input-class,
and the unit count × forward cost makes a full-model single-input sweep ~5 min
on CPU (fine) while a many-input census would want the token-sliced compact
path (0.7 s/unit). Entropy/gap attention analysis is essentially free and
byte-interpretable because the baked logits have designed magnitudes (84 / 16 /
9–24 / 0).

## (e) Nibble visibility

 * **Identity readout of the AX band** (the construction's intended decoder):
   `round(state[AX+j])` recovers the 32-bit AX **exactly, 360/360** samples
   across ADD/SUB/MUL/AND/XOR/IMM with random 8-bit operands.
 * **Linear probe restricted to the 16 band dims**, mixed-op train/test split
   (150/150): **150/150 exact on every nibble** at λ ≤ 1.
 * **Full-residual learned probe** (2560-dim features, n=60): train R²=1.0 but
   test collapses on the low nibbles (nib0 28/60, maxerr 2.1) — this is pure
   n≪d underdetermination (the ridge chases the AX_VAL scalar at dim 106), NOT
   a representation failure, as the band-restricted probe shows. Honest lesson:
   at this width, unrestricted linear probes need n ≫ 2.5k or feature
   restriction; the band structure is the right prior.

Bottom line: the nibble bands are *more* than linearly separable — they are
linearly *identity-readable* cross-op and cross-program, exactly as the
construction intends.

## Commands (reproducibility)

```
PYTHONHASHSEED=0 OMP_NUM_THREADS=4 C4_VM_CACHE_DIR=/media/data/connectome/c4cache \
PYTHONPATH=. python -m c4_min._e2e_battery_916            # byte-exactness gate
cd analysis/interp_fits05b && PYTHONPATH=../..:. python cam_anatomy.py
... cam_margin_probes.py / circuits.py / heads_and_probes.py
```

Byte-exactness preserved, confirmed at close on BOTH machines:
 * `c4_min._e2e_battery_916` (fp64 log-sink): 42/42 programs, 246/246 steps,
   31/31 divmod, wide+random 420/420 — ALL BYTE-EXACT.
 * `c4_min._token_pipeline_whole_isa` (#923, the machine analyzed here):
   42/42 programs, 246/246 steps, 16/16 named + 400/400 random FULL-32-BIT
   DIV/MOD — ALL BYTE-EXACT (per-token d_model 460 ≤ 896, base 4 tokens/step,
   4 tokens/DIV, peak RSS 2.3 GB).
No build-path file was touched.
