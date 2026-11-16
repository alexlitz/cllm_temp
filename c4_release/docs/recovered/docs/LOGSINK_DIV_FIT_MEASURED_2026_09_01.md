# §653 LOG-SINK DIVIDE — FIT MEASUREMENT (2026-09-01)

Branch `worktree-agent-a7bdb09405253bbf9` @ `f1296ef0` (wiring by a7bdb094; this doc
is MEASUREMENT only, no re-authoring).  All numbers are MEASURED on the assembled
log-sink blocks via the lean per-block harness (`_logsink_lean_verify`) — the same
fp64 spec tensors the built model bakes — never densifying a 168-layer Qwen2Model.

## 1. Byte-exact reconfirmation (the ASSEMBLED blocks, not just the Python ref)

| battery                                                        | result           |
|---------------------------------------------------------------|------------------|
| fp64 log-sink Python REFERENCE (`divmod_logsink` vs `//`,`%`) | 41,050 / 41,050  |
| ASSEMBLED-block required battery (0x05000000/0x0ABCDE12, div-small/large, pow2±1, div-by-0, FixedDiv 16.16) | 298 / 298 |
| ASSEMBLED-block HARD-case (max-quotient large-a/tiny-b, div-by-0, pow2±1, exact-div) | 348 / 348 |
| **assembled-block total**                                     | **646 / 646 byte-exact** |

Result nibbles (DIV_RES/MOD_RES) decode to the ISA `//`,`%` values with **L-inf = 0**.
div/mod-by-zero -> (0,0) per ISA_SPEC 4.2, confirmed.  The prior agent's "1761/1761"
was a larger random battery; reconfirmed on the required + hard classes here.
`K = K_DIV = 1e18` (the raised RMSNorm compensator the fixed build bakes).

## 2. NON-LOOPING assertion (the key win)

| divide implementation                     | n_stored | n_applied | looping? |
|-------------------------------------------|---------:|----------:|----------|
| **§653 log-sink (fp64, UNROLLED)**        | **127**  | **127**   | **NO — n_stored == n_applied** |
| recurrent radix-16 lean (fp32, baseline)  | 17       | 80        | YES (body reused x8) |

The log-sink is a feed-forward pipeline of 127 DISTINCT blocks + 1 softmax1 sink head;
`L._qwen_apply is None` (identity apply order) -> NO recurrence.  This is what makes the
full ISA genuinely no-looping: the divide was the last recurrent op.  (The memory note's
"47/110" and "131L/d1472/23h" figures are from an OLDER/narrower config; the freshly
measured current baseline is 17/80 for the recurrent divide, 40-60 stored for the whole
full-ISA model — see section 4.)

## 3. Block-count discrepancy RESOLVED: 127

- header docstring "~11-14 blocks" = the 10 CONCEPTUAL STAGES (bm1, log-query, recip-attn,
  newton, qf, q-decompose, qb, rem, correct, finalize).
- `div_radix16_lean.py:760` already cites "~127 blocks" for the log-sink — CORRECT.
- **MEASURED real assembled distinct-block count = 127.**  Each stage expands: the
  MSB nibble decompose is 8 nibbles x (extract + snap-passes + reduce), the schoolbook
  q*b is products+split+3 carry rounds+recombine, AND the whole decompose+schoolbook+
  correct chain is run TWICE (the `ls-refine` pass makes the FULL 32-bit range exact
  through the forward, not just <256).  So 10 stages -> 127 blocks.

## 4. Full-ISA fit vs Qwen2.5-0.5B (896 d_model / 4864 inter / 24L / 14h)

Measured, `code_from_memory=True`, SUBSET_FULL (mem+cmp+bitwise+muldiv):

| build                              | d_model | heads | intermediate | layers (stored/applied) | params | weight-mem |
|------------------------------------|--------:|------:|-------------:|------------------------:|-------:|-----------:|
| STOCK 0.5B budget                  | 896     | 14    | 4864         | 24 / 24                 | (fit)  | —          |
| **log-sink (fp64, UNROLLED)**      | **2560**| 14    | **2422**     | **168 / 168**           | 4.01B  | 32.1 GB (fp64) |
| recur radix-16 (fp32) — baseline   | 2944    | 14    | 7920         | 59 / 122                | 4.48B (stored) | 17.9 GB (fp32) |

Per-axis verdict (log-sink vs 0.5B):

| axis         | stock | log-sink | verdict | margin |
|--------------|------:|---------:|---------|--------|
| d_model      | 896   | 2560     | **FAIL**| +1664 (2.86x) |
| heads        | 14    | 14       | **PASS**| exact (Qwen2 decouples head_dim from hidden; attn projects the wide residual -> 896) |
| intermediate | 4864  | 2422     | **PASS**| -2442 (0.50x) |
| layers       | 24    | 168      | **FAIL**| +144 (7x) |

**before -> after (swap recurrent radix-16 -> log-sink):**
- d_model  2944 -> 2560  (-384, NARROWER; still 2.86x over 896)
- intermediate 7920 -> 2422 (-5498, now PASSES <=4864)
- layers (stored) 59 -> 168 (WIDER stack: the UNROLL trades depth-reuse for feed-forward depth)
- heads 14 -> 14 (unchanged, PASS both)

**Verdict:** the log-sink FIXES the intermediate axis (PASS) and NARROWS d_model, but the
residual is 2 axes short: **d_model 2.86x over** and **depth 7x over** 24L.  It does NOT
fit 0.5B on either width (d_model) or depth.  Depth is now the DOMINANT gap: unrolling 127
distinct divide blocks (vs 17 reused) is what blows past 24L.  So opcode-routed MoE
layer-sharing (or a recurrent/looped re-fold of the divide, which would re-introduce
looping) is STILL needed for depth; and a d_model reduction (compaction / MoE narrowing)
is still needed for width.  Head count is the ONE axis that already fits.

## 5. fp64 cost (honest)

**FULL fp64, not selective.**  `qwen_vanilla_vm.build` / `qwen_full_vm.build` do
`model = Qwen2...(cfg).to(torch.float64)` when `use_logsink` — the ENTIRE model
(all 168 layers, embeddings, lm_head, all RMSNorm gammas) is doubles.  There is no
selective-fp64 band; the whole model pays 2x weight memory.

- Reason: the softmax1 reciprocal precision AND the q*b correction compare (~2^34, past
  fp32's 2^24) need doubles, and the raised `K_DIV=1e18` RMSNorm compensator needs the
  fp64 range (gamma computed in fp64).
- Scalar band the fp64 protects: QF/QSC/QB/REM/REM2/QSC2/QREM/DREM/MREM/RECIP/RECIP2 =
  **11 scalar dims** (the quotient-scale <=2^34 values).
- sink-KV region (LOGKEY/LOGQ + IS_* row indicators) = **20 dims**.
- schoolbook product scratch (QB_PP/QB_COL/QB_C1) = **63 dims**.
- LOGSINK scratch total = **113 dims**; DIV_RES/MOD_RES are SHARED with the ALU32 result
  band (0 added).  NET the log-sink layout is NARROWER than the radix-16 lean it replaces:
  D_used 2906 -> 2549 (-357), i.e. the 113 scratch dims are more than offset by dropping
  the wide radix-16 divide scratch.

Peak RSS (LEAN, spec-tensor pipeline, NO dense Qwen2Model): **~1.3 GB**.  Densifying the
full fp64 model would be ~32 GB weight memory alone (would OOM per the 108GB note) — hence
the lean per-block verify is mandatory.

## 6. Safety / golden

- c4_min build path imports NO neural_vm model (only `oracle.py` imports
  `neural_vm.verification.symbolic_program` on the *expected/oracle* side).  Importing
  the c4_min builders loads zero neural_vm model modules.  The golden transformer
  (`174ece66`) is untouched.
- Flag OFF (`C4_LOGSINK_DIV=0`): `div_logsink=False`, `div_radix16=True`, no `ls-*` blocks,
  `L.LOGSINK is None` — golden-preserving radix-16 path.

## 7. vs the SRT fp32 8L path (afdb8990)

`div_radix256_srt.py` is a STANDALONE measure-only bakeoff — NOT wired into `_block_specs`
(zero references in `qwen_full_vm.py`).  It is fp32 and shallower for the divide ALONE
("under 40 blocks") but was **NEVER LANDED** into the model.  The log-sink (this, fp64,
127 blocks, WIRED + byte-exact) is the built path.

## Bottom line

With the §653 log-sink wired, the full-ISA vanilla model is **NON-LOOPING**
(n_stored == n_applied == 127 for the divide; the last recurrent op is gone) and
**byte-exact** (646/646 assembled + 41,050/41,050 ref, L-inf=0).  Real geometry:
**d_model 2560 / 14 heads / intermediate 2422 / 168 layers / ~4.01B params / full fp64**.
It **does NOT fit Qwen2.5-0.5B** on the fp64 flag: intermediate PASSES (2422 <= 4864) and
heads PASS (14), but **d_model is 2.86x over (+1664)** and **depth is 7x over (+144 layers)**.
The residual gap is DEPTH (dominant, from unrolling 127 distinct blocks) + WIDTH (d_model),
and fp64 doubles the whole model (~32 GB dense).  Swapping recurrent-radix-16 -> log-sink
buys the intermediate-axis PASS and a narrower d_model, at the cost of a much deeper
unrolled stack.
