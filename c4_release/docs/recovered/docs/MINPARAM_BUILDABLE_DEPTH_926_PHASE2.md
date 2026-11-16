# #926 Phase 2 — the CONSTRUCTED byte-exact whole-ISA critical-path depth (MEASURED, not accounted)

**Verdict: the ~25-layer buildable-frontier ACCOUNTING REFUTES as a construction.**
The measured byte-exact single-stack critical path over the ACTUAL assembled blocks
is **108** (canonical, byte-exact-through-the-forward) — reproducing the #925 bake's
107, not the 25 accounting. The compressions do **not** hold at 4/3/21; they refute
to 16/8/100.

All depths are the **ASAP longest-path over the RAW/WAR/WAW hazard DAG** of the real
assembled block specs (`_asap_schedule_921.asap_depth` over
`qwen_full_vm._block_specs` + `nibble_logsink_blocks.compile_logsink_blocks`), with a
greedy same-source-order antichain collapse as a conservative UPPER bound
(`_measure_critpath_921.critical_path`). Byte-exactness is checked by RUNNING the
assembled fp64 FFN blocks over full-32-bit pairs vs `nibble_muldivmod.div32/mod32`
(== `isa.interpret` DIV/MOD). Tool: `c4_min/_buildable_depth_926.py`.

## Per-piece: constructed ASAP DAG depth vs accounting

| piece | accounting | CONSTRUCTED ASAP depth | greedy UB | byte-exact | holds? |
|---|---|---|---|---|---|
| base machinery (fetch/decode/dispatch/writeback + cmp/shift/bitwise/LEA/LI/SI) | 4-5 | **16** | 19 | (base ops, part of e2e) | **REFUTES** |
| 32-bit MUL (`alu-mul-*`, 8 schoolbook+Kogge-Stone blocks) | 3 | **8** | 8 | (folds into e2e) | **REFUTES** |
| fp64 divmod — CANONICAL (in-model softmax1-sink recip + refine) | 21 | **100** | 124 | **415/415** | **REFUTES** |
| fp64 divmod — EXACT-SEED recip, no refine (accounting form) | 21 | **60** | 83 | **415/415** | refutes (still) |

## Whole ISA assembled single-stack (base + MUL + fp64 divmod)

Stock Qwen2.5 layer counts: 0.5B=24, 1.5B=28, 7B=28, 3B=36, 14B=48, 32B=64, 72B=80.

| build | stored blocks | CONSTRUCTED ASAP depth | greedy UB | divmod byte-exact | stock-Qwen2.5 fit |
|---|---|---|---|---|---|
| CANONICAL (byte-exact-thru-forward) | 153 | **108** | 142 | 415/415 | **NONE ≤80** (108 > 80) |
| EXACT-SEED (host-exact recip, no refine) | 112 | **67** | 101 | 415/415 | **72B (80)** (67 ≤ 80) |

## WHY the divmod is 100, not 21 — the decode is the binder, and it is genuinely serial

The ASAP critical chain of the byte-exact divmod (stage → ASAP levels):

```
recip + 2×Newton + qf         L1..5     (~5 — matches the "recip 5" accounting)
ls-q  8-nibble decode         L6..31    (26 — per-nibble ext→snap→reduce SERIAL chain)
ls-qb schoolbook + rem + corr L32..39
ls-refine                     L40..41
ls-r  re-decode (refine pass) L42..67   (26 — the in-model recip's ~1e-8 residue FORCES a 2nd decode)
ls2-qb schoolbook + rem + corr L68..75
ls-d + ls-m final decode      L76..99   (24 — DIV_RES/MOD_RES nibble decode; d,m run parallel)
ls-finalize                   L100
```

The "21-layer fp64 divmod" accounting assumed the decode collapses to an **8-layer
staircase** (or 1 free-width parallel table). The BUILD refutes this: the byte-exact
decode is a **per-nibble MSB-first running-remainder chain** (`ext_c → snap_c →
reduce_c`, ~3 layers/nibble × 8 = ~24-26 serial layers), and there are **four** such
decodes on the critical path (q, refine-r, then d/m in parallel). Free-width does NOT
help — the chain is a data dependency (nibble c's reduce feeds nibble c-1's extract),
not a width limit.

### The "20-layer fp64 divmod" number (from `_asap_schedule_921`) is NOT byte-exact

`_asap_schedule_921.run()` reported `divmod_fp64_asap = 20`. That list uses a
**parallel decode** (8 independent extracts + 1 snap over all nibbles, NO running-
remainder reduce chain). BUILT and RUN over 415 full-32-bit pairs it scores
**1/415** — it is the free-width ACCOUNTING form, not a working divide (parallel
extraction of a 2^32 scalar corrupts the low nibbles without the reduce chain). This
is exactly the phase-1 caveat "the decode needs more than 8", now MEASURED: the
byte-exact decode needs ~24-26, and the byte-exact divmod is 100.

## Reconciliation with the token pipeline (the 0.5B fit is a DIFFERENT axis)

The `_token_pipeline_whole_isa` construction fits a literal stock 0.5B (per-token
d_model 411 ≤896, FFN-hidden 2422 ≤4864, **≤24 layers PER TOKEN**) byte-exact
end-to-end incl full-32-bit DIV — but by **slicing the 127-block divmod across 6
emission TOKENS** (sequence axis; base-VM step = 2 tokens), each token a ≤24-layer
forward, carrying boundary values across via the softmax1+ALiBi KV CAM. RE-RUN in this
worktree: **42/42 programs byte-exact** (incl div-in-loop), **246/246 steps**, **31/31
8-bit DIVMOD boundary**, **16/16 named + 400/400 random full-32-bit DIV/MOD**, peak RSS
2.29 GB. That is real and byte-exact, but it is **NOT the single-stack critical-path
depth**: it trades depth for extra forwards/step (6 forwards per DIV). The single-stack
critical path — the number this task asked for (RAW-dependency DAG longest chain over
the actual blocks) — is **108**.

## Bottom line

- **base 16 (not 4-5), MUL 8 (not 3), fp64 divmod 100 byte-exact (not 21), whole ISA
  108 byte-exact (not 25).**
- The compressions **REFUTE** toward the 107 last-build, not the 25 accounting. The
  #925 bake (107 single-stack) was RIGHT; the ~25 buildable-frontier accounting was
  optimistic — it assumed a free-width/parallel decode that is **not byte-exact**.
- The single-stack byte-exact whole ISA (108) fits **no** stock Qwen2.5 tier — the
  deepest is 72B=80, and 108 > 80. It fits stock Qwen **only** via the token-pipeline
  sequence-axis slicing (0.5B, ≤24 layers/token, ~6 forwards/DIV), or via a
  hypothetical >108-layer model. The exact-seed accounting form (67) fits 72B=80.
- The exact-fp64-reciprocal shortcut (host-seeded 1/b, drop refine + Newton) lands the
  divmod at 60 and the whole ISA at 67 — still byte-exact 415/415 — but that relies on
  an EXACT reciprocal injected outside the FFN chain; the honest in-model softmax1-sink
  recip carries a ~1e-8 residue that forces the refine re-decode (→ 100/108).

Golden 174ece66 UNTOUCHED (this doc + `_buildable_depth_926.py` are off every model
build path; the neural-build-path diff vs base is empty). Peak RSS 2.66 GB (< 4 GB).
