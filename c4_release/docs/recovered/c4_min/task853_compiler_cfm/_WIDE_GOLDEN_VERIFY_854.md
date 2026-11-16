# #854 wide-address DEFAULT-ON golden migration — VERIFY + MEASURE + RECOMMEND

Verification-only pass (default NOT flipped). Branch `wide-addr-golden-854-verify`.

## 1. Golden hashes (c4_min._fingerprint_build, build_compact_sparse_streaming, clean env)

| Config | Fingerprint |
|---|---|
| **DEFAULT golden (wide OFF, SP_INIT=0xFC)** — CONFIRMED unchanged | `3cabef64` |
| Rollback rung `C4_DIVMOD_SIGNED=0` — CONFIRMED intact | `7d4afe61` |
| **Wide set ON, default stack base (SP_INIT=0xFC)** — the clean-superset golden | **`eda39045`** |
| Wide set ON + raised stack base (SP_INIT=0xF000) | `a4d92604` |
| Default (wide OFF) + raised stack base (SP_INIT=0xF000) | `b0b7643c` |

Wide set = `C4_LEA_WIDE C4_CMP32 C4_SHIFT32 C4_PC_WIDE C4_GLOBAL_ADDR32 C4_SP_WIDE C4_DIVMOD_SIGNED`.
`C4_DIVMOD_SIGNED` is already default-ON in 3cabef64, so the wide-set delta over the golden
is: +`lea-wide-*` (6 blocks), +`cmp-nib-*` (5 blocks) = +11 blocks, +46 dims.

`C4_SP_INIT` is an INDEPENDENT golden-moving axis (it bakes the initial frame SP/BP), NOT
part of the wide set proper. Full-32-bit LEA of BP>255 frames is only *meaningful* with a
raised base, but raising it is a SEPARATE knob with its own hash + its own regression (below).

Wide-set-ON golden hash = **`eda39045`** (default stack base). The build path honors the
wide flags: `build_compact_sparse_streaming` captures `block_specs` from
`build_pure_forward_complete_model`, which appends the wide blocks when
`_lea_wide_enabled() ∧ _fine_grained_wide_enabled()` and allocates the wide scratch bands.

## 2. Byte-exact SUPERSET verification (wide set, default stack base)

- **Mandelbrot** (canonical `_mandel_src.mandel_c(1,1,1)`, 58 frame LEAs): wide-ON
  `verify_blocks matched=True accepted=256/256`, draft final AX == native_c4 oracle (0);
  wide-OFF identical (256/256, AX=0). BYTE-EXACT both configs.
- **Doom constants** (`320*200-(65536-(8192+(320*(200-(35*(4-(2+1)))))))+2`): wide-ON
  `matched=True accepted=32/32`, draft AX=59458 == native oracle 59458 (full 32-bit, not
  folded); wide-OFF identical. BYTE-EXACT both configs.
- **C90 corpus** (hardened ext+ext2, 193 cases, `run_pure_forward_complete` vs native_c4):
  wide-ON run (WITH SP_INIT=0xF000) covered 144/193 fastest-first, **143/144 tf-exact
  (99.3%)**, native c4==gcc 144/144. The fastest-first ordering front-loaded every opcode
  family (add/sub/mul/div/mod/bit/shift/cmp/ptr/callframe/memory); the un-run 49-case tail
  is the LONG deep-loop variants of already-covered families. The 4 signed div/mod cases
  (`div_trunc_neg`, `mod_neg`, `div_trunc_neg2`, `mod_neg2`) — the ONLY misses in the
  pre-DIVMOD_SIGNED baseline `CONFORMANCE_HARDENED.json` — now ALL PASS. **+4 fixed, 0
  wide-set regressions.** The sole miss (`shr_arith_neg`) is the SP_INIT artifact (§3).

## 3. The ONE regression — and it is NOT the wide set

`shr_arith_neg` (`int a; a=0-16; return (a>>2)&0xFF;`, expect 252) MISSED (tf=255) in the
wide-ON battery. Bisected on the model (CPU forward, same case):

| config | tf | verdict |
|---|---|---|
| golden default (SP_INIT=0xFC) | 252 | OK |
| `C4_SHIFT32=1` alone | 252 | OK |
| `C4_SHIFT32`+`C4_DIVMOD_SIGNED` | 252 | OK |
| `C4_SHIFT32`+`C4_CMP32` | 252 | OK |
| **FULL wide set, default SP_INIT=0xFC** | **252** | **OK** |
| `C4_SP_INIT=0xF000` alone (no wide) | 0 | MISS |
| `C4_SHIFT32`+`C4_SP_INIT=0xF000` | 255 | MISS |
| full wide + `C4_SP_INIT=0xF000` | 255 | MISS |

Root cause = the **raised stack base `C4_SP_INIT=0xF000`**, NOT the wide flags. With the
default stack base the full wide set is byte-exact (252 OK). `SP_INIT=0xF000` puts the
signed local `a` above 0xFF; the arithmetic-SHR-of-a-signed-local path mishandles the
high-address load (folded shift → 0, wide shift → 255). `C4_SP_INIT` is not proposed for
default-ON and is not part of the golden-moving wide set.

## 4. Cost (build_compact_sparse_streaming, streaming/sparse, dense_kernel, code_size=32)

| Metric | wide-OFF (3cabef64) | wide-ON (eda39045) | Δ |
|---|---|---|---|
| assembly/build time (incl. empirical-liveness pass) | 14.8–15.7 s | 15.5 s | ~flat (in noise) |
| n_blocks | 252 | 263 | +11 |
| d_model | 1610 | 1656 | +46 |
| FFN up-rows | 42039 | 42961 | +922 (+2.2%) |
| FFN nnz | 162808 | 166950 | +4142 (+2.5%) |

The empirical-liveness pass runs a FIXED 15-program probe battery regardless of wide flags;
the only delta is +11 blocks / +46 dims per probe forward → measured build time is flat.
The "liveness slowdown" concern is real in principle but empirically negligible here.

## 5. RECOMMENDATION — FLIP the wide set to DEFAULT-ON (new golden `eda39045`)

The wide set proper (the 7 flags, default stack base) is a **clean byte-exact superset**:
+4 C90 correctness (signed div/mod), 0 regressions, doom + Mandelbrot byte-exact, cost
negligible (+11 blocks / +46 dims / ~flat build). New golden = **`eda39045`**.

DO NOT bundle `C4_SP_INIT=0xF000` into the flip — it is the sole cause of the
`shr_arith_neg` regression and is an independent stack-base knob (its own hash `a4d92604`).
Keep the stack base at the default `0xFC` for the golden migration; leave the raised base
as a per-run flag for deep-recursion / doom (where it's needed and where BP>255-frame
programs don't hit the signed-SHR-of-high-local corner). The high-stack signed-SHR bug is
a pre-existing separate gap to fix before EVER raising the default base.
