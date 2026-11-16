# Golden rebake — the six weight-level defects (prepared + validated in scratch)

Patches target the golden source `hf-release-consolidated@dc59f9d6` (state_dict
`1c04c3fd`). Each fix is declarative (FFNRule / head specs / allocator pins) and
sits behind its own `C4_REBAKE_*` flag (DEFAULT OFF → flag-off build is still
`1c04c3fd`, re-verified). Nothing was applied to any shared branch.

## Verdicts

| # | defect | flag | lookup hash (alone) | result |
|---|---|---|---|---|
| 1 | MUL NaN | `C4_REBAKE_MUL_NAN_FIX` | `4b7fc586` | **NaN eliminated**: 0/36 MUL programs non-finite (golden lookup build: 35/36; the efficient production build never had the NaN and passes MUL 8/8 in the 1096 sample both before and after). In the lookup build the MUL *values* are still wrong — removing the NaN exposes a separate MUL-arithmetic defect (real 17 vs oracle 11 on byte 0, junk in bytes 1–3). Step-mismatch counts on `mul_*` therefore RISE (golden NaN decoded to zeros that matched the oracle's zero high bytes). Not a pass→fail anywhere. |
| 2 | PUTCHAR collision | `C4_REBAKE_PUTCHAR_REPIN` | `4c83742e` | **Fixed**: io/override unit intersection empty, 33/33 io + 96/96 override rules exact; P4 battery 9/33 → 28/33 pass (all `putchar_*`, `echo_roundtrip`). |
| 3 | IMM-A sign-ext | `C4_REBAKE_IMM_SIGNEXT` | `745fb563` | **Partial**: the IMM producing step now sign-extends byte 3. AX bytes 2–3 are still dropped on the *following* steps (`immA_fork_24bit_*`, `immB_0x7fffff`, `imm_native_neg1` show 0 vs oracle at offsets 8/9 on NOP/EXIT) — a bytes-2/3 cross-step hold class, the analogue of IMM-B for the upper bytes. |
| 4 | IMM-B byte-1 carry | `C4_REBAKE_IMMB_OB1_CARRY` | `51f2570c` | **Fixed**: FX-8 battery arbitrated mismatches 11 → 0; P2 prod 2 → 5 pass (`si_li_hit`, `si_li_overwrite_latest_wins`, `li_cross_step_persistence`). |
| 5 | JMP AX preserve | `C4_REBAKE_JMP_AX_PRESERVE` | `2d81861b` | **Fixed (AX lane)**: `jmp_forward_byteform` fail → pass; P1 mismatches 847 → 724. Remaining JMP rows fail only on the documented *index-form PC semantics fork* (`branch_target (P1 class)`, §4b) — not this defect. Cross-op attention + FFN lints clean. |
| 6 | JSR return address | `C4_REBAKE_JSR_RA` | `d35cbbc8` | **Fixed (step-0 RA)**: RA 26 → 10 (= jsr_idx+1) in `jsr_ent_lev_simple`, `jsr_ent8_lev`, rand_01/10/11. `jsr_chain_two_calls` / `lev_top_frame` change value but stay failing on other LEV/frame classes. |

All six ON: lookup `2d5c1da9` (518,606,631 params — reproduced independently),
efficient `6c9f131e`. Per-flag hashes in `results/hash_matrix.jsonl`.

## Regressions

* Interp batteries (T1, P1–P4, FX-8), all-ON vs golden (`results/combined_all_on.json`
  vs `baseline_golden.json`): **0 pass→fail**; flips to pass: P1 +1, P2 +3, P4 +19.
* 1096 stratified sample (`tools/cpu_full_trace.py --spec-k 0`, efficient build,
  ≤40-step programs, 118 planned; `results/corpus_sample_partial.json`): at
  104/118 completed, golden 88 pass = combined 88 pass, **0 regressions**, 1
  fail→fail value change (id 853 `expr_mul_div_3` — MUL class). 14 ids still
  running at write time; 13 over-cap loop/rec/gcd ids skipped.

## Apply to the real tree

From a checkout of the golden source (the dir that contains `c4_release/`):

```bash
R=c4_release/analysis/interp_vm1096/rebake   # from minflop-canonical
bash $R/apply_patches.sh --dry-run . $R/patches/all_combined.patch
bash $R/apply_patches.sh           . $R/patches/all_combined.patch
# or individually, in order: $R/patches/[0-6]_*.patch  (identical result)
C4_REBAKE_MUL_NAN_FIX=1 C4_REBAKE_PUTCHAR_REPIN=1 C4_REBAKE_IMM_SIGNEXT=1 \
C4_REBAKE_IMMB_OB1_CARRY=1 C4_REBAKE_JMP_AX_PRESERVE=1 C4_REBAKE_JSR_RA=1 \
REBAKE_ROOT=$PWD PYTHONHASHSEED=0 python $R/hash_build.py   # expect 2d5c1da9
```

Both routes were verified to reproduce the validated tree byte-for-byte on a
fresh `git archive dc59f9d6`.

## Open follow-ups (new, surfaced by the fixes)

1. MUL arithmetic (exposed once NaN is gone).
2. AX bytes 2–3 cross-step hold (completes IMM-A).
3. JMP index-form PC fork (§4b, pre-existing semantics fork).
4. Remaining LEV/frame classes in nested JSR.
