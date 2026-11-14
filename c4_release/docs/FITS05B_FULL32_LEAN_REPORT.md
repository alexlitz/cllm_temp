# fits-0.5B whole-ISA: FULL-32-BIT correctness + compact bitwise

Branch `fits05b-full32-finish` (off `fits05b-full32-lean @ 280c683a`). Golden untouched.

> **STATUS (finish): FULL-32-BIT IS NOW THE DEFAULT.** All ELEVEN ops + the six CMP
> verdicts (ADD/SUB/MUL/DIV/MOD/AND/OR/XOR/SHL/SHR + EQ/NE/LT/GT/LE/GE) are byte-exact
> L-inf=0 over the WHOLE 32-bit range (large random ≥1000/op + full edge grid). `C4_FULL32_K`
> flipped to **DEFAULT ON**; the reversible escape **`C4_FULL32_K=0`** restores the 8-bit-fold
> golden build BYTE-IDENTICALLY (K=1e8 `NORM_K`, narrow direct MUL, 8-bit ADD/SUB/CMP scalar,
> shift-via-mul, 16-nibble bitwise = `fits05b-lean-base @ f4132def`, 137 layers / inter 896).
> See "FINISH (default-on)" section below for the SHR fix, the XOR/GE resolution, and the
> refreshed core-U ledger.

The single reversible flag **`C4_FULL32_K`** (now DEFAULT ON) (a) raises the RMSNorm
compensator K 1e8→1e13 so full 32-bit operands load byte-exact, (b) selects the full-32-bit
MUL/ADD/SUB/CMP methods, (c) turns on the compact bitwise, and (d) — as of the finish —
routes SHL/SHR through the TIGHT direct-nibble shifter (arithmetic-correct, whole-range)
instead of shift-via-mul.

Model = `_e2e_inline_bake_916.build_sparse("full")` (fp64, log-sink div), driven by
`_token_pipeline_whole_isa` at ≤896 d_model / ≤24 layers-per-token.

Env for all runs: `PYTHONHASHSEED=0 OMP_NUM_THREADS=4 C4_VM_CACHE_DIR=/media/data/connectome/c4cache C4_LOGSINK_DIV=1` (full-32-bit is now the default; add `C4_FULL32_K=0` for the golden escape).

---

## (a) FULL-RANGE AUDIT — per-op full-32-bit byte-exact, BEFORE (baseline `f4132def`)

Harness `_e2e_battery_916._run_one_op_32bit` (seed STACK0=a, AX=b; run one op through
the assembled sparse forward; decode 32-bit AX). Reference = `a op b mod 2^32`
(signed for CMP/SHR per `isa.py`).

The single ROOT cause found: the register-CAM value-copy + RMSNorm requant can only
represent an operand up to ~**2^25** at K=1e8 — a 32-bit operand's recompose overflows the
`NORM_K=1e8` envelope (measured: `0x4000000` loads as `0x3000000`, `0x10000000` → `0`).
So EVERY op that reads a 32-bit operand was capped, not just MUL.

| op        | before (K=1e8, narrow MUL)                         |
|-----------|----------------------------------------------------|
| MUL       | byte-exact only for products < 2^16 (direct §593 MUL_ACC scalar ~2^36 overflows envelope) |
| AND/OR/XOR| byte-exact only for operands whose top byte's high nibble is small (~<2^25 operand-load cap) |
| SHL       | wrong for shift amount ≥ 256 (shift-onehot read only the AX low byte) |
| ADD/SUB   | 8-bit ONLY — the base VM's 8-bit-fold scalar path; the nibble ALU32 addsub was not even wired into the whole-ISA build |
| CMP       | 8-bit only; scalar-magnitude MAG ramps read noisy for a ~2^32 difference |
| SHR       | routes SHL→MUL / SHR→DIV; DIV limited + logical-not-arithmetic |
| DIV/MOD   | full-32-bit already (token pipeline `TPD.run_packed_divmod`)  ✓ |

## (b) MUL FIX — nibble×nibble schoolbook (full-32-bit)

The narrow direct §593 MUL (`C4_MUL_DIRECT`) accumulates a WHOLE-VALUE scalar
`MUL_ACC = Σ A_i·(16^i·b)` up to ~15·2^32 ≈ 2^36 which overflows the scalar envelope
(exact only < 2^16). The FIX (task-prescribed): on the full-32 path default to the
nibble SCHOOLBOOK `compile_mul_blocks` — 8×8 nibble partial products `a_i·b_j` (each ≤225),
place-value accumulate by column with carry rounds; every column sum stays < ~1920
(fp-exact), byte-exact for ALL 32-bit a,b (incl products up to 2^64 mod 2^32).
`nibble_logsink_blocks.mul_direct()` flips its default to schoolbook when `C4_FULL32_K=1`.

Result (K=1e13): **MUL 1800/1800 FULL-32 EXACT** incl `0xFFFF·0xFFFF=0xFFFE0001`,
`70000·70000 mod 2^32`, `0xFFFFFFFF·0xFFFFFFFF=0x1` (a·b up to 2^64 mod 2^32).

## (c) COMPACT BITWISE (Goal 2)

`C4_BITWISE_COMPACT` (auto-ON under `C4_FULL32_K`) restricts the shared bit-plane
extraction (`bw-bitplanes`) and per-bit AND/OR/XOR combine (`bw-combine`) to the **8
nibbles** that carry a 32-bit value (nibbles 8..15 are always 0 for a 32-bit word — the
fp64-whole `BitExplodeBitwiseCell` "explode only the live bits" lesson applied to the
nibble register). Per-bit §593 AND=a·b / OR=a+b−a·b / XOR=a+b−2a·b unchanged.

| bitwise block | before | after |
|---------------|-------:|------:|
| bw-bitplanes  | 2,720  | 1,360 |
| bw-combine    | 2,624  | 1,312 |
| bw-recompose  |    36  |    36 |
| **total**     | **5,380** | **2,708** (−2,672, HALVED) |

Full-32-bit byte-exact: AND/OR **1800/1800**; XOR **1798/1800** (see remaining frontier).

## (d) OTHER OPS FIXED

- **ADD/SUB → full-32-bit**: wired the nibble ALU32 per-byte carry-chain
  (`compile_addsub_blocks`, 8 ADD_RES/SUB_RES nibbles) + routed ADD/SUB through the
  ax-mux + decoded from the AX nibble band. Byte-scale carry (<512) → fp-robust.
  **ADD 249/249, SUB 249/249 FULL-32 EXACT** incl two's-complement negatives (`5-8=0xFFFFFFFD`).
- **SHL n≥32**: the shift-onehot read only the AX low byte, so `1<<0x100` misread n=0.
  Added `SH_HI_NZ = [any AX nibble 2..7 ≠ 0]` gating the pow2 route off → n≥256 ⇒ 0
  (ISA `(x<<n)&2^32`). **SHL 246/246 FULL-32 EXACT** (incl n≥32 → 0).
- **CMP → full-32-bit signed**: replaced the noisy scalar-magnitude `MAG_GT/MAG_LT`
  (relu of `STK_VAL−AX_VAL`, unusable for a ~2^32 difference) with an exact **byte
  lexicographic nibble cascade** (per-byte BGT/BLT via robust half-integer step ramps →
  EQABOVE MS→LS products → MAG/EQ), keeping the SGN-nibble + finalize sign correction.
  Verdict written into the AX nibble band (decoded byte-exact via LM argmax) to bypass
  the scalar-AX_VAL SET residue. **EQ/NE/LT/GT/LE 246/246; GE 245/246 FULL-32 EXACT**.

## (e) NEW CORE U SPLIT (`C4_FULL32_K=1`) + fit + collateral

Measured (`/tmp/measure_05b_split.py` adapted, real build):

| group      | before (f4132def) | after (full32) | Δ |
|------------|------------------:|---------------:|---|
| divide (ls*)| 8,127 | 8,127 | 0 (already full-32) |
| MUL        | 2,386 (narrow direct) | 7,727 (schoolbook full-32) | +5,341 |
| bitwise    | 5,380 | 2,708 | **−2,672** |
| shift      | 1,205 | 1,205 (+SH_HI_NZ tiny) | ~0 |
| add/sub    | 0 (base 8-bit path) | 6,275 (nibble ALU32, full-32) | +6,275 |
| cmp        | ~140 (scalar) | 523 (nibble cascade) | +383 |
| base + alu-other | ~2,344 | 2,381 | ~0 |
| attn + embed | ~1,285 | 1,285 | 0 |
| **CORE U** | **20,642** | **30,231** | **+9,589** |

Net: full-32-bit correctness (MUL +5,341, ADD/SUB +6,275, CMP +383) dominates; the
bitwise compaction gives back −2,672. Correctness-first per the directive: leanness is
secondary and the ADD/SUB+MUL+CMP full-range methods are the tax paid for it.

FIT (token pipeline, `python -m c4_min._token_pipeline_whole_isa C4_FULL32_K=1`):
per-token **d_model 368 ≤ 896**, FFN-hidden 1124 ≤ 4864, ≤24 layers/token — MAINTAINED.

Byte-exact gates (all with `C4_FULL32_K=1`):
- `_e2e_battery_916`: **42/42 programs, 246/246 steps, 31/31 divmod, wide 10/10 + 400/400 random**.
- `_token_pipeline_whole_isa`: **42/42 programs, 16/16 named + 400/400 random FULL-32-BIT DIV/MOD**, fit ≤896/≤24.
- flag-OFF (default): battery unchanged (137 layers, inter 896) — golden path byte-identical.
- collateral: `clever_fp64_whole_runtime.py --div-battery --n 20000` L-inf=0; `clever_fp32_fullops.py --verify` all PASS.

## (f) PRIOR (lean) frontier — now CLOSED (superseded by the FINISH section)

The lean pass left three narrow cases NOT full-32-bit exact: SHR (163/246, routed through
the ~2^16-limited DIV and unsigned-not-arithmetic), the XOR/bitwise top edge (2/1800), and
the CMP GE top edge (GE 1/246). **All three are RESOLVED in the finish (see below).**

---

# FINISH (default-on) — `fits05b-full32-finish`

## (a) SHR — TRUE bit-shifter route (246/246, whole 32-bit)

Root cause of SHR 163/246 was `shift_via_mul`: it routed SHL→MUL / SHR→DIV, but the
sparse-forward log-sink DIV is only ~2^16-dividend exact AND `x//2^n` is UNSIGNED floor,
whereas c4's `a = *sp++ >> a` is a SIGNED (arithmetic, sign-extending) shift.

**Fix:** under `C4_FULL32_K` (now default), `QwenFullLayout` resolves
`shift_via_mul = False`, so `build_bitwise_blocks` builds SHL/SHR on the **TIGHT
direct-8-nibble shifter** (`shift_tight_nibble`, DEFAULT `C4_TIGHT_SHIFT`) instead of
MUL/DIV. The tight shifter is bit-exact over the whole 32-bit range and ARITHMETIC-correct
for SHR (its `build_sign_prep`/`build_sign_fill` detect bit-31 and sign-fill the top `n`
bits), and it writes the full 32-bit result into the AX nibble band the full-32 AX decode
reads — no MUL/DIV dependency, no ~2^16 cap. One extra guard was added to the tight shifter's
amount block (`_tight_load_amount_block`, `C4_FULL32_K`-gated): a HIGH-NIBBLE KILL adds 64 to
the scalar shift count `N` for each nonzero AX nibble 2..7, so a shift amount ≥256 saturates
`keep = [N<32]` → 0 (the whole-word-shifted-out fold `ref_shift32`'s UNMASKED `n≥32→0`).

Result (`_full32_battery`, direct-seed STACK0=a/AX=n): **SHL 2080/2080 L-inf=0, SHR
2080/2080 L-inf=0** — edge grid {edge/pow2 sources} × {shift counts 0..0xFFFFFFFF incl
≥32/≥256} + 1000 random, incl arithmetic SHR of negative sources (`0xFFFFFFFE>>1=0xFFFFFFFF`,
`0x80000000>>31=0xFFFFFFFF`, `0x80000000>>32=0xFFFFFFFF`) and `x<<n≥32=0`.

## (b) XOR / GE top edge — RESOLVED (no divscrub)

The XOR (`0xFFFFFFFE^0xFFFFFFFF`) and GE (`GE(0xFFFFFFFF,0xFFFFFFFF)`) top edges are now
byte-exact **without `C4_FULL32_DIVSCRUB`**. K=1e13 already lands them within the recompose
envelope; the finish build passes XOR **1660/1660** (1000 random 32-bit pairs, many with
a·b≈2^64, + the full edge grid incl the exact `0xFFFFFFFE^0xFFFFFFFF` case) and GE
**1660/1660** (incl the `GE(max,max)` equal-all-0xFF verdict). `C4_FULL32_DIVSCRUB` remains
a DEFAULT-OFF escape (it is no longer needed and it perturbs the bitwise high-nibble decode).

## (c) THE FULL 11-OP + CMP FULL-RANGE BATTERY (`c4_min._full32_battery`)

Direct-seed STACK0=a, AX=b, ONE op step through `build_sparse("full")`, decode 32-bit AX;
DIV/MOD via the divmod token pipeline (`TPD.run_packed_divmod`, the full-32 path). Each op:
FULL edge grid (edges/pow2/byte-boundaries {0,1,2,2^16,2^31,2^32-1,byte-boundary,max shifts})
+ ≥1000 random 32-bit pairs. **EVERY op L-inf=0:**

| op | cases | L-inf | | op | cases | L-inf |
|----|------:|------:|-|----|------:|------:|
| ADD | 1660 | 0 | | AND | 1660 | 0 |
| SUB | 1660 | 0 | | OR  | 1660 | 0 |
| MUL | 1660 | 0 | | XOR | 1660 | 0 |
| DIV | 1660 | 0 | | SHL | 2080 | 0 |
| MOD | 1660 | 0 | | SHR | 2080 | 0 |
| EQ/NE/LT/GT/LE/GE | 1660 each | 0 | | | | |

Edge-only pass (deterministic, all 16 ops) = L-inf=0 on 660–1080 cases/op incl every
reported prior-frontier case.

## (d) DEFAULT FLIPPED to full-32-bit + reversible escape

`C4_FULL32_K` now DEFAULTS ON via `qwen_full_vm._FULL32_DEFAULT="1"` / `full32_enabled()`
(all gates route through it; the two lower-level modules — `nibble_bitwise`,
`nibble_pure_forward` — read the env with default `"1"` in lock-step). The reversible escape
`C4_FULL32_K=0` restores the 8-bit-fold golden build BYTE-IDENTICALLY.

- **default-on `_e2e_battery_916`** (no flag): 42/42 programs, 246/246 steps, 31/31 divmod,
  wide 10/10 + 400/400 random; 139 layers. (In-forward DIV OOR still diverges by design —
  the token pipeline carries full-32 DIV.)
- **default-on `_token_pipeline_whole_isa`**: **42/42 programs, 246/246 steps, 31/31 divmod,
  16/16 named + 400/400 random FULL-32 DIV/MOD**; per-token **d_model 460 ≤ 896**, FFN-hidden
  **1124 ≤ 4864**, ≤24 layers/token (cap 23 + 1 attn) — FIT MAINTAINED.
- **escape `C4_FULL32_K=0`**: `_e2e_battery_916` = 137 layers / inter 896, 42/42, 246/246 —
  the golden 8-bit-fold build, byte-identical to `fits05b-lean-base @ f4132def`.
- **coreutils vs `gcc -m32 -std=c90`** (real `Qwen2ForCausalLM`, vanilla harness, full-32
  default): **echo == gcc, seq == gcc** byte-exact. `wc` outputs `0 0 0` in BOTH the full-32
  AND the `C4_FULL32_K=0` configs → PRE-EXISTING stdin/READ-path issue, NOT a full-32
  regression (the transformer's per-op AX/PC is byte-exact vs its own reference in both).
- **golden Qwen model untouched**: `neural_vm/` (the golden compiler) has ZERO `C4_FULL32_K`
  references, so the default flip cannot change the golden `Qwen2ForCausalLM` weights.

## (e) NEW CORE U (nnz) — per-op split, full-32 default vs escape (`_measure_full32_coreU`)

| group | full32 default (ON) | escape (`C4_FULL32_K=0`) |
|-------|--------------------:|-------------------------:|
| divide (ls*) | 8,127 | 8,127 |
| MUL (schoolbook / narrow-direct) | 7,727 | 2,386 |
| add/sub (nibble ALU32 / 8-bit) | 6,275 | 0 (base 8-bit path) |
| shift (tight nibble / shift-via-mul) | 3,548 | 1,205 |
| bitwise (8-nibble compact / 16-nibble) | 2,756 | 5,428 |
| cmp (nibble cascade / scalar) | 523 | 91 |
| alu-other | 472 | 472 |
| base (fetch/decode/dispatch/mem) | 1,781 | 1,781 |
| **CORE U (block-spec FFN nnz)** | **31,209** | **19,490** |

Honest: the finish grew core U ~+1.0k vs the lean pass's 30,231 — the SHR fix trades the
~1,205-nnz shift-via-mul route for the ~3,548-nnz TIGHT arithmetic shifter (the tax for a
byte-exact, sign-aware, whole-range SHR that does NOT lean on the ~2^16-limited DIV).
Correctness-first per the directive. The escape build (19,490) is the leaner 8-bit-fold
golden. (This block-spec ledger excludes the ~1.3k attn+embed the lean report folded in.)

## (f) COLLATERAL (regression-clean)

- `clever_fp64_whole_runtime.py --div-battery --n 20000` → **DIV L-inf=0, MOD L-inf=0**.
- `clever_minflop_fp32_runtime.py --verify` → 31-op + 39-op syscall runtime FP32 byte-exact,
  zero fp64.
- `clever_fp32_fullops.py --verify` → all Doom ops fp32 byte-exact (no fp64/fp128).

## Flags (all reversible)

- `C4_FULL32_K` — master full-32-bit switch. **DEFAULT ON** (`_FULL32_DEFAULT`). `=0` = the
  reversible escape to the 8-bit-fold golden build. `C4_FULL32_K_VALUE` overrides K (1e13).
- `C4_BITWISE_COMPACT` — 8-nibble compact bitwise (rides `C4_FULL32_K` ON unless `=0`).
- `C4_FULL32_DIVSCRUB` — non-DIV divide-scratch scrub.  **FX-8 (2026-11-14): DEFAULT ON,
  SIGN-AGNOSTIC.**  The lean-era note "no longer needed" held only while the compact divide
  left POSITIVE `QF ~ +4.5e11` (the scrub's one-sided `silu(S·lane)` clear worked, and
  K=1e13 alone stayed inside the recompose envelope at 139 layers).  On the current build
  the divide leaves NEGATIVE `QF = −2.13e13` on the top-edge operand class: `silu(−large)`
  is exactly −0.0, so the one-sided scrub was silently DEAD, and the final RMSNorm
  attenuated the minimum-granularity nibble write (AX nibble0 = 1.0 of
  `0xFFFFFFFE^0xFFFFFFFF = 1`) to 0.420 < the 0.5 snap boundary → the full32 battery's
  one XOR edge row decoded 0.  The scrub now emits TWO units per lane (positive-down
  cancels a positive lane; negative-up + positive-down cancels a negative lane; S ==
  SILU_S exactly) and runs by default after `alu-ax-mux`; the escape is `=0` (reproduces
  the failing edge verbatim).  Gates: `_full32_battery` ALL ops L-inf=0 (XOR 1660/1660);
  `_e2e_battery_916` 42/42 + 246/246 + wide 10/10 + random 400/400.

## Test / measure entry points (this branch)

- `python -m c4_min._full32_battery [--edge-only] [--ops=OP,OP] [--n=N]` — the 11-op+CMP
  full-range L-inf gate.
- `python -m c4_min._measure_full32_coreU` (+ `C4_FULL32_K=0`) — the per-op core-U ledger.
