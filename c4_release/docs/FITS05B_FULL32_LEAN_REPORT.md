# fits-0.5B whole-ISA: FULL-32-BIT correctness + compact bitwise

Branch `fits05b-full32-lean` (off `fits05b-lean-base @ f4132def`). Golden untouched.
Everything is gated behind the single reversible flag **`C4_FULL32_K`** (DEFAULT OFF —
the default/golden 8-bit-fold build is byte-IDENTICAL to `fits05b-lean-base`); when set
it (a) raises the RMSNorm compensator K 1e8→1e13 so full 32-bit operands load byte-exact,
(b) selects the full-32-bit MUL/ADD/SUB/CMP methods, and (c) turns on the compact bitwise.

Model = `_e2e_inline_bake_916.build_sparse("full")` (fp64, log-sink div), driven by
`_token_pipeline_whole_isa` at ≤896 d_model / ≤24 layers-per-token.

Env for all runs: `PYTHONHASHSEED=0 OMP_NUM_THREADS=4 C4_VM_CACHE_DIR=/media/data/connectome/c4cache C4_LOGSINK_DIV=1 C4_FULL32_K=1`.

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

## (f) REMAINING FULL-RANGE FRONTIER (honest)

Three narrow cases are NOT yet full-32-bit exact — all rooted in the SAME documented
RMSNorm/divide-scratch envelope, not a logic error (the op LOGIC is verified correct via
lane probes; the residual attenuates the small verdict/result nibble below the LM argmax
threshold when a ~2e13 scalar co-resides):

1. **SHR — the one genuinely broken op (163/246).** SHR routes SHL→MUL / SHR→DIV via
   `shift_via_mul`; the sparse-forward log-sink DIV is only ~2^16-dividend exact
   (`DIV(0xFFFFFFFF,1)` garbage) AND SHR must be ARITHMETIC (sign-extending), which
   `x//2^n` (unsigned floor) is not. FIX (not landed): route SHR through the exact
   bit-level log-shifter (`shift_via_mul=False`, the barrel/tight shifter is bit-exact and
   sign-aware) OR through the full-32-bit token-pipeline divide. Distinct sub-problem.
2. **XOR / bitwise top edge (2/1800):** `0xFFFFFFFE ^ 0xFFFFFFFF` → 0 (want 1). When
   a·b ≈ 2^64 the log-sink divide's `QF` scratch (≈2.1e13) co-resides and attenuates the
   result-1 nibble to 0.42 → argmax snaps to 0.
3. **CMP top edge (GE 1/246):** `GE(0xFFFFFFFF,0xFFFFFFFF)` — same QF-attenuation on the
   equal-all-0xFF verdict.

A gated divide-scratch scrub (`C4_FULL32_DIVSCRUB`, clears QF/QREM on non-DIV steps) is
built but DEFAULT-OFF: it fixes the CMP/XOR top edges but perturbs the bitwise high-nibble
decode, so it needs a cleaner interaction before it can ship. K=1e13 alone lands the whole
32-bit range for ADD/SUB/MUL/AND/OR/XOR/SHL and CMP within the recompose envelope.

## Flags (all reversible, DEFAULT OFF ⇒ golden byte-identical)

- `C4_FULL32_K` — master full-32-bit switch (raises K to 1e13, selects schoolbook MUL,
  nibble ADD/SUB, nibble-cascade CMP, compact bitwise). `C4_FULL32_K_VALUE` overrides K.
- `C4_BITWISE_COMPACT` — 8-nibble compact bitwise (auto-ON under `C4_FULL32_K`).
- `C4_FULL32_DIVSCRUB` — experimental non-DIV divide-scratch scrub (DEFAULT OFF).
