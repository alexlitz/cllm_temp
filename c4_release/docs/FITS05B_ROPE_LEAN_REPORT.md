# fits-0.5B whole-ISA: LEANER (full-32-bit) + RoPE/normal-softmax attention

Branch `fits05b-rope-lean` (off `minflop-canonical @ b63ac1e7`, which already made
full-32-bit the DEFAULT — see `docs/FITS05B_FULL32_LEAN_REPORT.md`). Golden untouched.

Env for all runs:
`PYTHONHASHSEED=0 OMP_NUM_THREADS=4 C4_VM_CACHE_DIR=/media/data/connectome/c4cache C4_LOGSINK_DIV=1`
(full-32-bit is the default; `C4_FULL32_K=0` restores the 8-bit-fold golden build).

Two goals, correctness-first: FULL-32-BIT byte-exactness (L-inf=0 over the whole 32-bit
range) is the NON-NEGOTIABLE gate for every op; leanness is secondary.

---

## GOAL 1 — SMALLER, staying FULL-32-BIT  (committed first)

### (a) ADD/SUB — SHARED floor staircases in the per-byte carry chain (`C4_ADDSUB_LEAN`, default ON)

The per-byte ADD/SUB block extracts, from the byte-sum `s = A_i + B_i + carry_in`
(`s in [0,511]`): the low nibble `s mod 16`, the high nibble `floor(s/16) mod 16`, and
the carry-out `[s >= 256]`. The prior form computed `floor(s/16)` (a **kmax=32**
staircase, since `s <= 511`) TWICE — once as `-16*floor` for the low nibble, once as
`+floor` for the high nibble — plus `floor(s/256)` (kmax=2) for the high nibble on top of
a SEPARATE `[s>=256]` for the carry.

The lean form emits each floor ONCE and routes it to both destinations via the existing
two-destination staircase (`_floor_div_pow2`):

- `floor(s/16)` (kmax=32) -> `-16` into the low nibble AND `+1` into the high nibble.
- `floor(s/256)` (kmax=1, since `s < 512` so the floor is `{0,1}`) -> `+1` into the
  carry-out AND `-16` into the high nibble.

**Byte-IDENTICAL result** (same integer floors, materialised once). It removes one
kmax=32 staircase + one kmax=1 staircase + the redundant kmax=2 per byte block.

### (b) MUL split — kmax=14 (`C4_ADDSUB_LEAN`, byte-identical)

The nibble schoolbook's split block splits each of the 36 nibble products `p = a_i*b_j`
(`p <= 15*15 = 225`) into `p mod 16` + `16*floor(p/16)`. Since `floor(225/16) = 14`, the
`k=15` threshold (`p >= 240`) can NEVER fire, so the split needs only **kmax=14** — the
k=15 threshold is dropped byte-identically (still the safe 15 under `C4_ADDSUB_LEAN=0`).

### (c) byte x byte schoolbook MUL — BUILT + verified, but NOT leaner (`C4_MUL_BYTE_SCHOOLBOOK`, default OFF)

The task-prescribed byte x byte schoolbook was implemented and is **byte-exact over the
full 32-bit range** (960/960 L-inf=0, products up to 2^64 mod 2^32): 10 BYTE partial
products `A_i*B_j` (i+j<4, each `<= 255*255 = 65025`, a single fp64 scalar `< 2^17` held
exactly under `NORM_K=1e13`), each split into its (up to 4) NIBBLES with a RUNNING-
REMAINDER sharp MSB extract (15 units/nibble, product-magnitude-independent — the extract
tests `rem >= k*16^c`, NOT a floor staircase as tall as the product), ADDED into the SAME
8-nibble carry-save columns (`a.MCOL`, measured max 96 < 256) the nibble schoolbook fills,
then settled by the SAME Kogge-Stone resolve.

**HONEST result: it is NOT leaner** — ~**7,745** nnz vs the nibble schoolbook's **7,383**
(post-kmax=14). Root cause: splitting a BYTE product (`<= 65025`) into result nibbles costs
the SAME total sharp-threshold staircase work as the finer NIBBLE products already carry
for free, so "fewer partial products" does not reduce the dominant nnz (the split). A
single-scalar place-value accumulator (the `< 2^40` §593 direct form) was ALSO tried and
**REFUTED**: even in fp64 it is NOT byte-exact (303/960, the `~2^40` scratch scalar
perturbs the shared residual RMS -> e.g. `1*0x80000000 -> 0x800000bc`), confirming the
column scalars MUST stay small (the task's `< 2^17` intent). Per the honesty rule, the
**nibble schoolbook stays the leaner default**; the byte x byte schoolbook is kept behind
`C4_MUL_BYTE_SCHOOLBOOK=1` as a verified-correct alternative (bands allocated LAST + only
when ON, so the default layout is byte-identical).

### (d) NEW CORE U — per-op split (`_measure_full32_coreU`, real build)

| group | before (`b63ac1e7`) | after (lean) | Δ |
|-------|--------------------:|-------------:|---|
| divide (ls*) | 8,127 | 8,127 | 0 |
| MUL (nibble schoolbook, kmax=14) | 7,727 | 7,383 | **-344** |
| add/sub (shared floor staircases) | 6,275 | 3,675 | **-2,600** |
| bitwise | 2,756 | 2,756 | 0 |
| shift (tight nibble) | 3,548 | 3,548 | 0 |
| cmp | 523 | 523 | 0 |
| alu-other | 472 | 472 | 0 |
| base | 1,781 | 1,781 | 0 |
| **CORE U** | **31,209** | **28,265** | **-2,944** |

`C4_ADDSUB_LEAN=0` restores exactly **31,209 U** (add/sub 6,275, MUL 7,727) — a clean
reversible escape, byte-identical layout. `C4_FULL32_K=0` restores the golden 8-bit-fold
build unchanged at **19,490 U** (my flags gate on full32/addsub_lean, so the golden path
is untouched).

### (e) FULL-32-BIT byte-exact gate — ALL 11 ops + 6 CMP L-inf=0 (`_full32_battery`)

Direct-seed STACK0=a / AX=b, ONE op through `build_sparse("full")`, decode 32-bit AX;
DIV/MOD via the divmod token pipeline. FULL edge grid + randoms. **EVERY op L-inf=0:**

| op | cases | L-inf | | op | cases | L-inf |
|----|------:|------:|-|----|------:|------:|
| ADD | 1160 | 0 | | AND | 660 | 0 |
| SUB | 1160 | 0 | | OR  | 660 | 0 |
| MUL | 960  | 0 | | XOR | 660 | 0 |
| DIV | 1060 | 0 | | SHL | 1080 | 0 |
| MOD | 1060 | 0 | | SHR | 1080 | 0 |
| EQ/NE/LT/GT/LE/GE | 660 each | 0 | | | | |

### (f) higher-level + collateral gates (Goal 1)

- `_e2e_battery_916`: **42/42 programs, 246/246 steps, 31/31 divmod, wide 10/10 + 400/400
  random** byte-exact. (In-forward DIV OOR still diverges by design — the token pipeline
  carries full-32 DIV.)
- `_token_pipeline_whole_isa`: per-token **d_model 460 <= 896**, **FFN-hidden 1052 <=
  4864** (down from 1124 — the leaner blocks shrank the widest block), **<=24 layers/token**.
- `clever_fp64_whole_runtime.py --div-battery --n 20000`: **DIV L-inf=0, MOD L-inf=0**.
- `clever_minflop_fp32_runtime.py --verify`: whole 39-op runtime FP32 byte-exact, zero fp64.

---

## GOAL 2 — softmax1+ALiBi -> RoPE + normal-softmax
