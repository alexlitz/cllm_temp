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

### FINDING: the #923 pipeline is ALREADY RoPE + normal-softmax (conversion pre-completed)

Auditing the #923 pipeline (`_e2e_inline_bake_916.build_sparse` + `qwen_full_vm`) on
`minflop-canonical @ b63ac1e7` shows the softmax1+ALiBi -> RoPE conversion this goal
describes **was already completed** on this line. The pipeline's attention forward
(`SparseLeanVM._attn`) is:

```
q = self._apply_rope(q, cos_q, sin_q);  k = self._apply_rope(k, cos_q, sin_q)
scores = matmul(q, K^T) * head_dim**-0.5      # standard scale, NOT softmax1
attn   = torch.softmax(scores, dim=-1)        # PLAIN softmax, NOT (1 + Σ)
```

There is **NO ALiBi slope and NO softmax1 op** anywhere in the pipeline forward or the
baked `_StubAttn` (`grep` clean). The four CAMs the goal names are all baked FOR this
RoPE + normal-softmax forward, using the PROVEN construction from
`docs/FP32_ROPE_HEAD_REPORT.md` / `SOFTMAX_ROPE_CONVERSION_REPORT.md`:

- **`_bake_register_cam`** — content match on the SLOW (near-identity) RoPE lanes
  (`_rope_lane_pair(slow=True)`, θ high enough that the content dot is position-invariant
  = "RoPE handling (b)"), recency on the FAST lane, a query-exclusion penalty so a head
  only attends register tokens (`IS_TOK`), value copies the register nibbles.
- **`_bake_code_cam`** — address-keyed instruction fetch (`CODE_KEY_BIN` == PC) on the
  slow lanes + a bias lane so a NON-exact match sinks below the BOS 0-logit sink + a
  fetch-enable gate; value copies op/imm.
- **`_bake_memory_cam`** — per-bit address agreement on the slow lanes, `-hamming` score
  with a load*store bias so an exact match is `+MATCH > 0` (above the BOS sink) and any
  mismatch / non-load / non-store row is `<= 0`; RoPE recency (fast lane) breaks
  same-address re-store ties (latest-write-wins). Explicitly documented "SINK-CLEAN under
  PLAIN Qwen softmax… the BOS sink is a REAL token at logit 0".
- **`bake_recip_sink_cam`** (the ONE with "softmax1" in its NAME) — the DIV/MOD reciprocal
  `1/b`. Its `1/(1 + Σ_j 16^j·d_j)` IS softmax1's denominator, but it is realised via a
  **REAL BOS/sink row at logit 0 under NORMAL softmax** (sink `exp(0)=1` is the `1+`; the
  8 log-key rows are the `Σ`; every other row is pushed to `-P^2`). This is exactly the
  proven `normal-softmax + BOS-sink == softmax1` equivalence — no literal softmax1 op runs.

So RoPE + normal-softmax is **already the default and the SOLE path** for the pipeline;
there is no softmax1+ALiBi pipeline forward to keep behind a flag. The `C4_ATTN_LEGACY`
softmax1+ALiBi legacy head exists ONLY in the SEPARATE min-flop *runtime* READ head
(`nibble_io_position`, gated by its own `C4_ATTN_LEGACY`), not in the #923 pipeline.

### What this goal delivered

- **Verified** each of the 4 CAMs byte-exact under the RoPE + normal-softmax forward on
  the REAL assembled model (`c4_min/_rope_cam_verify.py`):
  - `[1]` forward asserted RoPE + plain `torch.softmax`, no ALiBi/softmax1: **True**.
  - `[2]` register CAM: SP/BP/STACK0 reconstruction over the full 32-bit range, **3/3**.
  - `[3]` code + memory CAM (multi-op corpus incl branches (code fetch) + LI/SI): **11/11**.
  - `[4]` memory CAM latest-write-wins (SI;SI same addr;LI): **OK** (== `isa.interpret`).
  - `[5]` recip-sink CAM (DIV via the 1/b BOS sink), 6 cases: **6/6**.
  - **ALL 4 CAMs RoPE + normal-softmax byte-exact: True.**
- **`C4_ATTN_LEGACY` for the pipeline**: since there is no softmax1+ALiBi pipeline forward
  to fall back to, the verifier REJECTS `C4_ATTN_LEGACY=1` with a clear message (rather
  than silently ignoring it) — documenting that RoPE + normal softmax is the sole pipeline
  path. (`PYTHONHASHSEED=0 ... C4_ATTN_LEGACY=1 python -m c4_min._rope_cam_verify` ->
  `SystemExit` with the explanation.)
- The Goal-1 gates (42/42 programs, all ops L-inf=0) are themselves end-to-end evidence:
  every one runs THROUGH these 4 RoPE + normal-softmax CAMs.

### Honest status

No CAM needed converting — all four were already RoPE + normal-softmax and byte-exact.
Nothing is left on softmax1+ALiBi in the pipeline. (Had a CAM required conversion, per the
brief it would have been converted with the proven construction — BOS 0-logit sink, Δ≈40
logit sharpness, θ_k slow/fast lane split, address dims fully rotated on the slow lanes —
and any that could not convert byte-exact would have been left on softmax1 behind the flag
and reported. None were in that state.)

---

## APPENDIX — flags + entry points (this branch)

- `C4_ADDSUB_LEAN` (default ON) — shared-staircase ADD/SUB carry chain + MUL split
  kmax=14. `=0` -> the two-separate-staircase form (byte-identical, 31,209 U).
- `C4_MUL_BYTE_SCHOOLBOOK` (default OFF) — the verified-but-not-leaner byte x byte MUL.
- `C4_FULL32_K` (default ON) — the master full-32-bit switch (`=0` = golden 8-bit escape).
- `C4_ATTN_LEGACY` — softmax1+ALiBi legacy READ head (min-flop RUNTIME only; the #923
  pipeline REJECTS it — RoPE + normal softmax is the sole pipeline path).
- `python -m c4_min._full32_battery [--edge-only] [--ops=..] [--n=N]` — 11-op + CMP L-inf.
- `python -m c4_min._measure_full32_coreU [C4_ADDSUB_LEAN=0]` — per-op core-U ledger.
- `python -m c4_min._rope_cam_verify` — the 4-CAM RoPE + normal-softmax byte-exact verify.

## Commits

- GOAL 1: `aad5fc5a` — leaner full-32-bit ADD/SUB + MUL split (byte-identical), core U
  31,209 -> 28,265.
- GOAL 2: this commit — `_rope_cam_verify` + report (the pipeline was already RoPE +
  normal-softmax; verified byte-exact, no conversion needed).

Golden `174ece66 / e50521f3 / 1c04c3fd` untouched.

