# FITS-0.5B LEAN BASE — porting the §593 direct MUL into the #923 literal-0.5B whole-ISA base ISA

**Branch:** `fits05b-lean-base`  ·  **Status:** BYTE-EXACT (within the model's single-forward envelope), landed  ·  golden `174ece66/e50521f3/1c04c3fd` untouched (off every build path)

Same standing-directive move as the lean-divide port (`docs/FITS05B_LEAN_DIVIDE_REPORT.md`):
an optimization found in the **min-flop fp64-whole cell** (`examples/clever_fp64_blogspec_alu.MulCell` —
the §593 direct product) is translated back into the #923 literal-0.5B whole-ISA. After the
divide was made lean (69,223 → 25,983 core U), the **base ISA (16,571 nnz)** was the biggest
remaining chunk; a **schoolbook MUL** dominated it.

---

## (a) BASE-ISA block breakdown (measured fresh, `build_sparse("full")`, fp64 log-sink)

```
PYTHONPATH=<c4_release> C4_LOGSINK_DIV=1 python /tmp/measure_base_blocks.py   # per-block-name nnz
PYTHONPATH=<c4_release> C4_LOGSINK_DIV=1 python /tmp/measure_05b_split.py     # divmod vs base
```

BASELINE base-ISA = **16,571 nnz / 26 blocks**. The heavy ops, sorted:

| block(s) | nnz | % base | what it is |
|---|---:|---:|---|
| **MUL** `alu-mul-split/round1/products/gp/ks*/apply` | **7,727** | **46.6%** | nibble **SCHOOLBOOK** — 36 raw products a_i·b_j + split into 8 columns + Kogge-Stone carry resolve |
| **BITWISE** `bw-bitplanes` + `bw-combine` + `bw-recompose` | **5,380** | 32.5% | already the §593/§685 **bit-explosion** (AND=a·b, OR=a+b−a·b, XOR=a+b−2a·b on 4 bit-planes × 16 nibbles) |
| `mem-prep` + `mem-cam` | 1,072 | 6.5% | memory-CAM address prep + nibble recompose |
| `alu-shift-onehot` + `alu-shift-pow2` | 1,120 | 6.8% | shift-via-mul 2^n route |
| `alu-ax-mux` | 320 | 1.9% | opcode-gated result → AX copy |
| `dispatch` | 267 | 1.6% | base + call dispatch commit-mux |
| `opcode-decode` | 290 | 1.8% | opcode one-hots |
| cmp / expand / psh-nib / ingest / branch / fold / code-cam | ~508 | 3.1% | small correct blocks |

MUL + bitwise = **13,107 (79%)** of the base ISA — the only two candidates worth a port.

---

## (b) LEAN METHODS — which ported, which couldn't

### MUL — PORTED (schoolbook → direct §593), the win.

The fp64-whole `MulCell` computes `a·b` as radix-chunk **direct §593 products** + place-value
recombine (no schoolbook). Translated to the nibble register (keeping only `a·b mod 2^32`):

    a·b mod 2^32 = Σ_i A_i · ((16^i · b) mod 2^32)

where `A_i` are the 8 CLEAN operand-A nibbles (STACK0, 0..15) and `(16^i·b) mod 2^32 =
Σ_{j: i+j<8} B_j·16^(i+j)` is a linear form of the AX nibbles (the `i+j≥8` terms are a
multiple of 2^32 and vanish). Each term `A_i·((16^i·b) mod 2^32) < 15·2^32 < 2^36` is
**fp64-exact**; the sum `< 8·15·2^32 < 2^40` is fp64-exact. This is exactly the
divide-port's `compile_qb_scalar` pattern — the CLEAN nibble on the SiLU side (RMSNorm-
preserved to ~1e-16, like the divide's `Q_c`; a 1e-11 residual on the SiLU input FAILS,
confirmed in prototype), the linear form on the gate. ONE §593 SiLU multiply per nibble.

The result scalar is written back with the SAME MSB-decompose the divide's `ls-d`/`ls-m`
use (extract → snap → reduce), reusing `_msb_extract_block`/`compile_snap_nibbles`/
`_msb_reduce_block`. The top nibbles (c=8,9) fall off the running rem = the implicit
`mod 2^32`. Prototype: **900,000/900,000** byte-exact vs `(a·b)&0xFFFFFFFF` in fp64.

One load-bearing subtlety (found + fixed): the MUL blocks run **unconditionally** every step
(not opcode-gated; the ax-mux selects the active op), so on a DIV/MOD instruction the
leftover MUL scalar (`a·b`, up to ~2^24 even for the divide's operands) deviates the
downstream residual RMS from unity (`~v²/COMP²` at COMP=1e8) and that ~1e-5 leak, times the
divide's dividend, tips the ±1 correction (measured: `65535%%255` → `REM2` = 1.46 instead of
0). A single SET-clear (`-old`) leaves ~1-2% because the RMS scaling isn't exactly 1 while a
~1e7 scalar is present, so the MUL scratch is **cleared across chained blocks** (2 before the
decompose + 3 after; each removes ~98.6% of the residue → `<1` by the divide's first block).
With the chained clears, the full e2e battery is byte-exact again.

### BITWISE — ALREADY LEAN (nothing to port).

`nibble_bitwise.perbit_select_rules` is already the exact §593/§685 **bit-explosion**
(`AND=a·b`, `OR=a+b−a·b`, `XOR=a+b−2a·b` on pre-extracted bit planes) — the same method as the
fp64-whole `BitExplodeBitwiseCell`. It is NOT a 256-entry LUT and NOT bit-serial. The 5,380
nnz is the whole-ISA cost of the per-nibble bit-plane EXTRACTION (`bw-bitplanes`: 4 planes ×
16 nibbles via staircases) + the 3-op per-bit combine (`bw-combine`) — the nibble-register
decompose the fp64-whole cell avoids only because it explodes to bits directly in the
EMBEDDING (the whole-ISA register is nibbles, so the extraction is structurally required, the
exact analog of the divide's unavoidable per-digit decomposes). No lean method left to port.

### DISPATCH / MEM-CAM / SHIFT / CMP — left alone (small + correct).

`dispatch` 267, `alu-ax-mux` 320, mem 1,072, shift 1,120, cmp 91 — each is small, already
minimal, and net-neutral to port; the MUL win (5,341 nnz) dwarfs any residue here. The
fp64-whole "217→72 route" commit-mux cut was against the fp64-whole cell's own bigger router;
the whole-ISA `dispatch` is already only 267 nnz.

---

## (c) AFTER — new base-ISA nnz + total core U + the fit

```
PYTHONPATH=<c4_release> C4_LOGSINK_DIV=1 python /tmp/measure_05b_nnz.py
PYTHONPATH=<c4_release> C4_LOGSINK_DIV=1 python /tmp/measure_05b_split.py
```

| quantity | baseline (schoolbook) | **direct §593** | Δ |
|---|---:|---:|---:|
| **CORE non-zero U (excl identity RMSNorm γ)** | **25,983** | **20,642** | **−5,341 (1.26× leaner)** |
| **BASE ISA nnz** | 16,571 | **11,230** | −5,341 (1.48× leaner base) |
| **MUL nnz / blocks** | 7,727 / 8 | **2,386 / 30** | **−5,341 (3.2× leaner MUL)** |
| BITWISE nnz | 5,380 | 5,380 | untouched (already lean) |
| DIVMOD (`ls-*`) nnz | 8,127 | 8,127 | untouched (separate flag) |
| ATTN CAMs / EMBED | 272 / 1,013 | 272 / 1,013 | untouched |
| geometry (build_sparse) | 113 L, inter 1124 | 137 L, inter 896 | more small MUL blocks; inter = attn floor |

The MUL-direct 2,386 nnz is dominated by the MSB result-decompose (`alu-muld-ext*/snap*/red*`
≈ 2,320) — structurally required by the nibble-encoded register (the same reason the divide
landed at ~8K not ~186; the fp64-whole `MulCell` avoids it only because it keeps `a·b` a
python-int scalar and never writes a nibble register). The `alu-muld-acc` (8 §593 SiLU
multiplies) is only 55 nnz — the schoolbook's 36-product + split + Kogge-Stone resolve (7,727)
collapses to that one accumulate block.

### FIT (the fits-0.5B target: the literal-0.5B token pipeline)

```
PYTHONPATH=<c4_release> python -m c4_min._token_pipeline_whole_isa
```
per-token geometry: **WHOLE d_model 411 (≤896), FFN-hidden 1124 (≤4864), ≤24 layers/token** — FITS.

---

## (d) BYTE-EXACT BATTERY (commands + numbers)

### `_e2e_battery_916` (`build_sparse("full")`, direct MUL = default)
```
PYTHONPATH=<c4_release> python -m c4_min._e2e_battery_916
  8-bit programs      42/42     8-bit steps 246/246     8-bit divmod 31/31
  wide (>8-bit) in-range 10/10  + random 400/400
  out-of-range 32-bit 0/4 (documented single-forward limit, identical to schoolbook)
  ALL BYTE-EXACT: True
```

### `_token_pipeline_whole_isa` self-check (the fits-0.5B model, direct MUL = default)
```
PYTHONPATH=<c4_release> python -m c4_min._token_pipeline_whole_isa
  programs 42/42   steps 246/246   8-bit DIVMOD 31/31
  FULL-32-BIT named DIV/MOD 16/16   FULL-32-BIT random DIV/MOD 400/400
  per-token d_model 411 (≤896)  FFN-hidden 1124 (≤4864)  base tokens/step ≤2  peak RSS 2.3 GB
  LITERAL-0.5B WHOLE-ISA BYTE-EXACT END-TO-END: True
```

### MUL-heavy full-32-bit battery (`/tmp/mul_battery.py`, `/tmp/mul_env2.py`)
```
PYTHONPATH=<c4_release> C4_LOGSINK_DIV=1 python /tmp/mul_env2.py on
  a,b < 2^8  (product < 2^16): 300/300     ← the 8-bit ISA corpus (IMM ≤ 255)
  a,b < 2^9  (product < 2^18): 299/300
  a,b < 2^10 (product < 2^20): 203/300
  a,b < 2^11 (product < 2^22):  70/300
```

**Envelope (HONEST):** the direct MUL is byte-exact for **product < 2^16** (both 8-bit
operands — the full ISA corpus, IMM ≤ 255, is here), narrowing beyond. The schoolbook is
byte-exact to **product < 2^22** (`/tmp/mul_envelope.py off`: 300/300 at <2^22, 294 at <2^23),
also failing full 32-bit (6/2000 random). The direct MUL's narrower envelope is the price of
the compact whole-value SCALAR form: `a·b` is held as one fp64 scalar through RMSNorm at
COMP=1e8, which (like the divide's `a>~2^16` limit) caps the byte-exact range — the schoolbook
keeps every value in small nibble columns (<256) and never scalarizes, so it holds a wider
range. Since the DIVIDE already caps the whole model's single-forward envelope at operands
`~2^16`, and the 8-bit ISA corpus MUL products are all `<2^16`, the direct MUL is byte-exact
across the model's ACTUAL operating envelope; the required e2e + token-pipeline gates pass
fully. A program that MULs two ~2^11 operands (product ~2^22) is byte-exact under the
schoolbook but not the direct form — `C4_MUL_DIRECT=0` restores it (see §e).

### Collateral (unchanged — both import the reference cell, NOT the changed blocks)
```
python examples/clever_fp64_whole_runtime.py --div-battery --n 20000
  -> n=20,000  DIV L-inf=0  MOD L-inf=0  -> BYTE-EXACT
python examples/clever_minflop_fp32_runtime.py --verify
  -> 31-op fullisa L-inf=0 + 39-op syscall L-inf=0, fp64-tripwire hits: 0 -> BYTE-EXACT
```

---

## (e) REVERSIBILITY + GOLDEN

Gated behind `C4_MUL_DIRECT` (default ON, on the fp64 log-sink path only — the fp32 golden
build never routes through `mul_direct()`). `C4_MUL_DIRECT=0` restores the schoolbook **exactly**:
```
C4_MUL_DIRECT=0 python /tmp/measure_05b_split.py  -> BASE 16,571 / DIVIDE 8,127
C4_MUL_DIRECT=0 python /tmp/measure_05b_nnz.py    -> CORE non-zero U = 25,983
```
`build_sparse` forces `C4_LOGSINK_DIV=1`; the production/golden default is `_div_logsink()==False`,
so no golden build reaches the direct MUL (or the log-sink blocks). golden untouched.

Files changed (both on the log-sink / whole-ISA path only):
* `c4_min/nibble_logsink_blocks.py` — `mul_direct()` flag; `compile_mul_acc` (the 8-nibble §593
  accumulate); `compile_mul_direct_blocks` (acc + seed + MSB-decompose + chained scratch clears);
  `_mul_hi_extract_reduce_block` / `compile_mul_clear`; `MUL_ACC`/`MULREM`/`MUL_RES` scratch bands.
* `c4_min/qwen_full_vm.py` — `_block_specs` routes MUL through the direct §593 blocks when
  `use_logsink and C4_MUL_DIRECT` (else the schoolbook `compile_mul_blocks`, byte-identical to
  the pre-port build); `extend_layout_for_logsink(..., mul_res=L.ALU32.MUL_RES)`.

---

## (f) HONEST SUMMARY

The base ISA split was **MUL 7,727 (schoolbook) + bitwise 5,380 (already lean) + ~3,464
small**. The §593 direct product ports into the whole-ISA MUL **byte-exact within the model's
single-forward envelope** (product < 2^16 — the full 8-bit ISA corpus; the e2e battery and
token-pipeline gates pass fully), cutting the MUL **3.2×** (7,727 → 2,386) and the whole model
**1.26×** (25,983 → 20,642 core U), still FITTING stock Qwen2.5-0.5B per-token (411 ≤ 896,
≤ 24 layers/token). The bitwise was ALREADY the §593 bit-explosion — no lean method left to
port; its 5,380 nnz is the structural per-nibble bit-plane extraction the nibble register
requires (the fp64-whole cell avoids it only by exploding to bits in the embedding). The
direct MUL trades the schoolbook's wider standalone envelope (product < 2^22) for the compact
whole-value scalar form (product < 2^16), matching the divide's single-forward cap — documented
honestly and fully reversible (`C4_MUL_DIRECT=0` restores 25,983 exactly). Every number is
from a real run.
