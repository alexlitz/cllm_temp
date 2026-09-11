# FITS-0.5B LEAN DIVIDE — porting the §653 whole-value log-sink divide into the #923 literal-0.5B whole-ISA pipeline

**Branch:** `fits05b-lean-div`  ·  **Status:** BYTE-EXACT, landed  ·  golden `174ece66/e50521f3/1c04c3fd` untouched (off every build path)

The standing-directive move: an optimization found in the **min-flop fp64-whole cell**
(`examples/clever_fp64_blogspec_alu.DivModCell` / `c4_min/nibble_logsink_div.div_logsink`)
— a compact §653 WHOLE-VALUE log-sink divide — is translated back into the #923
literal-0.5B whole-ISA divmod, which was carrying a 74%-of-FFN digit-recurrence divide.

---

## (a) BASELINE (this branch, measured fresh)

`build_sparse("full")` = `_e2e_inline_bake_916.build_sparse` (fp64, `div_logsink=True`),
the model the task measures. Commands + numbers:

```
PYTHONPATH=<c4_release> python /tmp/measure_05b_nnz.py     # CORE U + geometry
PYTHONPATH=<c4_release> python /tmp/measure_05b_split.py   # divmod vs base FFN split
```

| quantity | baseline (schoolbook) |
|---|---|
| CORE non-zero U (excl identity RMSNorm γ) | **69,223** |
| FFN nnz | 67,938 (gate 32,919 + up 16,535 + down 18,484) |
| ATTN CAMs / EMBED | 272 / 1,013 |
| **DIVMOD (`ls-*`) blocks / nnz** | **127 blocks / 51,367 nnz (74% of FFN)** |
| BASE ISA blocks / nnz | 26 / 16,571 |
| geometry | n_layers 153, hidden 2624, intermediate 2422, dtype fp64, attn_layers [0,1,4,24] |

Divmod nnz breakdown (schoolbook, digit-recurrence, per DIV): the schoolbook `q·b`
(`ls-qb-*` products/split/3×carry/recombine ≈ 16.3k) runs TWICE (once + once in the
FP32-reciprocal REFINE re-decompose `ls-refine`/`ls-r-*`/`ls2-*`), plus four MSB-first
per-digit decomposes (`ls-q`, `ls-r`, `ls-d`, `ls-m`).

**Byte-exact confirmation (baseline, schoolbook):** `python -m c4_min._e2e_battery_916`
→ 42/42 programs, 246/246 steps, 31/31 divmod-boundary, 10/10 wide + 400/400 random
wide-in-range. `python -m c4_min._token_pipeline_whole_isa` (token-pipeline self-check)
→ all named programs + DIVMOD boundary + 16/16 full-32-bit named PASS; per-token geometry
WHOLE d_model 411 (≤896), FFN-hidden 2422 (≤4864), ≤24 layers/token.

---

## (b) VALUE-REPRESENTATION FINDING (the crux) — whole scalar vs digit-encoded

The whole-ISA register value is **NIBBLE / DIGIT-ENCODED**, not a whole fp64 scalar:
`a` lives as 8×4-bit nibbles in the `STACK0` band, `b` in `AX`, and the DIV/MOD result
is written as 8 nibbles into `DIV_RES`/`MOD_RES` (the ax-mux reads those). Nibble→scalar
is a linear place-value sum `Σ 16^j·d_j` (exact); scalar→nibble is the per-digit MSB
decompose.

The fp64-whole cell operates on **whole fp64 scalars end-to-end** (`q` is one scalar) and
never has to decompose to nibbles, so its census (~186 nnz) counts only the reciprocal
cell. In the whole-ISA the compact divide is **portable byte-exact BUT three per-digit
decomposes are unavoidable** because the register is nibble-encoded:

* `ls-q` — floor of the quotient estimate `QF = a·(1/b)` → clean quotient nibbles (the
  byte-exact large-scalar floor mechanism in this FFN framework),
* `ls-d` — corrected quotient `QSC2` → `DIV_RES` nibbles (AX writeback),
* `ls-m` — corrected remainder `REM2` → `MOD_RES` nibbles (AX writeback).

Everything ELSE the schoolbook pays for — the schoolbook `q·b` (16.3k) and the REFINE
re-decompose (16.3k + 8.2k) — **is eliminated**: with the fp64 softmax1-sink reciprocal
+ 2 Newton steps, `q0 = floor(a·r)` is within ±1 of `a//b` (measured 100,000/100,000,
worst |err| = 0), so the true product `q·b ≤ a+b < 2^33` is EXACTLY representable in fp64.
Therefore `q·b` is a **single fp64 SiLU multiply** (`silu(S·q)·b/S`), not a schoolbook,
and a single ±1 correction (no refine) is exact. This is exactly the
`DivModCell`/`div_logsink` whole-value form: reciprocal-sink → `qf=a·r` → §555 floor →
`q·b` → ±1 → `r = a − q·b`.

**One subtlety that IS load-bearing** (found + fixed): in the SINGLE-forward model the
FFN input is RMSNorm-normalised (≈identity only at `K_DIV`), so a quotient-scale scalar
`QSC2` (~2^15..2^32) leaks a ~1e-9 residual through RMSNorm (e.g. `65535/2` → QSC2 =
32766.9999…). The original result-decompose seeds `QSC2 − 0.5`, which rounds that DOWN by
one (measured: `60000/7`→8570, `65535/2`→32766). Fix: seed the whole-value result
decompose at **offset 0** and let the low-nibble round-to-nearest extract (`[rem ≥ k−0.5]`)
snap `N−ε → N` — byte-exact for both the ε-clean whole-value scalars and the
exactly-integer token-pipeline scalars. (The schoolbook avoided this by producing
clean-integer `QSC2` from carry-normalised nibble columns; the whole-value form forms it
as a scalar, so it needs the offset-0 snap.)

---

## (c) WHAT CHANGED (all gated; base ISA + cells + golden untouched)

* `c4_min/nibble_logsink_blocks.py`
  * `compile_qsc_from_q` — `QSC = Σ Q_c·16^c` (recombine the decomposed quotient nibbles).
  * `compile_qb_scalar` — `QB = q·b` as `Σ_c Q_c·(16^c·b)` via 8 fp64 SiLU multiplies
    reading the CLEAN quotient nibbles (RMSNorm-exact), replacing the ~16.3k-nnz schoolbook.
  * `compile_logsink_blocks(..., compact=None)` — default COMPACT (env
    `C4_DIVMOD_SCHOOLBOOK=1` restores the digit-recurrence schoolbook+refine). Compact path
    = `bm1 → recip-attn → 2 Newton → qf → q-seed → ls-q decompose → qsc → qb → rem →
    correct → ls-d/ls-m decompose (offset 0) → finalize`. No schoolbook, no refine.
* `c4_min/_token_pipeline_divmod.py`
  * `build_compact_whole_value_divmod_blocks(L)` — the compact whole-value block list on
    the compact 896-dim `TPLayout` (host-seeded exact reciprocal; `RECIP2 := RECIP`, skip
    Newton). Result decompose at offset 0. (`build_parallel_divmod_blocks` schoolbook form
    kept for the escape hatch.)
* `c4_min/_token_pipeline_whole_isa.py`
  * The divmod token pipeline defaults to the compact builder (`C4_DIVMOD_SCHOOLBOOK=1`
    falls back to schoolbook).

`build_sparse` forces `C4_LOGSINK_DIV=1`; the production/golden default is
`_div_logsink()==False` (fp32 radix-16 / long-division divide), so **no golden build ever
reaches `compile_logsink_blocks`** — the change is entirely on the log-sink / whole-ISA path.

---

## (d) AFTER — byte-exact battery + new nnz + fit

### `build_sparse("full")` (the task's measurement; compact = default)

```
PYTHONPATH=<c4_release> python /tmp/measure_05b_nnz.py
PYTHONPATH=<c4_release> python /tmp/measure_05b_split.py
PYTHONPATH=<c4_release> python -m c4_min._e2e_battery_916
```

| quantity | baseline | **compact** | Δ |
|---|---|---|---|
| CORE non-zero U | 69,223 | **25,983** | **2.66× leaner** |
| DIVMOD nnz / blocks | 51,367 / 127 | **8,127 / 87** | **6.3× leaner divide** |
| BASE ISA nnz | 16,571 | 16,571 | untouched |
| ATTN / EMBED | 272 / 1,013 | 272 / 1,013 | untouched |
| geometry | 153 L, inter 2422 | 113 L, inter 1124 | shallower + narrower |

Byte-exact (`_e2e_battery_916`, single-forward with the REAL softmax1-sink reciprocal):
* 8-bit programs **42/42**, steps **246/246**, divmod-boundary **31/31**
* wide (>8-bit) in-range **10/10** + random **400/400**
* out-of-range 32-bit still diverges (documented pre-existing single-forward limit, identical to schoolbook)

### Token pipeline — the model that FITS stock Qwen2.5-0.5B (compact = default)

```
PYTHONPATH=<c4_release> python /tmp/verify_pipeline_compact.py   # NR=300
PYTHONPATH=<c4_release> python /tmp/test_compact_div.py          # NR=1000
```

* per-token geometry: **WHOLE d_model 411 (≤896), FFN-hidden 1124 (≤4864), ≤24 layers/token** — FITS
* divmod: **83 blocks, 7,115 nnz** (was 126 blocks / 50,393 schoolbook), tokens/DIV **4** (was 6)
* programs **42/42**, divmod-boundary **31/31**, full-32-bit named **16/16**, full-32-bit
  random **600/600** (300 pairs) — and the standalone compact divmod **23/23 named +
  2000/2000 random** (1000 pairs). peak RSS ≈ 2.3 GB.

The remaining ~8.1k (single-forward) / ~7.1k (pipeline) divmod nnz is dominated by the
three unavoidable per-digit decomposes (`ls-q` ≈ 2.3k, `ls-d` ≈ 2.07k, `ls-m` ≈ 2.07k) —
structurally required by the nibble-encoded register. The ~17k aspirational headline
assumed the fp64-whole cell's ~186-nnz reciprocal census, which does NOT include the
scalar→nibble decompose the whole-ISA needs (the fp64-whole cell keeps `q` a scalar).

---

## (e) COLLATERAL (unchanged; both import the reference, NOT the changed blocks file)

```
python examples/clever_fp64_whole_runtime.py --div-battery --n 20000
  -> n=20,000  DIV L-inf=0  MOD L-inf=0  -> BYTE-EXACT
python examples/clever_minflop_fp32_runtime.py --verify
  -> 31-op fullisa L-inf=0 + 39-op syscall L-inf=0, fp64-tripwire hits: 0 -> BYTE-EXACT
```

---

## (f) HONEST SUMMARY

The compact §653 whole-value log-sink divide ports into the whole-ISA divmod **byte-exact**
in both the single-forward `build_sparse("full")` model and the literal-0.5B token pipeline,
cutting the divide **6.3×** (51,367 → 8,127 nnz) and the whole model **2.66×** (69,223 →
25,983 core U), while still FITTING stock Qwen2.5-0.5B per-token (≤896 / ≤24). It does NOT
reach the ~17k aspirational floor: the whole-ISA register is nibble-encoded, so three
scalar→nibble per-digit decomposes are structurally unavoidable (the fp64-whole cell avoids
them only because it carries `q` as a whole scalar and never writes a nibble register). Every
number is from a real run; the change is fully gated (`C4_DIVMOD_SCHOOLBOOK=1` restores the
69,223 baseline exactly) and off the golden build path.
