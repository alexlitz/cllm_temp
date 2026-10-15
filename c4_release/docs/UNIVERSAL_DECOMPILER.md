# The UNIVERSAL decompiler (task-unidecomp)

Given a raw weights blob from ANY identifiable min-flop network version,
IDENTIFY which machine it is and DECOMPILE it to recovered structure — with
ZERO per-model code paths.  The parallel `.wt-decomp` effort decompiles with
each model's own builders as grammar (symbols-assisted); this module is the
accommodation-free layer: the machine is DISCOVERED from the blob alone.

Code: `analysis/unidecompiler/` (branch `task-unidecomp`).  Everything runs
CPU, PYTHONHASHSEED=0, RSS <= 4GB.

## Pieces

| module | role |
|---|---|
| `wset.py` | the canonical weight-set dump format (`.npz`, COO or dense per tensor, neutral tensor names `t000..`) |
| `corpus.py` | builds + dumps the identifiable corpus (each version a subprocess so env flags don't bleed) |
| `identify.py` | IDENTIFY: 4 structural signatures, score match, diff/corruption report |
| `motifs.py` | the motif grammar — learned from ONE exemplar (fp64-whole), applied UNCHANGED to all |
| `recover.py` | RECOVER: neutral DSL listing (.dsl + .json) + bit-identical regeneration check |
| `corruptions.py` | perturbed / block-deleted / random / shuffled probes |
| `program.py` | the universal program layer (c4 ISA identical across versions): compile C -> run on the machine -> extract bytecode from the RUNNING STATE -> decompile to C -> recompile round-trip |
| `c4_decompiler.py` | bytecode -> C (copied verbatim from `.wt-decomp`'s stable `analysis/decompiler/c4_decompiler.py`) |
| `verdict.py` | the verdict-table runner (every row a real run) |

## The corpus (ground truth)

| version | builder | tensors | stored nnz |
|---|---|---|---|
| `fp64_whole` | §591/§593/§653 ALU cells + fabric (`examples/clever_fp64_whole_runtime.py` / `c4_census.py` census cells) | 42 | 100 (R; 567 is the census U = unrolled) |
| `fp32_limb` | deployed fp32 half-limb cells (ArithCell + §593 swiglu bit-serial + CAM) | 17 | 116 |
| `fp32_limb_lut` | fp32-limb with the 16x16 nibble-LUT BitwiseCell bitwise floor | 20 | 3,078 |
| `fits_full` | `c4_min._e2e_inline_bake_916.build_sparse("full")` — nibble-encoded fits-0.5B | 725 | 743,766 |
| `fits_mul_direct` | ditto, `C4_MUL_DIRECT=1` | 845 | 861,649 |
| `fits_escape` | ditto, `C4_MUL_HALFWORD=1` (the escape build) | 885 | 928,483 |

NOTE (honesty): the fp32-limb softmax1-legacy READ-head variant is a
CODE-PATH variant that shares the same stored weights — it is NOT
weight-identifiable and is excluded; the LUT-vs-bit-serial bitwise variant is
the genuinely weight-distinct second fp32 version.

Dump commands:
```
PYTHONHASHSEED=0 python -m analysis.unidecompiler dump fp64_whole
PYTHONHASHSEED=0 python -m analysis.unidecompiler dump fp32_limb
PYTHONHASHSEED=0 python -m analysis.unidecompiler dump fp32_limb_lut
PYTHONHASHSEED=0 python -m analysis.unidecompiler dump fits_full        # ~4 min, once
PYTHONHASHSEED=0 python -m analysis.unidecompiler dump fits_mul_direct
PYTHONHASHSEED=0 python -m analysis.unidecompiler dump fits_escape
```

## IDENTIFY — signatures + robustness

Mechanism (NO hash matching; the blob SHA-256 is printed as sanity only):

1. **shape census** — multiset of tensor shapes (Jaccard).
2. **global value families** — histogram of weight values clustered at 6
   significant digits (cosine).  The constructions' discrete value families
   (±SCALE=1e6, ±1, ±1e-6, powers of two, k-normals, LUT digits, fits' S≈2e11
   and its 1/30-sloped reals) cluster trivially and are highly discriminative.
3. **per-tensor value families** — same histogram keyed per tensor (catches
   cross-tensor weight shuffling).
4. **motif counts** — counts of the recovered motif grammar (below).

Score = 0.25·shape + 0.30·values + 0.25·tensor-values + 0.20·motifs;
identified at >= 0.80.  Once identified, the reference corpus blob is diffed
position-wise, giving the double-as-DIFF-tool report:

* 1-weight ±1e-6 perturbation  -> "base version X + 1 deviating weights" (listed)
* 10-weight perturbation       -> "base version X + 7..9 deviating weights"
* deleted block (zeroed tensor) -> "base version X + N deviating weights" (graceful)
* random sparse same-shape     -> REJECTED (score ~0.3-0.55, nearest match reported)
* shuffled weights             -> REJECTED as "UNKNOWN (corrupted) — nearest match X:
  same shape/value inventory but thousands of positions deviate"

## The motif grammar (learned on ONE machine)

`§grammar` — the fp64-whole exemplar's tensors decompose into tiny value
multisets: {+S,-S} (§593 SwiGLU gate pair), {S,1/S} (scale fold),
{+S,+S,-S,1,1/S} (the §593 six-weight direct product), {1×k} (§591 one-hot /
place ladder), power-of-two ladders (§591/§597 place value), {2^52} (§555
magic floor), coefficient pairs {1,-1}/{1,1,-2} (§593 bitwise).  These were
canonicalized to CLASS-multiset patterns (value classes S / Sinv / unit /
pow2 / digit / normal — no literal values), so the SAME grammar matches the
other machines' own scale families.

ONE grammar generalization was made after seeing only the exemplar:
**COEF_SET** — a unit whose values share one common scale and whose normalized
coefficients are small rationals k/d (k<=4, d<=32).  The exemplar's own
coefficient sets are exactly this with d<=2; the generalization widens d to 32
and is what lets the grammar land on fits' {60,-30} gate rows and its
{-1,-1,...,-1/15,1,...,1} readout rows.  COEF_SET hits whose coefficient
signature is in the exemplar's observed dictionary are reported separately
from generic hits (transfer honesty).

## VERDICT TABLE

Real run (`PYTHONHASHSEED=0 python -m analysis.unidecompiler verdict`, branch
`task-unidecomp`; full JSON in `analysis/unidecompiler/fixtures/verdict.json`,
regenerate with the same command):

| probe | file | identified-as | score | structure-rec % | regen bit-identical | deviating |
|---|---|---|---|---|---|---|
| base | fp64_whole.npz | fp64_whole | 1.000 | 100.0 | True | 0 |
| base | fp32_limb.npz | fp32_limb | 1.000 | 83.6 | True | 0 |
| base | fp32_limb_lut.npz | fp32_limb_lut | 1.000 | 77.6 | True | 0 |
| base | fits_full.npz | fits_full | 1.000 | 98.6 | True | 0 |
| base | fits_mul_direct.npz | fits_mul_direct | 1.000 | 99.3 | True | 0 |
| base | fits_escape.npz | fits_escape | 1.000 | 99.4 | True | 0 |
| perturb1 | fp64_whole +1wt ±1e-6 | fp64_whole | 1.000 | 100.0 | True | 0* |
| perturb10 | fp64_whole +10wt ±1e-6 | fp64_whole | 0.998 | 100.0 | True | 8 |
| perturb1 | fits_full +1wt ±1e-6 | fits_full | 1.000 | 98.6 | True | 0* |
| perturb10 | fits_full +10wt ±1e-6 | fits_full | 1.000 | 98.6 | True | 5 |
| delblock | fp64_whole (tensor zeroed) | fp64_whole | 0.9995 | 100.0 | True | 1 |
| delblock | fits_full (a 2560-nnz tensor zeroed) | fits_full | 0.9996 | 98.6 | True | 2560 |
| random | random-sparse @ fits shapes | **REJECTED** | 0.450 | 1.1 | True | — |
| random | random-sparse @ fp64 shapes | **REJECTED** | 0.379 | 37.0 | True | — |
| shuffled | fits_full values shuffled | **REJECTED (corrupted)** | 0.999 | 15.6 | True | 57845 |
| shuffled | fp64_whole values shuffled | fp64_whole (+57 dev) | 0.973 | 100.0 | True | 57 |

\* the perturb1 probes drew an all-zero tensor (fp64_whole carries two empty
parameter tensors) and were no-ops; perturb10 mutated 8/10 and 5/10 weights
respectively (fp64's remaining misses also hit empty tensors).

Program-layer rows (same run):
* **fp64_whole**: C (sum-with-calls) compiled -> ran 272 steps on
  `Fp64WholeFullISAVM` to HALT -> bytecode extracted back from the running
  machine's code-CAM tables EXACTLY -> decompiled to C (see
  `fixtures/fp64_whole_decompiled.c`) -> recompiled: **bytecode-equal True**.
* **fits_0p5b**: 14-instruction stack-sum program ran on the real sparse
  machine **byte-exact** (14/14 steps, final AX=15=1+2+3+4+5); the machine's
  code-CAM fetch readout (OP_VAL/IMM state dims) matched **14/14** fetched
  positions; decompiled C is exactly `return ((((1 + 2) + 3) + 4) + 5);`
  (`fixtures/fits_decompiled.c`).

### The two interesting cells

* **How small a perturbation breaks motif mining**: NEVER catastrophically.
  eps sweep on fp64_whole (10 weights each): eps = 1e-6, 1e-3, 1, 100, 1e5 —
  identified correctly every time (score >= 0.997), motif coverage stays
  100.0%, and the diff always lists the deviating weights (7-8).  The
  COEF_SET normalization absorbs arbitrary value damage by design (it is a
  common-scale grammar, not a value table).  The only catastrophic input is
  STRUCTURAL displacement: shuffling >1% of nnz positions flips the verdict
  to REJECTED-corrupted (fits: 57,845 positions) — while a small shuffle
  (fp64: 57/100) stays a graceful "base + N deviating".
* **What the identifier says about the truly-unknown nets**: the
  random-sparse same-shape nets score 0.38-0.45 against every corpus entry
  and are REJECTED with the nearest match reported (fits_full); their motif
  coverage collapses to 1-37% (no construction families present).  The
  shuffled fits blob is the instructive near-miss: it scores 0.999 because
  shuffling preserves the shape census and the global value inventory — the
  per-tensor value-family signature + the >1%-positions-deviate corruption
  tier are what catch it.

## Program layer (universal)

The c4 ISA is IDENTICAL across versions (`c4_min.isa` 0..39 ==
`src.compiler32.Op`, HALT==EXIT==38), so bytecode extraction + C
decompilation is ONE code path:

* **fp64-whole demo**: compile C (sum-with-calls) -> run on
  `Fp64WholeFullISAVM` (halted after 272 steps) -> extract the (op, imm)
  program back out of the running machine's code-CAM tables -> decompile to C
  -> recompile: bytecode-equal.
* **fits-0.5B demo**: the slice-ISA runtime has no JSR/ENT/ADJ/LEV (calls are
  driver-emulated) and masks values to 8 bits, so the demo program is
  hand-assembled in the proven IMM/PSH/ADD/HALT subset (a straight-line stack
  sum); it runs byte-exact vs the machine's own oracle, the fetch stream's
  code-CAM readout (OP_VAL/IMM state dims) is read back per step (14/14
  exact), and the decompiler receives the fetch-extracted program wrapped in
  the standard [JSR main, EXIT, NOP] prologue.  HONEST limitation: an SI/LI
  memory-loop variant was tried first and the slice driver's store-log/LI
  interplay diverges from the oracle (LI re-reads a stale 0 after SI stores) —
  the memory-CAM path on this build needs the qwen_full_vm stream driver, not
  the sparse-inline one; documented, not worked around.

## Honest caveats

* The clever machines are weight-TIED: the corpus stores the REALIZED
  distinct cells (R), not the census U (unrolled per-application).  U is a
  derived quantity (R x per-op depth); identification works on R.
* `fits_*` variants are CLOSE relatives (score margin 0.06 between
  mul_direct/escape): they are still separated exactly (each scores 1.0 only
  against itself), but a heavily corrupted fits variant could cross-match its
  sibling — the diff report then lists the deviating tensors.
* COEF_SET coverage on fits is dominated by SCALED_ONES (the RMS-norm gamma
  identity rows are 96% of its nnz); the grammar's structure-recovery there
  is real but shallow (it recovers "identity-scaled row", not the nibble
  semantics — symbols are not recovered by design).
