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

See `verdict.py` output (below is filled from the real run; regenerate with
`python -m analysis.unidecompiler verdict`):

<!-- VERDICT_TABLE -->

## Program layer (universal)

The c4 ISA is IDENTICAL across versions (`c4_min.isa` 0..39 ==
`src.compiler32.Op`, HALT==EXIT==38), so bytecode extraction + C
decompilation is ONE code path:

* **fp64-whole demo**: compile C (sum-with-calls) -> run on
  `Fp64WholeFullISAVM` (halted after 272 steps) -> extract the (op, imm)
  program back out of the running machine's code-CAM tables -> decompile to C
  -> recompile: bytecode-equal.
* **fits-0.5B demo**: the slice-ISA runtime has no JSR/ENT (calls are
  driver-emulated), so the compiled program's 3-word startup prologue is
  stripped + branch immediates relocated before running; the machine runs it
  byte-exact vs its own oracle; the fetch stream's code-CAM readout
  (OP_VAL/IMM state dims) is read back per step; the decompiler receives the
  full compiler bytecode and the round-trip recompile is checked.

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
