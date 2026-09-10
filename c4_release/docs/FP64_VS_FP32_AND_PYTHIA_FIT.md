# fp64-whole vs fp32-limb census + Pythia-14M fit (MEASURE-ONLY validation)

Measure-only validation. No weights/model changed. Golden `174ece66` / `e50521f3`
/ `1c04c3fd` untouched (verified: `tools/_isa_golden_hash.py` reports
`1c04c3fd…`, examples are off the build path). Reproduced by
`examples/fp64_vs_fp32_census_and_pythia_fit.py` on branch `fp64-validate`,
which imports the two authoritative census modules and runs them in ONE process
under one methodology. `PYTHONHASHSEED=0`. RSS well under cap (tiny cells + one
14M-param Pythia load).

The two machines:
- **fp64-whole** = `Fp64WholeFullISAVM` (`examples/clever_fp64_whole_runtime.py`,
  branch `fp64-gpu-suite`): ONE fp64 scalar per 32-bit value; §653 log-sink
  DIV/MOD; §593 direct MUL on 16-bit halves; batched bit-explosion bitwise;
  O(log U) address-sorted CAM. Census: `examples/clever_fp64_machine_census.py`
  (with the #963 log-key seed compression + the 30-token frame accounting).
- **fp32-limb** = `Fp32LimbFullISAVM` (`examples/clever_minflop_fp32_runtime.py`,
  branch `minflop-sorted-kv-read` / `coreutils-minflop-cpu`): every 32-bit value
  carried as TWO 16-bit halves; 32-round half-limb long-division DIV/MOD;
  radix-256 schoolbook MUL; bit-serial bitwise; O(log U) sorted-KV read (#961).
  Census: `examples/minflop_lean_alu_census.py` + `assembled_machine_census()`
  (with the #960 §593 folds ON).

---

## 1. NON-ZERO WEIGHT CENSUS (one consistent methodology)

Four bases, applied identically to each machine's OWN cells:
- **distinct** — unique non-zero materialized scalar param VALUES, de-duped
  globally.
- **looped** — stored positions of ONE physical copy of each reused cell (the
  weight-tied / Universal-Transformer footprint).
- **unrolled** — looped, but each op replicates by its MEASURED in-model
  realization-layer depth (one consistent convention: a §593/§591 gate = 1, a
  place-value combine = 1, a mask/floor = 1, PARALLEL products = 1). For
  fp64-whole: ADD/SUB=2, MUL=4, DIV/MOD=7 (deepest), BITWISE=3, CMP=2, SHIFT=2; the
  CAM / sequencer / embed shared control does NOT replicate (depth 1). See
  `docs/UNROLLED_FULLISA_SPEC.md §1`.
- **positions** — the single-build footprint (== looped here).

> **Depth-fix note.** The fp64-whole `unrolled` was previously **598** — a STALE
> value that charged MUL the fp32-limb schoolbook depth 20 and ADD the 8-nibble
> depth 11 while leaving div/bitwise/cmp/shift at op-family "1" (a MIXED convention).
> The MEASURED fp64-whole in-model depths give **663** (no-frame) / **720** (+frame).

| basis | fp64-whole (no frame) | fp64-whole (+30-tok frame) | fp32-limb (31-op core) |
|-------|----------------------:|---------------------------:|-----------------------:|
| distinct  | **21**  | 27  | **26**  |
| looped    | **376** | 433 | **477** (clean-rule 453) |
| unrolled  | **663** | 720 | **2,563** (clean-rule 2,391) |
| positions | **376** | 433 | **477** |

fp32-limb, extending to the full 39-op syscall machine (adds the position-signature
neural stdin read head, +2,328 nz; the 4 library subroutines MALC/FREE/MSET/MCMP
add ZERO neural weights — bytecode over existing ops; file OPEN/READ/CLOS + PRTF
are tool-call): **2,805 looped / 4,891 unrolled**. The fp64 machine's 39-op
account is dominated by the same I/O head; the ALU/mem/control body is the table
above.

### The honest per-basis ratio (fp32-limb / fp64-whole, no-frame fp64 basis)

| basis | fp32-limb | fp64-whole | ratio |
|-------|----------:|-----------:|------:|
| distinct  | 26   | 21  | **1.24×** |
| looped    | 477  | 376 | **1.27×** |
| positions | 477  | 376 | **1.27×** |
| unrolled  | 2,563 | 663 | **3.87×** (3.56× vs the +frame fp64 720) |

**On which basis is fp64-whole "smaller", and by how much:**
- **STORED weights (distinct / looped / positions): roughly COMPARABLE.** fp64-whole
  is only ~1.24–1.27× leaner. Both are lean min-flop machines; both keep ~a few
  hundred stored positions and ~two dozen distinct scalars. This is the honest
  read — the stored footprints are the same order of magnitude.
- **PER-APPLICATION (unrolled): fp64-whole is ~3.9× smaller** (663 vs 2,563). The
  entire gap is the DATAPATH depth, not a counting-rule change: fp32-limb replicates
  a bit-SERIAL bitwise across 32 bit-rounds and a long-division across ~10 places
  and a schoolbook mul across 20; fp64-whole's bit-EXPLOSION bitwise is 3 in-model
  layers, its §653 log-sink DIV is 7 (the deepest fp64-whole op), and MUL is 4
  direct half-products. So the unrolled feed-forward footprint is where fp64 wins.
- **RUNTIME KERNELS / STEP: fp64-whole is ~25× smaller** (the big, load-bearing
  win). Re-confirmed from the #965 torch-profiler measurement (RTX A5000, matched
  K=256, one fused `verify_batch` forward; source `docs/FP64_GPU_FUSED.md §1`):

  | datapath | CUDA launches / forward | CPU aten dispatches / forward |
  |----------|------------------------:|------------------------------:|
  | fp32-limb (`Fp32LimbFullISAVM`) | **10,469** | 23,585 |
  | fp64-whole (`Fp64WholeFullISAVM`) | **420** | 1,767 |
  | ratio | **≈ 24.9× fewer** | ≈ 13.3× fewer |

  Causes: DIV/MOD §653 log-sink (one batched sink + MAGIC floor + 2-round ±1)
  vs 32-round half-limb long division; §593 direct MUL (4 half-products) vs 8-limb
  schoolbook; ONE batched `(K,32)` bit-explosion vs a bit-serial 32×3 loop; ONE
  fp64 scalar per field vs two fp32 half-limbs (halves the commit-side kernels).
  This is why the GPU-fused fp64 path breaks sub-10 ms interactive (echo 0.79 ms,
  wc 0.91 ms) where the fp32-limb was stuck at 12.9–13.6 ms — a launch-bound wall.

**Bottom line:** fp64-whole is only marginally smaller in STORED weights (~1.25×),
meaningfully smaller PER-APPLICATION (~3.9× unrolled), and dramatically smaller in
RUNTIME kernels/step (~25×). The headline "smaller" claim is honest only when
qualified by basis.

---

## 2. DENSIFIED param count vs Pythia-14M

**Real Pythia-14M config** (FETCHED live from `EleutherAI/pythia-14m`, not assumed):
- d_model = **128**, n_layers = **6**, n_heads = **4**, intermediate = **512**,
  vocab = **50,304**, `tie_word_embeddings=False`.
- **total params = 14,067,712** (measured `sum(p.numel())`): embedding 6,438,912
  + non-embedding 7,628,800.

**fp64-whole densified dims** (the dims the machine actually uses): d_model = **64**
(the `clever_fp64_blogspec_alu.FusedStepModel` step width), vocab = **276** (the C4
VM register-frame token set; CLAUDE.md `vocab=276`, `c4_min/hf_smallest_fit.py`
`C4_VOCAB=276`), FFN hidden = **64** (compact scoring band, ≈1× d_model — the
fp64 ALU cell hidden is ~32–64), n_heads = **8** (the dispatch + CAM head count;
`attention_head_allocator` `DEFAULT_LAYER_MAX_HEADS = 8`).

Dense standard-transformer formula (GPTNeoX/Llama-style, biases/LN ignored — tiny):
embed `= vocab·d`; per-layer attn `= 4·d²`; per-layer FFN `= 2·d·hidden`;
unembed `= vocab·d` (untied) or 0 (tied). Per-layer here = 4·64² + 2·64·64 =
16,384 + 8,192 = **24,576**; embed/unembed = 276·64 = **17,664**.

| variant | layers | total p.numel() |
|---------|-------:|----------------:|
| (a) weight-TIED / Universal-Transformer (1 shared block, tied embed) | 1 | **42,240** |
| (b-bind) UNROLLED to the MEASURED deepest op-chain (DIV/MOD=7, untied) | 7 | **207,360** |
| (b-min) UNROLLED digit-serial min-flop whole-step (~15 layers, untied) | 15 | **403,968** |
| (b-mul-stale) UNROLLED to the stale mul-schoolbook depth (20, for contrast) | 20 | **526,848** |
| (b-max) UNROLLED to a long-division-depth reference (~48 layers, untied) | 48 | **1,214,976** |

The unrolled depth is the machine's per-op chain: the fp64 census `_UNROLLED_DEPTHS`
is the MEASURED add 2 / mul 4 / div 7 (log-sink, deepest) / bitwise 3 / cmp 2 /
shift 2, with CAM / sequencer / embed at depth 1. The BINDING max op-chain depth is
**7** (DIV/MOD) → N-unrolled **207,360** (== the census tool). The old "mul=20 /
~48" figures were the stale fp32-limb schoolbook / long-division references, not the
fp64-whole cost.

### FIT VERDICT vs Pythia-14M

| variant | params ≤ 14,067,712 ? | width d=64 ≤ 128 ? | depth ≤ 6 layers ? |
|---------|----------------------|--------------------|--------------------|
| (a) tied / Universal | **YES** (333× headroom) | **YES** (64 spare) | **YES** — tied fits any depth |
| (b-bind) unrolled 7 (measured deepest) | **YES** (67.8× headroom) | **YES** (64 spare) | **NO** (needs 7 > 6) |
| (b-min) unrolled ~15 | **YES** (34.8× headroom) | **YES** (64 spare) | **NO** (needs 15 > 6) |
| (b-max) unrolled ~48 | **YES** (11.6× headroom) | **YES** (64 spare) | **NO** (needs 48 > 6) |

- **(a) Total param budget:** every variant fits inside Pythia-14M's 14.07M with
  huge headroom — the largest (48-layer unrolled) is only 1.21M (11.6×), the tied
  Universal-Transformer is 42K (333×).
- **(b) Width (d_model):** the machine is 64 wide, Pythia-14M is 128 — fits with
  64 dims to spare (2×).
- **(c) Depth (n_layers):** HONEST — the tied / looped (Universal-Transformer)
  variant fits ANY depth in Pythia-14M's 6 layers (one shared block re-applied).
  The UNROLLED variant does NOT: a distinct-layer feed-forward embedding needs
  ~15–20 (up to ~48) layers, exceeding Pythia-14M's 6. So the fp64-whole fits
  Pythia-14M's **params and width comfortably**, and **depth only in the
  weight-tied / recurrent form** — exactly the expected recurrent-fits / unrolled-
  doesn't split.

(All fp64 densified numbers are tiny relative to Pythia-14M because the machine
stores ~a few hundred hand-set positions; the dense count is dominated by the
d²/d·hidden dense projections a vanilla transformer would carry, not by the sparse
weights the machine actually uses.)

---

## 3. TRICK-TRANSFER to the deployed fp32-limb (code inspection)

Which fp64/blogspec tricks actually landed in `Fp32LimbFullISAVM`:

| trick | in fp32-limb? | evidence |
|-------|---------------|----------|
| **§593 per-bit bit-explosion bitwise** | **WIRED (#960 fold), and the cell was already lean** | `BitSerialBitwise.use_swiglu_product=True` DEFAULT (`clever_vm_fullisa.py:187`). The per-bit product `a_k·b_k` is the §593 SwiGLU gate `(SiLU(S·a)+SiLU(−S·a))·b/S`, S=4096 (power of two → fp32-exact). Cell was ALREADY a lean 8-position bit-serial peel (NOT a 2,974-position 16×16 LUT); the #960 fold adds the 4-scalar §593 product gate → 12 positions, still 248× lighter than the LUT. |
| **§593 direct MUL** | **WIRED, but as the radix-256 schoolbook per-partial (NOT the 4-half-product form)** | `USE_SWIGLU_MUL_593=True` DEFAULT (`clever_fp32_fullops.py:126`); each radix-256 partial-byte product in `limb_mul_from_limbs` uses `swiglu_mul593` (`clever_fp32_fullops.py:164`). The fp32-limb keeps the **8-limb radix-256 schoolbook** structure (`_mul_halves` → `limb_mul_from_limbs`, `clever_minflop_fp32_runtime.py:694`); the §593 fold replaces the bare `*` INSIDE each partial with the SwiGLU gate, but the machine is NOT the fp64 machine's 4-direct-half-product MUL (fp32 can't hold a 16×16→32 product < 2^24, so it must limb it). |
| **O(log U) sorted-KV read (#961)** | **WIRED** | `HalfLimbCAMMemory.read` is an address-SORTED `torch.searchsorted` bisect over the per-lane live addresses, latest-write-wins, element-identical to the reverse scan but O(log U) per read (`clever_minflop_fp32_runtime.py:284-307`; module comment 204-221). Same technique as the fp64 `SortedWholeCAMMemory`, keyed on 16-bit halves instead of one fp64 scalar. |
| **§653 log-sink division** | **ABSENT — fp64-only; fp32-limb keeps 32-round long division** | `_divmod_halves` is a 32-round MSB-first half-limb long division (`clever_minflop_fp32_runtime.py:708-744`). The log-sink is NOT wired because it needs fp64: `minflop_lean_alu_census.logsink_fp32_feasibility()` MEASURES it — the §653 reciprocal `1/b` at fp32 has worst error **43.33** over 20,016 adversarial cases (3 cases exceed the ±1.5 the W=2 correction can repair) vs fp64 worst error **0.0000**. The 32-bit reciprocal precision needs fp64's 2^53 mantissa; the fp32-limb path deliberately avoids ever forming a >2^24 scalar, so it cannot carry the reciprocal. The deployed div is left as-is (half-limb long division, already fp32 byte-exact — op-battery + coreutils DIV/MOD L-inf=0). |

**Summary:** the fp32-limb has the §593 bitwise (already lean + folded), the §593
MUL fold (inside a radix-256 schoolbook), and the #961 O(log U) sorted-KV read. It
does NOT have the §653 log-sink division (fp64-only — measured infeasible in fp32)
nor the fp64 machine's 4-direct-half-product MUL. Those two are the datapath tricks
that give fp64-whole its ~4.3× unrolled and ~25× kernels/step edge.

---

## Reproduce

```
# fp64 census + fp32-limb census (both importable from the fp64-gpu-suite worktree)
# + the densified Pythia fit, one process, one methodology:
PYTHONHASHSEED=0 PYTHONPATH=$PWD \
  python examples/fp64_vs_fp32_census_and_pythia_fit.py

# the authoritative single-machine censuses:
PYTHONHASHSEED=0 PYTHONPATH=$PWD python examples/clever_fp64_machine_census.py --frame
PYTHONHASHSEED=0 PYTHONPATH=$PWD python examples/minflop_lean_alu_census.py   # from the fp32-limb worktree
```
