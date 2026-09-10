# Host-fit architecture spec — the three machines (MEASURE-ONLY)

**Scope:** report the ARCHITECTURE SPEC the host-fit solver tracks — required
**residual width** (`d_model`), **intermediate width** (FFN hidden), **attn heads
per layer**, **depth** (layers), and **KV / `min_kv_precision`** — for the three
c4-VM machines, plus which stock HF model each fits inside and the **binding
constraint**. No model changes; every number below is read from the config +
the fit solver (`c4_min/qwen_fit_solver.py`, `c4_min/opconfig.py`), never
eyeballed and never dense-materialized (the golden dense load is a 108 GB OOM).

Golden `174ece66` / `e50521f3` / `1c04c3fd` are **byte-identical / untouched**:
this pass added only this doc + a throwaway measurement script; no weight- or
build-path file was modified (`git status` clean of tracked build files), so the
default-build state_dict is unchanged by construction.

Reproduce: `PYTHONHASHSEED=0 C4_VM_CACHE_DIR=/media/data/c4cache_hostfit python3
/dev/shm/hostfit_measure.py` (script committed at
`tools/hostfit_measure.py`). All figures are the solver's live output.

---

## The one table

| Machine | Residual `d_model` | Intermediate (FFN hidden) | Attn heads / layer | Depth (unrolled / weight-tied / forwards-per-step) | KV / min-prec | Binding constraint | Smallest stock model it fits |
|---|---|---|---|---|---|---|---|
| **1. fp64-whole (min-flop)** `Fp64WholeFullISAVM` / clever cell | **64** (compact cell) — solver floors to **896** on the Qwen 14×64 head partition | **32** (`COMPACT_FLOOR`, direct scoring) — solver floors to **896** | **1** (compact-scoring cell at d64: `head_dim=min(64,64)=64` → `64//64=1`); the full-ISA machine adds an **8-head** position-signature I/O read | unrolled **=15** (deepest ADD/pointer step; MUL 18, DIV 15, full-ALU budget 33) · tied **=1 stored cell** (÷ **6** reused cells in the solver's UT accounting) · forwards-per-step = the **15** applications of the tied cell / step | fp64 whole-value; applied depth **20**, KV **83.9 MB** @ seq 2048; `min_kv_precision` best = **int8** @ seq2048/b1 (fp64 = FEW-layer stored win at small seq) | **DEPTH** (as a *standard* feed-forward model): tied is illegal on stock FF → unrolls to **51** stored layers > 24. As a **UT/looped** checkpoint: **fits, no bind** | **UT/looped:** stock **Qwen2.5-0.5B** (hidden 896≤896, inter 896≤4864, stored 6≤24). **Standard-FF:** fits **none** (51>24 even vs 7B's 28) — the min-flop only fits 0.5B as a *looped/UT* arch, not stock feed-forward |
| **2. fp32-limb** `Fp32LimbFullISAVM` | **896** (Qwen head partition) | **4096** (radix-4096 digit-extract band; ≤4864) | **14** query / **2** KV (GQA, inherited Qwen2.5-0.5B geometry); the compact cell itself is 1-head, floored to the 14-head partition | unrolled **=24** stored (summed families: arith 3 + div 3 + mul 8 + bitwise 8 + memory 1 + trivial 1) · tied **=6** cells · applied depth **8** (deepest single op = MUL 8-bit-limb, 8 output limbs) | fp32; applied depth **8**, KV **16.8 MB** @ seq 2048 | **NONE** — fits on all axes. (Was DEPTH for the deep radix build; the radix-4096 DIV + 8-bit-limb MUL is the lever that lands it at exactly 24.) | **standard feed-forward Qwen2.5-0.5B** (hidden 896≤896, inter 4096≤4864, **stored 24≤24 exactly**). Also fits 1.5B/7B. This is the machine that genuinely fits stock 0.5B as a *standard* transformer |
| **3. golden production c4-VM (0.5B host)** vanilla-full-ISA, golden `174ece66` | **baked ≈872** (27 logical → 37 physical blocks, vocab **267**). Solver *projection* of the full nibble ISA unrolled = **3008** | baked per-block ≤ `DEFAULT_LAYER_MAX_UNITS`=4096. Solver projection of the unrolled nibble ISA = **7920** (widest = lean-kb divmod estimate) | **varies per block** (allocator `DEFAULT_LAYER_MAX_HEADS`=8; canonical baked head_dim = 872/8); solver arch = **14** q / **2** KV | baked **37 physical / 27 logical** (1 forward/op). Solver *unrolled-nibble projection* = **123** stored = 123 applied (1 fwd/step) | fp32 nibble 4-bit lanes; projected applied depth 123, KV 258 MB @ seq 2048 | **HIDDEN** (solver: projected 3008 > 896) then depth (123 > 24) then inter (7920 > 4864) | Needs the **full 0.5B** as its own baked artifact (d_model≈872, 37 blocks). The *fully-unrolled nibble ISA* fits **no** stock (3008-wide / 123-deep exceeds even 7B's 3584-wide / 28-deep on depth) — which is exactly why the production golden is hand-baked at 872/37, not a stock checkpoint |

---

## Per-machine detail (solver + config citations)

### Constants the solver tracks (`qwen_full_vm` / `qwen_fit_solver`)
- `STOCK_QHEADS = 14`, `QWEN_HEAD_DIM = 64`, `V.VOCAB = 267` (the CLAUDE.md/README
  "≈276" is an approximation; the measured vocab is **267**).
- `QWEN2_5_ARCH`: 14 query heads / **2 KV heads** (GQA) / head_dim 64.
- Stock targets (`STOCK_TARGETS`): 0.5B = (896, 4864, 24, 14q/2kv); 1.5B =
  (1536, 8960, 28, 12q/2kv, head_dim 128); 7B = (3584, 18944, 28, 28q/4kv).
- `_MDM_TABLE_WOULD_BE = 160465` (the removed dense MUL/DIV/MOD table width; never
  materialized — analytic tradeoff row only).

### 1. fp64-whole (min-flop) — `MINFLOP_DMODEL=64`, `MINFLOP_RADIX=4096`
From `examples/clever_minflop_layerspec.py` + `clever_compact_scoring_realtime.py`
+ `clever_shallow_radix_realtime.summed_isa_depth(4096)`:
- **Residual = 64** (the compact clever cell). `compact_inter(4096,"direct") = 32`
  (= `COMPACT_FLOOR`; direct floor scoring is O(1), no radix-wide LUT).
- **Heads = 1** for the compact-scoring cell: `CompactStepLayer` computes
  `head_dim = min(64, 64) = 64`, `n_heads = 64 // 64 = 1`. Resolving the "1 head at
  d64 vs 8-head budget" ambiguity: the *step cell* dispatch + memory read uses **1**
  head (direct-gather attention at T=1); the separate **8-head** budget is the
  full-ISA machine's position-signature **I/O read** (`clever_vm_fullisa.py`
  `verify_neural_stdin(n_heads=8)` — BOS-shared key, 8 distinct ALiBi slopes), not
  the per-step arithmetic cell. So: **1 dispatch/memory-CAM head + 8 I/O heads**.
- **Depth (always-unrolled convention):** the deepest op is the div/pointer step.
  `add_step_depth = 15` (framing 4×add_limbs + add_limbs at radix 4096, add_limbs=3),
  `div_step_depth = 15`, `mul_step_depth = 18`, `full_alu_budget_depth = 33`. The
  deepest single ISA op under the unrolled convention is **≈15** (the note asked for
  "deepest op = div at 7" under a coarser count; at radix-4096 the measured
  ADD/DIV step is 15, MUL 18). Weight-**tied**: **1 stored cell** applied 15× per
  step (the min-flop's real structure).
- **Solver `min_params_config`** (whole-value fp64, MUL fp128, digit-extract, tied):
  - LOOPED/UT: hidden **896**, inter **896**, **stored 6**, applied **20** — **fits
    0.5B**, no bind.
  - Standard-FF (tied downgraded to unrolled): hidden 896, inter 896, **stored 51**
    (arith 11 + mul 20 + div 10 + bitwise 8 + memory 1 + trivial 1), applied 20 —
    **binding = DEPTH**, fits no stock as a standard transformer.

### 2. fp32-limb — `Fp32LimbFullISAVM`
From `examples/clever_fp32_fullops.py` (`MUL_LIMB_RADIX=256`, `MUL_LIMBS=4`,
`MUL_OUT_LIMBS=8`) + solver `max_safe_radix("DIV","fp32") = 4096`:
- Config: fp32 digit-extract, **DIV radix 4096** (max-safe under fp32's 2^24 exact-int
  ceiling: 4096² = 2^24), **MUL radix 256** (8-bit limbs, every column < 2^24).
- Standard-FF: hidden **896**, inter **4096**, **stored 24** (arith 3 + div 3 + mul 8
  + bitwise 8 + memory 1 + trivial 1), applied **8** (deepest = MUL, 8 output limbs).
  KV 16.8 MB @ seq 2048. **Binding = NONE** — fits stock 0.5B *exactly* on depth
  (24≤24) and comfortably on width. LOOPED/UT variant = stored 6.
- This is the only one of the three that fits stock **standard feed-forward**
  Qwen2.5-0.5B.

### 3. golden production c4-VM — vanilla-full-ISA, golden `174ece66`
- **Baked artifact:** d_model **≈872**, **27 logical / 37 physical** blocks
  (`_expand_wrapper_blocks`: L8 +1, L14 +8, L25 +1), vocab **267**, head count
  **varies per block** (allocator `DEFAULT_LAYER_MAX_HEADS = 8`, canonical baked
  head_dim = 872/8). This is hand-baked; NOT dense-materialized here (108 GB OOM).
- **Solver projection** (`account_opconfig(DEFAULT)` → the real nibble fit solver,
  `efficient-ALU-unrolled` fp32): hidden **3008**, inter **7920**, stored **123**,
  applied **123**. **Binding = HIDDEN** (3008 > 896), then depth (123 > 24), then
  inter (7920 > 4864). The fully-unrolled nibble ISA fits **no stock** — which is
  the whole reason the production model is a bespoke 872/37 bake rather than a stock
  checkpoint. (The solver's 3008/123 is the *if you unrolled the whole nibble ISA
  into distinct stored layers* projection; the baked 872/37 uses the per-block
  op-overlap + hand allocation the solver's feasible-floor bundles model.)

---

## `min_kv_precision` frontier (seq_len 2048, batch 1, objective total)

Solver `min_kv_precision(FitConstraints(seq_len=2048,batch=1), mode="natural")`.
LOWER precision → fewer KV bytes/elem BUT lower radix ceiling → more limbs → more
applied depth → more KV + params. The winner flips with seq/batch.

| prec | bytes/elem | radix(DIV) | applied | stored | KV | params | total | |
|---|---|---|---|---|---|---|---|---|
| int8 | 1 | 8 | 22 | 54 | 11.5 MB | 229.7 MB | **241.3 MB** | **WIN** |
| fp64 | 8 | whole | 20 | 6 | 83.9 MB | 207.6 MB | 291.5 MB | few-layer stored |
| fp16 | 2 | 32 | 13 | 37 | 13.6 MB | 315.1 MB | 328.7 MB | |
| bf16 | 2 | 16 | 16 | 42 | 16.8 MB | 374.3 MB | 374.3 MB | |
| fp32 | 4 | 4096 | 6 | 22 | 12.6 MB | 1.13 GB | 1145.0 MB | shallowest |

At seq 2048/batch 1 the (seq-independent) stored-param term dominates → **int8**
wins total footprint; at large seq/batch the KV term dominates and the tiny-bytes/elem
int8 stays ahead, while fp64's FEW-layer (6 stored) whole-value cell wins when
stored-params dominate at even smaller seq. The DIV `r²` coupling is the ceiling:
int8 radix 8, bf16 16, fp16 32, fp32 4096, fp64 whole-value.

---

## Host-fit verdict (binding constraint per machine)

- **fp64-whole min-flop:** binding is **DEPTH** — a *standard* feed-forward Qwen2
  cannot re-apply a weight-tied cell, so its 15-application tied cell must UNROLL to
  51 distinct stored layers > 24. It fits stock 0.5B **only as a LOOPED /
  Universal-Transformer** (6 reused cells), which is a *different architecture*, not
  stock feed-forward. Width (896/896) and heads (1+8) are never the bind.
- **fp32-limb:** **no binding** — the radix-4096 DIV + 8-bit-limb MUL lands the
  summed unrolled depth at exactly **24**, fitting stock **standard-FF**
  Qwen2.5-0.5B on every axis. This confirms the ledger note that **DEPTH binds, not
  width**: the fp32-limb machine is the width-comfortable / depth-critical case that
  *just* fits.
- **golden 0.5B:** the baked model is its own **full 0.5B** artifact (872/37). The
  fully-unrolled nibble ISA projection is width- then depth-bound and fits no stock —
  consistent with the ledger's "DEPTH (layers) binds not width" for the *feasible*
  builds, while the raw unrolled nibble ISA is even wider (3008) than any stock.

**Ledger cross-check:** matches `project_c4vm_host_fit_top10k` ("DEPTH (layers)
binds not width") and `project_clever_minparam_vm_realtime_refuted` (the min-flop
is weight-TIED, ~1 stored cell / 15 applications, and its per-digit-layer WIDTH not
depth-mode is the wall). The fp32-limb 24-layer fit is the concrete
"div-SUBROUTINE / feasible-floor" landing the fit report anticipated.
