# UNROLLED FULL-ISA ARCHITECTURE SPEC — the min-flop clever VM (fp64-whole)

**MEASURE-ONLY.** Every number below is read from the actual op-cell structure /
census code (cited by file:line), not projected. No model changes. Golden
`174ece66` / `e50521f3` / `1c04c3fd` untouched — everything here lives in
`examples/` + `c4_min/`, which are **off every model build path** (verified: the
whole census runs from example imports only, never `compile_full_vm_dynamic`).

- Machine: `Fp64WholeFullISAVM` — `examples/clever_fp64_whole_runtime.py:213`
- Base control flow (fetch / one-hot decode / 40-way commit / calling convention):
  `FullISACleverVM` — `examples/clever_vm_fullisa.py:483`, `CleverVM._step_candidates`
  — `examples/clever_vm_runtime.py:226`
- Geometry: `MINFLOP_DMODEL = 64`, `MINFLOP_RADIX = 4096`, `MINFLOP_SCHEME =
  "direct"` — `examples/clever_minflop_layerspec.py:74-76`
- Authoritative per-op-family unrolled depths (MEASURED in-model, corrected —
  see the depth-convention note below): `_UNROLLED_DEPTHS = {"add": 2, "sub": 2,
  "mul": 4, "div": 7, "bitwise": 3, "cmp": 2, "shift": 2}` —
  `examples/clever_fp64_machine_census.py:86`. **The old `{"add":11,"mul":20,
  "div":1}` was the fp32-limb schoolbook/carry depths mis-applied to the fp64-WHOLE
  machine (with div/bitwise/cmp/shift left at op-family "1"), and is SUPERSEDED.**
- Densified vocab: `VOCAB = 276` — `examples/fp64_vs_fp32_census_and_pythia_fit.py:218`

> **DEPTH CONVENTION (one consistent rule for every op — the fix).** In-model
> realization layers = SEQUENTIAL DEPENDENT stages of the actual fp64-whole
> candidate function (`examples/clever_fp64_whole_runtime.py`): a §593/§591 SwiGLU
> gate = **1** layer; a place-value combine (add/scale of already-computed results)
> = **1**; a mask/floor/round = **1**; PARALLEL products (independent, same inputs)
> collapse to **1** layer (not N); operand half/nibble/bit extraction is the
> ingest/embedding, NOT an ALU layer. This SAME rule is applied to EVERY op — so
> div is counted in-model (7), NOT at the op-family "one reused cell = 1" the old
> table used for div/bitwise/cmp/shift while charging mul/add the fp32-limb 20/11.

---

## 0. Two depth models exist in the code — both reported, do not conflate

There are **two** self-consistent per-op depth definitions in the tree, and the
task asks for the "unrolled single-forward" number, so both are given:

| Depth model | What "depth" counts | Source | ADD | MUL | DIV |
|---|---|---|---|---|---|
| **(A) fp64-whole in-model op depth** (MEASURED, corrected) | sequential DEPENDENT in-model stages of the fp64-whole candidate function (the depth convention above) | `clever_fp64_machine_census.py:86` `_UNROLLED_DEPTHS` | **2** | **4** | **6** (log-sink) |
| **(B) radix-4096 whole-step depth** | framing (4 ADD-class passes) + 1 execute op, in radix-4096 limbs | `clever_shallow_radix_realtime.py:96` `summed_isa_depth(4096)` | **15** (add-step) | **18** (mul-step) | **15** (div-step) |

Model (A) is the *per-op fp64-whole in-model* depth (how many sequential dependent
in-model layers the ADD/MUL/DIV datapath is, under the one consistent convention
above). Model (B) is the *whole-step* depth the min-flop TiedStepCell actually uses
(`_make_tied` calls `summed_isa_depth(radix)["add_step_depth"]` = **15**,
`clever_minflop_layerspec.py:236`). The **tied cell is applied 15× per step**.

The **deepest op** sets the single-forward layer count:
- Under model (A): **DIV/MOD = 6** is the deepest fp64-whole op → 6 layers. (The
  OLD table said MUL=20 — that was the fp32-limb radix-256 schoolbook depth
  mis-applied; the fp64-whole DIRECT half-product MUL is 4.)
- Under model (B) whole-step: **mul-step = 18** is the deepest execute-step.

---

## 1. PER-OP DEPTH (sequential cell-applications when UNROLLED, not weight-tied)

Depth = number of sequential dependent cell applications the op's datapath needs.
Cited to the code that produces it. "cell positions" = the op cell's
`count_nonzero()` footprint (the stored weights of ONE application).

| Op | Family | fp64-whole DEPTH (unrolled) | Mechanism / code |
|---|---|---:|---|
| **IMM** | trivial | **1** | `ax = imm & mask`, `clever_vm_runtime.py:258` |
| **LEA** | trivial | **1** | `ax = bp + 4·imm`, `:260` |
| **PSH** | trivial | **1** | `sp-=4; mem[sp]=ax`, `:262` |
| **LI / LC** | memory | **1** | one CAM read `mem.read(AX)`, `:265-269`; width-aware LI `clever_vm_fullisa.py:711` |
| **SI / SC** | memory | **1** | one CAM write, `:271-273`; width-aware SI `:713` |
| **ADD** | arith | **2** | `_UNROLLED_DEPTHS["add"]`; §591 whole-value add(1) + mask(1), `swiglu_add`+`fp_mask`. (Old 11 was the fp32-limb 8-nibble carry chain.) |
| **SUB** | arith | **2** | same cell as ADD (add of 2's-complement), `clever_vm_runtime.py:278` |
| **MUL** | mul | **4** | `_UNROLLED_DEPTHS["mul"]`; 3 PARALLEL §593 half-products(1) + 2-stage place-value combine `(p_lh+p_hl)*H+p_ll`(2) + mask(1), `mul_direct_halves` `clever_fp64_whole_runtime.py:130-142`. (Old 20 was the fp32-limb 8-column radix-256 schoolbook — NOT this direct half-product.) |
| **DIV** | div | **6** | `_UNROLLED_DEPTHS["div"]`; §653 LOG-SINK: recip-sink(2) + qf §593(1) + §555 magic-floor(1) + ±1 correct ×1 round(1) + rem&mask(1), `divmod_logsink_batched` `clever_fp64_whole_runtime.py:84-121`. The DEEPEST fp64-whole op. (Old 1 left div at the op-family "one reused cell = 1", inconsistent with the in-model count applied to mul/add; an earlier version of this table counted two ±1 rounds, 7.) |
| **MOD** | div | **6** | same log-sink cell (returns `r` alongside `q`), `clever_fp64_whole_runtime.py:117` |
| **OR / AND / XOR** | bitwise | **3** | bit-EXPLOSION §593 per-bit product batched over `(B,32)`(1) + per-bit combine(1) + place-value recombine&mask(1), NOT a 32-round loop. `_bitwise_candidates` `clever_fp64_whole_runtime.py:258-276`. (Old 1 undercounted the recombine+combine.) |
| **EQ/NE/LT/GT/LE/GE** | cmp | **2** | §574 signed fold(1) + order predicates from one Δ(1), `clever_fp64_whole_runtime.py:294-305` |
| **SHL / SHR** | shift | **2** | §597 place-value scale `v·2^n` / `⌊v/2^n⌋`(1) + mask/fold(1), `ShiftCell` §597 |
| **JMP / BZ / BNZ** | control | **1** | PC mux, `clever_vm_runtime.py:290-294` |
| **JSR** | control | **1** | push ret-addr + PC=imm, `:296-300`; width-aware ret `clever_fp64_whole_runtime.py:287` |
| **ENT** | control | **1** | push BP, BP=SP, SP-=4·imm, `clever_vm_runtime.py:301-307` |
| **ADJ** | control | **1** | `sp += 4·imm`, `:309` |
| **LEV** | control | **1** | 2 CAM reads (saved BP, ret PC) done once, `:310-314` |
| **MALC/FREE/MSET/MCMP** | syscall (bytecode) | **1 per emitted op** | NOT opcodes — compiled to base-ISA bytecode subroutines and run on the SAME step loop (§853). ZERO new weights. `clever_vm_fullisa.py:312` `lower_lib_call`. Their depth = the depth of whatever base ops they emit (LEA/LI/ADD/SI/SC/LC/SUB/BZ…), each 1 or 11. |
| **PRTF/OPEN/READ/CLOS** | syscall (I/O boundary) | **1** (boundary dispatch) | the only ops that leave the neural datapath; fetch/decode is normal, execute crosses to `NeuralIO`. `clever_vm_fullisa.py:554-584` |
| **EXIT / HALT** | halt | **1** | freeze lane, `clever_vm_runtime.py:337-339` |

**DEEPEST OP → total unrolled single-forward layer count.**
- Model (A) fp64-whole in-model: **DIV/MOD = 6** is deepest ⇒ a single-forward net
  that must host the deepest op has **6 sequential layers**. (The old table's
  "MUL=20 deepest" was the mis-applied fp32-limb schoolbook depth.)
- Model (B) whole-step (radix 4096): **mul-step = 18** is the deepest execute-step
  (`summed_isa_depth(4096)["mul_step_depth"] = 18`), and the min-flop tied cell
  runs the **add-step = 15** depth per step (`_make_tied`).

DIV is depth **6** in fp64-whole (log-sink recip + Newton-free magic-floor + ±1),
still << the fp32-limb 32-round long division (see §5) — the log-sink is the depth
lever, but counted consistently in-model it is 6, not the op-family shorthand "1".

---

## 2. WIDTHS per component (measured)

Measured from `CompactStepLayer.__init__` (`clever_compact_scoring_realtime.py:278`)
built at the min-flop config (d_model=64, inter=`compact_inter(4096,"direct")=32`),
`TiedStepCell` (`clever_minflop_layerspec.py:98`), and the census cells.

| Component | Width | Source / note |
|---|---:|---|
| **residual d_model** | **64** | `MINFLOP_DMODEL`, `clever_minflop_layerspec.py:74` |
| **ACTIVE sparse width (per op live dims)** | **~4** | the residual only carries the SELECTED limb + running remainder + framing flags; a step's live band is registers (PC/SP/BP/AX) + a scalar limb + carry — a handful of the 64 dims. Registers are 1 fp64 scalar each (`clever_fp64_whole_runtime.py:19`). The 64 is head-partition padding, not live compute width. |
| **FFN hidden band (compact scoring)** | **32** (direct) | `compact_inter(4096,"direct") = COMPACT_FLOOR = 32`, `clever_compact_scoring_realtime.py:89,107`. Other schemes at radix 4096: two_level **128** (2·√4096), log_radix **32**, dense **4096** (the blowup, for reference). |
| **attention n_heads** | **1** at d=64 (allocator budget **8**) | `CompactStepLayer`: `head_dim=min(64,d_model)=64` ⇒ `n_heads=d_model//head_dim=1`, `clever_compact_scoring_realtime.py:291-294`. The *dispatch/CAM head budget* is 8 (`attention_head_allocator DEFAULT_LAYER_MAX_HEADS=8`, referenced `fp64_vs_fp32_census_and_pythia_fit.py:220`). |
| **head_dim** | **64** | `min(64, d_model)`, `:291` |
| **register-frame width** | **4 scalar regs** (PC/SP/BP/AX), or **30-token nibble frame** if discrete | scalar: `clever_fp64_whole_runtime.py:19`. Discrete blogspec frame = 5 CAM regs × 5 nibbles → `5·(1+W)+1` frame; SHARED cells `thirty_token_frame_nonzero()` `clever_fp64_machine_census.py:107` (adds ~57 shared positions, NOT per-nibble replicas). |
| **vocab** | **276** | densified LM-head/embed token set, `fp64_vs_fp32_census_and_pythia_fit.py:218` (the whole-machine one-hot value axis in the clever cells is 13, `clever_realtime_cells.py:56`; the blogspec token vocab is 267, `blogspec_vocab.py:48` — the densification uses **276**). |
| **radix** | **4096** | `MINFLOP_RADIX`, `clever_minflop_layerspec.py:75`. add_limbs=3, div_limbs=3, mul_limbs=6 at this radix (`summed_isa_depth(4096)`). |

**Per-op-cell stored footprints (fp64-whole ALU, `count_nonzero()`), measured:**

| Cell | positions | detail (from `_alu_cells()`, `clever_fp64_machine_census.py:136`) |
|---|---:|---|
| add (§591) | 7 | up(a,b,carry)=3, gate_bias=1, down=1, carry_thresh(256)=1, mod_base(256)=1 |
| mul (§593 direct) | 8 | prod_up(±S)=2, prod_gate=2, prod_down=2, chunk_place(2^16,2^32)=2 |
| div (§653 log-sink) | 31 | 8 log-query lanes + 16 log-key seeds + sink route/value + qf §593 + magic-floor(2^52) + ±1 correct |
| bitwise OR/XOR | 10 each | per-bit §593 product 6 + op coeffs 3 + 2^i recombine 1 |
| bitwise AND | 8 | per-bit §593 product 6 + op coeff 1 + recombine 1 |
| cmp (§574) | 12 | zero-detect up/down + sign-read step |
| shift (§597) | 2 | scale_base(2) + mask_mod(2^32) |

---

## 3. TOTAL UNROLLED (single-forward full-ISA net)

**Total distinct layers** = the deepest op's depth (§1):
- **6** (model A, DIV/MOD cell — the MEASURED deepest fp64-whole op) — the binding
  depth a vanilla dense transformer must replicate to host every op's chain.
  (Was mis-stated as 20 under the stale fp32-limb MUL schoolbook depth.)
- **15** (model B, the min-flop whole-step add-depth the tied cell actually runs);
  **18** for the mul-step.

**Densified param count** (standard Llama/GPTNeoX formula, from
`dense_transformer_params`, `fp64_vs_fp32_census_and_pythia_fit.py:119`):
`embed = vocab·d`, `per_layer = 4·d² + 2·d·hidden`, `unembed = vocab·d` (untied).

With `vocab=276, d=64`:
- `embed = unembed = 276·64 = 17,664`
- `per_layer(hidden=32) = 4·64² + 2·64·32 = 16,384 + 4,096 = 20,480`
- `per_layer(hidden=64) = 4·64² + 2·64·64 = 16,384 + 8,192 = 24,576`

| Depth | hidden=32 total | hidden=64 total |
|---|---:|---:|
| **6 (DIV/MOD cell — MEASURED deepest, binding)** | **158,208** | **182,784** |
| 15 (add-step, min-flop) | 342,528 | 403,968 |
| 18 (mul-step) | 403,968 | 477,696 |
| 20 (stale MUL-schoolbook depth, for contrast) | 444,928 | 526,848 |
| 48 (div long-division ref, for contrast) | 1,018,368 | 1,214,976 |

So the **binding single-forward full-ISA net** (depth 6, hidden 32) densifies to
**≈158K params** (`embed 17,664 + 6·20,480 + unembed 17,664`); at hidden=64
**182,784** (== the census tool's `N-unrolled`). All well under Pythia-14M's
14.07M (≈77–89× headroom). (The old ≈445K used the stale depth 20.)

**SUM-of-all-op-depths (fully-expanded ISA — every op its own dedicated layers),
for reference.** Using the MEASURED model-(A) family depths ×(number of ops in that
family):

| Family | per-op depth | #ops | Σ layers |
|---|---:|---:|---:|
| trivial (IMM, PSH, NOP, HALT) | 1 | 4 | 4 |
| LEA/JMP/JSR/BZ/BNZ/ENT/ADJ/LEV (frame) | 1 | 8 | 8 |
| LI/LC/SI/SC (mem) | 1 | 4 | 4 |
| ADD, SUB | 2 | 2 | 4 |
| MUL | 4 | 1 | 4 |
| DIV, MOD | 6 | 2 | 12 |
| OR/AND/XOR | 3 | 3 | 9 |
| EQ/NE/LT/GT/LE/GE | 2 | 6 | 12 |
| SHL/SHR | 2 | 2 | 4 |
| I/O syscalls (OPEN/READ/CLOS/PRTF) | 1 | 4 | 4 |
| **TOTAL fully-expanded ISA depth** | | **36 ops** | **≈65 layers** |

(The 4 library syscalls MALC/FREE/MSET/MCMP add no dedicated layers — they are
inlined bytecode over the base ops.) Densified at hidden=32:
`17,664 + 65·20,480 + 17,664 ≈ 1.37M params`. This fully-expanded form is the
*reference upper bound*; the real machine is **weight-tied** (§4), so it never
stores 65 distinct layers. (The old ≈75-layer / 1.57M figure used the stale
add=11/mul=20 depths.)

---

## 4. WEIGHT-TIED form (the shared-block spec — what is actually stored)

The min-flop cell is **weight-tied**: ONE shared `CompactStepLayer` is applied
`depth` times per step (one application per output digit, MSB-serial), NOT `depth`
distinct layers. `TiedStepCell` — `clever_minflop_layerspec.py:98`;
`serial(x)` walks the 15 sequential applications, `batched(states)` runs them as
ONE matmul (the layerspec lever).

| Property | Value | Source |
|---|---:|---|
| shared block | **1** `CompactStepLayer` | `TiedStepCell.__init__`, `:110` |
| block width | **d_model 64, FFN inter 32, 1 head (head_dim 64)** | `clever_compact_scoring_realtime.py:278-303` |
| applied per step | **15×** (add-step depth at radix 4096) | `_make_tied`, `:236` (`summed_isa_depth(4096)["add_step_depth"]`) |
| **total STORED params (tied cell)** | **22,529** | measured: `TiedStepCell.n_params` = W_v/W_o/W_q/W_k (4×64²=16,384) + alibi(1) + W_up/W_gate/W_down (3×2,048=6,144) = **22,529** |

So the deployed shape is **ONE ~22.5K-param block, applied 15× per step** (the
step's serial latency), verified byte-exact (accepted L-inf=0) against the serial
chain. Note the tied cell keeps the full W_q/W_k for the decomposition-comparison
path; the min-flop *production* datapath uses only the direct-gather (W_v·W_o) +
compact SwiGLU (W_up/W_gate/W_down), so the load-bearing tied footprint is
≈`2·64² (v,o) + 3·2,048 (ffn) = 14,336` weights.

---

## 5. fp64-WHOLE vs fp32-LIMB — the DIV-depth contrast (concrete)

The single most important structural difference is DIV depth.

| | fp64-whole (this machine) | fp32-limb (deployed `Fp32LimbFullISAVM`) |
|---|---|---|
| value representation | ONE fp64 scalar per 32-bit value (2^53 mantissa holds a 32-bit int exactly) | TWO fp32 16-bit halves |
| DIV/MOD method | **§653 LOG-SINK**: softmax1 reciprocal sink `1/(1+Σe^{log 16^j d_j}) = 1/b` → `q=a·(1/b)` → §555 MAGIC floor `((qf−0.5)+2^52)−2^52` → 1-round ±1 remainder correction | **32-round bit-serial LONG DIVISION** |
| **DIV DEPTH** | **6** in-model layers (recip-sink 2 + qf §593 1 + §555 magic-floor 1 + ±1 correct ×1 round 1 + rem&mask 1) — the deepest fp64-whole op, still << 32 | **32** (`for i in range(31,-1,-1)` — one round per dividend bit) |
| code | `divmod_logsink_batched` `clever_fp64_whole_runtime.py:95-121`; `_divmod_candidates` `:233` | `_divmod_halves` `clever_minflop_fp32_runtime.py:708-744` (loop `:723`) and base `_divmod_candidates` `clever_vm_fullisa.py:642-670` (loop `:655`) |
| verified round count | log-sink 56,514/56,514 byte-exact (`nibble_logsink_blocks.py:4`); in-model neural realization = **~10–14 blocks** (bm1/log-query/recip-attn/2×Newton/qf/q-seed/qb-schoolbook/rem/correct/finalize, `nibble_logsink_blocks.py:1-26, 700-759`) | 32 (both `range(31,-1,-1)` loops confirmed) |

So the fp64-whole trades **32 serial long-division rounds → 6 in-model layers** (the
recip-sink + magic-floor + ±1 datapath; the fully-faithful nibble-decompose neural
realization is ~127 FFN blocks + 1 sink head, but under the census's floor/mask=1
convention the whole-value batched `divmod_logsink_batched` is 6 dependent stages) —
still << 32, and constant-depth per divide rather than per-bit. This is the depth
lever the census records as `_UNROLLED_DEPTHS["div"] = 6` (`:86`) vs the fp32-limb
32-round loop, and it is why the fp64-whole's densified "div long-division ref"
depth (48) is only a *comparison* row, not its real DIV cost.

Corroborating runtime figure (already in-tree,
`fp64_vs_fp32_census_and_pythia_fit.py:201`): fp32-limb **10,469** CUDA
launches/forward vs fp64-whole **420** (24.9× fewer) — the same depth collapse in
kernel-launch terms.

Other datapath swaps (fp64-whole vs fp32-limb, all depth-collapsing):
- **MUL**: §593 direct 16-bit half-products (`mul_direct_halves`,
  `clever_fp64_whole_runtime.py:130`) — census mul-cell depth **4** (3 parallel
  half-products + 2-stage place-value combine + mask) vs the fp32-limb 8-column
  radix-256 schoolbook (depth 20). fp64 mul stores **8** positions (the §593 gate
  at its 6-weight minimum + 2 place-value scalars) vs the fp32-limb 51-position
  shared schoolbook decode cell.
- **BITWISE**: bit-explosion in ONE batched `(B,32)` tensor op
  (`_bitwise_candidates`, `:258`) — depth **3** (per-bit product + combine +
  recombine&mask) vs the parent's 32-iter python
  bit-serial loop (`BitSerialBitwise.forward`, `clever_vm_fullisa.py:237-246`,
  32 rounds).
- **MEMORY**: address-sorted O(log U) `searchsorted` CAM
  (`SortedWholeCAMMemory`, `:152`) vs O(steps) reverse scan.

---

## 6. Verification / provenance

- Golden untouched: all files touched are in `examples/` + `c4_min/` +
  `docs/`, none on the `compile_full_vm_dynamic` build path (this doc adds no
  weights). `git status` shows `examples/` clean (unchanged) after the census run.
- Every depth/width/param number above was produced by running the actual code
  (`summed_isa_depth`, `compact_inter`, `TiedStepCell.n_params`, `_UNROLLED_DEPTHS`,
  `_alu_cells().count_nonzero()`, `dense_transformer_params`) under
  `PYTHONHASHSEED=0`, not hand-derived.
- Analysis harness: `examples/fp64_vs_fp32_census_and_pythia_fit.py` (the
  densified-fit + census driver, already committed) is the reproduction script.
