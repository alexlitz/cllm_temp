# MINPARAM_CENSUS — the definitive, code-verified parameter census of the min-param clever VM transformer

*Authoritative table. Every number below was produced by **instantiating the real
cell modules and calling `count_nonzero()` / the census functions** — not read off
a docstring. Golden `174ece66edff1bb5…` (short `174ece66`, `python -m
c4_min._fingerprint_build`) re-verified UNCHANGED after this work (docs-only, off
every build path). Branch `neural-print-fb-emit-2026-08-09` off
`consolidate-0.5b-2026-07-22`.*

The task supplied an orchestrator answer from memory. This doc **confirms** the ones
that hold and **corrects/clarifies** the ones that were imprecise. Verdict summary is
at the bottom.

---

## 0. What "the min-param clever VM transformer" IS (3 distinct artifacts, do not conflate)

There are three tiers, each a real torch module family, each with its own `d_model`:

| tier | file | `d_model` | what it is |
|------|------|-----------|------------|
| **the real cells** | `examples/clever_realtime_cells.py` | **4** (`ArithCell`), 32-in/256-hid (`BitwiseCell`), 8×16-key (`MemoryCAMCell`) | the actual byte-exact hand-built cells — the census SOURCE |
| **realizable-shape proxy** | `examples/clever_realtime_model.py` `CleverShapeModel` | **896** (Qwen2-0.5B geometry, 51 layers) | zeros everywhere except the placed cells; used only for wall-time SHAPE timing |
| **floorpush timing proxy** | `examples/clever_minflop_sparse_kernel.py` / `clever_compact_scoring_realtime.CompactStepModel` | **64** | a dense `torch.randn` d=64 stack used to time the "dense-GEMM inflation" — NOT the real machine |

**The census counts the real cells (d≈4), not the proxies.** The 430K dense
FLOP/lane and the "253×" inflation are properties of the d=64 timing proxy only; the
real cell's Q/K/V/O are 4×4 identities (a copy = 0 MAC), so its per-step arithmetic
is the serial floor by construction (`clever_minflop_sparse_kernel.py:24-42`).

---

## 1. DEPTH — stated in all three senses

The "depth" number depends entirely on which sense you mean. All three are real and
all three appear in the code.

### 1a. Distinct stored layers (std-FF UNROLLED) = **51**
`clever_realtime_model.py:54-62`, `UNROLLED_FAMILIES` (verified by import):

| family | distinct layers | meaning |
|--------|----------------|---------|
| arith  | 11 | ADD/SUB/CMP/SHL/SHR/frame ingest+decode decimal places |
| div    | 10 | DIV/MOD long-division places |
| mul    | 20 | MUL 64-bit product decode places |
| bitwise| 8  | OR/XOR/AND per-nibble LUT places (radix-16) |
| memory | 1  | shared CAM read/write |
| trivial| 1  | register move / stack write |
| **Σ**  | **51** | = `N_LAYERS_UNROLLED` |

### 1b. Looped / Universal-Transformer stored cells = **6**
`clever_realtime_model.py:65` `LOOPED_CELLS` = `["ingest", "arith_decode",
"div_decode", "mul_decode", "bitwise_lut", "memory_cam"]`. One stored cell per
machinery member, weight-tied and re-applied N× per digit.

### 1c. Forwards-per-step (the vanilla depth-resolution lever) = **15 @ radix 4096**, **10 @ radix 2^17**
`clever_shallow_radix_realtime.py:96-125`, `summed_isa_depth()` (verified by import).
A c4 step = 4 ADD-class framing passes + 1 execute op, each pass = `add_limbs`
weight-tied digit-layers:

```
add_step_depth = FRAMING_PASSES(4)*add_limbs + add_limbs = 5 * add_limbs
```

| radix | log2 | add_limbs | **add_step_depth (forwards/step)** | div_step | mul_step |
|-------|------|-----------|-----------------------------------|----------|----------|
| 4096  | 12   | 3         | **15 = 5 × 3**                    | 15       | 18       |
| 2^17 (131072) | 17 | 2   | **10 = 5 × 2**                    | 10       | 12       |

**CONFIRMED** exactly as the orchestrator stated: *15 @ radix 4096 = 5 passes × 3
limbs; 10 @ radix 2^17 = 5 passes × 2 limbs.* This is the per-digit-layer WIDTH-vs-
DEPTH lever (radix down → more limbs → deeper; radix up → fewer/wider limbs → wider
per layer).

**Real cell `d_model`: `ArithCell.d_model == 4`** (verified: `D_MODEL_ARITH = 4`,
residual = [value axis, BOS flag, op flag, `=` flag]). The `d=64` `CompactStepModel`
is a **timing proxy only** (its weights are `torch.randn`, 100 % dense — it has no
semantics). The `d=896` `CleverShapeModel` is the realizable-Qwen2-geometry proxy for
wall-time, also zeros-except-placed.

---

## 2. TOTAL NONZERO — the 4 counting conventions reconciled

Four conventions are in play and the memory numbers span all four. Measured by
instantiating cells and running the census functions:

### 2a. The per-cell footprints (measured, `count_nonzero()` on the instantiated module)

| cell | breakdown | **nonzero** |
|------|-----------|-------------|
| `ArithCell` (fp64, d=4) | embed 12 + W_q/W_k/W_v/W_o 4·4=16 + cand_center 10 + cand_value 9 + scalars 4 | **51** |
| `BitwiseCell` OR (256-LUT) | W_up 512 + b_up 256 + W_down 255 | **1023** |
| `BitwiseCell` AND | 512 + 256 + 175 | **943** |
| `BitwiseCell` XOR | 512 + 256 + 240 | **1008** |
| bitwise 3-op LUT total | OR+AND+XOR | **2974** |
| `BitSerialBitwise` (radix-2, all 3 ops) | op_coeffs 7 (OR 3 + AND 1 + XOR 3) + radix2_base 1 | **8** |
| `MemoryCAMCell` (direct-CAM) | match_lanes 8 + match_temp 1 + value_read 1 | **10** |

`W_down` nonzeros are < 256 because the LUT value 0 occupies real cells (AND has many
zero results → only 175 nonzero, etc.). All byte-exact-verified (§4).

### 2b. The two assembled-machine totals × two bitwise conventions

There are **two distinct census families** and this is the source of every "which
number is right" confusion:

**FAMILY A — nibble-LUT bitwise (radix-16), `clever_realtime_model.census_total_nonzero`
/ `clever_nonzero_table.py`** (self-check asserts these on every run):

| convention | arith | bitwise | memory | framing/embed | **TOTAL** |
|------------|-------|---------|--------|---------------|-----------|
| UNROLLED (51 layers, replicas) | 2091 | 23792 | 10 | 226 | **26,119** |
| LOOPED (6 cells) | 153 | 2974 | 10 | 46 | **3,183** |

(arith 2091 = 561+510+1020 = 51×(11+10+20); bitwise 23792 = 2974×8 places.)
This family has **no sequencer/dispatch term** — it is the *op-cell* census.

**FAMILY B — bit-serial bitwise (radix-2) + sequencer/dispatch, the ASSEMBLED
running machine, `clever_vm_fullisa.assembled_machine_census`**:

| convention | arith | bit-serial bitwise | memory | seq+dispatch | framing/embed | **TOTAL** |
|------------|-------|--------------------|--------|--------------|---------------|-----------|
| UNROLLED (31-op) | 2091 | 8 | 10 | 256 | 194 | **2,559** |
| LOOPED (31-op) | 153 | 8 | 10 | 256 | 46 | **473** |

Then **+2,328** for the 39-op neural stdin I/O head (`syscall_param_account`, §3d):

| convention | 31-op | + I/O head | **39-op TOTAL** |
|------------|-------|-----------|-----------------|
| UNROLLED | 2559 | +2328 | **4,887** |
| LOOPED | 473 | +2328 | **2,801** |

**This is where the orchestrator's 473/2559 (31-op) and 2801/4887 (39-op) come
from — CONFIRMED to the digit.** They are FAMILY B: bit-serial bitwise, WITH the
sequencer/dispatch/framing the op-cell census omitted, and the 39-op numbers add the
neural stdin head.

### 2c. Distinct-value counts (the 4th convention)
"Total-nonzero" counts replicas (the assembler's `total-not-distinct` rule). The
**distinct-value** floor is far smaller — the weight-tied looped cell is stored ONCE
regardless of how many times it is applied. For the arith cell the distinct stored
footprint is **51** (one `ArithCell`); bit-serial bitwise **8** (one cell, reused per
bit AND across all 3 ops via a 3-row coeff table); CAM **10** (one head).
So the distinct-value machinery floor (looped, bit-serial, 39-op) is:
`51 (arith) + 8 (bitwise) + 10 (memory) + 256 (seq/dispatch) + 46 (framing) + 2328
(I/O) = 2,699` — vs the 2,801 looped total, which triple-books the arith cell
(ingest/div/mul each re-store the same 51). Collapsing those 3 → 1 (they are the
identical decode cell) saves `2×51 = 102`, giving the **2,699 distinct floor**.

---

## 3. PER-OP — implementation + measured nonzero

The construction is **shared-cell**: most ops route through ONE of a handful of
cells; the "per-op" cost is what is *unique* to that op on top of the shared cell.

| op family | implementation (the clever construction) | shared cell used | per-op UNIQUE nonzero |
|-----------|-------------------------------------------|------------------|-----------------------|
| **ADD / SUB** | whole-value = a±b (wrap), then MSB-first diff-min floor decode, 11 places (`ArithCell.add/sub`) | `ArithCell` (51) | 0 (pure reuse of shared decode) |
| **MUL** (limb) | 8-bit-limb schoolbook: 16 partials a_i·b_j < 2^24, 8 output columns, carry-resolve by the SAME floor decode (`clever_fp32_fullops.limb_mul_from_limbs`, MUL_LIMBS=4, MUL_OUT_LIMBS=8). Whole-product fp128 variant in `ArithCell.mul` (depth-20 decode). | `ArithCell` decode (51) | 0 unique (limb glue is arithmetic, no stored weights) |
| **DIV / MOD** | 32-round restoring long division on 16-bit halves (`FullISACleverVM._divmod_candidates`; `clever_fp32_fullops` `_ge/_sub/_shl1_or_bit_halves`) OR per-digit long-division decode (`ArithCell.divmod`, 10 places) | `ArithCell` decode (51) | 0 unique |
| **AND / OR / XOR** — nibble-LUT | real 16×16 FFN: 256 AND-detector hidden units, W_down carries lut value; reused 8× per 32-bit word (`BitwiseCell`) | own | **1023 / 943 / 1008** (2974 for the triple) |
| **AND / OR / XOR** — bit-serial | radix-2 peel + 1-bit expr `c1·a+c2·b+c3·ab`; coeffs AND(0,0,1) OR(1,1,-1) XOR(1,1,-2); reused per bit AND across ops (`BitSerialBitwise`) | own | **8 total for all 3** |
| **EQ/NE/LT/GT/LE/GE** | sign of (signed a − signed b); 6 boolean masks off ONE subtract (`ArithCell.cmp`) | `ArithCell` (51) | 0 unique |
| **SHL / SHR** | scale by 2^n + mask (SHL) / arithmetic floor(a_s/2^n) (SHR) (`ArithCell.shift`) | `ArithCell` (51) | 0 unique |
| **LI/SI/LC/SC** (memory) | address-keyed direct-CAM: 8 nibble-match lanes + temp + value read; latest-write-wins; ZFOD miss (`MemoryCAMCell`) | own | **10 (shared by all 4)** |
| **LEA/ADJ/JMP/BZ/BNZ** (frame/branch) | address add (bp+4·imm, wrap) reusing the value datapath (`ArithCell.lea`); branch = PC-mux gate | `ArithCell` (51) + framing | 0 unique cell; framing scalars |
| **JSR / ENT / LEV / PSH** (control) | SP±4 stack step, ret+1, frame consts — the sequencer framing scalars | framing (8 scalars) | shared framing only |
| **dispatch** | opcode one-hot decode (FFN) + candidate commit (attention gather) | own | **P3: decode 80 + commit 40 = 120** (39-op); assembled-census form: 256 (see §3c) |
| **MALC/FREE/MSET/MCMP** | bytecode SUBROUTINES over existing ops (bump-alloc LEA/LI/ADD/SI; free zero-write; memset SC loop; memcmp LC/SUB/BZ loop) — inlined by `LibSubroutineLinker` (§853) | reuse existing ops | **0 new neural params** (proven: all opcodes already in dispatch) |
| **OPEN/READ(file)/CLOS/PRTF** | TOOL_CALL / think-tag boundary (`NeuralIO`, `FileRunner`) — cross the compute/outside boundary (§851) | external runner | **0 neural params** |
| **READ(fd 0) = stdin** | NEURAL position-signature attention: shared BOS key/head + distinct ALiBi slopes + nibble cascade (`_neural_io_head_nonzero`) | own head | **2328** (8 heads: W_v 2048 + W_o 256 + W_q 8 + W_k 8 + alibi 8) |

**The per-op punchline:** ADD/SUB/MUL/DIV/MOD/CMP/SHL/SHR/LEA are ALL 0-unique — they
reuse the ONE 51-nonzero `ArithCell` difference-min decode cell. Only bitwise, memory,
dispatch, and the stdin head carry op-unique weights.

### 3c. Two dispatch conventions (both real, do not conflate)
- **P3 neural-dispatch** (`clever_p3_neural_dispatch.py`): decode = `2N+2`, commit
  (scalar band) = `N+1`. At N=39 → **decode 80 + commit 40 = 120**. This is the lean
  2-projection form (FFN decode + 1 attention gather). CONFIRMED by the formula
  (`NeuralOpcodeDecodeFFN.param_nonzero`, `NeuralDispatchAttention.param_nonzero`).
- **assembled-census dispatch** (`_sequencer_dispatch_nonzero`): onehot_decode `N` +
  7-channel commit mux `7N` + 8 framing scalars. At N=31 → **31 + 217 + 8 = 256**.
  This books the full PC/SP/BP/AX + 3 memory-write muxes, which the P3 form folds into
  one gather. The **256** in the 473/2559 totals is THIS one.

The orchestrator's "seq+dispatch 256" = the assembled-census form (31-op).
The orchestrator's "dispatch ~120: decode 80 + commit 40" = the P3 form (39-op).
**Both CONFIRMED; they are different accountings of the same fabric.**

---

## 4. SHARED vs PER-OP split — why arith is 153 looped → 2091 unrolled

The reason arith balloons 153 → 2091 is **replica-counting of ONE shared cell**:

- **Shared difference-min cell** = the single `ArithCell` (51 nonzero: embed 12 + QKVO
  identities 16 + 10 candidate centres + 9 candidate values + 4 scalars). This ONE cell
  serves ADD/SUB/CMP/SHL/SHR/LEA/frame AND is the decode kernel reused inside DIV/MOD
  and MUL.
- **Looped (153)** = the cell is stored 3× (ingest+arith / div / mul decode), 51 each →
  `3 × 51 = 153`. (Distinct-value floor is really 51 — see §2c — the 3× is a booking
  choice, they are literally the same tensor.)
- **Unrolled (2091)** = each of the 41 arith/div/mul *places* is a DISTINCT stored layer
  holding its own copy of the 51-cell: `51 × (11 + 10 + 20) = 51 × 41 = 2091`.
- So the 153 → 2091 blow-up is exactly `51 × (3 → 41)` — the depth (forwards-per-step /
  unrolled places) turned into replicas. **The arithmetic itself is 51 distinct
  nonzeros; everything above that is the SAME cell copied per digit-place.**

**Shared vs per-op-unique breakdown (39-op looped, bit-serial, Family B = 2801):**

| bucket | nonzero | shared or unique |
|--------|---------|------------------|
| `ArithCell` decode kernel | 51 (×3 booked = 153) | **SHARED** across ADD/SUB/MUL/DIV/MOD/CMP/SHL/SHR/LEA/frame |
| bit-serial bitwise | 8 | shared across OR/AND/XOR |
| direct-CAM memory | 10 | **SHARED** across LI/LC/SI/SC |
| embed + LM-head framing | 22 | **SHARED** (all ops, decode/emit) |
| per-cell framing scalars | 24 (4×6) | **SHARED** (fetch-decode-execute) |
| opcode one-hot decode | 31 | dispatch fabric (1 row/op) |
| 7-channel commit mux | 217 | dispatch fabric (shared muxes) |
| sequencer framing scalars | 8 | **SHARED** |
| neural stdin I/O head | 2328 | unique to READ(fd 0) |

Genuinely **per-op-unique** (not a shared cell): only the 31 opcode-decode rows (1 each),
the bitwise coeff rows, and the stdin head. **Everything doing arithmetic is one shared
51-nonzero cell.** That is the whole min-param thesis, and it is confirmed in the tensors.

---

## 5. MEMORY caveat — the direct-CAM shortcut vs real softmax-KV

The **10-nonzero `MemoryCAMCell`** is an **O(1) direct-CAM gather shortcut**, NOT the
blog-spec softmax-KV attention memory:

- **What it is** (`clever_realtime_cells.py:303-373`, `clever_minflop_heap_scale.py`):
  host-side resolves the query address to its latest-write-wins store row (a pointer
  walk / argmax), then direct-gathers that ONE row's value. Per-step GPU work = one
  gathered row/lane, **S-independent**. Nonzero = 8 nibble-match lanes + temp +
  value_read = **10**. Byte-exact at Doom heap scale (S up to 512K) for
  hit/miss/latest-write-wins/stack/framebuffer (`verify_heap_scale_byte_exact`).
- **What the real blog-spec softmax-KV would cost** (cross-ref, NOT rebuilt here):
  a genuine softmax1 attention memory keys on the full binary address (32-bit → the
  key/query/value projections are d_model-wide, not 8 lanes), attends over ALL S stored
  rows every step (O(S) score+softmax+gather), and holds the store as KV. Its param
  footprint is the W_q/W_k/W_v/W_o of a full attention head (e.g. the stdin head's
  value passthrough alone is 2048 nonzero for a 256-wide value; a 32-bit-address memory
  head is larger) and its **runtime** is O(S) per read — the 262k-persistent-heap-KV/step
  cost that MEMORY.md flags as the doom working-set inversion. The perf of that real
  softmax-KV form is being MEASURED separately (agent `afb755be` /
  `examples/clever_real_softmax_kv_memory.py` — not part of this census). **The 10-nonzero
  CAM is the shortcut that makes the memory O(1); the real softmax-KV is far more params
  AND O(S) time.** Quoting the CAM's 10 as "the memory floor" is only valid because the
  direct-CAM replaces the softmax with a resolved index — the honest floor for a
  *softmax-KV* memory is a full attention head + O(S).

---

## 6. VERDICT — orchestrator memory numbers CONFIRMED vs CORRECTED

| memory claim | verdict | evidence |
|--------------|---------|----------|
| 31-op **473 looped / 2559 unrolled** | **CONFIRMED** | `assembled_machine_census` (bit-serial) 473/2559 |
| 39-op **2801 looped / 4887 unrolled** | **CONFIRMED** | 31-op + 2328 stdin head (`syscall_param_account`) |
| arith **153 / 2091** | **CONFIRMED** | 3×51=153 looped; 51×41=2091 unrolled |
| bitwise **8** | **CONFIRMED** (but only for bit-serial radix-2) | `BitSerialBitwise` = 8. **CLARIFY:** the nibble-LUT form is **2974** (Family A). Both are real; the "8" is the bit-serial collapse. |
| memory **10** | **CONFIRMED** | `MemoryCAMCell` = 8+1+1 |
| **seq+dispatch 256** | **CONFIRMED** | 31 + 7×31=217 + 8 = 256 (assembled-census form) |
| framing **46 / 194** | **CONFIRMED** | looped 22+4×6=46; unrolled 22+4×43=194 (43 = 41 arith layers + bitwise + cam) |
| dispatch **~120 (decode 80 + commit 40)** | **CONFIRMED** | P3 form: 2·39+2=80 decode, 39+1=40 commit — a *different* (leaner) accounting than the 256 |
| depth **15 @ radix 4096 = 5×3 limbs; 10 @ radix 2^17** | **CONFIRMED** | `summed_isa_depth` 15/10 |
| real cell **d≈4** vs d=64 proxy | **CONFIRMED + EXTENDED** | `ArithCell.d_model=4`; there are TWO proxies: d=64 (floorpush timing) AND d=896 (realizable Qwen2 shape) |

**Corrections/clarifications (not outright wrong, but needed for precision):**
1. **"bitwise 8" is convention-dependent.** 8 = bit-serial (radix-2) collapse; the
   nibble-LUT (radix-16) bitwise is **2974**. The 473/2559/2801/4887 totals use the
   bit-serial 8; the 3183/26119 totals use the LUT 2974.
2. **"per-op breakdown arith 153/2091" belongs to the ASSEMBLED (Family B) totals**, and
   the same 153/2091 also appears inside the LUT census (Family A) — consistent, but the
   two families differ in bitwise and in whether seq/dispatch is counted.
3. **Two dispatch numbers (256 and 120) are BOTH correct** for different fabrics: 256 =
   7-channel commit mux census; 120 = P3 lean FFN-decode + 1-gather.
4. **The 51 arith nonzero is triple-booked in the looped total** (ingest/div/mul); the
   true distinct-value arith floor is **51**, giving a distinct-value 39-op looped floor
   of **2,699** (vs the 2,801 replica total).
5. **The "min-param VM" has TWO census families** and every quoted total must name which:
   Family A (op-cells, nibble-LUT, no dispatch): 3183/26119. Family B (assembled machine,
   bit-serial, +dispatch +I/O): 473/2559 (31-op), 2801/4887 (39-op).

---

## 7. Byte-exactness + golden (re-verified this session)

- `clever_realtime_cells.py --n 1500`: **ALL CELLS BYTE-EXACT** (INGEST, ADD, SUB,
  DIV/MOD, MUL, CMP×6, SHL, SHR, LEA, OR/XOR/AND, LI/SI, LC/SC).
- `clever_vm_fullisa.verify_bit_serial_bitwise(n=5000)`: OR/AND/XOR all byte-exact,
  8 nonzero, depth 32 bit-rounds.
- `clever_nonzero_table.py --check`: asserts **unrolled == 26,119** and **looped ==
  3,183** — PASS.
- **Golden `174ece66edff1bb5ab8e9213e484bb1b9560f44ab6c23077a366491543d05637`
  UNCHANGED** (`python -m c4_min._fingerprint_build`). This doc + the census example
  files touch no build-path file.

## 8. Provenance (every number → the code it came from)

| number | source |
|--------|--------|
| ArithCell 51, Bitwise 2974, CAM 10 | `clever_realtime_cells.py` `count_nonzero()`, instantiated |
| 26119 unrolled / 3183 looped (Family A) | `clever_realtime_model.census_total_nonzero`, self-checked by `clever_nonzero_table.py --check` |
| 473/2559 (31-op), 2801/4887 (39-op), seq/dispatch 256, framing 46/194, bit-serial 8 | `clever_vm_fullisa.assembled_machine_census` + `syscall_param_account`, instantiated |
| stdin head 2328 | `clever_vm_fullisa._neural_io_head_nonzero(8)`, built `Attn` |
| dispatch 120 (decode 80 + commit 40) | `clever_p3_neural_dispatch` `param_nonzero` formulas (2N+2, N+1) |
| depth 15/10, 51 layers, 6 cells | `clever_shallow_radix_realtime.summed_isa_depth`, `clever_realtime_model.UNROLLED_FAMILIES/LOOPED_CELLS` |
| MUL limbs 4/8, direct-CAM O(1) | `clever_fp32_fullops` constants, `clever_minflop_heap_scale.py` |
| d_model 4 / 64 / 896 | `ArithCell.d_model`, `MINFLOP_DMODEL`, `CleverShapeModel.HIDDEN` |
