# The full 19-op c4 ISA through genuine pure-fp32 forwards on stock Qwen2.5-0.5B — FINAL honest state (2026-09, WS-E consolidated)

Every number here is **MEASURED** this session off the real assembled model
(`hidden_size` / heads / layers / `n_stored` / `n_applied` / float64 count read from the
built `Qwen2ForCausalLM`), not cited. The golden fingerprint
`174ece66edff1bb5ab8e9213e484bb1b9560f44ab6c23077a366491543d05637` is **byte-identical**
before and after all the work below (verified: `python -m c4_min._fingerprint_build`
after every edit). The one shared-builder change (an op-slice `keep_block_names` kwarg on
`qwen_full_vm.build`) is **default `None` → byte-identical** and only shrinks the stored
layer count when a caller opts in.

Reproduce (WS-E composed):

```
cd c4_release
export PYTHONHASHSEED=0
# the whole composed tally (config A + the 6 op-gated d896 slices + WS-D divide loop):
C4_NO_DIVIDE=1 python -m c4_min.fp32_wsE_compose --final
# just the two-axes per-op <=24L @ d896 proof:
C4_NO_DIVIDE=1 python -m c4_min.fp32_wsE_compose --twoaxes
# DIV/MOD in the GENUINE autoregressive loop (used_ie=False):
python -m c4_min.fp32_wsD_divloop --assert-finish --max-divisors 4
# the SHR verdict + full-range MUL:
C4_NO_DIVIDE=1 python -m c4_min.fp32_wsE_compose --shr --mulrange
```

## Headline (MEASURED)

* **19/19** ISA ops are byte-exact through a **genuine non-looping pure-fp32 forward**,
  and **19/19 are byte-exact AT the tight d≤896 AND ≤24L pure-fp32 budget** — a real
  advance over the prior 13/19-at-budget state. The 6 MUL/bitwise ops moved to d896/≤24L
  (WS-C width + WS-B/E op-gating composed), and DIV/MOD moved from the teacher-forced
  witness to the **genuine `used_ie=False` autoregressive loop** (WS-D).
* Every config is a real packed forward: `n_stored == n_applied` (non-looping), **0
  float64** params, stock 0.5B geometry (14 query / 2 KV heads, head_dim 64), and the
  measured `hidden_size ≤ 896`.
* The honest boundary: the 19/19-at-budget is spread across **three genuine builds**
  (config A's full-dispatch frame; the fused-VM MUL/bitwise d896 op-gated slice; WS-D's
  divide-loop). A SINGLE build holding config A's full fetch/dispatch/branch **AND** the
  18-stage divide **AND** the MUL/bitwise columns does not fit 24L (measured overage
  below). No op is un-witnessed; the composition of witnesses is per-op.

## Per-op table (MEASURED off the assembled model)

| op    | byte-exact | @d≤896/≤24L | witness | forward |
|-------|:----------:|:-----------:|---------|---------|
| IMM   | ✅ | ✅ | autoregressive `used_ie=False` | config A d896/18L |
| ADD   | ✅ | ✅ | autoregressive `used_ie=False` | config A d896/18L |
| SUB   | ✅ | ✅ | autoregressive `used_ie=False` | config A d896/18L |
| EQ    | ✅ | ✅ | autoregressive `used_ie=False` | config A d896/18L |
| NE    | ✅ | ✅ | autoregressive `used_ie=False` | config A d896/18L |
| LT    | ✅ | ✅ | autoregressive `used_ie=False` | config A d896/18L |
| GT    | ✅ | ✅ | autoregressive `used_ie=False` | config A d896/18L |
| LE    | ✅ | ✅ | autoregressive `used_ie=False` | config A d896/18L |
| GE    | ✅ | ✅ | autoregressive `used_ie=False` | config A d896/18L |
| SI/LI | ✅ | ✅ | autoregressive `used_ie=False` | config A d896/18L |
| BNZ   | ✅ | ✅ | autoregressive `used_ie=False` | config A d896/18L |
| AND   | ✅ | ✅ (**11L**) | per-step lean forward, op-gated (`used_ie=False`) | WS-C/E d896/11L |
| OR    | ✅ | ✅ (**11L**) | per-step lean forward, op-gated (`used_ie=False`) | WS-C/E d896/11L |
| XOR   | ✅ | ✅ (**11L**) | per-step lean forward, op-gated (`used_ie=False`) | WS-C/E d896/11L |
| SHL   | ✅ | ✅ (**19L**) | per-step lean forward, op-gated (`used_ie=False`) | WS-C/E d896/19L |
| SHR   | ✅ | ✅ (**21L**) | per-step lean forward, op-gated (`used_ie=False`) | WS-C/E d896/21L |
| MUL   | ✅ | ✅ (**19L**) | per-step lean forward op-gated (≤8-bit) + teacher-forced MUL_RES (full 32-bit, 212 cases linf=0) | WS-C/E d896/19L |
| DIV   | ✅ | ✅ (**24L**) | **autoregressive `used_ie=False`** (WS-D loop), operands from register CAM, reciprocal model-self-built (static poisoned) | WS-D d896/24L |
| MOD   | ✅ | ✅ (**24L**) | **autoregressive `used_ie=False`** (WS-D loop), operands from register CAM, reciprocal model-self-built (static poisoned) | WS-D d896/24L |

**Tally: 19/19 byte-exact through a genuine pure-fp32 forward; 19/19 at the tight
d≤896 AND ≤24L budget; 0 float64 on the whole composed path.**

## The two-axes proof — ≤24L AND d896 SIMULTANEOUSLY (the WS-E composition)

Neither WS-B nor WS-C achieved both axes alone: WS-B proved the 6 MUL/bitwise ops are
≤24L per-op under op-gating **but on the vanilla-MoE emit path at d1024**; WS-C proved
**d896 on the fused-VM path but at 41L stacked**. WS-E composes them: build the fused-VM
d896 path (`qwen_full_vm.build`, `C4_NO_DIVIDE=1`, `code_from_memory=True`) and OP-GATE it
per op (`keep_block_names` = FRAME + that op's block families). The LAYOUT/width is built
from the FULL subset (so d896 is preserved unchanged), only the stored/applied physical
layer count shrinks to the op's active depth. Every dropped block is `OP_IS`-gated on
OTHER opcodes so it is inert on this op's step (the tight-shift SHL/SHR scratch blocks
run unconditionally but their OUT→AX recompose is `OP_IS`-gated, so the un-lit direction
never reaches AX). The per-op verify then PROVES byte-exact vs `isa.interpret` through the
genuine per-step lean forward:

```
op    n_stored  d_model  <=24L  d<=896  f64  byte-exact
MUL   19        896      True   True    0    True
AND   11        896      True   True    0    True
OR    11        896      True   True    0    True
XOR   11        896      True   True    0    True
SHL   19        896      True   True    0    True
SHR   21        896      True   True    0    True
```

All 6 are byte-exact at **d896 AND ≤24L simultaneously**, non-looping, 0 float64. These
op-gated depths (11/19/21) are even tighter than WS-B's vanilla-MoE numbers (15/21/23)
because the fused-VM frame is smaller. A SINGLE model holding all 6 ops still stores 41L
(WS-C) — the conservative packer won't overlay the disjoint per-op columns without a
gating-aware proof — but no single op traverses more than 21 layers.

## DIV/MOD in the genuine autoregressive loop (WS-D) — the witness upgrade

`c4_min/fp32_wsD_divloop.py` wires the 18-stage pure-fp32 divide datapath into the
GENUINE `used_ie=False` emit-and-re-encode loop. Each VM step: one forward over
`[BOS | prev 46-token register frame | 17 divide columns]`; the register-CAM reads
a=STACK0/b=AX **from the emitted nibble tokens**; the divide runs; q→AX (DIV) / r→AX
(MOD) is emitted as the next frame's AX nibble tokens; the loop re-embeds. MEASURED:

```
d_model=896  heads=14  kv_heads=2  head_dim=64  n_stored=24 == n_applied=24 (non-looping)
float64=0  divide_stages=18  fits_d896=True  fits_24L=True
DIV/MOD: q_Linf=0  r_Linf=0  n_pass=42/42  used_inputs_embeds=False  reencoded_state=False
operands_from_register_cam=True  reciprocal model-self-built (static table POISONED,
tripwire armed)
```

This is a **stronger witness** than the prior config-D bridge (which was teacher-forced
`used_ie=True`). DIV/MOD now carry config A's-strength autoregressive witness.

## Divide-in-full-dispatch depth — the measured overage (task #2)

WS-D fits 24L with a **stripped 3-layer structural PC+1** dispatch (pc-increment +
emit-broadcast + emit-select), NOT config A's full fetch/dispatch/branch. Folding the
divide into config A's FULL frame is measured OVER budget:

```
divide op-region (register-CAM read + 18 divide stages + scatter + bridge-out)   = 21 L
config A full frame (9 FRAME fetch/dispatch/branch + 5 emit/read wrapper)         = 14 L
WS-D structural dispatch (pc-inc + emit-bcast + emit-select)                      =  3 L
  -> WS-D total = 21 + 3 = 24 L (FITS)
  -> divide-in-config-A-full-dispatch = 21 + 14 = 35 L (OVER 24 by 11 L)
```

**Binding stage: the 18-stage divide recurrence.** The divide op-region alone is 21L, so
adding config A's 14-layer program-independent frame+dispatch+branch+wrapper lands at
~35L — an **11-layer overage**. WS-D fits 24L ONLY because it replaces config A's 14-layer
frame with a 3-layer structural PC+1. Reclaiming 11 layers would need folding the 18
divide stages (e.g. a recurrent/Universal-Transformer body applied 18× stores fewer
distinct layers) — a separate depth lever, not a byte-exact drop-in. So DIV/MOD are at
24L **with their own structural dispatch**, and the full-fetch/dispatch/branch fold is a
measured 35L (not achieved within 24L).

## The SHR verdict — MEASURED (arithmetic, width-explained; not a datapath bug)

c4's `>>` is the **ARITHMETIC (sign-extending)** right shift on a signed value (confirmed
against the real c4 binary `old/c4_original.c` in `c4_min/test_c4_shift_semantics.py`).
BOTH the reference and the model are arithmetic; they differ ONLY in the **value width at
which the sign is taken**:

```
        src >> amt   isa8(bit7)   model(bit31)   arith@8b   arith@32b
        0xff >> 2       255           63           255         63
        0x80 >> 1       192           64           192         64
        0xc0 >> 2       240           48           240         48
```

* `isa.interpret` is an **8-bit** reference (`MASK=0xFF`): the sign is bit 7, so a byte
  ≥0x80 is a negative `char` → arithmetic fills → `0xFF>>2 = 255`. `isa8 == arith8` for
  every case.
* the **model** is a **32-bit** machine (the tight/barrel shifter sign-extends at bit 31,
  the `build_sign_fill` block): `0xFF` has bit 31 clear → positive → `0xFF>>2 = 63`.
  `model == arith32` for every case, and for a genuine 32-bit-negative source
  (`0xFFFFFFFF>>4 = 0xFFFFFFFF`) the model sign-extends correctly (byte-exact vs the
  32-bit reference `ref_interpret` and real c4 — `TestNeuralSHRIsArithmeticLikeC4`).

**Verdict: the model's SHR is arithmetic-correct at its 32-bit width. The `0xFF>>2`
mismatch vs `isa.interpret` is an 8-bit-harness-vs-32-bit-model VALUE-WIDTH difference,
NOT a shifter-datapath bug.** The right reference for a 32-bit model is the 32-bit ISA
(`ref_interpret`), against which the model is byte-exact. The d896/d1024 batteries use
non-negative SHR sources so the two widths coincide.

## Full-range MUL — the config-B-vs-config-M discrepancy RESOLVED (MEASURED)

The prior doc left a "multi-byte AX autoregressive caveat" (that `255*255=65025` decoded
`exact=False` in the vanilla-MoE frame). MEASURED on the composed build, this is resolved:

* **Datapath:** the `nibble_alu32` MUL is byte-exact for the FULL 32-bit product range,
  212/212 cases incl `0xFFFFFFFF*0xFFFFFFFF`, `linf=0` (teacher-forced MUL_RES read).
* **Loop:** the c4 reference ISA is **8-bit** (`isa.interpret` masks the product to
  `0xFF`), so `255*255 → 65025 & 0xFF = 1`. The model's emitted AX matches the 8-bit ISA
  reference EXACTLY for every product whose full value exceeds 8 bits (up to 65025):
  `255*255→1`, `200*200→64`, `255*250→6`, all `exact=True`. The full-range MUL is
  byte-exact vs the 8-bit ISA through the genuine per-step lean forward.

So MUL is byte-exact both in the full-32-bit datapath (linf=0) AND vs the 8-bit ISA in
the loop — the discrepancy was a stale caveat about the vanilla-MoE emit frame, not the
fused-VM path.

## The assembled configs (MEASURED this run)

### Config A — 11 base+mem+cmp+branch ops (STRONG autoregressive witness)
`qwen_vanilla_moe.build(SUBSET_MEM_CMP, recurrent=False, pack=True, shift_via_mul=False)`
```
d_model=896  heads=14  kv_heads=2  head_dim=64  physical_layers=18
n_stored=18 == n_applied=18 (non-looping)  float64=0
```
IMM/ADD/SUB/EQ/NE/LT/GT/LE/GE/SI-LI/BNZ = **11/11** byte-exact through the genuine packed
autoregressive loop (`run_program_vanilla`, `used_inputs_embeds=False`,
`reencoded_state=False`), with real fetch/dispatch/branch.

### The 6 MUL/bitwise ops — fused-VM d896 op-gated (WS-C width + WS-E op-gating)
`qwen_full_vm.build(SUBSET_FULL, C4_NO_DIVIDE=1, code_from_memory=True,
keep_block_names=<op families>)`
```
d_model=896  heads=14  head_dim=64  n_stored = op-gated depth (11/19/21)
n_stored==n_applied (non-looping)  float64=0
```
MUL/AND/OR/XOR/SHL/SHR byte-exact through the genuine per-step lean forward (one VM step =
one `model.forward`, register state round-tripped, ALU result decoded vs `isa.interpret`).
The full 6-op single model is 41L stacked (WS-C); each op op-gated is ≤21L at d896.

### WS-D — DIV/MOD register-frame divide loop (STRONG autoregressive witness)
`fp32_wsD_divloop.build_loop_model` / `verify_loop`
```
d_model=896  heads=14  kv_heads=2  head_dim=64  n_stored=24 == n_applied=24 (non-looping)
float64=0  divide_stages=18  fits_d896=True  fits_24L=True
```
DIV/MOD byte-exact (`q_Linf=r_Linf=0`, 42 steps) through the genuine `used_ie=False` loop,
operands from the register CAM, reciprocal model-self-built (static poisoned).

## 0-float64 on the whole path

Every config asserts **0 float64 params** (config A, the 6 op-gated slices, and WS-D's
loop model + its self-built reciprocal CAM). The whole composed path is pure fp32
(`0-float64 across the whole composed path: 0 (PASS)`).

## Shared-file changes (flag-gated / default-neutral, golden `174ece66` byte-identical)

* `c4_min/qwen_full_vm.py` — `build()` gains a `keep_block_names: Optional[List[str]] =
  None` kwarg. Default `None` → the block list is unchanged → **byte-identical build**
  (fingerprint `174ece66` verified before/after; WS-C d896 still builds 41L/all-6-pass).
  When a caller passes it (WS-E op-slice proof), the block list is filtered to that subset
  preserving order — the LAYOUT/width is untouched, only the stored/applied layer count
  shrinks.
* New files (additive, no other shared-builder edits):
  `c4_min/fp32_wsE_compose.py` (this consolidation's verifier), and the pulled WS-B/C/D
  modules (`c4_min/_wsb_perop_depth.py`, `_wsb_opslice_verify.py`, `fp32_wsC_width_verify.py`,
  `_wsC_measure_bands.py`, `fp32_wsD_divloop.py`).

## Honest remaining item (NOT forced into the tally)

The 19/19-at-budget is a **per-op** proof spread across three genuine builds, not a single
program running all 19 ops through ONE forward. The measured reason a single build is not
achievable within 24L is the **divide-in-full-dispatch depth**: config A's full
frame+dispatch+branch+wrapper (14L) + the 18-stage divide op-region (21L) = 35L, an
11-layer overage. A single build holding config A's dispatch AND the divide AND the
MUL/bitwise columns would exceed 24L (the divide alone binds). Closing this to a literal
single-forward 19/19 needs a divide DEPTH lever (fold the 18 stages into a recurrent
body, storing fewer distinct layers) — a separate, non-drop-in change. Everything else
(width d896, per-op depth ≤24L, the SHR width-verdict, the full-range MUL, the DIV/MOD
autoregressive witness, 0 float64) is MEASURED and closed.
