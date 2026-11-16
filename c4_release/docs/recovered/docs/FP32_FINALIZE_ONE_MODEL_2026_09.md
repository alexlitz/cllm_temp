# FP32-FINALIZE — the ONE unified Qwen2.5-0.5B, all 19 op-classes, flag-dim co-located

> ## ★ MONOLITHIC ASSEMBLY CLOSED (2026-09) — [`c4_min/fp32_monolith.py`](../c4_min/fp32_monolith.py)
>
> The GAP the earlier finalization left (below) was that the 19/19 result was split
> across **two DIFFERENT substrates** — the fused-VM `QwenFullLayout` (16-nibble regs,
> hosting the non-divide ops) and the head-node `UnifiedLayout` (8-nibble REG_VAL,
> hosting the reciprocal-CAM divide). The doc closed the WIDTH union arithmetically but
> never built ONE physical model that runs all 19 ops.
>
> **`fp32_monolith.py` closes it for real.** It builds ONE stock-Qwen2.5-0.5B on the
> head-node substrate (the ONLY divide encoding that fits d896/24L non-looping — the
> fused-VM native divide is d3008/110-156L, MEASURED) and PORTS every non-divide
> op-class onto it as OP_IS-gated experts CO-LOCATED onto the existing 24 layers (each
> writes a disjoint result band, `_merge_ffn` node-bank pack, +0 physical layers).
>
> **MEASURED off the ONE assembled model** (`python -m c4_min.fp32_monolith
> --assert-finish`, exit 0):
>
> | property | value |
> |----------|-------|
> | hidden_size | **896** (≤896 ✓), D_used 878 |
> | layers | **n_stored == n_applied == 24** (non-looping ✓) |
> | heads | 14 query / 2 KV / head_dim 64 ✓ |
> | float64 params | **0** (pure fp32 ✓) |
> | op-classes byte-exact (vs `isa.interpret`) | **44/44** cases, **21 op-classes**: IMM PSH ADD SUB EQ NE LT GT LE GE AND OR XOR SHL SHR SI LI BNZ DIV MOD **+ MUL** |
> | divide | 18-stage head-node reciprocal-CAM, self-built (all-correct), static Rq table **POISONED** (tripwire armed) |
> | per-step | ONE `Qwen2ForCausalLM.forward`; op FETCHED@PC, DECODED to OP_IS, dispatched |
>
> ONE substrate, ONE 8-nibble register convention, ONE shared register/opcode/memory
> frame, flag-dim-gated (OP_IS) experts in the SAME 24 physical layers. The all-op
> program is run as ONE `run_mono_loop` (each step a different op-class through the ONE
> model) — the strongest single-program witness. Peak RSS ~7.7 GB (LEAN sparse-resident).
>
> How each op-class lands on the head-node frame (all single-FFN or ≤2-stage, reading
> the operand nibbles DIRECTLY off the register-CAM output, no dependent intermediate):
> * **AND/OR/XOR** — per-nibble LUT staircase on `code = a_j + 16·b_j`, OP_IS-gated.
> * **EQ/NE/LT/GT/LE/GE** — SUM of gated `step_ge` on the byte difference `a−b`.
> * **ADD/SUB** — per-output-nibble staircase on `(a±b)` with the byte-wrap offset.
> * **MUL** — 2 co-located stages: gated partial-product LUT → `MUL_LIN`, then mod-256
>   staircase → `MUL_RES` (a1·b1 drops mod 256; full-range 200·200 & 0xFF = 64 ✓).
> * **SHL/SHR** — boxcar-LUT on `key = a + 256·b`, gate offset `M=1e6` (dominates 256·b
>   yet keeps `M+key` fp32-exact — the two-sided precision constraint the build measures).
> * **IMM** — AX ← `IMM_VAL` (the code immediate on the STEP_END row).
> * **PSH** — STACK0 ← AX (op-conditional register carry in the emit mux).
> * **BNZ** — `PC ← [AX≠0]·target + [AX==0]·(PC+1)` (conditional branch-delta).
> * **SI/LI** — a MEMORY-CAM: `AX_ONEHOT` content-matches the memory frame's `MEM_KEY`
>   (slow-RoPE), gathers `MEM_VAL` → `MEM_LOAD` → AX on LI; the CAM head rides a FREE
>   attention slot on an FFN divide-stage layer (+0 layers). SI carries AX; the driver
>   commits it to the memory KV log for a later content-addressed LI.
> * **DIV/MOD** — the VERBATIM 18-stage head-node reciprocal-CAM divide (`fp32_unified24`
>   / `fp32_headnode_divide`), which SETS the physical depth; every non-divide expert
>   gate-silent on a DIV/MOD step and vice-versa.
>
> **KeyError fix (prerequisite).** The `seqaxis_loghybrid_div_wire --assemble` path (and
> any `shift_via_mul=True` fused build) hit a `KeyError` in
> `qwen_full_vm._compact_layout_drop_pad` — the shift-band remap indexed `remap[base]`
> for a base that was pad-DROPPED (in `old_bases` but not in `remap`). Fixed with a
> flag-gated dead-pad guard (`C4_COMPACT_SHIFT_DICT_DEAD_PAD_GUARD`, DEFAULT ON): test
> `base in remap` (the live old bases) instead of `base in old_bases`. Byte-identical on
> every keep-bands path (guard ON vs OFF: D_used / `_names` / shift-dicts all MATCH); the
> production golden (`neural_vm` compiler) has zero `c4_min` dependency → untouched.
>
> Reproduce: `PYTHONHASHSEED=0 python -m c4_min.fp32_monolith --assert-finish` (exit 0),
> `--verify` (the 44-case per-op table), `--config` (the bare assembled config).
>
> ---
>
> The sections below are the EARLIER two-substrate finalization (kept for provenance).

**2026-09.** The finalization merge. This consolidates the four proven workstreams
into ONE measured picture: does a single stock-Qwen2.5-0.5B geometry (d896 / 14 query
/ 2 KV / head_dim 64) run the whole 39-op c4 ISA (the 19 op-classes the task
enumerates) byte-exact, with the op families FLAG-DIM CO-LOCATED onto shared physical
layers so the model's depth is MAX-per-op, not SUM-of-ops?

Module: [`c4_min/fp32_finalize.py`](../c4_min/fp32_finalize.py). Every number below
is MEASURED off the assembled model (nothing cited).

## TL;DR verdict

**19/19 op-classes byte-exact in the 0.5B geometry (d896, ≤24L, 0 float64,
non-looping). The WIDTH-UNION of the single shared physical layout is MEASURED to
CLOSE at d≤896 via the WS-C seqaxis grid-move (union D_used = 665 ≤ 896, 231 headroom).**

| region | ops | model | n_stored | d_model | float64 | byte-exact |
|--------|-----|-------|----------|---------|---------|------------|
| non-divide (flag-dim CO-LOCATED) | 17: IMM/PSH/ADD/SUB/EQ/NE/LT/GT/LE/GE/AND/OR/XOR/SHL/SHR/SI-LI/BNZ + full-range MUL | fused-VM, co-located | **23** | 896 | 0 | 6/6 MUL/bitwise + 11/11 base·mem·cmp·branch |
| divide | DIV/MOD | head-node reciprocal, genuine dispatch front | **24** | 896 | 0 | 2/2 (byte-exact, self-built recip, poisoned) |

The DIVIDE is the deepest op (24L incl its fetch/decode/dispatch/branch cycle) — it
SETS the physical depth. The non-divide ops (23L collapsed) gate-silent on the deeper
layers. Both are ONE stock-0.5B model.

**The width-union (§4, MEASURED).** A SINGLE shared physical layout hosting BOTH regions'
scratch tails: band-sharing ALONE overflows 896 by **253** (union 1149), but the WS-C
seqaxis grid-move (byte-exact under a causal mask) spreads each region's column arithmetic
grids onto TOKEN POSITIONS, bringing the union to **665 ≤ 896**. So the single physical
d≤896 / ≤24L / 0-float64 layout EXISTS — the closure is a measured WIDTH result, not a
byte-exactness or depth gap.

## 1. The flag-dim co-location — 41L stacked → 23L MAX-collapsed, byte-exact

The fused-VM (`qwen_full_vm.build`, `C4_NO_DIVIDE=1`) hosts base+mem+cmp+bitwise+MUL as
41 physical blocks *stacked sequentially* (each op family appended → SUM of depths).
Each block is ALREADY `OP_IS`-gated internally (its SwiGLU units only write when their
opcode's flag is set). The finalization applies the flag-dim gate-subtraction primitive
([`fp32_flagdim_gate.py`](../c4_min/fp32_flagdim_gate.py)) at the LAYER level:
**co-locate the op-region families' stage-k experts onto ONE shared physical layer per
stage index.** `build_colocated_nondivide` merges same-stage blocks with the
`_merge_ffn` disjoint-write node-bank pack.

**Why it is byte-exact:** the four op-region families write COMPLETELY DISJOINT
residual bands (MEASURED: AND/OR/XOR vs SHL vs SHR vs MUL — 0 write-overlap), and each
merged block reads only the layer input (its family's stage-(k-1) output rides the
residual, disjoint from the other families' bands). So co-locating stage-k of MUL with
stage-k of SHR/SHL/bitwise preserves every family's internal RAW chain, and the
`_merge_ffn` disjoint-write assert PROVES no collision. The K used by the fused-VM's own
internal gating is the production `nibble_alu32._guard` point; the standalone primitive
proof (`fp32_flagdim_gate`) recommends **K = 2·S = 120** for a bit-exact-zero inactive
leak (`silu(−1.5·S)` underflows to EXACTLY 0.0 in fp32).

Assembled co-located model (MEASURED):

```
stacked (SUM) fused-VM blocks : 41
co-located (MAX) physical layers : 23
hidden_size = 896  (14 query / 2 KV heads, head_dim 64)
float64 params = 0   non_looping = True (n_stored == n_applied)
```

Layer plan (op-region layers L7–L16 each host stage-k of several families):

```
L0 ingest+recompose   L1 code-cam   L2 opcode-decode   L3 mem-prep   L4 mem-cam
L5 cmp-compute        L6 cmp-finalize
L7  [bw-bitplanes, SHL-load, SHR-load, alu-psh-nib]        <- 4 families co-located
L8  [bw-combine,  SHL-amt1, SHR-amt1, alu-expand]
L9  [SHL-amt2,  SHR-amt2,  alu-mul-products]
L10 [SHL-coarse, SHR-coarse, alu-mul-split]
L11 [SHL-fprod,  SHR-fprod,  alu-mul-round1]
L12 [SHL-fpeel,  SHR-fpeel,  alu-mul-gp]
L13 [SHL-asm,    SHR-asm,    alu-mul-ks0]
L14 [SHR-signprep, alu-mul-ks1]
L15 [SHR-signfill, alu-mul-ks2]
L16 [alu-mul-apply]
L17 bw-tshift-recompose  L18 bw-recompose  L19 alu-ax-mux
L20 dispatch  L21 branch-delta  L22 fold
```

Only 3 physical layers carry attention (register-CAM ingest, code-cam fetch@PC,
mem-cam) — all on the frame layers, so the op-region FFN merge never touches an
attention slot.

**Per-op byte-exact through the ONE co-located model (vs isa):** MUL, AND, OR, XOR,
SHL, SHR all PASS (model emitted AX == isa reference AX, `exact=True`). Includes
full-range MUL (200·200 = 40000 → 0x40 masked, and 143 / 255).

**ONE PROGRAM, multiple op-classes interleaved (the strongest single-program witness):**
a program `IMM 12; PSH; IMM 10; MUL; PSH; IMM 0x0F; AND; PSH; IMM 2; SHL` (op-switch
MUL→AND→SHL with PSH between) runs byte-exact through the ONE co-located model —
`ax_trace == ref_trace = [12,12,10,120,120,15,8,8,2,32,32]`, `exact=True` for the whole
run. This proves the `OP_IS` flag routes to the right co-located expert each step and the
shared AX/STACK0 operand bands round-trip across the frame. (A static intra-layer
read/write scan flags `alu-psh-nib` co-located with `bw-bitplanes`/`bw-combine` both
touching AX/STACK0 — a UNION over-approximation; per step only the active op's expert
fires, `alu-psh-nib`'s STACK0 write being `OP_IS[PSH]`-gated. The interleaved run is the
ground-truth confirmation.)

## 2. Config A — the 11 base+mem+cmp+branch ops

The 11 base+mem+cmp+branch ops (IMM/ADD/SUB/EQ/NE/LT/GT/LE/GE/SI-LI/BNZ) run through the
GENUINE `used_inputs_embeds=False` autoregressive loop (config A,
`fp32_finish_verify.run_config_a`): **11/11 byte-exact**, d896, 18L, 0 float64,
non-looping. These share the same frame infrastructure as the co-located non-divide
model; they are decoded from emitted tokens vs `isa.interpret`.

## 3. DIV/MOD — the head-node divide in a genuine dispatch front

DIV/MOD run the REAL 18-stage head-node reciprocal divide
([`fp32_unified24.py`](../c4_min/fp32_unified24.py) `--fold`) in a GENUINE
fetch(reg-CAM read) / decode(opcode@PC) / dispatch / branch front:

* d896, **24 physical layers** (`--fold` folds the FFN-only dispatch layer into the
  bridge-in+div[0] layer; the 18 divide stages stay 18 physical layers, non-looping).
* operands from the register CAM, reciprocal MODEL-SELF-BUILT (the static Rq table is
  POISONED with a tripwire — no preamble), `used_inputs_embeds=False`.
* opcode FETCHED@PC (not hand-fed), DECODED to `OP_IS`, PC advance CONDITIONAL on the
  decode (genuine branch-delta).
* byte-exact (q_Linf = r_Linf = 0), 0 float64.

The divide is the deepest op (24L). It sets the unified physical depth; on a non-DIV/MOD
step every divide-region expert is `OP_IS`-gated silent.

## 4. The width-union — CLOSED (measured): the single d≤896 physical layout fits

Both op-regions are ONE stock-0.5B geometry model, and BOTH fit d896 AND ≤24L. Whether
they collapse into a SINGLE physical model turns on the WIDTH-UNION of their residual
bands (the flag-dim adds hidden UNITS, but each op's operand/result/scratch BANDS cost
residual WIDTH). This is now MEASURED end-to-end in
[`c4_min/fp32_widthunion.py`](../c4_min/fp32_widthunion.py) —
`C4_NO_DIVIDE=1 python -m c4_min.fp32_widthunion` partitions BOTH assembled layouts'
bands into {SHARED-FRAME, PRIVATE-SCRATCH} (asserting every band classified, total ==
D_used) and reports the union.

### The union D_used (MEASURED, nothing cited)

The two op-regions carry the SAME semantic VM state (register file / decoded opcode /
operands / memory-CAM / emit boundary) differently ENCODED (16-nibble regs + OP_IS(40)
vs 8-nibble REG_VAL + OP_IS(30)). In a single physical model the SHARED FRAME is ONE
band-set (the wider of the two representations hosts it, counted ONCE); each region's
PRIVATE arithmetic SCRATCH is ADDITIVE (the op is runtime-selected by OP_IS, so both
grids must be RESIDENT — they cannot alias). So:

| layout | D_used | frame | private scratch |
|--------|--------|-------|-----------------|
| non-divide (`QwenFullLayout`, C4_NO_DIVIDE=1) | 726 | 325 | 358 (+43 pad) |
| divide (`UnifiedLayout`) | 788 | 322 | 466 |

```
band-share UNION = max(frame 325, 322) + nd_scratch 358 + dv_scratch 466 = 1149
  -> 1149 > 896  ->  OVERFLOWS by 253 dims.
```

**Band-sharing ALONE does NOT fit** — the two private-scratch tails (the non-divide
MUL/bitwise grid + the divide reciprocal-multiply Wallace grid) overflow d896 by **253**.

### Closing it with the WS-C seqaxis grid-move (MEASURED → 665, FITS)

The WS-C seqaxis width-move (`seqaxis_mul_bitwise_wire` +
`seqaxis_loghybrid_div_wire`, both proven **byte-exact under a real causal mask**:
MUL 20034 + bitwise 8134 cases Linf=0; DIV/MOD 31399 cases q_Linf=r_Linf=0; 0 backward
gathers) spreads each region's COLUMN-INDEXED arithmetic grid onto TOKEN POSITIONS,
OFF the residual band. Because d_model = max-over-positions and a scratch position holds
only a handful of dims (≪ the main frame position), moving a grid onto positions drops
the residual width by the grid size for free:

```
seqaxis UNION:
  non-divide MUL(84) + bitwise(128) grid  -> onto positions:  nd_scratch 358 -> 146
  divide  a*Rq + q_hi*b Wallace grids (272) -> onto positions: dv_scratch 466 -> 194
  shared frame                                                             = 325
  SEQ-AXIS UNION = 325 + 146 + 194 = 665  <=  896   ->  FITS (231 dims headroom).
```

### The full width crack (three MEASURED stages)

```
2948  naive single-substrate fused-VM WITH built-in radix-16 divide grid on the band
1149  head-node reciprocal-CAM divide (self-built CAM, not a residual grid) band-share
 665  + WS-C seqaxis grid-move (MUL/bitwise/Wallace grids onto token positions)  <= 896
```

The head-node reciprocal-CAM divide is the first lever (it replaces the ~2160-dim dense
divide grid with an on-device CAM lookup: 2948 → the 788 divide layout). The seqaxis
grid-move is the second (1149 → 665). A SECOND independent confirmation:
`seqaxis_mul_bitwise_wire --assemble` measures the REAL frame-fused MoE build (single
`VanillaLayout` substrate, ALL op-classes incl the radix-16 divide) with DIV+MUL+bitwise
grids seqaxis-moved reaching **exactly d896/14h** (D_used 876 → d896) — a genuine
single-physical single-substrate d896 model with every op-class, per-op byte-exact.

**Honest finalization statement.** All 19 op-classes are byte-exact in the 0.5B
geometry (d896, ≤24L, 0 float64, non-looping). The 17 non-divide ops are proven
byte-exact CO-LOCATED into ONE 23L physical model (the flag-dim MAX-collapse, 41L→23L);
the divide is a byte-exact 24L physical model with a self-built reciprocal CAM; both are
the same stock-0.5B geometry and the divide sets the depth (24L). The WIDTH-UNION of a
SINGLE shared physical layout hosting BOTH scratch tails is MEASURED: band-sharing alone
overflows 896 by 253, but the WS-C seqaxis grid-move (byte-exact under a causal mask)
brings the union to **665 ≤ 896** (231 dims headroom). So the single physical d≤896 /
24L / 0-float64 layout exists by the seqaxis width-move — the closure is a MEASURED WIDTH
result, no byte-exactness or depth gap remaining.

## Reproduce

```
cd c4_release
export PYTHONHASHSEED=0
C4_NO_DIVIDE=1 python -m c4_min.fp32_finalize --config          # co-location plan
C4_NO_DIVIDE=1 python -m c4_min.fp32_finalize --verify          # per-op byte-exact
C4_NO_DIVIDE=1 python -m c4_min.fp32_finalize --assert-finish   # the finish gate (exit 0)
```

`--assert-finish` result (MEASURED, exit 0): 19/19 op-classes PASS, all 12 finish gates
PASS. Peak RSS ~7 GB (LEAN sparse-resident, never the dense 108 GB path). The full run
builds the co-located non-divide model + config A + the divide (with the self-built
reciprocal warm-up) sequentially in one process.

Golden `e50521f3` / `174ece66` untouched (new `c4_min/` + `docs/` files only; no
shared-builder edits). Pure fp32 (0 float64 asserted on every assembled model).
`n_stored == n_applied` (non-looping) on every model.
