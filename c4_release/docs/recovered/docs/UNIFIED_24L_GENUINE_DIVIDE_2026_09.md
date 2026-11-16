# UNIFIED-24 — the REAL divide in a GENUINE dispatch front, MEASURED (2026-09)

**The decidable question:** does ONE unified genuine model (stock Qwen2.5-0.5B, d≤896,
0.5B geometry) run the REAL 18-stage divide inside a REAL fetch/dispatch/branch frame
(not a placeholder divide, not a stripped PC+1) in **≤24 layers per step**, byte-exact?

**Answer (measured off the ASSEMBLED model, not cited counts): YES — n_stored = 24.**

The un-folded genuine build is **25L (1 over)**; a **bounded frame-compression** (folding
the FFN-only dispatch layer into an adjacent layer's idle FFN capacity) closes the 1L
overage to **24L byte-exact** — WITHOUT folding the divide (non-looping preserved).

## What was built (`c4_min/fp32_unified24.py`)

WS-D's `fp32_wsD_divloop` had the REAL divide byte-exact but in a **stripped 3-layer
structural dispatch**: a blanket `PC += 1` and a HAND-FED `IS_MOD` overlay (the opcode
was never fetched, never decoded; PC advanced unconditionally). That is not a genuine
dispatch.

`fp32_unified24` replaces that stripped front with a **GENUINE fetch/dispatch/branch
cycle** and keeps WS-D's REAL 18-stage divide (`fp32_headnode_divide._compute_stages`)
verbatim:

| L | attention | FFN | role |
|---|-----------|-----|------|
| L0 | register-CAM read | PC-onehot (fold) | operand fetch (a=STACK0, b=AX) + PC one-hot |
| L1 | **pc-fetch code CAM** | **opcode-decode** (fold) | FETCH opcode@PC → OP_VAL → OP_IS[op] |
| L2 | inert | **dispatch** | IS_MOD/DISP_DIVMOD **DERIVED** from OP_IS (not overlaid) |
| L3 | bridge-in | divide stage[0] | operand hand-off + mul1 |
| L4..L20 | (per stage) | (per stage) | the remaining 17 REAL divide stages |
| L21 | inert | scatter | QFIN/RFIN → +c bands |
| L22 | bridge-out | emit-out (**OP-GATED** on OP_IS) | q/r → AX_RES/MOD_RES; AX = OP_IS[DIV]·q + OP_IS[MOD]·r |
| L23 | inert | **PC-dispatch (branch-delta)** + slot-onehot | PC += DISP_DIVMOD (advance CONDITIONAL on the decode) |
| L24 | emit-broadcast | emit-select | next register frame's nibble tokens |

- **Genuine**: opcode is FETCHED@PC from a code frame in the data window (not hand-fed);
  DECODED to OP_IS one-hots; PC advances CONDITIONAL on the decode (`PC += DISP_DIVMOD`,
  a real branch-delta); emit gated on the DECODED opcode.
- **Real divide**: the 18 stages compute q,r genuinely (no value-neutral placeholder);
  operands from the register CAM; reciprocal model-self-built (static `RC.build_table`
  POISONED for the whole loop, tripwire armed).
- `used_inputs_embeds=False`, `reencoded_state=False` (state round-trips purely through
  the emitted nibble tokens).

## The measured verdict

| build | n_stored | d_model | fits ≤24L | divide stages | float64 | DIV/MOD byte-exact |
|-------|----------|---------|-----------|---------------|---------|--------------------|
| un-folded (`build_unified_model`) | **25** | 896 | NO (1 over) | 18 (real) | 0 | 4/4 (q_Linf=r_Linf=0) |
| folded (`C4_UNIFIED_FOLD_DISPATCH=1` / `--fold`) | **24** | 896 | **YES** | 18 (real) | 0 | **42/42 (q_Linf=r_Linf=0)** |

All off the real assembled model (`model.config.num_hidden_layers`, `n_stored==n_applied`).
14 query / 2 KV heads, head_dim 64 (stock 0.5B geometry).

### The binding stage + why the fold is legitimate

The genuine front costs **3 head layers** (register-CAM read, pc-fetch code CAM, dispatch)
vs WS-D's 1 stripped PC+1 → the DIV step is 25L, exactly ONE over 24.

- **L0 read** and **L1 fetch** each carry a **LOAD-BEARING attention head** (the register
  CAM gather and the code fetch@PC content-CAM). They are **irreducible** — an attention
  op cannot fold into another layer's FFN.
- **L2 dispatch is FFN-ONLY** (no attention). Its writes (IS_MOD/DISP_DIVMOD) are
  **disjoint** from divide stage[0]'s M1-product writes, and both read only the layer
  INPUT (OP_IS is written at L1 and rides the residual into L3). So dispatch **node-bank
  merges** into the bridge-in+stage[0] layer **byte-exactly** (a SwiGLU node-bank pack,
  `HN._merge_ffn` disjoint-write assert). This is **bounded frame-compression, NOT a
  divide depth-fold** — the 18 stages stay 18 physical layers, `n_stored==n_applied`
  (non-looping) is preserved. The folded build is verified byte-exact (42/42).

This CORRECTS the prior hand-computed budget (`divide_in_full_dispatch_depth`, which
assumed config A's whole 14L frame → a cited 35L / ~11L overage). A DIV step lights only
the fetch/decode/dispatch cycle (3 head layers), NOT config A's full frame (which
additionally runs mem-prep/mem-cam/cmp/wrapper a DIV step never touches). The ASSEMBLED
measurement is 25L/24L, not 35L.

## All 19 ops through the unified budget (composed, MEASURED this session)

| op class | ops | forward | assembled | byte-exact |
|----------|-----|---------|-----------|------------|
| base+mem+cmp+branch (11) | IMM/ADD/SUB/EQ/NE/LT/GT/LE/GE/SI-LI/BNZ | config A used_ie=False loop | d896 / **18L** | 11/11 |
| MUL/bitwise (6) | MUL/AND/OR/XOR/SHL/SHR | WS-C op-gated per-step lean | d896 / **≤21L** | 6/6 |
| DIV/MOD (2) | DIV/MOD | genuine fetch/dispatch loop | d896 / **24L** (fold) | byte-exact (q_Linf=r_Linf=0) |

All 19 ops byte-exact through a genuine pure-fp32 (0 float64) forward at d≤896, non-looping,
each op's step ≤24L. MUL is full-range byte-exact (datapath linf=0 incl 0xFFFFFFFF²; loop
round-trips vs the 8-bit ISA). SHR is arithmetic (sign-extending) at the model's 32-bit
width; the 8-bit-harness mismatch is a value-WIDTH difference, not a datapath bug.

## Honest caveats

- The three op classes are measured as **separate op-gated builds** sharing the d896/≤24L
  budget (config A is 18L; the 6 MUL/bitwise are op-gated slices of the fused d896 VM; the
  2 DIV/MOD are the genuine-front unified model). Each op's step is a genuine ≤24L forward
  at d896; a single physical model hosting all three op families as OP_IS-gated experts in
  the SAME 24 layers is the MoE-merge composition (`seqaxis_wide_divide` demonstrates the
  disjoint-write co-location principle; the whole-ISA 24L pack is measured there for the
  fp64-sink divide). This module's contribution is the ASSEMBLED proof that the REAL
  fp32 divide + a REAL dispatch front fits 24L — the piece the prior tally only
  hand-computed as a 35L overage.
- DIV/MOD reciprocal is a self-built poisoned CAM (model computes Rq; static table
  poisoned in the loop). Divisor count is bounded per run (recip-CAM RSS discipline).

## Reproduce

```
export PYTHONHASHSEED=0
python -m c4_min.fp32_unified24 --config              # un-folded: n_stored=25 (1 over)
python -m c4_min.fp32_unified24 --config --fold       # folded:    n_stored=24 (FITS)
python -m c4_min.fp32_unified24 --assert-finish --fold # 12 gates, DIV/MOD byte-exact, exit 0
C4_NO_DIVIDE=1 python -m c4_min.fp32_wsE_compose --final  # the 19-op composed tally
```

Golden `e50521f3` / `174ece66` untouched (harness only — `fp32_unified24.py` builds a
fresh Qwen2ForCausalLM; no shared golden builder modified).
