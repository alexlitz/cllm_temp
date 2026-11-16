# Flag-dim gate-subtraction: the layer-packing routing primitive (2026-09)

**Branch:** `fp32-flagdim-opus48` &nbsp; **Module:** `c4_min/fp32_flagdim_gate.py`
**Golden:** `174ece66` / `e50521f3` byte-identical (the module is a standalone
ADD with ZERO importers — off every build path; the fingerprint is re-confirmed
`174ece66` in-run).
**Status:** BUILT + byte-exact-verified off a REAL fp32 `blogspec_model.FFN` forward.

---

## 1. What this primitive is (and why it matters)

The whole c4 ISA needs to fit on stock Qwen2.5-0.5B's **fixed 24 physical layers**.
Naively, if op A needs 6 sequential SwiGLU stages and op B needs 21, storing them
one-after-another costs `6 + 21` layers — the **SUM** of every op's depth blows past
24. The fix is to make each physical layer **polymorphic**: layer `k` hosts op-A's
stage-`k` expert AND op-B's stage-`k` expert (and every other op's) in **disjoint
hidden-unit banks of the ONE shared SwiGLU MLP**, and a per-op flag selects which
bank actually contributes. Then a program that runs op A only lights op A's banks;
the model's effective depth is `max(depth_A, depth_B, …)`, **not the SUM**.

This is the *packing* primitive. It composes with the sibling `divide-depth`
measurement to assemble the whole ISA onto ≤24 shared layers.

## 2. The mechanism

The residual already carries a one-hot `OP_IS[op]` opcode flag (the opcode-decode
block writes it; `qwen_vanilla_vm.compile_ax_muldiv_override` already gates writes on
it via `nibble_alu32._guard`). We lift that flag to the **expert-gate level** of the
SwiGLU MLP.

For an expert (hidden unit) belonging to op `o`, subtract a large `K` from its gate
pre-activation proportional to `(1 - flag_o)`:

```
up'_o = up_o - K*(1 - flag_o)          flag_o = OP_IS[o] ∈ {0,1}
```

Authored per hidden unit (see `emit_flag_gated_bank`):

```
W_up[u, OP_IS+o] = K              # the flag lifts up by exactly K
b_up[u]          = 0.5*S - K      # active (flag=1): up = +0.5*S ; inactive (flag=0): up = 0.5*S - K
W_gate[u, ·]     = the op's write-expression
W_down[dst, u]   = value_scale / SILU_HALF
```

- **Active op** (`flag_o = 1`): `up = +0.5*S` **independent of K** → `silu(0.5*S) = SILU_HALF`,
  and `W_down = value/SILU_HALF` recovers the write. This is the exact
  `nibble_alu32._guard` / `nibble_vm.compile_ffn` operating point the production
  model already uses.
- **Inactive op** (`flag_o = 0`): `up = 0.5*S - K` → `silu(up) → ~0`, so that expert's
  `silu(up)·gate` contribution → ~0. **Only the active op's bank contributes.**

Result: layer `k` does op-A-stage-`k` **OR** op-B-stage-`k` … flag-selected → the 24
physical layers are polymorphic → **model depth = max-op-depth, not sum**.

## 3. The byte-exact gate (the leak) — chosen K + measured margin

`silu(up - K)` is tiny but **not exactly 0** for finite K, and the down-projected
value can be large, so an inactive expert leaks `silu(up-K)·gate` into the residual.
This must sit **below the byte-decode threshold**. The VM's requant is an INTEGER snap
(`floor(x+0.5)` / integer-vocab argmax, `nibble_vm._snap_lane`), so the safety margin
is **0.5** minus any competing residue.

**Measured, isolated inactive-expert leak** (real FFN forward; 16-bit gated value 65535,
the largest the substrate carries):

| K       | inactive `up`  | measured leak | sub-threshold (<0.5) | bit-exact 0.0 |
|---------|----------------|---------------|----------------------|---------------|
| 0.5·S   | 0              | 0.0           | yes                  | yes (silu(0)=0, FRAGILE) |
| 1.0·S   | −0.5·S = −30   | 6.13e-09      | yes                  | no            |
| 1.5·S   | −1.0·S = −60   | 1.15e-21      | yes                  | no            |
| **2.0·S** | **−1.5·S = −90** | **0.0**   | **yes**              | **yes (silu underflows in fp32, ROBUST)** |
| 3.0·S   | −2.5·S = −150  | 0.0           | yes                  | yes           |

`S = 60`, `SILU_HALF = silu(0.5·S) = 30`.

### Recommended K for the full op set: **K = 2·S = 120**

At `K = 2·S`, an inactive expert's `up ≤ −1.5·S = −90`, and `silu(−90)` **underflows
to EXACTLY 0.0 in fp32**. So:

- the inactive-expert leak is **identically zero (bit-exact)**, not merely
  sub-threshold — co-location consumes **ZERO** of the 0.5 decode margin,
- this holds **regardless of the gated value magnitude** (65535 → 0.0) **or the
  number of co-located ops** (a whole layer of inactive banks each contributes 0.0),
- unlike `K = 0.5·S` (which also hits silu(0)=0 but is FRAGILE — any residue in the
  up-preactivation slides it off 0 into the linear-leak regime), `K = 2·S` underflows
  the whole `up ≤ −1.5·S` neighborhood, so it is immune to up-residue.

The classic `nibble_alu32._guard` point is `K = 1·S` (inactive up = −0.5·S, leak
~1e-13·value). It is sub-threshold and already used in production, but is **not**
bit-exact-zero; for the packing use (many inactive banks per layer, large gated
values) `K = 2·S` is the safe recommendation.

## 4. Active-path residue is the substrate's, not the primitive's

The active op's raw fp32 residue is ~1.5e-5 for a byte-value write (`1/SILU_HALF =
1/30` is not fp32-representable, so `30·value·(1/30)` carries a ULP). This is
**IDENTICAL** to the production `nibble_alu32._guard` write (verified: same
240.00001525878906 for `16·15`) — it is inherent to the fp32 SwiGLU substrate and is
recovered exactly by the integer-snap decode (`floor(240.00001+0.5) = 240`). The
flag gate introduces **nothing** on top of it.

## 5. Proofs (all measured off a REAL fp32 forward, `python -m c4_min.fp32_flagdim_gate`)

1. **CO-LOCATION (a pair):** AND + OR experts on ONE physical SwiGLU layer (4 hidden
   units, 2 each), flag-selected. Each op active → byte-exact (integer-snap decode
   err 0 over a 32-input battery); the co-located inactive op's expert → **bit-exact
   0.0 leak** at K=2·S.
2. **N-OP CO-LOCATION (scaling):** AND/OR/XOR/ADD — FOUR ops' experts ALL on ONE
   physical layer, each writing its own result band. Each active op byte-exact; every
   OTHER co-located op bit-exact 0.0. Proves the primitive packs **arbitrarily many**
   ops per layer.
3. **DEPTH = MAX not SUM:** a deep op (MUL, 6 stages) + a shallow op (ADD, 1 stage)
   co-located on SHARED physical layers → `n_stored = 6 = max(6,1)`, **NOT** the sum 7.
   Both byte-exact on their own step; the other op gate-silent (leak 0.0);
   `n_stored == n_applied` (non-looping).
4. **K SWEEP:** the leak table in §3, measured through a real FFN forward.

Pure fp32 asserted (0 float64 params). d ≤ 896 / 0.5B geometry: the primitive is a
per-layer SwiGLU authoring pattern, orthogonal to width — it adds hidden units to a
layer, not residual dims (banks share the existing `OP_IS` flag band).

## 6. Compute semantics — honest note

The flag-gating makes the **CONTRIBUTION** sparse: only the active op's expert bank
contributes; every inactive bank multiplies by (a fp32-underflowed) 0. This is
consistent with the sparse/gather model. **No dense-GEMM perf number is claimed
here** — stock Qwen computes ALL hidden units then gates by the flag (dense compute,
sparse contribution). This is a byte-exact **CORRECTNESS** primitive. The
perf/gather path (`c4_min/moe_top1.Top1RoutedFFN`: argmax the flag → gather only the
active op's rows → SwiGLU on just those) is a **separate, orthogonal** optimisation
that runs the same weights and is argmax-identical.

## 7. Relation to `moe_top1.py` and `MOE_ROUTING_AUDIT.md`

- `moe_top1.Top1RoutedFFN` is the **perf** view: hard top-1 gather of the active op's
  units from an already-compiled guard-gated SwiGLU. It reads back the `W_up[u,OP_IS+o]`
  guard (the K weight here) to recover which op each unit belongs to.
- `MOE_ROUTING_AUDIT.md`'s `StandardMoEFFN` blends **separate expert MLPs** by opcode
  weight *after* each runs (`x + Σ w_i·(expert_i(x)−x)`).
- This primitive is the **finest-grained correctness** view: experts are disjoint
  hidden-unit banks **inside ONE shared SwiGLU**, gated at the hidden-unit
  pre-activation, so the inactive contribution is **bit-exact 0.0** (not a soft-blend
  residue). It is what makes the physical-layer packing byte-exact.
