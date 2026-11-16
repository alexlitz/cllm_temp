# Self-Emulation TRUE full-step — UNROLLED clever VM + MoE-avoids-compute + sparse-COO (2026-09-05)

**Branch:** `selfemu-unrolled-moe-opus48`
**Tool:** `c4_min/_agent_selfemu_unrolled_moe.py`
(`PYTHONHASHSEED=0 python -m c4_min._agent_selfemu_unrolled_moe [--json out.json]`)
**Golden untouched:** additive files only (one `_agent_*` + this doc); no core/weight edit.
`e50521f3` / `174ece66` byte-identical (this file is off every model build path).
**RSS:** peak ~0.64 GB (torch import; no model build) — well under the 15 GB ceiling.

## The exact configuration measured (all three composed)

1. **UNROLLED clever full-ISA VM** — `examples/clever_vm_fullisa.py`
   (`FullISACleverVM`, the assembled fetch-decode-execute machine: bit-serial
   bitwise, limb-MUL, long-division DIV/MOD, direct-CAM memory, one-hot dispatch).
2. **MoE op-gating that AVOIDS compute** — the composition of two BYTE-EXACT levers:
   `c4_min/fp32_flagdim_gate.py` (flag-dim gate-subtraction, K=2·S=120: inactive
   experts silu-underflow to **exactly 0.0** in fp32) + `c4_min/step_block_skip.py`
   (`build_live_index`: run ONLY the decoded op's live blocks, skip the rest).
3. **sparse-COO** — `c4_min/selfhost/_matmul_coo_src.py` (iterate only non-zero
   edges; byte-exact, O(k) constant +101 draft-steps/nonzero).

## Byte-exact status of every lever (MEASURED this session)

| lever | proof run | result |
|---|---|---|
| UNROLLED clever full-ISA machine | `clever_vm_fullisa.py --fullisa` | 50-step program **L-inf=0**; **31/31** opcodes proven L-inf=0 |
| flag-dim MoE gate (K=2S) | `python -m c4_min.fp32_flagdim_gate` | ALL PROOFS PASS: active decode-err **0**, inactive leak **0.0** (bit-exact), depth=max-not-sum, **n_stored==n_applied** |
| doom block-skip | schedule + `_step_block_skip_verify` (corpus) | superset of decode-live set → byte-identical; **min 5 / mean 9 / max 17** live blocks of 238 |
| sparse-COO | `python -m c4_min.selfhost._matmul_coo_src` | draft VM == reference == numpy, **constant +101 steps/nonzero** (O(k)) |

## (1) UNROLLED stored nnz + NON-LOOPING — MEASURED

`assembled_machine_census()` — the honest TOTAL non-zero parameter count of the
running machine (bit-serial bitwise collapses the 16×16 nibble LUT):

| mode | arithmetic | bitwise | memory | seq/dispatch | framing/embed | **TOTAL nnz** |
|---|---|---|---|---|---|---|
| **UNROLLED** (stored = applied) | 2,091 | 8 | 10 | 256 | 194 | **2,559** |
| looped | 153 | 8 | 10 | 256 | 46 | 473 |

- **UNROLLED stored nnz = 2,559** (each op a distinct block chain; every arith/div/mul
  digit place a distinct stored layer). Arithmetic = 51-nnz shared cell × (arith 11 +
  div 10 + mul 20 = 41 places).
- **NON-LOOPING CONFIRMED:** applied depth = **75** stored places, each applied exactly
  once → **n_stored == n_applied = 75**. (The flag-dim gate proof independently confirms
  non-looping: PROOF 2 `n_stored==n_applied: True`.)
- looped 473 is the *distinct-cell* count — it **violates non-looping** (reuses one
  stored cell many times), so it is NOT the executed-or-stored number for this config.

## (2) MoE-AVOIDS-COMPUTE: EXECUTED MACs/step = the ACTIVE op's nnz — MEASURED

Under the composed flag-dim-gate + block-skip, per VM step ONLY the active op's
datapath computes (inactive experts bit-exact 0.0, dead blocks skipped). Executed
MACs/step = the active op's ALU-cell applied at its unrolled depth + the always-on
per-step FLOOR (fetch/decode/**active** dispatch slice + embed/lm-head framing = **38**
nnz — NOT the full 7×31 dispatch mux; the 30 dead opcodes' mux columns are gate-silent).

| op | ALU cell | places | alu nnz | +floor | **EXEC nnz/step** | dead-op-skip | fused fp64 ns | fp32 ns |
|---|---|---|---|---|---|---|---|---|
| ADD/SUB | arith(51) | 3 | 165 | 38 | **203** | 12.6× | 55.8 | 130.3 |
| DIV/MOD | arith(51) | 3 | 165 | 38 | **203** | 12.6× | 55.8 | 130.3 |
| MUL | arith(51) | 6 | 330 | 38 | **368** | 7.0× | 101.2 | 236.3 |
| SHL/SHR/CMP | arith(51) | 1 | 55 | 38 | 93 | 27.5× | 25.6 | 59.7 |
| OR/AND/XOR | bitserial(8) | 1 | 8 | 38 | 46 | 55.6× | 12.7 | 29.5 |
| LI/LC/SI/SC | cam(10) | 1 | 10 | 38 | 48 | 53.3× | 13.2 | 30.8 |
| IMM/LEA/JMP/PSH/… | none | 0 | 0 | 38 | 38 | 67.3× | 10.5 | 24.4 |

**The crux (the user's exact spec):** executed MACs/step are **hundreds** (ADD/DIV
203, MUL 368, bitwise 46), **NOT all 2,559** — the MoE gate avoids the dead-op blocks.
Per-op **dead-op-skip = 7.0× (MUL) … 67× (framing ops)**; the ALU ops that carry
weight-matmul work skip **7–12.6×**.

Corroborating block-skip (byte-exact-verified on the 238-block c4_min full VM): **mean
9 live blocks of 238 → 26.4× mean block-apply skip (best 47.6×)** — the c4_min-substrate
proof that only the active op's blocks compute, consistent with the task's "~40× fewer
block-applies."

## (3) Demo full-ISA program self-forward — MEASURED

The 50-op demo program (op stream = the step driver, byte-exact L-inf=0):

- total EXECUTED nnz over 50 steps = **2,952** (avg **59 nnz/step**).
- if every step ran all 2,559: 127,950 nnz → **MoE dead-op-skip = 43.3× fewer MACs**.
- fused wall (whole 50-op program): **fp64 0.812 µs | fp32-limb 1.895 µs**.

## (4) FUSED-GPU per-VM-step wall + TRUE full-step time

Fused-GPU per-lane-transition (**GIVEN partial data**, prior run, RTX A5000, batched
to saturation): fp64 whole-value **0.275 ns/lane**, fp32-limb **0.642 ns/lane**.
A lane-transition = one nonzero-edge MAC. Per-VM-step wall = (active op's executed
nnz) × (ns/lane) — **EXTRAPOLATED from the given per-lane rate × the measured nnz**:

- **fused per-VM-step wall** (mean active-ALU op, 113 nnz/step):
  **fp64 31.0 ns (0.031 µs) | fp32-limb 72.4 ns (0.072 µs)**.
- This is **~287,000× below** the CPU-eager **8.9 ms/step** (which was overhead-bound
  and hid the ~10⁴-fewer MACs).

**TRUE full-step self-emulation time** = step count × fused per-step wall.
Projected over the **23.2M-step** self-forward stream (the op-sequence length is the
driver; same anchor stream the 82k-model memo uses):

| datapath | per-step wall | **23.2M-stream TRUE full-step time** |
|---|---|---|
| fp64 whole-value | 31.0 ns | **0.72 s (0.012 min)** |
| fp32-limb | 72.4 ns | **1.68 s (0.028 min)** |

### Decomposition (task ask)
- **weight-matmul steps** — nnz-scaled: with sparse-COO, the per-cell work is linear in
  the active op's nnz (the O(k) lever), so the ALU term = the per-op EXEC-nnz table above.
- **attention/framing floor** — the **38-nnz STEP_FLOOR** every op runs regardless of ALU
  sparsity (one-hot commit + framing + embed/lm-head). This does NOT shrink with MoE-gating
  or COO; on the full 0.5B substrate it is the ~S-window K/V projection that caps the
  per-step wall (memo `SELFEMU_FULLSTEP_NNZ_2026_09_05`).

## Comparisons the task asks for

- **vs 82k model / 23.2M steps / ~18 min GPU-opts** (memo anchor, 0.044 ms/step body):
  same 23.2M-step stream, but the clever machine's fused per-step wall (31–72 ns) is
  **~600–1500× smaller** than the 46.6 µs/step of the 82k body — because the executed
  MACs/step are the active op's **hundreds**, not the 82k model's whole ~S-window forward.
  Honest caveat: the 82k figure is a WHOLE-MODEL neural forward on the real 0.5B substrate
  (attention over the S-window every step); the clever-machine wall is the assembled-cell
  MAC count × the given fused per-lane rate. Both are self-emu accounting; the clever
  number is the ALU/dispatch-cell floor, not a re-measurement of the 0.5B attention tail.
- **vs the looped 473 nnz:** looped violates non-looping (reuses one cell many times);
  it is a *stored* distinct-cell count, NOT the executed-per-step or the non-looping
  stored number. The non-looping stored number is **2,559**.
- **vs the (refuted) "step count identical":** the step COUNT is the same op stream, but
  the per-step EXECUTED MACs are the active op's nnz (**hundreds**), not all 2,559 — the
  MoE avoids the dead-op cells. "Identical step count, identical work" is false: identical
  count, but ~7–67× less work per step.

## Honest MEASURED vs EXTRAPOLATED

- **MEASURED:** unrolled stored nnz = 2,559 + breakdown (exact tensor counts); non-looping
  (n_stored==n_applied=75); byte-exactness of all three levers (full-ISA L-inf=0, 31/31
  opcodes; flag-gate inactive leak 0.0; COO O(k) byte-exact); per-op executed-MAC
  decomposition from the census cell nnz × unrolled depth; block-skip mean-9-of-238.
- **GIVEN (partial data, prior run):** the fused-GPU per-lane rate 0.275/0.642 ns/lane
  (RTX A5000, batched to saturation).
- **EXTRAPOLATED:** the fused per-VM-step walls (executed nnz × given ns/lane) and the
  23.2M-stream total (per-step wall × anchor step count). The 23.2M-step stream was NOT
  assembled monolithically — the per-step wall is the composed executed-nnz × per-lane
  rate, and the total is projected from it (standard self-emu accounting).
- **The non-shrinking tail = the attention/framing floor** (38-nnz STEP_FLOOR / the
  ~S-window K/V projection on the full substrate), called out explicitly above.
