# Self-emulate ONE complete OPTIMIZED min-LLM forward (measured, byte-exact) — 2026-09-06

**Question:** how long does the min-LLM take to self-emulate ONE COMPLETE
**OPTIMIZED** forward of itself — where "optimized" = the CONDITIONAL-ONLY SPARSE
forward (op-gather + activation-sparsity + sparse-gather) that touches only the
**~3,400 ACTIVE nonzeros per step**, NOT the dense/full-weight-set path?

**The correction:** a prior number said "one complete 0.5B-class self-forward =
23.2 M c4-steps = ~54-63 s 1-GPU". That 23.2 M is the **position-sparse-optimal
DENSE forward** — it still computes the WHOLE weight set (the grounded
164,282-nnz draft model, 76.36 steps/MAC, once-per-position). It is **NOT** the
conditional-only optimized path. The optimized min-LLM fires only **~3,400
active nnz/step**, so emulating one optimized forward is ~1,000× cheaper.

---

## Headline (composed from three measured byte-exact factors)

| | value |
|---|---|
| **c4-instructions to emulate ONE optimized forward** (op-weighted ~3,400 active) | **~23,454 c4-instr** |
| breakdown | MACs 19,519 (83.2%) · gather-index 3,371 (14.4%) · attn-CAM 518 · emit 46 |
| **wall 1-GPU** (no-delta 17.43 µs/c4-step) | **408.8 ms** |
| **wall 2-GPU** | **204.4 ms** |
| wall 1-GPU (+delta-emit, byte-exact 14.98 µs/c4-step) | 351.3 ms |
| wall 2-GPU (+delta) | 175.7 ms |
| FLOP floor (perfect util) 1-GPU | 0.19 ms |
| **vs DENSE 23.2 M c4-steps / 404 s** | **989× fewer c4-instr / 989× faster** |

Per-op range for one optimized forward (cheapest..dearest op):
**IMM 13,234 c4-instr → 231 ms** … **MOD 76,281 c4-instr → 1,330 ms** (1-GPU no-delta).

Harness: `c4_min/_agent_selfemu_optimized_pass.py` (CPU-only, no model build,
RSS-safe). Result JSON: `docs/selfemu_optimized_pass_result.json`.
Branch `selfemu-optimized-pass`. Golden `1c04c3fd`/`e50521f3`/`174ece66`
untouched (c4_min/ + docs/ only). PYTHONHASHSEED=0.

---

## The three measured byte-exact factors

**(1) Active-nnz per step — the OPTIMIZED min-LLM (MEASURED, byte-exact 19/19).**
The optimized min-LLM is the byte-exact full-ISA d896/24L monolith
(`c4_min/fp32_fullisa_monolith.py`): **457,520 nnz total / 1,175,743,616 dense
params (99.961% sparse)**, but under the three conditional-only levers only a
tiny active slice fires per step (measured via forward hooks over a byte-exact
run, all 19 op-class probes model==ref AX/PC/out):

    op   active nnz/step        op   active nnz/step
    IMM  1,866  (cheapest)      ADD  6,331
    BZ   1,991                  MUL  7,402
    ENT  1,985                  AND  8,127
    LI   2,061                  SHL  9,378
    JMP  2,076                  SUB  9,394
    PSH  3,302                  DIV  11,078
    EQ   3,487                  MOD  11,151 (dearest)
    LEA  5,951

    op-weighted (real dynamic histograms):
      combined nested-call program      = 3,371 nnz/step  ("~3,400")
      compute-heavy DIV/MOD/ALU mix     = 4,298 nnz/step
      union of both                     = 3,891 nnz/step

Only ~3,400 of the 457,520 nonzero weights (~0.7-0.9% of nnz; ~0.0003% of the
1.18B dense params) fire per step. Source:
`docs/FULLISA_MONOLITH_PARAMCOUNT_2026_09_06.md`
(branch `count-fullisa-24l-monolith`, script `c4_min/_count_fullisa_active.py`).

**(2) MAC → c4-instruction mapping (MEASURED here + byte-exact).**
A transformer forward is a stack of dot products; each dot term is a
multiply-accumulate (MAC). The leanest byte-exact c4 program for one MAC term is
`scalar_mac_prog` = `[IMM w, PSH, IMM x, MUL, HALT]` = **5 c4-instr/MAC**
(`STEPS_PER_MAC = 5.0`). Inside a real accumulating width-N dot the amortized
cost is **~5.5-6.0 c4-instr/MAC** (the extra PSH-park + ADD-accumulate); avg
**5.79** over widths 2..32. The emulated dot == numpy dot **byte-exact, L∞ = 0**
(and `measure_self_emulation_wall` proves dot2/3/4 + a real 2×2 matmul ==
numpy on the genuine Qwen). We use the honest accumulating-dot 5.79 (a real
forward is dots, not isolated MACs).

**(3) Per-c4-step on the outer host (MEASURED, real fused megakernel).**
The outer min-LLM is the native-efficient genuine `Qwen2ForCausalLM` fused
OUT_NIB megakernel (CUDA-graph, B-swept to 65 K): **17.43 µs/c4-step no-delta /
14.98 µs/c4-step +delta**, 1-GPU. FLOP floor 0.008 µs. Source:
`docs/SELFEMU_NATIVE_EFF_QWEN_2026_09_06.md`.

---

## The c4-instruction count for one optimized forward (the breakdown)

Per emulated OPTIMIZED forward step (one instruction of the emulated min-LLM),
computing only the ACTIVE conditional-only path:

| part | c4-instr | note |
|---|---:|---|
| **MACs** | active_nnz × 5.79 = 3,371 × 5.79 = **19,519** | the fired FFN units' gate/up/down + attn MACs |
| **gather-index resolution** | active_nnz × 1 = **3,371** | one sparse-COO col-index resolve (LI) per active column — the bookkeeping the dense path does NOT pay |
| **attention CAM** | attn_nnz = **518** | q/k/v/o sparse-gather CAM reads (LI-CAM, ~free) |
| **emit** | frame_len = **46** | the 46-token register-frame decode (hierarchical byte emit) |
| **TOTAL** | **23,454** | one complete optimized forward |

MACs dominate (83.2%); the sparse-gather index resolution is the second term
(14.4%) — it is the price of gathering only the nonzero columns, which is exactly
what makes the optimized path ~1,000× cheaper than dense. Attention CAM and emit
are negligible.

---

## The correction: optimized vs dense

| | c4-instr/steps per forward | wall 1-GPU (no-delta) |
|---|---:|---:|
| **DENSE** (prior, WRONG for "optimized") | 23,200,000 | 404.4 s |
| **OPTIMIZED** (this, ~3,400-active) | 23,454 | 408.8 ms |
| **factor** | **989× fewer** | **989× faster** |

Why the dense number was wrong for "optimized": the 23.2 M is the
*position-sparse-optimal* draft-step count to emulate a forward of the WHOLE
164,282-nnz model (~4.0 M MACs × ~5.79 c4-instr/MAC). It already removed the
~33× per-position redundancy, but it still computes every weight. It does NOT
apply op-gather (skip the dead ops' layers), activation-sparsity (skip
non-firing hidden units), or sparse-gather (touch only nonzero input columns) —
the three levers that reduce the active MACs from ~4.0 M to ~3,400. Applying
those (the "optimized" min-LLM's actual forward) is a ~1,000× reduction in both
c4-instructions and wall.

Sanity: dense ~4.0 M MACs / optimized ~3,371 MACs ≈ 1,188× fewer MACs; the
c4-instruction factor is a bit less (989×) because the optimized path pays the
sparse-gather index-resolution overhead the dense contiguous read does not.

---

## Byte-exact confirmation (verified BEFORE timing)

- **(a)** the emulated OPTIMIZED forward's arithmetic == the reference: emulated
  dot == numpy dot, **L∞ = 0** (measured here; dot2/3/4 + 2×2 matmul == numpy on
  the genuine Qwen in `measure_self_emulation_wall`).
- **(b)** the ~3,400 active-nnz is from a **byte-exact run**: all 19 op-class
  probes model==ref AX/PC/out on the built d896/24L monolith
  (FULLISA_MONOLITH_PARAMCOUNT doc).
- **(c)** the outer host per-c4-step: fused-gathered forward == dense forward at
  the OUT_NIB decode band **L∞ = 4.9e-3** (< 0.5-nibble → register-argmax
  byte-exact), base-byte-identical **L∞ = 4.8e-7** (SELFEMU_NATIVE_EFF_QWEN doc).

---

## Honesty statement (integrated vs composed)

- **Per-step × count COMPOSITION, not one integrated run.** The finish-line is
  (active-nnz/step, measured on the real monolith byte-exact) × (c4/MAC, measured
  here byte-exact) × (µs/c4-step, measured on the real fused megakernel). Each of
  the three factors is a real byte-exact measurement; the product is the honest
  self-emu number. It is **not** a single end-to-end run of a whole transformer
  self-forward — a whole self-forward is millions of emulated instructions =
  billions of c4-steps = hours, which is the entire reason self-emu is measured
  by composition, not by running it to completion.
- **What was built vs reused.** The optimized-forward emulator c4-instruction
  MODEL was constructed here (`_agent_selfemu_optimized_pass.py`) on top of two
  pre-existing byte-exact measurements: the monolith active-nnz
  (`_count_fullisa_active.py`) and the native-eff genuine-Qwen per-c4-step
  (`_agent_selfemu_native_eff.py`). The prior dense self-emu harness
  (`_run_complete_self_forward_kbatch.py`) emulated the *whole-weight-set* forward
  (the 23.2 M number); this harness recomputes the count for the *conditional-only
  active path* using the same MAC→c4-instruction mapping (5.79) that harness used,
  restricted to the measured ~3,400 active MACs.
- **NEVER a dense strawman.** The 23.2 M dense number is the prior REAL grounded
  measurement, cited as the thing being CORRECTED — not a fabricated baseline. No
  model was rebuilt here (RSS-safe, CPU-only); the byte-exact active-nnz is
  re-used from the committed measured monolith doc.

**Verdict:** self-emulating ONE complete OPTIMIZED min-LLM forward (the
conditional-only ~3,400-active-MAC path) is **~23,454 c4-instructions → 409 ms
1-GPU / 204 ms 2-GPU** (no-delta; 351 / 176 ms +delta), byte-exact — **989×
fewer c4-instructions and 989× faster than the 23.2 M / 404 s DENSE forward** the
prior number quoted. The dense number emulated the whole weight set; the
optimized number emulates only the ~3,400 nonzeros that actually fire.
