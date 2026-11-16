# Byte-exact data-driven sparsity on the exact-0.5B full-ISA Doom forward

**Branch** `doom-05b-sparse-opus48` · **module** `c4_min/fp32_sparse_monolith.py`
(a RUNTIME compute path over the already-built `fp32_fullisa_monolith` model — no
stored-weight changes, golden `e50521f3` / `174ece66` untouched).

## What was composed

The byte-exact DATA-DRIVEN sparsity stack, re-wired from the block-MoE
self-emulation runtime (`_agent_lean_runtime`, `sparsity_probe_exec`) onto the
EXACT stock-Qwen-0.5B full-ISA monolith (a plain `Qwen2ForCausalLM` whose
`nn.Linear` layers hold the c4-baked sparse weights):

1. **Sparse FFN live-row gather** (`SparseLiveRowMLP`). A hidden row `r`
   contributes `down[:, r] * act_fn(gate[r]·x) * (up[r]·x)`; if both `gate[r]` and
   `up[r]` are all-zero the row contributes exactly `act_fn(0)·0 = 0`. Gather the
   LIVE rows (union of nonzero rows of gate_proj/up_proj), run the small
   `[Lrows, 896]` sub-GEMMs, scatter via the `[896, Lrows]` down sub-GEMM.
2. **Sparse attention COO gather-scale** (`SparseCOOLinear`). Each q/k/v/o
   projection `W[out,in]` with a handful of nonzeros runs as
   `out[..., row] += val * x[..., col]` over its COO nonzeros (the lean-runtime
   lever), instead of a dense `[tokens, in] @ [in, out]` GEMM.
3. **Dead-attention block-skip** (`_ZeroAttn`). A layer whose q/k/v/o are ALL
   zero produces Q=K=V=0 → attention output 0 → o_proj(0)=0, a genuine zero
   residual. Skip the whole SDPA+softmax on those layers (measured 11/24).
4. **CUDA-graph replay** (bench path). The sparse per-step is LAUNCH-bound at
   batch-1 / short-seq (seq 80→200 barely moves the ms), so replaying the whole
   forward as one graph erases per-kernel launch overhead — byte-exact vs
   sparse-eager (same kernels, same order, L-inf=0).

## Measured assembled geometry (off the ONE model)

`hidden=896 · 24 layers · 14q / 2KV / head_dim 64 · float64=0 · intermediate=17534`
— exact stock-0.5B, non-looping. The data-driven sparsity is measured, not assumed:

| axis | value |
|---|---|
| up_proj nnz | 0.0178 % |
| gate_proj nnz | 0.0653 % |
| live FFN rows total | 67,155 / 420,816 (24×17534) |
| dead-attention layers | 11 / 24 |
| active-attention layers | 13 / 24 |

The FFN live rows concentrate in 3 dense-compute stages (L2=17285, L7=17534,
L19=15794) — the rest of the 24 layers have 3–300 live rows.

## Byte-exact (verified BEFORE timing)

`python -m c4_min.fp32_sparse_monolith --verify` — the FULL-ISA battery through the
ONE driver with the sparsity installed, all BYTE-EXACT vs the independent
`ref_full` golden AND cross-checked vs the canonical `ref_interpret`/isa:

* control-flow: JMP, JSR/LEV, ENT/ADJ/LEA, BNZ (taken/fall), BZ (taken/fall) — PASS
* I/O: PRTF, READ, MALC, MSET, OPEN/CLOS — PASS
* compute + DIV via the self-built reciprocal CAM — PASS
* the real combined nested-JSR/ENT/LEV/ADJ/LEA + MUL/SUB + BNZ + PRTF program — PASS
* the CFM large-program (op fetched@PC beyond the frame) — PASS
* a Doom-mix CFM program (49 instrs; IMM/PSH/MUL/ADD/LEA/JSR/ENT/ADJ/LEV chain at
  PCs beyond the frame) — AX + PC traces byte-exact vs ref_full.

The argmax-decoded frame is UNCHANGED: the sparsity skips only genuinely-zero
contributions; the fp-accum residue of the sub-GEMMs (≤~0.27 on adversarial random
inputs, ~1e-5 on the structured decode frame) is far below the integer
nibble-decode margin (the `_agent_lean_runtime` byte-exact contract).

## Weight-agnostic-correctness

The live-row set and the COO edges are computed by `count_nonzero` on the ACTUAL
weight tensor at install time — NOT baked in. On normal (dense) 0.5B weights every
row is live and every edge present, so the sparse path degenerates to the dense
forward: CORRECT, just not faster. The SPEED comes only from the c4-baked sparsity;
the CORRECTNESS is weight-agnostic.

## Per-step (real ms/step on GPU, one VM step = one forward)

Measured on a mostly-free A5000-class card (GPU 1), seq 136, batch 1:

| build | ms/step | steps/s | vs dense |
|---|---|---|---|
| DENSE eager | 39–43 | 23–26 | 1× |
| SPARSE eager | 13.5–13.8 | 72 | **2.9×** |
| SPARSE + CUDA-graph | 8.1–10.3 | 97–122 | **4.2–4.8×** |

The dense-over-sparse wall (dense 31.7 ms FFN + 13.4 ms attention) collapses to
FFN ~7 ms (3 dense-compute layers) + attention ~8 ms (13 active SDPA layers). After
that the per-step is LAUNCH-bound (~50 tiny kernels over a 136-token batch-1
workload); the CUDA-graph replay closes most of that.

(The task cited a 15.1 ms dense baseline; this build measures ~39–43 ms dense on
this card. The sparse-eager 13.8 ms lands at/below the cited dense number, and the
graph path halves it again.)

## Doom fps + the honest remaining gap

Doom step counts are MEASURED (`docs/CLEVER_DOOM_REALTIME.md`,
`project_gameplay_realtime_reality_measured`): title raw 6,889,264; title
render-macro-folded 4,796 (DRAWPATCH 1381×); render-reduced 358,058; real 3D
gameplay render-folded 5,311,477 (fold only 1.68×). At the sparse+graph
~8–10 ms/step (≈100–122 steps/s):

| frame | steps | fps @ sparse+graph | gap to 35 |
|---|---|---|---|
| title (folded 1381×) | 4,796 | ~0.020–0.025 | ~1400–1700× |
| render-reduced | 358,058 | ~2.7e-4 | ~130,000× |
| gameplay (folded 1.68×) | 5,311,477 | ~1.8e-5 | ~1.9 M× |

**The binding factor is the SUBSTRATE per-step, not the sparsity.** The EXACT stock
0.5B geometry (d896, intermediate 17534, 24 layers) has an inherent ~8–14 ms/step
floor even fully sparse+graphed — ~10,000× heavier per step than the "clever
min-param VM" (~1 µs/step, dim≈1656) that the title-realtime results
(60–155 fps) were measured on. So Doom on THIS exact-0.5B substrate is far from
realtime regardless of the render step-fold: the step-fold (a SEPARATE lever) only
divides the frame's step count; it cannot cure a 10,000× heavier per-step.

**What the byte-exact data-driven sparsity DID deliver:** the 39–43 ms → 8–10 ms
per-step (4.2–4.8×) collapse of the dense-over-sparse wall on the exact-0.5B
forward, byte-exact and weight-agnostic-correct. The remaining per-step floor is
(a) 3 dense-compute FFN layers (~50 K live rows — genuinely dense, not skippable)
and (b) 13 active-attention SDPA layers + kernel-launch overhead (the graph path
already attacks the launch half). Closing the fps gap further requires either the
render-superinstruction step-fold (separate lever) or a smaller substrate than the
full stock 0.5B geometry — the per-step sparsity is at its byte-exact limit here.
