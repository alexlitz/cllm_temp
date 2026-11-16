# Killing the COLUMN density of the exact-0.5B Doom FFN — full row+column COO

**Branch** `doom-05b-coocol-opus48` (off `doom-05b-sparse-opus48`) ·
**module** `c4_min/fp32_sparse_monolith.py` (`COOFullMLP`, `install_data_driven_sparsity(coo_ffn=True)`).
Golden `e50521f3` / `174ece66` untouched — a RUNTIME compute path over the already-built
`fp32_fullisa_monolith`; `c4_min/` + `docs/` only, no stored-weight change, PYTHONHASHSEED=0.

## The hypothesis under test

`DOOM_05B_SPARSE_PERSTEP_2026_09_05.md` floored the exact-0.5B (896/24L/14q/2KV,
intermediate 17534) Doom forward at **8–10 ms/step "SPARSE+graph"**, naming the floor
"**3 genuinely-dense compute FFN layers (~50K live rows)** + 13 active-attn SDPA". The
sparsity applied was a **live-ROW gather** (`SparseLiveRowMLP`): run up/gate/down
sub-GEMMs on only the live hidden rows → `[L,896]` — but that keeps the **COLUMN**
(896-input) dimension DENSE. The c4-VM's compute units are structurally few-nnz per row,
so those "dense" rows should read only a handful of input columns → a **full COO (row AND
column) gather** should eliminate the dense GEMM. Tested here.

## (1) The per-row column-nnz — the "50K dense rows" are NOT dense

`_agent_coocol_probe` measures the live-row column-nnz of the FFN dense-compute layers
(live-row ≥ 5000: L2=17285, L7=17534, L8=6683, L19=15794 → **57,296 live rows**), over
the 896 input columns:

| matrix | per-row col-nnz max | median | mean | what it means |
|---|---|---|---|---|
| **gate** `[L,896]` | 17 | **3** | 3.49 | each live row reads ~3 input dims |
| **up** `[L,896]` | **1** | **1** | **1.00** | each live row reads **exactly 1** input dim |
| **down** `[896,L]` | 2 | 2 | 1.56 | each live row writes ~1.6 output dims |

Per-layer union (gate∨up) col-nnz histogram: L2 98.3% of rows read 3 cols, L19 99.9%
read 3 cols, L7 86% read 3 / 12% read 6, L8 85% read 6. **Max 17, median 3.**

The sub-GEMM's dense-896 dimension is **>99.6% wasted**:

* gate sub-GEMM reads `57,296 × 896 = 51.3M` row·col vs **199,864** useful nnz → **0.39% used**
* up   sub-GEMM reads `51.3M` row·col vs **57,296** useful nnz → **0.11% used**

Across all 24 layers the FFN has **412,529** COO edges (246K gate + 67K up + 99K down)
vs the sub-GEMM's `3 × 67,155 × 896 = 180.5M` element reads → the COO does **0.23%** of
the element reads (**437× fewer**).

**Why so few?** The dense layers are the **reciprocal-CAM divide expert + opcode-decode**
lookup-table gadgets. Every `up` row has **exactly 1 distinct nonzero value** (a single
constant → the "read one input dim, scale by a constant" value side of a lookup), and
`gate` is a few large-magnitude weights forming a sharp SwiGLU **indicator/window** (the
`one_hot_indicator_rule` / `band_range_check` pattern: `silu(indicator)·value`). These are
lookup/one-hot units — **structurally few-nnz, never dense**. The "50K dense rows" were a
strawman: they were run over 896 dense columns only because the live-row gather emitted a
batched GEMM, not because the math needs the columns.

## (2) Full row+column COO — byte-exact

`COOFullMLP` replaces the live-row sub-GEMM with a full COO gather-scale — **no dense
896-column GEMM anywhere**:

```
g_pre[l] = Σ_{(l,c)∈nnz(gate)} gate[l,c]·x[c]     # scatter-add by row l  (index_add_)
u[l]     = Σ_{(l,c)∈nnz(up)}   up[l,c]·x[c]
h[l]     = act(g_pre[l]) · u[l]
y[o]     = Σ_{(o,l)∈nnz(down)} down[o,l]·h[l]      # scatter-add by row o
```

`python -m c4_min.fp32_sparse_monolith --verify --coo` — the WHOLE full-ISA battery through
the ONE driver with the COO FFN installed is **byte-exact**: every per-op AX/PC/output
(control-flow JMP/JSR/LEV/ENT/ADJ/LEA/BNZ/BZ, I/O PRTF/READ/MALC/MSET/OPEN/CLOS, compute,
DIV via the reciprocal CAM), the combined nested-JSR program, the CFM large-program, and
DIV all **PASS**, cross-checked vs `ref_interpret`. `ALL BYTE-EXACT: True`.

The COO only reorders the fp accumulation vs the sub-GEMM; on the structured VM decode
frame (one-hot embeddings, large logit gaps) the residue is far below the integer
nibble-decode margin. **Determinism caveat (honest):** CUDA `index_add_` uses atomicAdd,
so on *arbitrary* random N(0,1) input the accumulation is non-deterministic call-to-call
(a few ULP on the ~2e6-magnitude reciprocal weights — pure fp cancellation, verified
stage-by-stage: `up` is L-inf 0.0 exact, `down` indices exact). Setting
`torch.use_deterministic_algorithms(True)` makes the COO **exactly reproducible**
(call-to-call L-inf 0.0) even on N(0,1). The VM decode passes byte-exact either way.

## (3) Per-step — does the 8ms floor drop?

Whole exact-0.5B forward, seq 136, batch 1, CUDA-graph, best-of-3 (one A5000-class card):

| build | ms/step | steps/s | vs dense | vs sub-GEMM |
|---|---|---|---|---|
| dense | 38.5 | 26.0 | 1× | — |
| **sub-GEMM** (896-col dense) | **8.31** | 120 | 4.63× | 1× |
| **full COO** (row+col) | **5.46** | 183 | **7.06×** | **1.52×** |

FFN-isolated (4 dense layers, seq 136, graph): sub-GEMM **5.44 ms → COO 2.92 ms**
(1.86×, **2.52 ms of dense-896-column cost removed**).

Attribution of the 5.46 ms COO per-step: **FFN(COO) 3.39 ms · attention (13 SDPA) 1.29 ms
· norms/embed/lm_head/launch 0.68 ms**.

## Doom title fps (folded 4,796 steps)

| build | title fps | gap to 35 |
|---|---|---|
| sub-GEMM 8.31 ms | 0.0251 | 1396× |
| **full COO 5.46 ms** | **0.0382** | **916×** |

## The honest verdict

**Killing the column density is a real, byte-exact 1.5× per-step win (8.3→5.5 ms, 7×
vs dense)** — the "50K dense rows" were NOT dense (each reads 1–3 of 896 columns; the
sub-GEMM wasted >99.6% of its 896-column dimension). So the column-density claim was the
last strawman, and removing it does move the exact-0.5B another 1.5× toward realtime.

**But it does NOT revive the exact-0.5B to realtime, and here is the honest reason.** The
COO does **437× fewer FFN element reads** yet buys only **1.86×** FFN wall-clock, because
the wasted GEMM was **cheap dense FLOPs on hardware built for dense** — the sub-GEMM was
already near-peak on tensor cores, while the COO scatter (`index_add_` over ~57K rows ×
~3 edges) is **memory/launch-bound**. The residual floor after COO is now:

* **FFN(COO) 3.39 ms** — a memory-bound scatter over ~412K edges, not a dense GEMM. This
  is the genuinely-irreducible c4 gadget: the **reciprocal-CAM divide expert +
  opcode-decode lookup** (17K+ hidden units per layer, each a `silu(indicator)·value`
  lookup unit). It is arithmetically ~437× sparse but wall-clock scatter-bound.
* **attention 1.29 ms** (13 active SDPA) + **0.68 ms** norms/embed/lm_head/launch.

The binding factor remains the **substrate per-step**: the EXACT stock-0.5B geometry
(d896, intermediate 17534, 24 layers) has an inherent ~5.5 ms/step floor even with FULL
row+column COO + dead-attn skip + graph — ~5,000× heavier per step than the clever
min-param VM (~1 µs/step) the 60–155 fps title-realtime results were measured on. At
5.5 ms/step the folded 4,796-step title frame is **0.038 fps — 916× short of 35**. No
amount of FFN sparsity closes a 5,000×-heavier substrate; that needs a smaller substrate
or the render-superinstruction step-fold (a separate lever), not more FFN gather.

**What the column-COO DID deliver:** proved the "3 genuinely-dense FFN layers" claim
false (they are 1–3-nnz-per-row lookup gadgets), removed the last dense GEMM from the
forward byte-exact, and shaved the per-step 8.3 → 5.5 ms (1.5×). The remaining floor is
the memory-bound scatter of a d896/17534-wide substrate, not a dense gadget.
