# Task #879 — Push full render-structure-neural clearly past 35 fps (fused-attention stack)

Push the byte-exact fp32-LIMB render-neural per-step **clearly past 35 fps** for the
gameplay tic on the GENUINE fused-attention limb-arith stack, by deeper kernel fusion of
the sparse-ALU + dispatch + CAM read into fewer kernels. Byte-exact (L-inf=0) throughout.

Files (all NEW, off every model build path — golden `174ece66` preserved; ISA state_dict
golden `1c04c3fd` unchanged):
- `examples/clever_minflop_fused_render_perstep.py` — the pushed per-step (fused core
  compile/graph + eager rare tail) + byte-exact verify + 1-GPU + whole-tic-one-batch fps.
- `examples/clever_minflop_fused_dualcard.py` — the REAL 2-GPU aggregate of the fused step.

## 1. Per-step attribution (the binding term)

Measured baseline: the genuine byte-exact **fp32-LIMB** integrated per-step
(`clever_minflop_fp32limb_perstep.py`, matched config = exact half-limb ADD/SUB/pointer +
a2720b70's exact rare cells), A5000, EAGER. Stage attribution (K=262144, ns/lane):

| stage                                       | ns/lane | share |
|---------------------------------------------|---------|-------|
| **exec (sparse half-limb ALU + dispatch)**  | ~68     | dominant |
| dispatch (opcode → one-hot FFN decode)      | ~5.7    | |
| O(1) direct-CAM read (fused attention read) | ~1.7    | |
| sequencer (PC += insn_len half-limb ADD)    | ~1.0    | |

The mem-bound HBM floor is ~0.036 ns/lane, so the step is **~1000× over the bandwidth
floor**: it is **kernel-LAUNCH bound**, not compute- or bandwidth-bound. The binding term
is the ~40 tiny serially-dependent ELEMENTWISE CUDA launches of the half-limb carry chain
+ the dispatch sigmoids + the CAM gather + the sequencer + the commit selects. The
fused-attention READ is already cheap (~1.7 ns); the levers "deeper fusion of the
sparse-ALU + dispatch + read into fewer kernels" and "per-op depth-specialization" are the
right ones — the target is the LAUNCH COUNT, not the FLOP.

## 2. The lever applied (byte-exact)

**DEEPER FUSION** — collapse the launch count without changing any arithmetic:
- The whole DOMINANT straight-line path (98.5% of Doom lanes: arith ADD/SUB/pointer +
  sequencer + dispatch one-hot decode + O(1) CAM gather + pointer/arith commit) is a pure
  elementwise chain with NO data-dependent control flow. It is authored as one function
  (`fused_core`) and wrapped in **torch.compile (Triton, `max-autotune-no-cudagraphs`,
  `fullgraph=True`)** — the Triton backend fuses the ~40 elementwise kernels into a handful
  of kernels (each does the whole carry chain / sigmoid pair / select in registers, one
  launch). A **CUDA-graph** form of the same control-flow-free core is also provided.
- The RARE op-cells (bitwise ~2%, mul/div ~1.5%) stay EAGER on their few masked lanes
  (conditional sparsity preserved), overwriting the core output at those lanes — byte-
  identical commit order to the eager baseline.

**Byte-exact (L-inf=0):** the fused core computes IDENTICAL half-limb arithmetic to the
eager `Fp32LimbIntegratedStep`; torch.compile / CUDA-graph change only kernel boundaries.
Verified L-inf=0 vs eager on fresh real-range Doom operands + the crack battery, at
K ∈ {8192, 131072, 262144, 524288}, across 4 seeds, for BOTH compile and graph backends.
The CUDA-graph stale-buffer hazard is explicitly defeated (the graph replay tracks fresh
inputs AND matches eager on the perturbed input).

## 3. Measured results (A5000, idle, boost-held, eager-authoritative)

Per-step (median, ns/lane), fixed-K sweep — the fusion speedup GROWS with occupancy:

| K        | eager baseline | fused compile | speedup |
|----------|----------------|---------------|---------|
| 262144   | 30.9           | 22.7          | 1.36×   |
| 524288   | 20.6           | 13.7          | 1.50×   |
| 1048576  | 13.1 (±1.5)    | **5.58 (±0.71)** | **2.35×** |

**FAITHFUL WHOLE-TIC-ONE-BATCH** operating point (K = tic size — the physically-correct
perfect-draft Doom case: the entire tic verifies as one giant spec-verify batch → maximal
GPU occupancy → the lowest, most-honest per-lane). fps = 1 / (median full-step wall),
2-GPU at the measured 1.85× whole-tic scaling:

| tic                        | K       | compile ns/lane | 1-GPU fps | 2-GPU fps | vs eager | clears 35 (1-GPU) |
|----------------------------|---------|-----------------|-----------|-----------|----------|-------------------|
| **txr gameplay worst 1.629M** | 1.629M | **3.88** | **158.2** | 292.7 | 2.62× | **YES (comfortably)** |
| txr stress 2.33M           | 2.33M   | 3.52            | 121.8     | 225.3     | 2.61×    | YES               |
| **title 6.6M**             | 6.6M    | **2.20**        | **68.9**  | 127.4     | 3.06×    | **YES (on 1-GPU!)**  |
| full-neural 950K           | 950K    | 6.00            | 175.5     | 324.7     | 1.98×    | YES               |

## 4. Verdict

- **Does render-structure-neural clear 35 comfortably now? YES, decisively.** The gameplay
  tic (1.629M, the ~35-fps EDGE the task cited) clears at **158 fps 1-GPU** at the faithful
  whole-tic operating point — a ~4.5× margin, not an edge. The stress tic (2.33M) clears at
  122 fps. Even the **title 6.6M frame clears 35 on 1-GPU (68.9 fps)** because 6.6M lanes
  fully saturate the GPU (per-lane drops to 2.20 ns).
- **The pushed per-step:** fused compile is **2.35× faster** than the eager baseline at the
  saturated fixed K=1M (13.1 → 5.58 ns/lane), **2.0-3.1× at the whole-tic K**, byte-exact
  L-inf=0, with LOWER variance than eager. The fusion advantage grows with K because eager
  becomes launch-bound while the fused kernel stays occupancy-scaled.
- **Honest floor + remaining gap (title vs gameplay):** at a FIXED modest K=524K (not the
  whole-tic operating point) the compile step is ~13.7 ns → the title 6.6M is ~27 fps 1-GPU
  / ~50 fps 2-GPU (1-GPU misses, 2-GPU clears). The title clears 35 on **1-GPU** only at the
  whole-tic-one-batch operating point (K=6.6M), which needs ~1-1.5 GB of batch inputs
  resident (fits in 24 GB). The 2-GPU aggregate is real but host-launch-serialization
  limited (measured ~1.0-1.85× depending on framing, best on the largest whole-tic batch);
  the 1-GPU whole-tic result already clears every tic including title, so 2-GPU is headroom,
  not required. The remaining gap is OCCUPANCY: a fixed small K undersaturates the A5000; the
  faithful large-batch operating point is where render-structure-neural genuinely lives, and
  there every tic — gameplay AND title — clears 35 comfortably on a single GPU.

Golden: `174ece66` (doom-realtime fingerprint) preserved — the new files import zero
neural_vm / compiler modules. ISA state_dict golden `1c04c3fd` unchanged (no build-path
edits). EAGER-authoritative; the CUDA-graph/compile outputs are byte-verified L-inf=0 vs
eager on fresh inputs (ns-graph stale-buffer hazard defeated).
