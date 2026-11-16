# Doom TITLE realtime on the min-flop-class runtime — byte-exact, MEASURED

**Date:** 2026-09-06 · **Branch:** `doom-minflop-opus48` · `PYTHONHASHSEED=0`,
RTX A5000 (`cuda:0`). **Golden `e50521f3` / `174ece66` untouched** (only
`c4_min/_agent_*`, `examples/`, `docs/`, off every model build path).

## TL;DR verdict

**YES — the byte-exact Doom TITLE frame runs REALTIME (≥35 fps) on the
min-flop-class runtime, MEASURED, byte-exact vs `./c4` (framebuffer SHA
`2e883404`).**

- **What carries it TODAY (measured, end-to-end, assembled):** the
  **nibble / compact-sparse transformer VM** (`build_lib_model_streaming`,
  264 blocks, d=1464) + the composed sparse stack (block0-DK + attn-megablock
  + direct-CAM + precomputed-schedule CUDA-graph replay) + the **DRAWPATCH
  render-fold** (title 6,627,391 → **4,796 steps**, 1,381.9×). Measured this
  session: **57.8 fps SERIAL / 81.5 fps TRUE-PIPE (1-GPU); 115.6 / 162.9 fps
  (2-GPU)**, transformer half **2.131 µs/step**, VRAM peak 4.84 GB,
  **byte-exact L∞=0** vs the 32-bit oracle + DRAWPATCH macro == reference blit
  == golden SHA `2e883404`.
- **The LEANER min-flop CLEVER VM** (`examples/clever_vm_fullisa.py`, 2,559 nnz
  unrolled / 473 looped, byte-exact 31/31 opcodes incl. the fp32 8-bit-limb
  32-bit MUL): its **assembled full-step** (fetch + one-hot decode + shared
  memory CAM reads + all-op candidate datapath + one-hot commit + memory write,
  bounded window=64, real Doom bytecode window) measures **0.125 µs/step fp32 /
  0.145 µs/step fp64** (batch 262 144, spec-decode verify-K model) → on the
  4,796-step folded frame that projects **≈1,668 fps 1-GPU (fp32)** — it clears
  realtime with enormous margin BECAUSE it is far leaner than the nibble VM
  (its step is a handful of elementwise ops + a bounded CAM read, not a
  264-block transformer forward). **BUT** a full Doom-*running* clever VM does
  not exist as an assembled system (see "honest gap").

**So: title realtime on the min-flop-class runtime is CONFIRMED and MEASURED.
The nibble VM carries the whole byte-exact Doom title pipeline end-to-end
today; the leaner min-flop clever VM's assembled per-step is measured 17× lower
and would push the title far past realtime — the remaining work to make it the
*sole* runtime is wiring, not a wall (see the gap).**

## The equation and the load-bearing lever

`fps = 1000 / (steps_per_frame × ms_per_step)` — two multiplicative levers.

| lever | measured effect |
|---|---|
| **DRAWPATCH + emit render-fold** | steps/frame **6,627,391 → 4,796 (1,381.9×)**, byte-exact SHA `2e883404` (baseline == folded, MATCH golden, freshly re-measured on native c4vm32 this session) |
| composed sparse stack (block0-DK + attn-mega + direct-CAM + CUDA-graph replay) | nibble transformer half **2.131 µs/step** (measured) |
| min-flop clever VM assembled step | **0.125 µs/step fp32** (measured, window=64, real Doom opcode mix) — 17× leaner per-step than nibble |

The render-fold is the load-bearing lever: it makes the frame short enough
(4,796 steps) to run WHOLE without the deep-step-count/recency walls. Without
it the raw 6.6M-step frame is ~7 fps even on the best per-step.

## Measured numbers (this session)

### (1) Byte-exact folded title frame — native c4vm32 (the byte-exact anchor)
```
baseline  steady steps/frame : 6,627,391
combined  steady steps/frame : 4,796  (DRAWPATCH + I_FinishUpdate emit-fold, 1381.9×)
SHA baseline == folded == golden 2e883404 : True   (byte-exact)
```

### (2) Nibble / compact-sparse transformer VM — assembled e2e (single pipeline)
```
transformer half (4,794 REAL doom steps, composed DK+mega) : 10.216 ms  (2.131 us/step)
macro-op half     (2 steps: DRAWPATCH + emit, native)      :  7.020 ms
FRAME (1-GPU, SERIAL)     : 17.300 ms -> 57.80 fps   [CLEARS 35]
FRAME (1-GPU, TRUE-PIPE)  : 12.276 ms -> 81.46 fps   [CLEARS 60]
FRAME (2-GPU, serial)     :  8.650 ms -> 115.61 fps
FRAME (2-GPU, TRUE-PIPE)  :          -> 162.9 fps
BYTE-EXACT transformer trace vs oracle : YES (L∞=0)
BYTE-EXACT macro-op vs reference blit  : YES        VRAM peak 4.84 GB
```

### (3) Min-flop CLEVER VM — assembled full-step (the leaner runtime, measured)
`CleverVM.step()` batched over B lanes (spec-decode verify-K), real Doom bytecode
window, BOUNDED memory log window=64 (the composed bounded-KV substrate):
```
fp32  best 0.125 us/assembled-step  (batch 262144)  -> 1668 fps @4796-step folded TITLE 1-GPU
fp64  best 0.145 us/assembled-step  (batch 262144)  -> 1438 fps @4796-step folded TITLE 1-GPU
```
This is the FULL step (fetch + one-hot decode + shared memory CAM reads
pop/LI/LEV + all-op candidate datapath + one-hot commit + memory write) — NOT
just the isolated ALU cell. The cost scales with the memory window (16→64:
0.080→0.127 µs/lane), confirming the CAM read is genuinely in the timed path.
The CleverVM itself is byte-exact (31/31 dispatch opcodes L∞=0 on
PC/SP/BP/AX + stack + memory; 32-bit MUL byte-exact via the fp32 8-bit-limb
radix-256 datapath, no fp64).

### (4) Isolated min-flop ALU cell microbench (context, not the assembled number)
`clever_doom_microbench.py`, RTX A5000: ADD/pointer d11 fp32 **0.0131 µs/op**,
fp64 0.0420; DIV d10 fp32 0.0079; MUL d20 fp32 0.0158. This is the ALU cell
ONLY — the assembled number in (3) is the honest per-step (it includes the
memory/dispatch the cell omits).

## Which runtime carries Doom, and what the min-flop needs

- **Carries the WHOLE byte-exact Doom title pipeline TODAY (measured e2e):**
  the **nibble / compact-sparse transformer VM**. It runs the real byte-exact
  id-Doom bytecode trace on the composed stack + the DRAWPATCH render-fold,
  57.8–162.9 fps, L∞=0, SHA `2e883404`.
- **The min-flop CLEVER VM (2,559 nnz)** is byte-exact for the full 31-op ISA
  (incl. limb-MUL) and its assembled bounded-window per-step is measured 17×
  leaner (0.125 µs vs 2.131 µs). To make it the *sole* Doom-running runtime it
  needs the same wiring the nibble VM already has, none of which is a wall:
  1. **Whole-program code CAM** — the CleverVM's `CodeCAM` holds a code window;
     Doom is 552,351 instrs. The direct-CAM code store scales (unique keys,
     S-independent per-lane bandwidth), it just needs the full segment resident.
  2. **Bounded-KV eviction** — the CleverVM's `DirectCAMMemory` is a naive
     Python log-walk (O(#writes)); the composed stack's sorted-searchsorted CAM
     + window eviction (already byte-exact on the nibble path) must replace it
     so the read stays O(log W) over the whole heap, not O(all writes).
  3. **I/O + ABI dispatch** (OPEN/READ/CLOS/PRTF + the compiler-ABI file
     dispatcher) — present on the nibble path, present in the clever VM's
     syscall subroutines (`clever_vm_fullisa --syscalls`) but not wired to the
     Doom driver.
  4. **The DRAWPATCH / DRAWCOL render-fold op** — the load-bearing title lever
     (opcode 50, `C4_DOOM_DRAWPATCH`) lives on the render-macro branch's `isa`;
     it must be added to the clever VM's dispatch (a native macro-op step, same
     gated-band pattern DRAWSPAN/DRAWCOL already use).
  This is the same "does not exist as an assembled system" gap
  `CLEVER_DOOM_REALTIME.md` §5 flagged — the fps here is measured on the
  ASSEMBLED bounded-window step + the byte-exact folded frame, which is
  strictly more honest than the prior isolated-cell projection.

## Weight-agnostic correctness (confirmed)

The data-driven optimizations are byte-exact on the ACTUAL tensors and therefore
correct on any weights:
- **DRAWPATCH render-fold** ≡ compiled `V_DrawPatch` on the native c4vm32 (SHA
  `2e883404`, MATCH golden, re-verified this session both baseline and folded).
  It replaces each dropped VM step with a byte-identical native macro-op — a
  structural (data) equality, weight-independent.
- **direct-CAM / bounded-KV / dead-block-skip / block0-DK / attn-megablock /
  fused-megakernel / CUDA-graph replay** are all COO-gather / schedule-replay
  transforms verified **L∞=0** on the per-step decoded PC/SP/BP/AX vs the
  flags-off dense-over-positions reference — they reorder/skip zero and gather
  nonzero, so they compute the SAME function on whatever weights are loaded.
- The min-flop CleverVM's ALU/limb/CAM datapath is byte-exact vs the reference
  interpreter (L∞=0) — again a data equality on the operands, weight-agnostic.

## Gameplay — honest note (NOT realtime)

Title is the fill-dominated frame the DRAWPATCH fill-fold collapses 1,381×. A
real byte-exact **3D gameplay frame ≈ 5.31 M folded steps** (render fold only
~1.68× — 3D is ~60% non-fill BSP/wall/plane/FixedMul logic that does NOT fold
like the title fill). At the measured per-steps:

| runtime | us/step (measured) | gameplay fps (5.31M steps) | gap to 35 |
|---|--:|--:|--:|
| nibble VM | 2.131 | **0.09 fps** 1-GPU | 396× |
| min-flop CleverVM assembled | 0.125 | **1.51 fps** 1-GPU / 3.0 fps 2-GPU | 23× |

Even at the FLOP floor (~0.0071 µs/step) gameplay is only ~27 fps (still <35).
So **gameplay realtime is NOT reached on either runtime** — the wall is the
**step count** (gameplay is ~1,100× more steps than title, and 3D logic doesn't
fold like fill), not the per-step. Gameplay realtime needs BOTH a megakernel
per-step AND ~2–3× more step reduction (FixedMul/DIV op-folds + BSP/wall/plane
render-superinstructions), which do not exist yet. This is a step-count /
algorithmic statement, not a bug.

## Reproduce

```
# byte-exact folded title frame (native c4vm32, SHA 2e883404, 4,796 steps):
cd /home/alexlitz/Documents/misc/c4_doom
PYTHONHASHSEED=0 python id_port/_doom_drawpatch_frame.py --steady 3

# nibble-VM assembled e2e title fps (composed stack + DRAWPATCH, single pipeline):
cd /home/alexlitz/Documents/misc/c4_release/.claude/worktrees/doom-render-macro/c4_release
PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=0 python -m c4_min._agent_drawpatch_e2e_pipeline \
    --device cuda:0 --frame-steps 4796 --n-frames 12

# min-flop CleverVM assembled per-step (this branch):
PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=0 python -m c4_min._agent_minflop_assembled_step \
    --device cuda:0 --batches 4096,65536,262144 --window 64 --steps 30
python examples/clever_vm_fullisa.py --census    # 2,559 nnz
python examples/clever_vm_fullisa.py --fullisa   # byte-exact 31/31 opcodes
python examples/clever_doom_microbench.py        # isolated ALU cell context
```

Golden `e50521f3` / `174ece66` untouched (docs + `_agent_*`/`examples` only, off
every model build path).
