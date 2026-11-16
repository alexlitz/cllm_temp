# Byte-exact Doom GAMEPLAY draft+verify on the 2 A5000s — full-39-op thread-per-step

Integrates the two proven pieces into the end-to-end whole-gameplay-frame pipeline:

* **DRAFT (host):** `clever_gameplay_draft_emit.c` — the full-39-op native-C c4
  interpreter (from a7450f4c, byte-exact framebuffer SHA `5ee3dd86` == gcc), extended
  to EMIT, for every executed step, the verify tuple `(vop, a, b, n, exp_lo, exp_hi)`.
* **VERIFY (2 GPU):** `clever_gameplay_draft_verify_2gpu.py` — the thread-per-step
  CUDA-C DAG kernel (from a73212a6), EXTENDED from the 17 ALU ops (34%) to the FULL
  39-op set (memory PSH/LI/LC/SI/SC, control IMM/LEA/JMP/BZ/BNZ/JSR/ENT/ADJ/LEV,
  syscall READ/LSEEK). Each CUDA thread recomputes ONE step's nativized DAG from
  `(vop,a,b,n)` in registers and asserts `lo==exp_lo && hi==exp_hi`. Routed →
  homogeneous per-opcode launches (no divergence), split across the 2 GPUs.

NO FOLDING: every c4 instruction verified, no macro-ops. The verify is the NATIVIZED
DAG (byte-exact to the OUTPUT via native int), not the transformer's fp forward — same
as the demonstrated CPU/GPU results.

## Results (measured, this machine: 2× RTX A5000, 64 SM each)

### BYTE-EXACT GATE — all pass
* framebuffer == c4vm32 == gcc: SHA `5ee3dd86…` nz `61272` (draft produces it).
* GPU verify == draft, **L∞=0 on every one of 8,934,938 real render steps**, across
  ALL 30 distinct verify-opcode classes (the full 39-op ISA): **0 mismatches**.
* signed DIV/MOD kernel byte-exact incl the INT_MIN/-1 edge + negatives.

### WHOLE GAMEPLAY FRAME instruction count (render + game-sim)
* **25,289,638** instructions (the byte-exact steady DEMO1 gameplay frame from
  `_gameplay_hist.json` / `gameplay_render_full.c4img.trace`): 37.6% ALU, 49.6%
  memory, 12.8% control, 24 syscalls.  (Render span alone = 8.93M; game-sim adds
  ~16.35M.)

### VERIFY throughput (2 GPU) — measured DIRECTLY on the real 25.29M gameplay op-mix
* **0.555 ms for all 25,289,638 steps = 0.0219 ns/step = 1,802 fps**, 0 mismatches.
* Verify is NOT the bottleneck — ~51× realtime headroom.

### DRAFT throughput (host, native-C, single-thread)
* best clean rate ~**482 M ips** → whole 25.29M-step frame in ~52 ms = **~19 fps**.
  (A gameplay frame is a sequential dependency chain, so a single frame is
  single-thread; FINDINGS' 549–564M ips on a Threadripper PRO would give ~22 fps.)

### END-TO-END whole-gameplay-frame fps (draft + verify, 2 GPU, pipelined)
| stage | time / frame | fps | note |
|-------|-------------:|----:|------|
| DRAFT (host) | ~54 ms | ~18.5 | 469–482 M ips, sequential |
| VERIFY (2 GPU) | 0.55 ms | ~1800 | 0.0219 ns/step, L∞=0 |
| SERIAL (draft→verify) | ~54.5 ms | ~18.4 | |
| **PIPELINED (double-buffered)** | **~54 ms** | **~18.5** | **bound by DRAFT** |

## Bottom line (honest, literal)

* **Does byte-exact Doom GAMEPLAY run realtime (≥35 fps) on the 2 GPUs via draft+verify,
  no folding? NO — it reaches ~18.5 fps, ~1.9× short of 35.**
* **It is DRAFT-BOUND, and the draft is the limiter.** The GPU thread-per-step VERIFY
  runs the whole 25.29M-step frame in 0.55 ms (1,802 fps) with L∞=0 byte-exactness —
  the transformer-verify has ~51× realtime headroom on the 2 A5000s. The wall is the
  host native-C predictor: at ~480M ips, 25.29M sequential no-fold instructions cost
  ~52 ms/frame. Even at the fastest reported single-thread draft (~564M ips) it is
  ~22 fps — still below 35.
* The established 60–77 fps Doom-realtime result used a FOLDED draft (the DRAWPATCH
  render-macro step-fold, ~1381×). This task's NO-FOLD constraint removes that lever,
  so every instruction is drafted+verified and the draft's raw ips is the ceiling.

## Scope / constraints (stated plainly)
* "On the 2 GPUs" = the transformer-VERIFY (yes, 0.55 ms/frame, L∞=0). The DRAFT
  (native predictor) is host-side — the established draft+verify Doom model.
* Kernel = the NATIVIZED DAG (byte-exact to OUTPUT via native int), not the fp forward.
* Peak RSS 1.81 GiB (< 3.9 gate); draft peak 523 MB. Golden 174ece66 UNTOUCHED (both
  files are standalone `examples/`, off every neural build path — 0 tracked changes to
  `neural_vm/`). PYTHONHASHSEED=0. Both GPUs used.

## Run
```
export LD_LIBRARY_PATH=$(python -c "import nvidia.cuda_nvrtc,os;print(os.path.dirname(nvidia.cuda_nvrtc.__file__)+'/lib')"):$LD_LIBRARY_PATH
gcc -O3 -march=native -static-libgcc -o /tmp/nnz_render_c/gameplay_draft_emit examples/clever_gameplay_draft_emit.c
/tmp/nnz_render_c/gameplay_draft_emit /tmp/nnz_render_c /tmp/nnz_render_c/draft_fb.bin /tmp/nnz_render_c/verify_render.bin --reps 1
PYTHONHASHSEED=0 python examples/clever_gameplay_draft_verify_2gpu.py \
    --snapdir /tmp/nnz_render_c --verify /tmp/nnz_render_c/verify_render.bin \
    --draft-bin /tmp/nnz_render_c/gameplay_draft_emit --frame-steps 25289638 \
    --gameplay-hist /home/alexlitz/Documents/misc/c4_doom/.wt-gameplay/id_port/_gameplay_hist.json
```
