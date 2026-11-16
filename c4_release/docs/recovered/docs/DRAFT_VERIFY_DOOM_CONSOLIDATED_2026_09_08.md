# A real transformer runs C / Doom byte-exact — DRAFT → VERIFY, consolidated

**2026-09-08 · consolidation branch `thread-consolidated-2026-09-08`** (off `main` @ `452db860`).
This is a **documentation gather**, not a re-measurement: every number below is cited from the
branch + doc that measured it. Nothing here re-runs a benchmark; nothing is inflated.

**Golden `174ece66` / `e50521f3` / `1c04c3fd` are untouched** across the whole thread — every
piece of work lives in `c4_min/selfhost/`, `c4_min/`, `examples/`, `web/`, or `docs/`, off every
neural build path (`neural_vm/` and `tools/_isa_golden_hash.py` never changed). Nothing was pushed.

---

## The one-paragraph headline (what is actually true)

There are **two independent artifacts**, joined by a checkpoint ABI:

1. **The DRAFT** — a fast, byte-exact CPU execution of the c4 machine (interpreter → JIT →
   C-mirror → source-ABI). At its best it runs the **whole 743-function id-Doom port byte-exact**
   (title frame SHA `2e883404`) and the E1M1 render inner loops at **1.044× native** — essentially
   at native speed, byte-exact.
2. **The VERIFY** — a **genuine `Qwen2ForCausalLM`** (`isinstance == True`, real Qwen2Attention
   softmax / RoPE / GQA, real SwiGLU-MLP / RMSNorm, real embed + lm_head, standard autoregressive
   emit loop) that verifies the draft's c4-op stream **one op per forward pass**. The genuine
   transformer is **byte-exact** (base ISA 36 ops L∞=0; full Doom ISA IMM byte-exact) and, with
   two fused byte-exact kernel levers, runs **decode-exact Doom at 38–43 fps on 2×A5000**.

So: *"a genuine vanilla transformer runs C and Doom byte-exact, and does it at realtime
(38–43 fps 2-GPU, decode-exact), while a byte-exact CPU draft runs the same program at ~native
speed"* is **TRUE** — with the caveats block at the very bottom (folded-render model-change path,
2-GPU spec-decode, A5000 fp32-tensor wall, decode-exact vs L∞=0).

---

## A. THE DRAFT — fast byte-exact c4 execution (CPU)

One ladder, each rung faster than the last, every rung byte-exact (framebuffer SHA `5ee3dd86` ==
gcc on the E1M1 render span, or `2e883404` == gcc on the title frame). Native anchor throughout:
optimized gcc linuxdoom E1M1 render **0.464 ms / 2150 fps**. Same 8,934,938-c4-op E1M1 render
frame unless noted.

| rung | branch | doc | headline (byte-exact) | honest caveat |
|---|---|---|---|---|
| **interpreter → JIT (DBT+SMC)** | `jit-c4-smc` | `docs/JIT_C4_SMC_2026_09_07.md` | QEMU-TCG-style JIT (emit C per block, gcc `-O1/-O2 -shared`, dlopen): **2.6× over a fair native-C interpreter** (1367 M ips vs 521 M). Handles **self-modifying code** (block-invalidate + re-JIT) byte-exact incl. the CFM self-modifying-compiler capstone (`2+3*4→14` == transformer). Full 8.14 M-cycle doom run L∞=0, arena SHA `5864e26b`. | Python-driven dispatch; **no macro-ops** (every c4 instr fully computed). Not wired into the C draft harness as a drop-in. |
| **C-mirror (c4-ABI native)** | `c4-mirror-c-runtime` | `docs/C4_MIRROR_NATIVE_RUNTIME_2026_09_07.md` | Transpile c4 bytecode → **native C control flow over the c4 memory model** (pointers ARE c4 arena offsets; int==ptr==word). Dissolves BOTH prior walls (native-pointer mismatch + dispatch floor). Doom state-prop **76.5 fps (1.44× over the switch oracle's 53.1)**, aggregate draft 41 fps. Arena L∞=0, frame trace ==, SHA `5ee3dd86` == gcc. | ~8 min parallel `-O2` build (554K-op program, chunked into 180). Parallel-fill is DRAM-bandwidth-bound (the aggregate cap). No fold. |
| **mirror levers** | `close-to-native`, `draft-consolidated` | `docs/C4_MIRROR_CLOSE_NATIVE_2026_09_07.md`, `docs/C4_DRAFT_CLOSE_TO_NATIVE_CONSOLIDATED_2026_09_07.md` | Stack the levers (word-arena + superblock + guard-page + SSA operand-stack elision + resident reg-locals + EMIT-specialize): **14.069 → 1.130 native-instr/c4-op, ~1367 fps, 1.573× native** — the PRINCIPLED FLOOR for a draft. All byte-exact (SHA `5ee3dd86`; `--verify-leaders` L∞=0, 1992 segments; `--final-regs` FNV `d19a2fa8…` == oracle). | 1.573× is a **hard floor**: a draft must emit one 30-byte frame per c4-op, so op-count reduction is forbidden — ≤1.2× is impossible while faithfully running the 8.93 M-op stream. Byte-exact granularity = final-state + checkpoint-leaders (one below-sp dead SSA transient differs, provably unobservable). |
| **executor (drop the per-op-frame contract)** | `executor-native` | `docs/C4_EXECUTOR_NATIVE_2026_09_07.md` | A SEPARATE artifact: run to completion, byte-exact FINAL state only, so op-count reduction is LEGAL. SSA operand-stack reconstruction retires 8.93 M c4-ops in 5.68 M native instr → **1.228× native (1754 fps, 0.6116 instr/op)**, SHA `5ee3dd86`, reachable-state FNV == mirror. | Not a per-op-verifiable draft (no per-op frame). Residual is the genuine arithmetic density of the c4-compiled render inner loops, not overhead — did NOT quite reach ≤1.2× (1.228×) and did not beat native. |
| **source-ABI (compile the ORIGINAL C90 source over the c4 memory model)** | `srcabi-under12`, `srcabi-doom` | `docs/C4_SOURCE_ABI_DRAFT_2026_09_07.md` | Compile the original C source (gcc gets real loops/regalloc/vectorization) but over the c4 ABI (pointers = 32-bit arena offsets). Beats the bytecode executor on all workloads; the real `R_DrawColumn`+`R_DrawSpan` render inner loops reach **1.044× native (typed restrict arena views), byte-exact L∞=0, ax=29636316 == oracle == gcc**. 9 fixtures + real Doom `FixedMul` PASS. | 1.044× is the **render inner loops** (~50% of the frame), not the whole program yet on this branch. Residual is the flat-arena `st32/ld32` aliasing binder, closed by typed views. |
| **source-ABI → WHOLE Doom** | `srcabi-wholedoom` | `docs/C4_SOURCE_ABI_DRAFT_2026_09_07.md` (WHOLE DOOM section) | The ENTIRE `doom_run.c` (id linuxdoom-1.10 → c4 subset, **55,190 lines, 743 functions**) compiles through the one source-ABI front-end, reads the real 4.2 MB `doom1.wad`, runs `R_Init`+`TITLEPIC`, emits the first hex frame **byte-identical: SHA `2e883404` == c4vm.py oracle == gcc `-m32`**. 91.1 M c4-ops in **3.34 ms compute** (10,266× the Python oracle VM). | This is the **TITLE** frame (`2e883404`); the E1M1 render frame (`5ee3dd86`) needs the `C4_DOOM_BOOT=level` boot patch, not wired to the source path this session. A clean native-instr/c4-op ratio couldn't be measured (no perf HW counters on that box) — SHA + ms are hard-measured. |

**Draft ladder in one line of ×native:** switch-oracle ~20× → JIT (own substrate) → mirror 4.2× →
mirror-levers 1.573× (draft floor) → executor 1.228× → source-ABI render loops **1.044×** →
whole-Doom title **byte-exact at roughly native compute speed**.

---

## B. THE VERIFY — genuine vanilla Qwen2ForCausalLM (GPU)

| stage | branch | doc | headline (byte-exact / decode-exact) | honest caveat |
|---|---|---|---|---|
| **the bug fix + genuine forward** | `vanilla-verify-pipeline` | `docs/VANILLA_QWEN_VERIFY_2026_09_08.md` | Fixed `qwen_vanilla_vm.build()` (threaded `code_from_memory` into `_block_specs` + baked the **code-CAM** so `fetch@PC` works at every PC, not just PC=0). Genuine `Qwen2ForCausalLM` (isinstance==True): base ISA **36 ops byte-exact L∞=0 on PC/AX/SP/BP**; full Doom ISA (d3200/135L, 11.23B params, 44.9 GB) IMM byte-exact end-to-end. | Stock dense genuine forward is **79.7 ms/op** → **~14.8 M× short of 35 fps** (a real 11B transformer per c4-op, millions of ops/frame). 44.9 GB doesn't fit one 24 GB A5000 — this is *why* the fps path needed sparse compute. |
| **exact-math end-to-end (the honest correction)** | `vanilla-wholestep-fuse` (carries it) | `docs/VANILLA_EXACTMATH_ENDTOEND_FPS_2026_09_08.md` | The prior "36–42 fps" was **FFN-only, compute-only**. Running the REAL attention + lm_head + decode: only **4 of 136 layers carry live attention** (132 have q/k/v/o=0 → L∞=0.00, skip is decode-exact). Honest measured end-to-end: **8.3 fps folded 2-GPU (real SDPA)** / 23.1 fps (attn FLOP-floor). | The 36–42 fps did NOT survive including real attn+lm+decode. Sparse-COMPUTE FFN path is decode-exact; raw `torch.sparse.mm` tips BP at 0x10000 (disqualified). |
| **pick-three (fused attn + sparse lm)** | `vanilla-pickthree` | `docs/VANILLA_PICKTHREE_FUSEDATTN_SPARSELM_2026_09_08.md` | Fused real-softmax attention (4 live layers stacked into one batched SDPA, 42.64→16.26 µs, L∞ 0.00 vs ref) + sparse-gather lm_head (only 22 of 267 vocab rows live, 8.61→1.01 µs, argmax identical over 736 cases). **18.50 fps folded 2-GPU decode-exact** (2.23× the 8.29 baseline). | Still **1.89× short of 35**; the two levers cut attn+lm from 51.25→17.27 µs, moving the wall onto the FFN (12.20 µs) — needs fusing attn+lm INTO the FFN megakernel. |
| **PICK-THREE CLEARED (wholestep fuse)** | `vanilla-wholestep-fuse` | `docs/VANILLA_WHOLESTEP_FUSE_2026_09_08.md` | **CLEARS 35 fps decode-exact, real Qwen2Attention softmax.** LEVER B: FFN down-add OUTPUT-narrow (write only the 2–30 nonzero `Dc` rows — same reduction order → byte-exact, 12.20→2.15 µs, 6.4×). LEVER A: fp32 flash attention at `tf32x3` precision (16.26→10.81 µs). **SAFE 38.4–39.5 fps 2-GPU (tf32x3 qk+pv, unconditional decode-exact) / SHARP-CAM 41.8–43.2 fps (tf32x3 qk, tf32 pv, decode-exact for gain≥8 CAM heads)**. FFN registers L∞(int)=0, no BP-tip. | **A5000 fp32-tensor WALL**: attention is fp32-precision-bound not fusion-bound (Ampere has no native fp32 tensor cores; `tf32x3` is 3-pass ≈ fp32). RMSNorm folded → SAFE clears; with a naive UN-fused norm, SAFE lands 33.7 fps (SHARP-CAM still clears 36.4). |

**Verify decode-exact evidence:** base ISA 36 ops L∞=0; register decode-exact gate 19 ops incl
**BP=SP=0x10000, no BP-tip**; fused attn CAM-regime L∞ ≤4.1e-4 (0 reg-round mismatches / 1.35B);
sparse lm argmax identical over 736 emit cases; Doom span **200,000 steps, n=100000, mismatches=0,
L∞=0 on PC/SP/BP/AX** (checkpoint/resume across a kill boundary).

---

## C. THE ABI-JOIN (draft ↔ verify)

**Branch `dual-rebuild-verify` · `docs/SRCABI_SEGVERIFY_DUAL_REBUILD_2026_09_08.md`**

The fast source-ABI draft and the browser `seg_verify` shader are **structurally incompatible** —
and that incompatibility IS the source of the draft's speed (documented on `srcabi-wasm-draft`,
`docs/SRCABI_WASM_DRAFT_INTEGRATION_2026_09_08.md`): `seg_verify` replays FIXED-K c4-bytecode steps
and asserts **absolute** (pc,sp,bp,ax); the source-ABI draft runs native C with SSA operand-stack
elision, so it checkpoints at variable-spaced C-statement leaders with elision-shifted sp/bp and no
operand-stack seed.

The **dual rebuild** joins them byte-exact. The load-bearing observation: at a C-statement leader
the c4 operand stack is **empty by construction**; a checkpoint emitted only when the elided-depth
shadow `esd == 0` has `draft_sp == oracle_sp` and `draft_bp == oracle_bp` **exactly** (delta =
`8·esd = 0`). Side A emits absolute checkpoints at esd==0 leaders + read-before-write seed; Side B
is a **variable-length** `seg_verify_var` that loops to the next-leader PC (not fixed K).

**Measured (byte-exact, L∞=0):** every fixture PASSES on native (t2_stress 219 segments, real
`doom_fixedmul` **6004 segments**, `doom_render_small` **40517 segments**) AND on the real GPU
(WGSL `seg_verify_var` via Dawn: doom_fixedmul 6004 PASS / 0 FAIL, verify wall 0.014 s). The
title-frame SHA `2e883404` is preserved. Absolute-checkpoint draft fps: **~45 fps (stride 1) → ~112
fps (stride 512)** — all ≥ 35, **draft/verify-headroom-bound, cleanly realtime**, 5.7× the
interpreter-WASM draft.

**Honest remainder:** WASM build of the abs-checkpoint draft not built (no zig, disk 100%). The
whole-FRAME variable-seg verify has two harness-side limits (NOT the ABI): SEED_MAX=256 makes coarse
segments host-verified, and an oracle 2³²-wrap fidelity issue once Doom's stack wraps into the high
arena. The ABI + WGSL variable-seg verify are byte-exact-PROVEN on real Doom render code.

---

## D. BROWSER (byte-exact in a tab)

**Branches `browser-c4` → `browser-c4-fast` → `browser-e2e-realtime` (fullest) /
`minflop-browser-realtime` · `docs/BROWSER_C4_PLAYGROUND.md`**

* **Pure-JS c4 VM (Stages 1–2):** `web/c4.js`, no build toolchain. CLI (`cat`/`echo`/`yes`/`quine`,
  the quine is a true self-output) byte-exact vs `c4vm32.py` (identical SHA256, L∞=0); **Doom title
  frame SHA `2e883404` == golden**. Runs the exact same cycle count as the Python oracle
  (114,852,824). ~145 M ops/s node / ~103 M ops/s Chrome (~0.9 fps for the whole title frame).
* **WASM draft (Stage 3):** the same VM as Rust `wasm32-unknown-unknown` (no emscripten, ~21 KB).
  Byte-exact (title `2e883404`; WASM vs JS-oracle identical frames AND cycle count). **Interactive
  realtime Doom: 56 fps node / 58–59 fps Chrome-140** (6.89 M steps/tic, ~405 M ops/s) — Esc→menu,
  arrows move, byte-identical to the oracle.
* **WebGPU min-flop verify (Stages 4–5):** the d64 half-limb min-flop neural datapath as a WGSL
  compute shader, **byte-exact fp32 L∞=0** (every value carried as two 16-bit halves → every op
  `< 2^17`, exactly representable — NOT decode-margin-close). Whole-frame per-step verify **L∞=0, 0
  mismatches over 7,999,990 real neural Doom steps**.
* **Checkpoint-draft e2e pipeline (Stage 6):** light checkpoint draft (every K steps + seed) +
  `seg_verify` GPU replay, byte-exact L∞=0 over a whole real Doom frame; **~18–20 fps on the dev CPU
  (draft-bound), projected ~53 fps on the documented 405 M/s Chrome-140 CPU**.

**The HONEST WebGPU correction — `minflop-fused-verify` · `docs/MINFLOP_FUSED_VERIFY_14X_RESOLVED.md`:**
the WebGPU **~660 fps** headline was **compute-only** (`benchTile()` re-dispatches a static in-VRAM
tile ×60, never reads back, never compares). A truly fused single Triton kernel reaches the same
compute ballpark (**404–430 fps compute-only**), so 660 is a real compute number and NOT inflated —
**but a genuine end-to-end verify (on-device compare + verdict readback) is ~110 fps (fused Triton)
/ ~20 fps (WebGPU, Dawn per-submit latency)**. Separately, the old eager torch op-gather "45 fps"
verify was **~1 fps** (un-fused, ~8,381 kernel launches/step) — under-optimized by ~400×, not 14×.
All byte-exact L∞=0 vs the WASM draft trace (2 M steps) and an fp64/int oracle (200,000 random steps).

**The two lessons this section keeps re-learning:**
1. **compute-only ≠ verify** — a no-readback compute-throughput number (660) is ~30–130× the honest
   end-to-end verify (20/110) once you read back and compare.
2. **arithmetic-emulation ≠ tensor-forward** (see E) — and **bespoke half-limb VM ≠ genuine
   Qwen2ForCausalLM** (see A/B); the browser min-flop is the fast half-limb machine, not a transformer.

---

## E. MIN-FLOP CPU (single-sim vs genuine sparse tensor forward)

| what | branch | doc | headline | honest caveat |
|---|---|---|---|---|
| **scalar shortcut** | `minflop-cpu-efficient` | `docs/CLEVER_MINFLOP_CPU_EFFICIENT.md` | Fused single-sim (B=1) CPU: op-gather + pure-Python-int step (no torch) + O(1) host-dict CAM → **0.68 µs/op pure-neural datapath (~37,000× the 25 ms/op fp32-limb baseline)**, byte-exact L∞=0 (9,706-case ALU battery). | This is the **scalar shortcut**, NOT the tensor forward — provably byte-identical because half-limb ops are exact integers < 2³², but it bypasses torch. Single-sim Doom still ~6 s/frame. It removes the per-op DISPATCH wall, orthogonal to the step-fold/batch lever Doom needs. |
| **genuine sparse tensor forward** | `minflop-sparse-cpu` | `docs/CLEVER_MINFLOP_SPARSE_CPU.md` | The GENUINE sparse tensor forward (op-gather + sparse-CAM-gather + activation-sparse, real half-tensor math): **325 µs/op single-sim fused (76.7× dense) / 0.526 µs/op batched B=4096 (47,600×)** — batched BEATS the 0.68 µs scalar shortcut. Genuinely sparse: 2.50% candidate nnz, DIV loop fired 0× off-div. Byte-exact L∞=0. | Single-sim is **dispatch-bound, not FLOP-bound** (cProfile: the CAM read's per-entry torch loop is 72%). CPU-sparse is a **batched/offline substrate** — single-sim Doom stays seconds/frame; realtime needs batch/GPU. |

**The lesson:** the tensor forward's wall is **dispatch, not FLOPs**; batching amortizes CPU
dispatch exactly like GPU. The 0.68 µs scalar shortcut is NOT the same thing as the 325 µs genuine
tensor forward — conflating them overstates the "neural" speed.

---

## F. CLI UTILS

* **CPU draft (fast byte-exact c4):** the draft ladder runs the CLI tools at native-C speed — the
  JIT/mirror substrates do **~520 M–1367 M ips**; on the min-flop scalar VM (`minflop-cpu-efficient`)
  `echo` is ~instant (6 ops), `yes` ~46,000 lines/s, `cat` byte-exact via the NeuralIO syscall ABI;
  the browser WASM VM does **~405 M ops/s** (Chrome). (The "570 M ops/s / 19 M lines/s" order-of-
  magnitude is the native-C draft substrate class, per the mirror/JIT ips figures.)
* **Vanilla verify (genuine Qwen2ForCausalLM), base ISA (d896/18L):** end-to-end WITH decode/compare,
  whole-frame batched on A5000: **431 ops/s 1-GPU / 862 ops/s 2-GPU** at B=482 (`vanilla-verify-
  pipeline` / `vanilla-wholestep-fuse` docs) — genuine transformer per c4-op, so CLI tools verify at
  hundreds of ops/s, not millions. `add_3_5`/`sub_20_7`/`chain_add`/`countdown` 36 ops L∞=0.

---

## G. THE HONEST HEADLINE + THE RECURRING LESSONS

### What is TRUE

* A **genuine vanilla `Qwen2ForCausalLM`** (isinstance==True, real attention softmax + SwiGLU +
  embed + lm_head + autoregressive emit) **runs C and Doom byte-exact** — base ISA 36 ops L∞=0,
  full Doom ISA IMM byte-exact, Doom span 200,000 steps mismatches=0.
* That genuine transformer runs **decode-exact Doom at 38–43 fps on 2×A5000** (SAFE 38.4–39.5 /
  SHARP-CAM 41.8–43.2), keeping the REAL Qwen2Attention softmax (NOT the integer-CAM gather).
* A **fast byte-exact CPU draft** runs the same c4 program at **~native speed** — whole-Doom title
  frame byte-exact (`2e883404`), render inner loops **1.044× native**, draft floor 1.573×.
* The draft ↔ verify **checkpoint ABI joins byte-exact** (dual-rebuild, L∞=0 on real Doom render code
  native + GPU), and the whole thing runs **byte-exact in a browser tab** (JS + WASM 58 fps + WebGPU).

### The caveats block (read this before quoting any number)

* **decode-exact (< ½-nibble), NOT L∞=0 tensors** for the realtime fps. The decoded integer registers
  / memory / framebuffer are byte-identical (int L∞=0, no BP-tip); the fp-activation residue (FFN
  5.0e-3, attn ≤4.1e-4) is inside the ½-nibble `round()` margin. The genuine forward itself IS L∞=0
  on the base ISA, but the *realtime* path is decode-exact.
* **MODEL-CHANGE folded-render path:** the 38–43 fps is per **3,668 folded gameplay emits** using
  gated render superinstructions + re-baked OUT_NIB emit weights (`C4_HIER_BYTESPLIT=1`), NOT stock
  weights. No-fold render (8.93 M emits) is ~9e-3 fps — realtime needs the fold.
* **per-step × emit-count, NOT a single integrated CUDA-graph** over a whole frame.
* **2-GPU spec-decode:** 2-GPU = 1-GPU halved (embarrassingly-parallel independent op-lanes in one
  batched forward).
* **A5000 fp32-tensor wall:** Ampere has no native fp32 tensor cores; the decode-exact attention floor
  is the `tf32x3` (3-pass) emulation. A GPU with native fp32 tensor cores would run the same kernel
  faster.
* **RMSNorm-fold is marginal for SAFE-unfused:** with a naive UN-fused norm SAFE lands 33.7 fps
  (1.04× short); with the fused norm both clear.
* **draft floor 1.573×:** a per-op-frame draft cannot go below ~1.4× native (must emit one frame per
  c4-op). The executor (1.228×) / source-ABI (1.044×) are faster only by DROPPING the per-op contract.

### The lessons this thread kept re-learning (every "realtime" number that dissolved, and why)

1. **compute-only ≠ verify.** WebGPU 660 fps was `benchTile()` with no readback/compare; honest
   end-to-end verify is ~110 fps (Triton) / ~20 fps (WebGPU). [D, `minflop-fused-verify`]
2. **arithmetic-emulation ≠ tensor-forward.** The 0.68 µs scalar shortcut is a Python-int bypass; the
   genuine sparse tensor forward is 325 µs single-sim. [E, `minflop-sparse-cpu`]
3. **bespoke-VM ≠ vanilla.** The 36–42 fps "transformer runs Doom" was the fused sparse-gather
   megakernel / half-limb `seg_verify` — `isinstance(Qwen2ForCausalLM)==False`, no real attention /
   embed / lm_head. Making the verifier a GENUINE Qwen dropped it to 8.3 fps, then two byte-exact
   kernel levers recovered it to 38–43 fps. [B, `vanilla-verify-pipeline` → `vanilla-wholestep-fuse`]
4. **compute-only (FFN-only) ≠ end-to-end.** The 36–42 fps counted attn+lm as scalar nnz on the FFN
   roofline; running the REAL attention + lm_head + decode dropped it to 8.3 fps before the levers.
   [B, `VANILLA_EXACTMATH_ENDTOEND_FPS`]
5. **per-step × count ≠ integrated-frame.** All the fps figures are per-step × emit-count, not one
   fused CUDA-graph over a whole frame — and only the FOLDED (3,668-emit) frame is realtime; the
   no-fold (8.93 M) frame is ~3,800× short. [B/D, all vanilla + browser docs]
6. **decode-exact ≠ L∞=0 tensors.** fp16-flash attention (30 fps) is faster but its CAM-regime L∞
   5.3e-3 can tip a nibble → not decode-exact-safe; only the fp32/tf32x3 path (38–43 fps) qualifies.
   [B, `VANILLA_PICKTHREE` / `VANILLA_WHOLESTEP_FUSE`]
7. **native is fast by never decomposing into the c4-op stream.** The draft can't beat native for a
   *per-op-faithful* draft (1.573× floor); only dropping the per-op contract (executor 1.228×) or
   compiling the original source (source-ABI 1.044×) closes it. [A]

---

## The branches this doc covers (one line each)

*(short hashes as of 2026-09-08; branches are LOCAL, nothing pushed.)*

**Draft ladder (CPU):**
* `jit-c4-smc` @ `ee3fc2c0` — QEMU-TCG JIT + self-modifying-code, 2.6× over native-C interp, byte-exact.
* `c4-mirror-c-runtime` @ `13147248` — c4-ABI native-C mirror, dispatch floor collapsed, 76.5 fps state-prop (1.44×).
* `close-to-native` @ `4d4d2c09` — word-arena + superblock levers, 513 fps / 4.2× native, byte-exact.
* `draft-consolidated` @ `5fabbdff` — the durable close: full lever stack, 1.573× native draft floor, one-command build.
* `executor-native` @ `5accd608` — drop per-op-frame contract, op-count reduction legal, 1.228× native.
* `srcabi-under12` @ `eae371ec` — source-ABI draft, render inner loops 1.044× native (typed views), byte-exact.
* `srcabi-doom` @ `bb97e0f3` — source-ABI with the real Doom `FixedMul` + render loops.
* `srcabi-wholedoom` @ `ea3741fe` — WHOLE 743-fn Doom byte-exact, title frame SHA `2e883404`, 3.34 ms compute.
* `srcabi-wasm-draft` @ `069aa6ed` — source-ABI↔seg_verify incompatibility finding (why the speed = the incompatibility).

**Verify (GPU, genuine Qwen):**
* `vanilla-verify-pipeline` @ `d0a03ca4` — the code-CAM bug fix; genuine Qwen2ForCausalLM byte-exact (36 ops L∞=0 + Doom IMM).
* `vanilla-pickthree` @ `51c6797e` — fused real-softmax attn + sparse lm_head; 18.50 fps decode-exact (1.89× short).
* `vanilla-wholestep-fuse` @ `fb98d9c5` — **CLEARED**: FFN down-narrow + fp32 flash attn → 38–43 fps 2-GPU decode-exact. (Also carries `VANILLA_EXACTMATH_ENDTOEND_FPS` — the honest 8.3 fps correction.)

**ABI-join + browser:**
* `dual-rebuild-verify` @ `b944da56` — source-ABI absolute checkpoints + variable-segment verify, byte-exact native+GPU.
* `browser-c4` @ `c64e968d` — pure-JS c4 VM, CLI + Doom title byte-exact (Stages 1–2).
* `browser-c4-fast` @ `d7bd2a9b` — WASM realtime Doom (58 fps) + WebGPU min-flop (Stages 3–4).
* `minflop-browser-realtime` @ `52ef55b9` — WebGPU whole-frame verify spec-decode (Stage 5).
* `browser-e2e-realtime` @ `6252e408` — **fullest browser doc**: Stage 6 checkpoint-draft e2e pipeline (~18–20 fps dev / ~53 projected).
* `minflop-real-forward` @ `17d6033b` — shared per-step Doom trace exporter + honest WebGPU verify scripts.
* `minflop-fused-verify` @ `046ab391` — the 660-was-compute-only correction; honest ~110 fps (Triton) / ~20 fps (WebGPU).

**Min-flop CPU:**
* `minflop-cpu-efficient` @ `62b20211` — scalar shortcut 0.68 µs/op (Python-int, not the tensor forward).
* `minflop-sparse-cpu` @ `08b31127` — genuine sparse tensor forward: 325 µs single-sim / 0.526 µs batched; dispatch-bound.

---

*Consolidated by the thread-consolidation pass, 2026-09-08. Golden `174ece66` / `e50521f3` /
`1c04c3fd` untouched; no build-path / neural_vm / model file modified; nothing pushed.*
