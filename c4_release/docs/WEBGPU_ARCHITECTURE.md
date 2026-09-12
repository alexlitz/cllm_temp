# WebGPU drafting substrate — the NATIVE architecture we replicate (STEP 0)

Worktree `.wt-webgpu`, branch `task-webgpu` @ `2c791e92`. This file records the native
substrate as found in the code (no numbers invented), which the browser build replicates.

## 1. Who drafts, who verifies — `c4_min/pf_speculative.py`

The native speculative loop (perfect-draft speculation for the sparse pure-forward VM):

1. **DRAFT (zero model forwards)** — `draft_pf_program()` runs the whole program on the
   reference ISA transition in pure Python and emits the exact per-step 30-token frame
   stream + `store_log` (KV memory writes) keyed identically to what the token-by-token
   driver would emit. Checkpointable (`PFResumeState`: registers + `mem` + logs + the
   emitted prefix) — the resume tail is byte-identical (proven by `run_doom_checkpoint
   --verify`, L-inf=0 on PC/SP/BP/AX lanes).
2. **VERIFY block-wise** — `verify_blocks()` feeds the drafted stream to the sparse model
   in spans of `block_steps` (== K) VM steps per batched `forward_hidden_cached`:
   the span's frozen frame rows are committed to per-block KV caches; the K step-query
   rows are decoded (`_snap_lane` / `_decode_reg_from_nibbles`) and each must equal the
   draft's next-step registers `(pc, ax&mask, sp, bp)` (file-op rows are driver-serviced
   no-ops; halt rows check AX only). First mismatch aborts with the step/position.
   "We NEVER accept on the draft alone" — the soundness contract, validated 42/42
   corruption cases.
3. **K batching / cadence** — K may be cranked to ~1000+ (~30k tokens/forward); OOM
   backoff halves the span. Eviction runs once per `evict_interval_steps` (default once
   per verify block). `C4_GPU_VERIFY` batch-decodes all K rows + compares to draft
   targets entirely on-GPU with ONE host sync per forward.
4. **Rollback on mismatch** — the speculative contract treats a mismatch as a terminal
   FAIL of that draft (the draft is deterministic, so a mismatch is a genuine
   model-vs-reference divergence); in the checkpointed runner each window restarts from
   the last good `PFResumeState`.

**Measured native numbers (quoted from the code/docs):**
- GPU forward ~0.034 ms/step; the O(K) host decode+compare loop ~0.2–0.32 ms/step was
  the wall `C4_GPU_VERIFY` removes (pf_speculative docstrings).
- `run_doom_checkpoint` doomsday loop env: `C4_PF_CFM=1 C4_DRAFT_CMP32=1 C4_CMP32=1
  C4_SHIFT32=1 C4_MEM_ADDR_BITS=18 C4_EXACT_EVICT=1 C4_MEM_EFF=1 C4_IMM_NIBS=6
  C4_PC_WIDE=1`, SP_INIT pinned to 0x10000 for doom, pow2 DIV/MOD→SHR/AND
  strength-reduction on the bytecode, stdin `b"q"`.
- Spec-verify harness checkpoint (`_agent_doom_fused_compose_ckpt.json`, main checkout):
  draft 6000 steps, K=600, byte-exact accepted 6000/6000; profiled span S=6001 rows,
  Kq=200 query rows, wall 303.6 ms → ~0.0506 ms/step (attn 256.5 ms / FFN 142 ms of
  the profiled breakdown).

## 2. How realtime emerges arithmetically (and the honest caveat)

`fps = (1 / µs_per_step) / steps_per_frame`. Doom step counts (MEASURED,
`docs/DOOM_FPS_NEURALITY_CURVE.md` via the MINFLOP_DOOM_AUDIT):
- full-neural frame: **8,068,960 steps** → at 18.6 ns/step ≈ 6.6 fps;
- +blits-native hybrid: ~950K steps → 9.8 fps @ 0.107 µs/step;
- the byte-exact 30K doom runner (`6b6be7ca`): **0.101–0.123 µs/step** on an A5000.

So on the NATIVE side realtime was only reached on the sparse-Qwen path
(`SPARSEVM_DOOM_REALTIME_CLOSE_2026_09_06.md`: 36.28 fps 2-GPU, folded+fp32 hier-split).
The min-flop fp32 cell itself measured 18.6 ns/step only on histogram op-cells; the
sequential byte-exact machine is the 0.1 µs/step one. This browser build uses NO folding
anywhere in its path, so the honest throughput target is set by the WGSL cell.

## 3. The model we port to WGSL — `examples/clever_minflop_fp32_runtime.py`

`Fp32LimbFullISAVM` — the whole 39-op min-flop runtime, **fp32-only, byte-exact by
construction**: every 32-bit register/memory quantity is two 16-bit halves (hi, lo),
every fp32 op stays < 2^17 → exact (no fp64 anywhere; tripwire-verified). Components:

- **Registers** PC/SP/BP/AX as half-pairs; transitions `_add32_halves` / `_sub32_halves`
  (carry/borrow), `_mask_halves`, signed/unsigned compares on halves.
- **Memory** = `HalfLimbCAMMemory`: address-sorted latest-write-wins CAM; read is an
  O(log U) `searchsorted` bisect (byte-exact data-structure swap for the reverse scan),
  ZFOD 0.
- **Step** = fetch (PC-keyed code segment) → one-hot decode over NUM_OPS=40 →
  `_candidates()` computes EVERY op's next (PC,SP,BP,AX) + memory write genuinely
  (bit-serial AND/OR/XOR per half; radix-256 limb MUL; 32-iteration MSB-first half-limb
  DIV/MOD; shifts via pow2 MUL / magnitude-div) → one-hot commit → memory write.
- **I/O syscalls** (PRTF/OPEN/READ/CLOS/…) are serviced at the HOST boundary
  (`NeuralIO`), exactly as in native — they are not part of the WGSL datapath.

Because every value on the datapath is an exact small fp32 integer, a WGSL f32 port is
byte-exact iff the same integer-exact operations are used (floor/div/compare on values
< 2^17 are exact in IEEE f32 on any backend). The GPU batching lever for this state
machine is B concurrent verify lanes (vLLM-style), not K-parallel steps — the step graph
is sequential through the CAM memory, so K drafted steps are verified per dispatch by a
genuine per-step loop inside the shader (no step skipping).

## 4. Browser substrate facts

- node v26.1.0 has NO WebGPU (`navigator.gpu` undefined) → all WGSL is executed in
  headless Chrome (`google-chrome-stable --headless=new`, SwiftShader/ANGLE) for
  byte-exactness gates, and in the real browser page for the playable build.
- Draft-side assets in-repo: `analysis/browser_doom/web/` (c4vm.js, fly.html,
  playpal.json, compass). NOTE: `browser_doom.wasm` carries the render-superinstruction
  FOLD — per the task's NO-folding rule we do NOT use it as the verified path; the draft
  is a plain per-step JS interpreter of the same ISA transition.
- Doom bytecode: `_doom_bytecode_snapshot.npz` (untracked in the main checkout; copied
  read-only into this worktree, never modified).
