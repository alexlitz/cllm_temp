# Self-Emulation — the transformer running the transformer's forward

**One clean doc.** Supersedes/consolidates the scattered notes:
[`CANONICAL_FULL_ISA_MODEL.md`](../c4_min/CANONICAL_FULL_ISA_MODEL.md) (the model-family
reconciliation), [`SELF_EMULATION_WALL_2026_07_21.md`](SELF_EMULATION_WALL_2026_07_21.md)
(the early tokens/step + wall extrapolation), and the `_agent_selfemu_*` checkpoints.

**Verified against code 2026-08-26** (memory note `project_self_emulation_cost_reality` was
22 days old; the corrections it needed are called out inline). All fps/speed numbers use the
LEAN sparse/gather path — never the dense densify (that is the 108 GB OOM). This session's
builds peaked **~2.6 GiB RSS** (fingerprint) / **~1.2–1.4 GiB** (the GPU lever measures).

Bottom line up front:

| Question | Answer |
|----------|--------|
| Are the self-emu ops EXACTLY c4's? | **YES** — the full 39-op c4 enum (`isa.py` values match `old/c4_original.c` byte-for-byte). |
| How much I/O per op? | STRICT = **1 byte/forward** (per-byte neural loop, the NO-FOLD form); BURST = **whole NUL-terminated string / up-to-`chunk`(≤200)-byte buffer in ONE runtime syscall op** (a fold-like macro). |
| How fast with the render levers? | measured **~5× on the per-step FFN/megablock term** (depth-fused band 5.5× slope collapse + rows-per-warp 6.1× base collapse), byte-exact. **µs/step by nature — this shaves it, does not make it realtime.** |
| Documented in one place? | **This file.** |
| Golden untouched? | **YES** — default golden **`174ece66`** unchanged (see "golden note" below — it is NO LONGER `069cc32f`). |

---

## 0. Golden note (a correction the memory needed)

The self-emu family golden has **moved** since the 22-day-old memory note said `069cc32f`:

- **DEFAULT golden is now `174ece66`** (`c4_min._fingerprint_build.fingerprint()`, MEASURED
  this session = `174ece66edff1bb5ab8e9213e484bb1b9560f44ab6c23077a366491543d05637`). It moved
  `069cc32f → 7d4afe61 → 3cabef64 → 174ece66` via a ladder of DEFAULT-ON correctness flips
  (signed-char `SHR`/`LC`, `C4_BP_RESTORE_HIBYTE`, `C4_DIVMOD_SIGNED`, the wide-address set
  `C4_CMP32/SHIFT32/PC_WIDE/GLOBAL_ADDR32/SP_WIDE`). Each was byte-exact-by-construction on the
  1096 corpus + doom + Mandelbrot; the ladder is documented in `_fingerprint_build.py`.
- `069cc32f` is now the **rollback rung** (`C4_DIVMOD_SIGNED=0 C4_BP_RESTORE_HIBYTE=0`). NOTE:
  even that rung's build no longer reproduces `069cc32f` verbatim (MEASURED = `e502f3a4`) —
  additional default-on flips have landed below it since the ladder comment was written. So
  **"golden 069cc32f untouched" should now read "golden `174ece66` untouched."** This doc uses
  `174ece66`; it was confirmed unchanged by every measurement here (all additive, off-build-path).

---

## 1. The ops ARE exactly c4 (byte-exact)

The c4 reference enum (`old/c4_original.c` line 38-40) is **39 opcodes**:

```
LEA IMM JMP JSR BZ BNZ ENT ADJ LEV LI LC SI SC PSH
OR XOR AND EQ NE LT GT LE GE SHL SHR ADD SUB MUL DIV MOD
OPEN READ CLOS PRTF MALC FREE MSET MCMP EXIT
```

`c4_min/isa.py` defines **exactly these**, same numeric values (LEA=0 … MOD=29, OPEN=30 …
MCMP=37, EXIT/HALT=38). There is no 40th op in the golden band (`NUM_OPS = 40` is a one-hot
band that leaves value 38/39 for HALT/NOP; the gated extensions F_ADD/EMIT/DRAWSPAN/DRAWCOL sit
at values ≥40 ABOVE the golden band and are DEFAULT OFF → the golden layout is byte-identical).

**Reconciling the memory's "23-op" vs "39":** the "23" was the count of ops the *neural FFN
megablocks decode* (the compute + control ops), not the ISA. The full 39 split by owner:

| Ownership | Ops | How executed |
|-----------|-----|--------------|
| **Neural-decoded** (FFN megablock per opcode) | IMM, LEA, LI, LC, PSH, OR, XOR, AND, EQ, NE, LT, GT, LE, GE, SHL, SHR, ADD, SUB, MUL, DIV, MOD, BZ, BNZ, JMP | the value/decode transition is computed IN the transformer weights (`compact_alloc` per-op megablock; MUL=byte schoolbook, DIV/MOD=lean radix-16 divide). |
| **Driver-serviced control** (stack/frame/PC mutation) | JSR, ENT, ADJ, LEV, SI, SC | the model produces AX/STACK0; the driver mutates SP/BP/PC and the address-keyed KV store (like the reference `ref_interpret` JSR/ENT/LEV/SI/SC arms). `isa.py:71` — "the driver services it (like JSR/ENT/LEV/SI/SC)". |
| **Runtime syscalls** (outside-world boundary) | OPEN, READ, CLOS, PRTF | dispatched via the TOOL_CALL-token protocol (`nibble_filesys`); READ pulls stdin→§Memory KV, PRTF emits the visible byte channel. NOT computed neurally. |
| **Baked-bytecode stdlib** (compiled-from-C subroutines) | MALC, FREE, MSET, MCMP | per BLOG_SPEC §687 these are "compiled from C into the VM's bytecode and execute entirely neurally" — baked LEA/LI/ADD/SI subroutines (`nibble_runtime`). The op *numbers* 34-37 exist only so a word-width reference VM can run them as intrinsics to prove the baked bytecode is equivalent; the unified model runs the bytecode, it never decodes 34-37. |
| **Terminal** | EXIT/HALT | halts the step loop. |

**Byte-exact evidence (grounded this session):**
- I/O clean-room oracle: **echo / yes / cat all byte-exact strict == burst == unix**
  (`_agent_io_reference.py`, ran clean: `echo b'hello\n'`, `yes b'y\ny\ny\ny\n'`,
  `cat b'meow world\n'`, `ALL OK`).
- Self-emulated matmul (the transformer running the bytecode of its own matmul): the
  `selfhost/test_matmul_self_emulation.py` battery **5 passed / 2 skipped** — the MUL a matmul
  is built from runs byte-exact through the real forward.
- Prior-landed capstones (memory, verified consistent with the code that produces them): the
  C4-interpreter self-hosting battery + the echo/cat/yes/quine CLI bundles are byte-exact vs
  unix; the ONNX-runtime self-hosts (`onnx_runtime_c4subset.c`) with `open`/`read`/`close`.

The `isa.interpret` reference, the numpy fixed-point reference, and the neural forward agree
byte-for-byte on the exercised set — the standing project invariant (== c4.c / numpy / isa).

---

## 2. I/O read-at-once / output-at-once limits + fold status (C4_IO_BURST, #768)

Two modes, both byte-exact (`strict == burst == reference == unix`, confirmed this session):

### STRICT mode = 1 byte / forward — the NO-FOLD self-emu form
The **program itself** walks §Memory: `LI/LC mem[p]` → NUL-test `BZ` → `PRTF` the one byte in
AX → `p++`, one genuine forward + think-frame per byte. `LC` is read NEURALLY (step-trace:
`LC → AX = 104 = 'h' = mem[0]`). This is the honest **no-fold** I/O: every emitted/ingested byte
is one transformer forward. Measured step counts (reference oracle): echo `hello\n` = **93
steps**, yes ×4 = **145 steps**, cat = **173 steps**.

### BURST mode = whole buffer in ONE runtime syscall op — a fold-like macro
`PRTF` becomes a runtime syscall that C-loops `mem[ptr..NUL] → stdout` in ONE op (no intermediate
think-frames); `READ(fd,buf,n)` pulls a stdin chunk → §Memory input-KV in one op. Same programs
measured: echo = **3 steps**, yes ×4 = **9 steps**, cat = **13 steps**.

**Per-op at-once limits (grounded in `_agent_io_progs.py` / `_agent_io_reference.py`):**
- **PRTF-burst emits the whole NUL-terminated string** in one op (the runtime walks §Memory
  from AX until the 0x00 terminator; bounded by the NUL and the 8-bit §Memory address window).
- **READ ingests up to `n = ax` bytes per op**, where the streaming `catchunk` form asserts
  **`1 ≤ chunk ≤ 200`** ("chunk must fit the 8-bit §Memory window"). This is the c4
  `READ(fd,buf,n)` convention, capped by the 8-bit §Memory window (≤ ~200/255), not a fixed 255.
- **Arbitrary-length files** stream via a `READ→NUL-terminate→PRTF-burst→loop` (`catchunk`):
  each turn rewrites the SAME `BUF..BUF+chunk` addresses, so the previous chunk's store rows are
  SUPERSEDED (free-driven eviction), keeping the KV pinned at `~chunk + window` — NO OOM at any
  file size.

**Fold status (stated clearly):** BURST is a **native runtime macro-op (fold-like)** — it
collapses the per-byte forwards into one syscall. A **strict NO-FOLD self-emulation uses per-byte
neural I/O (1 byte/forward)**. Both are byte-exact; they differ only in whether the I/O loop is a
neural per-byte walk or a runtime macro.

**Burst speedup (wall, from #768, memory):** echo **41.6×** (91→2.2 s, 51→3 forwards), cat
**13.9×** (121→8.7 s) — because burst removes the per-byte forwards, which were most of echo/cat's
steps. Per-forward stays ~0.2–0.7 s (forward-bound).

*(The `C4_IO_BURST` all-C runtime binary `onnx_runtime_nibble_incremental.c` lives in the
external `c4_doom` tree; the byte-exact ORACLE that defines both modes — `_agent_io_reference.py`
— is here and was run clean this session.)*

---

## 3. How fast with the RENDER levers applied (MEASURED this session)

### The two render levers (branch `render-on-transformer-realtime` @ `44811fb6`)
Both are **byte-exact** (L∞ ≪ 0.5-nibble VM-integer decode margin → 0 decode flips) and were
MEASURED this session on A5000 cuda:0 on the SAME blogspec compact-SwiGLU narrow-band block
structure the self-emu model uses:

| Lever | What it does | MEASURED collapse |
|-------|--------------|-------------------|
| **depth-fused register-band** (`_agent_depthfused_registerband.py`) | carry the compact FFN band through the full megablock depth in registers, layer weights smem-resident, band→HBM once | per-layer slope **2.700 → 0.494 ns/layer = 5.5×** |
| **rows-per-warp compact broadcast-MAC** (`_agent_persistent_occupancy_base.py`) | drop `tl.dot` (which zero-pads the 18–51-wide band to 32/64, wasting 40–60% of the MAC); `tl.sum` over the TRUE compact width, warp filled by ROWS | block-0 recompose base **3.962 → 0.647 ns = 6.1×** |

### Do they port to self-emu? YES — and the multiplier is LARGER than on doom.
The self-emu per-step differs from doom-render ONLY in the opcode MIX, not the block structure:
a self-emu forward runs the bytecode of a MATMUL, so its steps are the fixed-point-MAC inner
loop (`IMM/PSH/LI/LEA/ADD/MUL` + `SHR`-or-`DIV` rescale + loop-control) — **MUL(46)/DIV(185)-
megablock-heavy**, whereas doom-render is DIV≈0.00003%, MUL≈0.09%. The render levers' slope
collapse pays off *exactly* on those deep megablocks, so re-weighting the SAME measured base +
slope by the self-emu op histogram (`_agent_selfemu_render_levers.py`) gives:

| per-step form | mean megablock depth | BEFORE (padded `tl.dot` + HBM round-trip) | AFTER (rows-per-warp + register-band) | **lever speedup on the FFN/per-step term** |
|---|---|---|---|---|
| self-emu SHR-MAC (fast/inline) | 9.0 blocks | 29.3 ns | 6.1 ns | **4.8×** |
| self-emu DIV-MAC (paged) | 23.1 blocks | 67.4 ns | 13.1 ns | **5.2×** |
| doom render (contrast) | 5.4 blocks | 19.6 ns | 4.3 ns | 4.5× |

**So depth-fusion + rows-per-warp give ~5× on the self-emu FFN/megablock term — at the HIGH end
of the projected 1.5–3× (and above it), because self-emu's structure is MORE megablock-deep than
doom's, which is where the per-layer-slope collapse lives.** Self-emu's heavier structure does
NOT limit the lever; it AMPLIFIES it.

### Honest relationship to the ~0.044 ms/step baseline (the important caveat)
- The two render levers measure the **pure fused-kernel per-step compute** (nanoseconds). The
  canonical self-emu **~0.044 ms/step** (`_run_complete_self_forward_kbatch.py`, 41,161 real VM
  steps / 8,201 forwards, 0 mismatches) is a *different, higher* number: it is
  GPU + speculation(big-K) + bounded-KV + a CUDA-graph (LEVEL-2 `pos_sparse_fused`) with a
  SELECTIVE-fp64 LEA-snap block — NOT the pure Triton register-band megakernel.
- `pos_sparse_fused` states this explicitly: the CUDA graph "collapses ~1500 CPU launches to ONE
  graph launch/step; the GPU-side kernels still run sequentially inside the graph … a genuine
  single-kernel persistent megakernel would need a hand-written Triton/CUDA C kernel that the
  SwiGLU + softmax1 + ALiBi schedule does not currently have." **The render levers ARE that
  missing hand-written Triton register-band megakernel** — they are complementary to the
  0.044 ms path, not redundant. Porting them replaces the sequential-inside-graph FFN term with
  the register-resident depth-fused chain, the ~5× above landing on the FFN/megablock portion of
  the step (which the megakernel profile put at ~50%, the rest bounded-KV attention + overhead).
- **Honest ceiling: self-emu is µs/step BY NATURE** — every step is a full neural model forward.
  The render levers SHAVE the per-step (~5× on the FFN term), they do NOT make self-emu realtime.
  A self-forward is ~23 M position-sparse steps; at the shaved rates it is still tens of minutes
  to hours, never fps. This is the correct, un-inflated read (the memory's own "~18 min" for the
  0.5B self-forward already banked the CUDA-graph fusion; the register-band lever pushes the FFN
  term below that but the ~23 M-step COUNT is the residual wall).

*(Port status: the levers are BUILT + byte-exact + measured against the render/blogspec compact
block structure. Wiring them into the self-emu `pf_kbatch`/`pos_sparse_bounded` runner as the FFN
kernel is a mechanical Triton-kernel swap — the block structure is identical; it was not fully
wired into the self-emu runner in this session, so the ~5× is the MEASURED-slope projection onto
the self-emu op histogram, not an end-to-end self-forward re-time. The slope/base collapses
themselves are direct GPU measurements, not projections.)*

---

## 4. The speed ladder (all grounded + byte-exact, canonical model)

A single self-forward, best-optimization trajectory:

```
~months  (dense × un-optimized 7.6 s/step)
  → 28–68 hr   (composed: block-skip + pos-sparse + LEA-fp64 + direct-CAM + L1/L2 fusion)
  → 18 hr      (#746 bounded-KV — FLAT in S, was growing 6.4/12.4/34.4 ms over S=300/900/3000)
  → ~1.14 hr   (#747 big-K, K=128 = 22.1× fewer forwards; kv_rows flat 64)
  → ~18 min    (#748 selective-fp64 + vectorized/fused; only block 239 lea-addr-nib is fp64,
                rest fp32) — MEASURED 0.044–0.047 ms/step, VRAM flat 15.45 GB
  → + render levers (this session): ~5× on the FFN/megablock term of the per-step (byte-exact),
                shaving the ~18 min further but NOT to realtime — µs/step floor stands.
```

Two orthogonal lever axes that MULTIPLY (do not compete):
- **step COUNT:** position-sparsity (~33× — every live block affects the decode at exactly ONE
  query row) × big-K speculation (~22× fewer forwards) × native-fp32-MAC (~8–14× fewer steps/MAC
  vs the 76–101 interpreted rate).
- **ms/step (per forward):** bounded-KV (kills K/V-over-S) × selective-fp64 × the render levers
  (~5× FFN term, this session).

Also landed (#831): the self-emu GLOBAL address-CAM is now **O(1)** (`selfemu_direct_cam.py`,
`C4_SELFEMU_DIRECT_CAM`) — the mem-LI/LC + stack-pop + LEV-ret-PC heads no longer softmax over
every store row; they direct-gather the resolved latest-write-wins winner (byte-exact by
construction). Removes the O(store) VRAM wall as the emulated working-set grows (n_store=131072:
OFF OOMs, ON 9.6 ms).

---

## 5. The working-set INVERSION (the crux)

This is why self-emulation is *tractable-but-slow* while doom is *tiny-but-slower-per-step*:

- **Self-emu:** huge TOTAL work (23 M+ steps), but a **bounded ~64-row per-step KV** — operands
  STREAM in and are freed. Uniform op, no persistent heap → per-step KV is small and FLAT.
- **Doom:** a tiny program (3976 instr), but a **~262k-row per-step KV** — the heap PERSISTS
  (screen / sintab / cmap / zbuf written once, read many, never freed).

ms/step follows per-step KV, so the **SMALL program (doom) is the slow one per step**; the LARGE
self-forward is bounded per step but pays in step COUNT. This inversion is why self-emu CAN take
block-MoE / bounded-KV cleanly (uniform op, bounded KV, no heap) and doom CANNOT (heterogeneous
ops + persistent-KV spans break the per-step block-skip contract).

---

## 6. Honest caveats (do not inflate)

- **µs/step floor, NOT realtime.** Every self-emu step is a full neural model forward. The
  0.044 ms/step is GPU + speculation(big-K) + bounded-KV + selective-fp64 + CUDA-graph — a
  best-case, on-A5000, in-VRAM number. The render levers shave the FFN term ~5× on top; a
  self-forward is still tens of minutes to hours, never fps.
- **The 0.044 ms end-to-end was the largest tractable 41k-step sub-forward × the runner's own
  throughput**, not a monolithically-assembled full-0.5B run. Width-≥2 intermediate dot-product
  ADD frames hit the #702 1-slot STACK0 deep-stack wall in BOTH composed and K=1 paths (a
  draft-path property); depth-1 MACs (what GEMM is built from) + FINAL dot/matmul are byte-exact
  every step — full intermediate exactness for wide dots needs the KV-backed-stack path.
- **Selective fp64 stays.** Block 239 (lea-addr-nib) is fp-fragile; it runs fp64 (µs, 1/242
  blocks) so the nibble decode snaps exact. Keep it — the render levers are fp32 elsewhere and
  byte-exact, but the LEA-snap block is the one that must stay fp64 (or use the `C4_LEA_INT_SNAP`
  exact-integer decode).
- **Golden is `174ece66`, not `069cc32f`** (see §0). Every number here was produced with the
  golden untouched (all measurement files are additive `_agent_*`, off the build path).

---

## Reproduce

```
# I/O modes byte-exact (strict == burst == unix)
PYTHONHASHSEED=0 python -m c4_min.selfhost._agent_io_reference

# self-emulated matmul byte-exact
PYTHONHASHSEED=0 python -m pytest c4_min/selfhost/test_matmul_self_emulation.py -q

# the render levers (measured slope/base collapse), on the branch:
#   git show render-on-transformer-realtime:c4_release/c4_min/_agent_depthfused_registerband.py
PYTHONHASHSEED=0 python -m c4_min._agent_depthfused_registerband --device cuda:0
PYTHONHASHSEED=0 python -m c4_min._agent_persistent_occupancy_base --device cuda:0

# the self-emu op-weighted projection of the levers (this doc's §3 table)
PYTHONHASHSEED=0 python -m c4_min._agent_selfemu_render_levers

# golden (must print 174ece66)
PYTHONHASHSEED=0 python -m c4_min._fingerprint_build
```
