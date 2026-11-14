# INTERP_DOOM_RT_PROOF — W-D: the realtime Doom stack, verified

Wave W-D of the interp proof campaign ([`INTERP_PROOF_COVERAGE.md`](INTERP_PROOF_COVERAGE.md),
method standard of [`INTERP_PROOF.md`](INTERP_PROOF.md)).  Subject: the
optimization stack that took the byte-exact Doom **title frame** from ~1 fps to
**60–77 fps (1-GPU)** — the DRAWPATCH opcode-50 render-macro fold, the honest
sorted-KV read, and the fused FFN kernels on the composed path.  Everything here
is **analysis-only**: neither `c4_doom` nor any `c4_release` source was modified;
every branch artifact was extracted to job-scratch at a pinned sha
(`analysis/interp_doom_rt/extract_stack.py` → `results/stack_inventory.json`).

**What "proof" means here** — same standard as the campaign: every enumerable
domain exhausted (or the exhaustion parameterization stated exactly), Z3
validity-by-UNSAT for the structural lemmas, differential runs against
INDEPENDENT oracles (gcc-compiled `doom_run.c` text extracted structurally from
the branch; the pinned c4vm32), and every residual named, never weakened.

---

## 1. The realtime stack inventory (step 1)

| # | layer | artifact (repo @ branch @ file) | evidence before W-D | W-D gap closed |
|---|---|---|---|---|
| 1 | render fold: DRAWPATCH op | c4_release @ **dangling e33d3023** `c4_min/doom_drawpatch.py` (+ isa band-widen, test, verifier; never merged — recovered via `git fsck`) | battery 9/9 vs its OWN hand-copied C; on-VM 9/9 | **D1+D2+D3**: gcc-verbatim differential 765,216/765,216; TRUE-text on-VM 13/13; provenance audit |
| 2 | frame pipeline / SHA gate | c4_doom @ `task-doom-drawpatch-render-macro` **1c1dfd4** `id_port/_doom_drawpatch_frame.py` (+ `doom_run.c`, `c4vm32.py`, `doom1.wad` pinned) | doc claim SHA `2e883404`, 6,627,391→4,796 steps | **D7a**: gate re-run at pinned branch + transpiler @ HEAD |
| 3 | single-pipeline e2e harness | c4_release @ **dangling 07ba1985** `c4_min/_agent_drawpatch_e2e_pipeline.py` | doc claim 60–77 fps, transformer L∞=0 | **D7c**: attempt vs HEAD (outcome recorded verbatim) |
| 4 | bytecode snapshot + #829 pow2 strength-reduction | `_doom_bytecode_snapshot.npz` (main checkout, untracked, 2026-08-02) + `_apply_pow2` in the e2e harness | none (implicit) | **D7b**: A/B trace-equivalence, 76/92 sites fired, 0 divergence |
| 5 | honest sorted-KV read | **HEAD** `examples/clever_minflop_fp32_runtime.py::HalfLimbCAMMemory` (task #961, doc [`MINFLOP_SORTED_KV_READ.md`](MINFLOP_SORTED_KV_READ.md)); technique `c4_min/faithful_single_dispatch._genuine_value_at` | read-equiv battery 8/8, coreutils stdout | **K1–K4**: Z3 14/14 UNSAT + 719,875-case 4-way exhaustion + deployed differentials |
| 6 | fused FFN kernels (realtime path) | **HEAD** `c4_min/fused_sparse_ffn.py::_fused_hidden_delta_snap_kernel` (C4_FFN_FUSED_HIDDEN) + **dangling 37908d7d** `_fused_hidden_delta_dout_kernel`/`_scatter_add_rows_kernel` (C4_FFN_FUSED_DOUT, never merged) | megachain battery 9/9 byte-exact (doc) | **D6**: snap vs FUSED_DOUT **bitwise** incl. the full-overlap hazard; tolerance vs CSR-order scalar ref |
| 7 | composed dispatch (dead-block fusion, direct-CAM, attn-megablock, precomputed-schedule CUDA graph) | HEAD `c4_min/precomputed_schedule.py` etc. (dangling harness drives them) | e2e L∞=0 vs draft targets (Aug 8) | D7c attempt; **residual R3** — not independently re-proven here (W-C covers direct-CAM resolution == latest-wins; the CUDA-graph replay identity is asserted by the harness gate, not separately proven) |

Pins (full shas in `results/stack_inventory.json`): c4_doom@1c1dfd4 == the
authoritative realtime branch; the c4_release-side DRAWPATCH work exists ONLY as
dangling commits (worktree deleted uncommitted) — e33d3023 (op), 07ba1985 (e2e),
667984ba (fps), 37908d7d (FUSED_DOUT).  **Recovery note:** these are one
`git gc` away from being lost; the stack-table layer 1/3/6 artifacts are
re-extractable via `extract_stack.py` while the objects live.

---

## 2. D1 — provenance audit of the deployed verifier

The deployed on-VM verifier (`verify_drawpatch_onvm.py`, pinned e33d3023) runs a
**hand-copied** `_DRAWPATCH_C`.  Token-normalized diff vs the structurally
extracted true text (`doom_run.c`@1c1dfd4 lines 55048–55113):

| function | verdict |
|---|---|
| `__rd16s`, `__rd32` | **token-identical** |
| `V_DrawPatch` | token-DIFFERS: the copy writes `((char *)((int *)screens)[scrn])` where the true text writes `((char *) screens[scrn])` — semantically identical C (the copy declares `screens` as `int` holding the array base), an extra cast only |
| `V_MarkRect` | **semantically different algorithm**: the copy inlines a single-pass min/max with slot map `[L,T,R,B]`; the true `V_MarkRect` calls `M_AddToBox` **twice** (`(x,y)` then `(x+w−1, y+h−1)`) with slot map `[ymax, ymin, xmin, xmax]` and `else-if` structure |

The abstract M_AddToBox×2 vs single-pass comparison (4 box inits × 12×12
positions × 5×5 sizes, semantics-normalized) disagrees on **3,167/14,400**
cases — **every one of them with `w ≤ 0` or `h ≤ 0`** (e.g. `w=0, x=−4`: true
box `(−5, −999, −5, −999)` vs the copy's `(−4, −5, −4, −5)`); disagreements on
`w,h ≥ 1`: **0**.  The exact disagreement set is in
`results/drawpatch_proof.json` (D1).  **Why this is frame-neutral here:**
`dirtybox` is **write-only in the port** — `doom_run.c` has exactly 4 references
(declaration, the two `M_AddToBox` calls, the `malloc`); nothing ever reads it,
so no stdout byte, framebuffer byte, or SHA can depend on the difference.  The
D2/D3 oracles below use the **true** algorithm, closing the gap rather than
leaning on the deadness argument (which we still state, because the deployed
verifier's 9/9 claim is about its variant).

## 3. D2 — the gcc-verbatim differential (the main fold-equivalence proof)

`oracle_vdp_driver.c` compiles the **structurally extracted true functions**
(`V_DrawPatch`, `__rd16s`, `__rd32`, `V_MarkRect`, `M_AddToBox` — no hand
copying; slices recorded in `results/stack_inventory.json`) with
`gcc -m32 -fwrapv -O1`.  The subject is the pinned `draw_patch` (the deployed
macro).  Both sides run the identical persistent-image protocol (16 MB image,
per-case patch blob + terminator-rich tail, one screen re-poisoned per case,
rotating sentinels/dirtybox inits) and the comparison is **whole-image region
hashes** (patch band, meta canary, the full 1.75 MB screen zone — vertical post
runoff is legal unclipped C and must match) plus the dirtybox 4-tuple.
The hash mirror itself is protocol-checked at run start (an all-rejected case
must hash identically before any case counts).

Domain (bounded and enumerable — the bounds come from the C constants and the
battery's structure):

| tier | domain | cases |
|---|---|---|
| T1 clip grid | every (w,h) ∈ {0..5}², x on both sides of every RANGECHECK edge, y likewise, xoff/yoff ∈ {−1,0,1}, scrn ∈ {0,1,2,4,5} | 364,500 |
| T2 full sweeps | **every** x ∈ −4..324 and **every** y ∈ −4..204 for 3 geometries (scrn 0 and 5) | 206,283 |
| T3 pixel values | every byte value (256), **every ordered pair** through 1×2 and 2×1 patches (2×65,536) | 131,328 |
| T4 structure | every post-sequence (length ≤ 3) over a 6-symbol alphabet {terminator, (0,0), (0,1), (1,0), (255,1), (2,255)} × column counts 1–3 × clip-corner positions, **plus adversarial columnofs** {0,1,4,8,12, 0x8000, 0xFFFF, 0x10000, 0x10004} (header/offset-table/tail/just-past-region) | 3,105 |
| T5 random composites | seeded LCG, w,h ≤ 40, arbitrary posts, random (x,y,scrn,offsets) | 60,000 |

**Verdict: 765,216 / 765,216 byte-identical** (`results/drawpatch_proof.json`,
wall 1,010 s, CPU).  Screen-pointer stride note: the gcc oracle fills
`screens[s]` under its native 4-byte `int*` stride, the macro under the VM's
8-byte stride — each side's layout points every `screens[s]` at the same
per-screen framebuffer, so a stride or index error on either side blits to the
wrong screen and fails the zone hash; the VM-ABI stride itself is exercised by
D3b (true text compiled with the transpiler's 8-byte pointer scaling).

## 4. D2x + D3c — the coordinate-overflow fork (found, witnessed, bounded)

The macro computes `x − xoff` / `x + width` in **unwrapped** Python ints; the
compiled function wraps mod 2³².  With `xoff,yoff ∈ signed-16` and
`width,height ∈ signed-16` the only observable fork is
`x ∈ [2³¹−32768, 2³¹)` with `width > 0` (and the y analog): there `x + width`
wraps negative → the C's `x + width > 320` compare passes → RANGECHECK passes
with `x ≈ 2³¹`.  **Witnessed on the pinned VM (D3c):** at `x = 0x7FFFFFFF,
w = 1` the compiled function passes RANGECHECK, runs `V_MarkRect`
(dirtybox `[999, 0, −999, 2147483647]` — the true M_AddToBox semantics, live),
then **crashes with IndexError** on its first byte store (`desttop ≈ 2³¹`, far
outside the 272 MB VM image).  The macro rejects cleanly (no write).  No fork
input can land inside any runnable implementation's image (passing RANGECHECK
pins `desttop ≈ 2³¹`), so **no completed frame exists on the unfolded side** —
there is no observable byte-exactness violation, and every `V_DrawPatch` call
site in `doom_run.c` (23 sites audited, D2x) passes screen-space coordinates
(`viewwindowx ± …`, literals, screen globals — all ≪ 2³¹).  Recorded verbatim,
never weakened: the fork is real, unreachable from the engine, and un-runnable
on the unfolded path.

## 5. D3 — the on-VM tier (the semantics the realtime stack runs)

- **D3a** — the deployed verifier re-run with c4vm32 sha-pinned
  (`c8a8441f…` == branch 1c1dfd4 == shared working tree): **9/9 byte-identical**
  (framebuffer + dirtybox vs its own C near-copy) — the doc's claim reproduces.
- **D3b** — **NEW: the TRUE branch text** (verbatim slices, `int *screens`
  globals so `screens[scrn]` compiles with the transpiler's real 8-byte pointer
  scaling) compiled through `src.compiler` @ HEAD onto the pinned c4vm32, vs
  `draw_patch` + the **faithful** M_AddToBox×2 mark_rect: **13/13 byte-identical**
  (the 9 battery cases + w0h0, w0h0-with-offsets, negative width, vertical
  runoff past the 64 KB screen — the compare window covers the runoff band).
  This closes the D1 hand-copy gap against the real source text.
- **D3c** — the fork witness above.

## 6. K — the sorted-searchsorted KV read == latest-wins CAM select (gap b)

The realtime title path itself reads memory via **direct-CAM**
(`C4_DIRECT_CAM_BATCHED/_VEC`); its resolution == latest-wins over the schedule
is W-C's result ([`INTERP_RUNTIME_PROOF.md`](INTERP_RUNTIME_PROOF.md) §C).  This
wave proves the missing link for the honest-KV swap (and the deployed min-flop
runtime at HEAD):

- **K1 (Z3 Int, 14/14 UNSAT)** — L1 bisect-found (n = 2..5 symbolic sorted
  keys: `q ∈ K ⟺ pos < n ∧ k_pos = q` for `pos = #{k_i < q}`, the
  searchsorted-left index); L2 unique-slot (any index holding q IS the bisect
  position); L3 insert-preserves-sorted at every position p **under the
  deployed new-address guard** (`base[p−1] < x < base[p]`; the guard-free form
  is REFUTED — expected-SAT, exactly why the deployed code checks
  `keys[pos] == a` and updates in place); L4 argmax-latest exists-if-any-match,
  is unique, and is the max-ordinal row (the CAM select of W-C B5 ==
  reverse-scan newest-first).  Write ordinals are constrained non-negative
  counters (the real invariant; stated).
- **K2 (exhaustive)** — every write sequence over key universes |K| ∈ {1,2,3}
  to length 10 (541,717 static checks: reverse-scan == dict-latest == argmax-CAM
  == sorted-bisect on every case) **plus** every interleaved read/write schedule
  to length 7 (178,158 checks — the incremental maintenance sees the CURRENT
  latest between writes).  0 disagreements.
- **K3 (deployed differential)** — `HalfLimbCAMMemory` at HEAD: 9,898 ops
  (random B ∈ 1..3 lanes, inactive writes, absent queries, 50-rewrite duplicate
  storm) vs the reference model — 0 violations.
- **K4 (deployed vectorized reader)** — `_genuine_value_at` (the exact
  technique the KV doc cites): 4,446 random reads + 3,753 unique-frame reads vs
  a scalar latest-store-with-frame<threshold oracle — 0 violations.  The
  equal-frame tie (impossible in production: unique store frames) is
  characterized: the vectorized reader takes the reverse-scan **last-in-log**
  row; a first-of-tie oracle disagrees on 7/4,446 — the tie rule, stated, not
  hidden.

## 7. D6 — the fused FFN kernels (gap c)

`C4_FFN_FUSED_DOUT` exists only in dangling 37908d7d; the HEAD path uses the
snapshot form.  Differential over randomized sparse blocks (5 cases incl. the
**full-overlap hazard** — every active W_down output row is also an up/gate
read dim, the exact write-after-read case the dout design exists for):

- **snap @ HEAD == FUSED_DOUT @ dangling: BITWISE (5/5)** — both compute the
  identical fp32 ops in the identical CSR order; the only difference is where
  the pre-block read comes from (snapshot copy vs direct read under the
  no-writer launch invariant) and where the delta lands (in-place add vs
  scatter-add) — the shipped "byte-exact" claim, now proven on the hazard case.
- kernel vs a CSR-order scalar fp32 reference: max |diff| ≤ 3.1e-5
  (≈2,230 differing fp32 words of 6,144) — the fp32 **sigmoid implementation**
  ulp difference (tl.sigmoid vs torch), same order as the documented 1.3e-5
  gather-vs-dense figure; stated as tolerance, not claimed bitwise.

## 8. D7 — end-to-end

- **D7a (title SHA gate)** — the pinned `doom_run.c` (frame cap 1) compiled
  through the transpiler @ HEAD (554,440 instrs), run twice on the pinned
  c4vm32: baseline (function path) 91,146,805 cycles, macro (DRAWPATCH
  tool-call intercept + faithful mark_rect) 88,236,234 cycles
  (2,910,571 steps folded in the first frame — the frame includes engine
  startup; the published 6,627,391→4,796 numbers are the steady frame).
  Result: **baseline SHA == macro SHA == `2e883404…`** — the fold's end-to-end
  byte-exactness gate re-established at current pins
  (`results/e2e_proof.json`).  (First attempt FAILED with macro SHA
  `6a8d3f43…` — root-caused to a bug in MY harness: it resolved the
  `screens`/`dirtybox` pointers at intercept-install time, before
  `I_InitGraphics` set them; the branch runner resolves lazily on first call.
  Fixed; recorded here verbatim, not hidden.)
- **D7b (#829 pow2 rewrite)** — the e2e pipeline rewrites `IMM 2^k; DIV` →
  `SHR k` / `IMM 2^k; MOD` → `AND 2^k−1` on the real snapshot before drafting;
  DIV is signed-truncating and SHR arithmetic on this VM, so soundness needs
  non-negative dividends.  A/B execution of the snapshot prologue
  (c4vm32-semantics interpreter, identical stubbed-syscall environment on both
  sides): 92 static sites, **76 fired, every one equalizes at its successor
  step** (DIV==SHR, MOD==AND), 0 divergence elsewhere (4,988 compared steps —
  the window ends at the stubbed-environment `exit`; site coverage stated).
- **D7c (composed GPU pipeline)** — attempted at the harness's **native Aug-8
  dependency tree** (the e33d3023 `c4_min`/`src`/`examples` subtrees extracted
  to scratch; HEAD has since removed `nibble_pure_forward`, so the dangling
  harness cannot import against HEAD).  What ran, both attempts: the 92 pow2
  rewrites applied, the REAL doom bytecode drafted to **4,794 steps (DIV-free**
  — exactly the published folded-frame step count), the sparse model built
  (264 blocks, dim 1224, 6.8 s) — then **CUDA OOM in
  `precomputed_schedule.materialize_dense`** (a 20 MiB alloc; both A5000s held
  ≥ 22.9/24.5 GiB by concurrent processes during the window).  The L∞=0
  dispatch assert therefore did NOT re-run; log verbatim in
  `results/e2e_proof.json`.  See R2.

## 9. Composition chain + honest residuals

realtime stack ≡ proven semantics, link by link:

| link | lemma / gate | status |
|---|---|---|
| title C source → VM bytecode | transpiler TV (W-T, 50/53 gcc-oracle constructs; doom-relevant families pass) | W-T (cited) |
| bytecode → folded trace | DRAWPATCH op == compiled whole `V_DrawPatch`: D2 gcc-verbatim 765,216/765,216 + D3b true-text on-VM 13/13 + D7a SHA gate | **proven** (fork §4 bounded, unreachable, un-runnable) |
| folded trace + pow2 rewrite → drafted window | D7b A/B trace-equivalence (76/76 fired sites) | **proven on the prologue window** |
| drafted window → transformer dispatch | e2e harness L∞=0 assert (Aug 8) / D7c attempt | see R2 |
| transformer memory read (direct-CAM) | W-C: resolution == latest-wins over the schedule | W-C (cited) |
| honest sorted-KV read (the swap-in) | K1–K4: sorted-searchsorted == argmax latest-wins == reverse-scan == dict, + deployed differentials | **proven** |
| fused FFN kernels (hidden/dout) | D6: snap == FUSED_DOUT bitwise incl. hazard; vs scalar ref ≤ 3.1e-5 (sigmoid ulp) | **proven** (tolerance stated) |
| whole title frame | D7a SHA gate: baseline == macro == `2e883404` | **re-run at pins** |

**Residuals (honest, each with its reason):**

- **R1 — the c4_release-side realtime artifacts are dangling commits.**
  `doom_drawpatch.py` (e33d3023), the e2e harness (07ba1985), the fps harness
  (667984ba), and the FUSED_DOUT kernels (37908d7d) were never merged; they
  live only as unreachable objects (recovered by `git fsck` for this wave).
  Everything proven here is proven AT THOSE PINS (recorded in
  `results/stack_inventory.json`); a merge or gc changes the provenance, not
  the proofs.
- **R2 — the composed GPU pipeline's L∞=0 dispatch assert did not re-run.**
  The dangling harness targets its own Aug-8 tree (HEAD removed
  `nibble_pure_forward`); extracted to scratch, it runs mechanically — 92 pow2
  rewrites, the 4,794-step DIV-free draft of the REAL doom bytecode, and the
  264-block model build all reproduce — but both attempts died in CUDA OOM
  inside `materialize_dense` while both A5000s were ≥ 93 % occupied by other
  processes.  This is resource contention in the verification window, not an
  API or semantics failure; re-run `proof_e2e.py`'s D7c on an idle GPU to close
  it.  The **60–77 fps number itself is NOT re-measured by W-D** — W-D proves
  byte-exactness of the levers, not wall-clock (the fps decomposition remains
  the Aug-8 measurement of `DOOM_REALTIME_ACHIEVED.md`).
- **R3 — the composed dispatch fabric** (dead-block fusion, attn-megablock,
  block-0 [D,K] fold, precomputed-schedule CUDA-graph replay identity) is
  asserted by the e2e harness's L∞=0 gate, not separately re-proven; W-C
  covers the direct-CAM read resolution; the CUDA-graph replay == eager
  identity has no independent proof layer (the graph capture/replay is treated
  as execution machinery).
- **R4 — dirtybox is dead in the port** (write-only; §D1).  The macro's
  faithful M_AddToBox×2 is proven against the true algorithm (D2/D3b), but the
  deployed 9/9 verifier's variant V_MarkRect would diverge from the true one
  on `w≤0/h≤0` geometries if dirtybox ever became live.
- **R5 — the D2 exhaustion parameterization.**  Patch *geometry* and
  *coordinates* are exhausted at the C constants' boundaries (tiers T1–T4) and
  pixel *values* fully at ≤2-pixel patches; larger patches are covered by 60k
  seeded random composites + the 9-case battery + the real title-sized 60×40
  and 300×168 cases (D3b/e2e).  Columnofs ≥ 2³¹ (address wrap inside the patch
  walk) are outside the gcc oracle's portable domain and outside every
  runnable image; scrn < 0 is outside portable C (the VM defines it as a
  wraparound read; excluded from both oracles, stated).
- **R6 — the sigmoid ulp** (D6): kernel-vs-reference is tolerance-stated
  (≤3.1e-5 ≪ the nibble decode margin), not bitwise; the kernel-vs-kernel
  equivalence (the shipped claim) IS bitwise.

## Reproduce

```bash
PYTHONHASHSEED=0 OMP_NUM_THREADS=2 python analysis/interp_doom_rt/extract_stack.py
python analysis/interp_doom_rt/extract_aug8_tree.py        # the D7c native tree
PYTHONHASHSEED=0 OMP_NUM_THREADS=2 python analysis/interp_doom_rt/proof_drawpatch.py   # ~17 min full
PYTHONHASHSEED=0 OMP_NUM_THREADS=2 python analysis/interp_doom_rt/proof_onvm.py        # ~3 s
PYTHONHASHSEED=0 OMP_NUM_THREADS=2 python analysis/interp_doom_rt/proof_kvread.py      # ~6 s
CUDA_VISIBLE_DEVICES=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=2 python analysis/interp_doom_rt/proof_kernels.py
PYTHONHASHSEED=0 OMP_NUM_THREADS=2 python analysis/interp_doom_rt/proof_e2e.py         # D7a gate + D7b + D7c
```

Artifacts: `analysis/interp_doom_rt/results/*.json`
(`stack_inventory`, `drawpatch_proof{,_quick}`, `onvm_proof`, `kvread_proof`,
`kernels_proof`, `e2e_proof`).

---

## Postscript (2026-11-13, wave W-SE): the D7c rerun — R2 CLOSED, and a NEW finding

The pending R2 ("re-run proof_e2e.py's D7c on an idle GPU") was executed.
Environment: GPU0 (RTX A5000, shared — contention noted below), torch
2.10.0+cu128, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, host
MemAvailable ≥ 25 GB for the harness guard (polled for; earlier same-day
attempts were refused by the guard at 4.1 GB and by a CUDA OOM while the GPUs
were heavily occupied — the original R2 condition).

**What ran** — `W_D_GPU=0 PYTHONHASHSEED=0 OMP_NUM_THREADS=2 python
analysis/interp_doom_rt/proof_e2e.py` (D7a + D7b re-held identically; then
D7c), an identical D7c repeat for determinism, and a lane probe
(`analysis/interp_doom_rt/probe_d7c_mismatch.py` →
`results/d7c_mismatch_probe.json`).

**Outcome, verbatim (never weakened):**

| gate | result |
|---|---|
| harness guard (host RAM) | PASSED (27.0–32.8 GB) — the OOM/GUARD blocker is gone |
| 92 pow2 rewrites / 4,794-step DIV-free draft / 264-block build | reproduce (build 7.2–14.4 s) |
| **transformer-decode L∞=0 assert** | **FAILED: `8 mismatches (MISMATCH!)` — DETERMINISTIC (two identical runs, same count)** |
| native DRAWPATCH macro-op == reference blit | **PASSED** (fb sha `7f048b4d`) |
| composed frame walls | 26.7–37.4 fps serial, 45.0–49.6 fps true-pipe, 53.4–74.8 fps 2-GPU (VRAM peak 3.52 GB) — the wall is NOT the claim here |

**The finding, stated exactly:** the composed pipeline now runs to completion,
but on this stack (torch 2.10.0+cu128, A5000) its byte-exact assert reports
**8/4,794 mismatching lanes deterministically**, where the Aug-8 original
recorded 0. The fps decomposition and the macro-op gate are unaffected. R2's
"resource contention, not semantics" framing is therefore **refuted for the
current stack**: this is a real, reproducible divergence of the composed
dispatch under the pinned aug8 tree when run under today's torch — consistent
in class with the W-F G0 / W-SE census findings (CUDA libdevice last-bit drift
flipping decodes at ties), but NOT root-caused to a lane in this wave.

**Probe observations (recorded, scope-labeled):**

1. An inline replication of the pipeline's verify section that additionally
   exposes the CURRENT repo tree on `sys.path` (after the pinned aug8 root)
   builds a **dim-1464** model and the verify PASSES **0/4,794**; the
   harness's exact import scope ([aug8, c4_doom] only) builds the pinned
   **dim-1224** model with the 8 mismatches. The same pinned pipeline source
   runs both times — the difference is which auxiliary modules resolve — so
   the 8-mismatch divergence is **import-scope-dependent**, not inherent to
   the aug8 weights. Root-causing that resolution split (and the
   1224-vs-1464 dim split) is future work; it bound this wave's probe because
   the lane-level dump needs the pinned-scope run, which was blocked by
   host-RAM/GPU contention after the two D7c completes (guard refusals at
   24.6 GB MemAvailable; GPU0 at 19.9–23.2 GiB used by concurrent processes;
   recorded in the probe log).
2. The mismatch count is deterministic (8 = 8); the mismatching lanes'
   identity was not dumped before the window closed.

**Residual (supersedes R2):** R2 is CLOSED (the rerun happened; outcome
recorded verbatim in `results/e2e_proof.json` §D7c). New open item **R7**: the
composed pipeline's decode assert fails 8/4,794 lanes deterministically under
the pinned aug8 import scope on torch 2.10.0+cu128 — root-cause (lane
identities, tie-vs-margin analysis via the W-SE census rates) and the
import-scope dim-1224/1464 split. The 60–77 fps claim's byte-exactness
precondition is no longer established at the HEAD stack; the SHA gate (D7a),
the fold differentials (D2/D3b), and the macro-op gate remain green.

---

## Postscript (2026-11-13, wave W-R7): R7 RESOLVED — resolved-as-(a), refined:
HEAD is not the cause; the Aug-8 expectation row is stale

Full evidence: `analysis/interp_doom_rt/r7/` (BISECTION.md + probe scripts +
`results/r7_verdict.json`). Analysis-only; the pins and the `c4_doom` tree were
never written (overlay scopes + runtime attribute wrapping only).

**Reproduction (lane-level, first time).** The harness scope (the exact D7c
subprocess import order, the real pinned `main()`) reproduces the 8/4,794
deterministically. All 8 lanes are the **same site** — `pc 552180`, a `IMM 8;
DIV` → `IMM 3; SHR` #829-pow2-rewrite site (the `(x+7)>>3` round-up divide) —
all `ax`-channel only, and the model emits **`0xFFFFFFFF` on every one**. The
window executes that site 36×: the 28 passing operands all have **bit 8
clear**, the 8 failing ones (439, 2311, 511, 327, 367, 263×3) all have **bit 8
set** — the predicate is exact.

**Root cause (weights, not drift).** A synthetic SHR battery through the same
composed machinery fails exactly `bit8(v)` (58/225 valid tests, all failures
`0xFFFFFFFF`, draft always C-correct), and a runtime wrap of the batch decode
dumps the raw AX nibble-dim floats: failing rows hold
`[402, 631, 792, 987, 1182, 1377, 1572, 1835]` against a decode domain of
`[0,16)` (passing rows hold clean `[4.0, 1.0, 0.0, …]`). Every nibble
re-quantises to 15 ⇒ `AX=0xFFFFFFFF`. Magnitudes 30–100× out of domain — this
is a **hard wrong-write by the SHR unit**, not a near-tie decode flip: no
torch/CUDA version could have decoded these lanes correctly.

**Bisection (verbatim table in r7/BISECTION.md).** No Aug-8→HEAD change moves
the 8 lanes: the draft is byte-identical across scopes (0 diff lanes); the
snapshot sha is unchanged since Aug 2; swapping **all 20 differing `c4_min`
modules to HEAD** (pf_speculative with the W-O oracle fixes + store-check,
nibble_pure_forward full-32, nibble_bitwise with the Nov tight-shifter, …)
leaves the mismatch set bit-identical (dim still 1224). G1–G5 / exp2 /
READ_SLOT_MAP live in `examples/*` files **absent from the pinned tree** — they
cannot participate in D7c. The pinned Aug-8 *continuous* harness itself reports
**8 mismatches today** on the pow2 image (with pipe-vs-serial still 0); its
`--image base` mode is unrunnable (own DIV-free assert). The dim-1224/1464
split is closed: 1224 under every faithful variant (HEAD-first crashes on
`doom_drawpatch`, which exists only in the dangling pins); W-SE's dim-1464 run
was a mixed-scope artifact of the earlier inline replication and carries no
evidential weight.

**Why Aug-8 recorded 0.** The in-repo Aug-8 byte-exactness evidence never
executed SHR: `DOOM_REALTIME_ACHIEVED.md`'s transformer-half numbers match the
**FPS harness** (`07ba1985:_agent_drawpatch_frame_fps.py`), which drafts
3,000,000 steps **without** the #829 rewrite and asserts composed-vs-OFF — and
the **un-rewritten 4,794-step window executes zero SHR** (census: DIV 36,
SHR 0, SHL 0). The #829 rewrite *creates* the 36 SHR executions and thereby
exposes the latent defect at 8 of them. The composition-table row "e2e harness
L∞=0 assert (Aug 8)" above mis-attributes that evidence; no in-repo artifact
shows the e2e pipeline's (rewrite + model-vs-draft) assert green.

**Verdict.** **(a), refined.** (b) is refuted (nothing that changed since Aug-8
moves the lanes); (c) is refuted as a remedy (the pin is faithful — pipeline
sha == `07ba1985`'s, `c4_min` == `e33d3023`'s == `07ba1985`'s for every
model-side module, `run_c4_min` == `c4_doom@1c1dfd4`'s — re-deriving the pins
re-pins the same defective weights). The 8 lanes are **not** a W-O oracle-fork
class; they are a **model-weights fork still live at HEAD** in the
`c4_min` doom family's SHR unit, exposed by the #829 rewrite. Consequence: the
D7c gate needs a **model fix** (the SHR unit of the `lib_neural` /
`nibble_pure_forward` build; `b123d0bb`'s tight direct-nibble shifter is the
in-repo precedent but is wired for the fits-0.5B family — the
`nibble_bitwise@HEAD` swap proves it does not reach this build). Until then,
record D7c as expecting **8 known-defect lanes**, and scope the 60–77 fps
claim's byte-exactness precondition to the **un-rewritten (base) image** on
this window. **R7 is CLOSED** (superseding residual: the SHR-unit model fix
itself, which is production work, not analysis).

---

## Postscript (2026-11-13, wave FX-6): the superseding residual is CLOSED — the
SHR model fix landed, D7c is 0/4794

Fix: `c4_min/shift_tight_nibble.py::build_amount_blocks` block 1 computed
`KEEP = 1 − step(N ≥ 32)` as an **additive** write (no SET clear) — sound only on
a PRIVATE slot.  In the compacted doom build, `compact_alloc`'s dim coloring
legitimately shares the `TS_SHR_KEEP` slot with the SHL chain's scratch
(`TS_SHL_FEQ+0 / COARSE+2 / FINE_LO+2` — disjoint weight intervals, and the
empirical value-liveness probe battery has NO shift program so the stale value
was never observed), leaving the SHL residue in the slot when SHR's amount block
adds 1.  The residue is nonzero exactly when the popped operand's nibble 2 is
odd — **bit 8 of v, the exact W-R7 predicate** — so `KEEP = 1 + stale`, every
KEEP-gated relu window in the SHR assemble/signfill/recompose runs off its
operating point, and the AX nibble band lands 30–100× out of domain
(`[402, 631, …, 1835]` → every nibble requantises to 15 → `0xFFFFFFFF`).
Per-block replay of the composed row compute localized the first offender to
`bw-tshift-SHR-asm` (OUT_NIB[1] = 34 instead of 2 for v=263, k=3) with the
explosion in `bw-tshift-SHR-signfill`; the standalone gadget never sees it
because its layout gives every band a private slot (78,228/78,228 both
directions, before AND after the fix).

The fix is the one missing SET clear (`u = _clear(b1, u, L.KEEP)` before the
`+1`), making KEEP exact on any slot.  NOT golden-relevant:
`c4_min/shift_tight_nibble.py` is not on the `neural_vm` golden build path
(`test_golden_174ece66_untouched.py`'s regex), and the doom/vanilla `c4_min`
families are off the `174ece66` / `e50521f3` golden.

Gates (GPU A5000, `PYTHONHASHSEED=0 OMP_NUM_THREADS=2`; scope = pinned aug8 +
all differing c4_min modules from the fix commit — the W-R7 `aug8_head20` scope
+ the fix; evidence in `analysis/interp_doom_rt/r7/results/`):

* **Synthetic SHR battery (the W-R7 acceptance test), composed path:
  225/225 valid tests (< 2²⁴) model-exact** — was 58/225 with the bit-8
  predicate exact (`fx6_shr_battery_composed_aug8_fx6fix.json`; the 132 rows
  with v ≥ 2²⁴ are draft-limited (`draft_wrong=132`), excluded by W-R7's own
  accounting, unchanged).
* k-sweep k ∈ {1, 2, 4, 5, 8}: **1,120/1,120 valid tests exact** (was k=1,2: 6
  fails; k=4,5: 7; k=8: 11/12 on W-R7's tiny set).
* **D7c lane probe (`probe_r7_lanes.py`, the real pinned 4,794-step window,
  `--scope custom` over the fix): 0 / 4794 mismatches** — the 8 known-defect
  lanes are gone (`fx6_lanes_aug8_fx6fix.json`; the un-fixed harness scope
  still reproduces 8/4794 in the same session).
* Standalone tight gadget after the fix: SHR 78,228/78,228 vs the ARITHMETIC
  reference (incl. negatives and n ≥ 32), SHL 78,228/78,228 — byte-exactness
  preserved.

Consequence for the record above: the D7c gate should again expect **0**
mismatch lanes on the pow2 image, and the 60–77 fps claim's byte-exactness
precondition no longer needs the un-rewritten-image scoping on this window.
(The stale `ref_shift32`/`byte_exact_32` LOGICAL-vs-arithmetic reference mismatch
in `shift_tight_nibble`'s own self-battery — visible as its 195/432
negative-operand "failures" — predates this fix and is a REFERENCE staleness,
not a model defect; the model is arithmetic-correct per the sweep above.)
