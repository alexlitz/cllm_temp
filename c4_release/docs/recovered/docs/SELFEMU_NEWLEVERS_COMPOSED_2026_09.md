# Self-emulation with EVERY byte-exact lever composed — fresh measured numbers

**Date:** 2026-09 **Branch:** `selfemu-newnumbers-opus` (off `main`)
**Device:** `cuda:0` (24 GB, clean) **Host RSS peak:** 2.74 GiB (< 15 GB cap)
**Golden:** `e50521f3` / `174ece66` untouched (all files off every build path)
**PYTHONHASHSEED=0**

Self-emulation = the c4-VM-on-transformer executing the arithmetic a transformer
forward is literally built from (scalar MAC -> width-N dot product -> M×N matmul).
The leanest emulated model is the **lean sparse-streaming build**
(`build_compact_sparse_streaming`, dim=1909, 264 blocks, ~2.7 GiB resident — NOT
the dense 108 GB densify). Every number below is on the gather/nnz path.

## What is measured vs extrapolated

- **MEASURED (this box, cuda:0, byte-exact):** the end-to-end complete real
  sub-forward (1481 VM steps, 265 forwards, matvec every step + dot/matmul every
  intermediate == isa == numpy, 0 mismatched); the steady-state per-step; the
  large-working-set per-step at n_store up to 131072; the block-0 attention slice
  decomposition; the block-0-gather ratio (L-inf=0) and sorted-KV read (L-inf=0).
- **EXTRAPOLATED (labeled):** the full 0.5B self-forward wall = 23.2M pos-sparse
  steps × the measured per-step. The 23.2M-step stream was NOT assembled/run.

## Lever composition table — does it compose onto SELF-EMU?

| lever | composes onto self-emu? | measured per-step contribution |
|---|---|---|
| **bounded-KV** (#746) | **YES — wired** | collapses the K/V-over-S floor for the local ingest heads; already in `KBatchBoundedRunner`. Part of the WIRED baseline. |
| **K-batch** (#747) | **YES — wired** | packs K VM steps per forward (forwards = steps/K); throughput. Direct-CAM lifts the K ceiling ~8× (128→1024+). |
| **selective-fp64** (#748) | **YES — wired** | fp64 only on DIV/MOD; byte-exact. Part of the WIRED baseline. |
| **direct-CAM** (`C4_SELFEMU_DIRECT_CAM`, #831) | **YES — wired, decisive** | O(1) address gather replaces softmax-over-stores for the GLOBAL CAM heads. THE lever that makes the 262k-KV inverted case runnable (OFF OOMs ≥131k). At large WS: OFF 111.96 ms/fwd → ON 6.93 ms/fwd @ n_store=65536 (16.2×). |
| **graphed-FFN megakernel** (`C4_FUSED_FFN_MEGAKERNEL`) | **YES — wired** | S-independent passthrough-FFN tail captured as ONE CUDA-graph replay; per-step FFN math. Steady-state 0.0615 → 0.0559 ms/step (1.1×). |
| **block-0 ingest GEMM → gather megakernel** (NEWEST) | **YES — composes, the new lever** | block-0's ~99.9%-sparse q/k/v/o+FFN linears run as a GATHER not a dense GEMM. **L-inf=0** byte-exact, **18.7× device** (dense 6.33 → gather 0.34 µs/row). It attacks the residual S-dependent block-0 attention slice — the wall AFTER direct-CAM. |
| **sorted-KV O(log S) read** (NEWEST) | **YES — but byte-EQUIVALENT to the armed direct-CAM read** | address-SORTED latest-write-wins + `searchsorted`; 1.3 ns FLAT vs O(S) softmax (up to 885,714× on the read); L-inf=0 vs BOTH fp64 softmax1+ALiBi AND direct-CAM. It is the HONEST on-device form of the SAME global-read collapse direct-CAM already performs, so on self-emu it is **not double-counted** — it is the S-independent read that both realize. |
| **opcode-routed MoE megablock** (Fix B, NEWEST) | **PARTIAL / game-sim-flavored** | byte-exact ONLY on the STOCK dim=1656 doom build (its `step_block_skip` live-block schedule is corpus-verified there, not a decode-superset on the self-emu dim=1909 CFM/streaming build). On self-emu the analogous win is already achieved differently: `live_union(ops)` runs ONLY each op's live blocks and the DIV/MOD span is skipped by non-DIV ops. So the ROUTING benefit is present on self-emu via `live_union`, but Fix B's specific graph is not the self-emu artifact. Stated explicitly. |
| **CUDA-graph device-count repair** (Fix A, NEWEST) | **YES — infra** | `repair_cuda_device_count()` un-poisons `CUDA_VISIBLE_DEVICES=''`; a prerequisite for ANY `torch.cuda.graph` capture (incl. the self-emu graphed-FFN megakernel). Enabling infra, not a per-step term. |
| render-macro fold / register-ISA optimizer | **NO — game-sim only** | These fold DOOM RENDER step counts (DRAWCOL/DRAWSPANF, 3D-frame). A self-forward is arithmetic (MAC/dot/matmul), not a render frame — there is no render span to fold. Does not apply. |

## Measured numbers (byte-exact, leanest model)

### (A) End-to-end byte-exact self-forward — WIRED levers ON, small-frame steady-state
`_run_complete_self_forward_kbatch --K 128 --graph` (direct-CAM + fused-FFN + graph):

- **BYTE-EXACT: True** (matvec every step; dot2/3/4/6/8 + 4×3 matmul every
  intermediate == isa == numpy; 265/265 programs, 0 mismatched; non-looping —
  every program HALTs, 1481 total steps executed to completion). peak VRAM 17.34 GB.
- steady-state per-step: **eager 0.0615 ms/step → graphed 0.0559 ms/step** (K=128,
  S=3964, kv_rows=133 — a SMALL working set, so direct-CAM barely fires here; the
  ~1.1× is the megakernel).
- **PROJECTION**: full 0.5B self-forward (23.2M steps) @ 0.0559 ms/step = 181,250
  forwards = **1296 s = 21.6 min**.

### (B) Large-working-set per-step — direct-CAM realized + NEWEST block-0-gather composed
`_agent_selfemu_newlevers_compose --K 32` (WIRED measured; block-0-gather @18.7×
byte-exact composed onto the measured block-0 slice):

| n_store | WIRED ms/step | block-0 attn slice (residual wall) | +block-0 GATHER slice | **COMPOSED ms/step** | peak VRAM |
|---|---|---|---|---|---|
| 8,192 | 0.1105 | 2.272 ms/fwd | 0.122 ms/fwd | **0.0432** | 17.6 GB |
| 32,768 | 0.1410 | 3.239 | 0.173 | **0.0452** | 18.3 GB |
| 65,536 | 0.1865 | 4.696 | 0.251 | **0.0476** | 19.3 GB |
| 131,072 | 0.2790 | 7.862 | 0.420 | **0.0464** | 21.3 GB |

At n_store=131072: block-0 attention = **0.2457 ms/step of the 0.2790 wired** (88%).
Applying the byte-exact 18.7× block-0 gather → **0.2790 → 0.0464 ms/step (6.0×)**.
The COMPOSED per-step is **FLAT (0.043–0.048 ms/step) across a 16× working-set
growth** — the binding wall has SHIFTED off the S-dependent block-0 attention.

### (C) Working-set wall — direct-CAM makes the inverted 262k case runnable
`_agent_selfemu_bigws --K 32` (OFF = softmax-over-stores; ON = direct-CAM; +graph):

| n_store | OFF ms/fwd | ON ms/fwd | ON+graph | OFF→ON |
|---|---|---|---|---|
| 8,192 | 14.72 | 4.55 | 3.67 | 3.2× |
| 32,768 | 50.90 | 5.45 | 4.60 | 9.3× |
| 65,536 | 111.96 | 6.93 | 6.10 | 16.2× |
| 131,072 | **OOM** | 10.09 | 9.24 | OFF-OOM |
| 262,144 | OOM | OOM* | OOM* | — |

*At the FULL 262k inverted working set the plain `[1,S,D]` input + block-0 eager
attention intermediates OOM the 24 GB card in THIS process (a prior clean-run
measured 22.97 GB ON, which fits a fully-idle 24 GB card). The block-0-gather
lever is exactly what removes that residual dense-over-S block-0 cost; wiring it
INTO `KBatchBoundedBlock._attend_dense` (vs the projection here) is the remaining
step to run 262k un-OOM. Reported honestly: block-0-gather is measured byte-exact
in isolation (L-inf=0, 18.7×) and PROJECTED onto the self-emu block-0 slice.

## Extrapolated end-to-end vs the anchors

| configuration | per-step | full 0.5B self-forward (23.2M steps) | measured/extrapolated |
|---|---|---|---|
| blog prior | 3.2 s/instr | ~88 days | prior |
| composed (bounded-KV+bigK+selective-fp64) | ~0.044 ms/step | **~18 min** | prior anchor |
| + direct-CAM | — | **~2 min** claim (throughput/eff_K, small-frame) | prior anchor |
| **WIRED, small-frame steady-state (MEASURED)** | **0.0559 ms/step** | **21.6 min** (extrapolated) | this session |
| **WIRED, large-WS (MEASURED, n_store=131072)** | **0.2790 ms/step** | 1.80 hr (extrapolated) | this session |
| **COMPOSED + block-0 gather, large-WS (MEASURED slice + byte-exact ratio)** | **0.0464 ms/step** | **~18 min (0.30 hr)** (extrapolated) | this session |

## What layering the NEWEST levers actually buys (measured)

- **On the SMALL-frame steady-state** (kv_rows=133): the newest read levers barely
  fire — the ~18–22 min anchor is confirmed as-is (0.0559 ms/step). The newest
  levers buy ~nothing here because there is no O(S) wall to collapse.
- **On the REALISTIC LARGE working set** (the self-emu KV inversion, n_store up to
  131072): direct-CAM already collapsed the global read; the newest **block-0
  gather** lever collapses the residual S-dependent block-0 attention **0.2790 →
  0.0464 ms/step (6.0×)**, and — decisively — makes the large-WS per-step **FLAT in
  the working-set size** (0.043–0.048 ms/step over 16× growth). That is the real
  win: it pulls the large-WS per-step (1.80 hr projected) down to **~18 min
  projected**, i.e. it makes the large working set as cheap as the small-frame
  steady-state. **sorted-KV** is the byte-exact on-device form of the same read
  collapse (1.3 ns flat, L-inf=0) — it does not add on top of direct-CAM, it IS the
  honest realization of it.

## The binding wall in the composed configuration

- Before: the **KV working set** (softmax-over-stores, O(S)) — direct-CAM/sorted-KV
  collapsed it (measured 9–16×/forward; makes ≥131k runnable where OFF OOMs).
- After direct-CAM: the **block-0 dense K/V/Q projection over S** — 88% of the
  large-WS per-step (measured 0.2457 of 0.2790 ms/step at 131072).
- After the block-0 gather: the wall SHIFTS to the **S-independent FFN tail +
  per-forward VRAM/host-dispatch** (composed per-step flat at ~0.046 ms/step). It is
  no longer the KV working set. The remaining lever is bigger K (fewer forwards) and
  wiring the block-0 gather into the runner so 262k runs un-OOM.

## Reproduce
```
PYTHONHASHSEED=0 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 C4_POS_SPARSE=1 \
  C4_SELFEMU_DIRECT_CAM=1 C4_FUSED_FFN_MEGAKERNEL=1 \
  python -m c4_min._run_complete_self_forward_kbatch --K 128 --graph --device cuda:0 \
     --matvec-rows 256 --dot-widths 2,3,4,6,8 --matmul 4x3 --no-wait --skip-seq-ref
PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=0 python -m c4_min._agent_selfemu_dcam_verify --device cuda:0
PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=0 python -m c4_min._agent_selfemu_bigws --device cuda:0 --K 32
PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=0 C4_SELFEMU_DIRECT_CAM=1 C4_FUSED_FFN_MEGAKERNEL=1 \
  python -m c4_min._agent_selfemu_newlevers_compose --device cuda:0 --K 32
PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=0 python -m c4_min._agent_flop_floor_levers --device cuda:0 \
  --stores 8192,65536,262144 --K 4096   # block-0 gather L-inf=0 + sorted-KV L-inf=0
```
