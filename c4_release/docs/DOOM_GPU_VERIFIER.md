# Doom on llmvm-fp64: a GPU (CUDA) verifier, and the pipeline draft slowdown

*[draft — AI-written, pending review]*

Branch `perf/doom-gpu-verifier` (worktree `~/c4_wt/doom-gpu-verifier`, off `minflop-canonical`
`903de11e`). Code: `c4_release/analysis/doom_realtime/` (new: `gpu/gpu_verify.cu`, `src/gpu.rs`,
`src/bin/doom_gpu.rs`, `src/bin/gpu_battery.rs`, `src/bin/gpu_soundness.rs`, `gates/tamper_gpu.py`,
`gates/gpu_queue_gate.py`). Results: `results/gpu/`. No stored weight of any package was changed.
Nothing was deployed.

**Conditions for every number.** The host is shared: 64 logical CPUs at **0% idle**, load average
**113–161** during these runs (it was 75–110 for DOOM_REALTIME_CANONICAL.md). Both RTX A5000s ran
another tenant's training job at **82–100% utilisation** for the whole session, with 0.2–13 GB free.
Each GPU result records a calibration taken in the same process: the achieved fp64 GFLOP/s of a
fixed kernel, the latency of a dependent random load, and nvidia-smi before and after. On this
shared GPU the calibration ranged from 34 to 176 GFLOP/s, and the verifier's rate moved with it.
Comparisons are therefore **interleaved series** (3 runs per configuration, alternating). "fps"
means verified frames per second: frames 1–11 of E1M1 over the wall time between frame 0 and
frame 11, counting a frame only after every step that produced it was accepted. Nothing below is
projected. The one target figure is labelled *derived*.

## 1. Answer

- **A sound GPU verifier exists and is bit-identical to the package on every gate.** Every
  accepted step is recomputed by the fp64 step: on CUDA lanes, or on the unchanged CPU verifier
  for the 0.2–0.7% of segments the GPU hands back. Gates: port battery 200,000/200,000 in all three
  evaluation orders, 0 bit differences from the Rust port, DIV/MOD 2,016,640/2,016,640; soundness
  counterexamples A–D rejected; 7/7 tampers rejected at the predicted check and prefix; title
  boot→HALT accepted, GPU memory == host memory; E1M1 12/12 frames == committed in every completed run.
- **On this shared GPU it does not beat the CPU verifier.** In-kernel rates were **45–260M
  accepted steps/s per run**, tracking the co-tenant: 45–49M at 36–49 GFLOP/s calibration,
  147–260M at 143–176. End to end, GPU-only gave **2.0–3.3 verified fps**. CPU-only `doom_rt`
  (16 threads) gave 5.8–7.2 fps in the same interleaved series.
- **Best end-to-end: 7.27 verified fps median (range 7.03–8.86).** That is the hybrid: the draft
  shapes each round for a verifier, CPU threads take long-segment rounds, the GPU takes the
  overflow, the draft is pinned, and the in-flight window is deep. CPU-only gave 6.07 (5.84–7.25)
  in the same series. In those runs the GPU verified only 0.8–30M of ~440M steps; the gain is
  mostly the deeper in-flight window.
- **Not realtime.** 20 fps needs ~382M accepted steps/s (*derived*: 19.1M steps per frame × 20).
  The best end-to-end accepted rate measured here was 127M steps/s.
- **Task (1), the in-pipeline draft slowdown, is CPU time-sharing.** The draft alone ran
  212–313M steps/s (median 245). Inside the pipeline it ran 108–180M steps/s while busy. The host
  has 0% idle, so the draft thread gets a fraction of a core. Measured fixes:
  - pin the draft to its own core and keep the verifiers off that core and its SMT sibling: draft
    rate +25% (median 172 vs 140M/s while busy);
  - a deeper in-flight window, 128 rounds instead of 34: 6.97 vs 6.11 fps median;
  - niced verifiers: the draft gets faster, but the verifiers starve against other users' jobs
    (3.3 fps).
  With those fixes the draft is busy ~79% of the wall time again, so it is again the bound.

## 2. What was built

| piece | file | trusted? | what it is |
|---|---|---|---|
| CUDA fp64 step | `gpu/gpu_verify.cu` (`step_conv`, `step_sel`, `step_all`) | yes | Port of `src/fp64.rs`, itself a line-for-line port of the package. nvcc `--fmad=false`, IEEE division, no FTZ. `step_conv` (default) is `step_sel` with the memory reads and the write hoisted out of the opcode switch (§3). |
| CUDA lane checks | `gpu/gpu_verify.cu` (`k_verify`) | yes | One CUDA thread per segment. It runs every step and checks C1, C4 and C6 per step. At the end it checks C3 memory, and it records the bytes of every PUTCHAR. |
| lane memory | `gpu/gpu_verify.cu` (`LaneMemG`, overlay kernels) | yes | Lane i reads base ⊕ D₀ ⊕ … ⊕ D_{i−1} (base is the GPU copy of memory before the batch; the D_j are the claimed deltas of earlier segments: a radix-sorted, hashed overlay), with its own writes and read cache on top in a per-lane table. After the batch the base gets the composed deltas, last writer wins. |
| host side | `src/gpu.rs` (`GpuVerifier`) | yes | Decides every verdict in order. C7 shape and C0 boot before launch; C2 seeds from the proposals; replays the lane's PUTCHAR bytes through the same `DoomIO` rules (`putchar_byte`, now shared with `dispatch`); C3 I/O; C5. Runs the **unchanged CPU `Verifier`** on every NEED_HOST segment (any other I/O op, an address outside the flat array, own-table overflow), against host memory that it keeps in order. |
| driver | `src/bin/doom_gpu.rs` | yes (orchestrator) | Draft thread + orchestrator (C2 across rounds, tampers, frame scan of verified stdout) + one GPU thread + optional CPU verifier threads (`--cpu-workers`), all in order. Kernel bench (`--bench-gpu`), draft profile (`--draft-only`). |
| draft changes | `src/draft.rs` | no | Optional profile; optional seam-string cache (reuses the previous segment's string when no I/O op ran); per-round shape chosen by the driver. |
| CPU driver knobs | `src/bin/doom_rt.rs` | n/a (scheduling) | `--pin-draft`, `--verifier-cpus`, `--nice-verifiers`, `--ext-cache` (task 1). |

**Soundness of a GPU batch.** This is the CPU pipeline's argument; the GPU path does not weaken it.
- A batch is whole rounds, one lane per segment. Lane i depends on the claims D_j (j < i) only
  through its reads.
- The host accepts segments strictly in order and stops at the first failure. Segment i is
  accepted only after every D_j (j < i) has been checked equal to what its own segment computed
  (C3). By induction, every accepted lane read the true serial memory.
- That is exactly what the CPU pipeline already does: the other verifier threads apply claimed
  deltas before they check later rounds.
- In the hybrid, rounds verified by CPU threads take their place in the GPU batch as lane-less
  "pseudo-lanes". Their claims enter the overlay and the host memory in order. Their verdicts come
  from the CPU verifier; the orchestrator accepts in order. Both paths are tamper-gated (§4).

**What is not the model** (unchanged from DOOM_REALTIME_CANONICAL.md):
- byte-coherent driver memory;
- driver-side I/O, ABI translation and signed-divide bridge;
- `step_sel`/`step_conv` evaluate the selected candidate only (gated equal to `step_all`;
  `--cells all` runs `step_all` on the GPU).

## 3. Exact rewrites in the CUDA step (all gated by the battery)

Every arithmetic operation of the cells is an fp64 operation in the package's order. Six things
differ from a literal transcription. All are equalities by IEEE-754 semantics, not approximations:

1. **Scaling by powers of two.** `x / 2^k` is computed as `x · 2^-k`. Both are the correctly
   rounded value of the same real number.
2. **`fmod` by a power of two.** `fmod(y, 2^k)` on integral 0 ≤ y < 2^53 (the operands it gets in
   the bitwise, MUL and reciprocal cells) is computed as y − 2^k·⌊y·2^-k⌋. There is no rounding
   anywhere in that formula.
   - The tie branch of round-half-even tests fmod(f, 2) == 0 as f − 2⌊f/2⌋ == 0. That holds for
     every double, including ±0, inf and NaN.
   - CUDA's `fmod(double)` is a software loop. Because 1.75% of E1M1 steps are bitwise ops (64
     `fmod`s each), ~43% of 32-lane warp-iterations contained one, and the warp waited on it.
3. **Bit-level predicates.** Integrality and range tests (`is_u32`, the integral fast path of
   round-half-even) and the u32 value of a u32-valued double are read from the bit pattern with
   integer ops. They give the same truth values and values for every double.
   - C1's `pc == (double)s` is evaluated as "pc is u32-valued and equals s". C1 only decides when
     C4 and C6 hold, and then all four registers are u32-valued.
4. **`silu(0)` and `silu(10^6)`.** These are evaluated once on the device at init with the same
   expression, not once per bitwise op.
5. **`step_conv`.** Reads before the opcode switch, the write after it. All reads precede the
   write in every opcode, so the addresses, values and order are unchanged. A warp with mixed
   opcodes then issues one converged read chain instead of one per opcode.
6. **Out-of-line paths.** Cold paths (`rhe` tie, `pow`, `fpm32` slow path, shift cells, overlay
   lookup) are out of line. Before this, the kernel was ~48K SASS instructions and thrashed the
   instruction cache.

`log`/`exp` in the log-sink reciprocal are CUDA's libm, not glibc's. The DIV/MOD argument of
WEB_CANONICAL_DEMO.md applies: ±1 ulp in the reciprocal is absorbed by the package's integer ±1
correction. **This is an argument, not a proof.** On the 2,016,640-case DIV/MOD battery, GPU q and r
are bit-identical to the Rust port and equal to exact division.

## 4. Gates (all PASS)

| gate | what | result | file |
|---|---|---|---|
| CUDA port battery | `step_all`, `step_sel`, `step_conv` on the GPU vs the package's `CleverVM.step` (`Fp64WholeFullISAVM`), 200,000 random single-step cases regenerated by `web_canonical/gates/port_battery.py` this session; plus bit-for-bit vs the Rust port | **0 / 0 / 0 mismatches vs package, 0 / 0 / 0 bit differences vs Rust**; DIV/MOD 2,016,640 cases: 0 vs exact, 0 bit differences | `results/gpu/gate_port_battery_cuda.json` |
| soundness counterexamples (soundness_node.mjs, native, GPU path) | A round-shape replay, B unchecked delta bytes, C fromhex (PUTCHAR on a GPU lane + host replay), D short segment | **PASS**: A, B → `C7_shape`; C → `C4_io_error` at prefix 2 (valid line accepted 4/4); D → `C3_seam_mem` | `results/gpu/soundness_gpu.json` |
| tampers, GPU only | the 7 of `tamper_native.py` (boot, reg×2, mem, memnew, out, inbyte) + 2 honest 3M windows | **7/7 rejected by the predicted check at a prefix ≤ the predicted bound; honest accepted in full** | `results/gpu/tamper_gpu.json` |
| tampers, GPU + 2 CPU threads | same; tampered rounds landed on either verifier (final code: CPU rounds are drafted with 8,192-step segments, so a C3 rejection lands at the end of that segment; the gate bounds C3 by the longest segment) | **7/7 + 2/2** | `results/gpu/tamper_hybrid_cpu2.json` |
| title boot→HALT | GPU path | **97,552,051 steps accepted, HALT verified, stdout `f2a03561…`, line `2e883404…`; GPU base == host memory (0 of 269,484,040 bytes differ)**; 688 of 95,266 segments on the CPU fallback | `results/gpu/title_final.json`, `title_first_k1024.json` |
| E1M1 | every E1M1 run in this doc (GPU only, hybrid, CPU) | **12/12 frames == committed c4vm32, stdout `8186dc3c…`** in every completed run (40+). One hybrid run aborted at start (`gv_init` failed after the co-tenant took the free memory); init now retries. | `results/gpu/*series*/` |
| queue copy | `gates/gpu_queue_gate.py` as TEST job `doom-gpu-verifier-gates` (`"gpu": true`): rebuilds in its own target dir, regenerates the battery, runs all of the above | submitted, pending at the time of writing; see `~/c4_runs/proof_queue/done/doom-gpu-verifier-gates.json`. A local run of the same script (before two gate-script fixes) passed battery, soundness, title and E1M1. It failed two parts, both gate bugs: (1) the hybrid C3 bound used K 1024 while CPU rounds now have 8,192-step segments, so it is now bounded by the longest segment; (2) one GPU-only case ended with no verdict because the co-tenant took the GPU memory between the free-memory wait and `gv_init`, so the gate now records `gpuError` and reports INCONCLUSIVE. After the fixes both tamper sets pass locally. | `results/gpu/queue_gate_last.json` |

The battery is a sampled BATTERY, not a proof. Nothing here is an exhaustive or Z3/Lean proof.

## 5. Rates (measured; shared GPU and CPU)

### 5.1 The GPU verifier alone (`doom_gpu --bench-gpu`)

The first 50–100M E1M1 steps are pre-drafted, then verified in 16.7M-step batches one at a time.
Each segment is 1,024 steps, so a batch is 16,384 lanes. "Kernel" is CUDA event time per batch.

| calibration (fp64 GFLOP/s of the fixed kernel, same process) | in-kernel accepted steps/s | per-batch ms | file |
|---|---|---|---|
| 143–176 | 134–260M (best single batch 45 ms = 370M/s) | 45–197 | occupancy matrix runs (§ commit `2759d253`) |
| 36–49 | 45–49M | 177–656 | `results/gpu/bench_kernel_r{1,2,3}.json` |

Before the fixes of §3, the same bench gave 30–60M steps/s at any lane count. The diagnosis:
- `clock64()` per opcode: a bitwise op cost 0.6–1.8M cycles per warp-step;
- the kernel compiled to ~97K SASS lines;
- the lane-memory struct spilled to local memory.

Overlay lookups are 0.11 per step and own-table probes 0.73 per step (counters build), so memory
traffic is not the bound. With the co-tenant present, the dependent-load latency measured 0.5–5.7
µs (calibration `chaseNs`) and the measured rate followed it.

**fp64 on GA102 is 1/64 rate.** It is not what bounds this kernel in our time share: per-opcode
cycles for LEA/IMM/JMP, which do almost no fp64 arithmetic, are within 2× of PSH/ADD (11–17K vs 20–21K cycles per warp-step, `clock64()`). So the
fp32 machine's limb cells (the brief's fallback) were **not built**. They would change the fp64
op rate, but not the latency and time-slice share that dominate here.

### 5.2 E1M1 end to end, 12 frames from boot, every frame hash checked

Interleaved series, 3 runs each, load 140–160 (`results/gpu/final_series/`):

| configuration | verified fps, median (range) | accepted steps/s | GPU-verified steps | draft busy / wall |
|---|---|---|---|---|
| CPU only, `doom_rt` 16 threads (canonical config) | 6.07 (5.84–7.25) | 63–85M | — | 0.56–0.79 |
| CPU only, draft pinned (core 63; verifiers 0–30, 32–62) | 6.15 (5.70–6.22) | 31–91M | — | 0.20–0.68 |
| CPU only, draft pinned, verifiers off its CCD | 5.87 (5.76–6.06) | 73–94M | — | 0.58–0.74 |
| **GPU only** (`doom_gpu`, K 1024) | **2.07 (2.04–2.20)** | 33–38M | all | 0.41–0.43 |
| GPU + 16 CPU threads, draft-shaped rounds, queue 1, pinned | 3.67 (0.52–3.87) | 10–68M | 77–112M | 0.16–0.67 |
| **GPU + 16 CPU threads, draft-shaped rounds, queue 2, pinned** | **7.27 (7.03–8.86)** | 92–127M | 0.8–30M | 0.76–0.77 |

Earlier series in the same session, same checks:
- GPU only: 2.19 / 2.41 / 2.37, and 3.26 in a single run (`e1m1_gpu_only_k1024_run2.json`);
- the first hybrid (fixed K 1024 for both verifiers): 2.6–4.9;
- K 1024 rounds cost the CPU verifier ~30%: 4.6–5.2 fps vs 6.2–7.7 at K 8192 (interleaved), hence
  the draft-shaped rounds.

### 5.3 Task (1): the draft inside the pipeline

Interleaved, 3 runs each, `doom_rt` 16 threads, load 134–142 (`results/gpu/draft_series/`):

| configuration | verified fps, median | draft steps/s **while busy** |
|---|---|---|
| draft alone (`doom_gpu --draft-only`, K 8192) | — | 212–313M (median 245) |
| pipeline, baseline | 6.58 | 118–142M |
| draft pinned + verifiers off its core | **7.27** | **160–180M** |
| niced verifiers (+10) | 3.35 | 146–164M (verifiers starve) |
| seam-string cache | 5.62 | 108–142M (within noise) |
| 8 / 24 verifier threads | 4.58 / 6.37 | 120–155M / 108–120M |

Second series, in-flight window, pinned (`results/gpu/inflight_series/`): 34 rounds 6.11 fps
(one run 1.20), **128 rounds 6.97 fps (6.45–7.91)**.

Profile of the draft alone, at K 1024:
- 0.49 s of seam-state strings per 434M steps; the cache halves that;
- 0.1 s of delta value collection;
- the rest is the AOT code.

At K 8192 those costs are small, so the in-pipeline slowdown is time-sharing on a host with no
idle CPU, not bookkeeping. Pinning removes our own verifiers from the draft's core. It cannot
remove the other users' threads.

## 6. What remains, and why

1. **Realtime (20 fps) is not reached.** It needs ~382M accepted steps/s (*derived*). Measured
   maxima: end to end 127M accepted steps/s (one hybrid run); the draft alone ≤ 313M; the GPU
   kernel ≤ 260M per run under co-tenancy. The draft alone is below the target in every run but
   one, so a faster draft is still needed. That is unchanged from DOOM_REALTIME_CANONICAL.md.
2. **The GPU rate is the co-tenant's to give.** An uncontended A5000 was never available. The
   GPU's contribution here is therefore unmeasured on an idle device, and nothing is projected for
   it.
3. **fp32 limb-cell verifier: not built** (§5.1 explains why it would not help in this regime).
4. **The hybrid scheduler is simple.** CPU threads get long-segment rounds while they have room;
   the GPU gets short-segment rounds otherwise. When the draft is the bound, the GPU stays idle.
5. **Assumptions, as before.** Byte-coherent shim, driver I/O, opened files not modified.
   The GPU path's NEED_HOST fallback runs the CPU verifier code unchanged.

## 7. Proposed FEATURE_MATRIX / STATUS_MAP text (not applied)

**FEATURE_MATRIX, "Doom frame throughput", llmvm-fp64 cell, append:**

> 2026-11-25, GPU verifier (`perf/doom-gpu-verifier`): the fp64 step and the C1/C3/C4/C6 lane
> checks on CUDA (one lane per segment, claimed-delta overlay, verdicts decided in order on the
> host; non-PUTCHAR I/O on the unchanged CPU verifier). Bit-identical to the package on 200,000
> random steps in all three evaluation orders, DIV/MOD 2,016,640 cases. Soundness counterexamples
> A–D and 7/7 tampers rejected; title boot→HALT accepted; E1M1 12/12 frames == committed. On RTX
> A5000s shared with a training job at 82–100% utilisation: 45–260M accepted steps/s in-kernel
> (tracks the co-tenant), 2.0–3.3 verified fps GPU-only. Best end to end **7.27 verified fps
> median (7.03–8.86)**: GPU + 16 CPU threads, draft-shaped rounds, pinned draft; CPU-only 6.07 in
> the same series. Not realtime; the draft (108–180M steps/s in the pipeline vs 245M alone) is the
> bound. `docs/DOOM_GPU_VERIFIER.md`.

**STATUS_MAP, line "Doom realtime on llmvm-fp64: not reached", append:**
> A CUDA verifier (bit-identical, tamper- and counterexample-gated) runs, but on the shared A5000s
> it gave 2.0–3.3 fps alone. GPU + CPU threads gave 7.27 fps median. The in-pipeline draft
> slowdown is CPU time-sharing on a 0%-idle host; pinning the draft gave +25% draft rate and a
> deeper in-flight window +14% fps.

## 8. Rerun

```
cd c4_release/analysis/doom_realtime
./build_native.sh && ./gpu/build_gpu.sh            # /tmp/doom_gpu_target/{release/*,libgpu_verify.so}
python3 ../web_canonical/gates/port_battery.py 200000            # from web_canonical/
/tmp/doom_gpu_target/release/gpu_battery ../web_canonical/results/port_battery out.json
/tmp/doom_gpu_target/release/gpu_soundness /tmp/doom_gpu_target/libgpu_verify.so out.json
python3 gates/tamper_gpu.py gpu; python3 gates/tamper_gpu.py hybrid_cpu2 --cpu-workers 2
/tmp/doom_gpu_target/release/doom_gpu --mode title --cross-check-base --json t.json
/tmp/doom_gpu_target/release/doom_gpu --mode e1m1 --frames 12 --aot /tmp/aot_e1m1/libaot_e1m1.so \
    --K 1024 --S 256 --cpu-workers 16 --cpu-queue 2 --pin-draft 63 --verifier-cpus 0-30,32-62 --json e.json
/tmp/doom_gpu_target/release/doom_gpu --mode e1m1 --aot ... --bench-gpu --steps 100000000   # kernel alone
gates/final_series.sh; gates/draft_series.sh                     # the interleaved series of §5
python3 gates/gpu_queue_gate.py                                  # everything, as the queue runs it
```

## 9. Commits

On `perf/doom-gpu-verifier`:
- `b665cba1`: CUDA lanes + host side, first battery and title;
- `2759d253`: converged step, constant context, exact predicates, fmod_p2;
- `081a6f01`: hybrid, soundness and tamper gates, first series;
- `323a455f`: draft-shaped hybrid, flush fix, scheduling knobs, queue gate, series;
- `e7277ae8`: this doc;
- `2fb6ca95`: gate fixes (hybrid C3 bound, gpuError reported as INCONCLUSIVE), tamper reruns.
