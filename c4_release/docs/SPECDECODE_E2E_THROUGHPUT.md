# End-to-end speculative (draft→verify) throughput — the SHIPPED canonical machines (2026-11-20)

**Question (user):** "the throughput with the speculator should be faster than 40 steps/s" —
is it, and where?

**Answer (measured):** yes — on the shipped fp64 machine, checkpoint spec-decode
(Python draft + B batched verify lanes + per-step byte-exact acceptance) reaches
**13,777 accepted VM-steps/s at B=256** (CPU, 1 thread) vs the serial no-speculator
baseline of **489–521 steps/s** — a **~27× speedup, zero divergences**. The answer to
">40 steps/s" is ~340× over the threshold on the canonical machine, without changing
the machine. An earlier caveat ("CPU batching does not scale", 496→81/s at B=1→256)
applied to *lock-step batching of independent VMs*, not to lane-parallel verification
of one draft's segments — the two regimes differ, and both measurements stand.

## The scheme (checkpoint spec-decode)

A pure-Python draft (the `tests/test_selfemu.py` interpreter semantics, LEA word-scaled,
gated final-AX == the package reference on every program before use) runs ahead
recording per-step `(pc, AX, SP, BP)` plus a checkpoint every K steps (registers +
memory ∪ stack, since the machine's stack IS its CAM memory). B lanes of the SHIPPED
`Fp64WholeFullISAVM` are seeded per-lane from B consecutive checkpoints (registers by
lane index; memory by swapping the per-lane CAM dict and flagging the sorted index
dirty) and each runs K steps. **Every lane's (pc, AX, SP, BP) is compared to the draft
at every step** — byte-exactness is the acceptance gate (any mismatch = divergence,
counted, re-verified serially in a real deployment). Accepted = verified steps.

Harness: `analysis/specdecode/e2e_specdecode.py` (this branch). Workload: 4 long
compute-only programs (loop-sum 20K ≈ 480K steps; triple-nested ≈ 300K; memory-shuffle;
mulmod-chain ≈ 800K) + the 88-program corpus sample — every program gated vs
`reference_run_c` before entering the battery.

## Measured results (fp64 shipped machine, CPU 1 thread)

| B | K | accepted steps | divergences | accepted-steps/s | wall split (draft/seed/verify) |
|---|---|---|---|---|---|
| serial (B=1, no speculator) | — | 1,794,966 | 0 | **489–521** | — |
| 8 | 1,000 | 26,325 | 0 | 1,835 | 1.5 / 0.0 / 12.8 s |
| 8 | 4,000 | 98,325 | 0 | 2,586 | 1.9 / 0.0 / 36.1 s |
| 32 | 1,000 | 98,325 | 0 | 4,883 | 1.7 / 0.0 / 18.4 s |
| 32 | 4,000 | 340,944 | 0 | **9,104** | 1.3 / 0.0 / 36.1 s |
| 256 | 1,000 | 596,944 | 0 | **13,777** | 1.1 / 0.0 / 42.2 s |
| 2048 | 1,000 | **1,794,966 (the whole battery)** | 0 | 4,240 | 1.3 / 0.0 / 422.0 s |

## Wall attribution

- **Verify dominates** (36–42 s of ~37–43 s per config): the machine's per-step tensor
  work × K steps per round. Draft is ~1–2 s total (Python at ~2M steps/s); seeding is
  <0.1 s (dict swaps). The acceptance comparison rides the per-step register readback.
- **Scaling and saturation**: throughput grows with B·K up to **B=256 (the measured
  saturation point: 13,777/s)**, then FALLS at B=2048 (4,240/s) — past 256 lanes the
  per-step tensor cost overtakes lane parallelism on 1 CPU thread. The B=2048 run
  verified the ENTIRE battery (1,794,966 steps) with 0 divergences.
- **GPU is WORSE as-is** (B=32: 1,536/s; B=256: 2,373/s on GPU 1): the acceptance
  loop's per-step `.tolist()` readback forces a device sync every step, which dominates
  at small tensor sizes. Deferred/batched state readback (compare after the round, or
  stage comparisons on-device) is the identified fix — not built here; recorded as the
  binding GPU limitation.

## Follow-up measurements (2026-11-20, same session)

- **GPU with deferred readback** (states accumulated on-device, ONE sync per segment —
  ): B=32/K=1000 = 1,883 accepted-steps/s; B=256/K=1000 = 2,539 —
  statistically the same as sync-per-step (1,536/2,373). **Readback was NOT the GPU
  penalty**: the shipped machine's per-step cost is Python-dispatch + small-kernel
  launch overhead (~0.9 ms/step at B=256 regardless of transfers). The GPU fix would
  be a fused/batched step or CUDA-graph capture — identified, not built.
- **K sweep at peak B**: K=4000 → 9,881 accepted-steps/s (1,588,943 steps, 0
  divergences) vs K=1000's 13,777 — at B=256 the shorter checkpoint interval wins;
  K amortization helps only at small B (B=8: 1,835→2,586; B=32: 4,883→9,104).
- **Compact-cell verifier: blocked, concretely.** The compact cell (CleverDoomVM,
  commit 6b6be7ca) speaks the c4vm32 8-slot ABI and ran on doom.c4img + its 300K-step
  trace — neither asset is in the tree today (only the nameeq 4-slot bytecode the
  SHIPPED machines already verified at 500K steps). Adapting the corpus battery to it
  needs a compiler-ABI→c4vm32 translation (the reverse of doom_minparam/translate.py).
  The 0.101–0.123 µs/step figure therefore remains the DISPATCH MICROBENCH on random
  operands, not a full-step e2e — unchanged from the audit's caveat.

**Ceiling attribution (final):** the shipped-machine tier is verify-bound at ~13.8K
accepted-steps/s (CPU B=256/K=1000, ~27×); the next tier requires either the
compact-cell ABI bridge or a fused step kernel — both scoped above.

## Honest scope

- Verified per-step state = (pc, AX, SP, BP) — the same criterion as the Doom runs.
  Memory state is seeded per lane; end-of-segment memory equality is implied by the
  per-step register equality plus deterministic transitions, not separately diffed.
- The battery is compute-only (no mid-program syscalls): the compiler-ABI syscall shim
  services lane 0 only, so segments containing stdio cannot be lane-verified with this
  harness — a harness limitation, stated.
- A Doom-trace slice was not run (the translated-stream draft adapter is the remaining
  work); the corpus + long-program battery is the measured evidence.
- fp32 shipped machine: not run in this harness (43 steps/s class serial; the same
  scheme applies with the limb-split seeding).

## Sources
- `analysis/specdecode/e2e_specdecode.py` + `results_e2e.json`, `results_b2048.json`
- Serial baseline: 1,794,966 steps, 3,667.5 s, measured 2026-11-20 (this branch).
- Earlier one-round measurements (same harness, pre-steady-state loop): B=32/K=2000
  66,336 accepted / 4,496 accepted-steps/s / 0 divergences.

## Tier-2 (2026-11-21, `analysis/specdecode/graph_verify.py`, branch perf/specdecode-tier2)

**Sync-free verify core** — the machine's datapath unchanged (`_step_candidates` +
one-hot commit), driven with static in-place register buffers, a DEVICE-RESIDENT
bounded write-log memory ((K,B) addr/val/act rows + device write-counter; read =
one batched compare + flipped argmax; seeded per-segment base table), on-device
state accumulation, ONE readback per segment, vectorized acceptance compare:

| device | B | K | accepted-steps/s | divergences |
|---|---|---|---|---|
| cpu | 256 | 1000 | 7,703–7,767 | 0 |
| cuda:0 | 256 | 1000 | 30,348–32,854 | 0 |
| cuda:0 | 512 | 500 | **64,816** | 0 |
| cuda:0 | 1024 | 500 | **123,050** | 0 |
| cuda:0 | 2048 | 500 | **170,396** | 0 (5,000,000 steps verified in 29 s) |
| cuda:0 | 4096 | 250 | **196,329** | 0 (5,000,000 steps verified in 25 s) |

**196,329 accepted-steps/s = 14.2× the stock-CPU tier (13,777), ~400× the serial
baseline** — the stock harness's B=2048 FELL to 4,240/s; the sync-free core rises
monotonically. The new binding wall is the harness Python (per-round per-lane
seeding + the draft), not the tensor work.

**CUDA-graph capture:** was blocked per-family here; fixed in the 2026-11-23 section
below (shift: `torch.tensor(2.0, device=cuda)`; divmod: the module-level CPU
`_POW16.to(device)` ladder inside the log-sink reciprocal — both H2D copies).

**Compact-cell tier:** superseded by the 2026-11-23 section below (built and measured;
the bridge spec written here had the unit conversion backwards).

## Tier-2 follow-up (2026-11-23): graph capture, fp32, the full corpus, the compact cell

Code: `analysis/specdecode/tier2_core.py` (core + fp64 adapter), `tier2_fp32.py` (fp32
adapter), `run_tier2.py` (selftest / bench / corpus / corpus_stock),
`bridge_c4vm32.py` + `run_bridge.py` (bridge + compact cell), `make_tier2_report.py`
(the tables below are generated from the result JSONs, not hand-copied). Branch
`perf/specdecode-tier2`.

**Conditions for every number here:** one shared workstation. GPU 1 was in use by other
jobs throughout (the per-row column records GPU-1 utilisation and memory at launch and
the number of compute processes across both GPUs, this one included; an earlier attempt OOM'd outright with 23.7 GB of the 24.5 GB held by
other jobs), and the CPU load average was 100-200 on 64 cores. Treat the rates as
lower bounds for this hardware, not as tuned figures.

### CUDA-graph capture (checklist B5) — works

The two blockers were both host-to-device copies made on every call, which are illegal
inside stream capture:

* shift family: `torch.pow(torch.tensor(2.0, device=cuda), n)`;
* log-sink DIV/MOD: the module-level CPU ladder `_POW16.to(b.device)` inside
  `reciprocal_logsink_batched` (this was the op left unpinned on 2026-11-21).

`tier2_core.make_fp64` subclasses the shipped `Fp64WholeFullISAVM` and overrides only
those two families with copies whose constants are created once at construction; the
package under `hf_release/` is untouched. The copies are **bit-identical** to the shipped
methods on 200,169 operand pairs per op (random 32-bit, a 13x13 edge grid, divisors
0..4095, shift counts 0..69) — `run_tier2.py selftest`. One machine step is captured and
replayed K times (not the loop: the earlier multi-step-graph result ran 3.3x slower).

| machine | device | pass | mode | B | K | accepted | div | verify acc/s | e2e acc/s | ms/step | GPU-1 contention at launch |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | cuda:0 | 1 | eager | 4096 | 100 | 409,600 | 0 | 34,102 | 31,994 | 115.05 | 100% util, 10260 MiB used, 6 procs |
| fp32 | cuda:0 | 1 | graph | 4096 | 100 | 409,600 | 0 | 79,878 | 67,555 | 50.32 | 100% util, 14559 MiB used, 8 procs |
| fp32 | cuda:0 | 1 | eager | 16384 | 100 | 1,638,400 | 0 | 126,455 | 101,631 | 120.00 | 100% util, 10326 MiB used, 6 procs |
| fp32 | cuda:0 | 1 | graph | 16384 | 100 | 1,638,400 | 0 | 275,297 | 169,033 | 42.98 | 100% util, 14631 MiB used, 8 procs |
| fp32 | cuda:0 | 2 | eager | 16384 | 100 | 1,638,400 | 0 | 52,289 | 44,263 | 297.85 | 64% util, 5964 MiB used, 7 procs |
| fp32 | cuda:0 | 2 | graph | 16384 | 100 | 1,638,400 | 0 | 660,281 | 252,128 | 22.22 | 33% util, 6092 MiB used, 7 procs |
| fp64 | cuda:0 | 1 | eager | 4096 | 250 | 2,048,000 | 0 | 500,911 | 243,802 | 7.07 | 97% util, 9226 MiB used, 6 procs |
| fp64 | cuda:0 | 1 | graph | 4096 | 250 | 2,048,000 | 0 | 958,741 | 278,062 | 4.04 | 98% util, 13135 MiB used, 8 procs |
| fp64 | cuda:0 | 2 | eager | 4096 | 250 | 2,048,000 | 0 | 223,525 | 140,155 | 17.49 | 28% util, 5932 MiB used, 7 procs |
| fp64 | cuda:0 | 2 | graph | 4096 | 250 | 2,048,000 | 0 | 1,440,677 | 288,281 | 2.00 | 68% util, 5990 MiB used, 7 procs |
| fp64 | cuda:0 | 1 | eager | 16384 | 250 | 7,200,026 | 0 | 1,182,407 | 338,861 | 8.97 | 100% util, 9384 MiB used, 6 procs |
| fp64 | cuda:0 | 1 | graph | 16384 | 250 | 7,200,026 | 0 | 1,154,203 | 292,425 | 9.31 | 100% util, 13399 MiB used, 8 procs |
| fp64 | cuda:0 | 2 | eager | 16384 | 250 | 7,200,026 | 0 | 476,219 | 210,037 | 14.96 | 44% util, 6088 MiB used, 7 procs |
| fp64 | cuda:0 | 2 | graph | 16384 | 250 | 7,200,026 | 0 | 1,245,820 | 279,532 | 4.62 | 75% util, 6202 MiB used, 7 procs |
| fp64 | cuda:0 | 1 | graph | 32768 | 50 | 3,276,800 | 0 | 1,213,692 | 312,003 | 12.54 | 100% util, 13043 MiB used, 9 procs |
| fp64 | cuda:0 | 1 | eager | 65536 | 100 | 6,553,600 | 0 | 1,328,191 | 345,635 | 26.00 | 99% util, 10582 MiB used, 6 procs |
| fp64 | cuda:0 | 1 | graph | 65536 | 100 | 6,553,600 | 0 | 1,066,717 | 320,007 | 28.37 | 100% util, 14761 MiB used, 8 procs |
| fp64 | cuda:0 | 2 | eager | 65536 | 100 | 6,553,600 | 0 | 1,100,249 | 256,342 | 25.03 | 49% util, 6220 MiB used, 7 procs |
| fp64 | cuda:0 | 2 | graph | 65536 | 100 | 6,553,600 | 0 | 438,414 | 158,136 | 15.60 | 34% util, 6498 MiB used, 7 procs |

How to read it (pass 1 = GPU 1 at 97-100% utilisation from other jobs; pass 2 = GPU 1
at 28-75% utilisation at launch, CPU load average ~200):

* **Graph replay removes the host from the step, so its gain depends on which resource
  is contended.** fp64 at B=4096/K=250: 4.04 vs 7.07 ms/step in pass 1 (1.75x), 2.00 vs
  17.49 ms/step in pass 2 (8.7x) — eager is Python-dispatch-bound and degrades with CPU
  load; replay does not. At B=16384: no gain in pass 1 (9.31 vs 8.97), 3.2x in pass 2
  (4.62 vs 14.96). fp32: 2.3-2.8x in pass 1 (43-50 vs 115-120 ms/step), 13.4x in pass 2
  (22.2 vs 297.8) — the half-limb step launches roughly ten times as many small kernels.
* **Against the 196,329 eager figure of 2026-11-21:** that run seeded lanes in a Python
  loop. With vectorised seeding the same eager configuration measures 224-501K verify;
  graph replay measures 0.96-1.44M at B=4096.
* **Ceilings measured:** verify-only peaks at 1.44M accepted-steps/s on fp64 (graph,
  B=4096, pass 2) and 660K on fp32 (graph, B=16384, pass 2). Past B=16384 the host-side
  seeding (numpy packing + upload) costs as much as the GPU run and is itself CPU-load
  sensitive (B=65536 pass 2: 13.3 s seeding for a 1.6 s run).
* **End-to-end is draft-bound:** 140-346K accepted-steps/s across all fp64 rows. The
  pure-Python draft produces roughly 0.35-0.55M steps/s including checkpoint copies.
  The next lever is a native checkpoint-emitting draft, not a faster verifier.
* 0 divergences in every row.

### fp32 on the tier-2 core (checklist C3)

`tier2_fp32.Fp32Adapter` drives the shipped `Fp32LimbFullISAVM._candidates` unchanged,
with static half-register buffers and a device write-log keyed on the exact int64
address with fp32 half value tables (no fp64 tensor on the datapath). It needed no
capture fixes. Peak measured: 660K verify / 252K end-to-end accepted-steps/s (graph,
B=16384, K=100, pass 2; 275K / 169K in pass 1), against the stock runtime's 43
steps/s serial.

### The full 1,096 corpus (checklist B3; doubles as the per-step state trace)

All 1,096 programs of `tests/test_suite_1000.py::generate_test_programs` are compiled,
relocated into ONE code image (24,222 instructions; branch/call immediates rebased),
drafted, cut into K=64 segments (2,075 segments, 84,908 steps) and verified as lanes.

| corpus run (1,096 programs) | programs accepted | steps exact | div | verify acc/s | notes |
|---|---|---|---|---|---|
| fp32_cpu | 1096/1096 | 84,908/84,908 | 0 | 6,060 | - |
| fp32_cpu_memcheck | 1096/1096 | 84,908/84,908 | 0 | 2,141 | memcheck 2075 segs / 48,223 cells / 0 bad |
| fp32_gpu_eager | 1096/1096 | 84,908/84,908 | 0 | 8,727 | 74% util, 8982 MiB used, 4 procs |
| fp32_gpu_graph | 1096/1096 | 84,908/84,908 | 0 | 22,720 | 100% util, 14563 MiB used, 9 procs |
| fp64_cpu | 1096/1096 | 84,908/84,908 | 0 | 53,421 | - |
| fp64_cpu_memcheck | 1096/1096 | 84,908/84,908 | 0 | 25,053 | memcheck 2075 segs / 48,223 cells / 0 bad |
| fp64_gpu_eager | 1096/1096 | 84,908/84,908 | 0 | 96,104 | 91% util, 8980 MiB used, 4 procs |
| fp64_gpu_graph | 1096/1096 | 84,908/84,908 | 0 | 199,922 | 100% util, 14497 MiB used, 9 procs |
| fp64_stock (STOCK step(), own CAM, B=1) | 1096/1096 | 84,908/84,908 | 0 | 457 steps/s | serial |
| fp32_stock (8 parallel slices; STOCK step(), own CAM, B=1) | 1096/1096 | 84,908/84,908 | 0 | 69 steps/s aggregate | per-slice 12-13 steps/s |

* **Per-step criterion:** (pc, AX, SP, BP) of every step of every program equals the
  draft; PC is in image coordinates.
* **Memory criterion (memcheck rows):** after each segment, the lane's memory (seeded
  base + its write-log) equals the draft's memory at the next checkpoint or at program
  end — 2,075 segments, 48,223 cells, 0 mismatches, for both machines.
* **The draft is not self-certifying:** its exit value equals the corpus's expected value
  on 1096/1096, and the `*_stock` rows run the SHIPPED `step()` with the shipped CAM
  memory at B=1 from boot (no reseeding) against the same draft: 84,908/84,908 steps on
  fp64 and on fp32. That is the per-step register trace of the shipped runtimes over
  the whole corpus.
* **Negative controls** (`results_tier2_negative_controls.json`): flipping one AX bit in
  one expected state, one bit in one expected memory cell, or one seeded register each
  produces exactly the corresponding failure.
* The tier-2 rows use the tier-2 device memory, not the shipped CAM classes; the stock
  rows cover those.
* Corpus end-to-end rates include compiling the 1,096 programs, so they understate the
  verifier; the verify column is the comparable one.

### The compiler-ABI -> c4vm32 bridge and the compact cell (checklist B4)

**The written spec was wrong in one respect and is corrected here.** It said LEA/ENT/ADJ
immediates halve and odd frames need slot splitting. The two dialects are in fact
slot-isomorphic — one value per stack slot in both, 4 bytes wide in the compiler ABI and
8 in c4vm32, with the same frame layout in slot units — so the instruction stream maps
1:1: LEA/ENT/ADJ take `8*k` for a slot offset `k`, and nothing else changes (the cell
multiplies branch targets by its stride itself). No slot splitting exists.

What cannot be identical is any value that IS a stack address or a code address: a stack
address `a` corresponds to `TOP_cell - 2*(TOP_src - a)` and a code address `i` to `8*i`.
Strict AX-identity at every step is therefore not achievable by any 1:1 bridge (LEA
results differ by construction); the gate is state equality through that isomorphism,
with a shadow tag in the draft marking which values are addresses. AX is required to be
identical on every step where it is not a stack address.

Bridge gate (from boot, no reseeding): 1096/1096 programs, 84,908/84,908 steps state-exact; AX plain-identical on 68,802 steps, stack-address-isomorphic on 16,106; diverged-first-op histogram {}.
Cell as verifier, corpus: 1096/1096 programs, 84,908/84,908 steps, 14,164 verify acc/s.

| compact cell as verifier | device | B | K | accepted | div | verify acc/s | us/lane-step |
|---|---|---|---|---|---|---|---|
| loop300k | cpu | 32 | 250 | 8,000 | 0 | 1,639 | 610.1 |
| loop300k | cpu | 256 | 250 | 64,000 | 0 | 10,101 | 98.9 |
| loop300k | cpu | 1024 | 250 | 256,000 | 0 | 28,426 | 35.1 |
| shiftmix | cpu | 32 | 250 | 8,000 | 0 | 1,647 | 607.2 |
| shiftmix | cpu | 256 | 250 | 64,000 | 0 | 9,996 | 100.0 |
| shiftmix | cpu | 1024 | 250 | 256,000 | 0 | 27,015 | 36.9 |
| loop300k | cpu | 4096 | 250 | 1,024,000 | 0 | 37,368 | 26.7 |
| loop300k | cpu | 16384 | 250 | 4,096,000 | 0 | 56,654 | 17.6 |
| loop300k | cuda:0 | 1024 | 250 | 256,000 | 0 | 9,698 | 102.7 |
| loop300k | cuda:0 | 4096 | 250 | 1,024,000 | 0 | 22,150 | 45.0 |


* **The cell is slower than the sync-free core, not faster.** Its best measured rate as
  a full-step verifier is 56.7K accepted-steps/s (CPU, B=16384), 17.6 us per lane-step;
  on GPU it is slower still (22K at B=4096) because every step round-trips to the host.
  The 6b6be7ca cell keeps memory in per-lane Python dicts and computes DIV/MOD, bitwise
  and shifts in numpy on the host. The 0.101-0.123 us/step figure is the dispatch
  microbench on random operands and does not describe a full step; as a verifier tier
  the cell sits ~25x below the sync-free core's best measured verify rate.
* Differences that the corpus does not exercise and the bridge does not paper over: the
  cell's DIV/MOD are signed, its shift count is `& 63`, and its memory is byte-coherent
  where the shipped machines are value-per-slot.
