# Two workers: what slows the host side — working notes (wave14-netspeed-two-workers)

*[draft — AI-written, pending review]* Scratch tools and results live in `~/c4_runs/wave14_netspeed_two_workers/`
(`sampler.py`, `analyze.py`, `summ.py`, `run.sh`, `clkprobe.c`, `memprobe.c`, `hashbench.py`, `decbench.py`, `results/`,
`samples.jsonl`, `runs.log`). `runs14.sh` here is `r13/runs13q.sh` with the core sets as parameters (`WC`/`HC`/`DC`/`HP`/`DP`;
defaults = runs13q.sh; no evaluator code differs). This file is appended to after every experiment and committed.

## 0. Machine facts established (2026-12-24 00:34–01:20, machine shared: load 14–22, another agent's long run on cuda:1)

* **Topology**: 4 CCDs of 8 cores, each CCD one 32 MB L3 (`/sys/devices/system/cpu/cpu{0,8,16,24}/cache/index3/shared_cpu_list`
  = 0-7,32-39 / 8-15,40-47 / 16-23,48-55 / 24-31,56-63), not 8 CCDs of 4. So with runs13q.sh's sets: worker 0 owns CCD A
  (0-7 + SMT 32-39), worker 1 CCD B (8-15 + 40-47); hash 0 = the 8 physical cores of CCD C (16-23) with drafter 0 on their
  **SMT siblings** (48-55); hash 1 = CCD D (24-31) with drafter 1 on 56-63. With one worker, CCD B and CCD D are idle.
* **Temperatures**: k10temp `Tctl` 95.4 °C, `Tccd1`/`Tccd5` 94–96.8 °C during my runs (Zen 3 Tjmax 95 °C); `Tccd3`/`Tccd7`
  65–88 °C. **Effective clock** (`clkprobe`: a dependent dec/jns chain, 1 cycle/iter) on the hot CCDs: 0.247–0.248 ns/iter =
  **4.03–4.04 GHz**, on the coolest CCD 4.17 GHz, at 94–95 °C — no thermal clock-stretching seen. With the SMT sibling busy:
  0.487 ns/iter (half the core). `scaling_cur_freq` and `/proc/cpuinfo cpu MHz` both show the *requested* P-state
  (4.12–4.17 GHz on busy cores), so neither can show clock stretching; the probe can.
* **Memory**: `memprobe read` from DRAM (256 MiB arrays): one thread 15.1 GB/s; 4 threads on one CCD 21.4 GB/s total;
  8 threads on one CCD 28.8; 16 threads (SMT pairs) 33.1 → a per-CCD ceiling near 30 GB/s (one Infinity Fabric link per
  CCD), a single thread already gets half of it. `memprobe chase` (dependent load, 256 MiB): **124–127 ns** on an otherwise
  idle CCD; **490 ns** with 7 readers saturating the same CCD's link; **140 ns** with 8 readers on ONE other CCD;
  **224 ns** with readers on two other CCDs; 242 ns with three. So the I/O die / DRAM is congested once two CCDs stream.
  tmpfs pages are 4 KB (`shmem_enabled: never`), the record slots are page-locked tmpfs (`cudaHostRegister`), IOMMU on.
* GPU 1 (the other agent's) at 85–86 °C reports `clocks_event_reasons.sw_thermal_slowdown Active`; GPU 0 (mine) 52–61 °C,
  no throttle reason active at 1695 MHz / 196 W.

## 1. Hypotheses tested so far

| hypothesis | measurement | result |
|---|---|---|
| CPU frequency / thermal throttling (H1) | clkprobe on one core per CCD at 94–95 °C vs 65 °C; P-states sampled at 10 Hz during runs | **not shown**: 4.03–4.04 vs 4.17 GHz (3%); P-states 4.1–4.2 GHz throughout |
| SMT sharing of hash cores with the drafter (H4) | (a) `hashbench.py`: one hash block (`fd_expand_range` + sha256 of 2 MB) pinned, alone / spinning sibling / 7 readers on the same CCD / readers on other CCDs | (a) 1.50 / 1.67 (+11%) / 1.82 (+21%) / 1.53–1.64 ms — neither a busy sibling nor remote streaming doubles a block |
| | (b) one worker, alternating: default layout (A) vs drafter on its own CCD (B: `DC=24`, cores 24-31), 3 rounds | (b) fps 20.01/20.09, 20.10/20.16, 20.15/19.96; decode 23.1/20.7/21.2 vs 22.9/20.9/19.9 ms/frame; fast pass 2.11/1.68/1.82 vs 1.62/1.32/1.34 ns/step (−25% with its own CCD); expanders 20.2/16.2/16.5 vs 22.1/19.8/17.4 ns/step. **No effect on fps or decode with one worker** (as round 12 found: 21.20 vs 21.31) |
| Memory congestion (H2) | memprobe read / chase (above); per-thread CPU accounting of a two-worker run vs a one-worker run | the memory system has the congestion mechanism; **in the pipeline** the two-worker run cost 2.2× the CPU per frame of the one-worker run (0.76 vs 0.36 core-s/frame), the increase sitting in the hash threads (+0.19 s/frame; CPU per 2 MB block 1.6 → 3.0 ms) and the drafter (+0.16 s/frame; expanders 13.5 → 47.5 ns/step, fast pass 1.85 → 5.15 ns/step), not in run-queue waits (host thread 0.12 s vs 0.19 s per run). Execution got slower; nothing waited for a CPU. Dose–response with controlled burners: **pending** |
| The pre-spawned next drafter (H10) | sampler: the spare processes' CPU during the run window | **shown, sizeable**: `NS_FD_SPARE_NEXT=1` re-spawns a drafter for the *next* segment at the start of each run; its set-up (dlopen of the 56–111 MB `fastpass_*.so`, program decode, WAD read) runs on the drafter's core set **during the run**: 0.91 s CPU (one worker, 6.7 s run), **2.92 s and 1.68 s** (two workers, 4.2 / 5.4 s runs) = ~20% of the drafter side's CPU; never used by a single-segment job |
| PCIe / DMA contention (H3) | — | not yet |
| A lock / shared object / GIL / shared file / CUDA context between the workers (H6–H8) | code reading | the two workers are separate processes (own drafter, own hash pool, own CUDA context); they share only the tmpfs job dirs (`/dev/shm/w14f/serve_*`), the read-only prefix cache, and the machine. Not yet excluded by measurement |
| GPU-side time growth 1.55 → 2.1–2.7 s per 55 frames (H9) | `loop_prof`: `gpu_s` includes `slot_wait`; the host thread releases a slot only after the GPU event and its own decode + hash submit | consistent with the GPU idling behind the host thread (one worker here: `slot_wait` 0.08 ms/chunk, `feed_rec` 4.0 ms/chunk on this loaded machine vs 2.3 quiet); GPU clocks steady 1695 MHz; not yet measured on a quiet machine |

## 2. What the sampler measures, and at what rate

`sampler.py --out samples.jsonl --hz 10 --stopfile F --match 'gpu-serve|spawn_main'`, pinned to CPU 39, ~35% of a core at 10 Hz:
per CPU `scaling_cur_freq` (requested P-state) and `cpu MHz`; k10temp `Tctl`, `Tccd1/3/5/7`; load average; `/proc/stat`;
`/proc/vmstat` (pswpin/out, pgscan/steal_kswapd/direct, allocstall, pgmajfault); meminfo (MemFree, MemAvailable, SwapFree,
Dirty, Writeback, Shmem); **per thread** of every process whose cmdline matches: utime+stime (CPU time), last CPU,
`schedstat` (on-CPU ns, **run-queue wait ns**, slices), voluntary / non-voluntary context switches, allowed CPUs (this
identifies a thread's role: worker host/main `0-7,32-39`, hash pool `16-23`, drafter `48-55`, spare `48-55` too); a second
thread polls `nvidia-smi` (clocks, power, temperature, utilization, throttle reasons, both GPUs) at ~3 Hz. `analyze.py`
joins a result JSON's `[run_t_abs]` with the samples (each thread from its first to its last sample in the window; threads
created at run start — the host thread, the hash pool — appear only from the run's first second); `summ.py` prints one line
per run. Verified 10 Hz with ~25–60 threads in v1 and v2.

## 3. The "chaser" block, and what was missing or slow

`run.sh` starts four `memprobe chase CPU 128 60` probes (dependent-load DRAM latency over 128 MiB, one JSON line per 2M
loads ≈ 0.25–1 s) on CPUs 39 / 47 / 55 / 63 (one per CCD, each the SMT sibling of the CCD's last core), before the run,
and kills them (by PID) after; `analyze.py` averages `ns_per_load` inside the run window. Problems seen in series 1
(a1–b3): (i) only the last run's (b3) chaser files exist; (ii) the sampler's cadence was ~1 sample per 5 s in all six runs
(it was 10 Hz in v1/v2 and is 10 Hz again now) — **unexplained**; the chaser on CPU 39 shares the sampler's CPU, which can
cost at most a factor 2. (iii) In the tool's shell (zsh) `${CHASE:-39 47 55 63}` is not word-split (zsh has no
`SH_WORD_SPLIT`): a chaser typed there gets "39 47 55 63" as one CPU argument; `run.sh` has a bash shebang, so this
should not apply to the series — to be re-checked with one `bash -x` run before chaser / sampler data is relied on. The
runs' own `host_stats` / `draft_stats` / fps (sections 1b, 4) do not depend on the sampler.

## 4. Reading of the results so far (01:20)

* With two workers every host-side thread **executes** slower (CPU per unit work: decode ×1.5–2.2, hash block ×1.9,
  expanders ×1.6–3.5, fast pass ×2.4–5.7) at a 4.0 GHz clock, without waiting for CPUs. With one worker, giving the drafter
  its own CCD changes nothing (fps, decode) — so hash/drafter SMT sharing is not the binding factor at one worker; whether
  it becomes one at the two workers' higher duty cycles (hash threads 63% busy vs 41%) is untested.
* Per worker per frame the records (115.6 MB = 32 B × 3.61M steps) are written once on the hash/drafter CCD and read
  three times — by the GPU's DMA (upload), by the hash threads (local), and by the host thread's decode on another CCD
  (cross-CCD L3 or DRAM) — plus 253 MB of expanded tokens written by the hash threads (8 × 2 MB buffers) and the drafter's
  five 6 MB memory copies: more hot data than the 32 MB L3 of the hash/drafter CCD holds. The decode streams its 15.4 MB
  chunk in 2.4 ms (quiet, one worker) = 6.4 GB/s, close to what one core can pull at ~125 ns latency (15 GB/s alone; a
  single thread on this box). If two workers push the I/O die into the congested regime measured with `memprobe chase`
  (127 → 224–490 ns), every latency-bound stream slows — the shape of the observed slowdown.
* The spare drafter's set-up is a real, separate waste on the drafter's cores in every run, larger with two workers.

## 5. Next experiments (in order)

1. E-burn-compute: one worker (cuda:0) + 16 `clkprobe` burners on 8-15 and 24-31 (the second worker's CCDs): heat / power /
   all-core-busy without memory traffic. Expect: little change if memory is the cause.
2. E-burn-mem: one worker + 16 `memprobe read` on 8-15 and 24-31, unthrottled (~50–60 GB/s) and throttled (20, 10 GB/s):
   dose–response of decode ms/frame, hash CPU per block, fast pass ns/step, fps.
3. E-burn-dma: one worker + a pinned-memory H2D copy loop on cuda:1 (PCIe / IOMMU contention).
4. E-place-2w: two workers with the drafter on the worker's own CCD (`DC=""`) and (if possible) a layout without SMT sharing.
5. E-decbench: `fd_dec_apply2` on a 16.8M-row chunk with the records in local L3 / in DRAM / dirty in another CCD's L3 /
   under remote streaming — the decode's sensitivity to where the records are.
6. E-spare: a knob not to re-spawn the drafter during a run (host-side change in `fast_verify4.py` → netspeed gate with
   negative controls before it is a result), or a cheaper spare start-up; measure its share with two workers.
7. Re-validate sampler + chasers on one traced run, then get per-CCD latency and per-thread CPU for 1- vs 2-worker runs
   in the quiet window (the coordinator freezes the machine; cuda:1 is contended until ~02:45).

## 6. Series 2 (01:42–01:48): one worker on cuda:0 next to controlled loads on the second worker's CCDs (8-15, 24-31)

One worker (default layout), alternating; every run 110/110 exact, stream hash `f24ee2ee…`; machine shared (load 14–22,
another agent's run on cuda:1 — not used by these runs). Baselines reproduce (m0 19.99, m1 20.00, m2 20.02 fps by decode span).
Per frame and per worker, from the runs' own `host_stats` / `draft_stats`:

| arm | streaming reads on CCDs B+D | fps | decode ms | hash submit ms | decode ms/chunk | fast pass ns/step | expanders ns/step |
|---|---|---|---|---|---|---|---|
| m0 | — | **19.99** | 24.5 | 10.1 | 3.26 | 1.44 | 16.4 |
| r10 | 10.2 GB/s (16 × 0.64) | **18.53** | 28.8 (+17%) | 12.4 (+23%) | 3.83 | 1.86 (+29%) | 20.5 (+25%) |
| c1 | — (16 compute burners, 16 cores at 100 %) | **20.16** | 23.2 | 9.6 | 3.08 | 1.29 | 16.9 |
| r25 | 24–31 GB/s | **17.27** | 31.7 (+29%) | 14.8 (+46%) | 4.22 | 2.49 (+73%) | 27.0 (+65%) |
| m1 | — | **20.00** | 24.8 | 9.5 | 3.30 | 1.16 | 18.3 |
| rx | unthrottled, 23 GB/s | **16.15** | 31.6 (+28 %) | 16.5 (+74 %) | 4.20 | 1.94 (+67 %) | 21.5 (+17 %) |
| r10b | 10.0 GB/s | **19.05** | 27.7 (+13 %) | 11.8 (+25 %) | 3.69 | 1.69 (+46 %) | 19.8 (+8 %) |
| c2 | — (16 compute burners) | **19.97** | 23.9 | 10.0 | 3.17 | 1.20 | 15.5 |

Hash threads' CPU per 2 MB block (sampler): 1.50 ms (m0) → 1.65 (r10) → 1.94 (r25). **Sixteen busy cores on the other CCDs,
without memory traffic, change nothing** (their CCDs at 83–92 °C). **Streaming reads from the other CCDs reproduce the
two-worker pattern with a dose–response**: decode, hash submit, fast pass and expanders all slower together, fps −5 % at
10 GB/s, −14 % at 25 GB/s, −19 % at 23 GB/s unthrottled (the second worker's own traffic is larger than 25 GB/s: it writes
and re-reads 115.6 MB of records per frame three ways, and writes 253 MB of expanded tokens). → **H1 (heat/power/all-core
busy/scheduling) excluded; the memory system is the shared resource.** DRAM-latency probes during the baseline run
(`memprobe chase`, one per CCD): 117–143 ns mean (max 170 on the hash/drafter CCD).

Tool note: `run.sh`'s cleanup line read `$TAG_` (a different, empty variable) and so deleted every earlier run's chaser
files at the start of each run — the chasers ran in series 1 and 2, their files survived only for the last run of each
(fixed 01:53; `${TAG}`); the probes print CLOCK_MONOTONIC and `analyze.py` now converts with the sampler's epoch offset.
The sampler is pinned to CPU 46 since 01:30 (the chaser on CPU 39 halved it).

## 7. Series 3 (01:57–02:03): two workers (worker 0 on cuda:0, worker 1 on the contended cuda:1), alternating default (t)
##    vs the spare's set-up on the worker's cores (s: `NS14_SPARE_CPUS=worker`, opt-in knob in fastdraft.py)

| run | worker 0 fps | dec ms/frame | dec ms/chunk | fast ns/step | exp ns/step | hash CPU per 2 MB block | host thread CPU | spare set-up CPU (where) | DRAM latency probes mean/max ns (cpu39, 47, 55, 63) |
|---|---|---|---|---|---|---|---|---|---|
| t1 | 13.80 | 35.0 | 4.52 | 4.24 | 36.9 | 2.37 | 2.38 s / 4.5 s | 2.22 s (drafter cores) | 141/165, 142/171, 149/205, 151/198 |
| s1 | 14.00 | 39.3 | 5.08 | 4.49 | 40.3 | 2.52 | 2.87 s / 4.4 s | 1.25 s (worker cores) | 141/176, 135/164, 148/206, 164/261 |
| t2 | 13.43 | 37.9 | 4.90 | 4.41 | 39.5 | 2.53 | 2.60 s / 4.6 s | 2.52 s (drafter cores) | 135/158, 126/141, 153/223, 167/257 |
| s2 | 14.36 | 34.7 | 4.48 | 3.27 | 32.4 | 2.14 | 2.47 s / 4.3 s | 0.99 s (worker cores) | 135/180, 133/178, 147/227, 150/242 |

Worker 1 (contended GPU) 9.7–10.0 fps in all four, its main thread 70–82 % busy (the shared GPU). Every run 110/110 exact,
seams equal, hashes `21c76e45…` / `a9101f3f…`. With two workers the hash threads' CPU per block is 1.6–1.9× one worker's
(1.5 ms), the expanders' 2×, the fast pass's 2–3×, the decode's 1.5–1.7×, with small run-queue waits; the latency probes on
the two hash/drafter CCDs rise to 147–167 ns mean with maxima 205–261 ns (one worker: 117–143 / 170). The spare's set-up
(1.0–2.5 s of one core per run, 20 % of the drafter side's CPU) runs where intended with the knob; its effect alone is
within noise here (+0.2 / +1.0 fps on worker 0). → the knob is kept as a candidate (opt-in, to become the default with the
gate), but the dominant cost is elsewhere: memory.

## 8. Attribution (02:05) and the fix direction

**Cause**: with two workers their combined memory traffic — per worker per frame 115.6 MB of records written on its
hash/drafter CCD and read three times (GPU DMA, hash expansion, the host thread's decode on another CCD), 253 MB of expanded
tokens written through eight 2 MB hash buffers, five 6 MB expander memory copies — pushes the I/O die / DRAM into the
congested regime (`memprobe chase`: 127 → 224–490 ns; in the two-worker runs the probes on the hash/drafter CCDs read
147–167 ns mean, maxima 205–261 ns), and every latency-sensitive host thread of BOTH workers slows in execution (not in
waiting): the decode's 15.4 MB record stream, the hash blocks, the expanders' random accesses, the fast pass. A second
worker's CPU load or heat does not do this (16 compute burners: nothing); 10–25 GB/s of streaming reads from the other CCDs
do (dose–response). The one-GPU figures are unaffected because one worker's traffic stays below the regime.

Fix candidates, none of which changes a token, the stream hash or a cache: (F1) hash the stream in 128 KB pieces instead of
2 MB buffers (SHA-256 is a stream hash: the same digest) — removes the 16 MB of buffers from the hash CCD's L3 and the
buffer traffic; (F2) the decode from the scan the hash threads make of the records (`fd_dec_scan`/`fd_dec_apply_st`, the
round-12 path that made the decode 2.4× cheaper but was not adopted because the host thread waited for it) — submitted
when the chunk is launched rather than after the GPU accepts it, so the scan is ready when the host thread needs it; the
host thread then streams 21 MB/frame instead of 115; (F3) the spare's set-up off the drafter's cores (done, opt-in);
(F4) placements to measure: drafter on the worker's CCD (DP=0), fewer hash threads.

## 9. Series 4 (02:08–02:14): where the decode's records are, and the PCIe hypothesis

`decbench.py` = the loop's own decode (`fd_dec_apply2`) over a 16.8M-row chunk of synthetic records (29 % stores over
90 pages), one pass, pinned to CPU 5 (CCD A), median of 8:

| records | ms per 15.4 MB chunk | GB/s |
|---|---|---|
| written by this thread just before (local L3) | **0.362** | 42.5 |
| evicted to DRAM (a 64 MB sweep between passes) | 1.102 | 13.9 |
| written just before by a thread on CCD D (dirty in that CCD's L3) | **1.650** | 9.3 |
| written just before by a thread on CCD C | 1.532 | 10.0 |
| in DRAM, with 16 streaming readers on CCDs B and D | 1.710 (+55 %) | 9.0 |
| in the local L3, with the same 16 readers | **0.358 (unchanged)** | 42.9 |

So the decode's cost is set by where the records live: 3–5× from another CCD's L3 / DRAM than from the local L3, and
only in that regime does other CCDs' traffic hurt (the pipeline: 2.4 ms per chunk quiet with one worker, 4.5–5.6 with two).

DMA burner (`dmaburn.py`: a pinned-memory → cuda:1 copy loop, no compute) next to one worker on cuda:0, alternating:
baseline 19.6 / 19.8 fps; the loop at 11–20 GB/s: **16.26 / 17.12 fps** (decode +34 / +41 %, hash submit +26 %, fast
pass +95 / +152 %, expanders +70 / +93 %); the same loop at 3 GB/s (the pipeline's own upload rate is 2.4 GB/s per
worker): 19.34 fps, decode +4 %, fast pass +4 %. → PCIe / DMA reads through the I/O die act like the CPU streams at high
rates (H3 shown at 11–20 GB/s), but the pipeline's own upload is below the regime.

## 10. The fix under test (02:20–02:45): three host-side knobs, opt-in in `fast_verify4.py` / `fastdraft.py` (commit c8a2e11cc)

* `NS14_HASH_PIECE=65536`: each 2 MB stream-hash block is expanded and hashed in 64K-token (128 KB) pieces
  (`hashlib.sha256().update()` per piece) instead of one 2 MB buffer per thread — SHA-256 is a stream hash, the digest of the
  same bytes in the same order is the same. Removes 8 × 2 MB of buffers from the hash CCD's L3 and the buffer traffic.
  CPU check (`test_piece.py`, random records, 4 cases incl. a carried partial block and a HALT token): folded chain and
  carried `V.hb` identical for 2 MB / 64K / 16K pieces, async and sync: `PIECE_DIGESTS_IDENTICAL`.
* `NS14_EARLY_HASH=1` (+ `NS14_DEC_ST=1`): a feeder thread submits a chunk's hash (and the host decode's record scan) when
  the chunk is LAUNCHED; the host thread takes the futures after the GPU accepted the chunk (they are ready), folds them in
  accepted order as before, and decodes from the scan (`host_records_st`: 2.8 MB per chunk instead of streaming 15.4 MB of
  records from another CCD). Only the timing moves: the fold order, the slot release (after the digests) and the bytes are as
  before; a rejected chunk is never folded.
* `NS14_SPARE_CPUS=worker`: the next segment's drafter does its set-up on the worker's cores, not on the drafter's.

Loop-level checks (`r12/loop_controls14.py`, Doom e8d9b910 scripted 1–3, cuda:0, knobs on): base, v13, kopt_off, sync_hash,
rollback, rollback_merged, in_fallback exact with round 11's hash `1b1ed732…`; the first attempt at piece_retry hit
`OSError: Disk quota exceeded` in the final checkpoint save (`/dev/shm` 81 % full: 16 GB of stale lc13/lc14 checkpoint dirs of
earlier rounds, 4 GB of my own harness outputs — the harness saves a full checkpoint per check); rerun with
`NS_NO_FINAL_CKPT=1` (as the measurement runner sets): base and piece_retry exact, `1b1ed732…`, in_w caught (mismatch at
index 137,641,041). The remaining controls: in progress (02:50). Gate submission for the commit prepared
(`r14tw/freeze14tw.sh`, `r14tw/submit14tw.py`: netspeed gate 4 shards per GPU + safe-mode retry + controls, src_identity,
loop_controls14 with the knobs on).

## 11. Knobs A/B, first attempts (02:20–02:45; the machine shared, cuda:1 contended by another agent's run)

*Series 5 — the pieces hashed in Python* (`hashlib.update()` per 128 KB piece on a hash thread): **a regression**. One worker,
off → on: 19.80 / 19.46 → **10.84 / 10.90 fps**; the main thread's launch sections doubled (`feed_rec` 3.0 → 6.2 ms,
`after` 0.9 → 2.9 ms per chunk): sixteen interpreter-lock acquire/release pairs per block on each hash thread (×17 blocks
per chunk) plus the feeder thread starved the main thread of the lock. Two workers (v1, v2) also slower (worker 0: 9.7 / 9.2
against 11.8 / 14.1 off). Every run exact with the recorded hashes.
*Series 6 — the pieces hashed in C* (`fd_hash_pieces` in fastdraft.c: OpenSSL SHA256_Init/Update/Final passed in, one
native call per block, 8 group tasks per chunk; validated against hashlib on synthetic records incl. a block not starting
at a record; `test_piece.py`: `PIECE_DIGESTS_IDENTICAL`): one worker, off / on alternating: fps **20.10 / 19.83, 19.96 /
19.58** (−1 to −2 %); expanders **16.1 / 8.0, 14.6 / 8.4 ns/step** (the hash buffers gone from the hash CCD's L3);
main thread `feed_rec` 3.0 → 2.5 ms, `after` 0.9 → 1.7 ms (a GPU wait: the main thread gets further ahead); host thread
`dec` 3.2 → 3.5 ms per chunk: with one worker the decode is bound by its ~139K random store accesses per chunk, not by the
record stream, so the scan path does not help it here (under two workers' congestion it did, series 5: 4.7 → 3.4 and
4.3 → 2.4 ms per chunk). Loop-level checks with the knobs on (the Python pieces, before series 6): 16 / 16 as in round 12
(§10). The C pieces path's own loop-level run: pending (10:05).

## 12. Series 7 (10:06–10:22; machine nearly quiet: load 3.6–3.8, both GPUs free, CCDs 50–81 °C): knobs off vs on, back-to-back,
##    alternating, two rounds; every run 110/110 exact, seams equal, recorded hashes (`f24ee2ee…`; `21c76e45…` / `a9101f3f…`;
##    `9aafb4a9…` / `1e9dc629…`). Knobs on = `NS14_EARLY_HASH=1 NS14_DEC_ST=1 NS14_HASH_PIECE=65536 NS14_SPARE_CPUS=worker`
##    (the C pieces). Decode span fps (the tool's `verified_fps_decode_span`), with start-up fps in brackets:

| target | off → on, round 1 | off → on, round 2 |
|---|---|---|
| walk1 (one worker, cuda:0) | 18.07 → **20.41** [17.00 → 19.07] | **20.43** → 18.03 [18.59 → 15.33] |
| walk2 (two workers, e8d9b910) | **35.39** → 29.33 [29.22 → 26.70] | 30.91 → **34.39** [27.73 → 28.40] |
| walk2f (two workers, ff751b71) | 31.44 → **36.15** [28.09 → 30.42] | 35.16 → **37.63** [31.30 → 28.47] |

Per worker (two workers): with the knobs on the host thread's decode is 2.6–3.0 ms per chunk (off: 3.3–5.2) and its
`hash` section longer (hflush 0.2–1 ms/frame off, 0.2–6.7 on: it waits for the pool, which now also runs the scan), the
expanders 23–44 ns/step (off 26–54), the fast pass 3.3–6.7 (off 2.3–7.2) — i.e. the host thread is no longer near the
bottleneck, but the run rate is set elsewhere: **a per-run swing of ~14 % that both arms show** (one worker 18.0 or 20.4;
two workers 29–38). In the slow one-worker runs the main thread's own work is *less* (2.4 vs 3.3 ms per chunk) and its GPU
wait longer (`after` 2.8–3.5 vs 1.9 ms): the per-chunk cycle is 7.4 ms instead of 6.5 at the same GPU clock (1695 MHz,
180–217 W, 54–62 °C) — the GPU side, or the upload feeding it, is slower in those runs; in the slow two-worker runs the
drafter's threads ran slow (fast pass 4.5–7.2 vs 2.3–3.3 ns/step, expanders 37–54 vs 23–32): the fast pass and the
expanders live on the SMT siblings of the hash cores (round 12's placement), so per run the scheduler either separates them
from the busy hash threads or not. **No knob effect on fps is distinguishable in this variance** (two-worker means 33.2 off
vs 34.4 on, n = 4 each). Next: the drafter on the worker's own CCD (`DC=""`, round 11's placement) with two workers (§13).

## 13. Series 8 (10:30–10:37, nearly quiet): two workers, the drafter on the worker's own CCD (`DC=""`, round 11's placement)
##    against round 12's (drafter on the hash cores' SMT siblings); every run exact, seams equal, hashes recorded

| run | layout, knobs | decode span fps | worker 0 / worker 1 | expanders ns/step | fast pass ns/step | hash CPU per block | DRAM probes mean ns (cpu39 / 47 / 55 / 63) |
|---|---|---|---|---|---|---|---|
| u5 | default, off | 30.92 | 15.46 / 16.93 | 35.9 / 43.9 | 3.9 / 5.1 | 2.28 / 2.74 ms | 171 / 156 / 196 / 208 |
| x1 | `DC=""`, off | 30.64 | 15.32 / 17.78 | 24.1 / 25.8 | 2.6 / 2.4 | 1.40 / 1.48 | 191 / 179 / 140 / 135 |
| u6 | default, off | 33.97 | 18.58 / 16.99 | 33.9 / 42.2 | 3.0 / 4.6 | 1.99 / 2.76 | 159 / 151 / 184 / 209 |
| x2 | `DC=""`, off | **35.22** | 17.61 / 18.18 | 22.6 / 25.9 | 2.3 / 2.3 | 1.34 / 1.46 | 203 / 193 / 151 / 144 |
| v5 | default, on | 31.97 | 15.98 / 18.28 | 26.2 / 32.5 | 3.0 / 3.8 | 2.37 / 2.66 | 160 / 146 / 195 / 210 |
| y1 | `DC=""`, on | 30.22 | 15.11 / 17.21 | 23.6 / 25.5 | 2.7 / 2.8 | 1.60 / 1.75 | 195 / 179 / 149 / 144 |

With the drafter off the hash cores the drafter's and the hash threads' execution is healthy (expanders 23–26 ns/step,
fast pass 2.3–2.8, hash 1.3–1.8 ms per block, the hash CCDs at 135–152 ns), and the knobs bring the host thread's decode
to 2.5–3.2 ms per chunk — yet the two-worker rate is 30–35 in every arm. The per-worker ceiling is the GPU-fed cycle:
6.5 ms per chunk alone (20.4 fps), and with two workers each worker's cycle is 7–9.3 ms (15–20 fps), by a per-run amount
that neither the knobs nor the placement control. The remaining suspect for that amount is the H2D upload of each chunk's
15.4 MB of records from page-locked tmpfs pages whose lines are still dirty in a CCD's L3 (written by the expanders 2–3
chunks earlier): the DMA engine then fetches them by cross-CCD snoops through the I/O die; whether they have been written
back to DRAM before the upload reads them depends on L3 pressure, hence per run. Not measured (the copy's duration is not
recorded: `upload` is the enqueue time; the next step is a CUDA-event timing of the copy on its stream).

## 14. Where this stands (10:40)

* **Attribution (measured)**: two workers' host threads slow because their combined memory traffic (records written on one
  CCD and read from three places, 2 MB hash buffers, expander copies, the second GPU's DMA) drives the I/O die / DRAM into
  the congested regime; every latency-sensitive host thread then executes slower (not waits): decode ×1.5–2.2, hash block
  ×1.6–1.9, expanders ×2, fast pass ×2–5.7. CPU load and heat do not do it (16 compute burners: nothing); 10–25 GB/s of
  streaming reads or 11–20 GB/s of DMA on the other CCDs reproduce it with a dose–response; the decode's cost is set by
  where its records live (0.36 ms per chunk in the local L3, 1.1 in DRAM, 1.5–1.65 dirty in another CCD's L3, 1.7 under
  streams; unchanged in L3 under streams).
* **Host-side reductions (correct, opt-in, default off)**: `NS14_HASH_PIECE` (C pieces: `fd_hash_pieces`, digest-identical),
  `NS14_EARLY_HASH` + `NS14_DEC_ST` (hash + decode scan submitted at launch; decode from the scan), `NS14_SPARE_CPUS=worker`
  (the next drafter's set-up off the drafter's cores), and the placement `DC=""`. Each does what it was built to do
  (expanders 2× cheaper, decode 2.6–3.0 ms per chunk under two workers, hash CCD latency back to 135–152 ns), all exact.
  **None of them moves the two-worker rate beyond its per-run spread** (29–38 fps in every arm, n = 12 runs + 6): the rate
  is set by the GPU-fed cycle per worker, which is 6.5 ms per chunk alone and 7–9.3 with two workers for reasons still to
  measure (the upload of dirty-in-L3 records is the prime suspect; the per-run swing of ~14 % at one worker has the same
  signature: the main thread's own work lower, its GPU wait longer).
* Gates: the loop-level checks with the C-pieces path (10:40, cuda:0) and the queue jobs (`r14tw/submit14tw.py`) — §15.

## 15. Loop-level checks with the C-pieces path (10:27–10:42, cuda:0, knobs on, `NS_NO_FINAL_CKPT=1`), the gate submission,
##     the upload's duration, and the commands for the quiet window

`r12/loop_controls14.py` (`lc14_cpieces.log` / `.json`): base, v13, kopt_off, sync_hash, rollback, rollback_merged, in_fallback,
piece_retry exact with `1b1ed732…`; in_sq_invisible and in_addr_premise exact (recorded, as in round 12); caught: in_w and in_drop
(mismatch at index 137,641,041), tok_bad (16,800,001), copy_flip (67,200,006), tamper_read (141,342,326), piece_nocommit
(35,700,001) — **16 / 16 as in round 12**.
Gate jobs for commit `4ee8f89a1` (frozen copy `~/c4_runs/wave14_netspeed_two_workers/frozen_4ee8f89a1`) queued 10:43 through the proof
queue (`r14tw/submit14tw.py`): `w14ns2a-gate-fp32-cuda{0,1}-s{0..3}of4` (12 incl. the safe-mode retries on cuda:1),
`w14ns2a-controls-fp32-cuda{0,1}`, `w14ns2a-srcid-fp32`, `w14ns2a-loopctl14-fp32` (knobs on). They take `gpu_bench.lock` one at a
time; results land in the frozen copy's `analysis/doom_netspeed/results14/gates/` and in `~/c4_runs/proof_queue/done/`.
Upload timing (`NS14_UPLOAD_T=1`, one worker on cuda:1, 10:45, three runs knobs off 20.43 / 20.27 / 20.15 fps, one on 20.18): the
H2D copy of a chunk's 15.4 MB takes **1.25–1.32 ms** on its own stream (≈12 GB/s from the page-locked tmpfs pages; 0.93 ms with the
knobs on), against ~6.5 ms of kernels it overlaps with — the upload does not stall the GPU in these runs (all of them "fast" runs).
The diagnostic printed the value with the sign reversed in those four runs; fixed in the code afterwards.
(Timestamps: series 7 ran 10:06–10:22, series 8 10:23–10:30; the §13 heading's "10:30–10:37" is an estimate that was off.)

**Commands for the quiet window** (fp32 `8b5d4fe1`, evaluator v14, loop v4; `R=~/c4_runs/wave14_netspeed_two_workers/run.sh`;
every run must print `accepted: true`, `frames_equal == frames`, and the recorded hashes `f24ee2ee…` / `59079f2a…` for the whole
walk and `21c76e45…` / `a9101f3f…`, `9aafb4a9…` / `1e9dc629…` for the segments):
```
cd ~/c4_runs/wave14_netspeed_two_workers
# A. as before (knobs off, round-12 placement): the §3.28 rows once more, for the same window
./run.sh Q_o1 walk1; ./run.sh Q_o1f walk1f; ./run.sh Q_u1 walk2; ./run.sh Q_uf1 walk2f
# B. the knobs on, alternating with A
K="NS14_EARLY_HASH=1 NS14_DEC_ST=1 NS14_HASH_PIECE=65536 NS14_SPARE_CPUS=worker"
env $K ./run.sh Q_k1 walk1; env $K ./run.sh Q_k1f walk1f; env $K ./run.sh Q_v1 walk2; env $K ./run.sh Q_vf1 walk2f
# C. placement: the drafter on the worker's own CCD (DC=""), knobs off
DC="" ./run.sh Q_x1 walk2; DC="" ./run.sh Q_x1f walk2f
# repeat A / B once more (Q_o2, Q_u2, Q_uf2, Q_k2, Q_v2, Q_vf2), alternating
```
`run.sh` = `r14tw/runs14.sh` (= `runs13q.sh` + core-set parameters) with private locks (`LOCK1=own.lock`, `LOCKQ=ab_bench.lock`),
the sampler and four DRAM-latency probes; results in `results/segments_*.json`, the per-run log in `runs.log`. Decode span =
`verified_fps_decode_span`, with start-up = `verified_fps_wall_span` in each `segments_*.json`. NOTE: the queued gate jobs take
`gpu_bench.lock`; pause the queue (SIGSTOP as before) for the window.

## 16. The quiet window of 10:33–10:47 (coordinator) decomposed, and the start-up fixes (11:00–11:40)

`decomp.py` decomposes every two-GPU run (`results/segments_*_Q*.json`, `Qc_*`, and last night's `results13/segments_*_q*.json`):
per segment the run-start stagger against the earlier worker, the span `run_t_abs`, the first chunk / first frame, the steady
rate, the loop end, the seam, the seed phase. Findings:
* **Stagger is not it**: the two workers' run starts differ by 0.000–0.04 s in 33 of 36 segments (Qc_vf1 0.23, Q_u2 0.33).
* **Last night the worker on cuda:0 — worker 1, CCD B/D — ran 16.7–18.9 fps in every run while the cuda:1 worker ran
  18.6–20.7**; the span is the slower worker's. This morning worker 1 (cuda:1) ran 18.6–20.8 and worker 0 (cuda:0) 20.1–22.4,
  GPU clocks 1695 (cuda:1) / 1875 (cuda:0) MHz, 68–79 °C, no throttle reason active. So the slow party is the second worker
  slot whichever GPU it drives: GPU thermal state is not supported (last night the hot GPU 1 carried the fast worker) and the
  GPU assignment is not either (cuda:0 was slow last night, fast this morning). Why worker 1 is slower in some runs is open.
* **Inside a segment's span** (e8d9b910, quiet): first chunk at 0.118 s, first frame 0.21, 54 frames at 20.1–20.8 fps
  (2.6–2.65 s), loop end ≈ last frame, then — on the segment with a successor — the seam: **0.03–0.04 s in the 11 Q runs,
  0.26–0.55 s in 4 of the 8 Qc runs and 0.40 in Q_x1**. The seed phase before the run: 0.29–0.33 s in most runs, 0.42–0.71 in
  some (two workers seeding at once; marks: ref_ckpt 0.05, prefix 0.09, seed_tokens 0.13, verifier 0.13, the prefix restore's
  device copies 0.116, seed feed 0.05).
* **The seam race**: `run()` started the drafter's shutdown in a background thread (process exit, `cudaHostUnregister` of its
  150 MB of page-locked slots, unlink) exactly while `gpu()` computed the seam on the main thread; the other worker's close
  (not deferred for its last segment) lands at the same time. Measured: `seam_state` 0.018 s with the slots pooled, 0.256 s
  with per-segment slots (`NS14_SLOT_POOL=0`) in the same session.
Fixes (commit after this note; all host-side, no token touched):
* `NS14_SLOT_POOL=1` (default): a worker's drafter block (150 MB of tmpfs, page-locked) is created once and reused by its
  segments (the new drafter attaches by name); no per-segment `cudaHostRegister`/`Unregister` (88–103 ms each, measured).
* `run(defer_close=True)` + `close_draft()` (gpu-serve's seam branch): the drafter's shutdown starts after the seam is written.
* `NS14_SPAWN_ASYNC=1` (default): the next segment's drafter is prespawned by a thread — the process spawn (~90 ms) and the
  log line sat on the main thread before the first `dp.get()`. Measured (loaded machine, two workers): first chunk 0.118 →
  **0.029 / 0.046 s** after `run_start`, first frame 0.21 → **0.14 / 0.15**, `ready_s` 0.115 → 0.025 / 0.041.
* The served worker's job poll 50 ms → 5 ms. Timing marks: `seam_mem` / `seam_state` / `seam_write`, `prefix_copies`,
  `prefix_n` (41 cache tensors, 94 MB), `prefix_dev`, `prefix_t` per cache; the drafter's start-up in the `fastdraft` log
  event (`build`: slot / pickle / go / ready wait; the child: unpickle / load / init).
Expected on a quiet machine (e8d9b910, not yet measured): first frame at ~0.14 s after run start → decode span ≈ 0.14 + 2.65
+ 0.04 = 2.83 s (38.9 fps); with start-up ≈ + pickup 0.01 + seed 0.305 → 3.15 s (35.0 fps) — the prefix restore (0.116 s, 41
device copies) is the next item to cut.

## 17. The GPU-side "first operation" was the page-lock registration; the drafter block primed at warm-up (11:20–11:40)

* Per-cache timing of the prefix restore: one plain `Cache` with tensors of shape [1] / [1, 2] took **98 ms to clone** while
  the 12 MB cache cloned in 2 ms — and the drafter pre-start's `cudaHostRegister` ("slot 80–103 ms") ran on its thread at
  that moment: the driver serializes the process's CUDA calls behind the 150 MB page-lock registration. A tiny keep-awake
  kernel in the served worker's idle loop (`NS14_KEEP_AWAKE=1`) changed nothing (so it is not the GPU's idle clock).
* Fix: `fastdraft.prime_slot_pool(chunk, dev)` creates and page-locks the block at the worker's WARM-UP (`NS14_SLOT_POOL=1`,
  `NS14_SLOT_CHUNK` = the job's chunk); the first segment's `FastDraftProc` takes it from the pool. Measured (two workers,
  loaded machine): slot 0 ms, the prefix copies 0.116 → **0.032 s**, `run_start` 0.305 → **0.24 s** after the job start,
  first chunk 0.025 s, first frame 0.13 s (was 0.118 / 0.21).
* Long run (task 3): `WB=0,550,1100 ./run.sh L1 walk2` — the tool made the frame-550 reference checkpoint itself (native
  reference), both segments exact (53.0G and 44.6G tokens, every prediction == the draft), **the seam at frame 550 equal**
  (step 1,625,630,947), **46.9 fps by decode span over 23.4 s (45.4 with start-up) on the loaded machine**; `accepted: false`
  only because the reference file `gate_faithful_walk7_1100.json` holds frames 0–1099 and segment 1's last frame is k = 1100
  (1099 / 1100 equal): the verifiable walk is frames 1–1099 → **bounds `0,550,1099`** (549 frames on the second device).
* Per-CCD symmetry at idle (four chasers at once): 108–119 ns on all four CCDs; 8 readers on A+C 108.6 GB/s, on B+D
  108.1 GB/s — the DRAM is fast and symmetric; the earlier ~30 GB/s was one CCD's link. So the "slow second slot" of the
  quiet window was mostly my probes on worker 1's CCDs (sampler on CPU 46, chasers on 47 / 63) and one outlier (Qc_u2 18.62):
  without probes (Qc) worker 0 ran 19.9–22.4 and worker 1 18.6–22.4 fps; last night's 16.7–18.9 for worker 1 in every run
  is unexplained by anything measured since. **Headline runs: `NOCHASE=1 SAMPLER=0`.**
* The seam's `seam_state` piece (pickling + hashing the tool state and the words): 0.017–0.02 s when the machine is quiet,
  0.10–0.27 s under load; `memory_words` 0.03 s. Remaining start-up budget on a quiet machine (e8d9b910): poll ≤0.005 +
  pre-seed 0.13 + prefix copies 0.03 + seed feed 0.05 = run_start 0.24; first frame +0.13; 54 frames at 20.4 fps 2.65; seam
  0.05 → decode span ≈ 2.83 s (38.9 fps), with start-up ≈ 3.07 s (35.8 fps) — to be measured in the next window.

## 18. Commands for the next quiet window (after the start-up fixes; defaults on the branch: pooled drafter slots primed at
##     warm-up, drafter shutdown after the seam, next drafter prespawned by a thread, 5 ms job poll; the knobs of §10 off)

Pause the queue first (the `w14ns2*` gate jobs take `gpu_bench.lock`). Every run must print `accepted: true`, `frames_equal == frames`
and the recorded hashes (`21c76e45…` / `a9101f3f…`, `9aafb4a9…` / `1e9dc629…`, `f24ee2ee…`, `59079f2a…`). No probes: `NOCHASE=1 SAMPLER=0`.
```
cd ~/c4_runs/wave14_netspeed_two_workers
# three consecutive runs per image (the target), knobs off
for r in 1 2 3; do NOCHASE=1 SAMPLER=0 ./run.sh R_u$r walk2; NOCHASE=1 SAMPLER=0 ./run.sh R_uf$r walk2f; done
# one warm worker per image (the start-up effect on the one-GPU rows)
NOCHASE=1 SAMPLER=0 ./run.sh R_o1 walk1; NOCHASE=1 SAMPLER=0 ./run.sh R_o1f walk1f
# the knobs, once per image (not expected to change the rate; kept opt-in)
K="NS14_EARLY_HASH=1 NS14_DEC_ST=1 NS14_HASH_PIECE=65536 NS14_SPARE_CPUS=worker"
env $K NOCHASE=1 SAMPLER=0 ./run.sh R_v1 walk2; env $K NOCHASE=1 SAMPLER=0 ./run.sh R_vf1 walk2f
# the long run: walk_7 frames 1-1099, 550 + 549 per device, the seam at 550 (the tool makes the frame-550 reference checkpoints)
WB=0,550,1099 NOCHASE=1 SAMPLER=0 ./run.sh R_L1 walk2; WB=0,550,1099 NOCHASE=1 SAMPLER=0 ./run.sh R_L1f walk2f
python3 decomp.py "results/segments_walk2*_fp32_R_*.json"      # the decomposition per segment
```
Rates: `verified_fps_decode_span` and `verified_fps_wall_span` in each `results/segments_*.json`. Gates for the start-up commit:
`r14tw/freeze14tw.sh HEAD` then `r14tw/submit14tw.py <frozen> <commit> b` (the same 16 jobs as for `4ee8f89a1`).

## 19. Gates (queue), 11:50

Commit `4ee8f89a1` (the knobs, default off): **16 / 16 PROVEN** — `w14ns2a-gate-fp32-cuda0-s{0..3}of4`,
`w14ns2a-gate-fp32-cuda1-s{0..3}of4` (95/95 programs per shard, every prediction == reference == v2), `w14ns2a-gate-fp32-cuda1-retry-s{0..3}of4`
(every chunk re-run in safe mode), `w14ns2a-controls-fp32-cuda{0,1}` (12 / 12 controls caught on each device),
`w14ns2a-srcid-fp32` (9 generated fp32 modules byte-identical to the base), `w14ns2a-loopctl14-fp32` (16 / 16 with the knobs on).
Commit `2cc0f47bd` (start-up: pooled drafter slots primed at warm-up, shutdown after the seam, prespawn by a thread, 5 ms poll; docs):
the same 16 jobs queued as `w14ns2b-*` (frozen copy `frozen_2cc0f47bd`).

## 20. The third window (11:40), the code A/B, the layout test, and the per-step view (12:10–12:50)

Per-step view (`perstep.py`, `tseries.py`): ms per million steps per 10-frame block, with the host thread's decode / hash-submit /
dreq cost per million steps and the drafter's fast pass / expander ns per step.
* **The per-frame decline in the long runs is the game's steps per frame** (3.9M → 2.0M over frames 1–160), not a warm-up:
  segment 0's cost per step is flat at 15–17 ms per million steps. The GPU-bound floor is 13–14 (one GPU: 12.9).
* **What sets 20–22 ms per million steps is the host thread's decode.** Fast window (10:33, Qc_u1): seg0 dec 6.5 + hash 2.3 +
  dreq 0.6 = 9.4 ms/M ≈ 4.5 ms per chunk (GPU-bound, 13.4); seg1 dec 9.7 + 2.9 + 0.7 = 13.3 (14.0–14.5). Slow runs (R_u1, q1–q3,
  the long run's seg1): seg1 dec 14–15 + 4–5 + 0.7 ≈ 20 ms/M ≈ 9.5 ms per chunk > the GPU's 6.2 → the host thread binds → 21.
  Segment 1's decode costs ~1.5× segment 0's per step in every window (its frames store more per step), so it tips first; the
  slow short runs show seg1 at 20–22 for frames 56–95 and 13.7–15.9 for 96–110 (content: fewer stores per step late in the walk);
  the long run's seg1 (551–1099) stays at 21 throughout. The drafter follows the same state: fast pass 2.3–3.1 → 5–5.7 ns/step,
  expanders 37–42 → 43–58.
* **The slow slot is not fixed.** In the quiet windows it was worker 1 (segment 1); right now (12:45, loaded: the other session's
  job and my gate jobs) the same 110-frame stream ALONE in worker 0's slot runs 15.1 / 15.7 fps with blocks at 20–24 ms/M
  (`s0_1`, `s0_2`) and in worker 1's slot 19.9 / 19.5 at a steady 13–15 (`s1_1`, `s1_2`), decode 3.0–3.3 ms/chunk in both. So it
  is whatever else lands on a slot's cores / memory path, and the 10:33 window was the cleanest state of the day (after 8 h idle:
  the lowest per-step host costs measured: dec 6.5 / 9.7, expanders 37 / 42, fast 2.3 / 3.1). The 10:33 result did not recur with
  either code (coordinator's A/B: 28–31 fps for bcacdb3c2 and 1ecd43388 alike) → machine state, not code. Layouts with the drafter
  and hash on the worker's own CCD are worse (19.6–21.1 fps) → the default stays. Idle DRAM latency varied 87–127 ns between
  sessions without tracking the runs' speed.
* Within-run thread series (sampler, 10 Hz, runs Q_u1 / Q_u2 / u4 / v3): the hash pool 5.5–7 of 8 cores, expanders ~3 of 4, host +
  main 1.2–1.5, **the spare drafter's set-up one full core for 60–100 % of every run** — flat over the run; no CPU-side trend
  matches the 21 → 14 drop at frame ~96, which therefore is the host thread's load (store density), not a warming core.
* New knobs for the window: `NS14_RESPAWN=0` (no next-segment drafter during the run), `walk55` (frames 1–55 on one worker; `W0`
  picks the slot). The knobs of §10 (early hash + scan decode: decode 2.5–3.2 ms per chunk) target exactly the binding stage and
  may now matter in a slow window (they did not at 10:33, where the host thread had slack).

**Commands for the fourth window** (≤ 15 min; pause the queue; every run must be accepted, 110/110, recorded hashes):
```
cd ~/c4_runs/wave14_netspeed_two_workers
# 1. baseline x4 (3 min)                                      -> the within-window spread of dec ms/M on seg1
for r in 1 2 3 4; do NOCHASE=1 SAMPLER=0 ./run.sh W_u$r walk2; done
# 2. core sets swapped x2 (1.5 min): worker 0 on CCD B/D, worker 1 on CCD A/C
for r in 1 2; do WC=8 HC=24 DC=56 NOCHASE=1 SAMPLER=0 ./run.sh W_swap$r walk2; done
# 3. GPU order swapped x2 (1.5 min): segment 0 on cuda:1, segment 1 on cuda:0
for r in 1 2; do DEVS="cuda:1 cuda:0" NOCHASE=1 SAMPLER=0 ./run.sh W_gpu$r walk2; done
# 4. the same frames in each slot alone (3 min): the 110-frame stream, then frames 1-55
W0=0 DEVS=cuda:0 NOCHASE=1 SAMPLER=0 ./run.sh W_s0 walk1;  W0=1 DEVS=cuda:1 NOCHASE=1 SAMPLER=0 ./run.sh W_s1 walk1
W0=0 DEVS=cuda:0 NOCHASE=1 SAMPLER=0 ./run.sh W_f0 walk55; W0=1 DEVS=cuda:1 NOCHASE=1 SAMPLER=0 ./run.sh W_f1 walk55
# 5. no next-drafter during the run x2 (1.5 min)
for r in 1 2; do NS14_RESPAWN=0 NOCHASE=1 SAMPLER=0 ./run.sh W_ns$r walk2; done
# 6. the knobs on x2 (1.5 min): decode from the scan, hash at launch, pieces, spare on the worker's cores
K="NS14_EARLY_HASH=1 NS14_DEC_ST=1 NS14_HASH_PIECE=65536 NS14_SPARE_CPUS=worker"
for r in 1 2; do env $K NOCHASE=1 SAMPLER=0 ./run.sh W_k$r walk2; done
# 7. with the sampler (on CPU 5, no chasers) x3 (2.5 min): the per-thread series
for r in 1 2 3; do NOCHASE=1 SPIN=5 ./run.sh W_p$r walk2; done
python3 perstep.py W_u1 W_u2 W_u3 W_u4 W_swap1 W_gpu1 W_ns1 W_k1 W_p1;  python3 tseries.py W_p1:0 W_p1:1
# 8. COLD window (after >= 10 idle minutes): items 1 and 5 again as W_c1..3, W_cns
```
What each outcome means: (2) segment 1 still the 21-ms/M one → not the CCD pair (segment / index / GPU); segment 0 becomes
slow → CCD B/D (or what lands on it). (3) the slow one follows cuda:1 → GPU; stays with segment 1 → not the GPU. (4) a slot slow
alone → the slot's cores or memory path; both at 13–14 → the two-worker interaction or the segment. (5) seg1's first 40 frames at
14 → the spare's set-up; still 21 → not. (6) seg1 ≤ 15 with the knobs in a slow window → adopt them (they remove the binding stage).
(7) which thread group's CPU per chunk rises where the per-step cost is 21. (8) the per-step host costs after idle vs now.

## 21. The leak fixed; huge pages refuted; memory occupancy is a reproducible lever (13:00–14:40)

* **The leak.** `multiprocessing` SharedMemory blocks (`psm_*`, 153,604,096 B = the drafter's block) were created by every
  worker (one per run per worker) and never unlinked: 127 of them (19 GB) had filled `/dev/shm`. The resource tracker did not
  remove them at the worker's exit (no tracker warning in the worker's stderr; the isolated patterns — create + exit, SystemExit,
  SIGTERM, SIGKILL, a spawned child attached and alive, a child that calls `resource_tracker.unregister` — all unlink in a test
  program, so the exact failure in the worker was not isolated). Fix, independent of the tracker: `fastdraft.unlink_slot_pool()`
  closes, page-unlocks and unlinks every pooled block; the served worker registers it with `atexit` and turns SIGTERM / SIGINT /
  SIGHUP into the normal exit path (after closing its drafters); the drafter children no longer call `resource_tracker.unregister`
  (3.12 registers only created blocks, and a spawned child shares its parent's tracker, so that call could only remove the
  worker's own registration — `fastdraft._unregister_own`, the same guard in `draft_proc`). `run.sh` diffs `/dev/shm/psm_*`
  around every run, logs and removes any new unmapped block (`psm leak count`). Verified: `lk2` → 0. The 8 leaked blocks of
  today's runs were removed (unmapped). (A `BufferError: cannot close exported pointers` still prints from `SharedMemory.__del__`
  at the worker's exit — numpy views on the block outlive it; harmless, the block is unlinked.)
* **Huge pages: not the mechanism.** `hugetest.c` (2 MB-aligned anonymous memory, `MADV_HUGEPAGE` confirmed in smaps: 256 MiB
  AnonHugePages): random dependent loads 117 → 100 ns at idle (−14 %), 165–176 → 153–171 ns under 8 readers on two other CCDs;
  one-thread streaming read 15.2 → 16.1 GB/s. End to end (`NS14_THP=off` = prctl `PR_SET_THP_DISABLE` in the worker and again in
  the drafter children; the sampler confirms 376–400 MB → 94 / 0 MB AnonHugePages): off 32.16 / 32.25 fps against on 30.91 / 31.50,
  segment 1 decode 9.0–9.6 against 12.2 / 9.4 ms per million steps — no slowdown without huge pages.
* **Memory occupancy is a lever** (six alternating pairs, two-worker runs, loaded machine): with 16 GB more memory resident —
  a dead tmpfs file (as the leak had it) or 16 GB of anonymous memory in a process — the host-side costs take the slow windows'
  values and return when it is released: segment 1 decode 11.6–12.6 → 7.5–10.3 ms per million steps, hash submit 5.1–7.7 →
  2.4–4.3, fast pass 5.5–6.3 → 2.2–4.3 ns/step, expanders 47–50 → 34–42, the per-step cost 18–20 → 13.4–16 (decode span 23.3–27.9
  against 26.5–30.3 fps); the H2D copy 2.45 → 2.08–2.10 ms per chunk. Unchanged under it: requested P-states per CCD (3.6–4.2 GHz),
  CCD temperatures, each thread group's share of CPU (hash pool 6.1–6.5 of 8 cores, host + main 1.1–1.3). Not seen by
  single-thread probes: a fresh 256 MB allocation chases at 91–96 ns and reads at 17–18 GB/s at every fill level; under 8 readers
  the chase reads 129–138 ns without and 154–158 ns with the 16 GB in two of three comparisons (a fill-level sweep is noisy, ±15 ns).
  Kernel reclaim / compaction counters over the runs are small in both states (pgsteal_direct 400–512 pages, compact_stall 6–10).
  Mechanism not identified: something about which physical pages or how much free memory the workers get under concurrency —
  not CPU frequency, not TLB (huge pages), not the tmpfs as such. The 10:33 window ran with the 19 GB of leaked blocks present
  and was fast — consistent if those cold tmpfs pages were swapped out at the time (37 GB are in swap); after the cleanup
  (12:56–12:58) the first runs were at the medium state (segment 0 decode 7.1–8.6, segment 1 10.4–13.3 ms per million steps) and
  crept up within the window, as every window does (W_u1 → W_u4: 32.4 → 26.5 fps).
* **State logging** (task 4): the sampler records per sample the buddy allocator (`/proc/buddyinfo`), every matched process's
  `smaps_rollup` (Rss, AnonHugePages, Shared_HugePages, Anonymous, Swap) and the reclaim / compaction / THP vmstat counters
  (`vmdiff.py`, `hpcheck.py`, `freqcmp.py` read them); `run.sh` logs zone Normal's buddyinfo, AnonHugePages and MemAvailable
  before and after every run, and the psm leak count. Zone Normal's free 2 MB blocks: 230 / 15 (orders 9 / 10) at 13:30 after
  the cleanup, '1', '2' during the runs of 13:40 — consumed while runs go on, back when idle.
* Tools copied to `r14tw/tools/` (the live copies stay in `~/c4_runs/wave14_netspeed_two_workers/`).

## 22. Gates and the fifth window (14:50)

Commit `2cc0f47bd` (start-up): **16 / 16 PROVEN** (`w14ns2b-*`: gate shards both GPUs, safe-mode retries, controls 12 / 12 per
device, src identity, loop controls with the knobs on). Commit `a1af1e7a2` (leak fix, `NS14_THP`, logging): the same 16 jobs
queued as `w14ns2c-*`.

**Commands for the fifth window** (≤ 12 min; pause the queue; every run accepted, 110/110, recorded hashes; `run.sh` now also
logs buddyinfo / AnonHugePages / MemAvailable before and after each run and the psm leak count):
```
cd ~/c4_runs/wave14_netspeed_two_workers
for r in 1 2 3; do NOCHASE=1 SAMPLER=0 ./run.sh V_u$r walk2; NOCHASE=1 SAMPLER=0 ./run.sh V_uf$r walk2f; done   # 1 three per image
NS12_SEEDPROF=1 NS14_UPLOAD_T=1 NOCHASE=1 SAMPLER=0 ./run.sh V_inst walk2                           # 2 start-up instrumentation
WB=0,550,1099 NOCHASE=1 SAMPLER=0 ./run.sh V_L1 walk2; WB=0,550,1099 NOCHASE=1 SAMPLER=0 ./run.sh V_L1f walk2f   # 3 long runs
$PY ~/c4_runs/wave14_netspeed_two_workers/holdmem.py 16 400 & sleep 25                                          # 4 the memory lever, quiet
NOCHASE=1 SAMPLER=0 ./run.sh V_press walk2; kill %1; sleep 3; NOCHASE=1 SAMPLER=0 ./run.sh V_rel walk2
for r in 1 2; do NOCHASE=1 SPIN=5 ./run.sh V_s$r walk2; done                                                    # 5 with the sampler
python3 perstep.py V_u1 V_u2 V_u3 V_uf1 V_uf2 V_uf3 V_press V_rel; python3 vmdiff.py V_s1 V_s2; python3 hpcheck.py V_s1
```
(`$PY` = ~/.pyenv/versions/3.12.6/bin/python3.) Meaning: (1) the target on both images at the machine's state of the window;
(2) the seed chunks' kernel times and the H2D copy's duration per chunk; (3) the long runs; (4) whether 16 GB resident moves the
per-step host costs on the quiet machine as it did six times on the loaded one (`perstep.py`: segment 1 decode ≈ 12 ms per
million steps under it against ≈ 8–10 without); (5) buddyinfo, huge pages and reclaim counters over the window.

## 23. The fifth window met the target; the dose; the mid-run fill; write-up (15:00–16:20)

* **Fifth window (13:40–13:48, coordinator; queue frozen, the other session stopped, leak fix in)**: `e8d9b910` **38.97 / 38.18 / 37.94**
  fps by decode span (32.61 / 31.27 / 32.16 with start-up), per device 20.38 / 20.45, 20.38 / 20.07, 20.38 / 20.00 (95–98 % of one
  GPU); `ff751b71` **35.82 / 43.15 / 38.38** (30.88 / 35.85 / 30.79); with the sampler 37.80 / 37.88; start-up instrumentation run
  33.60 / 31.23; long runs (1–1099) **53.45 / 51.81** and **58.01 / 57.12**; 16 GB held → **31.75** (18.18 / 16.46 per device; decode
  8.0 / 10.7, hash 4.0 / 5.9, fast 4.7 / 5.1 ns/step, expanders 41 / 44), released → 33.32 right after, then 37.80 / 37.88. Correction
  (coordinator): the fourth window's W_u1 (32.37) was NOT perturbed — all four baselines stand, and in every window the first run after
  a pause is the fastest and the rest decline (W_u1–4, X_a1–3, Q → Qc) except the fifth, where nothing ran and memory was free.
* **Dose** (loaded machine, alternating with baselines, sampler on): db0 36.8 (first run after a pause) → 4 GB held 33.9 → released
  35.4 → 8 GB 29.5 → released 31.5 → 16 GB 27.6 → released 29.8; each held arm below both neighbours; the baselines decline in between.
  Fast state's own state (fifth window, `hpcheck`): MemFree 31 GB, workers 4–6 MB of huge pages, zone Normal orders 9 / 10 at '1', '2'
  during the runs — neither huge pages nor a free-memory number defines it.
* **Mid-run fill** (`series14`): 16 GB allocated 6–12 s into a long run's decode: the running workers' cost per step stayed flat
  (segment 0 18.6, 19.2, 20.3, 20.2, 16.8; segment 1 14.2, 14.6, 14.1, 14.5, 13.9 ms per million steps per 100-frame block; the control
  17.6–19.8 / 15.7–16.4) → the lever acts on the pages NEW processes get, not on running ones → a long-lived worker and drafter whose
  memory is taken while the machine is quiet should keep their speed (*derived*; the next fix to build and confirm).
* Write-up: `FRAMES_DOOM_FAITHFUL.md` §3.31 rewritten from the measured numbers (points to §3.28 for windows 1–3);
  `FEATURE_MATRIX.md` §3.1 fp32 row, caveat paragraph and §5 bullet; `TODO_2026_12_21.md` speed bullet, owner-decision text, known limits.
* Gates of the leak-fix commit `a1af1e7a2` (`w14ns2c-*`): **16 / 16 PROVEN** (gate shards both GPUs, safe-mode retries, controls
  12 / 12 per device, src identity, loop controls with the knobs on). The branch is ready to merge; the docs commit `ee3cf8419` is
  docs only. Next fix to build and confirm in a window: worker and drafter memory taken once while the machine is quiet (persistent
  processes across segments; the drafter's per-segment copies pre-allocated at the warm-up and reset per segment).

## 24. A worker that does not depend on the memory state — persistent workers and drafters (15:00–16:10; canonical at 1a33e7b32)

* **Persistent workers** (`r14tw/runs15.sh`, `PERSIST=1 run.sh`): the served-worker job-dir protocol already served many jobs per
  process; the harness had stopped the pair after every run. Now a pair is started once per image (`start` / the first run), its
  `pid` + `conf` kept in `$S/serve_<w>`, every later run reuses it (`worker N reused`), `stop` / `status` on request; a stale or
  foreign pair is replaced. Measured: the second run through the same pair 5.6 s wall instead of 33 s; exact; no block leaked
  after `stop`.
* **Persistent drafter** (`NS15_LIVE_DRAFT=1`, default off until gated): `fastdraft.c fd_reset(ctx, st, old)` resets a drafter
  context for the next segment of the same program in place — the four expander threads, their 4 GB mappings and the 6 MB memory
  copies stay; the fast pass's flat memory is the `FastRef`'s (refilled by `FastRef.load`, 4 GB mapping kept); the copies are
  refilled from the new state, every page the copies may hold (`old`: the FastRef's dirty bitmap as it stood after the previous
  segment = the previous state's pages + every page stored during it, taken before `load` clears it) zeroed where the new state
  is clean; the round ring, log, flags, statistics and an epoch reset (the epoch makes each expander re-read its round index).
  The child (`_child_fast`) runs `segment(cfg)` in a loop; between segments it waits for "reset" (→ in-place reset, ~30–55 ms:
  payload pickle 5–7 ms, `load`, the page copies) or "stop"; "reset" is also accepted MID-segment (after every published round
  has expanded) because the last segment stops on the parent's side while the drafter is ahead. The parent keeps the drafter and
  its block in `_LIVE_DRAFT` instead of closing it, drains the previous segment's leftover messages, and sends "reset"; no spare
  prespawn or pre-start with a live drafter; the worker's exit stops its kept drafters before unlinking the blocks.
  Defects found on the way (each caught by a run): `shm._name` has a leading slash; `fd_reset` needs the state's address; the
  copies' pages written during the segment are not in the previous state's dirty set (the second segment's draft diverged after
  4 frames — caught by the network's comparison, the run refused); the last segment's "reset" swallowed by the in-segment handler;
  the handler's `True` ("nothing pending") read as a message. Measured (`n1`–`n3`, three runs through one pair, loaded machine):
  every run 110/110, seams equal, hashes `21c76e45…` / `a9101f3f…`, the same drafter pids across the runs, reset 54–62 ms, decode
  28.3–29.4 / start-up 25.2–27.4 fps (the machine's state, not the design, sets these).
* **Gate** `r14tw/live_gate.py`: one served worker, two jobs of two segments each through the same drafter: both jobs accepted
  (110/110, seam equal, recorded hashes), 4 `fastdraft` events = 1 spare + 3 resets, no leaked block → **PROVEN** (cuda:0); the
  control `NS15_LIVE_CTL=1` (stale pages not zeroed) is caught at the reset back to the frame-0 state (job 2 refused) →
  **PROVEN** (at the first reset, the seam at 55, nothing is stale: the frame-55 state holds everything written before). Queued
  for commit `92a5ade31`: the 16-job set + `live-{cuda0,cuda1}` + `live-ctl-cuda1` (`w14ns2d-*`, 19 jobs).
* **Not yet persistent in the worker**: the per-segment verifier buffers (the 172 MB seed-token array, the hash threads' buffers,
  the host's page bytearrays) are still allocated per segment; the window below shows whether the drafter's and the worker
  process's own memory suffice (the mid-run fill said running workers are not touched; a persistent worker's remaining per-segment
  allocations are small, the seed tokens excepted).

**The sixth window (A + B; ≤ 15 min; pause the queue; every run must be accepted, 110/110, recorded hashes).**
```
cd ~/c4_runs/wave14_netspeed_two_workers; PY=~/.pyenv/versions/3.12.6/bin/python3
export PERSIST=1 NS15_LIVE_DRAFT=1                       # every run of this window
NOCHASE=1 SAMPLER=0 ./run.sh P_u1 walk2; NOCHASE=1 SAMPLER=0 ./run.sh P_u2 walk2; NOCHASE=1 SAMPLER=0 ./run.sh P_u3 walk2   # 1 e8d9b910 pair (started by P_u1), three short runs
WB=0,550,1099 NOCHASE=1 SAMPLER=0 ./run.sh P_L1 walk2                                                               # 2 its 1,099-frame run
./run.sh x stop
NOCHASE=1 SAMPLER=0 ./run.sh P_uf1 walk2f; NOCHASE=1 SAMPLER=0 ./run.sh P_uf2 walk2f; NOCHASE=1 SAMPLER=0 ./run.sh P_uf3 walk2f  # 3 a fresh ff751b71 pair, three short runs
WB=0,550,1099 NOCHASE=1 SAMPLER=0 ./run.sh P_L1f walk2f                                                              # 4 its long run
./run.sh x stop
NS12_SEEDPROF=1 NS14_UPLOAD_T=1 NOCHASE=1 SAMPLER=0 ./run.sh P_e1 walk2                                               # 5 a fresh e8d9b910 pair, start-up instrumented
NOCHASE=1 SAMPLER=0 ./run.sh P_e2 walk2                                                                               # 6 and plain
$PY holdmem.py 16 420 & sleep 25; NOCHASE=1 SAMPLER=0 ./run.sh P_p16 walk2                                             # 7 +16 GB resident, SAME workers
$PY holdmem.py 30 300 & sleep 45; NOCHASE=1 SAMPLER=0 ./run.sh P_p46 walk2                                             # 8 +30 GB more (46 GB held), same workers
kill %1 %2 2>/dev/null; sleep 5; NOCHASE=1 SAMPLER=0 ./run.sh P_rel walk2                                              # 9 released, same workers
WB=0,550,1099 NOCHASE=1 SAMPLER=0 ./run.sh P_L2 walk2; WB=0,550,1099 NOCHASE=1 SAMPLER=0 ./run.sh P_L3 walk2           # 10 sustained: the long run twice back to back, same workers
./run.sh x stop
python3 perstep.py P_u1 P_u2 P_u3 P_e1 P_e2 P_p16 P_p46 P_rel P_uf1 P_uf2 P_uf3;  python3 quarters.py P_L1 P_L1f P_L2 P_L3
```
(~10 min.)  Before the window: the machine idle for a few minutes, the queue paused, nothing else resident (the state the fifth
window had).  What each outcome means: (1–3) the persistent pair's rate in the quiet state, to compare with the fresh-worker runs
of the fifth window (37.9–39.0 / 35.8–43.2 fps) — equal → the persistent design costs nothing; (5–6) the per-run start-up through
a persistent pair: decode / with-start-up, the seed-phase marks and the copy's duration — the remaining start-up should be ≈ the
seed phase (0.24 s) + the first frame (0.13 s) + the reset (0.05 s); (7–8) **the decision**: with 16 and 46 GB held resident, the
SAME workers' fps and per-step host costs against P_e1–P_e2 — unchanged (±1 fps, segment 1 decode ≈ 9 ms per million steps) →
"workers started on a quiet machine keep N fps whatever is loaded afterwards"; dropping to ≈ 12 ms per million steps → the lever
also reaches running workers' per-segment allocations (the 172 MB seed tokens, the verifier's buffers: the next fix), and (9)
says how fast the state recovers; (10) the sustained rate per quarter (`quarters.py`): flat → no drift over 2 × 25 s back to back;
declining quarters → something accumulates (the drafter's log ring, the verifier's state) and (4)–(10) locate it.
**How a realtime session would start them**: the session's driver (whatever launches `fast_segments --serve` today) starts the
pair once, as the FIRST thing on the machine — queue paused, no other session resident, after a pause of a few minutes (every
window's first run after a pause is the fastest) — with `PERSIST=1 NS15_LIVE_DRAFT=1 ./run.sh x start` (`start` brings the
e8d9b910 pair up idle; `startf` for ff751b71), checks it with one short run (≥ 35 fps expected), and keeps it for the whole
session (`./run.sh x stop` at the end).  **Is the start state deterministic?**  Not shown.  What is measured: the first runs after
a pause are the fastest and successive runs in a tight-memory window decline; 16 GB resident at start costs 6–7 fps; running
workers are not slowed by memory filled later (the mid-run fill); huge pages are not it; neither core set, GPU, worker index nor
segment.  What is not: which physical pages the fast state has, nor a way to reset the allocator to it without a reboot (dropping
caches and compacting memory need root; the owner could try `sync; echo 3 > /proc/sys/vm/drop_caches; echo 1 >
/proc/sys/vm/compact_memory` before a session — untested).  The window's (7)–(9) decide whether the start state even matters once
the pair runs.

## 25. The sixth window: the decision; the hang and its fix; sustained gate (15:30–16:00)

* **The decision** (coordinator's window 15:14–15:30, queue frozen, other session's stages exited 15:13:36, 100 s idle): through ONE
  persistent pair started quiet (P_e1's, e8d9b910) — P_e1 39.35 / 36.44, P_e2 39.07 / 36.45; 16 GB held: P_p16 39.30 / 36.48; 35 GB
  held: P_p46 39.53 / 35.87; released: P_rel 39.85 / 37.05; then the 1,099-frame run through the same pair P_L2 53.62 / 53.08. Fresh
  workers started under 16 GB (fifth window): 31.75. **Workers started quiet keep their speed whatever is loaded afterwards.** The pairs in
  the quiet state: e8d9b910 P_u1–3 36.47 / 34.19 (a pair's first run), 39.67 / 37.08, 38.72 / 36.42, long 52.50 / 52.06; ff751b71
  P_uf1–3 38.98 / 35.85, 42.38 / 39.06, 43.52 / 40.48, long 58.82 / 58.15 → the stretch (35 with start-up) met in five of six short runs
  on e8d9b910 and six of six on ff751b71. Start-up through a pair (`startup.py`): 0.20–0.28 s per run = seed phase 0.15–0.18 s (ckpt
  0.05, prefix 0.04, seed tokens 0.03, device copies 0.003, seed feed 0.04–0.05; the drafter's reset inside) + first frame 0.13–0.16 s +
  seam 0.02 s; H2D copy 2.3–2.5 ms per chunk.
* **The hang** (P_L3, the second long run back to back): the drafter child in a futex wait, its parent in `outq.get()`, the tool waiting
  forever. Cause: the mid-segment reset waited with `fd_wait(0, r_pub)` — by round index over the 16,384-slot ring — satisfiable only
  while the drafter had published fewer rounds than that (short runs: yes; after a 70,000-round long run: never). Fix: `fd_sync` (every
  expander has consumed every published round). Also: `fast_segments --job-timeout` (default 900 s; the job is reported failed and a result
  written), `runs15.sh` returns non-zero and stops the pair when a run has no accepted result, `stop_workers` escalates SIGTERM → SIGKILL and
  removes unmapped blocks, `run.sh` exits with the runner's status.
* **Sustained gate** `live_gate.py --long`: two 1,099-frame jobs back to back through one worker (cuda:0, loaded machine): **PROVEN** —
  both jobs 1099/1099, seams equal, per-quarter fps 27.4 / 31.9 (job 1) and 27.1 / 31.6 (job 2) per segment, 3 resets, no leaked block.
* Gates: commit `92a5ade31` (`w14ns2d-*`): 18 / 18 landed PROVEN (live gate both GPUs + control). Commit `52ff7f48e` (fix + timeouts +
  stop escalation; `w14ns2e-*`, 21 jobs incl. `live-long-{cuda0,cuda1}`): queued.
* Docs: `FRAMES_DOOM_FAITHFUL.md` §3.32, `FEATURE_MATRIX.md` §3.1 row / caveat / §5, `TODO` bullet + known limits, from these numbers.
* End to end through the harness after the fix: `WB=0,550,1099 PERSIST=1 NS15_LIVE_DRAFT=1 ./run.sh QL1 walk2; ... QL2 walk2` (two long
  runs back to back through one pair, both workers, the gate job sharing the GPUs): both accepted 1099/1099, seams equal, no hang, no
  leaked block after `stop`.
