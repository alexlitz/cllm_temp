# Doom on llmvm-fp64: a checkpoint-parallel draft (compiled mirror), and measured interactivity

*[draft — AI-written, pending review]*

Branch `perf/doom-mirror-draft` (worktree `~/c4_wt/doom-mirror`, off `minflop-canonical` `d5994828`).
Code: `c4_release/analysis/doom_realtime/` (new: `aot/gen_mirror.py`, `src/mirror.rs`,
`src/bin/doom_play.rs`, `gates/tamper_mirror.py`; opt-in flags in `doom_rt` / `doom_gpu`; one
untrusted helper in `src/draft.rs`). Results: `c4_release/analysis/doom_realtime/results/mirror/`.
No verifier, rule or package code changed. No package weight changed. Nothing deployed.

**Conditions.** Same shared 64-CPU host as DOOM_REALTIME_CANONICAL.md / DOOM_GPU_VERIFIER.md,
but lighter: load average 24–33 during these runs (75–161 in the earlier docs). The box now has
62 GB RAM. All runs of one process stayed under 5 GiB RSS (each JSON records it; GiB =
2^30 bytes) unless a row says otherwise. GPU 1 (RTX A5000) was nearly idle (fp64
calibration 115–163 GFLOP/s). "fps" = **verified** frames per second, frames 1..N over the
wall time from frame 0 to frame N; a frame counts only after every step that produced it was
accepted by the fp64 step under C0–C7. Rates vary ~2× between runs on this host, so tables
list every run (interleaved series). Nothing is projected; the derived figures are labelled
*derived*.

> **Label for every fps / steps-per-second number in this document:** *port verifier (step_sel,
> flat memory; equal to the package by battery, not the network computation).* The verifier
> behind these numbers is the Rust/CUDA port of the fp64 state-vector step. It evaluates only
> the selected candidate (step_sel / conv), on flat byte memory with driver-side I/O. It is
> gated equal to the package's step by sampled port batteries. It is **not** the network
> (every candidate + one-hot commit, CAM / attention reads over the write log, shipped cells).
> §12 measures what step_all (every candidate) costs in the same harness. The draft side is
> verifier-agnostic and plugs into any backend (§12.2): the mirror, dirty-page checkpoints,
> C1′, scheduler and interactivity harness.

## 1. Answer

- **The sequential-draft bound is removed.** The draft is now a fast sequential pass that
  emits only round checkpoints, plus parallel expanders that rebuild the per-step proposals.
  The fast pass is a compiled C "mirror" of the translated E1M1 program (894,559 instructions).
  It runs on the machine's flat memory with the same step counting and the same I/O seam, and
  records nothing per step.
  - Alone: **1,130–1,166M steps/s, 18.3–19.4 ms per E1M1 frame** (3 runs). The AOT draft
    in the same series: 535–602M steps/s, 33.0–38.1 ms per frame.
  - Inside the pipeline the fast pass is busy 0.6–0.9 s per 434.6M steps (12 frames), against
    3.4–4.6 s for the AOT draft thread. It is no longer the bound.
- **The draft stays untrusted, and the verifier and orchestrator are unchanged.** Every
  expanded round is the same `Round` message the sequential draft sends.
  - Gates: per-step proposals == the interpreter draft == the AOT draft over all 434,634,752
    steps of 12 E1M1 frames (sha256 `1df7a8da…`); round-boundary digest identical (`2d3f7aa6…`).
  - Tampers: 7/7 orchestrator tampers + 4/4 checkpoint lies rejected at the predicted check
    and prefix; 2/2 honest windows accepted.
- **CPU end to end (12 E1M1 frames, 12/12 == committed in every run).**
  - AOT draft, 12 verifier threads, draft pinned: 10.89 / 10.95 fps. The draft thread runs
    ~200M steps/s inside the pipeline and is the bound. Unpinned: 5.37–6.56 fps.
  - Parallel draft, 10 verifier threads + 2 expanders, pinned, expanders writing proposals
    locally: **14.37 / 14.40 / 16.03 / 16.57 fps**; 275–317M accepted steps/s in steady
    gameplay (frames 1–11).
  - With 9 verifier threads, 200-frame keyboard runs gave 12.3–15.7 fps (§5).
- **Where the bound is now.**
  - CPU: the fp64 verifier threads. A 5 GiB RSS cap allows ~10 of them next to the draft (each
    holds a ~270 MB copy of Doom's memory), and they run at ~25–28M steps/s each.
  - GPU: the GPU verifier thread itself (kernel + host staging, ~85–100M accepted steps/s on
    one A5000). The new draft does not raise GPU-only fps (§4.3).
  - *Derived:* 20 fps needs 382M accepted steps/s, i.e. ~14 verifier threads at the measured
    rate, which does not fit the memory cap in one process.
- **Interactivity (measured with live key events, §5).** With the fast draft, lock-step input
  ("wait for input each tic", lead 0) costs little throughput, because one frame (73 rounds) is
  already enough parallel work for the verifiers.
  - 200-frame runs, lock-step: **input → verified-frame latency p50 110–127 ms, p90 ≈ 150 ms,
    max ≤ 201 ms** at 12.4–13.3 fps.
  - Lead 1: p50 ≈ 156 ms, max ≈ 200 ms, at the full rate of 15.6 fps.
  - Free-running (≈ 2 frames ahead, the web page's rule): p50 ≈ 217 ms at 14.5–15.4 fps.
  - Speculating "keys unchanged" with rollback (verifier undo + draft restore) is gated
    correct: 26/26 frames with 8 rollbacks. It did **not** beat lock-step: at ~1 key change/s
    13.6 fps and p50 135 ms, at ~4/s 12.3 fps and p50 155 ms.
  - Recommended: lead 1, no speculation (§5.4).

## 2. What was built

| piece | file | trusted? | what it is |
|---|---|---|---|
| mirror generator | `aot/gen_mirror.py` → C → `libmir_e1m1.so` | **no** | The translated stream compiled to C, as the AOT draft, but labels only at basic-block leaders (15,984). The step budget is charged once per block, not per step; a block that does not fit returns and the Rust one-step interpreter finishes the round exactly. There is no per-step record. PUTCHAR runs in C into a byte buffer, which Rust replays through `DoomIO::putchar_byte` in order before any other I/O step. Word-granular store set per **round**. Exits before any side effect of a step it does not execute. `-O2`, 224 chunks of 4,000 instructions (~19 CPU-min of gcc). |
| fast pass | `src/mirror.rs` `FastPass` | **no** | Runs the mirror plus a one-step interpreter with `draft.rs` semantics (I/O, halt, out-of-range pc, the input wait). Per round it emits a `Checkpoint`: start registers + seam state, step count, the round's store set with end values, end registers, halt / input-wait flags. Stops at exactly the steps `Draft::run_round` stops at. |
| expanders | `src/mirror.rs` `Expander` | **no** | E threads, each with its own draft memory. The owner of round r resumes the ordinary recording draft (`draft.rs` + AOT library) at the checkpoint and produces the ordinary `Round`. For every other round it applies the checkpoint's store set. Options: `--local-states` (proposals written to a core-local buffer, then copied out with non-temporal stores), `--mirror-ext-cache` (seam-string cache, invalidated at every resume). |
| reorder + flow control | `src/mirror.rs` `spawn` | no | Rounds go to the consumer in order, one token per round as before. |
| pipeline flags | `doom_rt --mirror LIB --expanders E`, `doom_gpu --mirror …` | scheduling | Replace the sequential draft thread. The orchestrator code path (C2 chaining, delta composition, in-order acceptance, tampers) is unchanged. |
| checkpoint lies | `--ckpt-tamper ckreg@R|ckmem@R`, `--no-expander-check` | negative controls | Wrong checkpoint SP; corrupted checkpoint store set. |
| interactive driver | `src/bin/doom_play.rs` | orchestrator: yes; draft: no | E1M1 in keys mode with a live key-event thread, a commit-lead policy and optional speculation with rollback (§5). |
| draft helper | `src/draft.rs` `invalidate_ext_cache()` | no | Lets an expander resume with a replaced I/O state. |

**Why this is sound with no new trusted code in `doom_rt` / `doom_gpu`.**
- The fast pass, the expanders and the reorder stage are all draft. The orchestrator receives
  the same `Round` messages as from the sequential draft, and chains, composes and accepts them
  exactly as before.
- A wrong checkpoint (start state or store set) can only make an expanded round wrong. The
  verifier then rejects it: C2 seeding plus C1 catch a wrong start, and C1/C3 catch wrong
  memory. Both cases are tamper-gated (§3).

**Composition with `perf/doom-realtime-2`** (2 GPUs, mx macro-instruction machine,
mixed-precision machine).
- The parallel draft is verifier-agnostic: it feeds `doom_gpu`'s N-GPU path unchanged.
- For the mx machine, `gen_mirror.py`'s `step_code` and `FastPass::one` need mx's fused-op
  semantics, which are already written for their AOT and Rust draft. The expanders run their
  draft as is.
- Fewer steps per frame (19.09M → 6.24M) cut the fast pass's work by the same ratio.

## 3. Gates (all PASS)

| gate | what | result | file |
|---|---|---|---|
| fast pass == sequential draft at every round boundary | digest of (start regs, seam state, n, store set composed last-writer-wins and sorted) per round, `--boundary-hash` | title boot→HALT 97,552,051 steps and E1M1 260M steps (Rust fast pass), E1M1 12 frames (C mirror): **digests equal** (`587668f9…`, `dbe57d32…`, `2d3f7aa6…`) | `results/mirror/fast_only_e1m1_12f_r*.json`, `hash_*.json` |
| per-step proposals | sha256 of all 4 × 434,634,752 proposed register words: interpreter draft, AOT draft, parallel draft (mirror + 3 AOT expanders, `--self-check`: every expanded round's composed store set == its checkpoint's) | **all `1df7a8da…`**; stdout `8186dc3c…`; 12/12 frames == committed | `results/mirror/hash_interp.json`, `hash_aot.json`, `hash_par_mir_aot.json` |
| tampers | `gates/tamper_mirror.py`: the 7 tampers of `tamper_native.py` with the parallel draft (title with the Rust fast pass, E1M1 with the mirror); `ckreg@5` (checkpoint SP ^= 0x100) and `ckmem@3` (round 3's checkpoint store set ^= 1) on title and E1M1; 2 honest 3M windows | **11/11 rejected as predicted** (ckreg: C1 at step 0 of round 5, 5 × 262,144 accepted; ckmem: C1 in round 4, rounds ≤ 3 accepted); honest accepted in full | `results/mirror/tamper_mirror.json` |
| keys mode through the parallel draft | `doom_play --events script` (the committed 26-frame batches committed through the keys path) | lead inf and lead 0: **12/12 == committed** | `results/mirror/play_script_lead{inf,0}.json` |
| speculation with rollback | `doom_play --events script --lead 0 --speculate`: every scripted key change is a misspeculation | **26/26 == committed** after 8 rollbacks + 17 confirmations (3 runs) | `results/mirror/play_script_lead0_spec*.json` |
| tampers through the speculative keys pipeline | `doom_play --lead 0 --speculate --events script --tamper reg@250000000 / mem@250000000 / inbyte@250000000 / memnew@300000000` | **4/4 rejected**: C1 at 250,000,000; C3_seam_mem at the segment end 250,003,155; C3_seam_io at 249,994,963; C3_seam_mem at 300,003,855 | `results/mirror/play_tamper_*.json` |
| tampers, final options | `tamper_mirror.py` again with `MIRROR_EXTRA="--local-states --mirror-ext-cache"` and AOT expanders | **11/11 + 2/2** | `results/mirror/tamper_mirror_local_aot.json` |
| CUDA library rebuilt here | `gpu_battery` on 200,000 package cases (regenerated) + DIV/MOD 2,016,640, `libgpu_verify.so` built with nvcc 13.2 (`NVCC_CCBIN=/usr/bin/g++-14`; gcc 16 headers do not compile under nvcc 13.2) | step_all/sel/conv **0/0/0 vs package, 0 bit diffs vs Rust**; DIV/MOD 0 | `results/mirror/gate_gpu_battery_rebuild.json` |
| Rust port battery | `port_battery`, same cases | 0 / 0; DIV/MOD 0 | (stdout, §8) |
| every e2e run | CPU, GPU, keys | 12/12 (or 26/26) == committed in every completed 12-frame run, no rejection | `results/mirror/series_*` |

Batteries are sampled BATTERY evidence, not proofs. No proof job was submitted.

## 4. Rates (measured)

### 4.1 The draft alone (E1M1 12 frames, 434.6M steps, interleaved, load 24)

| draft | steps/s (3 runs) | ms per frame after frame 0 | file |
|---|---|---|---|
| **mirror fast pass** (checkpoints only) | **1,130 / 1,160 / 1,166M** | **18.3 / 18.8 / 19.4** | `results/mirror/series_alone/fast_r*.json` |
| AOT draft (per-step proposals) | 535 / 563 / 602M | 33.0 / 33.2 / 38.1 | `series_alone/aot_r*.json` |
| parallel draft, fast pass + 2 AOT expanders (no `--local-states`), no verifier | 232 / 245 / 245M | 36.0 / 40.9 / 45.5 | `series_alone/par_e2_r*.json` |

Notes.
- The earlier docs' 212–313M steps/s for the AOT draft were measured at load 75–161.
- The first fast-pass runs here (558–575M steps/s, `fast_only_e1m1_12f_r*.json`) included
  the boundary digest (sha256 per round). That is not part of the draft.
- The expanders' rate alone is not the in-pipeline rate. See 4.2.

### 4.2 CPU end to end (`doom_rt`, E1M1 12 frames from boot; 12/12 == committed in every run)

*All fps numbers in this section: port verifier (step_sel, flat memory; equal to the package by battery, not the network computation).*

| configuration | verified fps (runs) | first frame s | accepted steps/s (whole run) | max RSS GiB |
|---|---|---|---|---|
| AOT draft, 12 verifier threads, in-flight 128 | 5.37 / 6.28 / 6.56 | 2.6–2.8 | 92–100M | 3.92 |
| AOT draft, 12 verifier threads, draft pinned (cpu 63), verifiers off it | 10.89 / 10.95 | 1.7 | 158–160M | 3.93 |
| parallel draft, W10 + E2, in-flight 64 | 7.54 / 8.56 / 9.12 | 2.4–3.0 | 97–117M | 4.82 |
| + fast pass pinned (cpu 63), expanders 61–62, verifiers off them | 9.07 / 9.37 / 9.82 / 10.73 / 11.72 | 2.0–2.4 | 122–148M | 4.84 |
| **+ `--local-states`** | **14.37 / 14.40 / 16.03 / 16.57** | 1.3–2.7 | 126–221M | 4.85 |

Files: `results/mirror/series_cpu/`.

Where the time goes (these runs):
- Fast pass: busy 0.6–0.8 s of a 3.4 s run.
- Expanders: busy 3.1–3.3 s with `--local-states`, 4.0–5.7 s without. Without it, every
  recycled 4 MB proposal buffer was last read by a verifier on another core, so writing it
  costs a cross-core line transfer per 64 B. The AOT draft thread pays the same cost inside
  the pipeline: 115–127M steps/s against 535–602M alone.
- Verifiers: 12–14 s busy. In frames 1–11 of the 14.4 and 16.6 fps runs the pipeline accepted
  275M and 317M steps/s, 27–32M per verifier thread. That is the single-thread verifier rate,
  so the **verifiers are the bound**.
- The pinned AOT run is draft-bound: 10.9 fps × 19.1M ≈ 208M steps/s, about the AOT thread's
  rate inside the pipeline (draft busy 2.2 s of 3.4 s).
- *Derived:* 20 fps = 382M steps/s ≈ 14 verifier threads at that rate. With the fast pass
  and 2 expanders that is ~17 memory copies ≈ 5.6 GB, above the 5 GiB cap for one process.

### 4.3 GPU end to end (`doom_gpu`, GPU 1, E1M1 12 frames; 12/12 == committed in every run)

*All fps numbers in this section: port verifier (step_sel, flat memory; equal to the package by battery, not the network computation).*

| configuration | verified fps (runs) | GPU kernel s | GPU host staging s | draft / expand busy s |
|---|---|---|---|---|
| AOT draft, GPU only (K 1024 S 128) | 6.82 / 6.97 / 5.74 / 4.18 | 2.6–3.5 | 2.7–4.1 | 2.9–5.7 |
| parallel draft E3–E4, GPU only (`--local-states`, E4 with `--mirror-ext-cache`) | 5.14 / 6.01 / 6.81 / 5.04 | 2.7–3.6 | 2.9–4.1 | 0.8–1.1 / 5.0–7.2 |
| AOT draft, GPU + 8 CPU verifier threads | 7.31 / 7.05 | 0.2 (GPU took ~0 steps) | 0.2 | 3.1–3.3 |
| parallel draft E2, GPU + 8 CPU threads | 5.50 / 5.15 (**RSS 5.28 GB decimal = 4.92 GiB, at the cap**) | 2.1 | 1.9–2.1 | 0.6 / 3.6–4.2 |

Files: `results/mirror/series_gpu/`.
- GPU only: the GPU verifier thread (kernel + host-side staging, run one after the other per
  batch) accepts ~85–100M steps/s. That thread is the bound with either draft. The GPU-shaped
  rounds (K 1024) cost the expanders 8× more seam strings per step.
- The 2-GPU and staging work on `perf/doom-realtime-2` is what moves this. Not duplicated
  here.

## 5. Interactivity (measured with live key events)

### 5.1 How it was measured

- **Input model.** `doom_play` runs E1M1 in keys mode: the deployed page's keyboard-mode
  rules (`web/pipeline.js`), on the native pipeline with the parallel draft.
  - Doom reads one input batch per tic: after frame line k the host owes batch k, and the next
    fd-0 READ needs it.
  - A key-event thread starts when frame 0 is verified. It sends key changes (press/release of
    →, ←, ↑, FIRE) at exponential intervals: mean 250 ms ("busy player", ~4 changes/s) or
    1000 ms.
  - The trusted orchestrator **commits** batch k = every key event received and not yet
    committed. The verifiers and the draft get the same committed batch.
- **Latency of an event.** From its arrival to the wall time at which frame k, the first frame
  computed after the READ of its batch k, is VERIFIED.
- **Policies.**
  - `--lead D`: commit batch k once frames 0..k−1−D are verified, so the draft runs at most D
    frames ahead of the display. D = 0 is lock-step ("wait for input each tic"). `inf`
    commits as soon as the draft asks, as the deployed page does; the in-flight window limits
    it, here to ~2 frames.
  - `--speculate`: while batch k is uncommitted, the draft AND the verifiers go on with the
    speculative batch "keys unchanged".
    - When batch k is committed (lead rule) and is equal, the speculative rounds are accepted.
    - Otherwise, **rollback**. Every verifier restores the old bytes it kept before each
      speculative apply or verify (an accepted round changes memory only at its claimed
      addresses, by C3). Queued messages of the discarded branch are skipped. The draft
      restores its boundary snapshot, with memory values read back from a verifier. Then
      everything after the READ is drafted and verified again.
    - A speculative round is never accepted before its batch is committed equal. A discarded
      speculative round that FAILED verification stops the run.
- Setup: 9 verifier threads, 2 expanders, pinned, `--local-states`, in-flight 128 rounds
  (33.5M steps ≈ 1.75 frames), 200 frames per run.

### 5.2 Results

*All fps numbers in this section: port verifier (step_sel, flat memory; equal to the package by battery, not the network computation).*

**200 frames per run** (`results/mirror/series_play_200f/`; events seeded `poisson:MEAN:3`).
Every run: 200 frames, no rejection. Max RSS of the same configuration in the 80-frame
series: 4.54–4.84 GiB.

| policy | key changes | verified fps | latency p50 / p90 / p99 / max (ms), n events | frame period p50 / p90 (ms) | draft stalled for input (s) | speculation: rollbacks / confirmed; rounds discarded (drafted / sent to verifiers); verifier CPU discarded |
|---|---|---|---|---|---|---|
| lead 0 (lock-step) | ~4/s | 12.41 | **127 / 152 / 179 / 201**, 71 | 79 / 93 | 11.2 | — |
| lead 0 (lock-step) | ~1/s | 13.32 | **110 / 149 / 150 / 150**, 15 | 74 / 83 | 10.8 | — |
| lead 1 | ~4/s | **15.56** | 157 / 189 / 201 / 202, 60 | 62 / 72 | 6.9 | — |
| lead 1 | ~1/s | **15.70** | 156 / 183 / 196 / 196, 14 | 63 / 69 | 7.3 | — |
| lead inf (≈2 frames, window-limited) | ~4/s | 15.35 | 216 / 236 / 255 / 256, 61 | 64 / 71 | 0 | — |
| lead inf | ~1/s | 14.50 | 218 / 252 / 260 / 260, 14 | 68 / 81 | 0 | — |
| lead 0 + speculate | ~4/s | 12.35 | 155 / 208 / 227 / 248, 71 | 70 / 117 | 0 | 61 / 138; 7,767 / 1,099; 4.3 s of 124 s |
| lead 0 + speculate | ~1/s | 13.55 | 135 / 182 / 186 / 186, 14 | 71 / 86 | 0 | 14 / 185; 1,777 / 315; 1.1 s of 125 s |

**Shorter runs** (80 frames, seeds 1–2, same setup; `results/mirror/series_play_80f/`; they show
the run-to-run spread):
- lead 0: 11.2 / 8.0 fps, p50 125 / 191 ms (~4/s); 10.2 / 11.6 fps, p50 132 / 138 ms (~1/s);
- lead 1: 13.7 / 14.2 fps, p50 200 / 168 ms;
- lead inf: 11.6–15.5 fps, p50 223–336 ms (10 runs);
- speculate, lead 0, ~4/s: 7.8–13.1 fps, p50 137–277 ms. Before the expanders learned to skip
  the discarded branch: 7.8–8.6 fps.
- speculate, lead 0, ~1/s: 13.0 / 11.8 fps, p50 125 / 178 ms.

### 5.3 Answers to (a)–(d)

**(a) Input → verified-frame latency.**
- Lock-step (lead 0): p50 110–127 ms, p90 ≈ 150 ms, max 150–201 ms at 12.4–13.3 fps.
- Lead 1: p50 ≈ 156 ms, max ≈ 200 ms at 15.6 fps.
- Free-running (the deployed page's rule, here ≈ 2 frames ahead): p50 ≈ 217 ms, max ≈ 260 ms.
- Every policy's latency is about (wait for the next commit, 0–1 frame period) + (lead + 1)
  frame periods. The draft no longer adds a term: it drafts a frame in ~19 ms and runs far
  ahead of the verifiers.

**(b) How far ahead must the pipeline run, and what is thrown away.**
- With the fast draft, one frame is 73 rounds of 262K steps, enough parallel work for 9
  verifier threads. Lock-step (0 frames ahead) still reached **~80–85%** of the free-running
  fps (12.4–13.3 vs 14.5–15.4).
- One frame ahead (lead 1) reached the full free-running rate (15.6).
- Without speculation nothing is thrown away when a key changes: the event simply waits for
  the next commit. The cost of lock-step is the per-frame pipeline drain: the draft stalled
  11 s of 18 s waiting for input.
- With speculation, each misspeculated batch threw away about the whole in-flight window of
  draft work: 7,767 rounds / 61 rollbacks ≈ 127 rounds ≈ 33M steps ≈ 1.7 frames. It also
  threw away ~18 rounds already sent to verifiers (≈ 70 ms of verifier CPU per rollback;
  3.5% of all verifier CPU at ~4 changes/s).

**(c) Speculating "keys unchanged" with rollback vs waiting each tic.**
- Measured, it did not beat lock-step:
  - ~1 change/s: 13.55 vs 13.32 fps, p50 135 vs 110 ms;
  - ~4 changes/s: 12.35 vs 12.41 fps, p50 155 vs 127 ms, with a longer tail (p90 208 vs 152 ms).
- Each rollback costs a round trip (verifier undo → read-back → draft restore → refill),
  plus the queued branch the expanders must skip.
- What speculation can save is the per-frame drain, and lock-step already loses only ~15% of
  throughput. Lead 1 recovers that 15% with ~30–45 ms more latency and no rollback machinery.

**(d) In-flight window depth needed.**
- For throughput: ~1 frame (19.1M steps ≈ 73 rounds). The in-flight per-step proposals cost
  16 bytes per step: **≈ 305 MB of RSS per frame of lead**. That is the memory price of a
  deeper window.
- For latency: as shallow as possible; each frame of lead adds one frame period (~65 ms).

### 5.4 Recommended configuration

- **Playable: `--lead 1`, speculation off.** Fast-pass mirror + 2 expanders
  (`--local-states`, pinned), 9–10 fp64 verifier threads, in-flight ≥ 1 frame (here 128 rounds).
  Measured 15.6 verified fps, input latency p50 ≈ 156 ms, max ≈ 200 ms.
- **Lowest latency: `--lead 0`.** p50 110–127 ms, max ≤ 201 ms, at 12.4–13.3 fps.
- **Not recommended:** free-running (+60 ms latency for no fps gain) and speculation (no gain
  at these key rates; more code on the trusted side: undo records, read-back).
- For comparison: Doom's native tic is 28.6 ms (35 Hz). These latencies are 4–7 tics, the
  range of a slow display pipeline rather than of a turn-based loop. *Derived:* reaching
  native feel needs the frame period itself to drop (§6.1).

## 6. What remains, and why

1. **Realtime (20 fps) is not reached.** The best measured run is 14.4 fps with CPU verifiers,
   which are now the bound. *Derived:* about 14 verifier threads are needed at the measured
   ~27M steps/s each; they do not fit next to the draft under the 5 GiB RSS cap in one
   process. The paths are fewer steps per frame (the mx machine on `perf/doom-realtime-2`:
   19.09M → 6.24M steps/frame), cheaper verifier steps, or verifier memory shared across
   threads. None of these was attempted here.
2. **The GPU path is bound by its own verifier thread** (kernel + staging, ~85–100M accepted
   steps/s on one A5000), not by the draft.
3. **A speculation hang was found and fixed.** One speculative run stalled. A tamper run then
   reproduced it, and the 20 s watchdog (which stops the run; a stop is never an acceptance)
   printed the state.
   - Cause: the draft's input request can reach the orchestrator after the round that ends at
     the READ, because the fast pass first waits for a flow-control token. That boundary was
     then never recorded.
   - Fix: boundaries are now recorded for every input wait.
   - The interactivity series of §5 ran before the fix. Its speculative runs all completed;
     the fix only changes runs that would have stalled.
4. **No title mirror library was built.** Title runs use the Rust fast pass (`--mirror none`),
   which has the same parallel structure.
5. **Memory per verifier.** Each verifier and expander holds its own ~270 MB copy of Doom's
   memory. That, not CPU count, capped the thread counts here.
6. **The mirror is not used in the browser build** (wasm). Not attempted.

## 7. Commits

On `perf/doom-mirror-draft`: `f419b08c9`, `892516503`, `e7b8cd51d`, `bed620fc3`, `f0c9c9b88`, `c10284e99`, `853cc6c2d`, `c687b093e`, `2a40dde67`, and the commit that adds this list.

## 8. Rerun

```
cd c4_release/analysis/doom_realtime
GCCLIB=$(dirname "$(ls /usr/lib/gcc/*/*/libgcc_s.so | tail -1)")
CARGO_TARGET_DIR=/tmp/doom_mirror_target RUSTFLAGS="-C target-cpu=native -L $GCCLIB" cargo build --release
NVCC_CCBIN=/usr/bin/g++-14 GPU_OUT=/tmp/doom_mirror_target/libgpu_verify.so sh gpu/build_gpu.sh
B=/tmp/doom_mirror_target/release
$B/doom_rt --mode e1m1 --dump-prog /tmp/mirror_e1m1/prog.bin
python3 aot/gen_mirror.py /tmp/mirror_e1m1/prog.bin /tmp/mirror_e1m1/msrc     # then gcc -O2 -fPIC each mir_*.c, gcc -shared
aot/build_aot.sh e1m1                                                         # the recording AOT draft (expanders)
M=/tmp/mirror_e1m1/libmir_e1m1.so; A=/tmp/aot_e1m1/libaot_e1m1.so
$B/doom_rt --mode e1m1 --draft-only --fast-only --mirror $M --frames 12        # fast pass alone
$B/doom_rt --mode e1m1 --draft-only --mirror $M --aot $A --expanders 3 --self-check --hash-states --boundary-hash --frames 12
$B/doom_rt --mode e1m1 --frames 12 --workers 10 --mirror $M --aot $A --expanders 2 --inflight 64 \
    --pin-draft 63 --expander-cpus 61,62 --verifier-cpus 0-28,32-60 --local-states --json e.json
$B/doom_gpu --mode e1m1 --frames 12 --lib /tmp/doom_mirror_target/libgpu_verify.so --gpu 1 --mirror $M --aot $A --expanders 3 --local-states
DOOM_RT=$B/doom_rt python3 gates/tamper_mirror.py $M
$B/doom_play --mirror $M --aot $A --workers 9 --expanders 2 --local-states --pin-draft 63 --expander-cpus 61,62 \
    --verifier-cpus 0-28,32-60 --inflight 128 --frames 200 --lead 0 [--speculate] --events poisson:250:3 --json p.json
$B/doom_play ... --frames 26 --lead 0 --speculate --events script          # rollback gate: 26/26 == committed
```

## 10. Follow-ups (2026-12-17, after the merge; RSS cap raised to 10 GiB for this process)

*[draft — AI-written, pending review]*

### 10.1 The ~270 MB per verifier was an allocator bug, not Doom's memory (fixed)

- **Measured:** through 12 E1M1 frames Doom writes **859 distinct 4 KiB pages (3.4 MB)**. 150
  of them are written after frame 0, and 140 of those were also written during boot
  (`--page-stats`, `results/mirror/pagestats.txt`).
- **Cause:** `mem::zeroed_region` used `std::alloc::alloc_zeroed` with 4096-byte alignment.
  On glibc that is `aligned_alloc` + memset, so it touched all 269 MB of every verifier's (and
  every draft's) flat array.
- **Fix:** an anonymous private `mmap` (kernel zero-fill on first touch). Same contents, so no
  copy-on-write scheme is needed; threads now scale.
  - The W10+E2 pipeline went from **4.84 GiB to 0.66 GiB** RSS.
  - The first verified frame now arrives at 0.6–0.9 s instead of 1.9–2.7 s.
- **Re-gated:** `tamper_mirror.py` 11/11 + 2/2; title boot→HALT gate PASS; E1M1 12/12 and
  26/26.
- This touches trusted code, but only the allocation; the wasm path is unchanged.

### 10.2 More verifier threads (E1M1 26 frames, 26/26 == committed in every run; `results/mirror/scale/`)

*All fps numbers in this section: port verifier (step_sel, flat memory; equal to the package by battery, not the network computation).*

All runs: pinned, `--local-states`.

| configuration | verified fps median (range), 3 runs | steady accepted steps/s | max RSS GiB | load |
|---|---|---|---|---|
| W10 + E2 | 17.38 (13.67–17.61) | 262–338M | 0.83 | 21–23 |
| W14 + E2 | 16.94 (13.37–19.62) | 256–376M | 0.86 | 22–24 |
| **W16 + E3** | **20.23 (19.12–20.33)** | 367–390M | 1.16 | 22–24 |
| W20 + E3 | 19.34 (17.85–20.02) | 342–384M | 1.27 | 22–25 |
| W16 + E4 / W20 + E5 / W24 + E6 (next series, load 25–31) | 16.43 / 16.19 / 14.38 | 252–331M | 1.2–1.8 | 25–31 |
| interleaved at load 29–31: W14+E3 / W16+E3 / W16+E4 / W20+E3 | 18.25 / 18.02 / 18.79 / 18.86 (range 16.8–20.9) | 322–402M | 1.0–1.2 | 29–31 |

- **20 verified fps was reached:** W16+E3 median 20.23 at load 21–24. At load 29–31, every
  configuration from W14 to W20 sits at 18–19 fps median.
- **Where the bound is:** the host's free cores.
  - Total verifier CPU per run is fixed (~26–28 s for 704M steps), and wall time stops
    shrinking past ~14 verifier threads.
  - With 20 verifiers only ~13 run at a time. The other users' load (21–31 runnable threads)
    plus ours exceeds the 32 physical cores, so threads share SMT siblings.
  - More expanders made it worse (E4–E6).
  - *Derived:* more fps on this host needs cheaper steps (mx, below) or an idle host, not more
    threads.

### 10.3 Interactivity re-run after the hang fix (and the allocator fix)

*All fps numbers in this section: port verifier (step_sel, flat memory; equal to the package by battery, not the network computation).*

Setup: W16 + E3, 200 frames, seeds 3 and 4, load 29–34 (`results/mirror/series_play_200f_postfix/`).

| policy | key changes | verified fps | latency p50 / p90 / max ms |
|---|---|---|---|
| **lead 1** (recommended) | ~1/s | **20.66 / 20.76** | 112–117 / 133–137 / 141–143 |
| lead 1 | ~4/s | 13.79 / 15.06 | 163–178 / 209–216 / 233–264 |
| lead 0 (lock-step) | ~1/s | 10.81 / 14.64 | 110–140 / 134–184 / 140–195 |
| lead 0 (lock-step) | ~4/s | 11.70 / 10.59 | 136–139 / 164–185 / 198–200 |

- No hang and no rejection in any run.
- At ~4 key changes/s the frames themselves cost more: the player moves and fires, so frames
  are longer.

### 10.4 GPU + CPU hybrid: why it got slower with the new draft (`results/mirror/hybrid/`)

*All fps numbers in this section: port verifier (step_sel, flat memory; equal to the package by battery, not the network computation).*

- **With the AOT draft, the hybrid barely used the GPU.** The draft was slow, so the CPU
  threads always had room: 1,659–2,691 of the rounds went to the CPU, and the GPU verified
  0–1M steps.
- **With the fast draft, rounds overflow onto the GPU** (124–243M steps). The GPU verifies them
  in batches of 4–16.7M steps that take ~100+ ms, and in-order acceptance waits behind each
  batch.
- Measured in the same session, 26 frames:

| configuration | verified fps |
|---|---|
| hybrid, 16 CPU threads + GPU | 8.1–10.8 |
| hybrid, smaller GPU batches (`--batch-steps 4M`) | 9.8–10.1 |
| **CPU only, W16 + E3** | **15.2–17.1** |

- **Recommendation:** CPU only. Add the GPU only with a scheduler that gives it rounds far
  ahead of the acceptance point (not built).

### 10.5 The mirror drives the mx machine (`perf/doom-mirror-mx`, which merges `perf/doom-realtime-2`)

*All fps numbers in this section: port verifier (step_sel, flat memory; equal to the package by battery, not the network computation).*

- **What changed.**
  - `gen_mirror.py --mx` and `FastPass::one` carry the mx semantics (imm-generalised PSH / pops /
    LEV, JSRP, LDL, LDLP, OPI, LEAP, OPL; STL and the mx2 measurement-only opcodes go to the
    interpreter).
  - The library exports `mir_mx`, and loading checks it against `LLMVM_MX`.
- **Gates.**
  - mx round-boundary digest == mx draft (`b07ead13…`).
  - Parallel-draft per-step proposals == mx AOT draft over all 165,937,152 steps (`19e3338a…`).
  - 12/12 frames.
- **Alone.** The mx fast pass runs 666–691M steps/s, **13.7–14.1 ms per frame**, against
  17.2–19.0 ms for the mx AOT draft. An mx step does more work, so the gain is 1.3×, not 2×.
- **End to end** (12 frames, 3 interleaved runs, load 26; all 12/12; `results/mirror/mx/series/`):

| configuration | mx AOT draft | mirror draft |
|---|---|---|
| 1 GPU | 12.27 (11.56–12.68) | 12.54 (12.53–15.87) |
| 2 GPUs (GPU 0 shared with another job at 85–92%) | 10.65 (8.15–12.96) | 9.68 (8.54–21.26) |
| CPU, 16 verifiers | 16.34 (15.29–17.62) | 16.87 (16.80–19.04) |

- **Reading:** on mx the draft is no longer the bound with either draft; the verifiers and the
  shared GPU 0 are.
- **Hand-off to `perf/doom-realtime-2`.** Flags: `--mirror /tmp/mirror_mx/libmir_e1m1.so
  --expanders 3 --local-states --mirror-ext-cache` (built by `gen_mirror.py --mx`).


## 11. Rule C1′ (segment-granular; opt-in) — soundness argument

*[draft — AI-written, pending review]*

`doom_rt --rule c1prime` (default: rule C0–C7, unchanged). Results under it are labelled
**"rule C1′ (segment-granular; opt-in)"**; every earlier number in this doc is **"rule C0–C7"**.

**What the draft sends.** Per round (one segment of n ≤ K steps):
- the start state, chained by the orchestrator from the previous round's claimed end (C2);
- the claimed end registers, the seam state at the end, the round's stdout;
- the store-set claim D: every byte of each page the fast pass dirtied, plus any bytes outside
  the flat array.

There are no per-step proposals and no expanders.

**What the verifier checks.**
- **C7:** shape, as before; the state list holds one end state per segment.
- **C0:** the first round starts at the boot state this code builds.
- **The lane runs the trusted fp64 step from the seed, step by step.**
  - **C4** (op in range, executable) and **C6** (canonical registers, address domains) are
    evaluated on the lane's own pre- and post-states at every step, exactly as before.
  - I/O steps run through the same DoomIO rules, and an I/O error fails the step.
- **C1′:** at the segment end, the lane's (PC, AX, SP, BP) must equal the claimed end state.
- **C3:** unchanged.
  - On keys(lane stores) ∪ keys(D): lane end memory equals base ⊕ D.
  - The lane's stdout equals the claim, and the lane's seam state equals the claimed end seam
    state.
- **C5:** a halt claim must be the lane's own HALT at the last step.
- **Acceptance is whole-segment.** A segment that fails any check contributes no accepted steps.

**Argument.**
- **Within a segment, every step is correct by construction.** If the segment's seed equals
  the serial machine's state, every lane state equals the serial state. Each lane step *is*
  the trusted step: Lemma A, and the lane-step == machine-step results reused below.
- **The seed of round 0 is the serial boot state** (C0).
- **Seams carry correctness forward.** Suppose round i's lane ends on the serial state. C1′
  makes the claimed end registers equal the lane's end registers. C3 makes the claimed memory
  equal the lane's memory on every address either one touched; elsewhere both equal the base,
  because only stores change memory. The I/O half of C3 does the same for the seam state.
  Therefore the next round's seed, which is chained from that claim, is the serial state
  (Lemma B′).
- **By induction, every accepted lane trajectory equals the serial trace.** Accepted stdout is
  the lanes' own stdout. The per-step proposals of rule C0–C7 add nothing to this argument: C1
  only compared them against the very trajectory that C1′ trusts.
- **Not changed:** the C3 completeness argument (only stores change memory) and the claim
  that the accepted prefix stops at the first failure. At segment granularity the prefix is a
  multiple of the segment length.

**Machine-checked.** `analysis/proof_fastpath/spec_control_c1prime_z3.py`, a port of
`spec_control_z3.py` (queue `fastpath-control-z3`, PROVEN; PROOF_FASTPATH_SOUNDNESS S2):
- unbounded induction with F uninterpreted over an uninterpreted state sort: Lemma A, Lemma B′
  and base C0, all unsat;
- without C3 and without C1′ the seam lemma is sat;
- a bounded model check over all F on 64 states, K ≤ 4, S ≤ 4, plus the prefix form;
- every proper subset of {C0, C1′, C3} is SAT.

**PROVEN on the queue: `mirror-c1prime-control-z3`** (5 s; record in
`results/mirror/c1p/queue_mirror-c1prime-control-z3.json`).

**Reused, not re-proven:**
- Lane step == package step: the Rust port battery (200,000 cases, 0/0; DIV/MOD 2,016,640, 0)
  and the earlier per-op proofs of the package cells (INTERP_DEPLOYED_PROOF).
- The fix/spec-verifier-soundness fixes (FIX_SPEC_VERIFIER_SOUNDNESS.md):
  - the C7 shape check;
  - short-segment masking, which is moot here because a round is one segment and the lane
    runs exactly n steps;
  - the fromhex host state and fd paths, which are lane-side I/O and unchanged.

**Tested (TEST, not proof).** `gates/tamper_c1p.py`, K = 65,536:
- orchestrator tampers: boot, reg, mem, memnew, out;
- checkpoint lies on title and E1M1: end SP, every page byte, one page byte, a seam-state lie,
  an extra stdout byte.

**17/17 were rejected in exactly the tampered round with R·K steps accepted; 2/2 honest 3M
windows were accepted.** The default-rule `inbyte` case flips the seam state of a segment ≥ 1.
A C1′ round has one segment, so its counterpart is `ckext`.

**Frames (rule C1′):**
- title boot→HALT: 97,552,051 steps, HALT verified, stdout `f2a03561`, title line `2e883404`;
- E1M1 12/12 and 26/26 == committed; 26-frame stdout `2ec05e16`, the same as under rule C0–C7.

Results are in `results/mirror/c1p/`.

**Cost of the change.** A failure is reported at segment granularity. The tamper
predictions are restated accordingly.

## 12. Toward the real computation: step_all cost, and a pluggable verifier interface

*[draft — AI-written, pending review]*

### 12.1 What every candidate + one-hot commit costs in this harness

Setup: base ISA, flat memory kept, E1M1 26 frames, 3 interleaved runs, load ~22–30.
`--cells all` = the port's `step_all` (all candidates + one-hot commit, the package's literal
evaluation order). `sel`/`conv` = the selected candidate only. Every run was 26/26 ==
committed. Files: `results/mirror/step_all/`.

| path | selected only (`sel` / `conv`) | every candidate (`step_all`) | ratio |
|---|---|---|---|
| CPU, rule C1′, 28 verifiers (one per core) | 15.96 fps (15.61–18.42); verifier CPU 34–38 s | **2.18 fps (2.06–2.30)**; verifier CPU 392–404 s | ~11× CPU per step |
| CPU, rule C0–C7, 16 verifiers + 3 expanders | 16.28 (15.43–17.28); 28–32 s | **1.52 (1.33–1.59)**; 349–374 s | ~12× |
| GPU (cuda:1), rule C1′, fp64 kernel | 14.36 (13.66–14.93); kernel 2.6–2.8 s | **0.163 (0.162–0.163)**; kernel 11.6–12.0 s | see below |

**The GPU step_all row is a fallback artifact, not the kernel's cost.**
- With step_all, every lane is handed back to the host: hostFallbackSteps = 494,601,201, i.e.
  every step. The host CPU verifier then runs step_all single-threaded (203–205 s of host
  check per run).
- Cause: step_all reads the four candidate words (SP, AX, BP, BP+4) on every step. A word
  outside the flat array marks the lane NEED_HOST, and AX is frequently not an address.
- The kernel itself took 11.6–12.0 s for the batch, 4.2× the conv kernel. That is the
  measured GPU cost of computing every candidate.
- A fix that keeps exactness: return the paged value on the GPU, or prove that an unselected
  candidate's read cannot change the one-hot commit. Not done here; it is for the
  real-verify work.
- The same artifact likely explains the "kernel busy 6–7%" noted in DOOM_REAL_VERIFY.md §2.

### 12.2 Pluggable verifier backend (for `perf/doom-real-verify` and any other verifier)

`src/roundio.rs` defines the boundary between the draft side (this branch) and a verifier:

- **Trait `Backend`:**
  - `verify(&Round, round0) -> Res`: one round, decided in order. The orchestrator already
    chained C2.
  - `apply(d_addr, d_val)`: a round verified elsewhere; base ← base ⊕ its claims.
  - `add_input(k, bytes)`: keys mode.
  - `impl Backend for Verifier` is the port.
- **`--backend 'pipe:CMD'`** runs one external process per verifier thread, speaking a
  length-prefixed binary protocol on stdin/stdout. The protocol is fully specified in the
  module header:
  - VERIFY carries the round index, round0, the rule (0 = C0–C7, 1 = C1′) and the Round;
  - APPLY carries the composed claims;
  - RESULT carries the verdict and the accepted segments' stdout;
  - INPUT carries a keys-mode batch.
- **Round contents** are what both rules need: start, ext0, n, segment lengths, `states`, the
  per-segment seam states and stdout, the per-segment claims (`d_off`, `d_addr`, `d_val`),
  the end seam state, and the halt and input-wait flags. `states` holds 4 words per step under
  C0–C7 and 4 per segment (each segment's claimed end state) under C1′.
- **Checkpoint source.** Under C1′ the claims come from the mirror fast pass, with no
  expanders:
  - dirty-page checkpoints: every byte of each dirtied 4 KiB page;
  - or per-segment word store sets, as used on the GPU path.
  - `mirror::Checkpoint` and `mirror::c1p_round_from` build them.
- **`doom_rt --backend-serve`** is the reference implementation of the server side, the port
  behind the protocol. Loopback gates, all PASS:
  - C1′ E1M1 12/12 == committed through `pipe:` (4 external processes);
  - C0–C7 E1M1 3/3;
  - a checkpoint lie (`ckreg@5`) rejected in round 5 with 327,680 accepted (= 5 × 65,536).
  - Files: `results/mirror/step_all/pipe_*.json`.
- **The GPU path today:** `doom_gpu --rule c1prime` (§13): S segments of K steps per round,
  `--block-aligned` segment ends, batches of `--batch-steps`.
  - The "far-ahead" scheduler is not built yet. The hybrid still assigns round shapes at draft
    time, as in §10.4.
  - To reuse the batching from another verifier, implement `Backend` for a batched GPU object,
    or take whole batches of Rounds as `GpuVerifier::submit_mixed` does.

## 13. Base-ISA gameplay realtime (port verifier; rule C1′)

*[draft — AI-written, pending review]*

*All fps numbers in this section: port verifier (step_sel / conv, flat memory; equal to the
package by battery, not the network computation). Rule C1′ (segment-granular; opt-in, §11)
unless stated. Base instruction set, no macro-ops. E1M1 gameplay from boot.*

### 13.1 What was built

- **C1′ on the GPU verifier** (`gpu/gpu_verify.cu` `cC1P`, `src/gpu.rs`, `doom_gpu --rule c1prime`):
  - Each lane checks only its end state, so no per-step proposals are staged. Host staging
    fell from about 3 s to 0.15 s per 26 frames.
  - The host fallback runs the CPU verifier in C1′ mode.
  - Gates: tampers 17/17 + 2/2 honest on the fp64 kernel and on the mixed kernel
    (`gates/tamper_c1p_gpu.py`); title boot→HALT on both kernels.
- **The draft for the GPU path:** the mirror fast pass alone, S segments of K steps per round.
  - `--block-aligned` ends each segment at the last basic-block boundary that fits, so there
    is no interpreted remainder.
  - Seam strings are cached between I/O steps; the boundary digest at K = 1024 equals the AOT
    draft's.
  - The fast pass no longer reallocates 400 KB per segment. That reallocation had cut the
    in-pipeline draft to about 200M steps/s.
- **Scheduling.**
  - 64M-step GPU batches for throughput; 8M-step batches for interactivity.
  - CPU verifier threads take long rounds (262,144 steps) next to the GPUs.
  - Since the allocator fix (§10.1) up to 24 CPU threads fit next to 2 GPUs.
  - The draft is pinned to a quiet physical core (29); the verifiers run on cores 0–27.

### 13.2 Results (26 frames, 3 interleaved runs, every run 26/26 == committed)

| configuration | contended (load ~24) | quiet window |
|---|---|---|
| **llmvm-fp64 kernel, 2 GPUs + 24 CPU threads** | **41.02 fps (39.32–45.45)** | **57.21 (49.65–58.45)** (quiet window 3) |
| llmvm-fp64 kernel, 2 GPUs + 28 CPU threads | 32.86 (31.82–55.07) | — |
| llmvm-fp64 kernel, 2 GPUs + 8 CPU threads | 26.29 (21.06–26.90) | 26.11 (2 runs) |
| llmvm-fp64 kernel, 2 GPUs | 20.62 / 22.38 (2 runs) | 21.88 |
| llmvm-fp64 kernel, 1 GPU | 14.04 / 14.66 | — |
| mixed kernel (fp32 limbs + fp64 islands; **not llmvm-fp64**), 1 GPU | 34.43 (34.22–38.81) | 40.91 (38.85–45.31) |
| mixed kernel, 2 GPUs + 16 CPU threads | 38.80 (26.13–41.29) | — |
| CPU only, 28 verifier threads (rule C1′) | 15.96 (15.61–18.42) | 26.91 (26.56–28.00) |

Notes:
- "Quiet window" = campaign jobs paused with `quiet_window.sh`; other users' jobs were still
  running. The GPUs were shared with other tenants (15–84% utilisation during the contended
  series).
- **Longer run** (quiet window 3, llmvm-fp64 kernel, 2 GPUs + 24 CPU, 220 frames):
  - run 1: 54.48 fps (57.84 over the last 100 frames);
  - run 2: 20.69 fps, with one 4.3 s stall whose cause was not identified;
  - frames 0–25 == committed in both; both runs produced the same stdout.
- **The draft is no longer the bound** in the best llmvm-fp64 configuration: run_round took
  0.96 s for 869M steps inside the pipeline. -O3 -march=native for the mirror did not change
  its rate measurably (1.02–1.08G vs 1.02–1.06G steps/s). Register/stack promotion and PGO
  were not done.

## 14. Interactivity on the winning configuration (port verifier; rule C1′)

*[draft — AI-written, pending review]*

*All fps numbers: port verifier (step_sel, flat memory; equal to the package by battery, not
the network computation).*

### 14.1 Harness

- **Keys mode in `doom_gpu`** (`--events`, `--lead`): `src/keys.rs` traces and report.
  - The trusted orchestrator commits each input batch under the lead policy.
  - The batch goes to the fast pass, the CPU verifiers and the GPU threads' host verifiers.
- **Traces:**
  - `idle`;
  - `walk:SEED`, ~1 change/s;
  - `combat:SEED`, ~6 changes/s;
  - `turns:SEED`, forward held with bursts of 3–6 quick turn taps.
- **Latency of an event:** arrival → the wall time at which frame k (the first frame computed
  after the READ of its batch) is verified. The 35 Hz paced variant is computed from the same
  verified times.
- **Reference VM for determinism:** `refvm/`, a copy of `c4_doom/rust_draft/c4draft` (native,
  claimed byte-identical to `c4vm32.py`) plus the keys-mode host input rule and bounds checks.
  - It replays the run's committed input log (`--dump-inputs`).
  - Cross-checks: refvm reproduces the 26 committed hashes. `refvm/c4vm32_keys.py` (c4vm32.py
    itself + the same rule) reproduces the first 3 committed frames; the per-trace
    c4vm32.py == refvm checks are in §14.3.

### 14.2 Latency (llmvm-fp64 kernel, 2 GPUs + 24 CPU threads, contended)

| trace / policy | frames | verified fps | latency p50 / p95 / max (ms) |
|---|---|---|---|
| combat, lead 1, 8M batches | 200 | 29.4–34.7 | 64–69 / 85–97 / 89–104 |
| turns, lead 1 | 200 | 35.0 | 64 / 74 / 87 |
| walk, lead 1 | 200 | 34.7 | 68 / 93 (5 events) |
| combat, lock-step (lead 0) | 200 | 20.1–20.4 | 74–75 / 95–105 / 101–122 |
| combat, lead 2 | 200 | 27.0–30.2 | 69–87 / 170–185 / 200–224 |
| combat, adaptive:3 | 200 | 22.8–23.6 | 72–76 / 96 / 135–157 |
| **walk, lead 1 (determinism run)** | 1,100 | 35.27 | **59 / 79** |
| **combat, lead 1 (determinism run)** | 1,100 | 32.74 | **64 / 84** |
| **turns, lead 1 (determinism run)** | 1,100 | 37.50 | **58 / 82** |
| mixed kernel, 1 GPU, lead 1 | 200 | 14.4–16.5 | 161–179 / 193–212 |

Notes:
- **Targets (60 ms p50, 100 ms p95, ≥30 fps):** p95 and fps are met on every lead-1 trace.
  p50 is met on walk and turns and missed by ~4 ms on combat (contended host).
- **Lock-step costs fps without lowering latency here.** The pipeline drains every frame, and
  the frame period grows to ~49 ms.
- **The mixed 1-GPU configuration does not suit keys mode.** With small batches one GPU
  cannot keep up.
- Raw files: `results/mirror/interactive/`.

### 14.3 Tests (all on the configuration above)

- **(a) Determinism.** 1,100 frames per trace, verified frames == refvm replaying the
  committed input log: walk 1100/1100, combat 1100/1100, turns 1100/1100.
  - **Idle:** after ~144 frames the reference reads outside its arena (address 0xffffc0c0;
    c4vm32.py would raise IndexError). Frames 0–143 are equal.
  - The machine itself defines that read (32-bit memory, unwritten bytes read 0) and
    continues. This is a property of the Doom port under long idle; it is recorded, not fixed.
  - The c4vm32.py == refvm cross-check, 32 frames per trace, every trace equal: combat 32/32
    and turns 32/32 (7 key events each in batches 0–31), walk 32/32 (2 events), idle 32/32 (no
    events by definition).
- **(b) Latency:** §14.2.
- **(c) Tampers during play** (`gates/tamper_play.py`): 9/9 rejected as predicted.
  - 5 checkpoint lies in exactly round R; 4 orchestrator tampers.
  - Every frame presented before the rejection equals refvm on the run's committed input log,
    so no unverified frame was presented.
- **(d) Soak.**
  - **On the committed image: failed, on a property of the Doom port.** The combat seed-11
    run was rejected (C6_canonical) after 684 frames.
    - refvm on the same input log reads outside its arena at frame 78; frames 0–77 are equal.
    - Cause: a signed angle shift in the port (§15).
  - **On the patched image** (`doom_patch/doom_angle_patch.c4img`, §15.2), with the same trace
    and seed:
    - Try 1 stopped after 2,617 frames on a harness race, not on Doom. A GPU thread decided a
      READ round before picking up the batch committed for it (C4_io_error, an honest
      rejection). All 2,617 frames == refvm. Fixed: committed batches are now synced right
      before each GPU batch is decided.
    - Try 2 was stopped by hand: it was heavily swapped under other jobs' memory pressure, and
      I had no progress output.
    - **Try 3: 660 s of honest play, 6,752 frames, no rejection, no hang; every frame ==
      refvm.**
    - The host was under memory pressure from other users' jobs during try 3. The process was
      partly swapped out, so it ran 10.2 fps with latency p50 281 ms / p95 542 ms. This is
      evidence of stability, not of speed.
    - RSS + swap grew from 0.71 to 1.33 GB over the run. Diagnosed in §16: the Doom port's
      bump heap (2.47 KB per frame, copied in every verifier), plus verifier stamp tables
      (fixed).
  - Files: `results/mirror/interactive/soak*/`.

### 14.3b Quiet-window interactivity (quiet window 4)

Campaign jobs paused (21 processes); other users' jobs were still running. 200 frames per run,
3 runs per row, lead 1, llmvm-fp64 kernel, 2 GPUs + 24 CPU, rule C1′. Every run had no
rejection.

| image / trace | verified fps | latency p50 (ms) | latency p95 (ms) | max (ms) |
|---|---|---|---|---|
| committed image, combat | 38.8–39.0 | 51–58 | 64–70 | 77–89 |
| committed image, turns | 42.5–44.4 | 52–54 | 70–81 | 70–94 |
| committed image, walk | 39.5–41.6 | 49–56 | 64–70 | 64–70 |
| patched image, combat | 41.6–44.8 | 49–54 | 65–68 | 68–76 |
| patched image, turns | 44.2–44.7 | 50–51 | 66–69 | 69–76 |
| patched image, walk | 42.2–43.8 | 50–60 | 67–72 | 67–72 |

**In the quiet window all three targets hold on every row:** p50 ≤ 60 ms, p95 ≤ 100 ms,
≥ 30 fps. Under contention, p50 was 58–69 ms (§14.2).

**Recommended configuration:** llmvm-fp64 kernel on 2 GPUs + 24 CPU verifier threads, rule C1′,
`--lead 1`, 8M-step GPU batches, the draft pinned to a quiet core. This is the configuration of
§14.4.

### 14.4 Local play (not deployed)

```
cd c4_release/analysis/doom_realtime
# build: see §8; the mirror library: aot/gen_mirror.py on the dumped program (doom_rt --dump-prog)
/tmp/doom_mirror_target/release/doom_gpu --mode e1m1 --lib /tmp/doom_mirror_target/libgpu_verify.so \
    --mirror /tmp/mirror_e1m1/libmir_e1m1.so --rule c1prime --block-aligned --K 4096 --S 32 \
    --gpus 0,1 --cpu-workers 24 --cpu-queue 4 --cpu-K 262144 --cpu-S 1 --verifier-cpus 0-27 --pin-draft 29 \
    --batch-steps 8388608 --lead 1 --view --quiet
```

- The terminal viewer shows verified frames only: ANSI true-colour half blocks at 160×100 in
  the WAD palette.
- Keys: arrows or WASD, space = fire, e = use, q = quit. Terminals do not report key releases,
  so a held key is released 180 ms after its last repeat.
- The status line shows the verified fps and the last input → verified-frame latency.
- Smoke-tested under a pty: 40 frames rendered at 31 fps.
- The browser (wasm) build of this pipeline was not prepared. The mirror, C1′ and the GPU path
  are native only.

## 15. The wild reads: a signedness porting bug, a patched image, and an audit

*[draft — AI-written, pending review]*

### 15.1 Diagnosis

Both out-of-arena reads are the same instruction, image code index 263,628:
- the combat seed-11 read of 0xffffc168 at frame 78;
- the idle read of 0xffffc0c0 at frame 144.

refvm's bounds-checked loads and its return-address chain place it in `P_SpawnMissile+229`,
called from `A_TroopAttack` (the imp fireball), via `P_SetMobjState` ← `P_MobjThinker` ←
`P_RunThinkers` ← `P_Ticker` ← `G_Ticker` ← `D_DoomLoop`. The function names come from
`profile/e1m1_symbols.json`, whose recompiled code equals the image.

The source, `doom_interactive.c:25797`:

```c
int an; ... an = R_PointToAngle2(...); th[8] = an;
an = (an) >> ((19));                     // vanilla: angle_t an; an >>= ANGLETOFINESHIFT;
th[18] = FixedMul(..., finecosine[an]);  // an < 0 when the angle is >= 2^31
```

- **(a) Vanilla linuxdoom does not do this.** `an` is an unsigned `angle_t`, so the shift is
  logical and `an` stays in 0..8191.
- **(b) This is a port bug.** angle_t was lowered to `int`, so `>>` is an arithmetic shift and
  angles ≥ 180° give a negative index.
  - Most of the port's 36 `>> 19` sites use the masked idiom `((x) >> (19)) & (8191)`, which
    equals the logical shift for indexing.
  - Four are the unmasked compound-assignment form: lines 23727 (P_DamageMobj thrust), 25797
    (P_SpawnMissile), 30754 (P_Thrust: player movement), 36010 (S_AdjustSoundParams).
  - They read before the start of the sine/cosine table. Usually the read stays inside the
    arena: the machine and both references read the same wrong value, which is consistent but
    unlike vanilla.
  - Sometimes the read leaves the arena: the references raise, and the machine reads 0 and
    later leaves C6's address domain.
- **(c) Native gcc on the same inputs: not run.** The ported source treats pointers as 32-bit
  ints and cannot be built natively as-is. The gcc build of vanilla linuxdoom uses unsigned
  angles and stays in range.

### 15.2 The patched image (separate program image; opt-in)

- **The patch:** `doom_patch/doom_interactive_angle_patch.c` masks the four sites with
  `& 8191`, the port's own idiom.
- **The image:** `doom_patch/doom_angle_patch.c4img`, sha256 `8988d0bf…`, 574,733 instructions.
  - It is built by `build_interactive_image.py` on the patched source.
  - The same build path on the unpatched source reproduces the committed image byte for byte.
- **The committed image and hashes remain the reference configuration.** The patched image
  has its own reference: refvm on its input logs.
- **Effect on the 26 committed frames: none.** All 26 scripted frames are equal to the
  committed hashes.
- **Effect on the failing inputs:** refvm on the soak log and on the idle log now runs 1,100
  frames with no out-of-arena access.
- Whether the patched frames move toward vanilla's was not measured: no gcc build of vanilla
  E1M1 with this harness's key input was available.

### 15.3 Audit: the same bug class elsewhere in the port (not patched; listed only)

The audit was mechanical. I grepped the port for:
- angle shifts without the `& 8191` mask;
- comparisons against the ANG constants (0x20000000, 0x40000000, 0x80000000, 0xc0000000);
- vanilla `(unsigned)` casts and `unsigned` declarations in the game and renderer, and their
  port counterparts.

Every comparison in the port is signed: c4 has no unsigned type, and LT/GT are signed.

| class | port lines (doom_interactive.c) | vanilla | effect when the value is ≥ 2^31 |
|---|---|---|---|
| unmasked `x = x >> 19` on angles | 23727, 25797, 30754, 36010 | `angle >>= ANGLETOFINESHIFT` (unsigned) | negative table index (**fixed in the patched image**) |
| signed compare against ANG180 / ANG90 / ANG270 / ANG45 | 864 (P_HitSlideLine), 20862 (`an > ANG90 && an < ANG270`), 21357/21360/21366 (A_Chase turn), 26610/26612/26619 (A_FireSaw), 30886/30895 (P_DeathThink), 34562/34767/34770/34776 (r_segs offsetangle), 38251/38257/38264 (status-bar face) | unsigned compares | wrong branch, e.g. `x > (int)0x80000000` is true for every x but INT_MIN; `an > 0x40000000 && an < (int)0xc0000000` is never true |
| sprite rotation `(…) >> 29` | 35328 (R_ProjectSprite) | unsigned `>> 29`, rot in 0..7 | rot in −4..−1: a wrong sprite rotation or lump index |
| unsigned division `0xffffffffu / (unsigned)x` | 34339, 34435 (r_segs dc_iscale) | unsigned | `(int)0xffffffff / x` is −1 / x = 0 when x > 1 (suspect; not checked against rendered output) |
| `(unsigned)x >= N` range checks | 32458, 32512, 32571, 32631, 32718, 32770 (r_draw dc_x / ds_y), 35315, 35471 (numsprites) | unsigned | negative values pass the check |
| correct already | r_bsp clipping (31258–31419) uses the `^ 0x80000000` sign flip | — | — |

Notes on the table:
- Every row except the first changes game or render behaviour relative to vanilla, but
  identically in the machine and the references. They cause no out-of-arena access in the
  runs above.
- Fixing them changes the program. That is the owner's decision.

## 16. Soak memory growth: diagnosis, fixes, bound (port verifier; rule C1′)

*[draft -- AI-written, pending review]* Files: `results/mirror/memory/`,
`results/mirror/interactive/soak_qw5/`. Every run here is the GPU rule-C1′ path on the
angle-patched image, combat seed 11, lead 1. The host was contended: other agents' jobs kept the
load average near 40.

### 16.1 Where the growth came from (measured)

The tools:
- `gates/smaps_sampler.py` sums RSS by mapping class every 10 s;
- a jemalloc heap profile (`LD_PRELOAD`, `prof:true`), diffed between dumps;
- the same run with 4 vs 16 CPU verifier threads;
- refvm with two new diagnostics: `REFVM_HEAPWATCH=N` (the guest's highest non-zero page every
  N frames) and `REFVM_MALLOC_IDX=574533` (guest `malloc` calls per call site).

There were three causes.

1. **The Doom port's heap never shrinks: the root.**
   - The image links the compiler's stdlib `malloc`, a bump allocator whose `free` is a no-op
     (`src/stdlib/memory.c4`).
   - The port's per-call temporaries (`malloc` … `free` inside one function) therefore grow the
     guest heap every frame. On combat seed 11 the growth is **2.47 KB per frame**: the heap
     high-water rose from 0x1b80000 at frame 250 to 0x228e000 at frame 3,250.
   - One site makes 68 % of it: `__dbg_emit_dec` (`buf = malloc(24)`), 70 calls per frame from
     the per-frame debug-state line. Next are sites of 16 B × 9, 120 B × 1, 120 B × 1 and
     32 B × 3 per frame (`guest_heap/heapwatch_malloc_sites.txt`).
   - Every verifier thread keeps its own copy of guest memory, so each copy grows by the same
     2.47 KB per frame.
   - 4 vs 16 CPU verifier threads: 33.6 vs 55.0 KB per frame. That is about 1.8 KB per extra
     copy, consistent with the guest growth per copy.
2. **Verifier stamp tables: fixed.**
   - C3 keeps a u32 generation stamp per guest byte, in tables of 64 KiB guest pages. These
     tables were never cleared, so each verifier came to hold 4 bytes for every guest byte it
     had ever checked.
   - The tables came from glibc `calloc`, which zeroes the whole 256 KiB when the chunk is
     carved from a thread arena.
   - jemalloc profile: 93 % of the allocation growth was in `Verifier::verify`, and 5.5 % in the
     orchestrator's `Dedup::compose`, which has the same tables.
   - Fix (`src/mem.rs` `zeroed_table` / `release_table`): the tables are anonymous mappings,
     and every 2,048 segments (4,096 rounds for Dedup) they are zeroed with
     `madvise(MADV_DONTNEED)`, which releases their pages.
   - Stamps are only compared with the current segment's generation, so zeroing them between
     segments does not change any verdict.
   - The tamper gate was re-run with the period forced to 2 segments
     (`DOOM_STAMP_RESET=6 gates/tamper_c1p.py`): **19/19 pass** (17 rejected in exactly the
     tampered round, 2 honest 3M-step windows accepted;
     `results/mirror/memory/tamper_c1p_stamp_reset6.txt`).
   - Every soak and memory run since the change had no rejection.
3. **refvm kept the whole stdout: fixed.** It retained about 128 KB of hex per frame (1.8 GB
   after a 15k-frame replay). In keys mode it now scans and drops the stdout. On the same 3,400
   frames, max RSS went from 409 MB to 24.5 MB, with identical frame hashes.

Not the cause:
- the in-flight window;
- stdout and frame logs in `doom_gpu`: about 0.5 KB per frame, mostly `frames_json`;
- allocator fragmentation: the thread-arena class stays flat after fix 2.

### 16.2 Growth per verified frame (16 CPU threads + 2 GPUs, after the first 60 s)

| build | KB per frame |
|---|---|
| before | 84.2 (r1) |
| stamp tables as anonymous mappings only | 92.2 (r4; the RSS moved class but did not shrink) |
| + verifier stamp reset | 55.0 (r6) |
| + Dedup reset | **49.6** (r8) |
| + verifier stamp reset, 4 CPU threads | 33.6 (r7) |

### 16.3 The bound

What remains grows linearly in the guest's heap, at about 50 KB per frame with 16 CPU threads
(2.47 KB per frame per copy, across the verifier and draft copies).

The guest heap itself is bounded:
- the 32-bit image's arena is 257 MB and its stack sits at 256 MB;
- a bump heap growing at 2.47 KB per frame from 0x228e000 reaches the stack after about
  **96,000 frames**: 46 minutes at 35 fps, or 2.7 hours at 10 fps.

After that point the guest corrupts its own stack. This is a property of the port, and no
verifier setting avoids it. Until then the pipeline's RSS is at most about
0.75 GB + 96,000 × 50 KB ≈ **5.5 GB** (16 CPU threads; about 6.7 GB at 24). Neither figure was
run to the end: this is a derived bound, not a measurement.

**The real fix belongs in the image**, and is handed to fix/doom-port-fidelity: per-call
temporaries should be static or stack buffers, or the allocator should reclaim them.

I tried an opt-in reclaiming allocator: `build_interactive_image.py --free lifo`, where `free(p)`
reclaims p when it is the most recent live block.
- The guest heap growth dropped to 0.6 KB per frame.
- **But the frames are not identical:** the first difference is at frame 454 on the r1 input log.
- **A 512-byte shift of the heap alone,** with no reclaiming, also changes frames 598 and 633.
  So the port's frames depend on the heap layout: it reads memory whose contents depend on where
  allocations land, the same class as §15's wild reads.
- A faithful image has to fix that too. The `--free lifo` option is kept, marked diagnostic; the
  default build is unchanged and reproduces the patched image byte for byte.

### 16.4 The soak re-run (window 5)

- 540 s (the window limit is 10 min), the same configuration as §14.3(d) try 3, on the binary
  before the stamp fixes.
- **5,384 frames, no rejection, no hang; 5,384/5,384 frames equal refvm on the committed input
  log.**
- **The window was not quiet.** quiet_window.sh paused 17 campaign processes, but other agents'
  jobs kept the load at 42 → 32 and held about 15 GB of GPU memory. The run therefore measured
  9.99 verified fps, latency p50 257 / p95 703 / p99 820 ms.
- **The representative quiet-window figures remain §14.3b** (38.8–44.8 fps, p50 49–60 ms,
  p95 64–81 ms).
- RSS + swap went from 0.72 to 1.28 GB.

## 17. Closed-loop play: an input peer on the other side (port verifier; rule C1′)

*[draft -- AI-written, pending review]* Files: `src/peer.rs`, `peers/doom_peer.py`,
`gates/peer_closed_loop.py`, `gates/peer_soak.py`, `gates/record_view_session.py`,
`gates/tamper_play.py` (`PEER=`), and `results/mirror/peer/`.

All runs use the angle-patched image (§15.2). The host was contended throughout: load average
47–51 from other agents' jobs. The fps and latency figures here are therefore contended figures,
not the §14.3b quiet-window ones.

### 17.1 Protocol

`doom_gpu` and `doom_play` take `--input-peer`:
- `tcp:HOST:PORT`: the pipeline listens. Use 127.0.0.1; no public port.
- `unix:PATH`.
- `cmd:COMMAND`: the pipeline spawns the peer, and the peer's stdin/stdout are the channel.

One peer at a time; a new connection replaces the old one, so a peer may disconnect and
reconnect at any time.

Messages are `tag u8, length u32, payload` (little-endian):

| tag | direction | payload |
|---|---|---|
| `H` | pipeline → peer | version, width, height, scale, PLAYPAL, t |
| `F` | pipeline → peer | k, t, verified fps over the last 1 s, internal latency p50/p95 (last 200 events), frames dropped for this peer, then 320×200 palette indices (`--peer-scale 2` sends 160×100) |
| `A` | pipeline → peer | ack: the peer's event `seq` went into input batch kb, so frame kb is the first verified frame computed after it |
| `E` | pipeline → peer | end, with a reason |
| `K` | peer → pipeline | seq, the peer's own timestamp, type (0 down / 1 up), Doom keycode |

The pipeline's guarantees:
- **Only verified frames are sent.**
- **It never blocks on the peer.** Frames wait in a per-peer queue (`--peer-queue`, default 4)
  and the oldest is dropped (and counted) when it is full.
- Socket send buffers are limited to about 2 frames, so a slow peer's backlog stays in that
  queue rather than in kernel buffers. Before this limit, a slow peer was playing against frames
  41 s old.
- The committed input log is written exactly as before (`--dump-inputs`; `doom_play` gained it
  too), so every run can be replayed on refvm.
- `--record-keys FILE` writes every key event as it arrives, timed from frame 0. Peers can replay
  the file.

### 17.2 The peers (`peers/doom_peer.py`)

- `random:MEAN_MS:SEED`: a Poisson process of key changes.
- `bot[:SEED]`: reactive; it decides from the frame it just received. It works on luminance
  from the palette:
  - it turns toward the side whose columns changed most since the last frame (motion), else
    toward the brighter side;
  - it holds forward;
  - it fires when the centre region changes;
  - when the view does not change while moving (blocked), it strafes and turns.

  Its input depends on what it sees, so a frame-order or latency bug changes what it does.
- `replay:FILE`: a recorded session with the same timing.
  - The session shipped, `peers/session_scripted_view1.txt`, was recorded through `--view` with
    **scripted keystrokes** under a pseudo-terminal (`gates/record_view_session.py`): held keys
    repeat at 30 Hz, plus taps and fire.
  - It was not typed by a person. A person records one with
    `doom_gpu … --view --record-keys session.txt`.
  - The recording run itself: 2,526/2,526 frames equal refvm.
- Backpressure options: `--slow-ms N` (sleep per frame), `--burst N:MS` (N press/release pairs
  every MS ms), `--flaky A:B` (disconnect after A s, reconnect after B s, repeat).

The peer measures latency **on its own clock**: from sending a key to receiving the first
verified frame after the batch the pipeline acked for it.

### 17.3 Results (1,000 frames per peer; every frame == refvm on the run's committed input log)

`doom_gpu`, llmvm-fp64 kernel, 2 GPUs + 24 CPU threads, lead 1:

| peer | frames == refvm | verified fps | internal latency p50 / p95 / p99 (ms) | **peer-side** p50 / p95 / p99 (ms) | keys | notes |
|---|---|---|---|---|---|---|
| random 150 ms (cmd) | 1000/1000 | 25.8 | 95 / 128 / 165 | **100 / 134 / 168** | 260 | |
| bot:5 (cmd) | 1000/1000 | 17.1 | 136 / 253 / 277 | **141 / 258 / 277** | 359 | |
| bot:2 over TCP (remote) | 1000/1000 | 21.7 | 119 / 150 / 169 | **124 / 156 / 172** | 618 | |
| replay (scripted --view session) | 1000/1000 | 29.3 | 87 / 120 / 123 | **90 / 123 / 129** | 66 | |
| bursty: 24 pairs every 0.7 s (TCP) | 1000/1000 | 23.5 | 103 / 137 / 148 | **109 / 142 / 155** | 2,880 | |
| slow: 250 ms per frame (TCP) | 1000/1000 | 22.9 | 98 / 145 / – | 3,265 / 3,771 / 3,774 | 283 | 813 frames dropped for the peer; the pipeline is unaffected |
| flaky: reconnect every 6 s (TCP) | 1000/1000 | 24.5 | 103 / 154 / – | 109 / 159 / 168 | 274 | 6 connections, 154 frames dropped while disconnected |
| `doom_play` (CPU harness, committed image), random 250 ms | 1000/1000 | 13.3 | 224 / – / 374 | **226 / 337 / 378** | 292 | |

- **The peer-side latency is the internal figure plus 3–6 ms** (pipe or socket, plus the peer's
  own processing). The exception is the slow peer, which by construction reads its frames late.
- Order errors at the peer: 0 in every run.
- No hang, no rejection, and no unverified frame anywhere.

### 17.4 The reactive bot makes the guest exit (a port bug)

The bot sessions with seeds 1, 3, 4, 6 and 7, and seed 2 in one of its two runs, ended with
**the guest calling I_Error and exiting** after 87–282 frames.
- The call site is code index 308445, R_DrawColumn's RANGECHECK `"R_DrawColumn: %i to %i at %i"`.
- The message prints as `Error: 'I`: I_Error takes one parameter, so the 4-argument call reads
  the wrong argument as the format.
- The pipeline verified the HALT, and every frame before it equals refvm.
- On the committed image the same inputs read outside the arena instead (§15).
- Closed loop is not reproducible run to run: bot:2 reached 1,000 frames once and exited at
  frame 125 another time, and bot:6 exited at 183 and later ran 7,592 frames.
- This is handed to fix/doom-port-fidelity. `REFVM_MALLOC_IDX=<function index> REFVM_CALL_PRINT=1`
  prints every call of a function; I_Error is at code index 45742.

### 17.5 Tampers during closed-loop play; 10-minute closed-loop soak

**Tampers** (`PEER=random:150 IMG=<patched> gates/tamper_play.py …`): **9/9 rejected as
predicted**.
- 5 checkpoint lies, each rejected in exactly round R;
- 4 orchestrator tampers.
- Every frame presented before a rejection equals refvm on that run's committed log.

**Soak** (`gates/peer_soak.py OUT 600 5`, reactive bot): 599 s of closed-loop play in two
sessions.
- bot:5 exited the guest at frame 125 (a verified HALT); the soak then started bot:6.
- bot:6 played **593 s: 7,592 frames, 2,467 key events, no rejection, no hang; 7,592/7,592 ==
  refvm**.
- 12.8 verified fps; internal latency p50 190 / p95 390 ms; peer-side p50 196 / p95 394 /
  p99 484 ms (contended).

### 17.6 Running a peer by hand

```
cd c4_release/analysis/doom_realtime
G=/tmp/doom_mirror_target/release/doom_gpu
RUN="--mode e1m1 --img /tmp/mirror_patch/doom_angle_patch.c4img --lib /tmp/doom_mirror_target/libgpu_verify.so
     --mirror /tmp/mirror_patch/m/libmir_e1m1.so --rule c1prime --block-aligned --K 4096 --S 32 --pin-draft 29
     --gpus 0,1 --verifier-cpus 0-27 --cpu-workers 24 --cpu-queue 4 --cpu-K 262144 --cpu-S 1
     --batch-steps 8388608 --lead 1 --quiet --frames 1000000"
# a peer process started by the pipeline
$G ${=RUN} --input-peer "cmd:python3 peers/doom_peer.py --connect stdio --policy bot:1 --out peer.json" \
    --dump-inputs keys.bin --json run.json
# a peer in another process (or on another machine through an SSH tunnel to 127.0.0.1)
$G ${=RUN} --input-peer tcp:127.0.0.1:7700 --dump-inputs keys.bin --json run.json &
python3 peers/doom_peer.py --connect tcp:127.0.0.1:7700 --policy random:250:1 --out peer.json
# record a session at the terminal, then replay it as a peer
$G ${=RUN} --view --record-keys session.txt
$G ${=RUN} --input-peer "cmd:python3 peers/doom_peer.py --connect stdio --policy replay:session.txt"
# check any run: replay its committed input log on the reference VM
/tmp/refvm_target/release/c4draft /tmp/mirror_patch/doom_angle_patch.c4img --cwd ../browser_webgpu/web \
    --keys keys.bin --want-frames N --frames-out ref.json
python3 gates/peer_closed_loop.py OUT random bot:5 remote slow bursty flaky   # the gate
```

The peer is any program that speaks §17.1; `doom_peer.py` is about 300 lines of Python.

## 18. Local wasm distribution (not deployed)

*[draft -- AI-written, pending review]* `build_wasm.sh` rebuilt `web/doom_rt.wasm` from this
branch (sha256 `edde2695…`). It includes the §16 stamp-table change; on wasm32 the tables are
leaked boxes and are zeroed by fill.

One fix was needed: the draft read `Instant::now()` even with profiling off, and that panics on
wasm32-unknown-unknown. It now reads the clock only when profiling.

`make_dist.py` assembles `dist/canonical/` (gitignored) and `dist/MANIFEST.json` (md5 per file;
copy in `results/mirror/wasm_dist/`). Nothing was deployed.

This is the browser pipeline of §1–8: the wasm draft plus the wasm llmvm-fp64 step verifier,
default rule C0–C7. The mirror, rule C1′ and the GPU path are native only.

Tested, all PASS:

| gate | result |
|---|---|
| node, E1M1 (`gates/run_node.mjs --frames 26`) | 26/26 == committed |
| node, title boot→HALT | HALT verified, stdout `f2a03561…`, line `2e883404…`, 97,552,051 steps |
| `gates/tamper_node.mjs` | 7/7 rejected by the predicted check |
| `gates/port_battery_wasm.mjs` | 200,000 cases plus 2,016,640 div/mod cases, 0 mismatches |
| headless Chromium on the local dist (`gates/headless_gate.py --frames 26`, served on 127.0.0.1) | E1M1 26/26 in 20.6 s, title PASS, 6/6 tampers rejected (`results/headless_mirror_local.json`) |

Serve it locally with:

```
python3 make_dist.py
python3 -m http.server -d dist 8000 --bind 127.0.0.1
# then open http://127.0.0.1:8000/canonical/canonical.html
```

## 19. The faithful image (fix/doom-port-fidelity), side by side with the old image

*[draft -- AI-written, pending review]* All fps numbers: port verifier (step_sel, flat memory;
equal to the package by battery, not the network computation). Files: `results/mirror/fidelity_final/`.

**The image.** `doom_fidelity.c4img`, sha256 `b0737433…`, 580,533 instructions, 38 patches. It
is the FINAL build, as merged into minflop-canonical. It is a separate program image with its own
reference; the old numbers stay labelled with the old images.
- Old images:
  - the committed image `doom_interactive_level32.c4img` (§1–14);
  - the angle-patched image `doom_angle_patch.c4img` (§15–17).
- **Built for it:**
  - the mirror library: `aot/gen_mirror.py`, the same flags as before, 903,230 translated
    instructions, 227 chunks, `261ea5a3…`;
  - the recording AOT draft for the default rule: 1,807 chunks, `3b0c4a64…`;
  - the refvm 26-frame reference (`fid_ref26.json`). It equals the fidelity agent's
    `results/fidelity_script26_ref.json`, which equals native linuxdoom.
- An earlier build (`ffc6e15a…`) was measured first. Its interim results are in
  `results/mirror/fidelity/`; they agree with the final image's in every pass/fail.

**Frames vs native, and the "UB-only" label.**
- refvm frames were compared with native linuxdoom-1.10 using the fidelity agent's classifier
  (`gates/native_classify.sh`, a private copy of their `tools/classify.py`).
- As in docs/DOOM_PORT_FIDELITY.md §5.2, a differing frame is **UB-only** when every differing
  pixel is one where vanilla read a texel outside its cached block. That is vanilla undefined
  behaviour, and it depends on vanilla's heap layout.
- Every other difference is **other**.

### 19.1 Headline table

| measure | old image | **faithful image (b0737433)** |
|---|---|---|
| E1M1 26 scripted frames | 26/26 == committed (committed image) | **26/26 == refvm == native** |
| steps per frame, 26 scripted frames | 19.18M | **15.06M** (−21 %) |
| steps per frame, live traces walk / combat / turns / idle (1,100 frames, after frame 100) | 16.75 / 17.69 / 14.82 / 19.07M | **11.39 / 12.98 / 10.33 / 14.93M** |
| **C1′, llmvm-fp64 kernel, 2 GPUs + 24 CPU, 26 frames, contended** (same session, interleaved, median of 3, load 36–44) | 35.70 (33.88–47.66) | **63.92 (42.31–66.86)** |
| **C1′, same, quiet window 7** (25 campaign processes paused, load 25–29; GPU 1 at 99 % from another tenant) | 55.40 (46.83–56.25) | **75.25 (65.44–94.33)** |
| default rule C0–C7, `doom_rt` W16 + E3 (the §10.2 best), contended | 15.04 (15.04–15.65) | **18.84 (18.83–18.89)** |
| default rule C0–C7, quiet window 7 | 18.29 (17.40–18.65) | **24.24 (23.52–24.34)** |
| determinism, live traces, 1,100 frames each == refvm | walk, combat, turns 1100/1100; idle: refvm read outside its arena at frame 144 (committed image) | **walk, combat, turns, idle: 1100/1100 each** |
| … vs native (refvm frames on the same committed logs) | n/a | walk 1098 + 2 UB-only; combat 1076 + 24 UB-only; turns 1100; idle 1100; **0 other** |
| the fidelity agent's logs replayed through the pipeline (`--events file:`, 1,100 frames; committed log == source log) | n/a | walk_7, combat_7, turns_7, idle, combat_11_soak, bot_g1: **1100/1100 == refvm each**; vs native 1098+2, 1091+9, 1100, 1100, 1097+3, 1092+8 UB-only; **0 other** |
| reactive bot (closed loop, 1,000 frames) | seeds 1, 3, 4, 6, 7 (and 2 once): **the guest exited** after 87–282 frames (I_Error, R_DrawColumn RANGECHECK) | **seeds 1, 3, 4, 5, 6, 7: 1000/1000 == refvm each, no guest exit** |
| 10-minute closed-loop bot soak | 599 s in 2 sessions (one guest exit), 7,717 frames == refvm, 12.8 fps (load ~50) | **600 s, 1 session, 20,518 frames == refvm, 34.3 fps, no guest exit, no rejection** |
| soak memory (RSS + swap) | grew 0.71 → 1.33 GB in 660 s (§16; guest heap 2.47 KB/frame × every copy) | **flat: 0.83–0.87 GB over 600 s** (guest heap high-water constant over 1,100 combat frames) |
| tampers during closed-loop play | 9/9 (random peer, patched image) | **9/9 (reactive bot peer)** |
| default rule C0–C7 tamper gate (`gates/tamper_mirror.py`, mirror + 3 AOT expanders, `--local-states`) | 11/11 + 2/2 honest (§3, committed image) | **11/11 rejected as predicted + 2/2 honest 3M windows**; the E1M1 cases (inbyte, reg, ckreg, ckmem, honest) on the faithful image, the title cases on the title image |

### 19.2 Latency (lead 1, 200 frames, C1′, 2 GPUs + 24 CPU; verified fps, latency p50 / p95 / max ms)

Quiet window 7, 2 runs per row:

| trace | old (committed image) | **faithful image** |
|---|---|---|
| walk:7 | 44.0 / 45.1 fps; 62 / 73 / 73 and 51 / 59 / 59 | **48.3 / 52.5 fps; 45 / 65 / 65 and 42 / 49 / 49** |
| combat:7 | 42.2 / 43.5 fps; 51 / 68 / 69 and 49 / 65 / 66 | **52.1 / 50.7 fps; 42 / 56 / 57 and 46 / 57 / 68** |
| turns:7 | 47.0 / 46.7 fps; 46 / 60 / 66 and 48 / 55 / 66 | **53.7 / 57.5 fps; 40 / 51 / 52 and 37 / 52 / 57** |

Contended, 3 runs per row, load 32–44:
- old: p50 58–72 ms, p95 69–115 ms, 31.5–39.3 fps;
- **faithful: p50 49–68 ms, p95 65–87 ms, 37.3–44.4 fps.**

On the faithful image **all targets are met** in the quiet window: p50 ≤ 60 ms, p95 ≤ 100 ms,
≥ 30 fps. Under contention, p95 was within target and p50 was 49–68 ms.

### 19.3 Closed-loop peers on the faithful image (1,000 frames each, every frame == refvm, no rejection, no hang)

Measured in one session after quiet window 7, at load ~32–44:

| peer | fps | internal p50 / p95 / p99 (ms) | **peer-side p50 / p95 / p99 (ms)** | keys | notes |
|---|---|---|---|---|---|
| random 150 ms | 35.2 | 72 / 93 / 100 | **76 / 97 / 102** | 193 | |
| bot:1 | 46.0 | 49 / 82 / 85 | **52 / 86 / 88** | 363 | |
| bot:3 | 41.1 | 61 / 80 / 106 | **64 / 85 / 108** | 401 | |
| bot:4 | 39.3 | 59 / 78 / 89 | **62 / 82 / 93** | 1,427 | |
| bot:5 | 42.2 | 46 / 69 / 75 | **49 / 71 / 77** | 385 | |
| bot:6 | 46.5 | 48 / 69 / 78 | **50 / 75 / 82** | 355 | |
| bot:7 | 41.3 | 57 / 82 / 95 | **60 / 85 / 92** | 351 | |
| bot:2 over TCP (remote) | 38.3 | 65 / 83 / 95 | **68 / 86 / 99** | 1,527 | |
| replay (scripted `--view` session) | 29.7 | 80 / 112 / 119 | **84 / 114 / 122** | 65 | |
| slow, 250 ms per frame | 30.0 | 73 / 107 / 130 | 3,028 / 3,768 / 3,770 | 216 | 853 frames dropped for the peer; the pipeline is unaffected |
| bursty | 29.3 | 84 / 122 / 131 | **88 / 126 / 135** | 2,342 | |
| flaky (6 connections) | 27.9 | 95 / 142 / 174 | 102 / 162 / 179 | 239 | 151 frames dropped while disconnected |

- Peer-side latency is the internal figure plus 3–4 ms.
- The old image's peer table is §17.3: it was measured at a higher load (47–51), and its bot
  seeds ended in guest exits.

### 19.4 Memory bound on the faithful image

The guest heap does not grow:
- refvm `REFVM_HEAPWATCH`: high-water page `0x1ae1000` at frames 250, 500, 750 and 1000 of
  combat:7;
- the fidelity agent measured 0 B/frame of malloc growth.

So the §16 linear term (guest growth × verifier copies) is gone. In the 600-s soak the pipeline's
RSS + swap stayed between 0.83 and 0.87 GB across 20,518 frames.

What remains:
- per-frame bookkeeping in the orchestrator, about 0.5 KB/frame (mostly `frames_json`), which is
  about 63 MB per hour at 35 fps;
- the verifier stamp tables, now released every 2,048 segments (§16).

*Derived bound:* about 0.9 GB + 0.5 KB × frames, so about 1 GB after an hour at 35 fps. Not run
for an hour.

### 19.5 Commands

```
cd c4_release/analysis/doom_realtime
/tmp/doom_mirror_target/release/doom_rt --mode e1m1 --img IMG --dump-prog /tmp/fid2/prog.bin
results/mirror/fidelity/build_mir.sh; results/mirror/fidelity/build_aot.sh   # written for /tmp/fid; s#/tmp/fid/#/tmp/fid2/# for the final image
# 26 frames:   doom_gpu ... --img IMG --ref results/mirror/fidelity_final/fid_ref26.json --mirror /tmp/fid2/libmir_e1m1.so
# the fidelity agent's logs through the pipeline: results/mirror/fidelity_final/det_file.sh
# vs native:  gates/native_classify.sh NAME KEYS.bin N IMG OUT.json
# series / latency / quiet window: results/mirror/fidelity/series.sh, lat.sh, fidelity_final/qw7.sh
# peers / tampers / soak: results/mirror/fidelity_final/rest.sh
```

## 20. A faster native pipeline, base ISA only (2026-12-20)

*[draft -- AI-written, pending review]* Branch `perf/doom-native-faster` (off `minflop-canonical` `255501276`).
**Label for every fps number in §20–21: a ported step function re-checks every step (equal to the package by
battery), flat memory; not the network computation.** Rule C1′ is opt-in (§11); rule C0–C7 is the default.
No macro-instructions: base ISA only. No package weight changed. Nothing uploaded or deployed. Files:
`analysis/doom_realtime/results/mirror/faster/` (scripts and run configurations in `faster/scripts/`).

### 20.1 Measured first: where the bound was

The §19 headline metric (26 scripted frames) is too short a window at these rates. Frames 1–25 cover ~0.3 s,
the in-order frontier releases them in bursts, and single runs gave 48–89 fps (old code) and up to 581 fps
(new code). So the throughput numbers here use the **walk_7 key log, 600 frames** (`--events file:`, lead inf):
frames 1–599 over their wall time. Every one of those runs also has **600/600 frames == refvm**. The 26
scripted frames stay a gate (26/26 == the native reference in every run).

Before: canonical code and the §14.4 configuration (faithful image, 2 GPUs + 24 CPU threads, K 4096 S 32, CPU
rounds of 262,144 steps, cpu-queue 4, 64M-step GPU batches). walk_7, 600 frames, contended (load 14–31):

| stage | busy / wall (`contended_walk7/tp1/base_c1p_r2`: 70.0 fps, wall 9.17 s) |
|---|---|
| fast pass (the mirror, one thread) | **8.91 s = 97 %** |
| CPU verifier threads (24) | **8.30 s each = 90 %** |
| orchestrator | 2.42 s = 26 % |
| GPU kernels | 4.37 / 3.49 s = 48 / 38 %; the GPUs did 406M of 7.49G steps (5 %) |
| GPU staging / host checks | 0.45 / 0.41 s; 0.16 / 0.18 s |

Both halves were saturated, as the brief said: 817M accepted steps/s in total.
- Alone, the old fast pass ran 1.16–1.19G steps/s (14.6–15.0 ms per scripted frame, pinned).
- In the pipeline it ran ~0.84G steps/s. It loses ~30 % to the 24 busy cores (shared L3, all-core clocks).
- One CPU verifier thread alone: 38.7M steps/s (25.9 ns/step, `vbench`, uncontended).

The lean faithful image (`fid_out_mem_loop.c4img` `17efb14b`, FRAMES_DOOM_FAITHFUL.md §4) **did not run on
this pipeline at all**:
- it needs the compact translation;
- its frame line is planar;
- its one printf per frame passes two 64,000-char strings, beyond the I/O's 4,096-byte C-string limit.

### 20.2 What changed

| change | trusted? | effect (measured) |
|---|---|---|
| **Verifier integer fast path** (`src/verifier.rs` `int_step`, `fast_steps`) | yes (the same step) | See below. One thread: **25.9 → 11.9 ns/step** (faithful), 26.2 → 12.7 (lean): 2.2×. |
| mirror `gen_mirror.py --opt` | no (draft) | One stack-range check per basic block instead of one per stack access; stack-top forwarding through registers; **PUTCHAR in C** (see below). Faithful fast pass alone **14.6–15.0 → 8.2 ms/frame**. With rounds of exactly K steps the boundary digest is unchanged (`1ba5a12d…`). |
| mirror PGO (`faster/scripts/pgo.sh`: `-fprofile-generate`, 26 scripted frames, `-fprofile-use`) | no | 8.2 → 7.1 ms/frame (faithful), 5.6 → 5.0–5.1 (compact), 5.3–5.6 → 4.3 (lean). Trained on the scripted frames; the walk_7 / combat_7 runs below are other inputs. |
| the fast pass reads C strings from its flat array (`IoMem::cstr`; the verifier keeps the byte loop) | no | lean 4.97 → 4.28 ms/frame |
| **compact translation** `LLMVM_DOOM_COMPACT=1` (`program.rs`, as `doom_frames.translate(compact=True)`; syscall arguments 4 bytes apart in `io.rs`, in the CUDA kernel's PUTCHAR via `gv_set_slot`, and in `gen_mirror.py --slot 4`) | driver-side translation | faithful image 15.06M → **10.36M** steps per scripted frame (12.48M → 8.65M on walk_7); 26/26 == native |
| lean image support: `LLMVM_DOOM_PLANAR=1` (the Scanner hashes the 64,000 framebuffer bytes of the planar line; refvm `REFVM_PLANAR=1`) and `LLMVM_DOOM_CSTR_MAX=65536` (the I/O's C-string limit; the default 4,096 is unchanged) | driver-side I/O and frame decode | lean image on the pipeline: **7.88M** steps per scripted frame (6.25M on walk_7); 26/26 == native |
| scheduling: `--cpu-queue 32` (or 64); verifier threads on cores 0–23 and their SMT siblings 32–55; the fast pass pinned on core 28 | scheduling | see below |

**The verifier fast path.**
- While the lane's registers are canonical (u32), every step of ops 0–29 runs on u32 registers. It does the
  same reads and writes through the same lane memory.
- OR/XOR/AND, SHL/SHR, MUL and DIV/MOD call the same fp64 candidate functions.
- Every C4/C6 check (and C1 under C0–C7) is decided BEFORE the step writes anything.
- Any other step runs on the unchanged generic code, which reaches its own verdict: I/O, HALT, a step whose
  check would fail, a non-canonical state.

**PUTCHAR in C.** The old generator's `is_slow` also matched op 65. So every PUTCHAR (128,000 per faithful
frame) went through the Rust interpreter, contrary to §2.

**Scheduling.** With the faster CPU verifiers, the 64M-step GPU batches held up in-order acceptance:
compact faithful ran 103–106 fps at cpu-queue 4–8 with no stage saturated. With deep CPU queues the draft
makes only CPU rounds, and the GPUs get ~0 steps.

**The verifier is the same function (batteries, not proofs).**
- The port battery now also runs every canonical case through `int_step` (`port_battery.json`):
  - step_all / step_sel 0 / 0 of 200,000 vs the package;
  - **fast path: 136,419 cases taken, 0 mismatches**;
  - DIV/MOD 0 of 2,016,640.
- `LLMVM_VERIFY_DIFF=1` re-runs every fast-path step with the generic step and compares state and write:
  **610,726,634 steps (boot + 26 frames, faithful image), no difference**
  (`gates/lockstep_diff_c1p_faithful.json`).

### 20.3 Rates

**Rule C1′, 2 GPUs + 24 CPU verifier threads, walk_7 600 frames, fps over frames 1–599; every run 600/600 == refvm.**

| image / translation | before (canonical code, §14.4 configuration) | after, contended (load 14–31) | after, quiet window |
|---|---|---|---|
| faithful `b0737433`, padded translation | contended 68.7 / 70.0 / 69.9 / 59.5; quiet 56.9 / 61.0 (16M GPU batches: GPU 0 had 4 GB free), 66.1 / 69.9 (one GPU) | **121.7 / 121.5** | **135.5 / 137.3** |
| faithful `b0737433`, compact translation | — (new here) | **159.4 / 161.5** | **174.0 / 178.8** |
| lean `17efb14b` (compact) | not runnable; with only the compact / planar / C-string support added: 58.3 / 55.7 (quiet) | **179.7 / 187.2** | **178.1 / 177.3** |

Notes:
- Quiet window = `quiet_window.sh stop` (13 campaign processes paused, 105 s); load ~16 from other users.
- GPU 0 was at 74–86 % for another tenant, so the "after" rows of the quiet window used 8M-step GPU batches.
  They get ~0 GPU steps either way. Contended, 8M vs 64M batches: 118.9 / 154.8 / 170.8 fps vs
  110–112 / 146–148 / 155–163.
- The quiet lean row ran before the fast pass's C-string change (binary of `2d251e633`). The contended rows
  are `7d74fb44e`.

**Rule C0–C7 (default), `doom_rt`, 26 scripted frames, 26/26 == native in every run** (3 runs contended, 2 quiet):

| image | before | after | after, configuration |
|---|---|---|---|
| faithful, padded | contended 24.7 (22.0–30.2); quiet 30.5 (26.0–35.1) | contended **40.1 (39.8–42.3)**; quiet **46.7 (45.2–48.2)** | 20 verifiers + 8 expanders, PGO mirror |
| lean, compact | not runnable; with compact support only: contended 40.1 (40.0–46.6), quiet 60.4 (59.4–61.4) | contended **79.2 (63.3–79.7)**; quiet **73.2 (68.3–78.1)** | the same; AOT expanders built for the lean program |

**Alone** (`fastpass_alone/`):
- Fast pass, 26 scripted frames, K 262,144, pinned: faithful padded 14.6–15.0 → 7.1–8.2 ms/frame; compact
  5.0–5.1; lean 4.3.
- One CPU verifier thread (`vbench`, 300 rounds after frame 0): faithful 25.9 → 11.9 ns/step; compact
  27.3 → 12.9; lean 26.2 → 12.7.

### 20.4 Where the bound is now

walk_7 600 frames, contended, final binaries (`contended_walk7/tp9`):

| configuration | fps | fast pass | CPU verifiers (24) | orchestrator | GPUs |
|---|---|---|---|---|---|
| faithful padded | 121.7 | 81 % | **95 %** | 49 % | 9,860 steps of 7.5·10^9 drafted |
| faithful compact | 161.5 | 74 % | **93 %** | 55 % | 16,762 steps of 5.2·10^9 drafted |
| lean | 187.2 | **87 %** | **82 %** | **82 %** | 0 steps |

- **Faithful (both translations):** the CPU verifier threads, at ~58–63M steps/s each inside the pipeline
  (1.4–1.5G accepted steps/s in total).
- **Lean:** three stages near saturation.
  - The fast pass: one thread, ~1.3G steps/s inside the pipeline vs ~2.0G alone.
  - The verifiers.
  - The orchestrator: it hashes 128 KB of stdout per frame and chains and dispatches ~14,800 rounds.
- **GPUs:** effectively idle in these configurations: `gpuSteps` in the result files is 9,860 (padded) and
  16,762 (compact) per faithful run of 7.5·10^9 / 5.2·10^9 drafted steps (0.0001–0.0003 %, *derived*; the same
  count in both runs and in the quiet-window runs), 0 on the lean image, whose NEED_HOST segments went to the CPU
  verifiers (`hostFallbackSteps`). A GPU lane runs ~100M steps/s per A5000. A 64M-step batch takes
  ~0.6 s, longer than the CPU rounds around it, and held up in-order acceptance. A GPU kernel with the same
  integer path is the next lever for the GPUs; not done.
- **C0–C7:** the expanders, 84–88 % busy. They are the recording draft that writes 16 bytes of proposals per
  step.

**Composes with the fewer-steps image (DOOM_STEPS_OPT.md, merged in parallel; not canonical).**
- Image: `lean_hot2_o2.c4img` `dd7124e4`: the base-ISA bytecode optimizer plus hot-loop rewrites. It runs
  unchanged on this pipeline (compact + planar + C-string settings, `--opt` + PGO mirror).
- 26/26 scripted frames == native; 5.58M steps per scripted frame, 4.62M on walk_7.
- walk_7 600 frames, 600/600 == refvm: **197.7 / 196.6 fps**, against 171.8 / 173.5 for the lean image in the
  same session (`contended_walk7/tp10`).
- Bound: the fast pass (99 % busy) and the orchestrator (92 %); the verifiers were at 75 %.
- Rerun: `scripts/cfg/v7_hot_c1p.sh`. The other gates of §20.5 were not repeated for this image.

### 20.5 Gates (final code unless stated)

| gate | result | file |
|---|---|---|
| 26 scripted frames == native (`fid_ref26`) | 26/26 in every C1′ and C0–C7 run, all three image rows | `contended_26/`, `c0c7/` |
| walk_7 / combat_7, 1,100 frames, lead 1, `--events file:`, vs refvm (faithful image, on the source logs; committed log == source log) | compact faithful **1100/1100, 1100/1100**; lean **1100/1100, 1100/1100** (binary `2d251e633`) | `det/` |
| every walk_7 throughput run | 600/600 == refvm (padded, compact, lean; 40+ runs) | `contended_walk7/`, `quiet/` |
| port battery (Rust) | 0 / 0 of 200,000; fast path 136,419 taken / 0 mismatches; DIV/MOD 0 of 2,016,640 | `port_battery.json` |
| GPU battery (library rebuilt with the slot setter) | step_all / sel / conv 0 / 0 / 0 vs the package, 0 bit diffs vs Rust; DIV/MOD 0 | `gpu_battery.json` |
| lockstep, fast path vs generic step | 610,726,634 steps, no difference | `gates/lockstep_diff_c1p_faithful.json` |
| tampers, rule C1′, CPU (`tamper_c1p.py`) | **17/17** rejected in the tampered round with R·K accepted; 2/2 honest | `gates/tamper_c1p_v3.log`, `results/mirror/c1p/tamper_c1p_fastpath.json` |
| tampers, rule C0–C7 (`tamper_mirror.py`, faithful image, PGO mirror, AOT expanders) | **11/11** as predicted; 2/2 honest | `gates/tamper_mirror_v3.log`, `results/mirror/tamper_mirror_fastpath.json` |
| tampers, rule C1′, GPU fp64 kernel (`tamper_c1p_gpu.py`, 2 GPUs) | **17/17**; 2/2 honest | `gates/tamper_c1p_gpu_fp64.json` |
| 10-minute closed-loop soak, reactive bot (seed 1), compact faithful, final scheduling (binary `2d251e633`) | **600 s, 60,769 frames == refvm**; no rejection, no guest exit, no hang; **101.3 fps**; latency internal p50 25.8 / p95 32.4 / p99 36.9 ms, peer side p50 27.7 / p95 34.3 ms; RSS ≤ 1.18 GB | `soak/` |

**Latency** (lead 1, 200 frames, contended; fps, then p50 / p95 ms; 2 runs per row; `latency/`):

| trace | before (canonical) | compact faithful | lean |
|---|---|---|---|
| walk:7 | 42.6 / 41.8 fps; 54 / 60, 50 / 59 | 87.8 / 81.7 fps; 33 / 33, 30 / 36 | 85.6 / 93.0 fps; 21 / 22, 40 / 40 |
| combat:7 | 42.6 / 43.1 fps; 49 / 61, 48 / 70 | 93.2 / 86.1 fps; 27 / 31, 31 / 40 | 83.1 / 88.9 fps; 29 / 42, 27 / 35 |
| turns:7 | 43.4 / 43.0 fps; 52 / 67, 57 / 70 | 94.6 / 93.4 fps; 27 / 30, 26 / 33 | 85.8 / 88.0 fps; 28 / 35, 24 / 35 |

At lead 1 the pipeline drains every frame, so the lean image's smaller frames do not show. Each frame costs
one fast-pass frame plus the check of its last round.

### 20.6 What did not help (measured)

- Smaller GPU batches with the default CPU queue (16M: lean 136 vs 152 fps).
- More expanders under C0–C7: 18 + 12 gave 33 fps and 24 + 12 gave 27 fps, vs 20 + 8 at 40.
- In the end, the GPUs. With deep CPU queues they receive no rounds, and every round shape that gave them work
  was slower: their batch latency holds up in-order acceptance.
- Finer checkpoints.
  - On the GPU-path draft the C1′ claim is a word store set: 2.35 KB per 262,144-step round on the faithful
    image here (`vbench --vprof`).
  - On the committed image (§1–14): median 537 words, p90 1,469 words per round; dirty pages would be 9.06
    pages (37 KB) per round, built in 8.7 µs.
  - Neither is a significant term next to ~3 ms of checking per round, so no delta encoding was tried.
- `-O3 -march=native` for the mirror (§13.2; unchanged).

### 20.7 Rerun

```
cd c4_release/analysis/doom_realtime    # build: build_native.sh, gpu/build_gpu.sh (as §8)
B=$CARGO_TARGET_DIR/release
LLMVM_DOOM_COMPACT=1 $B/doom_rt --mode e1m1 --img IMG --dump-prog P/prog.bin
python3 aot/gen_mirror.py P/prog.bin P/msrc --opt [--slot 4]                    # --slot 4 with the compact translation
results/mirror/faster/scripts/pgo.sh P/msrc P/pgo IMG [LLMVM_DOOM_COMPACT=1 ...]  # -> P/pgo/libpgo.so
# lean image: LLMVM_DOOM_COMPACT=1 LLMVM_DOOM_PLANAR=1 LLMVM_DOOM_CSTR_MAX=65536
$B/doom_gpu --mode e1m1 --img IMG --lib LIBGPU --mirror P/pgo/libpgo.so --rule c1prime --block-aligned --K 4096 --S 32 \
    --gpus 0,1 --verifier-cpus 0-23,32-55 --pin-draft 28 --cpu-workers 24 --cpu-queue 32 --cpu-K 262144 --cpu-S 1 \
    --batch-steps 8388608 --events file:keys_walk_7.bin --frames 600 --json out.json
# throughput / determinism / latency / soak / quiet window: results/mirror/faster/scripts/{tput,det,windowA,soak,windowC2}.sh
# the verifier alone: $B/vbench --img IMG --mirror LIB [--vprof]; LLMVM_VERIFY_FAST=0 = the generic loop; LLMVM_VERIFY_DIFF=1 = the lockstep check
```

## 21. Native gcc Doom as the draft: scope (owner's request, 2026-12-20)

*[draft -- AI-written, pending review]* Not prototyped, for the reasons below. Every fps figure here is from
§20 or *derived* from it.

**(a) Correspondence points.**
- The C4 program is not linuxdoom-1.10 compiled to C4. It is a rewritten port
  (`c4_doom/.../interactive_full/doom_interactive.c`, 1.49 MB) with "no structs and no initialised global
  arrays" (its own comment, line 57954):
  - a map object is an int array (`slidemo[3]` is x);
  - WAD handling was rewritten;
  - the heap is a bump allocator (`free` is a no-op, §16).
- The faithful image patches this port (DOOM_PORT_FIDELITY.md). Native linuxdoom is the reference for frame
  pixels only.
- A frame boundary exists on both sides: the fd-0 READ in `I_StartTic` on C4, the end of a `D_DoomLoop`
  iteration natively.
- The C4 stack there is shallow (main → D_DoomMain → D_DoomLoop → I_StartTic → I_PumpInput → read). So the C4
  *registers and live frames* could be rebuilt. Finer points (renderer entries) would need the same for deeper
  C4 frames.

**(b) Memory translation.** This is where it fails.
- Globals: the two programs do not have the same globals with the same types. Each struct-typed native object
  maps to one or more int arrays in the port, with different sizes and field order, and every pointer needs
  rebasing to the port's object.
- Heap: the port's addresses come from its own allocation sequence (its bump allocator, §16). A native draft
  would have to reproduce every allocation the C4 program makes, in order — that is, the port's control flow.
- Dead stack:
  - Under C3 the claim must cover every byte the lane stores during the segment, including the stack slots
    below SP that it leaves behind.
  - C4 code can read such slots: an uninitialised local is a stale stack read (the committed port had one in
    P_SpawnPlayer, DOOM_REALTIME_2.md §2.2). Nothing shows the faithful image has none.
  - Native execution has no such bytes to offer.
- The I/O seam state and stdout are easy (the frame line, the input batches).
- A dirty-page claim from the diff of two translated checkpoints would be correct only if all of the above
  were exact.

**(c) What the verifier needs.**
- C1′'s argument (Lemma A, Lemma B′) does not depend on who chose n. Consider a variant in which the lane runs
  from the seed until its (PC, SP) first equals the claimed boundary, with a step cap. Every lane step is still
  the serial step, so its end is a serial state, and C1′ and C3 compare as now.
- Changes: the shape check (n unknown, bounded by the cap); accepted-step accounting taken from the lane; the
  z3 control model re-run (`spec_control_c1prime_z3.py`). None of this was done.
- Consequence: segments become frame-sized (6–15M steps).
  - One CPU lane then needs ~0.08–0.2 s per frame (*derived*: 12–13 ns/step), so latency is at least that.
  - Parallelism exists only across frames: 24 threads → 24 frames in flight.
  - The GPUs would need thousands of frames in flight.

**(d) Known divergence.**
- Native linuxdoom differs from the reference VM on UB-only pixels (walk_7 2/1100, combat_7 24/1100 frames;
  DOOM_PORT_FIDELITY.md §5.2), because those pixels depend on the heap layout.
- A native draft would be rejected on those frames, and on any later frame whose state depends on them. A
  fallback to the mirror fast pass is required.
- The rejection rate is at least those frame counts. With the translation problem of (b) it would be every
  frame.

**What a free draft would buy (*derived* from §20.4).** With the draft at zero cost, fps is the checking
throughput divided by the steps per frame. Measured CPU checking inside the pipeline:

| image | checking throughput | fps with a free draft | today |
|---|---|---|---|
| faithful padded | 7.49G steps in 0.95 × 5.19 s × 24 threads → ~1.52G steps/s | **122** (+0 %) | 121.7 |
| compact | 5.19G / (0.93 × 4.01 × 24) → ~1.39G/s | **161** (+0 %) | 161.5 |
| lean | 3.75G / (0.82 × 3.39 × 24) → ~1.35G/s | **~216** (+15 %) | 187.2 |

For lean, the orchestrator (82 % busy) would cap fps near ~230.

To use a free draft at, say, 300 fps on the lean image:
- checking must reach 300 × 6.25M ≈ **1.9G steps/s**, 1.4× today's 24 threads;
- the orchestrator must get ~1.6× faster.

So the next fps comes from the checking side, not from the draft: a cheaper ported step on CPU, GPU lanes with
the integer path, a lighter orchestrator.


## 22. The live front-end: keyboard, display, the bots, latency accounting (wave 15, `wave15-live-front`)

*[draft — AI-written, pending review]* Files: `analysis/doom_live/` (`liveproto.py`, `keymap.py`, `live_front.py`,
`sustained.py`, `mock_driver.py`, `doom_play_adapter.py`, `test_live.py`, `run_session.py`, `NOTES.md`,
`results/`). No GPU pipeline code, package weight or verifier rule was changed; no GPU was used; nothing was
deployed. Not merged.

**Answer.** The human-facing side of interactive realtime Doom exists and is measured: a front-end that captures a
keyboard (an X11 window or a raw terminal) or plays the two Poisson players and the reactive bot of §17, shows every
frame the driver has verified, in order and never ahead of another, and accounts input latency and the displayed fps
on its own clock. Against a CPU mock driver with known latencies it recovers every event's latency to within the
display lag (about 1 ms headless, 2–3 ms in a window); against the ported pipeline's `doom_play`, through an
adapter, it runs end to end on real verified frames (60/60 == refvm). Its own cost is **~60–110 µs from a key event
to `keys.json` in place, and 0.8–3 ms from a frame file appearing to its being on screen**.

### 22.1 The interface (fixed by the coordinator; one implementation, `liveproto.py`)

A session directory DIR (default `/dev/shm/llmvm_live/<session>`). The front-end **writes** `keys.json` atomically
(temp file + rename) on every key change: `{"t": unix s of the event, "seq", "keys": [names held]}`; it **reads**
`info.json`, `frames/f<k>.raw` (w×h×3, written when frame k is verified), `frames.tsv` (`k verified_t event_t`),
`events.jsonl` (`{"event":"key_commit","k","t","event_t","keys"}`) and the driver's `summary.json`. Key names follow
the deployed page's KEYMAP (`web/canonical.html`): `up down left right ctrl alt shift space enter esc tab backspace
comma period`, digits, letters. Doom's defaults: ctrl = fire, **space = use**, shift = run, **alt = the strafe
modifier** (the brief's "alt (use)" does not match the page or Doom; the names are the interface's either way).

What a driver must do for the accounting to be exact (recommendations, see `NOTES.md`): poll `keys.json` at
≤ 0.2 ms or inotify `IN_MOVED_TO` (it is a snapshot, not events: a press and a release between two commits cancel);
write `f<k>.raw` by temp + rename, then the `frames.tsv` line (the front-end keys off the line); carry
`measured.sustained` in `summary.json` (the same `sustained.frame_series` over the verified times), so a reader
reconciles the two reports: **displayed fps can only be lower than verified fps; the difference is the front-end's
cost** (`display_lag_ms`).

### 22.2 The accounting

For every key event (its `t` in `keys.json`): its batch is the driver's first commit in k order whose `event_t ≥ t`,
checked to include it (the previous commit's `event_t < t ≤ this event_t`, commit time ≥ t; the `frames.tsv`
`event_t` of frame k equals the commit's); its latency is the display time of frame k minus t. p50 / p95 / max per
key source and per key name. Displayed fps: over the whole session (first to last displayed frame) and excluding
the first second; the per-second series; fps per 30 s window (first / last / worst); the frame-time distribution
p50 / p95 / p99 / max and the 1 % low (mean fps over the worst 1 % of frames); stalls (gaps over 100 / 250 ms / 1 s)
with the largest gap; frames shown late (> 250 ms after verification) or out of order (must be 0) and skipped; the
front-end's RSS and the load average at start and end. Written to `DIR/summary_front.json`, printed, and rebuilt
from journals by `--resummarize DIR` if the process dies hard. The same function (`sustained.py`) gives the
driver's series, so the two are compared number by number.

### 22.3 Measured against the mock (CPU only; 30 fps, L = 60 ms, lead 1 → depth 2)

The mock (`mock_driver.py`) is §5.1's harness as a discrete-event loop: `commit_k = V_{k−depth}` (depth =
min(window, lead+1), or the window for `inf`), `V_k = max(V_{k−1} + P', commit_k + L)`, so an event's latency is
(wait 0–P') + depth·P'; it records every event's actual latency. Other regimes match the closed form: lead 0
(depth 1) 60.08 / 60.2 ms cadence / commit→verified; lead inf, window 3: 33.34 / 100.1; 60 fps asked with L = 60
(cannot keep up): 30.04 / 60.2.

| key source (`test_live.py`, 3 s each) | events | latency p50 / p95 / max ms, front-end | the mock's own record | display lag p50 / max ms | keys.json write p50 µs |
|---|---|---|---|---|---|
| busy (250 ms) | 17 | 81.6 / 100.4 / 100.7 | 80.7 / 99.7 / 99.7 | 0.8 / 1.4 (`--display none`) | 62 |
| slow (1000 ms) | 7 | 92.6 / 99.2 / 99.2 | 92.0 / 98.0 / 98.0 | 1.0 / 1.7 | 78 |
| reactive:5 | 55 common (77 by the front-end) | 100.1 / 100.8 / 101.6 | 98.5 / 99.0 / 99.1 | 1.6 / 2.8 | 71 |
| terminal keyboard over a pty | 32 | 85.1 / 99.1 / 99.9 | 67–100 (closed form) | 0.8–1.5 | 65 |
| X11 window (Xvfb), keys by xdotool | 48 | — (300 frames shown in order) | | 2.5 / 5.7 (blit+flip p50 1.3 ms) | 113 |

The reactive bot's events sit at the maximum: it fires right after a frame is displayed, just missing the commit
of that instant, so it waits a whole period. `keys.json` was never read half-written: 95k writes by a pattern writer
and 84k by the front-end itself (a Poisson player at an unbounded rate) against a reader, 0 inconsistent reads.

**Degraded mock** (`--fps-fall 20 --fps-floor 12 --gaps 3:120,9:400,16:1500`, 22 s): the front-end's series,
percentiles, 1 % low and stall counts recover what was injected — 662 frames, 26.44 fps (mock 26.44), per-second
deviation ≤ 1.0 fps, first 5 s 29.2 → last 5 s 27.8 fps, frame time p99 36.7 vs 36.3 ms, max 1535 vs 1535 ms,
1 % low 3.08 vs 3.09 fps, stalls 3 / 2 / 1 in both.

### 22.4 The ported pipeline end to end (`doom_play_adapter.py`, `results/doom_play_e2e/`)

The adapter is `doom_play`'s input peer (§17.1, over TCP on 127.0.0.1) and the writer of the session directory.
`doom_play` on the angle-patched image, **3 verifier threads + 1 expander, lead 1, CPU only, a contended box**: 60
frames, no rejection, **5.55 verified fps** after the first frame (first frame 2.03 s), 37 key events; the
front-end shows 60/60 in order, 0 skipped, 0 late; **input latency p50 460.6 / p95 528.0 / max 529.0 ms by the
front-end against p50 456.3 / max 526 ms by `doom_play`'s own accounting**; **60/60 frames == refvm** on the
committed input log (40/40 in the test). Not a speed claim (4 threads, contended): it shows the front-end works
on real verified frames today. Commands: `doom_play_adapter.py --dir DIR --frames 60 --workers 3 --expanders 1`
and `live_front.py --dir DIR --bot busy --display window`.

### 22.5 What was used

Display: **pygame 2.6.1 (SDL 2.28.4)** in `~/.pyenv/versions/3.12.6` (bundled SDL2; nearest-neighbour 2–4×),
tkinter is installed as an alternative; the window was tested on a private Xvfb (`xdotool` keys), never on the
owner's locked `:0`. Keyboard: the window's keys are the page's (arrows or WASD = directions, Ctrl, Alt, Shift,
Space, Enter, Esc, Tab, Backspace, `,` `.` digits, letters); a terminal reports no modifier press and no key
release, so there `f` = ctrl, `r` = shift, `u` = alt and a key stays held 250 ms after its last press.
Tests: `~/.pyenv/versions/3.12.6/bin/python3 -m pytest -q -s analysis/doom_live/test_live.py` (22 tests, ~2 min;
the adapter test is opt-in with `LIVE_TEST_ADAPTER=1`).

### 22.6 Sustained sessions, the report of any session directory, and the GPU driver's real sessions (2026-12-24, later)

*[draft — AI-written, pending review]*

**One report for every session.** `analysis/doom_live/session_report.py DIR` computes, from the files of a session
directory alone (the mock's, the adapter's or the GPU driver's; with or without a front-end attached): sustained fps
over the whole session and excluding the first second, the per-second series and the 30-second windows (first / last /
worst), frame time p50 / p95 / p99 / max, the 1 % low, gaps over 100 / 250 / 1000 ms, input latency percentiles (key
event → the first verified frame showing it, and → that frame on screen) over all events and per key source, and the
resource drift (RSS and RAM-disk use sampled once a second: start, after 10 s, end, slope per minute). It
cross-checks the driver's own `summary.json` and lists what the directory holds that differs from the interface text.

**Sessions against the mock** (30 fps, L = 60 ms, lead 1; CPU only, a shared machine; `run_session.py`):

| session | frames | fps displayed (verified) | excl. 1 s | 30 s windows first / last / worst | frame time p50 / p95 / p99 / max ms | 1 % low | gaps >100 / >250 / >1000 ms (largest) | latency p50 / p95 / p99 / max ms (n) | front-end RSS MB at 10 s -> end (kB/min) |
|---|---|---|---|---|---|---|---|---|---|
| busy_5min | 9002 | 29.999 (29.999) | 29.999 | 30.03 / 29.67 / 29.67 | 33.4 / 33.9 / 34.4 / 49.2 | 28.5 | 0 / 0 / 0 (49) | 85.4 / 99.8 / 101.3 / 103.1 (1233) | 37.7 -> 38.2 (82.8) |
| slow_5min | 9002 | 30.000 (30.000) | 30.000 | 30.03 / 30.00 / 30.00 | 33.4 / 33.9 / 34.1 / 43.4 | 29.0 | 0 / 0 / 0 (43) | 85.3 / 100.1 / 101.7 / 102.1 (305) | 36.0 -> 37.0 (6.5) |
| reactive_5min (window 3x) | 9002 | 30.000 (30.000) | 30.000 | 30.00 / 29.86 / 29.86 | 33.3 / 34.8 / 35.9 / 82.5 | 26.5 | 0 / 0 / 0 (82) | 102.4 / 104.3 / 106.0 / 133.4 (7654) | 199.6 -> 200.6 (176.4) |
| term_5min | 9002 | 30.000 (30.000) | 30.000 | 30.03 / 30.03 / 29.97 | 33.3 / 33.9 / 34.3 / 40.9 | 28.8 | 0 / 0 / 0 (41) | 86.2 / 100.2 / 101.5 / 103.7 (1198) | 38.9 -> 39.4 (99.7) |
| degraded_5min | 9002 | 28.796 (28.796) | 28.792 | 28.73 / 30.00 / 27.77 | 33.4 / 34.0 / 34.5 / 1459.8 | 5.8 | 18 / 14 / 4 (1460) | 86.1 / 102.0 / 838.7 / 1406.8 (1285) | 37.8 -> 37.8 (0.0) |
| busy_30min | 54002 | 29.969 (29.969) | 29.969 | 30.03 / 30.05 / 28.77 | 33.3 / 35.6 / 39.6 / 248.1 | 20.0 | 13 / 0 / 0 (248) | 87.7 / 103.6 / 109.0 / 380.4 (7261) | 36.0 -> 36.5 (16.1) |
| busy_window_30min (window 3x) | 54002 | 29.975 (29.975) | 29.975 | 30.00 / 30.12 / 28.80 | 33.3 / 37.4 / 45.3 / 230.8 | 16.6 | 25 / 0 / 0 (231) | 91.6 / 110.2 / 128.3 / 397.6 (7257) | 158.2 -> 157.7 (273.3) |
| reactive_30min (bot before the buffer reuse) | 54002 | 29.871 (29.871) | 29.871 | 30.00 / 30.02 / 27.60 | 33.3 / 39.2 / 46.3 / 612.0 | 16.1 | 31 / 2 / 0 (612) | 100.1 / 111.6 / 139.0 / 843.0 (48065) | 38.6 -> 44.0 (246.6) |
| reactive_b_30min (bot reusing its buffers) | 54002 | 29.860 (29.860) | 29.860 | 30.00 / 29.45 / 26.83 | 33.3 / 39.1 / 48.3 / 556.9 | 14.8 | 40 / 3 / 0 (557) | 100.1 / 108.8 / 145.0 / 821.3 (48987) | 36.6 -> 36.7 (-19.5) |

In every session 0 frames were skipped and 0 shown out of order, and the displayed fps equals the verified fps to
0.001. The 30-minute sessions ran while the machine's load average rose from 7 to 49–86 with other jobs: their gaps
over 100 ms are in the mock's own verified series too (5–24 per session, largest 223–602 ms), and 43 / 3 / 3 frames
were shown more than 250 ms after verification in the window / reactive sessions (0 in the others). `degraded_5min` is the mock with random stalls (150–1500 ms, one per 20 s on
average): the front-end counts the same gaps as the mock (18 / 14 / 4, largest 1,459.8 against 1,459.7 ms). These are
the mock's chosen rate, not any pipeline's speed.

**The RAM disk.** The first sessions kept every raw frame (192 KB) in `/dev/shm`: 9.9 GB for 30 minutes, 16.5 GB in
all, which filled the shared 32 GB RAM disk and killed another agent's run. A driver now keeps the newest 256 frames
(49 MB; the GPU driver's own rule), `run_session.py` archives a finished session's records without frames to disk and
removes the directory, and the tests leave nothing behind.

**Memory.** The front-end's growth of ~3 kB per frame had five parts, separated with the once-a-second series: (1) a
malloc tuning (mallopt thresholds) added earlier as a fix was itself the headless growth — 150 s with it 36,060 → 41,776 kB,
without it 37,576 kB at all 150 samples; removed; (2) per-frame and per-event records kept as Python objects (~210 B
per frame, ~350 B per key event), now packed arrays (32 B and 43 B); (3) the end-of-session RSS was read after the
final accounting (38.2 MB when the loop ended, 47.2 MB after); (4) the window's ~155 MB is pygame / SDL start-up, not
growth. (5) the reactive bot made four 215 KB numpy temporaries per frame, and the allocator's heap crept (38.6 → 44.0 MB in
30 minutes, wandering between 33.7 and 49.3 MB); it reuses its buffers now, bit-identical arithmetic. **Measured over 30
minutes (54,002 frames each, on a machine whose load average rose to 49–86 meanwhile): busy player headless 36,884 →
37,396 kB (one 512 kB step); the 3× window 161,956 → 161,500 kB; reactive bot 37,476 → 37,600 kB (MB in the table = kB / 1024).** What still grows
by design is 32 B per frame and 43 B per key event of packed records (67 kB/min at 35 fps), and the session's log files
on the RAM disk (up to ~0.4 MB/min with the reactive bot) beside the bounded 49 MB of frames.

**On the GPU driver's real sessions** (`wave15-live-input`, 19 session directories of 2026-12-24 on a loaded machine;
`results/gpu_driver_sessions/`): the report's verified fps equals the driver's `fps_decode_span` to 0.002 and its
latency per key source equals the driver's (n, min, mean, max) to 0.06 ms in all 19. What differs from the interface
text: (a) `frames.tsv` row k carries the event time of batch k−1 while the driver's `summary.json` counts an event of
batch k to the verification of frame k — read by `frames.tsv`, every latency is one frame time longer (p50 137.3
against 97.5 ms in `m1_e_p250_l1`); **which of the two is right is open** and is the driver owner's to settle; the
report gives both; (b) the driver's key map has `","` and `"."` and no `0`, and an unknown name ends its key-source
thread silently — the front-end now writes the driver's names; (c) `--peer file` and `--peer file:DIR` read a
directory and never see a key; `file:keys.json` works (read from the code; no session has used the `file` source yet);
(d) `key_commit` lists the batch's events, not the held set; frames are numbered from 1; no `measured.sustained`.

**Not done.** The front-end attached to a live GPU session, and a human at a real display: no GPU job was started
from this branch. Tests: 22 (`test_live.py`, 107 s): 22/22 with the machine's load average near 10; with it at
60–185 (other jobs, later the same evening) 4–10 of the timing tests fail per run — the mock's sleeps overshoot the
2 ms the tests allow around its closed form — while the accounting tests, exact by construction, pass every time.
