# Live keys in the network-verifying pipeline (wave 15) — notes

*[draft — AI-written, pending review]*

Branch `wave15-live-input` (from `e0d535f39`). Directive (owner, 2026-12-24): "make sure it works interactively realtime and
that we can run any similar programs with a similar level of performance"; addition (2026-12-24): "And I want to measure for
like ongoing fps" — every live or sustained measurement reports how the rate holds over a long session, always in the same
fields (§7). My half is INTERACTIVE (live keys through the pipeline that has the network check every token); another agent has
"similar programs" and the front-end.

## 1. The model (docs/DOOM_MIRROR_DRAFT.md §5, §17.2, mirrored)

* The host rule (`doom_e1m1.E1M1Tool`): batch b is delivered by the fd-0 READ that precedes frame line b (`pending =
  script(0)` at construction; after frame line k the host owes `script(k + 1)`); a batch = `02 00 00 00` + (type, code) pairs +
  `ff 00`. From the frame-0 checkpoint (`refck_e_walk7/frame00_read.pkl`) the pipeline's first verified frame line is frame 1
  (`frames_before: 1`): frame 0 is the seed.
* A trusted orchestrator IN THE WORKER (`c4_min/minparam_frames/live_play.py: LiveSession`) commits batch k = every key event
  received and not yet committed once frames 0..k-1-lead are verified (`--lead D`; D = 1: batch k at the verification of frame
  k-2). The committed log is `DIR/commits.bin` (the `keys_<name>.bin` record format); the verifier's host tool, the checkpoint
  stepper and the DRAFTER's tool read it through `load_keys("live:DIR")` (`LiveBatches.script(k)` waits until the batch is
  there). The drafter drafts with the committed batch; the network checks every token as before (a contradiction still fails
  the run); the host recomputes every READ answer from its own memory — no new trust.
* Latency of an event = arrival (the source's clock) -> the verification of frame k, the first frame computed after the READ of
  its batch k. With lead D that is (D+1)..(D+2) frame times after arrival, plus the commit's own overheads.
* Peers, ported event for event from `analysis/doom_realtime/peers/doom_peer.py`: `poisson:MEAN_MS:SEED` (= `random:` there: one
  key held at a time — press, release, press .. of ->, <-, UP, FIRE at exponential intervals; "busy player" 250 ms, "slow
  player" 1000 ms) and `bot:SEED` (the reactive Bot: it decides from each verified frame's palette indices exactly as the
  ported peer decided from the frame it was sent). `file[:DIR]` polls the front-end's `DIR/keys.json` every 2 ms.
* Interface (coordinator, 2026-12-24; unchanged): `DIR/keys.json` (read), `DIR/events.jsonl` (`key_commit` per commit: k, t,
  event_t, keys, types; `key_event` per event), `DIR/info.json` {w, h, image, ev}, `DIR/frames/f<k>.raw` (320x200x3, PLAYPAL,
  written atomically when frame k is verified; the newest 256 kept), `DIR/frames.tsv` (k, verified_t, event_t of the newest
  event of batch k-1), `DIR/summary.json`, `--record-keys FILE` (a copy of the committed log; `--keys FILE` replays it).

## 2. Three things a live session needs that the scripted pipeline did not (found by running it)

1. **Lead 0 is a cycle.** The drafter scans the frame line inside its READ handler (`handle(READ)` -> `scan()` -> `owed +=
   script(k+1)`) and the host reports frame k only when it answers that same READ. In lock-step the drafter waits for the
   verification of the frame before it, which the host can only report through the READ the drafter is waiting in. The
   minimum is lead 1 (`main` refuses 0 with this reason). Even with early frame detection lead 0 would be serial (the network
   cannot start frame k before the drafter has batch k, which cannot be committed before frame k-1 is verified).
2. **The drafter must not wait inside its request.** With lead 1 (and with a lazy rollback at any lead) the drafter reaches a
   READ whose batch is not committed yet. Waiting inside `run_chunk` hung every session: the chunk being built (up to 16.8M
   tokens) and the C-side open round were never published, so the network could not verify the frame whose verification
   would commit the batch; and a `lazy_rollback` (the drafter's draft contradicted at a chunk end: 4 in one 20 s session)
   needs the child loop to service a reset, which a blocked fast pass cannot. First session: 51 frames, then parked in
   `dp.get()` (stack by `kill -USR1`).
   Fix (`fastdraft.c fd_req_flush`, `fastdraft.py run_chunk` + the child loop, `doom_e1m1.py BatchPending`): at a READ whose
   batch is not committed the tool raises before recording anything, the round in progress is closed and published as an
   ordinary round, the chunk ends right before the request and is posted, and the child loop waits OUTSIDE the fast pass
   (its parent's messages serviced), then answers the request. A request at the first step of a chunk was already published
   this way, so nothing executed differs; the non-live path never raises (`script.available` exists only for a live session).
3. **The session's clock starts with the run.** The orchestrator is constructed before the seed (the stepper needs batch 1 at
   once: batches 0..frames_before+lead are committed at construction, idle). On a cold worker the start-up is 20+ s (the
   drafter child's build; the first run after a C change also compiles the library, 21 s); with the sources started at
   construction ~90 Poisson events piled into one batch ("latency" 20 s). `LiveSession.start(t_run)` starts the sources and the
   clock right before `V.run`; the run ends by wall time (`V.deadline`, checked in `fast_verify4.run`'s loop condition).

Also: the first draft read the WAD directory at a fixed offset (no palette -> no frame files); the commit trigger runs on the
host thread (the pipeline's frame callback, `dreq_host`), so it stays minimal (the frame files are written by a thread).
At the session's end the orchestrator appends 200,000 idle batches (`RELEASE`) so a drafter or host tool waiting at a READ
is released and the drafter's ordinary stop is serviced.

## 3. First sessions (2026-12-24, one GPU = cuda:0, LOADED machine — not measurements)

Direct `e1m1_faithful gpu ... --keys live:DIR --lead D --seconds S --peer poisson:250:1`, from the frame-0 seed, 20 s each,
back to back, each exact, each frame file written; `~/c4_runs/wave15_live_input/live.sh`, `cmp.sh`.

| session | frames | fps (decode span) | gap p50 / max ms | hangs | drafter waits for a batch | latency p50 / p95 / max ms | commit->verified p50 / max ms |
|---|---|---|---|---|---|---|---|
| b2: lead 1 (before §2.3: sources started 23 s early) | 572 | 28.7 | 32 / 113 | 0 | 572, 13.1 s | 126 / 20889 / 23351 | 98 / 104 |
| c1_l1: lead 1 | 463 | 23.4 | 43 / 131 | 0 | 463, 8.8 s | 108 / 152 / 283 | 93 / 180 |
| c1_l2: lead 2 | 409 | 20.5 | 49 / 132 | 0 | 28, 0.1 s | 178 / 225 / 236 | 156 / 194 |
| c1_l3: lead 3 | 322 | 19.5 | 40 / 3571 | 1 (start-up, t+3.8 s) | few | 202 / 284 / 3751 | — |
| c1_base: non-live, walk_7 frames 1-800 | 800 | 25.8 | — | 0 | — | — | — |

Load average 6 -> 14 during the sequence (other tenants: a gzip job, python jobs on cuda:1); the order of the fps column is the
order of the runs. What they do show: the mechanism is exact through lazy rollbacks (6 / 2 / 8 draft tokens redone, 0
contradictions in the accepted stream); with lead 1 the drafter waits at EVERY frame boundary (it is held exactly one frame
ahead of the verification frontier) and with lead 2 almost never; latency grows with the lead as the model says (2.4 frames
at lead 1, 3.6 at lead 2 at these frame times). The fps cost of a lead is a quiet-window question (§8).

Non-live sanity after the drafter change: walk_7 frames 1-110 from the seed, 110/110 equal, stream `f24ee2ee706cf443` == the
earlier records of the same job (`results/segments_walk1_fp32_*`).

## 4. Files

* `c4_min/minparam_frames/live_play.py` (new): `LiveBatches` (`script(k)`, `available(k)`), `Bot`, `LiveSession` (commits,
  frame files, latency accounting, `summary.json`, release), `configure/config`.
* `live_job.py` (new, §6): a session through a persistent worker.
* `e1m1_faithful.py`: `load_keys("live:")`; `gpu(..., live=None)` builds the session, `live.start(t_run)`, `V.deadline`, the
  frame callback commits, the common tail adds `res["live"]`; argparse `--lead/--session/--peer/--seconds/--record-keys`;
  gpu-serve passes `job["live"]`; `NS15_REFERENCE=1` replays the committed log on the reference VM (about 1 fps: offline).
* `fast_verify4.py`: the loop condition honours `self.deadline` (three lines).
* `doom_e1m1.py`: `BatchPending`; `scan()` raises it before recording a frame line whose batch is not committed; a ring of the
  last 64 decoded frames (`frame_bytes(k)`).
* `fastdraft.c`: `fd_req_flush`. `fastdraft.py`: its binding; `run_chunk` ends before a waiting request; the child loop's wait
  (messages serviced, pending chunks posted); `wait_batch_s/n` in the drafter's stats.

## 5. Rules kept

No push, no gh; every process stopped by PID (one stale session from before §2.3 ran 25 min unnoticed: found by the psm
check, killed by PID); speed numbers only under `~/c4_runs/gpu_bench.lock` (the live runs take it, so they never run beside a
queued job's measurement); the other agent's front-end mock replaced `/dev/shm/llmvm_live/t1` mid-run once — my sessions live
in `/dev/shm/llmvm_live/w15/<name>` now.

## 6. Two GPUs, live — what a second GPU can and cannot buy (design; implementation in progress)

A frame is FINAL when it is verified and every input batch it depends on is committed (the lead rule makes a committed batch
immutable). The display shows final frames.

1. **One GPU** (the mode of §1-§3): the commit clock is the GPU's own verification frontier, and lead D >= 1 is the minimum
   (§2.1). An event arrives -> committed at the next verification -> its frame j+D+1 is decoded by the same GPU -> verified
   (D+1)..(D+2) frame times after arrival, plus the commit's own overheads. At 35 fps: lead 1 = 57-86 ms, lead 2 = 86-114 ms.
2. **Lead 0 on one GPU** (the page's lock-step: an input affects the very next displayed frame) would serialise drafter and
   GPU: the drafter may not pass READ(k+1) before batch k+1 is committed, i.e. before frame k is verified, so frame k+1 is
   drafted only after frame k is decoded: 1 / (t_gpu + t_draft) ~ 28 fps. Not realtime.
3. **Two GPUs, leader + follower.** Both decode the SAME stream from the same seed with the same committed log. The leader
   runs the session of (1): it commits by the lead rule at ITS frontier. The follower commits nothing and never guesses:
   its tools wait at every READ for the leader's commit (`LiveBatches`), so it is lead-0 relative to the commits. An event
   committed when the leader verifies frame j goes into batch j+1+D; the follower is waiting at READ(j+1+D) (it may not
   pass it earlier) and decodes frame j+1+D at once: the event's frame is verified ON THE FOLLOWER one frame time after the
   commit, whatever D is -> latency 1..2 frame times = 29-57 ms at 35 fps. Throughput: one stream decoded twice at rate r
   each; the follower is throttled only by the leader (fps = min of the two GPUs). No throughput gain; the price is the
   second GPU.
   *Soundness.* A follower frame is accepted for display only if (a) the network checked its tokens on the follower as part
   of its contiguous stream, the host recomputing every READ answer (the pipeline's exactness, unchanged); (b) every input
   batch up to its READ had been committed by the leader's lead rule before the follower passed that READ (its tools block
   otherwise); (c) the leader's own verification of the same frame yields the same hash (a cross-check the one-GPU mode does
   not have; a difference fails the session). (a)+(b) is the one-GPU criterion verbatim, on the follower. No state moves
   between the GPUs: no re-seed, no jump. (The brief's "leader jumps to frontier minus D via cheap incremental re-seed" is
   not needed here and would not be cheap: a segment start costs 0.2-0.3 s warm = 7-9 frames, and network state cannot be
   copied between GPUs.)
   *Limits.* It cannot beat 1..2 frames (the event still waits for the next commit point and one decode); it cannot raise
   fps; if the leader lags, the follower waits. The reactive bot gets the same numbers (the follower never guesses, so
   nothing is thrown away).
4. **Rejected alternative:** speculation on "no new input" with rollback on one GPU (lead 0 with guesses). The wasted work
   per event is the speculation depth; with the bot (a key change nearly every frame) it degenerates to case 2.

Implementation: `LiveSession(role=leader|follower)`, `e1m1_faithful --role`. One session directory: the leader writes
`events.jsonl`, `commits.bin`, `frames_leader.tsv`, `summary_leader.json`; the follower writes `frames.tsv`,
`frames/f<k>.raw`, `summary.json` (latency at ITS verifications, read from the leader's log). The front-end reads the
follower's files exactly as in one-GPU mode.

## 7. The standard report of a live session (owner, 2026-12-24: "measure for like ongoing fps")

`analysis/doom_netspeed/r15live/live_report.py SESSION_DIR OUTDIR` -> `OUTDIR/report.json` + a fixed short table, the same
fields for a 60-second test and a 30-minute run: sustained fps over the session and excluding the first second; the
per-second fps series and fps per 30-second window (first, last, worst); frame time p50/p95/p99/max and the 1 % low; stalls
over 100 ms / 250 ms / 1 s and the largest gap; exactness (tokens checked, contradicted tokens in the accepted stream —
must be 0 —, draft tokens discarded by lazy rollbacks, rollbacks, rejected segments, hangs, timeouts); input latency
p50/p95/p99/max per key source; resource drift of the worker and its drafter (RSS, GPU memory, /dev/shm: start, end); CPU
temperature and GPU clocks / temperature over the session (the r14tw sampler at 2 Hz); the machine state at the start and
every process seen during the session. `live_job.py` records all of it for a persistent worker; `live.sh` / `base.sh` the
machine snapshots for fresh processes.

## 8. First milestone table (2026-12-24 20:10-20:42): one GPU, 60-second sessions, quick lead comparison

One GPU (cuda:0), fresh worker processes (+20-25 s start-up each, excluded from the figures), from the frame-0 seed, the
ported random peer. **Not a quiet box**: load average 8-19 (my own run is roughly half of it), and until about 20:30 two
other `c4_min` pipeline jobs of another agent (about one core and 262 MiB of GPU each) and the front-end's deno server were
resident. The quiet-machine figure for one worker is 39 fps; read the rows against each other and against each image's
baselines. Every session exact (0 contradicted tokens in the accepted stream), no hang; 2-26 draft tokens per session were
discarded by lazy rollbacks (4-13 rollbacks), as in non-live runs.

| image | session | frames | verified fps (decode span) | latency p50 / p95 / max ms | gap p50 / max ms |
|---|---|---|---|---|---|
| e8d9b910 | baseline, non-live (walk_7 1-1100, then idle to 2400) | 2400 | 28.1 / 27.8 (twice) | - | - |
| e8d9b910 | busy 250 ms, lead 1 | 1478 | 24.7 | 98 / 145 / 180 | 38 / 120 |
| e8d9b910 | busy 250 ms, lead 2 | 1513 | 25.3 | 138 / 190 / 238 | 38 / 124 |
| e8d9b910 | busy 250 ms, lead 3 | 1561 | 26.1 | 178 / 253 / 327 | 37 / 123 |
| e8d9b910 | slow 1000 ms, lead 1 | 1454 | 24.3 | 110 / 164 / 207 | 39 / 125 |
| e8d9b910 | slow 1000 ms, lead 2 (rerun 20:41, load 14-17) | 1271 | 21.2 | 180 / 274 / 333 | 45 / 132 |
| e8d9b910 | slow 1000 ms, lead 3 | 1750 | 29.2 | 190 / 233 / 269 | 32 / 128 |
| ff751b71 | baseline, non-live (as above) | 2400 | 28.1 / 26.8 | - | - |
| ff751b71 | busy 250 ms, lead 1 | 1502 | 25.1 | 100 / 144 / 202 | 41 / 115 |
| ff751b71 | busy 250 ms, lead 2 | 1690 | 28.2 | 121 / 187 / 246 | 32 / 127 |
| ff751b71 | busy 250 ms, lead 3 | 1694 | 28.3 | 169 / 211 / 268 | 36 / 124 |
| ff751b71 | slow 1000 ms, lead 1 | 1804 | 30.1 | 90 / 134 / 142 | 30 / 118 |
| ff751b71 | slow 1000 ms, lead 2 | 1802 | 30.1 | 126 / 172 / 174 | 30 / 113 |
| ff751b71 | slow 1000 ms, lead 3 | 1777 | 29.7 | 156 / 222 / 246 | 32 / 129 |

What it shows and what it does not:
* Latency grows by about one frame time per lead step (the model of §1: (D+1)..(D+2) frames): p50 is 2.3-2.7 frame times
  at lead 1, 3.3-3.8 at lead 2, 4.3-4.6 at lead 3. At 35 fps that is 66-77 / 94-109 / 123-131 ms; at 39 fps 59-69 /
  85-97 / 111-128 ms. The quiet window has to measure it; these are 25-30 fps sessions.
* fps at lead 1 is 3-5 fps below lead 2 / 3 and the baseline on the busy player (the drafter is held one frame ahead of
  the verification frontier: a chunk ends at every frame boundary and the commit path sits in it); lead 2 ~ lead 3 ~
  baseline within the noise (e: 25.3 / 26.1 / 28; f: 28.2 / 28.3 / 28). On the slow player at lead 1, ff751b71 gave
  30.1 = leads 2 / 3, e8d9b910 24.3 vs 29.2. Not settled: the quiet window runs them interleaved.
* The two images behave alike.
* Two GPUs (first build, 30 s, busy, lead 1): both exact, 409 / 409 common frames IDENTICAL on leader and follower; the
  follower's latency was 1.9 s because it started 1.5 s behind the leader and, at the same rate, stayed behind all session.
  Fixed (leader waits for the follower; the follower takes its end from the leader); the rerun is §10.
* Reactive bot (20 s, lead 1, one GPU): exact, 459 frames, 23.0 fps, 177 events in 96 commits; latency 124 / 208 / 239 ms.

## 9. Quiet-window command list (<= 15 min; fresh processes; two GPUs first) — SUPERSEDED by §17

    cd analysis/doom_netspeed/r15live          # the branch wave15-live-input (>= e7228147f)
    ./two.sh   q_two      60 1 poisson:250:1          # two GPUs, busy, lead 1, 60 s         ~1.7 min
    ./two.sh   q_two_bot 60 1 bot:1                   # two GPUs, reactive bot, lead 1, 60 s  ~1.7 min
    ./base.sh  q_e_base  cuda:0 60                    # one GPU baseline, e8d9b910           ~1.7 min
    ./live.sh  q_e_p250_l1  cuda:0 1 60 poisson:250:1  # one GPU: busy, leads 1 and 2         ~1.7 min each
    ./live.sh  q_e_p250_l2  cuda:0 2 60 poisson:250:1
    ./live.sh  q_e_p1000_l1 cuda:0 1 60 poisson:1000:1 # slow, leads 1 and 2
    ./live.sh  q_e_p1000_l2 cuda:0 2 60 poisson:1000:1
    ./table.py q ; ./table.py q_two 2>/dev/null | head -3
    for n in q_two_follower q_e_base q_e_p250_l1 q_e_p250_l2 q_e_p1000_l1 q_e_p1000_l2; do
      ${PY:-python3} live_report.py /dev/shm/llmvm_live/w15/$n /dev/shm/w15live/$n; done     # the standard tables
    # 11.9 min.  Second window (the long ones): ./live.sh q_bot_5min cuda:0 1 300 bot:1 ; ./two.sh q_two_bot_5min 300 1 bot:1 ;
    # ./two.sh q_two_busy_5min 300 1 poisson:250:1 ; then the 30-minute runs and `runs15.sh soak` (a long two-GPU replay).

## 10. Two GPUs, first working session (t4, 2026-12-24 20:53: 30 s, busy, leader lead 1; heavily loaded box)

Leader (cuda:1) 333 frames, follower (cuda:0) 334, both exact, 333 / 333 common frames IDENTICAL on the two GPUs, no hang;
11.1 fps each (another agent's worker pair had just started beside them). Latency at the FOLLOWER's verifications:
commit -> verified p50 152 ms = 1.7 frame times (one GPU at lead 1: 2.0-2.3 frame times, §3/§8); whole latency p50 202 ms.

*What the second GPU buys, said plainly.* After the commit the follower's drafter drafts the input's frame (it could not
before: the input was not committed) and its GPU decodes it: draft + decode. One GPU at lead 1 does the same, but must first
decode the frame before it (the drafter is one frame ahead, the GPU is still on the previous frame when the commit comes):
decode + decode, the draft hidden under the first. So two GPUs take one frame time off the critical path and put the
drafter's frame time back on: at 39 fps about 25.6 - 12 = 14 ms, i.e. p50 from about 2.5 to about 2.0 frame times (35 fps:
71 -> 56 ms; estimates from the structure, to be measured quiet). And the follower's figure does not depend on the LEADER's
lead: the leader may run at lead 2 or 3, where its drafter is never throttled (§8: lead 1 cost 3-5 fps), and the session
still has lead-1 latency. That is the trade: **two GPUs = full speed without the latency of the lead that full speed needs.**
No throughput gain (both GPUs decode the same stream). The first build's 1.9 s latency was the follower starting 1.5 s
behind and never catching up; the leader now waits until the follower is parked at its first commit-gated READ.

In flight at the time of writing (results on disk next turn): `~/c4_runs/wave15_live_input/soak_launch.sh 6000 1000` = the
early long two-GPU replay the owner asked for (runs15.sh `soak`: the ported 10-minute bot soak's committed key log, frames
1-6000 in six segments of 1000 through a persistent pair started from this worktree, private scratch root /dev/shm/w15f; the
reference makes the boundary checkpoints; the want is the soak's own refvm frame list; the pair is stopped at the end).

## 11. One machine life is about 2,500 frames: the input region (found by the 6000-frame replay, 2026-12-24 21:08)

The 6000-frame two-GPU replay (`soak_launch.sh 6000 1000`, relaunched with its checkpoints on disk) was **refused**:
`AssertionError: input reservation exhausted` (fast_verify4.run) in segment 2 at frame 2,491 (segments 0 and 1, frames
1-2000, were verified and equal; segment 3, seeded at frame 3000, was refused at once). It is not a pipeline defect; it
is the machine's address map:

* Every tool answer is appended to the input region: row i of it is memory byte `0xC00000 + i` (`STDIN_BASE`), the flags
  start at `0xE00000`, so i < 2^21 - 1 = 2,097,151 (`doom_frames.GAP_ROWS_FP32`), and consumed input is never evicted
  (docs/FRAMES_DOOM_FAITHFUL.md §3.3). The count `n_input` is machine state (the stubs' cursor), carried by every
  checkpoint and seam; a segment seed cannot reset it.
* The level load uses 1,906,013 bytes by frame 0 (`e8d9b910`). 191,138 are left.
* A frame of the lean images costs **70 bytes idle** (measured on the reference VM, frames 20-119, idle keys: 1.01 READ =
  6.06 bytes and **16.0 PRTF requests = 64.0 bytes** per frame — the frame line goes out in 16 printf calls and each
  returns a 4-byte result word), 72 with a key event, and 4,110 for an on-demand lump read. Measured on the soak's key
  log: 1,987,307 at frame 1000, 2,060,943 at 2000 (81 then 74 per frame) -> full at frame ~2,490.
* So a session from the frame-0 seed is at most ~2,730 frames idle, ~2,500 in play: **about 70 s at 35 fps** — for the
  replay and for a live session alike, on one GPU or two. The 60-second sessions of §8 were inside it by chance of their
  length (2,400 frames was the longest baseline).

Consequences for the owner's "ongoing fps":

1. The 6000-frame replay does not exist on this machine. What is measured instead (§13): frames 1-2400 of the same key
   log on two GPUs, repeated back to back through one persistent pair (`soak_chain.sh`).
2. A 5- or 30-minute live session does not exist either. What is measured (§14): a **chain** of live sessions through
   persistent workers, each one machine life from the frame-0 seed (the game restarts), the restart gaps included in the
   run's figures (`chain.py`). A live session now ends cleanly when fewer than 12,288 input bytes are left
   (`live_play.INPUT_MARGIN`; `live_input_region_full` in the log, `ended_by: input region full` in the result) instead
   of running into the assertion.
3. *Derived, not measured:* 64 of the 70 bytes per frame are printf result words. An image whose frame line needs no
   result word (the faithful image's PUTCHAR path costs 6 bytes per frame, §3.3 there) would make one life ~31,000
   idle frames (~15 min at 35 fps); eviction of consumed input would remove the limit and is a change of the build.
   Neither is done here.

## 12. Gates (commit `4b6d6a3ae`, frozen copy `~/c4_runs/wave15_live_input/frozen_4b6d6a3ae`)

`r15live/live_keys_gate.py` (new): one short live session, then (1) the session accepted, no hang, events committed;
(2) its committed key log replayed on the reference VM: every verified frame's hash; (3) the log through the NON-live
pipeline (`--keys FILE`): accepted, every frame equal to the reference's and the live session's. `--two`: leader and
follower both accepted, every common frame identical. `--control` (`NS15_LIVE_CTL_BATCH=K`: the drafter's copy of batch
K carries one key event nobody committed; `fastdraft._child_fast` sets `LiveBatches.tamper`).

Run by hand before the queue (12 s sessions, loaded box):
* one GPU (cuda:0): PROVEN — 243 frames, 45 key events, 243/243 == reference, replay 243/243 == reference == live.
* control: caught — the run refused at batch 60 (`first_bad`: `tool_result`, the host's `06000000 02000000 ff00`
  against the draft's `08000000 02000000 00ae ff00`); the 60 frames before it == reference.
* two GPUs (leader cuda:1, follower cuda:0): PROVEN — 217 frames, 217/217 == reference, 217/217 identical on the two
  GPUs, replay 217/217.
* non-live sanity: walk_7 1-110 on e8d9b910, one GPU: 110/110, stream `f24ee2ee706cf443` == the recorded one.

Queued 2026-12-24 21:30 (`r15live/submit15.py <frozen> 4b6d6a3ae a`, 25 jobs `w15livea-*`, 16 jobs of other agents
ahead): the netspeed gate (4 shards per GPU + the safe-mode retries, 12), its negative controls on both GPUs (2),
`src_identity`, `loop_controls14`, the persistent drafter's gates (2 + 2 sustained + its control), and the live-keys
gates (`keys-cuda0`, `keys-cuda1`, `keys-two`, `keys-ctl`). **Nothing below is a result before these are PROVEN.**

## 13. The sustained two-GPU replay (`soak_chain.sh L1 8 2400`, 2026-12-24 21:29-21:45, **LOADED machine**)

The ported 10-minute bot session's committed key log, frames 1-2400 (two segments at the same time: cuda:1 frames
1-1200, cuda:0 frames 1201-2400), 8 times back to back through ONE persistent worker pair started for the run; both
bench locks held throughout. Report: `results15/soak_L1_report.json`.

**Conditions: not a quiet machine.** Load average 26 at the start, 63 at the end (the fps falls as the load rises);
another job computing on cuda:0 throughout (`esc_reread.py`, 566 MiB), two idle workers of another agent (262 MiB
each), CPU jobs of other tenants. The quiet-machine figure for this pair is 52-59 fps on a long run (§3.32 of
FRAMES_DOOM_FAITHFUL). Gates of the commit: queued, not yet PROVEN (§12).

| | |
|---|---|
| frames verified / equal to the reference VM | **19,200 / 19,200** (8 replays x 2,400; every replay accepted, the seam at 1,200 equal, the same two stream hashes `d82f7cfddc4f` / `e8f55317123c` every time) |
| tokens checked by the network | 1,965,831,561,120 |
| fps, whole run (777.9 s, the 7 restarts included) | **24.7** |
| fps within the replays | 25.2; per replay 31.2, 33.6, 33.8, 23.7, 23.2, 23.4, 24.5, 17.5 |
| fps per 30-second window | first 34.8, last full 18.1, worst 17.7; series 34.8 29.3 26.0 37.9 31.5 34.4 32.7 26.8 26.4 18.1 22.4 23.1 24.5 25.0 17.8 23.0 24.8 21.6 29.1 25.0 20.9 17.7 18.9 22.3 18.1 |
| frame time, merged timeline of the two GPUs | p50 38.2 ms, p95 82.6, p99 119.1, max 1,040.8; 1 % low 5.9 fps |
| frame time per GPU | cuda:1 p50 71.6 / p95 134.8 / p99 184.0 / max 1,040.8 ms; cuda:0 p50 63.2 / 114.0 / 161.8 / 334.6 ms |
| gaps (merged) | 413 over 100 ms, 11 over 250 ms, 1 over 1 s |
| restart between replays (last frame of one to first of the next) | 2.2-2.8 s (the job hand-over and two segment seeds; the checkpoints are on disk) |
| worker RSS, start -> end | 2,039 -> 2,814 MB and 1,938 -> 2,796 MB: **+86 MB per replay, steady — a leak or growth in the persistent worker, not yet located** |
| worker GPU memory | 2.5 GiB each, flat |
| /dev/shm (machine-wide) | 8,277 -> 8,588 MB |

What it is: a correctness result over 19,200 frames and the standard table's shape. What it is not: a speed result —
the rate follows the load (three replays at 31-34 fps while the load was 26-35, then 23, then 17.5 at load 63).

## 14. Live sessions through persistent workers: one defect found and fixed; the chain

`chain.py NAME --minutes M --mode two|one` starts the worker(s) once and runs session after session through them
(`live_job.py`), each one machine life from the frame-0 seed (§11); `chain_report.py` is the standard table over the
whole run (restart gaps included). Per session it keeps the committed key log, the verified frames' hashes, the
orchestrator's records and a resource snapshot under `~/c4_runs/wave15_live_input/chains/NAME/sNN`; nothing stays in
/dev/shm.

**Defect (the first chain, T2, 22:07):** a served job's live configuration was thrown away — `gpu(..., live=None)`
began with `live = None`, so a session through a persistent worker always ran with the defaults: role solo, 60 s, no
key source. T2's two "leader / follower" sessions were two solo sessions writing one directory (0 key events, 5 fps).
The path had never been run. Fixed (`live_cfg`); `chain.py` now refuses a session whose summary has the wrong role or
no key event, and the gate has a served mode (`live_keys_gate.py --served [--two]`: two sessions back to back through
persistent worker(s), each replayed on the reference VM).

After the fix (22:21-22:27, load average **131-156**, not a measurement of speed):
* one GPU, three 20-second sessions through one worker: each accepted as `solo` with key events, 168 / 219 / 157 frames,
  every frame equal to the reference replay of its committed log.
* two GPUs, two sessions through one pair: both accepted (leader + follower roles, key events), 19 / 97 frames, every
  frame equal to the reference replay and identical on the two GPUs (116/116) — and 8 gaps over 1 s: at that load the
  pair made 1-5 fps. The gate's old floor of 5 frames per second refused it; the gates now require 20 (10 served)
  verified frames and report hangs instead of judging them — they are not speed tests.

## 15. The front-end agent's four points (coordinator, 2026-12-24 ~22:27) — settled

1. **One frame of latency: frames.tsv was right, summary.json was one frame short.** Measured on the reference VM
   (e8d9b910, idle log + one event in batch 40): RIGHT -> the first differing frame is **41**; UP -> 41; FIRE -> 45 (the
   weapon's own delay). The READ that follows frame line 40 is the one that returns batch 40 (`04000000 00ae ff00`), so
   **frame k + 1 is the first frame that can show a key of batch k**. `summary.json` now counts latency to the
   verification of frame k + 1 (`latency_definition` says so); `frames.tsv` row k keeps the event time of batch k - 1
   (now stated in `info.json`); `chain_report.py` the same. **Every latency figure in §3, §8 and §10 above is one frame
   time too short** (e.g. m1_e_p250_l1: p50 137 ms, not 97.5). With lead D the true figure is (D+2)..(D+3) frame times
   on one GPU; the model lines of §1 and §6 are short by the same frame.
   *Where the frame goes (structure, read from `E1M1Tool`):* at the READ after frame line k the tool scans the line and
   FETCHES batch k + 1 (`owed += script(k + 1)`) although it delivers batch k; batch k + 1 is delivered one READ later.
   So a batch must be committed a whole frame before it is delivered. A tool that fetched batch k at the READ that
   delivers it would take one frame time off every latency (same bytes, same stream, same checks). Not done here: it
   changes the tool's checkpointed state and the drafter's wait point, and needs its own gates.
2. **Unknown key names:** `LiveSession.event` logs `key_unknown` and ignores the event; the source's thread goes on.
   The map now has the front-end's names (`comma`, `period`, `0`) and the browser's (`ArrowLeft` .., `Control`,
   `Escape`, `" "`).
3. **`--peer file`, `file:DIR`:** read a directory and never saw a key. Now `file` = the session directory's
   `keys.json`, `file:NAME.json` = that file in it, `file:/dir` = its `keys.json`, `file:/path/x.json` = the file; the
   path is logged (`key_source_file`). The snapshot already there when the run starts is timed at the start (its old
   `t` would count the worker's start-up as latency).
4. `key_commit` carries `held` (the keys held once the batch is applied) besides the batch's events; `info.json` has
   `first_frame` (1 from the frame-0 seed: frame 0 is the seed) and the meaning of the `frames.tsv` columns;
   `summary.json` has `measured.sustained` with the field names and definitions of the front-end's `frame_series`.

**A fifth defect, found on the way: the batch format.** The first build put `02 00 00 00` in front of every committed
batch (the length word of a `keys_<name>.bin` record header read as data). Doom read it as two key events of key 0 per
tic; on the reference VM 60 frames of such a log equal the idle log's, so no frame of the earlier sessions is known to
be wrong, but the logs were not the page's format and cost 4 of the input region's bytes per frame. A batch is now the
(type, code) pairs + `ff 00` and nothing else, as in the ported side's committed logs (`bot_1_keys.bin`).

`test_live_play.py` (CPU, no network): the four spellings of the file source with a real keys.json, unknown names,
the batch bytes, the held sets, latency to frame k + 1, `measured.sustained`, `info.first_frame` — PROVEN.

*Load on the box (the coordinator's question).* Mine in the last hours: the replay chain 21:29-21:45 (two workers,
3.5-4.2 cores each, plus their drafter and hash threads: about 10-16 of the load), the chain and gate runs
22:07-22:10 and 22:21-22:27 (the same two workers), single-core reference replays. The load of 60-185 is not mine:
`go test`, pytest and postgres jobs, video jobs, another agent's workers. Everything measured today is under it.

**A real session with the front end's `file` key source (front1, 22:46, one GPU cuda:0, 45 s, lead 1; load average
44-62 — LOADED, not a speed figure).** `live.sh front1 cuda:0 1 45 file` with the front-end agent's
`live_front.py --dir /dev/shm/llmvm_live/w15/front1 --display none --bot busy` (its headless busy bot writing
`keys.json`; run from its worktree at `e7f717cbb`, unchanged). Records: `results15/front1/`.

| | |
|---|---|
| verified / displayed frames | 407 / 407 (none skipped, none out of order, none shown later than 250 ms after verification) |
| accepted by the network | yes: 46,060,500,150 tokens checked, 0 contradicted in the accepted stream; 4 draft tokens discarded in 2 rollbacks |
| key events from keys.json | 186 written by the front end, 184 committed (2 after the last commit), 0 unknown names |
| fps | 9.09 whole session, 9.09 excluding the first second (the front end's displayed fps: the same) |
| frame time | p50 94.9 ms, p95 193.8, p99 308.3, max 976.4; 167 gaps over 100 ms, 13 over 250 ms, 0 over 1 s |
| latency, event -> frame verified | driver's summary: p50 374.3 / p95 980.9 / max 2,114.0 ms (n 182); the front end's `session_report.py` from frames.tsv: 371.7 / 980.9 / 2,114.0 — the two now agree (p50 differs by the percentile convention) |
| latency, event -> on screen | p50 377.7 / p95 986.3 / max 2,122.2 ms (the front end's cost: 3.9 ms p50) |
| event -> commit | p50 55.0 ms, p95 202.1 |

The front end's remaining "differences from the interface text" after this run: frames.tsv starts at k = 1 (stated in
`info.json` `first_frame`); row k carries batch k - 1's event time (stated in `info.json`; the driver's summary now
counts the same frame); the newest 256 raw frames only.

## 17. Quiet-window command list (supersedes §9)

Preconditions: the proof queue frozen by PID and no other GPU user (the scripts take `gpu1_long.lock` and
`gpu_bench.lock` themselves and wait for them; they never stop anybody's process); the seeds in `/dev/shm/w14f`
(`prefix_e_fp32.pkl`, `refck_e_walk7/frame00_read.pkl`); the replay's checkpoints on disk
(`~/c4_runs/wave15_live_input/w15/refck_soak/frame00_read.pkl`, `frame1200_read.pkl`, `want.json` — they are there).
Branch `wave15-live-input` at the gated commit. Every run starts its own workers and stops them by PID.

    cd analysis/doom_netspeed/r15live
    PY=~/.pyenv/versions/3.12.6/bin/python3
    # window A, about 17 min: the sustained replay and the two 5-minute live chains
    ./soak_chain.sh QA 4 2400                                              # two-GPU replay, 4 x 2,400 frames      ~4 min
    $PY chain.py QA_two --minutes 5 --mode two --peer poisson:250:1        # live, two GPUs (leader cuda:1)         ~6.5 min
    $PY chain.py QA_one --minutes 5 --mode one --dev cuda:0 --peer poisson:250:1   # live, one GPU                  ~6.5 min
    # window B, about 65 min: the 30-minute runs
    $PY chain.py QB_two --minutes 30 --mode two --peer poisson:250:1
    $PY chain.py QB_one --minutes 30 --mode one --dev cuda:0 --peer poisson:250:1
    # optional, 6.5 min each: the reactive bot; the leader at lead 2 (its drafter never throttled, §8)
    $PY chain.py QA_two_bot --minutes 5 --mode two --peer bot:1
    $PY chain.py QA_two_l2  --minutes 5 --mode two --lead 2 --peer poisson:250:1
    # the tables (each run prints its own at the end; again with:)
    $PY soak_report.py ~/c4_runs/wave15_live_input/soak/QA
    for n in QA_two QA_one QB_two QB_one; do $PY chain_report.py ~/c4_runs/wave15_live_input/chains/$n; done

Each live session is one machine life from the frame-0 seed and ends at 60 s or when the input region is nearly full
(§11: at 39 fps a life is about 64-70 s, so sessions may end by `input region full`); the chain's whole-run fps counts
the restarts.

## 16. The 5-minute live chains (2026-12-24 23:05 on, **LOADED machine**: load average 32-87, GPUs at 30-40 % because the
pipeline's CPU threads are starved; gates of the code queued, not yet PROVEN)

### 16.1 Two GPUs, first run (`chain.py L5two --minutes 5 --mode two --peer poisson:250:1`, 23:07-23:13) — exact, and a design defect

`results15/chain_L5two_nothrottle_report.json`. Leader cuda:1 (lead 1), follower cuda:0, five sessions through one
persistent pair, the ported busy player.

| | |
|---|---|
| sessions / verified frames (follower) | 5 / 1,508; every session accepted in its role |
| frames identical on the two GPUs | 1,508 / 1,508 |
| tokens checked / contradicted in the accepted streams | 194,524,896,685 / 0 (7 rollbacks, 0 tokens discarded) |
| sustained fps | 5.02 whole run (300.7 s, the 4 restarts included); 5.24 within sessions; 5.33 excluding each first second |
| fps per 30 s | first 4.6, last full 7.9, worst 3.3; 4.6 4.7 5.6 3.9 4.8 4.7 3.3 5.0 5.5 7.9 |
| frame time | p50 168.1 ms, p95 336.0, p99 467.3, max 975.4; 1 % low 1.6 fps |
| gaps within sessions | 1,399 over 100 ms, 228 over 250 ms, 0 over 1 s; restarts 4, p50 4.7 s, max 6.2 s |
| **input latency (to frame k + 1 on the follower)** | **p50 4,463 ms, p95 15,081, p99 16,640, max 16,896 (n 950)** |
| worker RSS start -> end | 1,884 -> 2,488 MB and 1,873 -> 2,411 MB (+120 MB per session); GPU memory 2.56 GiB each; /dev/shm 8,384 -> 8,385 MB |

The latency is a defect, not the load: **the leader ran ahead of the follower.** Per session the leader verified 409 /
353 / 409 / 325 / 353 frames to the follower's 292 / 305 / 300 / 290 / 321 (the follower's GPU and cores were the
busier ones), and nothing held the leader back: every committed event then waited in the log until the follower got
there (per session the follower's p50 8.5 / 6.9 / 7.7 / 2.3 / 1.8 s, while the leader's own was 0.4-0.6 s). §6 said "the
follower is throttled only by the leader" and missed the other direction; with two GPUs of equal speed a difference of
1 % already costs 0.6 s per minute.

Fix (`live_play.LiveSession._wait_follower`): before the leader commits at its verification of frame k it waits until
the follower has verified frame k + lead - 1 — the last frame the follower can report before that commit (it is then
at, or one decode from, the READ that waits for it). Holding back the commit stops the leader's drafter at its next
READ, so the pair runs at the slower GPU's rate. The wait is bounded (5 s; three timeouts end the waiting and are
logged as `follower_lag`); `summary_leader.json` reports `follower_sync` (waits, seconds, timeouts).

### 16.2 One GPU (`chain.py L5one --minutes 5 --mode one --dev cuda:0 --peer poisson:250:1`, 23:35-23:40)

`results15/chain_L5one_report.json`. **Load average 62 at the start, 250 at the end** — the most loaded run of the
day; a correctness and bookkeeping result, not a speed result.

| | |
|---|---|
| sessions / verified frames | 5 / 2,458 (469, 584, 400, 555, 450); every session accepted, each ended by time |
| tokens checked / contradicted in the accepted streams | 290,270,383,130 / 0 (6 rollbacks, 0 tokens discarded) |
| sustained fps | 8.22 whole run (299.2 s, the 4 restarts included); 8.48 within sessions; 8.63 excluding each first second |
| fps per 30 s | first 5.7, last 10.0, worst 3.2; 5.7 9.9 8.0 11.2 3.2 8.1 8.6 9.4 7.8 10.0 |
| frame time | p50 99.3 ms, p95 193.1, p99 328.7, max 1,297.7; 1 % low 2.2 fps |
| gaps within sessions | 1,202 over 100 ms, 58 over 250 ms, 1 over 1 s; restarts 2.8 / 5.7 / 5.3 / 3.5 s |
| input latency (to frame k + 1) | p50 394.3 ms, p95 1,361.1, p99 5,612.9, max 7,271.5 (n 1,186); commit -> verified p50 329.2, p95 806.5 |
| worker RSS after sessions 1..5 | 2,167 / 2,224 / 2,331 / 2,414 / 2,484 MB (1,884 before the first): **+57 to +107 MB per session** |
| drafter RSS, GPU memory, /dev/shm | 18 MB; 2.5-2.6 GiB; 8,280 -> 8,281 MB |

* p50 latency is 4 frame times at this rate (lead 1: (D+2)..(D+3) = 3..4 frames, §15). The tail (p99 5.6 s) is the
  start of each session under this load: the first frame of a session came 2.8-5.7 s after the previous one's last.
* **Worker memory grows per job, not per frame:** about +80 MB per session here (400-580 frames each) and +86 MB per
  replay in §13 (1,200 frames per worker). Thirty one-minute sessions would add about 2.4 GB. Not located (a retained
  per-job host state is the suspect); a 30-minute run needs it fixed or the workers restarted.
* **Input bytes per frame in live play: 81-89** (41,592 bytes over 469 frames in session 0; lump reads on demand come
  on top of the 70-72 of §11). With the 12,288-byte margin one machine life is about 2,000-2,200 frames: **at 35-39
  fps a session ends by `input region full` after 52-63 s**, before its 60 seconds or just at them.

### 16.3 Two GPUs with the leader waiting for the follower (`chain.py L5twoB --minutes 5 --mode two --peer poisson:250:1`, 00:00-00:06)

`results15/chain_L5twoB_report.json`. Load average 51-81 (107 over the previous 5 minutes): LOADED, not a speed result.

| | 16.1 (leader free) | **16.3 (leader waits)** |
|---|---|---|
| verified frames (follower) / leader's per session | 1,508; leader 409 353 409 325 353 vs 292 305 300 290 321 | **2,193**; leader 421 482 589 420 281 vs **421 481 589 420 282** |
| every session accepted; frames identical on the two GPUs | yes; 1,508 / 1,508 | yes; **2,192 / 2,192** |
| tokens checked / contradicted in the accepted streams | 194.5e9 / 0 | 255,499,865,950 / 0 (7 rollbacks, 0 tokens discarded) |
| sustained fps: whole run / within sessions / excl. each first second | 5.02 / 5.24 / 5.33 | **7.32 / 7.65 / 7.78** (299.7 s, 4 restarts of 3.0 / 7.6 / 3.0 / 3.4 s) |
| fps per 30 s | worst 3.3 | first 5.7, last 7.1, worst 5.7; 5.7 7.4 6.8 8.3 6.9 10.4 6.5 6.7 7.2 7.1 |
| frame time p50 / p95 / p99 / max | 168 / 336 / 467 / 975 ms | 117.9 / 208.9 / 277.4 / 1,666.1 ms; 1 % low 2.0 fps |
| gaps within sessions over 100 / 250 / 1000 ms | 1,399 / 228 / 0 | 1,565 / 37 / 2 |
| **input latency p50 / p95 / p99 / max** | 4,463 / 15,081 / 16,640 / 16,896 ms | **449.4 / 768.2 / 1,154.5 / 1,914.9 ms** (n 1,149); commit -> verified p50 381.5, p95 631.6 |
| the leader's waits for the follower, per session | - | 4.0-17.8 s in 167-442 waits; one 5-second timeout in session 1 |
| worker RSS after sessions 1..5 | +120 MB per session | leader 2,128 2,205 2,283 2,075 2,006 MB; follower 2,092 2,182 2,252 1,983 1,836 MB |

* The defect of 16.1 is gone: the two GPUs stay within a frame of each other and the latency is the pipeline's, not
  the lag's. p50 is 3.8 frame times at this rate (one GPU, 16.2: 4.0) — under this load the two modes cannot be told
  apart; whether the second GPU takes the one frame off that §10 expects is a quiet-window question.
* The fps is the slower GPU's (the leader waited 4-18 s per session); the higher figure than 16.1's is the box, not
  the change.
* Worker memory: grew for three sessions and then FELL (2,283 -> 2,006 MB) with the box under memory pressure — so
  the +80 MB per job of 16.2 and §13 is not established as a leak. Open.

## 18. Status at hand-over (2026-12-25 00:10)

* **Gates** (proof queue; verdicts in `~/c4_runs/proof_queue/done/w15live{b,c}-*.json`). Shared-code gates on commit
  `9c6c06f25` (`w15liveb-*`: fastdraft / e1m1_faithful / fast_segments / fast_verify4 / doom_e1m1 as they are at HEAD;
  the commits after it change `live_play.py` and the r15live scripts only): PROVEN so far `srcid-fp32`,
  `gate-fp32-cuda0-s0of4`, `-s1of4`; running / pending the other 10 netspeed shards, the two negative-control jobs,
  `loopctl14`, the persistent drafter's five. Live-keys gates on commit `405074bd0` (`w15livec-keys-*`): `keys-unit`
  PROVEN; pending `keys-cuda0`, `keys-cuda1`, `keys-two`, `keys-ctl`, `keys-served-cuda0`, `keys-served-two`. Run by
  hand on earlier commits (§12, §14): the one-GPU, two-GPU, control and served gates passed and the non-live stream
  was `f24ee2ee706cf443`. **Until the queue says PROVEN, §13 and §16 are unrated measurements.**
* **Measured, all on a loaded machine:** the replay 19,200 / 19,200 frames (§13); the 5-minute chains (§16.2 one
  GPU, §16.3 two GPUs); a real front-end session (§15).
* **Not done:** the 6000-frame replay and any single session longer than one machine life (they cannot exist: §11);
  the 30-minute chains (a 30-minute hold of the bench locks would time out queued gate jobs, and the box was at load
  50-280; they are in §17); every quiet-machine number; the tool's late fetch of a batch (one frame of latency, §15.1);
  the worker's memory growth (§16.2, §16.3); docs outside this file (nothing is gated yet).
* /dev/shm: nothing of this work is left but the small session records of the first agent's runs (raw frames and
  release logs pruned); no worker of this work is alive.
