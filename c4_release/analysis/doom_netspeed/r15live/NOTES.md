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

## 9. Quiet-window command list (<= 15 min; fresh processes; two GPUs first)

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
