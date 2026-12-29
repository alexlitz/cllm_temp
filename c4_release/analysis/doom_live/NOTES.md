# doom_live — the human-facing front-end of interactive realtime Doom (wave 15, `wave15-live-front`)

*[draft — AI-written, pending review]*

Scratch: `/dev/shm/llmvm_live/<name>` (a session directory while it runs: at most 256 raw frames = 49 MB; removed by
`run_session.py` at the end), `/home/alexlitz/c4_runs/wave15-live-front/` (logs; `sessions/<name>/` = every finished
session's records without raw frames, 2-7 MB per 5-minute session, 17-45 MB per 30-minute one; 142 MB in all). `/dev/shm/llmvm_live/w15/` is the other agent's (GPU driver): not mine.
Python: `~/.pyenv/versions/3.12.6/bin/python3` (pygame 2.6.1 / SDL 2.28.4, numpy, pytest 9; the system `python3` 3.14 has
numpy + tkinter + python-xlib but no pygame, so it runs every mode except `--display window`).

## Files (all under `c4_release/analysis/doom_live/`)

| file | what |
|---|---|
| `liveproto.py` | THE directory protocol (keys.json atomic writes, robust reads, incremental frames.tsv reader, percentile helpers) |
| `keymap.py` | key names <-> Doom keycodes (the deployed page's KEYMAP) and the keys-mode batch bytes |
| `live_front.py` | the front-end: key sources (busy / slow / poisson / reactive / keyboard: X11 window or raw terminal), displays (window / none / ppm), the loop, the accounting, `summary_front.json`, the printed summary |
| `sustained.py` | sustained-play statistics of a frame-time series (one implementation for displayed and verified frames) |
| `mock_driver.py` | CPU stand-in for the driver: lead-D commit model with known latencies; degrading mode |
| `doom_play_adapter.py` | serves the same protocol from the ported pipeline's `doom_play` (optional item 4) |
| `session_report.py` | THE sustained-play report of any session directory, from its files alone (mock, adapter, GPU driver; with or without a front-end): `session_report.py DIR [--out D] [--driver-out D]`, `--table DIR..` |
| `test_live.py` | 22 tests (`python3 test_live.py` or pytest; 107 s; nothing left on the RAM disk). 22/22 at 21:27 with the load average near 10; at 22:15-22:25, with the load average at 60-185 from other jobs, 4-10 of the timing tests fail per run (different ones each time): the mock's sleeps overshoot its closed form by more than the 2 ms the tests allow, frames are lost at a starved start-up. The accounting tests (exact by construction) pass in every run |
| `run_session.py` | one collected session against the mock: `results/<name>/` (summaries, `report.json`, `report.txt`), records archived to disk, session directory removed |
| `results/` | `doom_play_e2e/` (real pipeline), the sustained sessions (`*_5min`, `*_30min`), `gpu_driver_sessions/` (the report on the GPU driver's real sessions) |

## What is established (with the evidence)

- **Key model of the ported pipeline** (`docs/DOOM_MIRROR_DRAFT.md` §5.1, §17; `src/bin/doom_play.rs`):
  Doom reads one input batch per tic; after frame line k the host owes batch k; frame k is the first frame computed
  after the READ of batch k. `--lead D` commits batch k once frames 0..k-1-D are verified (`lead_ok`:
  `shown >= kb - d`); `inf` commits as soon as the draft asks (the in-flight window, ~2 frames, limits it).
  A committed batch = every key event received and not yet committed = bytes `type, code, ... , ff 00`.
  Latency of an event = arrival -> the wall time frame k (its batch) is verified.
- **The deployed page's keyboard rules** (`analysis/doom_realtime/web/canonical.html` KEYMAP, same in
  `web_canonical`): `e.key` -> Doom keycode: ArrowRight 0xae, ArrowLeft 0xac, ArrowUp 0xad, ArrowDown 0xaf,
  Escape 27, Enter 13, Tab 9, Backspace 127, Control 0x9d, " " 32, Alt 0xb8, Shift 0xb6, "," 44, "." 46,
  y 121, n 110, 1..9 49..57. keydown/keyup -> `pipe.keyEvent(0|1, code, e.timeStamp)`; `_commitBatch(k)` takes
  every pending event; latency = `now - t` at the first checked frame whose batch was READ before its last step.
  Doom's default bindings: ctrl = fire, space = use, shift = speed (run), alt = strafe modifier, , . = strafe.
  The brief says "alt (use)": in Doom's defaults and the page, **space is use and alt is the strafe modifier**;
  the front-end emits the interface's names regardless.
- **Peers** (`peers/doom_peer.py`): `random:MEAN_MS:SEED` = Poisson press/release of one of RIGHT, LEFT, UP, FIRE
  (one key held at a time); `bot[:SEED]` = reactive on luminance; `replay:FILE`. doom_play: "a key-event thread
  starts when frame 0 is verified" -> the front-end's Poisson players start at the first displayed frame.
- **Frame line formats** (c4_min): original = 2 hex/pixel; planar = low-nibble plane then high-nibble plane;
  word-hex (`--wordhex`) = 16,000 little-endian u32 printed `%08x`, byteswap each 4-byte group. All give
  64,000 palette indices (320x200) -> PLAYPAL -> RGB (`c4_min/doom_indefinite/common.py:frame_bytes`,
  `c4_min/minparam_frames/doom_e1m1.py:decode_frame_line`).
- **Box**: Xorg `:0` with i3, locked by i3lock (do NOT pop windows there); `Xvfb`, `xdotool`, `xev`, `xwininfo`
  installed for private display tests. `time.sleep(1 ms)` overshoot p50 57 us. xdotool's `search --name` needs a
  whole-name pattern and `--onlyvisible` misses an unmanaged window: find the window with `xwininfo -root -tree`.
- **xdotool key injection costs ~12 ms of its own** (process start to exit): the front-end had written keys.json
  12 ms before `xdotool keydown` returned -> that measurement is only an upper bound; the front-end's own costs are
  the loop period (p50 0.02 ms + 0.5 ms sleep; max 0.4-6 ms while a frame is blitted) and the write (p50 50-80 us).

## Interface (fixed by the coordinator; `liveproto.py` is its one implementation)

DIR (default `/dev/shm/llmvm_live/<session>`): front-end writes `keys.json` atomically
`{"t","seq","keys":[names]}` on every key change (and once at start, before it waits for info.json); reads `info.json`,
`frames/f<k>.raw` (w*h*3), `frames.tsv` (`k verified_t event_t`), `events.jsonl`
(`{"event":"key_commit","k","t","event_t","keys"}`), `summary.json`. Key names: `up down left right ctrl alt shift
space enter esc tab backspace , .`, digits `1`-`9`, letters `a`-`z` (the page maps only y, n; the rest are ASCII, Doom
ignores unbound keys). The two strafe keys go out as `","` and `"."` (the GPU driver's names; `comma` / `period` are
accepted as aliases here) and `0` is not sent unless `--all-keys`: the GPU driver's key map has no `0`, `comma` or
`period`, and an unknown name raises in its key-source thread (see "The GPU driver's real sessions" below).
The driver keeps only the newest 256 raw frames (`liveproto.KEEP_RAW`, the GPU driver's value; mock `--keep-raw N`).

Recommendations to the driver's owner (not in the interface text):
1. keys.json is a snapshot, not events: poll it fast (<= 0.2 ms; the mock's watcher) or inotify `IN_MOVED_TO` on DIR.
   A polling reader sees the net change of a burst (the reactive bot changes several keys ~50 us apart); a press and
   a release between two commits cancel (inherent to snapshots).
2. Write `frames/f<k>.raw` via temp + rename, THEN the frames.tsv line: the front-end keys off the tsv line and
   checks the raw file's size (waits up to 50 ms for a short file).
3. `event_t` of a batch = the newest event time in it; older events of the same batch resolve by "first frame with
   event_t >= t" (batches are committed in order) and the front-end cross-checks inclusion against events.jsonl.
4. `summary.json` should carry `measured.sustained` (the same `sustained.frame_series` over the verified times) so
   the front-end's reconciliation line can be computed; displayed fps <= verified fps, the difference is the
   front-end's cost (display_lag_ms).

## Measured (mock: 30 fps, L 60 ms, lead 1, depth 2 -> latency = wait 0-33 + 67 ms; `--display none` unless said)

| key source | events | latency p50 / p95 / max ms, front-end | mock's own record | display lag p50 / max ms | keys.json write p50 us |
|---|---|---|---|---|---|
| busy (250 ms) | 17 | 81.4 / 100.6 / 102.1 | 80.8 / 99.5 / 99.6 | 1.0 / 7.1 (one outlier under load) | 75 |
| slow (1000 ms) | 7 | 92.6 / 99.2 / 99.2 | 92.0 / 98.0 / 98.0 | 1.0 / 1.7 | 78 |
| reactive:5 | 55 common (77 front-end) | 100.1 / 100.8 / 101.6 | 98.5 / 99.0 / 99.1 | 1.6 / 2.8 | 71 |
| terminal keyboard (pty) | 32 | 85.1 / 98.7 / 99.3 | closed form 67-100 | 0.8-1.5 | 65 |
| window:2 + xdotool keys (Xvfb) | 48 | p50 ~100 (printed in the test) | | 2.0 / 4.3 (blit+flip p50 1.1 ms) | 76 |

The reactive bot's events sit at the maximum: it fires right after a frame is displayed, just missing the commit of
that instant (batch k+2 committed at V_k), so it waits a whole period.

Display lag: `none` p50 0.8-1.0 ms (poll 0.5 ms + read 192 KB from tmpfs); `ppm` +0.12 ms; `window:2` p50 2.0 ms,
`window:3` p50 2.9 ms (blit+flip p50 1.1 / 1.7 ms). Main loop iteration p50 0.02 ms, max 0.4-6 ms (a blit under load).

Atomicity: a pattern writer (95k writes / 2 s) and the front-end itself (84k writes / 3.4 s, `--bot poisson:0.000001`)
against a reader: 0 inconsistent reads of keys.json.

The mock model in other regimes matches its closed form (`test_mock_regimes`): lead 0 (depth 1): cadence 60.08 ms,
commit->verified 60.2; lead inf window 3: 33.34 / 100.1; 60 fps asked with L 60 lead 1: 30.04 / 60.2 (cannot keep up);
20 fps, L 40, lead 2 window 4: 50.00 / 150.1.

Degraded mock (fps falls 20 %/min towards 12, gaps 120 / 400 / 1500 ms at 3 / 9 / 16 s): front-end 662 frames,
26.44 fps (mock 26.44), per-second deviation <= 1.0 fps, frame time p99 36.7 vs 36.3 ms, max 1536 vs 1535 ms,
1 % low 3.08 vs 3.09 fps, stalls 3 / 2 / 1 in both; RSS 39 MB flat.

**The real pipeline through the adapter** (`results/doom_play_e2e/`): doom_play on the angle-patched image, 3 verifier
threads + 1 expander, lead 1, CPU only: 60 frames, no rejection, **5.55 verified fps** after the first frame (first
frame 2.03 s), 37 key events; the front-end shows 60/60 in order, 0 skipped, 0 late; **input latency p50 460.6 /
p95 528.0 / max 529.0 ms by the front-end vs p50 456.3 / max 526 ms by doom_play**; **60/60 frames == refvm** on the
committed input log. Not a speed measurement (4 threads, contended box); it shows the front-end works on real frames.

## Status (2026-12-24, after the takeover)

- [x] keymap.py, liveproto.py, mock_driver.py (+ degrading mode, `--keep-raw`, `--dialect gpu`), live_front.py (+ sustained
      accounting, journals, `--resummarize`, resource series), sustained.py, session_report.py, test_live.py (22 tests),
      doom_play_adapter.py, run_session.py
- [x] RAM disk: bounded (below). Memory: bisection finished (below); 30-minute sessions in the table.
- [x] `session_report.py` runs on the GPU driver's real session directories (19 of them: fps and latency equal its own
      `summary.json`); differences from the interface listed below.
- [x] docs: DOOM_MIRROR_DRAFT.md §22 (+ §22.6), FEATURE_MATRIX.md (row + footnote [^live]), TODO_2026_12_21.md
- [ ] NOT done: the front-end attached to a live GPU session (`--peer file:keys.json` on the driver side). No GPU job was
      started from this branch; no real session has used the `file` key source yet (no `keys.json` in any of its
      directories). A human at the X11 window on the owner's display (only Xvfb + xdotool here).

## The RAM disk (the incident and the fix)

The first sessions kept every raw frame (192 KB each) in `/dev/shm`: 1.66 GB per 5-minute session and 9.9 GB for the
30-minute one, ~16.5 GB in all, which filled the shared 32 GB RAM disk and killed another agent's run. Now:
`liveproto.write_raw_atomic(d, k, data, keep=256)` removes frame k-256 as it writes frame k (the mock and the adapter use
it; the GPU driver does the same with its own `KEEP_RAW = 256`), so a session holds at most 49 MB of frames however long it
runs (measured: 48-60 MB per session directory during the 30-minute sessions, logs included; `test_raw_frames_bounded_window`: 600 frames
at 100 fps with a window of 32 -> never more than 32 files, all 600 displayed, 0 raw errors). `run_session.py` copies the
session's records without frames to `~/c4_runs/wave15-live-front/sessions/<name>/` (2-7 MB per 5 minutes), writes the
report and removes the session directory. `test_live.py` removes `/dev/shm/llmvm_live_test` at the end, under pytest too.

## Memory of the front-end (the bisection's end)

What was seen: RSS 34 -> 38 MB over 1,352 frames headless (~3 kB/frame), and 35 -> 316 MB in the first 30-minute window
session. Five separate things (the fifth, the reactive bot's buffers, is under the 30-minute table), each measured with a once-a-second RSS series (`front_resource.tsv`), not start / end:

1. **The growth of the headless loop was the malloc tuning itself.** `tune_malloc()` (mallopt: mmap threshold 64 KB, trim
   threshold 128 KB), added after the first 30-minute session as a fix, makes RSS wander upward: 150 s busy headless
   **with** it 36,060 -> 41,776 kB (slope 1,080 kB/min, steps up and down); **without** it 37,576 kB at every one of 150
   samples (slope 0.0). In the window: with it between 154,628 and 163,112 kB, without it 157,400 -> 157,912 kB (one
   512 kB step). tracemalloc over the same 150 s: Python-level allocations grew 220 kB in all (55 B/frame: the key event records
   and the packed frame arrays) -- so it was never the journal write or the 1,700 Hz stat loop. `tune_malloc` is removed.
2. **Records that grow with the session**, now packed: frames shown were tuples of floats (~210 B/frame = 11 MB per 30
   min), now four arrays (32 B/frame = 1.7 MB per 30 min at 30 fps); key events and keys.json writes were tuples + lists
   (~350 B/event; the reactive bot makes ~26 events/s = 0.5 MB/min), now arrays (43 B/event); the loop-time list (one
   float per iteration at 1,700 Hz) was already a ring of 20,000. What remains is 32 B per frame and 43 B per key event:
   67 kB/min of frame records at 35 fps plus 10 kB/min for a busy player. Not zero, by choice: the summary needs them.
3. **`rss_end_kb` was read after the final accounting**, which loads events.jsonl and builds the summary: 39,116 kB when
   the loop ended, 48,332 kB after the accounting (busy_5min). `rss_loop_end_kb` and the series are now recorded as well.
4. **The window's ~155 MB is its start-up** (pygame + SDL + the X connection: 37 MB before the window, 154-158 MB
   right after), not growth.

5. **The reactive bot's temporaries.** Its RSS moved between 38 and 47 MB within 100 s and crept upward over 30 minutes
   (table below) with no Python object growing (tracemalloc: 0.5 MB in 90 s, the loop ring filling): four numpy
   temporaries of 215 KB per frame, one kept to the next frame. The bot now reuses four buffers (`out=`; the luminance is
   bit-identical, the test's 77 events unchanged): 40,652 kB constant from 60 s to 420 s in a 12-minute run, and the
   30-minute session below.

## Sustained sessions (mock: 30 fps, L 60 ms, lead 1; `run_session.py`; a shared box; MB = kB / 1024)

Columns from `session_report.py --table` on each session's archived records: displayed frames (the front-end's
`front_frames.tsv`), the verified fps in brackets (`frames.tsv`), latency = key event -> its frame on screen.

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

(`results/reactive_30min/` and `results/reactive_b_30min/` hold the report and the driver's summary; their 10 MB
`summary_front.json` and 5 MB `mock_events.jsonl` are in `~/c4_runs/wave15-live-front/results_big/`, not in the repository.)

`busy_window_30min` = the X11 window at 3x on a private Xvfb; `reactive_5min` likewise; `term_5min` = the terminal
keyboard typed over a pty every 0.5 s; `degraded_5min` = the mock with a random stall every 20 s on average (150-1500 ms):
the front-end's counts are the mock's (18 / 14 / 4 gaps, largest 1,459.8 vs 1,459.7 ms), and the latency tail is the
stalls. In every session: 0 frames skipped, 0 out of order, displayed fps == verified fps to 0.001; 0 frames shown later
than 250 ms after verification in the 5-minute sessions (the 30-minute ones: below). The 5-minute sessions ran before the
key logs were packed (item 2 above); `reactive_5min`'s RSS is the window's.

**The 30-minute sessions** (54,002 frames each; run 21:19-22:10 while the machine's load average rose from 7 to 49-86
with other agents' jobs -- the mock itself was starved at times, which is where the gaps come from):

| session | front-end RSS: start / at 10 s / end (min-max) kB, slope | after the final accounting | frames skipped / shown > 250 ms late / out of order | gaps > 100 / > 250 ms in the MOCK's own verified series (largest) | display lag p50 / max ms | load average start -> end |
|---|---|---|---|---|---|---|
| busy_30min (headless) | 36,884 / 36,884 / 37,396 (36,884-37,396), +16 kB/min | 85,824 kB | 0 / 0 / 0 | 7 / 0 (246 ms) | 3.2 / 249 | 7.3 -> 48.7 |
| busy_window_30min (window 3x, Xvfb) | 161,956 / 161,956 / 161,500 (133,796-161,956) | 209,508 kB | 0 / 43 / 0 | 5 / 0 (223 ms) | 6.3 / 464 | 7.3 -> 48.7 |
| reactive_30min (bot before the buffer reuse) | 37,024 / 39,524 / 45,088 (34,500-50,496), +247 kB/min | 111,320 kB | 0 / 3 / 0 | 22 / 3 (602 ms) | 12.6 / 615 | 11.9 -> 38.4 |
| reactive_b_30min (bot reusing its buffers) | 36,964 / 37,476 / 37,600 (36,576-38,500), -20 kB/min | 106,216 kB | 0 / 3 / 0 | 24 / 2 (533 ms) | 8.7 / 535 | 35.6 -> 85.7 |

So: **flat** for the busy player headless (36.0 -> 36.5 MB: one 512 kB step in 30 minutes), no growth in the window (it ends 0.5 MB below
its start; the dip to 133,796 kB between minutes 3 and 5 was not investigated), and flat for the reactive bot once its
luminance planes are reused (36.6 -> 36.7 MB; before that 38.6 -> 44.0 MB, wandering between 33.7 and 49.3: the fifth
part of the memory finding -- four 215 KB numpy temporaries per frame, no Python object growing). The RSS after the final
accounting (84-109 MB headless for 54,002 frames) is the end-of-session summary loading events.jsonl and building the per-event
list; it exists only at exit. The mock's own RSS grows 41-44 -> 70-84 MB in 30 minutes (it keeps a dict per frame and per
event for its summary; it is a test stand-in and was left so). The session directory in `/dev/shm` holds 48 MB of frames
plus the logs (frames.tsv, events.jsonl, the journals), which grew to 2 MB after 9 minutes busy and 12 MB after 28
minutes with the reactive bot (up to ~0.4 MB/min).
Frames shown late (43 in the window session, 3 in each reactive one) are the starved moments of the loaded machine
(display lag max 464-615 ms); none was skipped or out of order. Latency p50 by the verified frame: 84.1 (busy), 83.7
(window) ms -- the closed form's 83.3; the displayed figures in the table add the display lag.

## The GPU driver's real sessions (wave15-live-input: `c4_min/minparam_frames/live_play.py`, `/dev/shm/llmvm_live/w15/*`)

`session_report.py` runs on them as they are (`results/gpu_driver_sessions/table.md` + one `report.json` each; 19
directories with a `summary.json`, written 2026-12-24 17:05-20:53 on a loaded machine -- their fps are not speed
measurements). Verified fps equals the driver's `fps_decode_span` to 0.002 in all 19; latency per key source equals the
driver's (n, min, mean, max) to 0.06 ms in all 19 (`test_session_report_real_gpu_session_if_present`). Example,
`m1_e_p250_l1` (one GPU, busy player, lead 1, 60 s): 1,478 frames, 24.676 fps (24.748 excluding the first second), 30 s
windows 23.80 / 25.59, per-second 17-33 fps, frame time p50 38.2 / p95 54.9 / p99 64.6 / max 119.8 ms, 1 % low 12.9 fps,
gaps 2 / 0 / 0; latency p50 97.5 / p95 145.3 / p99 173.2 / max 180.5 ms (250 events).

Differences between the interface text and what the driver writes (none needs an adapter process; `session_report.py` and
`live_front.py` handle each, and the mock reproduces them with `--dialect gpu` for the tests):

1. **One frame of latency is in question.** `frames.tsv` row k carries the event_t of batch **k-1** (its docstring: "the
   batch read just before frame k was computed"), while its `summary.json` counts an event of batch k to the verification
   of **frame k** ("the first frame computed after the READ of its batch k"). Read by the interface (row k's event_t = the
   newest event frame k shows), an event is shown one frame later than the driver's latency says: p50 137.3 ms by
   `frames.tsv` against 97.5 ms in `summary.json` for `m1_e_p250_l1` (one frame time; an offset of one row in all 19).
   One of the two is off by a frame; which one, the driver's owner has to settle from the game loop (does frame line k
   follow the tic that consumed batch k, or precede it). The report gives both (`latency_ms.verified` by frames.tsv,
   `to_frame_k_verified`); the front-end follows `frames.tsv` (it finds the row offset from the data:
   `frames.frame_row_of_batch_offset`).
2. **Key names.** The driver's KEYMAP has `","` and `"."`, no `comma` / `period`, no `0`; `key_code()` raises KeyError on
   an unknown name inside the `file` source thread (the thread ends, the session goes on without keys, silently). The
   front-end now writes the driver's names. Suggested on the driver side: skip unknown names and count them.
3. **`--peer file` reads a directory.** `_source`: `Path(arg if "/" in arg else self.dir / arg)` -- with `file` (no
   argument) or `file:DIR` (what the help text documents) the path is a directory, `read_text()` raises, the `except`
   swallows it, and no key is ever read. `file:keys.json` (or the full path of keys.json) works. Read from the code
   (its working copy at 21:10), not run: no session has used the `file` source yet.
4. `key_commit`'s `"keys"` lists the batch's EVENTS (names, with `"types"` 0 = down / 1 = up, `"times"`, `"srcs"`), not
   the held set; `events.jsonl` also holds `key_event` (one per event, with its source) and `session_end` records.
5. Frames are numbered from 1 (frame 0 is the seed of the start checkpoint).
6. `summary.json` has no `measured.sustained`; the report computes the verified series from `frames.tsv`.
7. The driver polls `keys.json` every 2 ms (the mock: 0.2 ms): up to 2 ms more before an event is seen; the event keeps
   the front-end's time `t`, so the latency includes it.
8. No resource series in the session directory; the driver's `report.json` (`live_report.py`) carries `resources` when a
   persistent worker ran the session (null in these fresh-process sessions). `--driver-out DIR` quotes it.

## Excluded / not doing

- No change to the GPU pipeline (driver) code. No GPU used. No windows on the owner's display `:0`.
- The first 5-minute table (RSS 32 -> 56 MB) and the first 30-minute window session (RSS 316 MB at the end) are
  superseded by the tables above; those sessions predate the fixes listed under "Memory".
- No speed claim for the real pipeline from the adapter run (4 threads, contended).

## Private browser player

*[draft, AI-written, pending review]*

From `c4_release/`, with the same local inputs and CUDA environment as `play.py`,
run `python3 analysis/doom_live/browser.py` and open `http://127.0.0.1:8791/`.
Requires aiohttp. The player waits for Start, takes the shared GPU lock,
selects a lightly used GPU with at least 10 GiB free and starts a fresh fp32 v14
worker at the frame-zero checkpoint. Stop or disconnect ends the session.
The default duration is 300 seconds after initialization. Run records go in
`~/c4_runs/play/`. Only one tab can play at a time.

With `--tailscale`, the service also listens on this device’s Tailscale IPv4
address. It checks the connecting device’s owner using the local Tailscale CLI
and rejects tagged peers. Open the private device address on the same port
from a device signed in as that owner. HTTP runs inside the tailnet.
There is no public listener or reverse proxy configuration. Use on a trusted
workstation. Local processes have access through loopback.

Three optional sl3 derivatives change only the in-game screenblocks setting.
To prepare local inputs with the project's game files and a C compiler,
choose a new private folder and run the following commands. Compilation of
the native draft can take many minutes. Keep the generated files local.
Only load caches created by a trusted user.

```sh
python3 -m analysis.doom_live.prepare_view ~/c4_runs/browser_views 11
python3 -m analysis.doom_live.prepare_view ~/c4_runs/browser_views 3
python3 -m analysis.doom_live.prepare_view ~/c4_runs/browser_views 5
python3 analysis/doom_live/browser.py --view-root ~/c4_runs/browser_views
```

The regular modes use the 288×144 view at lead zero or one without a clock.
Preset 11 makes Doom render the entire 320×200 viewport at high detail, without
the status bar. When present this is the default. Otherwise the standard HUD
mode is selected. The 320×200, 96×48 and 160×80 presets all use lead one
and a 35 Hz target from the first
checked frame. All keep the 320×200 framebuffer. On the two small presets, Zoom view crops the displayed
pixels and hides the HUD. Show HUD restores the whole frame. The clock delays
the verified callback and input commit. It keeps the original timeline after
a stall. Compare `ready_s` with `deadline_s` in the session’s `presentation`
events to count misses. Release times include scheduler jitter. The timing in
`frames.tsv` is the release time in this mode. Count unique frame IDs there.
A fresh-input frame can be published on acceptance before the following READ
adds its hash to the job report. The job report can also list an ID twice.
The browser draws the latest verified frame and reports its own drawing rate
and gaps in the IDs it received. A canvas update does not measure physical
monitor presentation or prove a 35 Hz deadline was met.
