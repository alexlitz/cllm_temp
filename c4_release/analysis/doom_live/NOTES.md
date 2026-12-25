# doom_live — the human-facing front-end of interactive realtime Doom (wave 15, `wave15-live-front`)

*[draft — AI-written, pending review]*

Scratch: `/dev/shm/llmvm_live/<name>` (a session directory while it runs: at most 256 raw frames = 49 MB; removed by
`run_session.py` at the end), `/home/alexlitz/c4_runs/wave15-live-front/` (logs; `sessions/<name>/` = every finished
session's records without raw frames, 1-4 MB each). `/dev/shm/llmvm_live/w15/` is the other agent's (GPU driver): not mine.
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
| `test_live.py` | 22 tests (`python3 test_live.py` or pytest; 107 s; nothing left on the RAM disk) |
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
runs (measured: 48-50 MB per session directory during the 30-minute sessions; `test_raw_frames_bounded_window`: 600 frames
at 100 fps with a window of 32 -> never more than 32 files, all 600 displayed, 0 raw errors). `run_session.py` copies the
session's records without frames to `~/c4_runs/wave15-live-front/sessions/<name>/` (1-4 MB per 5 minutes), writes the
report and removes the session directory. `test_live.py` removes `/dev/shm/llmvm_live_test` at the end, under pytest too.

## Memory of the front-end (the bisection's end)

What was seen: RSS 34 -> 38 MB over 1,352 frames headless (~3 kB/frame), and 35 -> 316 MB in the first 30-minute window
session. Four separate things, each measured with a once-a-second RSS series (`front_resource.tsv`), not start / end:

1. **The growth of the headless loop was the malloc tuning itself.** `tune_malloc()` (mallopt: mmap threshold 64 KB, trim
   threshold 128 KB), added after the first 30-minute session as a fix, makes RSS wander upward: 150 s busy headless
   **with** it 36.1 -> 41.8 MB (slope 1,080 kB/min, steps up and down); **without** it 37,576 kB at every one of 150
   samples (slope 0.0). In the window: with it between 154.6 and 163.1 MB, without it 157.4 -> 157.9 MB (one 512 kB
   step). tracemalloc over the same 150 s: Python-level allocations grew 220 kB in all (55 B/frame: the key event records
   and the packed frame arrays) -- so it was never the journal write or the 1,700 Hz stat loop. `tune_malloc` is removed.
2. **Records that grow with the session**, now packed: frames shown were tuples of floats (~210 B/frame = 11 MB per 30
   min), now four arrays (32 B/frame = 1.7 MB per 30 min at 30 fps); key events and keys.json writes were tuples + lists
   (~350 B/event; the reactive bot makes ~26 events/s = 0.5 MB/min), now arrays (43 B/event); the loop-time list (one
   float per iteration at 1,700 Hz) was already a ring of 20,000. What remains is 32 B per frame and 43 B per key event:
   67 kB/min of frame records at 35 fps plus 10 kB/min for a busy player. Not zero, by choice: the summary needs them.
3. **`rss_end_kb` was read after the final accounting**, which loads events.jsonl and builds the summary: 39.1 MB when the
   loop ended, 48.3 MB after the accounting (busy_5min). `rss_loop_end_kb` and the series are now recorded as well.
4. **The window's ~160 MB is its start-up** (pygame + SDL + the X connection: 38 MB before the window, 157-162 MB right
   after), not growth.

The reactive bot's RSS is not flat sample to sample: in a 100 s run it moved between 39 and 48 MB with no trend (numpy
temporaries of 215 KB per frame, at glibc's dynamic mmap threshold; tracemalloc: 0.5 MB of Python-level growth in 90 s,
the loop ring filling). Its 30-minute slope is in the table.

## Sustained sessions (mock: 30 fps, L 60 ms, lead 1; `run_session.py`; a shared box, load average 6-25)

Columns from `session_report.py --table` on each session's archived records: displayed frames (the front-end's
`front_frames.tsv`), the verified fps in brackets (`frames.tsv`), latency = key event -> its frame on screen.

<!--TABLE-->

`busy_window_30min` = the X11 window at 3x on a private Xvfb; `reactive_5min` likewise; `term_5min` = the terminal
keyboard typed over a pty every 0.5 s; `degraded_5min` = the mock with a random stall every 20 s on average (150-1500 ms):
the front-end's counts are the mock's (18 / 14 / 4 gaps, largest 1,459.8 vs 1,459.7 ms), and the latency tail is the
stalls. In every session: 0 frames skipped, 0 shown later than 250 ms after verification, 0 out of order; displayed fps
== verified fps to 0.001. The 5-minute sessions ran before the key logs were packed (item 2 above).

<!--EXTRA30-->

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
