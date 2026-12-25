# doom_live — the human-facing front-end of interactive realtime Doom (wave 15, `wave15-live-front`)

*[draft — AI-written, pending review]*

Scratch: `/dev/shm/llmvm_live/` (session dirs), `/home/alexlitz/c4_runs/wave15-live-front/` (logs, helper scripts).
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
| `test_live.py` | 14 tests (`python3 test_live.py` or pytest) |
| `run_session.py` | one collected session against the mock (`results/<name>/`) |
| `results/` | `doom_play_e2e/` (real pipeline), the sustained sessions (`*_5min`, `busy_30min`) |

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
space enter esc tab backspace comma period`, digits `0`-`9`, letters `a`-`z` (the page maps only y, n; the rest are
ASCII, Doom ignores unbound keys). I ADD `comma`, `period`, `0`.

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

## Status

- [x] keymap.py, liveproto.py, mock_driver.py (+ degrading mode), live_front.py (+ sustained accounting, journals,
      `--resummarize`), sustained.py, test_live.py (16 tests), doom_play_adapter.py, run_session.py
- [x] 5-minute sessions per key source (`results/{busy,slow,reactive,term}_5min/`), one 30-minute session
      (`results/busy_30min/`, busy, 3x window on a private Xvfb)
- [x] docs: DOOM_MIRROR_DRAFT.md §22, FEATURE_MATRIX.md (row + footnote [^live] + open cell), TODO_2026_12_21.md

## Sustained sessions (mock: 30 fps, L 60 ms, lead 1; `run_session.py`; the load average is the whole box's)

| session | key source | display | frames | skipped / late / ooo | fps whole (driver) | excl. 1 s | 30 s windows first / last / worst | frame time p50 / p95 / p99 / max ms | 1 % low | stalls >100 / >250 / >1 s (largest) | latency p50 / p95 / max ms (n) | display lag p50 / max ms | RSS MB | load |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| busy_5min | busy | none | 9002 | 0 / 0 / 0 | 30.000 (30.000) | 30.000 | 30.03 / 30.00 / 30.00 | 33.3 / 34.1 / 35.2 / 54.2 | 27.6 | 0 / 0 / 0 (54) | 85.0 / 100.2 / 102.4 (1233) | 1.1 / 19.6 | 32 -> 56 | 6.3 -> 8.1 |
| slow_5min | slow | none | 9002 | 0 / 0 / 0 | 30.000 (30.000) | 30.000 | 30.03 / 30.00 / 29.97 | 33.3 / 34.2 / 35.0 / 44.2 | 27.9 | 0 / 0 / 0 (44) | 84.8 / 100.2 / 101.7 (305) | 1.1 / 12.1 | 34 -> 56 | 6.3 -> 8.1 |
| reactive_5min | reactive:5 | window:3x | 9002 | 0 / 0 / 0 | 30.000 (30.000) | 30.000 | 30.03 / 29.97 / 29.97 | 33.3 / 35.4 / 37.6 / 86.6 | 24.2 | 0 / 0 / 0 (87) | 102.4 / 105.3 / 154.3 (7654) | 4.5 / 56.8 | 34 -> 162 | 6.3 -> 8.1 |
| term_5min | keyboard(terminal, typed over a pty every 0.5 s) | none | 9002 | 0 / 0 / 0 | 30.000 (30.000) | 30.000 | 30.03 / 30.00 / 29.97 | 33.3 / 34.2 / 35.1 / 44.6 | 28.0 | 0 / 0 / 0 (45) | 85.6 / 100.0 / 104.2 (1198) | 1.1 / 11.9 | 37 -> 58 | 6.3 -> 8.1 |
| busy_30min | busy | window:3x | see results/ | | | | | | | | | | | |

The mock's own verified-frame series in the same runs: frame time p99 33.8 / 33.8 / 33.8 / 33.9 ms, largest gap
36.6 / 37.0 / 39.7 / 35.8 ms. Displayed fps == verified fps to 0.001 in every session: the front-end's cost is the
display lag (1.1 ms headless, 4.5 ms in the 3x window under this load) and the jitter it adds to the frame-time
maximum, not lost frames.

## Excluded / not doing

- No change to the GPU pipeline (driver) code. No GPU used. No windows on the owner's display `:0`.
- No speed claim for the real pipeline from the adapter run (4 threads, contended).
