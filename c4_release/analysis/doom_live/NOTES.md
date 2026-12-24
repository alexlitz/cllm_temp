# doom_live — the human-facing front-end of interactive realtime Doom (wave 15, `wave15-live-front`)

*[draft — AI-written, pending review]*

Scratch: `/dev/shm/llmvm_live/`, `/home/alexlitz/c4_runs/wave15-live-front/`. Python: `~/.pyenv/versions/3.12.6/bin/python3`
(pygame 2.6.1 / SDL 2.28.4, numpy; the system `python3` 3.14 has numpy + tkinter + python-xlib but no pygame).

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
- **Peers** (`peers/doom_peer.py`): `random:MEAN_MS:SEED` = Poisson press/release of one of RIGHT, LEFT, UP, FIRE
  (one key held at a time); `bot[:SEED]` = reactive on luminance (turn toward motion/brightness, hold forward,
  fire when the centre changes, strafe+turn when blocked); `replay:FILE`. Peer-side latency = key sent -> first
  verified frame after the acked batch (= internal + 3-6 ms).
- **Frame line formats** (c4_min): original = 2 hex/pixel; planar = low-nibble plane then high-nibble plane;
  word-hex (`--wordhex`) = 16,000 little-endian u32 printed `%08x`, byteswap each 4-byte group. All give
  64,000 palette indices (320x200), mapped through PLAYPAL to RGB (`c4_min/doom_indefinite/common.py:frame_bytes`,
  `c4_min/minparam_frames/doom_e1m1.py:decode_frame_line`).
- **Box**: Xorg `:0` with i3, locked by i3lock (do NOT pop windows there); `Xvfb`, `xdotool`, `xev` installed for
  private display tests (`:99`). `time.sleep(1 ms)` overshoot p50 57 us / max 98 us.

## Interface (fixed by the coordinator; `analysis/doom_live/liveproto.py` is its one implementation)

DIR (default `/dev/shm/llmvm_live/<session>`): front-end writes `keys.json` atomically
`{"t","seq","keys":[names]}` on every key change; reads `info.json`, `frames/f<k>.raw` (w*h*3), `frames.tsv`
(`k verified_t event_t`), `events.jsonl` (`{"event":"key_commit","k","t","event_t","keys"}`), `summary.json`.
Key names: `up down left right ctrl alt shift space enter esc tab backspace comma period`, digits `0`-`9`, letters
`a`-`z` (the page maps only y, n; the rest are ASCII, Doom ignores unbound keys). I ADD `comma`, `period`, `0`.

## Status

- [ ] keymap.py, liveproto.py, mock_driver.py, live_front.py, test_live.py, (optional) doom_play_adapter.py

## Excluded / not doing

- No change to the GPU pipeline (driver) code. No GPU needed. No windows on the owner's display `:0`.
