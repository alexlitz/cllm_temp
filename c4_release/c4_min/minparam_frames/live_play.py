"""Live keys through the network-verifying pipeline (round 15 / wave 15, opt-in: `--keys live:DIR`).
*[draft — AI-written, pending review]*

The ported side's model (DOOM_MIRROR_DRAFT.md §5, §17) mirrored on the verifying pipeline:
  * Doom reads one input batch per tic.  The host rule (`doom_e1m1.E1M1Tool`): `pending = script(0)` at
    construction; the READ that follows frame line k first scans the line (`owed += script(k + 1)`: batch k + 1 is FETCHED
    here), returns what is pending (batch k) and moves the owed bytes to pending.  So batch k is delivered by the READ
    after frame line k and frame k + 1 is the first frame that can show its keys (measured on the reference VM,
    NOTES.md §15), and the tool asks for batch k + 1 one READ before it delivers it.  A batch is the key events since
    the last commit as (type, code) pairs + the end marker `ff 00`, nothing else (the deployed page's rule,
    `analysis/doom_realtime/web/pipeline.js` `_commitBatch`; the READ's result word in front of it is the host's).  From the frame-0 checkpoint the
    pipeline's first frame line is frame 0.
  * A trusted orchestrator in the WORKER process (`LiveSession`) COMMITS batch k = every key event received and not yet
    committed, once frames 0..k-1-lead are verified (`--lead D`, the page's `_tryCommitHeld` rule; D = 0 lock-step, in which
    the drafter cannot cross a frame boundary before the network has verified the previous frame).  The committed log is the
    trace file `DIR/commits.bin` (the `keys_<name>.bin` format: k u32, n u32, bytes) -- the verifier's host tool, the
    checkpoint stepper and the DRAFTER's tool all read it through `load_keys` (`live:DIR`), each `script(k)` waiting until
    batch k is in the file.  So the drafter drafts with the committed batch and the network checks every token exactly as
    before: a drafted token the network's own prediction contradicts still fails the run; the host still recomputes every
    READ answer from its own memory (a difference fails the run) -- no new trust.
  * Latency of an event = its arrival (the key source's clock: the Poisson peer's wake-up, the front-end's capture time in
    `keys.json`) to the wall time at which the first frame that can show it is VERIFIED
    (the pipeline's frame callback).  Latency of an event of batch k = its arrival -> the verification of frame k + 1.
    With lead D the event is committed at the next verification v_j (j >= k-1-D) and frame k + 1 is verified about
    (D+2)..(D+3) frame times after arrival.
  * Key sources (threads in the worker, all producing the same records; the first two are ports of
    `analysis/doom_realtime/peers/doom_peer.py`): `poisson:MEAN_MS:SEED` = the ported `random` peer (one key held at a
    time: press, release, press, .. of one of ->, <-, UP, FIRE at exponential intervals: the "busy player" 250 ms / "slow
    player" 1000 ms), `bot:SEED` = the ported reactive Bot (it decides from each verified frame's palette indices, as the
    ported peer decided from the frame it was sent), `file[:DIR]` (the front-end's `DIR/keys.json`, polled every 2 ms).
  * Interface (coordinator, 2026-12-24): `DIR/keys.json` (read), `DIR/events.jsonl` (`key_commit` per commit, `key_event`
    per event), `DIR/info.json`, `DIR/frames/f<k>.raw` (w x h x 3 bytes, the PLAYPAL colours of the verified frame line's
    64,000 palette indices, written atomically when frame k is verified), `DIR/frames.tsv` (k, verified_t, event_t of the
    newest key event committed for batch k-1, the batch read just before frame k was computed; 0 if none), `DIR/summary.json`
    at exit (frames, verified fps by decode span and with start-up, frames equal to a reference where one exists = the
    committed log replayed on the reference VM, NS15_REFERENCE=1, latency percentiles per key source, rejected drafts,
    hangs, the committed key log's path), `--record-keys FILE` = a copy of the committed log (replayable with `--keys FILE`).
  * A session ends by wall time (`--seconds`).  The orchestrator then appends idle batches far ahead (`RELEASE`): a drafter
    or host tool waiting at a READ is released and the drafter's ordinary stop is serviced.
  * (wave 16 integration) `--min-frames N` (opt-in, default 0 = the rule above unchanged): the session does not end at
    `--seconds` before N frames are verified in this run; it then ends at `--seconds` or at once if that has passed, and in
    any case at `--max-seconds` (default `--seconds` + 600).  For gates on a loaded machine, where the first frame of a cold
    worker can take longer than a short session (the 20 s control of 2026-12-25 verified one frame and never reached the
    batch it tampered with).
  * (wave 16 integration) the follower's clock.  The follower takes NO deadline of its own: the pair's clock is the
    leader's, which starts only after the follower's first frame (`wait_for_follower`), and the follower learns it from
    `DIR/run.json` -- read by a poller thread (`_leader_poller`, every 20 ms), not only in the frame callback.  Before
    this the follower's run ended at its own start + `--seconds` until a frame callback had read `run.json`: a follower
    whose first frame (or whose second, which needs the leader's first commit) came later than that ended by its own
    clock as the pair's clock started.  A follower with no leader ends `FOLLOWER_ORPHAN_S` after its start.
"""
from __future__ import annotations

import json
import os
import queue
import random
import struct
import threading
import time
from pathlib import Path

# the deployed page's keyboard rules (analysis/doom_realtime/web/canonical.html KEYMAP; keydown -> type 0, keyup -> type 1)
KEYMAP = {
    "right": 0xae, "left": 0xac, "up": 0xad, "down": 0xaf, "esc": 27, "enter": 13, "tab": 9, "backspace": 127,
    "ctrl": 0x80 + 0x1d, "space": 32, "alt": 0x80 + 0x38, "shift": 0x80 + 0x36, ",": 44, ".": 46,
}
for c, i in zip("0123456789", range(48, 58)):
    KEYMAP[c] = i
# the front-end's names (analysis/doom_live/keymap.py) and the browser's e.key spellings of the same keys
KEYMAP.update({"comma": 44, "period": 46, "arrowright": 0xae, "arrowleft": 0xac, "arrowup": 0xad, "arrowdown": 0xaf,
               "control": 0x80 + 0x1d, "escape": 27, " ": 32})
for c, i in zip("abcdefghijklmnopqrstuvwxyz", range(97, 123)):
    KEYMAP.setdefault(c, i)                     # the page maps only y and n; other letters pass as their ASCII code
PREFIX = b""                                   # a batch is the (type, code) pairs + END and nothing else (the page's rule;
                                               # the first build put `02 00 00 00` in front of every batch: the record
                                               # header's length word of keys_<name>.bin misread as data -- four bytes Doom
                                               # read as two key events of key 0 and that cost 4 input rows per frame)
END = b"\xff\x00"
POISSON_KEYS = ["right", "left", "up", "ctrl"]  # the ported peer's set: ->, <-, UP, FIRE (RIGHT, LEFT, UP, FIRE)
CODE_NAME = {v: k for k, v in KEYMAP.items() if k in ("right", "left", "up", "down", "ctrl", ",", ".", "space", "alt", "shift")}
RELEASE = 200000                               # idle batches appended past the session's end (see the module docstring)
FOLLOWER_WAIT_S = 5.0                          # (leader) the longest wait for the follower before one commit
FOLLOWER_ORPHAN_S = 900.0                      # (follower) no leader's run.json this long after its start: the run ends
LEADER_POLL_S = 0.02                           # (follower) the poller thread's period
HANG_S = 1.0                                   # a gap between consecutive verified frames longer than this is a hang
INPUT_MARGIN = int(os.environ.get("LLMVM_INPUT_MARGIN", "12288"))   # input-region bytes left at which a session ends (two
                                               # on-demand lump reads of 4,110 + the frames the drafter may be ahead of the
                                               # verified frontier).  (wave 16) the session-length images read whole lumps on
                                               # demand (up to 36,964 bytes each, 35,098 in one frame measured): set 131072 there
KEEP_RAW = 256                                 # raw frame files kept in DIR/frames (the newest ones)


def key_code(name):
    code = KEYMAP.get(str(name).lower())
    if code is None:
        raise KeyError(f"unknown key name {name!r}")
    return code


def _write_atomic(path, data):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def _pct(v):
    """percentiles of a list of floats (ms): n, p50, p95, max, mean; None if empty"""
    if not v:
        return None
    v = sorted(v)
    return dict(n=len(v), p50=round(v[len(v) // 2], 1), p95=round(v[min(len(v) - 1, int(0.95 * len(v)))], 1),
                p99=round(v[min(len(v) - 1, int(0.99 * len(v)))], 1), max=round(v[-1], 1), min=round(v[0], 1),
                mean=round(sum(v) / len(v), 1))


def _sustained(times, exclude_first_s=1.0, window_s=30.0):
    """the sustained-play statistics of the verified frames' times, with the field names and definitions of the
    front-end's analysis/doom_live/sustained.py frame_series (so its report reconciles with this summary)"""
    import bisect
    d = sorted(times)
    n = len(d)
    if n < 2:
        return dict(frames=n, session_s=None, fps_whole_session=None, fps_excluding_first_s=None)
    t0, t1 = d[0], d[-1]
    gaps = [b - a for a, b in zip(d, d[1:])]

    def buckets(size):
        out, i = [], 0
        while t0 + i * size < t1:
            lo, hi = t0 + i * size, t0 + (i + 1) * size
            x = d[bisect.bisect_left(d, lo):bisect.bisect_left(d, hi)]
            if hi <= t1 + 1e-9:
                out.append(len(x) / size)
            else:
                out.append((len(x) - 1) / (x[-1] - x[0]) if len(x) >= 2 and x[-1] > x[0] else None)
            i += 1
        return out
    after = [x for x in d if x >= t0 + exclude_first_s]
    w = buckets(window_s)
    wv = [(i, x) for i, x in enumerate(w) if x is not None]
    wi = min(wv, key=lambda p_: p_[1]) if wv else (None, None)
    sg = sorted(gaps, reverse=True)
    k1 = max(1, -(-len(sg) // 100))
    g = sorted(gaps)
    nr = lambda p_: g[min(len(g) - 1, int(round(p_ * (len(g) - 1))))] * 1e3      # noqa: E731  (nearest rank, as liveproto.pct)
    big = max(range(len(gaps)), key=lambda i: gaps[i])
    return dict(frames=n, exclude_first_s=exclude_first_s, window_s=window_s, session_s=t1 - t0, fps_whole_session=(n - 1) / (t1 - t0),
                fps_excluding_first_s=((len(after) - 1) / (after[-1] - after[0])) if len(after) >= 2 and after[-1] > after[0] else None,
                frames_after_first_s=len(after), per_second=buckets(1.0),
                windows_30s=dict(series=w, first=wv[0][1] if wv else None, last=wv[-1][1] if wv else None, worst=wi[1], worst_index=wi[0]),
                frame_time_ms=dict(mean=sum(gaps) / len(gaps) * 1e3, min=g[0] * 1e3, p50=nr(0.5), p95=nr(0.95), p99=nr(0.99), max=g[-1] * 1e3),
                fps_1pct_low=1.0 / (sum(sg[:k1]) / k1), frames_in_1pct=k1,
                stalls=dict(over_100ms=sum(1 for x in gaps if x > 0.100), over_250ms=sum(1 for x in gaps if x > 0.250),
                            over_1s=sum(1 for x in gaps if x > 1.0), largest_ms=gaps[big] * 1e3, largest_after_frame_index=big + 1))


def _record(k, b):
    return struct.pack("<II", k, len(b)) + b


class Bot:
    """The ported reactive policy (doom_peer.Bot) on what it SEES (palette-index frame -> luminance):
    - turn toward the brighter half of the view, or toward the columns that changed most since the previous frame
      (motion), with hysteresis;
    - hold forward;
    - fire when the centre region changed a lot (something moved in the crosshair);
    - when the view did not change while moving forward (blocked), strafe for a few frames and turn away.
    Any latency / ordering bug changes what it sees, so changes what it does."""

    def __init__(self, w, h, pal, seed):
        self.w, self.h = w, h
        self.lum = [0.299 * r + 0.587 * g + 0.114 * b for r, g, b in pal]
        self.prev = None
        self.rng = random.Random(seed)
        self.held = set()
        self.blocked = 0
        self.turn = None
        self.vh = int(h * 0.84)  # above the status bar

    def decide(self, px):
        import numpy as np
        a = np.frombuffer(px, dtype=np.uint8).reshape(self.h, self.w)[: self.vh]
        L = np.asarray(self.lum, dtype=np.float32)[a]
        want = {KEYMAP["up"]}
        cols = L.mean(axis=0)
        third = self.w // 3
        left, right = cols[:third].mean(), cols[-third:].mean()
        if self.prev is not None:
            d = np.abs(L - self.prev)
            dc = d.mean(axis=0)
            c = d[self.vh // 3: 2 * self.vh // 3, third: 2 * third].mean()
            if c > 6.0:
                want.add(KEYMAP["ctrl"])
            moved = d.mean()
            if moved < 0.4:
                self.blocked += 1
            else:
                self.blocked = 0
            ml, mr = dc[:third].mean(), dc[-third:].mean()
            if max(ml, mr) > 3.0 and abs(ml - mr) > 1.0:
                self.turn = KEYMAP["left"] if ml > mr else KEYMAP["right"]
            elif abs(left - right) > 4.0:
                self.turn = KEYMAP["left"] if left > right else KEYMAP["right"]
            else:
                self.turn = None
        self.prev = L
        if self.blocked >= 3:
            want.add(KEYMAP[","] if self.rng.random() < 0.5 else KEYMAP["."])
            want.add(KEYMAP["right"] if self.rng.random() < 0.5 else KEYMAP["left"])
            if self.blocked > 12:
                self.blocked = 0
        elif self.turn is not None:
            want.add(self.turn)
        ev = []
        for k in sorted(self.held - want):
            ev.append((1, k))
        for k in sorted(want - self.held):
            ev.append((0, k))
        self.held = want
        return ev


class LiveBatches:
    """`script(k)` for one committed log: batch k from `DIR/commits.bin`, waiting (1 ms polls) until it is there.  The
    three readers of a session (checkpoint stepper, host tool, drafter tool) each hold one."""

    def __init__(self, directory):
        self.path = Path(directory) / "commits.bin"
        self.d = {}
        self.off = 0
        self.tamper = None                            # (negative control, the DRAFTER's copy only: fastdraft._child_fast)
        self.waits = 0                                # calls that had to wait (the reader reached a READ before the commit)
        self.wait_s = 0.0

    def _poll(self):
        try:
            with open(self.path, "rb") as f:
                f.seek(self.off)
                b = f.read()
        except FileNotFoundError:
            return
        i = 0
        while i + 8 <= len(b):
            k, n = struct.unpack_from("<II", b, i)
            if i + 8 + n > len(b):
                break                                   # a partial record (the writer's append not complete): next poll
            self.d[k] = bytes(b[i + 8:i + 8 + n])
            i += 8 + n
        self.off += i

    def available(self, k):
        """(the drafter) is batch k committed?  Never waits."""
        if k not in self.d:
            self._poll()
        return k in self.d

    def __call__(self, k):
        if k not in self.d:
            t0 = time.perf_counter()
            while True:
                self._poll()
                if k in self.d:
                    break
                time.sleep(0.001)
            self.waits += 1
            self.wait_s += time.perf_counter() - t0
        if k == self.tamper:                           # control NS15_LIVE_CTL_BATCH: one key event nobody committed
            return self.d[k][:-len(END)] + bytes([0, KEYMAP["right"]]) + END
        return self.d[k]


def playpal(wad):
    """PLAYPAL (the first 256 colours of the lump) as a uint8[256, 3] lookup, or None"""
    import numpy as np
    n, off = struct.unpack_from("<II", wad, 4)           # header: identification, numlumps, infotableofs
    for i in range(n):
        pos, ln, name = struct.unpack_from("<ii8s", wad, off + 16 * i)
        if name.rstrip(b"\0") == b"PLAYPAL":
            return np.frombuffer(wad[pos:pos + 768], np.uint8).reshape(256, 3).copy()


class DraftView:
    """(opt-in LLMVM_EARLY_VIEW=1, needs LLMVM_FRESH_INPUT=1; in the DRAFTER process) each drafted frame goes to DIR/frames/d<k>.raw and
    DIR/drafts.tsv (k, time, 0) BEFORE the network has checked it.  For the window only: the check, frames.tsv and f<k>.raw are unchanged,
    and the window compares every early picture with the accepted one."""

    def __init__(self, directory, wad):
        self.dir, self.palette, self.k = Path(directory), playpal(wad), -1
        self.f = open(self.dir / "drafts.tsv", "w")

    def look(self, tool):
        import numpy as np
        k = len(tool.frames)
        if k == self.k or (fb := tool.printed_frame()) is None:
            return
        self.k = k
        _write_atomic(self.dir / "frames" / f"d{k}.raw", self.palette[np.frombuffer(fb, np.uint8)].tobytes())
        self.f.write(f"{k}\t{time.time():.6f}\t0\n")
        self.f.flush()
        (self.dir / "frames" / f"d{k - KEEP_RAW}.raw").unlink(missing_ok=True)


class LiveSession:
    """the trusted orchestrator (worker process): key events in, committed batches out, the session's records"""

    def __init__(self, directory, lead=1, seconds=60.0, sources=(), info=None, record_keys=None, frames_before=1,
                 log=print, role="solo", min_frames=0, max_seconds=None):
        """role: solo | leader | follower (two GPUs; see the module docstring's last section)
        min_frames / max_seconds: see the module docstring (0 / None = the session ends at `seconds`)"""
        self.dir = Path(directory)
        (self.dir / "frames").mkdir(parents=True, exist_ok=True)
        assert role in ("solo", "leader", "follower"), role
        self.role = role
        self.display = role != "leader"                 # this session's frames are the displayed ones (frames.tsv, f<k>.raw)
        if role != "follower":                          # a session starts with clean records (the follower must not touch
            for name in ("drafts.tsv", "events.jsonl", "frames.tsv", "frames_leader.tsv", "summary.json", "summary_leader.json", "run.json"):   # them)
                q = self.dir / name
                if q.exists():
                    q.unlink()
            for q in (self.dir / "frames").glob("[df]*.raw*"):
                q.unlink()
        self.lead = int(lead)
        self.shown = 0 if os.environ.get("LLMVM_FRESH_INPUT") == "1" else 1      # frame k + shown is the first to show batch k
        self.follower_off, self.follower_k = 0, -1      # (leader) how much of the follower's frames.tsv was read; its newest frame
        self.sync_wait_s, self.sync_waits, self.sync_timeouts, self.follower_gone = 0.0, 0, 0, False
        self.input_full = None                          # gpu() sets it when the machine's input region is nearly full
        self.leader_events_off = 0                      # (follower) how much of the leader's events.jsonl was read
        self.batch_times = {}                           # (follower) batch -> [event times], from the leader's log
        self.deadline_sink = None                       # (follower) gpu() sets it: the run ends at the leader's end
        self.leader_t_run = None
        self.leader_deadline = None                     # (follower) the deadline last taken from the leader's run.json
        self.leader_ended = False                       # (follower) the leader's session_end record was read
        self.leader_lock = threading.Lock()             # (follower) _poll_leader runs in the frame callback and in the poller
        self.poll_th = None
        self.seconds = float(seconds)
        self.min_frames = int(min_frames or 0)
        self.max_seconds = float(max_seconds) if max_seconds else self.seconds + 600.0
        self.min_frames_met = self.min_frames <= 0
        self.logf = log
        self.record_keys = record_keys
        self.lock = threading.Lock()
        self.log_lock = threading.Lock()
        self.pending = []                                # key events not yet committed: (type, code, name, t, source, seq)
        self.n_events = 0
        self.next_k = 0                                 # the next batch to commit
        self.held_names = set()                         # the keys held after the last committed batch (key_commit "held")
        self.batch_events = {}                          # k -> [(type, code, name, t, source, seq)]
        self.committed = {}                             # k -> bytes
        self.verified_t = {}                            # frame -> verification time (the pipeline's frame callback)
        self.commit_t = {}
        self.tool = None                                # the verifier's host tool (frame bytes by k); set by gpu()
        self.closed = False                              # close() ran (summary.json written)
        self.commits_path = self.dir / "commits.bin"
        if role == "follower":
            # the follower opens the session's display records once the leader has reset them (it writes info.json after
            # its cleanup); the session directory must be clean when a two-GPU session starts
            t_w = time.time()
            while not (self.dir / "info.json").exists():
                if time.time() - t_w > 300.0:
                    raise RuntimeError(f"live follower: no leader at {self.dir} (no info.json after 300 s)")
                time.sleep(0.02)
            self.events_f = None
        else:
            self.events_f = open(self.dir / "events.jsonl", "a")
            if self.commits_path.exists():
                self.commits_path.unlink()
        self.frames_tsv = open(self.dir / ("frames.tsv" if self.display else "frames_leader.tsv"), "a")
        self.t0 = time.time()
        self.sources = []
        self.stop = threading.Event()
        self.palette = None
        self.wq = queue.SimpleQueue()
        self.botq = queue.SimpleQueue()                # verified frames (k, palette indices) for the reactive bot
        self.n_written = 0
        self.wth = threading.Thread(target=self._writer, daemon=True)
        self.wth.start()
        if info and role != "follower":
            # first_frame: the first frame this run verifies (frame 0 is the seed of a run from the frame-0 checkpoint: the
            # first frames.tsv line and raw file are frame 1's); event_t of frames.tsv row k = the newest event of batch k-1
            info = dict(info, first_frame=int(frames_before), frame_of_batch=self.shown, frames_tsv="k, verified_t, event_t of the newest key event of batch k-frame_of_batch (the batch whose keys frame k is the first to show)")
            _write_atomic(self.dir / "info.json", json.dumps(info).encode())
        self.info = info or {}
        # frames_before = the frames verified before the run (1 from the frame-0 checkpoint: frame 0 is the seed, a verified
        # state of the run that made the checkpoint, and the first READ, batch 1, comes at once; 0 from boot).  Batch k needs
        # frames 0..k-1-lead verified, so k <= frames_before + lead is due now.  With lead 0 the drafter would wait at a READ
        # for the verification of the frame before it, which the host can only report when it answers that same READ (the
        # drafter scans the frame line inside its READ handler): a cycle -- lead >= 1 is the minimum (main refuses 0).
        self.frames_before = int(frames_before)
        if role != "follower":
            self._commit_upto(self.frames_before + self.lead)
        self.specs = list(sources)
        self.has_bot = any(s.startswith("bot:") for s in self.specs)
        self.started = False

    def start(self, t_run=None):
        """gpu() calls this right before the run: the session's clock and its key sources start here (a cold worker's
        start-up lies between the session's construction and this -- events must not pile up across it)"""
        assert not self.started
        self.started = True
        self.t0 = time.time() if t_run is None else t_run
        if self.role == "leader":                      # (two GPUs) the follower takes its deadline from this
            self._write_run()
        if self.role == "follower" and self.poll_th is None:
            self.poll_th = threading.Thread(target=self._leader_poller, daemon=True)
            self.poll_th.start()
        for spec in self.specs:
            self.start_source(spec)

    def first_deadline(self, t_run):
        """the run's deadline at its start (gpu() sets it before start()).  solo / leader: t_run + seconds, or, with
        min_frames, t_run + max_seconds until that many frames are verified (`_frames_met`).  follower: None -- the pair's
        clock is the leader's and has not started (the poller thread sets the deadline from the leader's run.json)."""
        if self.role == "follower":
            return None
        return t_run + (self.seconds if self.min_frames_met else max(self.seconds, self.max_seconds))

    def _write_run(self):
        """(the leader) DIR/run.json: the pair's clock (t_run, seconds) and the deadline that holds now"""
        dl = self.t0 + (self.seconds if self.min_frames_met else max(self.seconds, self.max_seconds))
        _write_atomic(self.dir / "run.json", json.dumps(dict(t_run=self.t0, seconds=self.seconds, deadline=dl,
                                                            min_frames=self.min_frames)).encode())

    def _frames_met(self):
        """(solo / leader, min_frames) the frame count is reached: from now the session ends at t0 + seconds"""
        self.min_frames_met = True
        if self.deadline_sink is not None:
            self.deadline_sink(self.t0 + self.seconds)
        if self.role == "leader":
            self._write_run()

    def _leader_poller(self):
        """(the follower) the leader's run.json and session_end, read outside the frame callback: the follower's deadline
        must not depend on the follower verifying a frame"""
        t_w = time.time()
        while not self.stop.is_set() and not self.leader_ended:
            self._poll_leader()
            if self.leader_t_run is None and time.time() - t_w > FOLLOWER_ORPHAN_S and self.deadline_sink is not None:
                self.logf(dict(event="live_follower_no_leader", waited_s=round(time.time() - t_w, 1)))
                self.deadline_sink(time.time())
                return
            time.sleep(LEADER_POLL_S)

    def wait_for_follower(self, need=None, timeout=600.0):
        """(the leader, two GPUs) block until the follower has verified `need` frames (default frames_before + lead: it is
        then parked at its first READ that waits for a commit, i.e. exactly that far AHEAD of the leader's frontier -- the
        position the latency of the design needs).  A follower that starts later and runs at the same rate would otherwise
        stay behind all session.  -> True if the follower got there, False on timeout (the session then runs with a lagging
        follower, which the summary's latency shows)."""
        need = self.frames_before + self.lead - 1 if need is None else need   # -1: the frame before the READ it waits at is decoded but not yet reported
        p = self.dir / "frames.tsv"
        t_w = time.time()
        while time.time() - t_w < timeout:
            try:
                n = sum(1 for _ in open(p))
            except OSError:
                n = 0
            if n >= need:
                return True
            time.sleep(0.01)
        return False

    # ---- key events (any thread)
    def event(self, name, typ, t, source, seq=None):
        """one key event from a source.  A name the key map does not know is logged and ignored (it never ends the
        source's thread).  -> True if the event was taken"""
        try:
            code = key_code(name)
        except KeyError:
            self._log(dict(event="key_unknown", key=str(name)[:40], type=int(typ), t=float(t), source=source, seq=seq))
            return False
        with self.lock:
            self.n_events += 1
            n = self.n_events
            self.pending.append((int(typ), code, str(name).lower(), float(t), source, seq if seq is not None else n))
        self._log(dict(event="key_event", type=int(typ), key=str(name).lower(), code=code, t=float(t), source=source,
                       seq=seq))
        return True

    def _log(self, m):
        if self.events_f is None:                      # the follower keeps no event log (the leader's is the record)
            return
        m.setdefault("t_log", time.time())
        line = json.dumps(m) + "\n"
        with self.log_lock:
            self.events_f.write(line)
            self.events_f.flush()

    # ---- commits (the verifier's frame callback; the constructor; close())
    def _commit_upto(self, kmax):
        """commit every batch k <= kmax not yet committed: each = the events received so far + the end marker"""
        while True:
            with self.lock:
                k = self.next_k
                if k > kmax:
                    return
                ev = self.pending
                self.pending = []
                self.next_k += 1
                self.batch_events[k] = ev
                for e in ev:                            # the keys held once this batch is applied (in event order)
                    (self.held_names.discard if e[0] == 1 else self.held_names.add)(e[2])
                held = sorted(self.held_names)
                b = PREFIX + b"".join(bytes((e[0] & 0xff, e[1] & 0xff)) for e in ev) + END
                self.committed[k] = b
                tc = time.time()
                self.commit_t[k] = tc
            with open(self.commits_path, "ab") as f:
                f.write(_record(k, b))                 # one append per record; readers skip partial records
            self._log(dict(event="key_commit", k=k, t=tc, event_t=max((e[3] for e in ev), default=0.0),
                           keys=[e[2] for e in ev], types=[e[0] for e in ev], held=held, sources=sorted({e[4] for e in ev}),
                           times=[e[3] for e in ev], srcs=[e[4] for e in ev]))

    def verified(self, k, fb=None):
        """the pipeline's frame callback (main or host thread): frame k is verified -> commit by the lead rule; the
        frame's files are written by the writer thread (this stays short: it delays the next frame's tokens)"""
        tv = time.time()
        self.verified_t[k] = tv
        if self.role == "follower":
            self._poll_leader()
            newest = max(self.batch_times.get(k - self.shown, ()), default=0.0)
        else:
            if self.role == "leader":
                self._wait_follower(k + self.lead - 1)
            self._commit_upto(k + 1 + self.lead)
            ev_prev = self.batch_events.get(k - self.shown, ())
            newest = max((e[3] for e in ev_prev), default=0.0)
            if not self.min_frames_met and len(self.verified_t) >= self.min_frames:
                self._frames_met()
        if fb is None and self.tool is not None:
            fb = self.tool.frame_bytes(k)
        self.wq.put((k, tv, newest, fb))

    def _follower_k(self):
        """(the leader) the newest frame the follower has verified, from the new lines of its DIR/frames.tsv"""
        try:
            with open(self.dir / "frames.tsv", "rb") as f:
                f.seek(self.follower_off)
                b = f.read()
        except OSError:
            return self.follower_k
        cut = b.rfind(b"\n")
        if cut >= 0:
            self.follower_off += cut + 1
            last = b[:cut].rsplit(b"\n", 1)[-1]
            try:
                self.follower_k = max(self.follower_k, int(last.split(b"\t", 1)[0]))
            except ValueError:
                pass
        return self.follower_k

    def _wait_follower(self, need, timeout=FOLLOWER_WAIT_S):
        """(the leader, two GPUs) the leader does not run ahead of the displayed session: before it commits at its
        verification of frame k it waits until the follower has verified frame k + lead - 1 -- the last frame the
        follower can report before this commit (it is then at, or one decode from, the READ that waits for it).  Without
        this a follower that is slower than the leader by any margin falls behind for the rest of the session and every
        committed event waits in the log for it (the first 5-minute chain: the leader 409 frames to the follower's 292,
        latency up to 17 s).  The wait holds back the leader's commits, so its drafter stops at its next READ: the pair
        runs at the slower GPU's rate.  Bounded: a follower that does not come is logged and the leader goes on."""
        if self.follower_gone or self.stop.is_set():
            return
        if self._follower_k() >= need:
            return
        t0 = time.time()
        while self._follower_k() < need:
            if self.stop.is_set():
                return
            if time.time() - t0 > timeout:
                self.sync_timeouts += 1
                self._log(dict(event="follower_lag", need=need, follower_k=self.follower_k, waited_s=round(time.time() - t0, 3)))
                if self.sync_timeouts >= 3:
                    self.follower_gone = True          # no follower any more: the leader ends the session alone
                break
            time.sleep(0.0005)
        self.sync_wait_s += time.time() - t0
        self.sync_waits += 1

    def _poll_leader(self):
        """(the follower) the leader's commits so far, from DIR/events.jsonl: batch -> its events (time, source).  The
        leader's run start (DIR/run.json) sets this run's end; its session_end record ends this run.  Called from the frame
        callback and from the poller thread (one at a time)."""
        with self.leader_lock:
            self._poll_leader_locked()

    def _poll_leader_locked(self):
        if self.deadline_sink is not None and not self.leader_ended:
            # run.json is read again every time: the leader rewrites it when its frame count is reached (min_frames)
            try:
                r = json.loads((self.dir / "run.json").read_text())
                t_run = float(r["t_run"])
                dl = float(r.get("deadline", t_run + float(r.get("seconds", self.seconds))))
                if dl != self.leader_deadline:
                    self.leader_t_run, self.leader_deadline = t_run, dl
                    self.deadline_sink(dl)
            except (OSError, ValueError, KeyError):
                pass
        try:
            with open(self.dir / "events.jsonl") as f:
                f.seek(self.leader_events_off)
                pos = self.leader_events_off
                while True:                          # whole lines only: a half-written last line is read next time
                    ln = f.readline()
                    if not ln or not ln.endswith("\n"):
                        break
                    pos = f.tell()
                    if '"session_end"' in ln and self.deadline_sink is not None:
                        self.leader_ended = True
                        self.deadline_sink(time.time())   # the leader is gone: nothing past its last commit is the session
                        continue
                    if '"key_commit"' not in ln:
                        continue
                    try:
                        r = json.loads(ln)
                    except ValueError:
                        continue
                    k = r.get("k")
                    if k is None:
                        continue
                    self.batch_times[k] = list(r.get("times") or [])
                    self.commit_t[k] = r.get("t")
                    self.batch_events[k] = [(t_, 0, n_, tt, s_, None) for t_, n_, tt, s_ in
                                            zip(r.get("types") or [], r.get("keys") or [], r.get("times") or [],
                                                r.get("srcs") or [])]
                    self.n_events = max(self.n_events, sum(len(v) for v in self.batch_times.values()))
                self.leader_events_off = pos
        except FileNotFoundError:
            pass

    def _writer(self):
        import numpy as np
        while True:
            it = self.wq.get()
            if it is None:
                return
            k, tv, newest, fb = it
            self.frames_tsv.write(f"{k}\t{tv:.6f}\t{newest:.6f}\n")
            self.frames_tsv.flush()
            if fb is not None and self.palette is not None and self.has_bot:
                self.botq.put(fb)                      # the reactive bot sees the verified frame (palette indices)
            if fb is not None and self.palette is not None:
                rgb = self.palette[np.frombuffer(fb, np.uint8)]
                _write_atomic(self.dir / "frames" / f"f{k}.raw", rgb.tobytes())
                old_ = self.dir / "frames" / f"f{k - KEEP_RAW}.raw"     # a long session does not fill /dev/shm: the
                try:                                                      # front-end shows frames as they come
                    old_.unlink()
                except FileNotFoundError:
                    pass
            self.n_written += 1

    def set_palette(self, wad):
        """PLAYPAL (the first 256 colours of lump 0) as a uint8[256, 3] lookup"""
        self.palette = playpal(wad)

    # ---- key sources
    def start_source(self, spec):
        th = threading.Thread(target=self._source, args=(spec,), daemon=True)
        th.start()
        self.sources.append(th)

    def _source(self, spec):
        kind, _, arg = spec.partition(":")
        if kind == "poisson":                          # doom_peer.py `random:MEAN_MS:SEED`, event for event
            mean_ms, _, seed = arg.partition(":")
            rng = random.Random(int(seed or 1))
            mean = float(mean_ms) / 1000.0
            held_rand = None
            while not self.stop.is_set():
                time.sleep(rng.expovariate(1 / mean))
                if self.stop.is_set():
                    break
                if held_rand is None:
                    held_rand = rng.choice(POISSON_KEYS)
                    self.event(held_rand, 0, time.time(), spec)
                else:
                    self.event(held_rand, 1, time.time(), spec)
                    held_rand = None
        elif kind == "bot":                            # doom_peer.py `bot[:SEED]`: one decision per verified frame
            bot = Bot(320, 200, [tuple(int(x) for x in c) for c in self.palette.tolist()], int(arg or 1))
            while True:
                it = self.botq.get()
                if it is None or self.stop.is_set():
                    break
                t = time.time()                        # the frame reached the peer: it decides now
                for ty, kc in bot.decide(it):
                    self.event(CODE_NAME[kc], ty, t, spec)
        elif kind == "file":
            # file            -> DIR/keys.json of the session directory
            # file:NAME.json  -> DIR/NAME.json;  file:/abs/dir -> that directory's keys.json;  file:/abs/file.json -> it
            path = (Path(arg) if "/" in arg else self.dir / arg) if arg else self.dir
            if path.is_dir() or path.suffix != ".json":
                path = path / "keys.json"
            self._log(dict(event="key_source_file", path=str(path)))
            last = None
            held = set()
            while not self.stop.is_set():
                try:
                    j = json.loads(path.read_text())
                except Exception:                       # noqa: BLE001
                    j = None
                if isinstance(j, dict) and j.get("seq") != last and isinstance(j.get("keys"), list):
                    t = float(j.get("t", time.time()))
                    if last is None and t < self.t0:       # the snapshot that was there when the run started: its keys are
                        t = time.time()                    # held from now (an old t would count the start-up as latency)
                    last = j.get("seq")
                    now = set(str(x).lower() for x in j["keys"])
                    for nme in sorted(held - now):
                        self.event(nme, 1, t, spec, seq=last)
                    for nme in sorted(now - held):
                        self.event(nme, 0, t, spec, seq=last)
                    held = now
                time.sleep(0.002)
        else:
            self._log(dict(event="key_source_unknown", spec=spec))

    # ---- the end
    def close(self, host_frames, bad, rejected_drafts, ref_frames=None, t_run=None):
        """the session is over: stop the sources, release every reader, account, write summary.json.
        host_frames: the verifier's list of frame hashes (index = frame); ref_frames: the reference VM's, or None"""
        t_end = time.time()
        if not self.started:                         # the run never started (a failed seed): nothing to account
            self.start(t_run or time.time())
        self.stop.set()
        time.sleep(0.02)
        self.wq.put(None)
        self.wth.join(timeout=30)
        self.botq.put(None)
        if self.poll_th is not None:
            self.poll_th.join(timeout=5)
        if self.role == "follower":
            self._poll_leader()
        n_uncommitted = len(self.pending)
        real_end = self.next_k if self.role != "follower" else (max(self.batch_events) + 1 if self.batch_events else 0)
        real_bytes = sum(8 + len(b) for b in self.committed.values())
        lat, wait, c2v = {}, {}, {}
        for k, ev in self.batch_events.items():
            # batch k is delivered by the READ that FOLLOWS frame line k (doom_e1m1.E1M1Tool: the READ after frame line k
            # returns script(k)), so frame k + 1 is the first frame that can show its keys (measured on the reference VM:
            # RIGHT or UP in batch 40 -> the first differing frame is 41; NOTES.md §15)
            tv = self.verified_t.get(k + self.shown)
            if k < self.frames_before:                 # read before the run (frame k is seed): no latency to measure
                continue
            tc = self.commit_t.get(k)
            for _, _, _, t, src, _ in ev:
                if tv is not None:
                    lat.setdefault(src, []).append((tv - t) * 1000.0)
                    c2v.setdefault(src, []).append((tv - tc) * 1000.0)
                wait.setdefault(src, []).append((tc - t) * 1000.0)
        if self.role != "follower":                     # release: idle batches far past the session's end (not part of
            with open(self.commits_path, "ab") as f:    # the session)
                f.write(b"".join(_record(k, PREFIX + END) for k in range(real_end, real_end + RELEASE)))
        if self.record_keys and self.role != "follower":
            Path(self.record_keys).parent.mkdir(parents=True, exist_ok=True)
            with open(self.commits_path, "rb") as f:
                real = f.read(real_bytes)
            with open(self.record_keys, "wb") as f:
                f.write(real)
        vt = sorted(self.verified_t.values())           # the frames the pipeline verified in this run (1..N)
        gaps = [b - a for a, b in zip(vt, vt[1:])]
        n = len(vt)
        span = (vt[-1] - vt[0]) if len(vt) >= 2 else 0.0
        eq = None
        if ref_frames is not None:
            m = min(len(ref_frames), n)
            eq = sum(1 for i in range(m) if ref_frames[i] == host_frames[i])
        p50gap = sorted(gaps)[len(gaps) // 2] * 1000.0 if gaps else None
        summary = dict(
            role=self.role, frames=n, seconds=round(t_end - (t_run or self.t0), 3), lead=self.lead,
            fps_decode_span=round((n - 1) / span, 3) if span > 0 else None,
            fps_with_startup=round(n / max(vt[-1] - t_run, 1e-9), 3) if (vt and t_run) else None,
            frame_gap_ms=dict(p50=round(p50gap, 2) if p50gap is not None else None,
                              max=round(max(gaps) * 1000.0, 1) if gaps else None),
            hangs=sum(1 for g in gaps if g > HANG_S),
            exact=(bad is None), first_bad=bad, rejected_draft_tokens=rejected_drafts,
            key_events=self.n_events, events_uncommitted=n_uncommitted, batches_committed=real_end,
            frames_equal_reference=eq,
            frames_compared=(min(len(ref_frames), n) if ref_frames is not None else 0),
            latency_ms={s: _pct(v) for s, v in lat.items()},
            commit_wait_ms={s: _pct(v) for s, v in wait.items()},
            commit_to_verified_ms={s: _pct(v) for s, v in c2v.items()},
            fresh_input=self.shown == 0,
            latency_definition=f"key event arrival -> verification of frame k + {self.shown} for an event of batch k (the first frame that can show it)",
            measured=dict(sustained=_sustained(vt)),
            follower_sync=(dict(waits=self.sync_waits, wait_s=round(self.sync_wait_s, 3), timeouts=self.sync_timeouts) if self.role == "leader" else None),
            input_full=self.input_full, frames_written=self.n_written, key_log=str(self.commits_path), record_keys=self.record_keys,
            info=self.info, t_start=self.t0, t_run=t_run, t_end=t_end,
            min_frames=self.min_frames, max_seconds=self.max_seconds if self.min_frames else None,
            min_frames_met=self.min_frames_met if self.role != "follower" else None,
            leader_t_run=self.leader_t_run if self.role == "follower" else None)
        self._log(dict(event="session_end", frames=n, fps_decode_span=summary["fps_decode_span"],
                       hangs=summary["hangs"], exact=summary["exact"]))
        _write_atomic(self.dir / ("summary.json" if self.display else "summary_leader.json"),
                      json.dumps(summary, indent=1).encode())
        if self.events_f is not None:
            self.events_f.close()
        self.frames_tsv.close()
        self.closed = True
        return summary


_CONFIG = {}


def configure(session, lead, seconds, sources, record_keys, info, role="solo", min_frames=0, max_seconds=None):
    """the worker process: set before gpu(); load_keys('live:...') and gpu() read it"""
    _CONFIG.update(session=session, lead=int(lead), seconds=float(seconds), sources=list(sources), record_keys=record_keys,
                   info=info, role=role, min_frames=int(min_frames or 0), max_seconds=max_seconds)


def config():
    return _CONFIG
