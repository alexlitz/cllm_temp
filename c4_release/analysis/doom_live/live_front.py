#!/usr/bin/env python3
"""live_front.py -- the human-facing front-end of interactive realtime Doom: keyboard capture,
display, the bots, and the latency accounting.

*[draft -- AI-written, pending review]*

    # with the GPU driver (or the mock, or the doom_play adapter) serving DIR:
    python3 live_front.py --dir /dev/shm/llmvm_live/s1 --keyboard --display window --scale 3
    python3 live_front.py --dir DIR --bot busy   --display none      # Poisson player, mean 250 ms
    python3 live_front.py --dir DIR --bot slow   --display ppm:/tmp/ppm
    python3 live_front.py --dir DIR --bot reactive:5 --display window:2
    python3 mock_driver.py --dir DIR --fps 30 --latency-ms 60 --lead 1 &      # a stand-in for the driver

Key source (one of):
  --bot busy | slow          the two Poisson players of DOOM_MIRROR_DRAFT.md §5.1 / peers/doom_peer.py
                             `random:MEAN:SEED`: press / release of one of right, left, up, ctrl, one key
                             held at a time, exponential intervals, mean 250 ms (busy) / 1000 ms (slow)
  --bot poisson:MEAN_MS:SEED the same with any mean (stress tests)
  --bot reactive[:SEED]      the reactive bot of peers/doom_peer.py (bot): decides from each frame it
                             reads -- turns toward motion or brightness, holds forward, fires when the
                             centre changes, strafes and turns when blocked
  --keyboard                 a human: in an X11 window (arrows or WASD = up/down/left/right, Ctrl = fire,
                             Alt, Shift, Space, Enter, Esc, Tab, Backspace, , . digits and letters as the
                             deployed page's KEYMAP) or at a terminal in raw mode (terminals report no
                             modifier press and no key release: f = ctrl, r = shift, u = alt, and a key
                             stays held --term-hold ms after its last press)

Display (one of): --display window[:SCALE] (SDL2 through pygame, nearest-neighbour, 2-4x, default 3),
--display none, --display ppm:OUTDIR (one P6 file per frame).  A frame is shown only after the driver
has verified it (its frames.tsv line) and never ahead of another; the display time of every frame is
recorded.

Accounting (exact by construction, from the front-end's own records and the driver's):
  * every key event has the time t written in keys.json;
  * its batch is the driver's first commit (events.jsonl, in k order) whose event_t >= t, checked
    to include it (the previous commit's event_t < t <= this event_t, commit time >= t, and the
    frames.tsv event_t of frame k equals the commit's);
  * its latency = display time of frame k minus t.  p50 / p95 / max per key source and per key name.
  * verified fps = frames displayed per second of wall time: first displayed frame to last
    (fps.first_to_last), from the first displayed frame to the end (fps.to_end), and the steady
    state after the first second (fps.after_1s: frames displayed at >= first + 1 s, over the
    time from first + 1 s to the last).
  * the front-end's own overhead: keys.write_us (event time -> keys.json in place), display_lag_ms
    (verified_t of a frame -> on screen), display.show_ms (the blit / file write), loop_ms.
Written to DIR/summary_front.json and printed as one JSON line on stdout (progress goes to stderr).

Stop: the driver's summary.json appears and every frame in frames.tsv is shown; --seconds S after
info.json appeared; --max-frames N; the window is closed; Ctrl+C, Ctrl+D or SIGTERM.
"""
import argparse
import collections
import json
from array import array
import os
import random
import select
import signal
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # a shared box: one thread
    os.environ.setdefault(_v, "1")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import liveproto as lp  # noqa: E402
from keymap import NAME_TO_CODE, NOT_IN_DRIVER_KEYMAP, WIRE_NAME  # noqa: E402
from sustained import frame_series  # noqa: E402
from sustained import human as human_sustained  # noqa: E402

POISSON_KEYS = ["right", "left", "up", "ctrl"]  # the peer's RIGHT, LEFT, UP, FIRE


class PackedLog:
    """A list of records in packed arrays, read back as tuples: 19 bytes per key event and 24 per
    keys.json write instead of ~350 bytes of tuples, floats and lists (the reactive bot makes ~26
    events a second: 0.55 MB a minute as objects).  `fields`: (array typecode, encode, decode)."""

    def __init__(self, fields):
        self.fields = fields
        self.cols = [array(tc) for tc, _, _ in fields]

    def append(self, rec):
        for col, (_, enc, _), v in zip(self.cols, self.fields, rec):
            col.append(enc(v))

    def __len__(self):
        return len(self.cols[0])

    def __getitem__(self, i):
        return tuple(dec(col[i]) for col, (_, _, dec) in zip(self.cols, self.fields))

    def __iter__(self):
        return (self[i] for i in range(len(self)))


_NAMES = []  # key names seen, by index


def _name_id(n):
    if n not in _NAMES:
        _NAMES.append(n)
    return _NAMES.index(n)


def event_log():
    """(t, seq or None, name, down)"""
    ident = lambda x: x
    return PackedLog([("d", ident, ident), ("q", lambda q: -1 if q is None else q, lambda q: None if q < 0 else q),
                      ("H", _name_id, lambda i: _NAMES[i]), ("b", int, bool)])


def write_log():
    """(t, seq, keys, t_in_place): the held set of a write is in the journal, not kept in memory"""
    ident = lambda x: x
    return PackedLog([("d", ident, ident), ("q", ident, ident), ("b", lambda k: 0, lambda k: None), ("d", ident, ident)])


class KeyState:
    """The held keys (names, with a count: two physical keys may map to one name) and the
    keys.json writer: one atomic write per change of the held set.  Every event and every write
    is appended to DIR/front_keys.jsonl (the journal a --resummarize rebuilds from)."""

    def __init__(self, d, journal=None):
        self.d = d
        self.journal = journal
        self.counts = {}
        self.cur = set()
        self.seq = 0
        self.events = event_log()  # every key event: (t, seq_of_write_or_None, name, down)
        self.writes = write_log()  # every keys.json write: (t, seq, None, t_in_place)
        self.repeats_ignored = 0
        self.all_keys = False  # also send the names the GPU driver's key map lacks ("0")
        self.not_sent = 0

    def held(self):
        return {n for n, c in self.counts.items() if c > 0}

    def initial(self):
        t = time.time()
        self._write(t, set())

    def key_event(self, name, down):
        """A physical key went down or up.  The event time is captured first, before any other
        work; keys.json is rewritten only when the held set changes."""
        t = time.time()
        name = WIRE_NAME.get(name, name)  # comma, period -> "," "." (the driver's names)
        if name in NOT_IN_DRIVER_KEYMAP and not self.all_keys:
            self.not_sent += 1
            return
        c = self.counts.get(name, 0)
        if down:
            changed = c == 0
            c += 1
        else:
            changed = c == 1
            c = max(0, c - 1)
        if c == 0:
            self.counts.pop(name, None)
        else:
            self.counts[name] = c
        if changed:
            self.cur = self.held()
            self._write(t, self.cur, event=(name, down))
        else:
            self.repeats_ignored += 1
            self.events.append((t, None, name, down))
            self._log(json.dumps({"t": t, "seq": None, "name": name, "down": down}))

    def release_all(self):
        for n in sorted(self.held()):
            self.key_event(n, False)

    def _log(self, line):
        if self.journal is not None:
            self.journal.write(line + "\n")
            self.journal.flush()

    def _write(self, t, keys, event=None):
        self.seq += 1
        t2 = lp.write_keys(self.d, t, self.seq, keys)
        self.writes.append((t, self.seq, sorted(keys), t2))
        self._log(json.dumps({"t": t, "seq": self.seq, "keys": sorted(keys), "t_in_place": t2,
                              "name": event[0] if event else None, "down": event[1] if event else None}))
        if event is not None:
            self.events.append((t, self.seq, event[0], event[1]))


# ---------------------------------------------------------------- key sources
class PoissonBot:
    """peers/doom_peer.py `random:MEAN:SEED`: key changes (press / release of one of right, left,
    up, ctrl) at exponential intervals; one key held at a time."""

    def __init__(self, keys, mean_ms, seed):
        self.keys, self.mean, self.rng = keys, mean_ms / 1e3, random.Random(seed)
        self.held = None
        self.next_t = None
        self.name = "poisson"

    def start(self, now):
        self.next_t = now + self.rng.expovariate(1 / self.mean)

    def poll(self, now):
        n = 0
        while now >= self.next_t and n < 64:  # a bounded burst per loop iteration keeps the loop responsive
            n += 1
            if self.held is None:
                self.held = self.rng.choice(POISSON_KEYS)
                self.keys.key_event(self.held, True)
            else:
                self.keys.key_event(self.held, False)
                self.held = None
            self.next_t += self.rng.expovariate(1 / self.mean)


class ReactiveBot:
    """peers/doom_peer.py Bot, on the RGB frame instead of palette indices: luminance from the
    bytes it reads."""

    UP, FIRE, LEFT, RIGHT, STRAFE_L, STRAFE_R = "up", "ctrl", "left", "right", "comma", "period"

    def __init__(self, keys, w, h, seed):
        self.keys = keys
        self.w, self.h = w, h
        self.rng = random.Random(seed)
        self.held = set()
        self.blocked = 0
        self.turn = None
        self.vh = int(h * 0.84)  # above the status bar
        self.decide_ms = array("f")
        # the luminance planes are reused: four 215 KB temporaries per frame, one of them kept to
        # the next frame, made the allocator's heap creep (RSS +0.7 MB a minute, no Python object
        # growing); the arithmetic and its order are unchanged
        self.L, self.prevL, self.dbuf, self.tmp = (np.empty((self.vh, w), np.float32) for _ in range(4))
        self.have_prev = False

    def frame(self, b):
        t0 = time.perf_counter()
        a = np.frombuffer(b, dtype=np.uint8).reshape(self.h, self.w, 3)[: self.vh]
        L, tmp = self.L, self.tmp
        np.multiply(a[..., 0], np.float32(0.299), out=L)
        np.multiply(a[..., 1], np.float32(0.587), out=tmp)
        L += tmp
        np.multiply(a[..., 2], np.float32(0.114), out=tmp)
        L += tmp
        want = {self.UP}
        cols = L.mean(axis=0)
        third = self.w // 3
        left, right = cols[:third].mean(), cols[-third:].mean()
        if self.have_prev:
            d = np.subtract(L, self.prevL, out=self.dbuf)
            np.abs(d, out=d)
            dc = d.mean(axis=0)
            c = d[self.vh // 3: 2 * self.vh // 3, third: 2 * third].mean()
            if c > 6.0:
                want.add(self.FIRE)
            moved = d.mean()
            if moved < 0.4:
                self.blocked += 1
            else:
                self.blocked = 0
            ml, mr = dc[:third].mean(), dc[-third:].mean()
            if max(ml, mr) > 3.0 and abs(ml - mr) > 1.0:
                self.turn = self.LEFT if ml > mr else self.RIGHT
            elif abs(left - right) > 4.0:
                self.turn = self.LEFT if left > right else self.RIGHT
            else:
                self.turn = None
        self.L, self.prevL, self.have_prev = self.prevL, L, True
        if self.blocked >= 3:
            want.add(self.STRAFE_L if self.rng.random() < 0.5 else self.STRAFE_R)
            want.add(self.RIGHT if self.rng.random() < 0.5 else self.LEFT)
            if self.blocked > 12:
                self.blocked = 0
        elif self.turn is not None:
            want.add(self.turn)
        for k in sorted(self.held - want):
            self.keys.key_event(k, False)
        for k in sorted(want - self.held):
            self.keys.key_event(k, True)
        self.held = want
        self.decide_ms.append((time.perf_counter() - t0) * 1e3)


class PygameKeys:
    """The X11 window's keyboard: the page's KEYMAP plus WASD as aliases of the arrows."""

    BIND = None  # built lazily against pygame's constants

    def __init__(self, keys, pygame):
        self.keys, self.pg = keys, pygame
        if PygameKeys.BIND is None:
            K = pygame
            b = {K.K_UP: "up", K.K_DOWN: "down", K.K_LEFT: "left", K.K_RIGHT: "right",
                 K.K_w: "up", K.K_s: "down", K.K_a: "left", K.K_d: "right",
                 K.K_LCTRL: "ctrl", K.K_RCTRL: "ctrl", K.K_LALT: "alt", K.K_RALT: "alt",
                 K.K_LSHIFT: "shift", K.K_RSHIFT: "shift",
                 K.K_SPACE: "space", K.K_RETURN: "enter", K.K_KP_ENTER: "enter", K.K_ESCAPE: "esc",
                 K.K_TAB: "tab", K.K_BACKSPACE: "backspace", K.K_COMMA: "comma", K.K_PERIOD: "period"}
            for i in range(10):
                b[getattr(K, f"K_{i}")] = str(i)
                b[getattr(K, f"K_KP{i}")] = str(i)
            for c in "abcdefghijklmnopqrstuvwxyz":
                b.setdefault(getattr(K, f"K_{c}"), c)
            PygameKeys.BIND = b
        self.down = {}  # pygame key -> name (repeats of a held key are ignored)

    def poll(self, now):
        for e in self.pg.event.get():
            if e.type == self.pg.QUIT:
                return "window closed"
            if e.type == self.pg.WINDOWFOCUSLOST and self.down:
                self.keys.release_all()
                self.down.clear()
                continue
            if e.type == self.pg.KEYDOWN:
                n = self.BIND.get(e.key)
                if n is not None and e.key not in self.down:
                    self.down[e.key] = n
                    self.keys.key_event(n, True)
            elif e.type == self.pg.KEYUP:
                n = self.down.pop(e.key, None)
                if n is not None:
                    self.keys.key_event(n, False)
        return None


class TermKeys:
    """A human at the terminal, stdin in raw(ish) mode: no echo, no line editing, signals kept
    (Ctrl+C still interrupts).  A terminal reports key presses (and autorepeat) but no key release
    and no modifier press on its own, so: WASD / arrows = directions, f = ctrl (fire), r = shift
    (run), u = alt, and a key stays held --term-hold ms after its last press or repeat.  Ctrl+D
    quits."""

    BIND = {"w": "up", "a": "left", "s": "down", "d": "right", "f": "ctrl", "r": "shift", "u": "alt",
           " ": "space", "\r": "enter", "\n": "enter", "\t": "tab", "\x7f": "backspace", "\x08": "backspace",
           ",": "comma", ".": "period"}

    def __init__(self, keys, hold_s):
        import termios
        import tty
        self.keys, self.hold_s, self.termios = keys, hold_s, termios
        self.fd = sys.stdin.fileno()
        if not os.isatty(self.fd):
            raise SystemExit("--keyboard without a window needs a terminal on stdin (or use --display window)")
        self.old = termios.tcgetattr(self.fd)
        new = list(self.old)
        new[3] &= ~(termios.ECHO | termios.ICANON)
        new[6][termios.VMIN] = 1     # cc[VMIN]: a read after select() returns at least one byte
        new[6][termios.VTIME] = 0
        termios.tcsetattr(self.fd, termios.TCSANOW, new)
        self.held = {}  # name -> release time
        self.state = 0  # 0 normal, 1 after ESC, 2 after ESC [
        self.esc_since = None

    def close(self):
        self.termios.tcsetattr(self.fd, self.termios.TCSANOW, self.old)

    def press(self, ch):
        if ch == "\x1b":
            n = "esc"
        else:
            n = self.BIND.get(ch)
            if n is None and (ch.isdigit() or "a" <= ch <= "z"):
                n = ch
        if n is None:
            return
        now = time.time()
        if n in self.held:
            self.held[n] = now + self.hold_s  # autorepeat or a second press: stays held
        else:
            self.held[n] = now + self.hold_s
            self.keys.key_event(n, True)

    def poll(self, now):
        r, _, _ = select.select([self.fd], [], [], 0)
        if r:
            data = os.read(self.fd, 256)
            if not data:
                return "stdin closed"
            for ch in data.decode("utf-8", "replace"):
                if ch == "\x04":
                    return "ctrl-d"
                if self.state == 0:
                    if ch == "\x1b":
                        self.state, self.esc_since = 1, now
                    else:
                        self.press(ch)
                elif self.state == 1:
                    if ch in "[O":
                        self.state = 2
                    else:
                        self.press("\x1b")  # the ESC stood alone
                        self.state = 0
                        if ch == "\x1b":
                            self.state, self.esc_since = 1, now
                        else:
                            self.press(ch)
                else:  # after ESC [ or ESC O
                    m = {"A": "up", "B": "down", "C": "right", "D": "left"}.get(ch)
                    if m:
                        self.press(m)
                    self.state = 0
        if self.state == 1 and now - self.esc_since >= 0.03:  # a lone Escape
            self.press("\x1b")
            self.state = 0
        for n in [n for n, until in self.held.items() if now >= until]:
            del self.held[n]
            self.keys.key_event(n, False)
        return None


# ---------------------------------------------------------------- displays
class DisplayNone:
    name = "none"

    def __init__(self, w, h):
        pass

    def show(self, k, b):
        return time.time()

    def close(self):
        pass


class DisplayPPM:
    def __init__(self, w, h, outdir):
        self.w, self.h, self.outdir = w, h, outdir
        os.makedirs(outdir, exist_ok=True)
        self.name = f"ppm:{outdir}"

    def show(self, k, b):
        with open(os.path.join(self.outdir, f"f{k}.ppm"), "wb") as f:
            f.write(b"P6\n%d %d\n255\n" % (self.w, self.h))
            f.write(b)
        return time.time()

    def close(self):
        pass


class DisplayWindow:
    def __init__(self, w, h, scale):
        import pygame
        self.pg = pygame
        pygame.init()
        self.w, self.h, self.scale = w, h, scale
        self.screen = pygame.display.set_mode((w * scale, h * scale), vsync=0)
        pygame.display.set_caption(f"llmvm live  ({w}x{h} x{scale})")
        self.name = f"window:{scale}x"

    def show(self, k, b):
        pg = self.pg
        s = pg.image.frombuffer(b, (self.w, self.h), "RGB").convert()  # the display's format (scale needs it)
        pg.transform.scale(s, (self.w * self.scale, self.h * self.scale), self.screen)
        pg.display.flip()
        return time.time()

    def caption(self, text):
        self.pg.display.set_caption(text)

    def close(self):
        self.pg.display.quit()
        self.pg.quit()


# ---------------------------------------------------------------- the front-end
class ShownLog:
    """The frames shown, (k, verified_t, event_t, display_t or None) each, in four packed arrays:
    32 bytes per frame (a list of tuples of floats is ~210 bytes per frame: 11 MB per 30 minutes
    at 30 fps, and its small objects interleave with every other allocation of the loop)."""

    def __init__(self, rows=()):
        self.k, self.vt, self.et, self.dt = array("q"), array("d"), array("d"), array("d")
        for r in rows:
            self.append(r)

    def append(self, r):
        self.k.append(r[0])
        self.vt.append(r[1])
        self.et.append(r[2])
        self.dt.append(float("nan") if r[3] is None else r[3])

    def __len__(self):
        return len(self.k)

    def _row(self, i):
        d = self.dt[i]
        return (self.k[i], self.vt[i], self.et[i], None if d != d else d)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self._row(j) for j in range(*i.indices(len(self.k)))]
        return self._row(i if i >= 0 else len(self.k) + i)

    def __iter__(self):
        return (self._row(i) for i in range(len(self.k)))


class FrontEnd:
    def __init__(self, a):
        self.a = a
        self.early = bool(getattr(a, "early", False))
        self.d = lp.ensure_dir(a.dir)
        self.keys = KeyState(self.d)
        self.keys.all_keys = bool(getattr(a, "all_keys", False))
        self.shown = ShownLog()  # (k, verified_t, event_t, display_t)
        # per-frame costs in a compact array; per-iteration loop times in a bounded ring (the
        # last 20,000 iterations, ~12 s) plus the global maximum -- one float per iteration kept
        # for 30 minutes was 100 MB of RSS in the first 30-minute session
        self.show_ms = array("f")
        self.loop_ms = collections.deque(maxlen=20000)
        self.loop_max = 0.0
        self.last_summary_check = 0.0
        self.raw_errors = 0
        self.order_errors = 0
        self.repeats = 0           # the driver reported the frame on screen a second time
        self.last_k = -1
        self.open, self.confirm_s, self.differ = {}, [], 0      # --early: shown and not yet accepted; shown -> accepted; differing
        self.stop_reason = None
        self.t_start = time.time()
        self.rss_start = rss_kb().get("VmRSS")
        self.loadavg_start = loadavg()
        self.t_info = None
        self.info = None
        self.bot = None
        self.reactive = None
        self.kbd = None
        self.display = None
        self.bot_started = False
        self.j_frames = None
        self.res_log = None
        self.rss_loop_end = None

    def stop(self, reason):
        if self.stop_reason is None:
            self.stop_reason = reason

    # ---- the loop
    def run(self):
        a = self.a
        # first act: announce the front-end (no key held); a driver may wait for keys.json
        self.keys.initial()
        # journals for --resummarize (a hard death loses nothing but the last in-flight frame)
        self.j_frames = open(os.path.join(self.d, "front_frames.tsv"), "a")
        self.keys.journal = open(os.path.join(self.d, "front_keys.jsonl"), "a")
        self.res_log = lp.ResourceLog(self.d, "front_resource.tsv")  # RSS and RAM-disk use, once a second
        # the window opens before the driver's info.json (pygame's start-up takes ~1 s under load;
        # frames produced meanwhile would be skipped at the join); recreated if the size differs
        if a.display.partition(":")[0] == "window":
            self.display = self.make_display(a.display, 320, 200)
        info = lp.wait_info(self.d, timeout=a.wait_s)
        if info is None:
            print(json.dumps({"error": f"no {lp.INFO} in {self.d} within {a.wait_s} s", "dir": self.d}))
            return 2
        self.t_info = time.time()
        self.info = info
        w, h = int(info["w"]), int(info["h"])
        self.size = w * h * 3
        if self.display is None or (isinstance(self.display, DisplayWindow) and (self.display.w, self.display.h) != (w, h)):
            self.display = self.make_display(a.display, w, h)
        self.make_keys(a, w, h)
        lp.write_json_atomic(self.d, "front_meta.json", {"key_source": self.key_source, "display": a.display, "info": info,
                                                          "t_start": self.t_start, "t_info": self.t_info, "python": sys.version})
        flog = lp.FrameLog(self.d, skip_existing=True, name=lp.DRAFTS_TSV if self.early else lp.FRAMES_TSV)
        checked = lp.FrameLog(self.d, skip_existing=False) if self.early else None
        self.skipped_at_join = flog.skipped
        # doom_play: "a key-event thread starts when frame 0 is verified" -> the Poisson players
        # start at the first frame shown
        signal.signal(signal.SIGINT, lambda *_: self.stop("sigint"))
        signal.signal(signal.SIGTERM, lambda *_: self.stop("sigterm"))
        last_status = 0.0
        try:
            while not self.stop_reason:
                t_loop = time.perf_counter()
                now = time.time()
                if self.kbd is not None:
                    r = self.kbd.poll(now)
                    if r:
                        self.stop(r)
                        break
                if self.bot is not None and self.bot_started:
                    self.bot.poll(time.time())
                rows = flog.poll()
                if checked:
                    self.confirm(checked.poll())
                if rows:
                    for (k, vt, et) in rows:
                        self.show_frame(k, vt, et)
                if a.seconds and now - self.t_info >= a.seconds:
                    self.stop(f"--seconds {a.seconds}")
                if a.max_frames and len(self.shown) >= a.max_frames:
                    self.stop(f"--max-frames {a.max_frames}")
                if self.stop_reason is None and now - self.last_summary_check >= 0.1:  # the driver's end, at 10 Hz
                    self.last_summary_check = now
                    driver_done = lp.read_json_if_present(self.d, lp.SUMMARY) is not None
                else:
                    driver_done = False
                if self.stop_reason is None and driver_done:
                    # the driver is done: show what it wrote last, then stop
                    for (k, vt, et) in flog.poll():
                        self.show_frame(k, vt, et)
                    if checked:
                        self.confirm(checked.poll())
                    self.stop("driver finished (summary.json)")
                    break
                self.res_log.maybe(now, len(self.shown))
                x = (time.perf_counter() - t_loop) * 1e3
                self.loop_ms.append(x)
                if x > self.loop_max:
                    self.loop_max = x
                if not a.quiet and now - last_status >= 1.0 and self.shown:
                    last_status = now
                    n = len(self.shown)
                    fps = (n - 1) / (self.shown[-1][3] - self.shown[0][3]) if n >= 2 else 0.0
                    lag = (self.shown[-1][3] - self.shown[-1][1]) * 1e3 if n else 0.0
                    msg = f"frame {self.last_k}  {fps:.2f} fps  display lag {lag:.1f} ms  keys.json writes {len(self.keys.writes)}"
                    print(msg, file=sys.stderr, flush=True)
                    if hasattr(self.display, "caption"):
                        self.display.caption(f"llmvm live  {msg}")
                time.sleep(a.poll_s)
        finally:
            if isinstance(self.kbd, TermKeys):
                self.kbd.close()
            self.rss_loop_end = rss_kb().get("VmRSS")  # before the accounting, which allocates its own
        return 0

    def make_display(self, spec, w, h):
        kind, _, arg = spec.partition(":")
        if kind == "none":
            return DisplayNone(w, h)
        if kind == "ppm":
            if not arg:
                raise SystemExit("--display ppm:OUTDIR needs OUTDIR")
            return DisplayPPM(w, h, arg)
        if kind == "window":
            scale = int(arg) if arg else self.a.scale
            if not 2 <= scale <= 4:
                raise SystemExit("window scale must be 2..4")
            return DisplayWindow(w, h, scale)
        raise SystemExit(f"unknown --display {spec!r}")

    def make_keys(self, a, w, h):
        if a.keyboard:
            if isinstance(self.display, DisplayWindow):
                import pygame
                self.kbd = PygameKeys(self.keys, pygame)
                self.key_source = "keyboard(window)"
            else:
                self.kbd = TermKeys(self.keys, a.term_hold / 1e3)
                self.key_source = "keyboard(terminal)"
            return
        bot = a.bot or "busy"
        kind, _, arg = bot.partition(":")
        if kind in ("busy", "slow"):
            self.bot = PoissonBot(self.keys, 250.0 if kind == "busy" else 1000.0, a.seed)
            self.key_source = kind
        elif kind == "poisson":
            mean, _, seed = arg.partition(":")
            self.bot = PoissonBot(self.keys, float(mean), int(seed) if seed else a.seed)
            self.key_source = bot
        elif kind == "reactive":
            seed = int(arg) if arg else a.seed
            self.reactive = ReactiveBot(self.keys, w, h, seed)
            self.key_source = f"reactive:{seed}"
        else:
            raise SystemExit(f"unknown --bot {bot!r}")

    def show_frame(self, k, verified_t, event_t):
        if self.bot is not None and not self.bot_started:
            self.bot_started = True
            self.bot.start(time.time())
        if k == self.last_k:       # the GPU driver's two threads can both report one accepted frame: shown already
            self.repeats += 1
            return
        b = lp.read_raw(self.d, k, self.size, kind="d" if self.early else "f")
        if b is None:
            self.raw_errors += 1
            self.shown.append((k, verified_t, event_t, None))
            return
        if self.reactive is not None:
            self.reactive.frame(b)  # the bot reacts to the frame it just read, before the display
        t0 = time.perf_counter()
        dt = self.display.show(k, b)
        self.show_ms.append((time.perf_counter() - t0) * 1e3)
        self.shown.append((k, verified_t, event_t, dt))
        self._journal_frame(k, verified_t, event_t, dt)
        if k <= self.last_k:
            self.order_errors += 1
        self.last_k = k
        if self.early:
            self.open[k] = (dt, b)

    def confirm(self, rows):
        """(--early) the network accepted these frames: each must be the picture that was shown"""
        for k, vt, _ in rows:
            if k not in self.open:
                continue
            dt, b = self.open.pop(k)
            self.confirm_s.append(vt - dt)
            if lp.read_raw(self.d, k, self.size) != b:
                self.differ += 1
                self.stop(f"frame {k}: the accepted picture is not the one shown")

    def _journal_frame(self, k, verified_t, event_t, dt):
        """front_frames.tsv: one line per frame shown (k, verified_t, event_t, display_t) -- the
        display times survive a hard death (X server loss); --resummarize rebuilds from them."""
        if self.j_frames is not None:
            self.j_frames.write(f"{k}\t{verified_t!r}\t{event_t!r}\t{dt!r}\n")
            self.j_frames.flush()

    # ---- the accounting
    def account(self):
        commits = sorted((c for c in lp.read_jsonl(os.path.join(self.d, lp.EVENTS)) if c.get("event") == "key_commit"),
                         key=lambda c: int(c["k"]))
        shown_by_k = {}
        for (k, vt, et, dt) in self.shown:
            shown_by_k.setdefault(k, (vt, et, dt))
        # which frames.tsv row carries batch k's event_t: row k (the mock, the adapter: 0) or row
        # k + 1 (the GPU driver's live_play.py writes "event_t of the newest event of batch k-1"
        # on row k: 1).  Found from the data; the events' frame is row k + offset.
        off, _ = frame_batch_offset(commits, [(k, vt, et) for (k, vt, et, dt) in self.shown])
        early = off_known = self.early
        if early:
            off = self.info["frame_of_batch"]      # the drafts carry no event times
        self.batch_offset = off
        if off:
            shown_by_k = {k - off: v for k, v in shown_by_k.items()}
        # cross-check frames.tsv against the commits
        tsv_et = {k - off: et for (k, vt, et, dt) in self.shown}
        mism = 0
        for c in commits:
            k = int(c["k"])
            if not off_known and k in tsv_et and abs(float(tsv_et[k]) - float(c["event_t"])) > 2e-6:
                mism += 1
        out = []
        prev_et = 0.0
        j = 0
        for (t, seq, name, down) in self.keys.events:
            if seq is None:
                continue  # a repeat of a held key: no change, no keys.json write
            while j < len(commits) and not (float(commits[j]["event_t"]) >= t):
                prev_et = float(commits[j]["event_t"])
                j += 1
            rec = {"t": t, "seq": seq, "name": name, "down": down, "k": None}
            if j < len(commits):
                c = commits[j]
                k = int(c["k"])
                rec["k"] = k
                rec["commit_t"] = float(c["t"])
                rec["included"] = (prev_et < t <= float(c["event_t"]) and float(c["t"]) >= t - 1e-6)
                if not rec["included"]:
                    rec["error"] = "commit does not include the event"
                elif k in shown_by_k and shown_by_k[k][2] is not None:
                    rec["verified_t"] = shown_by_k[k][0]
                    rec["display_t"] = shown_by_k[k][2]
                    rec["latency"] = shown_by_k[k][2] - t
                else:
                    rec["unresolved"] = "frame not displayed" if k in shown_by_k else "frame not seen yet"
            else:
                rec["unresolved"] = "not committed (after the last commit)"
            out.append(rec)
        return out, mism

    def summarize(self):
        a = self.a
        events, tsv_mismatch = self.account()
        lat = [e["latency"] for e in events if "latency" in e and e.get("included", True)]
        bad = [e for e in events if "error" in e]
        unres = [e for e in events if "unresolved" in e]
        shown = [s for s in self.shown if s[3] is not None]
        by_name = {}
        for e in events:
            d = by_name.setdefault(e["name"], {"down": 0, "up": 0, "latency": []})
            d["down" if e["down"] else "up"] += 1
            if "latency" in e:
                d["latency"].append(e["latency"])
        t_end = time.time()
        lags = [s[3] - s[1] for s in shown]
        fps = {}
        if len(shown) >= 2:
            t0, t1 = shown[0][3], shown[-1][3]
            fps["first_to_last"] = (len(shown) - 1) / (t1 - t0) if t1 > t0 else None
            fps["to_end"] = (len(shown) - 1) / (t_end - t0) if t_end > t0 else None
            cut = t0 + 1.0
            after = [s for s in shown if s[3] >= cut]
            fps["n_after_1s"] = len(after)
            fps["after_1s"] = ((len(after) - 1) / (after[-1][3] - after[0][3])) if len(after) >= 2 and after[-1][3] > after[0][3] else None
        else:
            fps = {"first_to_last": None, "to_end": None, "after_1s": None, "n_after_1s": 0}
        # sustained play: the same statistics over the displayed frames' times that the driver
        # reports over its verified frames (sustained.py), so a reader reconciles the two
        sust = frame_series([s[3] for s in shown])
        driver = lp.read_json_if_present(self.d, lp.SUMMARY)
        dv = None
        if isinstance(driver, dict) and isinstance(driver.get("measured"), dict) and "sustained" in driver["measured"]:
            dv = driver["measured"]["sustained"]
        recon = None
        if dv is not None and dv.get("fps_whole_session") is not None and sust["fps_whole_session"] is not None:
            recon = {"verified_fps_whole_session": dv["fps_whole_session"], "displayed_fps_whole_session": sust["fps_whole_session"],
                     "displayed_minus_verified_fps": sust["fps_whole_session"] - dv["fps_whole_session"],
                     "note": "displayed fps can only be lower than verified fps; the difference is the front-end's cost (display_lag_ms)"}
        late = sum(1 for x in lags if x > LATE_S)
        skipped = getattr(self, "skipped_at_join", 0) + self.raw_errors
        rss_end = rss_kb()
        res = lp.read_resource_log(os.path.join(self.d, "front_resource.tsv"))
        s = {
            "what": "live front-end: keys.json -> display latency and verified fps, on the front-end's own clock",
            "dir": self.d, "key_source": getattr(self, "key_source", None), "display": getattr(self.display, "name", None),
            "info": self.info, "t_start": self.t_start, "t_info": self.t_info, "t_end": t_end,
            "session_s": (t_end - self.t_info) if self.t_info else None,
            "frames": {"rows": len(self.shown), "displayed": len(shown), "skipped": skipped,
                       "skipped_at_join": getattr(self, "skipped_at_join", 0),
                       "raw_errors": self.raw_errors, "order_errors": self.order_errors, "repeats": self.repeats,
                       "shown_late": late, "late_threshold_ms": LATE_S * 1e3,
                       "first_k": shown[0][0] if shown else None, "last_k": self.last_k,
                       "event_t_tsv_vs_events_mismatch": tsv_mismatch,
                       "frame_row_of_batch_offset": getattr(self, "batch_offset", 0)},
            "early": {"accepted_later": len(self.confirm_s), "differing": self.differ, "never_accepted": len(self.open),
                      "shown_to_accepted_ms": lp.stats_ms(self.confirm_s)} if self.early else None,
            "fps": fps,
            "sustained": sust,
            "reconciliation_with_driver": recon,
            "display_lag_ms": lp.stats_ms(lags),
            "display_show_ms": lp.stats_ms([x / 1e3 for x in self.show_ms]),      # the blit / flip / file write
            "loop_ms": dict(lp.stats_ms([x / 1e3 for x in self.loop_ms]), max_all=self.loop_max,  # one main-loop iteration (ring of the last 20,000)
                            note="p50 / p95 over the last 20,000 iterations; max_all over the whole session"),
            "bot_decide_ms": lp.stats_ms([x / 1e3 for x in self.reactive.decide_ms]) if self.reactive else None,
            "keys": {"events": len(events), "writes": len(self.keys.writes), "repeats_ignored": self.keys.repeats_ignored,
                     "not_sent_unknown_to_driver": self.keys.not_sent,
                     "write_us": lp.stats_us([w[3] - w[0] for w in self.keys.writes]),  # event time -> keys.json in place
                     "by_name": {n: {"down": d["down"], "up": d["up"], "latency_ms": lp.stats_ms(d["latency"])} for n, d in by_name.items()}},
            "latency_ms": dict(lp.stats_ms(lat), errors=len(bad), unresolved=len(unres),
                               unresolved_reasons={r: sum(1 for e in unres if e["unresolved"] == r) for r in sorted({e["unresolved"] for e in unres})}),
            "events": events,
            "resource": {"rss_start_kb": getattr(self, "rss_start", None), "rss_end_kb": rss_end.get("VmRSS"), "rss_peak_kb": rss_end.get("VmHWM"),
                         "rss_loop_end_kb": getattr(self, "rss_loop_end", None),  # before this accounting; rss_end_kb is after it
                         "rss_series_kb": lp.drift([(t, r) for t, r, _, _ in res]),      # front_resource.tsv, one sample a second
                         "ramdisk_used_series_kb": lp.drift([(t, u) for t, _, u, _ in res]),
                         "loadavg_start": getattr(self, "loadavg_start", None), "loadavg_end": loadavg()},
            "stop_reason": self.stop_reason,
            "driver_summary": driver,
        }
        lp.write_json_atomic(self.d, lp.SUMMARY_FRONT, s)
        return s


def frame_batch_offset(commits, rows):
    """(offset, votes): the frames.tsv row that carries the event_t of batch k is row k + offset.
    Votes come from every commit with events (event_t > 0) whose event_t is found on a row."""
    by_et = {}
    for (k, vt, et) in rows:
        if et > 0:
            by_et.setdefault(round(et, 6), k)
    votes = collections.Counter()
    for c in commits:
        et = float(c.get("event_t") or 0.0)
        if et > 0 and round(et, 6) in by_et:
            votes[by_et[round(et, 6)] - int(c["k"])] += 1
    return (votes.most_common(1)[0][0] if votes else 0), dict(votes)


LATE_S = 0.250  # a frame shown later than this after its verification is counted as shown late


def rss_kb():
    out = {}
    try:
        with open("/proc/self/status") as f:
            for ln in f:
                if ln.startswith(("VmRSS", "VmHWM")):
                    out[ln.split(":")[0]] = int(ln.split()[1])
    except OSError:
        pass
    return out


def loadavg():
    try:
        return open("/proc/loadavg").read().split()[:3]
    except OSError:
        return None


def human(s):
    """The printed summary (stderr; the JSON line goes to stdout)."""
    f = lambda x, n=2: ("%" + ".%df" % n) % x if isinstance(x, (int, float)) else "-"
    fr, la, ke, st = s["frames"], s["latency_ms"], s["keys"], s.get("sustained", {})
    w = st.get("windows_30s", {})
    L = [f"live front-end: key source {s['key_source']}, display {s['display']}, session {f(s.get('session_s'), 1)} s, stop: {s['stop_reason']}"]
    L.append(f"  frames: {fr['displayed']} displayed of {fr['rows']} verified rows; skipped {fr['skipped']} (at join {fr['skipped_at_join']}, raw errors {fr['raw_errors']}); "
             f"shown late (> {fr['late_threshold_ms']:.0f} ms after verification) {fr['shown_late']}; out of order {fr['order_errors']}")
    if st:
        L.append(human_sustained(st, "  "))
    r = s.get("reconciliation_with_driver")
    if r:
        L.append(f"  vs the driver: verified {f(r['verified_fps_whole_session'], 3)} fps, displayed {f(r['displayed_fps_whole_session'], 3)} fps, "
                 f"difference {f(r['displayed_minus_verified_fps'], 3)} fps = the front-end's cost")
    dl, sh = s["display_lag_ms"], s["display_show_ms"]
    L.append(f"  front-end cost: frame file -> on screen p50 {f(dl['p50'])} / p95 {f(dl['p95'])} / max {f(dl['max'])} ms (show itself p50 {f(sh['p50'])} ms); "
             f"key event -> keys.json in place p50 {f(ke['write_us']['p50'], 0)} / max {f(ke['write_us']['max'], 0)} us; "
             f"main-loop iteration p50 {f(s['loop_ms']['p50'], 3)} / max {f(s['loop_ms'].get('max_all') or s['loop_ms']['max'])} ms")
    names = ", ".join(f"{n} {d['down']}/{d['up']}" for n, d in sorted(ke["by_name"].items()))
    L.append(f"  input: {ke['events']} key events (down/up per key: {names}); latency (event -> first frame after its commit shown) "
             f"p50 {f(la['p50'])} / p95 {f(la['p95'])} / max {f(la['max'])} ms over {la['n']} resolved; unresolved {la['unresolved']}, errors {la['errors']}")
    for n, d in sorted(ke["by_name"].items()):
        if d["latency_ms"]["n"]:
            L.append(f"    {n:7s} latency p50 {f(d['latency_ms']['p50'], 1)} / p95 {f(d['latency_ms']['p95'], 1)} / max {f(d['latency_ms']['max'], 1)} ms (n {d['latency_ms']['n']})")
    rs = s.get("resource", {})
    dr = rs.get("rss_series_kb") or {}
    L.append(f"  front-end RSS: {f((rs.get('rss_start_kb') or 0) / 1024, 0)} MB at start, {f((rs.get('rss_loop_end_kb') or 0) / 1024, 1)} MB when the loop ended, {f((rs.get('rss_end_kb') or 0) / 1024, 0)} MB after this accounting, peak {f((rs.get('rss_peak_kb') or 0) / 1024, 0)} MB; "
             f"sampled once a second: {f((dr.get('after_settle') or 0) / 1024, 1)} MB at {dr.get('settle_s')} s -> {f((dr.get('end') or 0) / 1024, 1)} MB, slope {f(dr.get('slope_per_min'), 1)} kB/min; "
             f"load average {rs.get('loadavg_start')} -> {rs.get('loadavg_end')}")
    return "\n".join(L)


def resummarize(d):
    """Rebuild summary_front.json from the journals of DIR (front_frames.tsv, front_keys.jsonl,
    front_meta.json) after a hard death (an X server loss ends the process from Xlib).  What is
    not journalled (loop / show times, the display's own costs) is left empty."""
    meta = lp.read_json_if_present(d, "front_meta.json") or {}
    fe = FrontEnd(type("A", (), {"dir": d})())
    fe.key_source = meta.get("key_source")
    fe.info = meta.get("info")
    fe.t_start = meta.get("t_start")
    fe.t_info = meta.get("t_info")
    fe.rss_start = None
    fe.display = type("D", (), {"name": meta.get("display")})()
    fe.shown = ShownLog()
    for ln in open(os.path.join(d, "front_frames.tsv")):
        k, vt, et, dt = ln.rstrip("\n").split("\t")
        fe.shown.append((int(k), float(vt), float(et), None if dt == "None" else float(dt)))
    fe.keys.events, fe.keys.writes = event_log(), write_log()
    for o in lp.read_jsonl(os.path.join(d, "front_keys.jsonl")):
        if o.get("seq") is None:
            fe.keys.events.append((o["t"], None, o["name"], o["down"]))
            fe.keys.repeats_ignored += 1
        else:
            fe.keys.writes.append((o["t"], o["seq"], o["keys"], o["t_in_place"]))
            fe.keys.seq = max(fe.keys.seq, o["seq"])
            if o.get("name") is not None:
                fe.keys.events.append((o["t"], o["seq"], o["name"], o["down"]))
    fe.last_k = -1
    for (k, vt, et, dt) in fe.shown:
        fe.order_errors += 1 if k <= fe.last_k else 0
        fe.raw_errors += 1 if dt is None else 0
        fe.last_k = max(fe.last_k, k)
    fe.skipped_at_join = 0  # not journalled: frames skipped at the join are unknown after a reconstruction
    fe.stop_reason = "reconstructed from the journals (--resummarize)"
    s = fe.summarize()
    s["reconstructed_from_journal"] = True
    s["skipped_at_join_unknown"] = True
    lp.write_json_atomic(d, lp.SUMMARY_FRONT, s)
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="/dev/shm/llmvm_live/default")
    ap.add_argument("--bot", default=None, help="busy | slow | poisson:MEAN_MS:SEED | reactive[:SEED]  (default busy)")
    ap.add_argument("--keyboard", action="store_true", help="a human: X11 window (with --display window) or raw terminal")
    ap.add_argument("--all-keys", action="store_true", help='also send the names the GPU driver\'s key map lacks ("0")')
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--display", default="none", help="window[:SCALE] | none | ppm:OUTDIR")
    ap.add_argument("--scale", type=int, default=3, help="window scale 2..4 (default 3)")
    ap.add_argument("--term-hold", type=float, default=250.0, help="terminal keyboard: ms a key stays held after its last press")
    ap.add_argument("--seconds", type=float, default=0.0, help="stop this long after info.json appeared")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--wait-s", type=float, default=60.0, help="give up if info.json does not appear")
    ap.add_argument("--poll-s", type=float, default=0.0005, help="main loop sleep (s)")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--early", action="store_true", help="show the drafter's frames before the network has checked them (each is compared with the accepted one)")
    ap.add_argument("--resummarize", action="store_true", help="rebuild summary_front.json from the journals of DIR and exit")
    a = ap.parse_args()
    if a.resummarize:
        s = resummarize(a.dir)
        print(human(s), file=sys.stderr, flush=True)
        print(json.dumps(s), flush=True)
        return 0
    if a.keyboard and a.bot:
        raise SystemExit("--keyboard and --bot are exclusive")
    fe = FrontEnd(a)
    tm = os.environ.get("LIVE_TRACEMALLOC")  # debugging: Python-level allocation growth from S seconds in to the loop's end
    if tm:
        import threading
        import tracemalloc
        tracemalloc.start(8)
        snap = []
        threading.Timer(float(tm), lambda: snap.append(tracemalloc.take_snapshot())).start()
    rc = fe.run()
    if tm and snap:
        cur, peak = tracemalloc.get_traced_memory()
        top = tracemalloc.take_snapshot().compare_to(snap[0], "lineno")
        print(f"tracemalloc: traced {cur // 1024} kB now; growth since {tm} s by line:", file=sys.stderr)
        for st in top[:12]:
            print(f"  {st}", file=sys.stderr)
    s = fe.summarize()
    print(human(s), file=sys.stderr, flush=True)
    print(json.dumps(s), flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
