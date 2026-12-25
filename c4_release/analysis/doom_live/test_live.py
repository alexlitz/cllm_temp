#!/usr/bin/env python3
"""Tests of the live front-end (live_front.py), the mock driver and the directory protocol.

    ~/.pyenv/versions/3.12.6/bin/python3 -m pytest -q -s test_live.py     # or: python3 test_live.py [name ...]
    LIVE_SKIP_X11=1 ...                                                     # skip the Xvfb window test

*[draft -- AI-written, pending review]*

  * the latency accounting on synthetic logs (exact, by construction);
  * a keys.json write is never seen half-written: a writer alternating two contents as fast as it
    can against a reader, and the front-end itself (a Poisson player at an unbounded rate) against
    a reader;
  * for each key source (busy, slow, reactive, the terminal keyboard over a pty) the front-end
    recovers the mock's recorded latency of every event to within a few milliseconds (the
    difference is the display lag), the frames are shown in order and none is skipped, and the
    mock's own numbers match its closed form;
  * the mock model in other regimes (lead 0, lead inf with a 3-frame window, a pipeline that
    cannot keep up);
  * --display ppm; the X11 window on a private Xvfb with keys injected by xdotool.
"""
import json
import os
import pty
import shutil
import signal
import subprocess
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import liveproto as lp  # noqa: E402
from keymap import NAME_TO_CODE, batch_bytes  # noqa: E402

PY = sys.executable
ROOT = "/dev/shm/llmvm_live_test"
FRAMES = 90  # 3 s at 30 fps
XVFB_DISPLAY = ":99"
P = 1 / 30


def fresh(name):
    d = os.path.join(ROOT, name)
    shutil.rmtree(d, ignore_errors=True)
    for ext in (".front.out", ".front.err", ".mock.out"):
        try:
            os.remove(d + ext)
        except FileNotFoundError:
            pass
    os.makedirs(d, exist_ok=True)
    return d


def last_json(path):
    lines = [ln for ln in open(path).read().split("\n") if ln.strip()]
    return json.loads(lines[-1])


def start_pair(d, bot=None, mock_args=(), front_args=(), stdin=None, env=None):
    """Start the front-end and the mock as two processes (the front-end first, as a user would:
    with a window it gets a head start so its start-up skips no frames).  Returns (front proc,
    mock proc)."""
    mock_cmd = [PY, os.path.join(HERE, "mock_driver.py"), "--dir", d, "--frames", str(FRAMES)] + list(mock_args)
    front_cmd = [PY, os.path.join(HERE, "live_front.py"), "--dir", d] + (["--bot", bot] if bot else []) + list(front_args)
    e = dict(os.environ)
    e.update(env or {})
    fp = subprocess.Popen(front_cmd, stdout=open(d + ".front.out", "w"), stderr=open(d + ".front.err", "w"), stdin=stdin, env=e)
    lead = 2.5 if any(x.startswith("window") for x in front_args) else 0.15
    time.sleep(lead)
    mp = subprocess.Popen(mock_cmd, stdout=open(d + ".mock.out", "w"), stderr=subprocess.STDOUT, env=e)
    return fp, mp


def finish_pair(d, fp, mp, front_timeout=60):
    rc = fp.wait(timeout=front_timeout)
    mp.wait(timeout=30)
    assert rc == 0, open(d + ".front.err").read()[-3000:]
    assert mp.returncode == 0, open(d + ".mock.out").read()[-3000:]
    return last_json(d + ".front.out"), json.load(open(d + ".mock.out"))


def run_pair(d, **kw):
    fp, mp = start_pair(d, **kw)
    return finish_pair(d, fp, mp)


# ------------------------------------------------------------------ accounting
def test_accounting_unit():
    """Synthetic logs: two events in one batch, empty batches between, a frame not shown, an event
    after the last commit, and a commit that could not include its event."""
    import live_front
    fe = live_front.FrontEnd(type("A", (), {"dir": fresh("unit")})())
    b = 1000.0
    fe.keys.events = [(b + 0.010, 1, "up", True), (b + 0.012, 2, "ctrl", True), (b + 0.050, 3, "up", False),
                      (b + 0.070, 4, "left", True), (b + 0.080, 5, "ctrl", False), (b + 0.200, 6, "ctrl", True),
                      (b + 0.205, 7, "right", True), (b + 0.300, 8, "shift", True), (b + 0.350, None, "shift", True)]
    fe.shown = [(0, b + 0.100, 0.0, b + 0.101), (1, b + 0.130, b + 0.012, b + 0.132),
                (2, b + 0.160, 0.0, b + 0.161), (3, b + 0.190, b + 0.050, b + 0.192),
                (4, b + 0.220, b + 0.070, None),                                   # frame 4 not displayed
                (5, b + 0.250, b + 0.080, b + 0.253), (6, b + 0.280, b + 0.205, b + 0.281)]
    commits = [(0, b + 0.000, 0.0, []), (1, b + 0.100, b + 0.012, ["ctrl", "up"]), (2, b + 0.130, 0.0, ["ctrl", "up"]),
               (3, b + 0.160, b + 0.050, ["ctrl"]), (4, b + 0.190, b + 0.070, ["ctrl", "left"]),
               (5, b + 0.220, b + 0.080, ["left"]), (6, b + 0.190, b + 0.205, ["left", "right"])]  # commit 6 lies: t < event_t
    with open(os.path.join(fe.d, lp.EVENTS), "w") as f:
        for k, t, et, keys in commits:
            f.write(json.dumps({"event": "key_commit", "k": k, "t": t, "event_t": et, "keys": keys}) + "\n")
    ev, mism = fe.account()
    assert mism == 0
    nan = None
    r = [(e["seq"], e["k"], round(e["latency"] * 1e3, 1) if "latency" in e else nan, e.get("error"), e.get("unresolved")) for e in ev]
    assert r[0] == (1, 1, 122.0, None, None), r        # batch 1 holds events 1 and 2; frame 1 shown at 132 ms
    assert r[1] == (2, 1, 120.0, None, None), r
    assert r[2] == (3, 3, 142.0, None, None), r        # batch 3; frame 3 shown at 192 ms
    assert r[3] == (4, 4, nan, None, "frame not displayed"), r
    assert r[4] == (5, 5, 173.0, None, None), r        # batch 5; frame 5 shown at 253 ms
    assert r[5] == (6, 6, nan, "commit does not include the event", None), r   # commit 6 at 190 ms precedes its events
    assert r[6] == (7, 6, nan, "commit does not include the event", None), r
    assert r[7] == (8, None, nan, None, "not committed (after the last commit)"), r
    assert len(r) == 8, r                             # the repeat (seq None) is not an event
    shutil.rmtree(fe.d, ignore_errors=True)


# ------------------------------------------------------------------ atomicity
def _reader(d, stop, seconds, out):
    n, bad = 0, []
    t_end = time.time() + seconds
    while time.time() < t_end and not stop.is_set():
        o = lp.read_keys(d)
        if o is None:
            continue
        n += 1
        try:
            ok = (isinstance(o["seq"], int) and isinstance(o["t"], float) and isinstance(o["keys"], list)
                  and all(k in NAME_TO_CODE for k in o["keys"]) and o["keys"] == sorted(o["keys"]))
            if "pattern" in out:  # even seq = no keys, odd seq = {ctrl, up}
                ok = ok and (o["seq"] % 2 == 0) == (o["keys"] == []) and (o["seq"] % 2 == 1) == (o["keys"] == ["ctrl", "up"])
            if not ok:
                bad.append(o)
        except Exception as ex:  # noqa: BLE001
            bad.append(repr(ex))
    out["reads"] = n
    out["bad"] = bad[:5]


def test_keys_never_half_written_pattern_writer():
    """A writer alternating two contents as fast as it can (no sleep) against a reader."""
    d = fresh("atomic_pattern")
    out = {"pattern": True}
    stop = threading.Event()
    w = subprocess.Popen([PY, "-c", """
import os, sys, time
sys.path.insert(0, %r); import liveproto as lp
d = %r
seq = 0
while True:
    seq += 1
    lp.write_keys(d, time.time(), seq, [] if seq %% 2 == 0 else ['up', 'ctrl'])
""" % (HERE, d)])
    th = threading.Thread(target=_reader, args=(d, stop, 2.0, out))
    th.start()
    th.join()
    w.send_signal(signal.SIGTERM)
    w.wait()
    stop.set()
    assert out["reads"] > 1000, out
    assert not out["bad"], out["bad"]
    last = lp.read_keys(d)["seq"]
    print(f"  pattern writer: {last} writes, {out['reads']} reads in 2 s, 0 inconsistent")
    shutil.rmtree(d, ignore_errors=True)


def test_keys_never_half_written_front_end_writer():
    """The front-end itself as the writer: a Poisson player at an unbounded rate, against a reader,
    while the mock shows frames."""
    d = fresh("atomic_front")
    out = {}
    stop = threading.Event()
    fp, mp = start_pair(d, bot="poisson:0.000001:3")
    th = threading.Thread(target=_reader, args=(d, stop, 2.5, out))
    th.start()
    f, m = finish_pair(d, fp, mp)
    stop.set()
    th.join()
    assert not out["bad"], out["bad"]
    assert f["keys"]["writes"] > 2000, f["keys"]
    assert f["frames"]["displayed"] == FRAMES, f["frames"]
    print(f"  front-end writer: {f['keys']['writes']} writes ({out['reads']} reads) in {f['session_s']:.1f} s, 0 inconsistent; "
          f"{f['frames']['displayed']} frames shown, {f['fps']['first_to_last']:.2f} fps")
    shutil.rmtree(d, ignore_errors=True)


# ------------------------------------------------------------------ the mock's known latencies, per key source
class approx:
    def __init__(self, a, rel):
        self.a, self.rel = a, rel

    def __eq__(self, b):
        return abs(self.a - b) <= self.rel * max(abs(self.a), abs(b))


def check_pair(d, f, m, tol_ms=5.0):
    """The front-end recovers the mock's recorded latency of every common event (to within the
    display lag); frames in order, none skipped; the mock's record against its closed form."""
    mock_ev = {e["seq"]: e for e in lp.read_jsonl(os.path.join(d, "mock_events.jsonl"))}
    common = [e for e in f["events"] if e["seq"] in mock_ev and "latency" in e]
    assert common, "no common events"
    p = max(1 / m["fps_requested"], m["latency_ms"] / 1e3 / m["depth"])
    diff = []
    for e in common:
        me = mock_ev[e["seq"]]
        assert e["k"] == me["k"], (e, me)
        assert abs(e["verified_t"] - me["verified_t"]) < 2e-3
        assert e["display_t"] >= me["verified_t"]
        diff.append((e["latency"] - me["latency"]) * 1e3)
        assert m["depth"] * p - 2e-3 <= me["latency"] <= (m["depth"] + 1) * p + 2e-3, (me, p)
    # exact by construction: front latency = mock latency + that frame's display lag, to the
    # microsecond, whatever the load; the display lag itself is the front-end's cost (~1 ms on a
    # quiet box, more when other tenants load it: asserted as a sanity bound and reported)
    for e in common:
        me = mock_ev[e["seq"]]
        assert abs((e["latency"] - (e["display_t"] - e["verified_t"])) - me["latency"]) < 1e-5, (e, me)
    assert 0.0 <= min(diff), min(diff)
    lag_p50 = lp.pct(diff, 0.5)
    assert lag_p50 <= 15.0 and max(diff) <= 100.0, (lag_p50, max(diff))
    fl = lp.stats_ms([e["latency"] for e in common])
    ml = lp.stats_ms([mock_ev[e["seq"]]["latency"] for e in common])
    for q in ("p50", "p95", "max"):
        assert abs(fl[q] - ml[q]) <= tol_ms + lag_p50 + 2.0, (q, fl, ml, lag_p50)
    fr = f["frames"]
    assert fr["displayed"] == FRAMES and fr["order_errors"] == 0 and fr["raw_errors"] == 0 and fr["skipped_at_join"] == 0, fr
    assert f["latency_ms"]["errors"] == 0 and fr["event_t_tsv_vs_events_mismatch"] == 0
    assert f["fps"]["first_to_last"] == approx(m["measured"]["fps"], 2e-3)
    # the Poisson players change one key per write: the mock's watcher sees every snapshot.  The
    # reactive bot changes several keys within one decision, ~50 us apart: a polling watcher
    # sees the net change and may miss intermediate snapshots (inherent to a snapshot protocol)
    if f["key_source"] in ("busy", "slow"):
        assert m["measured"]["snapshots_missed_by_watcher"] == 0
    else:
        print(f"  (mock watcher missed {m['measured']['snapshots_missed_by_watcher']} snapshots of multi-key decisions; front-end events {len(f['events'])}, common {len(common)})")
    # every resolved event of the front-end lies in the closed-form window too (display lag included)
    for e in f["events"]:
        if "latency" in e:
            assert m["depth"] * p - 3e-3 <= e["latency"] <= (m["depth"] + 1) * p + 0.003 + tol_ms / 1e3, e
    return fl, ml, len(common)


def report(f, fl, ml, n):
    lag, wu = f["display_lag_ms"], f["keys"]["write_us"]
    print(f"  {f['key_source']:22s} events {n:3d}  latency ms: front p50 {fl['p50']:6.2f} p95 {fl['p95']:6.2f} max {fl['max']:6.2f} | "
          f"mock p50 {ml['p50']:6.2f} p95 {ml['p95']:6.2f} max {ml['max']:6.2f} | fps {f['fps']['first_to_last']:.3f} (after 1 s {f['fps']['after_1s']:.3f}) | "
          f"display lag p50 {lag['p50']:.2f} max {lag['max']:.2f} ms | keys.json write p50 {wu['p50']:.0f} max {wu['max']:.0f} us | "
          f"loop p50 {f['loop_ms']['p50']:.3f} max {f['loop_ms']['max']:.2f} ms | unresolved {f['latency_ms']['unresolved']}")


def test_latency_busy():
    d = fresh("src_busy")
    f, m = run_pair(d, bot="busy")
    report(f, *check_pair(d, f, m))


def test_latency_slow():
    d = fresh("src_slow")
    f, m = run_pair(d, bot="slow")
    report(f, *check_pair(d, f, m))


def test_latency_reactive():
    d = fresh("src_reactive")
    f, m = run_pair(d, bot="reactive:5")
    report(f, *check_pair(d, f, m))


def test_latency_terminal_keyboard_over_pty():
    """The terminal keyboard as the key source over a pty: arrows, f (ctrl / fire), r (shift),
    u (alt), space, digits, letters, , .; every event's latency against the mock; the hold
    expiry; ctrl-d quits."""
    d = fresh("src_term")
    master, slave = pty.openpty()
    fp, mp = start_pair(d, front_args=["--keyboard", "--term-hold", "150"], stdin=slave,
                        mock_args=["--frames", str(FRAMES + 45)])
    os.close(slave)

    def typer():
        try:
            time.sleep(0.6)  # after frame 0
            for s in [b"\x1b[A", b"\x1b[D", b"f", b"r", b"u", b" ", b"\t", b"y", b"1", b",", b".", b"\x1b", b"\r", b"\x1b[B", b"\x1b[C", b"5"]:
                os.write(master, s)
                time.sleep(0.14)
            time.sleep(0.5)   # every hold (150 ms) expires
            os.write(master, b"\x04")  # ctrl-d
        except OSError:
            pass

    th = threading.Thread(target=typer, daemon=True)
    th.start()
    f, m = finish_pair(d, fp, mp)
    os.close(master)
    ev = f["events"]
    names = [(e["name"], e["down"]) for e in ev]
    for want in [("up", True), ("left", True), ("ctrl", True), ("shift", True), ("alt", True), ("space", True), ("tab", True),
                 ("y", True), ("1", True), ("comma", True), ("period", True), ("esc", True), ("enter", True), ("down", True),
                 ("right", True), ("5", True)]:
        assert want in names, (want, names)
    for n in ("up", "ctrl", "shift", "alt", "esc"):
        assert (n, False) in names, n  # released by the hold expiry
    assert f["stop_reason"] == "ctrl-d", f["stop_reason"]
    assert f["frames"]["displayed"] >= FRAMES - 5 and f["frames"]["order_errors"] == 0, f["frames"]
    assert f["latency_ms"]["n"] >= 16 and f["latency_ms"]["errors"] == 0, f["latency_ms"]
    p = max(1 / m["fps_requested"], m["latency_ms"] / 1e3 / m["depth"])
    for e in ev:
        if "latency" in e:
            assert m["depth"] * p - 3e-3 <= e["latency"] <= (m["depth"] + 1) * p + 8e-3, e
    print(f"  terminal keyboard over pty: {len(ev)} events ({f['latency_ms']['n']} resolved), latency p50 {f['latency_ms']['p50']:.1f} "
          f"p95 {f['latency_ms']['p95']:.1f} max {f['latency_ms']['max']:.1f} ms; stop: {f['stop_reason']}; termios restored by the front-end")


# ------------------------------------------------------------------ the mock model in other regimes
def test_mock_regimes():
    """The mock's own numbers against its closed form: lead 0 (depth 1), lead inf with a 3-frame
    window (depth 3), a pipeline that cannot keep up (60 fps asked, L 60 ms, lead 1 -> 33 fps),
    lead 2 with a 4-frame window (depth 3) at 20 fps."""
    for fps, lat, lead, window, depth in [(30, 60, "0", 2, 1), (30, 60, "inf", 3, 3), (60, 60, "1", 2, 2), (20, 40, "2", 4, 3)]:
        d = fresh(f"regime_{fps}_{lat}_{lead}_{window}")
        mp = subprocess.Popen([PY, os.path.join(HERE, "mock_driver.py"), "--dir", d, "--frames", str(FRAMES),
                               "--fps", str(fps), "--latency-ms", str(lat), "--lead", lead, "--window", str(window)],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        out, _ = mp.communicate(timeout=60)
        assert mp.returncode == 0, out.decode()[-2000:]
        m = json.loads(out.decode().strip().split("\n")[-1])
        assert m["depth"] == depth, m
        p = max(1 / fps, lat / 1e3 / depth)
        meas = m["measured"]
        assert abs(meas["fps"] - 1 / p) <= 0.02 * (1 / p), (meas["fps"], 1 / p)
        assert abs(meas["commit_to_verified_ms"]["p50"] - depth * p * 1e3) <= 2.0, meas
        print(f"  fps {fps} L {lat} lead {lead} window {window}: depth {depth}, cadence {meas['cadence_ms']['p50']:.2f} ms (closed form {p * 1e3:.2f}), "
              f"commit->verified {meas['commit_to_verified_ms']['p50']:.2f} ms (closed form {depth * p * 1e3:.2f})")
        shutil.rmtree(d, ignore_errors=True)


# ------------------------------------------------------------------ displays
def test_display_ppm():
    d = fresh("ppm")
    outdir = os.path.join(ROOT, "ppm_out")
    f, m = run_pair(d, bot="busy", front_args=["--display", "ppm:" + outdir])
    report(f, *check_pair(d, f, m))
    files = sorted(os.listdir(outdir), key=lambda s: int(s[1:-4]))
    assert len(files) == FRAMES, len(files)
    hdr = b"P6\n320 200\n255\n"
    raw = open(os.path.join(outdir, "f7.ppm"), "rb").read()
    assert raw.startswith(hdr) and len(raw) == len(hdr) + 320 * 200 * 3
    a = np.frombuffer(raw[len(hdr):], np.uint8).reshape(200, 320, 3)
    assert a.std() > 10
    print(f"  ppm: {len(files)} files, show p50 {f['display_show_ms']['p50']:.2f} max {f['display_show_ms']['max']:.2f} ms")
    shutil.rmtree(outdir, ignore_errors=True)


def test_display_window_xvfb_keyboard_xdotool():
    """The X11 window on a private Xvfb (:99) with the keyboard, keys injected by xdotool: the
    page's keys (arrows, Ctrl, Shift, Alt, Space, letters, digits, Esc, Enter, Tab, WASD aliases)
    land in keys.json; the time from an injected key press to keys.json showing it is measured;
    frames are shown in order and the display lag is measured."""
    if shutil.which("xdotool") is None or shutil.which("Xvfb") is None or os.environ.get("LIVE_SKIP_X11"):
        print("  window test skipped (no xdotool / Xvfb, or LIVE_SKIP_X11)")
        return
    display = next((f":{n}" for n in range(99, 89, -1) if not os.path.exists(f"/tmp/.X11-unix/X{n}")), None)
    assert display, "no free X display number 90..99"
    xv = subprocess.Popen(["Xvfb", display, "-screen", "0", "1280x1024x24", "-nolisten", "tcp"],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(0.8)
        env = dict(os.environ, DISPLAY=display)
        d = fresh("window")
        fp, mp = start_pair(d, front_args=["--keyboard", "--display", "window:2"],
                            mock_args=["--frames", str(FRAMES + 210)], env=env)  # 10 s: the typing needs ~7 s

        def xd(*args, check=True, timeout=8.0):
            r = subprocess.run(["xdotool"] + list(args), env=env, capture_output=True, timeout=timeout)
            if check:
                assert r.returncode == 0, r.stderr
            return r

        # the window: xwininfo lists it with its name (xdotool's own search is unreliable without
        # a window manager: --onlyvisible misses it and --sync waits forever)
        win = None
        for _ in range(120):
            r = subprocess.run(["xwininfo", "-root", "-tree"], env=env, capture_output=True, timeout=8)
            for ln in r.stdout.decode(errors="replace").split("\n"):
                if "llmvm live" in ln:
                    win = ln.strip().split(" ")[0]
                    break
            if win:
                break
            time.sleep(0.1)
        assert win, "no 'llmvm live' window appeared on the Xvfb display"
        info = subprocess.run(["xwininfo", "-id", win], env=env, capture_output=True, timeout=8).stdout.decode()
        xd("windowfocus", win)
        time.sleep(0.4)

        # the key-press -> keys.json path, measured: xdotool keydown returns after the XTest
        # request; we poll keys.json until it shows the key
        lags = []
        for i in range(6):
            name, key = [("up", "Up"), ("ctrl", "Control_L"), ("shift", "Shift_L"), ("right", "Right"), ("alt", "Alt_L"), ("space", "space")][i]
            t0 = time.time()
            xd("keydown", key)
            t1 = time.time()
            while True:
                o = lp.read_keys(d)
                if o is not None and name in o["keys"]:
                    t2 = time.time()
                    break
                assert time.time() - t1 < 1.0, (name, lp.read_keys(d))
            lags.append((name, (o["t"] - t1) * 1e3, (t2 - t1) * 1e3))
            time.sleep(0.05)
            xd("keyup", key)
            time.sleep(0.1)
        seqs = [("keydown", "Up"), ("keydown", "Control_L"), ("keyup", "Control_L"), ("keyup", "Up"), ("keydown", "w"),
                ("keydown", "Shift_L"), ("keyup", "w"), ("keyup", "Shift_L"), ("keydown", "space"), ("keyup", "space"),
                ("keydown", "Alt_L"), ("keydown", "Right"), ("keyup", "Right"), ("keyup", "Alt_L"),
                ("type", "--delay", "60", "y1n"), ("key", "--clearmodifiers", "Escape"), ("key", "--clearmodifiers", "Return"),
                ("key", "--clearmodifiers", "Tab"), ("keydown", "a"), ("keydown", "d"), ("keyup", "a"), ("keyup", "d"),
                ("keydown", "s"), ("keyup", "s"),
                ("type", "--delay", "60", ",.")]
        for s in seqs:
            time.sleep(0.1)
            xd(*s)
        f, m = finish_pair(d, fp, mp)
        names = [(e["name"], e["down"]) for e in f["events"]]
        for want in [("up", True), ("ctrl", True), ("shift", True), ("space", True), ("alt", True), ("right", True),
                     ("y", True), ("1", True), ("n", True), ("esc", True), ("enter", True), ("tab", True), ("left", True),
                     ("down", True), ("comma", True), ("period", True)]:
            assert want in names, (want, names)
        assert ("w", True) not in names and ("d", True) not in names and ("a", True) not in names  # WASD are the arrows
        assert f["frames"]["displayed"] >= 90 and f["frames"]["order_errors"] == 0 and f["frames"]["raw_errors"] == 0, f["frames"]
        assert f["frames"]["skipped"] == 0, f["frames"]
        assert f["stop_reason"].startswith("driver finished"), f["stop_reason"]
        lag, sh, lp_, wu = f["display_lag_ms"], f["display_show_ms"], f["loop_ms"], f["keys"]["write_us"]
        state = [ln.split(":")[1].strip() for ln in info.split("\n") if ln.strip().startswith("Map State")]
        print(f"  window ({state[0] if state else '?'}): {len(f['events'])} key events, {f['frames']['displayed']} frames shown in order, {f['fps']['first_to_last']:.2f} fps | "
              f"display lag p50 {lag['p50']:.2f} p95 {lag['p95']:.2f} max {lag['max']:.2f} ms (blit+flip p50 {sh['p50']:.2f} max {sh['max']:.2f}) | "
              f"loop p50 {lp_['p50']:.3f} max {lp_['max']:.2f} ms | keys.json write p50 {wu['p50']:.0f} us | "
              f"xdotool keydown -> front-end saw it: " + ", ".join(f"{n} {a:.2f}" for n, a, b in lags) + " ms")
    finally:
        xv.terminate()
        try:
            xv.wait(timeout=5)
        except subprocess.TimeoutExpired:
            xv.kill()


def test_resummarize_from_journal():
    """After a hard death (an X server loss ends the process from Xlib) the summary is rebuilt
    from the journals: the same frames, fps, display lag and latencies as the live one."""
    d = fresh("resummarize")
    f, m = run_pair(d, bot="busy", mock_args=["--frames", "60"])
    live = json.load(open(os.path.join(d, lp.SUMMARY_FRONT)))
    r = subprocess.run([PY, os.path.join(HERE, "live_front.py"), "--dir", d, "--resummarize"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr[-2000:]
    s = json.loads(r.stdout.strip().split("\n")[-1])
    assert s["reconstructed_from_journal"] and s["frames"]["displayed"] == live["frames"]["displayed"] == 60, s["frames"]
    for q in ("p50", "p95", "max"):
        assert abs(s["latency_ms"][q] - live["latency_ms"][q]) < 1e-6 and abs(s["display_lag_ms"][q] - live["display_lag_ms"][q]) < 1e-6, q
    assert abs(s["sustained"]["fps_whole_session"] - live["sustained"]["fps_whole_session"]) < 1e-9
    assert s["keys"]["write_us"]["p50"] == live["keys"]["write_us"]["p50"] and len(s["events"]) == len(live["events"])
    assert s["loop_ms"]["n"] == 0  # not journalled: the loop / show costs are lost
    print(f"  resummarize: {s['frames']['displayed']} frames, latency p50 {s['latency_ms']['p50']:.2f} ms == live, {len(s['events'])} events")


# ------------------------------------------------------------------ sustained play
def test_sustained_unit():
    """frame_series on a synthetic series: 30 fps for 65 s with three long gaps (at 10 s 120 ms,
    at 30 s 400 ms, at 50 s 1.5 s) and 20 fps from 40 s on."""
    from sustained import frame_series
    t, times = 0.0, []
    while t < 65.0:
        p = 1 / 20 if t >= 40 else 1 / 30
        for g_at, g in ((10.0, 0.120), (30.0, 0.400), (50.0, 1.5)):
            if t < g_at <= t + p:
                t += g
        t += p
        times.append(t)
    s = frame_series(times)
    gaps = [b - a for a, b in zip(times, times[1:])]
    assert s["frames"] == len(times)
    assert s["stalls"]["over_100ms"] == 3 and s["stalls"]["over_250ms"] == 2 and s["stalls"]["over_1s"] == 1
    assert abs(s["stalls"]["largest_ms"] - (1.5 + 1 / 20) * 1e3) < 1e-6
    assert abs(s["frame_time_ms"]["p50"] - 1000 / 30) < 1e-6 and abs(s["frame_time_ms"]["max"] - (1.5 + 1 / 20) * 1e3) < 1e-6
    k = s["frames_in_1pct"]
    worst = sorted(gaps, reverse=True)[:k]
    assert abs(s["fps_1pct_low"] - 1 / (sum(worst) / k)) < 1e-9
    assert len(s["per_second"]) >= 65 and abs(s["per_second"][0] - 30) <= 1, s["per_second"][:3]
    assert min(s["per_second"]) < 5 and s["per_second"].index(min(s["per_second"])) in (50, 51)  # the second of the 1.5 s gap
    w = s["windows_30s"]["series"]
    assert len(w) == 3 and 29.5 < w[0] < 30 and 21 < w[1] < 23 and abs(w[2] - 20) < 1.5, w  # 30 fps, then 20 fps from 40 s
    assert s["windows_30s"]["worst_index"] == 2 and s["windows_30s"]["first"] == w[0] and s["windows_30s"]["last"] == w[-1]
    assert abs(s["fps_whole_session"] - (len(times) - 1) / (times[-1] - times[0])) < 1e-9
    print(f"  series: {s['frames']} frames, {s['fps_whole_session']:.3f} fps, 1 % low {s['fps_1pct_low']:.2f} fps, stalls {s['stalls']['over_100ms']}/{s['stalls']['over_250ms']}/{s['stalls']['over_1s']}, "
          f"windows {[round(x, 2) for x in w]}")


def test_sustained_degraded_mock():
    """The mock degrades: the fps falls 20 %/min towards a floor of 12 and gaps of 120, 400 and
    1500 ms are injected at 3, 9 and 16 s.  The front-end's per-second series, frame-time
    percentiles, 1 % low and stall counts recover what the mock injected (its own record over
    the verified frames), to within the display lag."""
    d = fresh("degraded")
    fp, mp = start_pair(d, bot="busy", mock_args=["--duration-s", "22", "--fps-fall", "20", "--fps-floor", "12", "--gaps", "3:120,9:400,16:1500"])
    f, m = finish_pair(d, fp, mp)
    assert len(m["stalls_injected"]) == 3, m["stalls_injected"]
    fs, ms = f["sustained"], m["measured"]["sustained"]
    for st in (fs["stalls"], ms["stalls"]):
        assert (st["over_100ms"], st["over_250ms"], st["over_1s"]) == (3, 2, 1), st
    assert abs(fs["stalls"]["largest_ms"] - ms["stalls"]["largest_ms"]) <= 10, (fs["stalls"], ms["stalls"])
    for q in ("p50", "p95", "p99", "max"):
        assert abs(fs["frame_time_ms"][q] - ms["frame_time_ms"][q]) <= 10, (q, fs["frame_time_ms"], ms["frame_time_ms"])
    assert abs(fs["fps_1pct_low"] - ms["fps_1pct_low"]) / ms["fps_1pct_low"] <= 0.05, (fs["fps_1pct_low"], ms["fps_1pct_low"])
    assert len(fs["per_second"]) == len(ms["per_second"])
    dev = max(abs(a - b) for a, b in zip(fs["per_second"], ms["per_second"]))
    assert dev <= 1.5, (dev, fs["per_second"], ms["per_second"])
    assert abs(fs["windows_30s"]["worst"] - ms["windows_30s"]["worst"]) <= 0.5
    assert abs(fs["fps_whole_session"] - ms["fps_whole_session"]) <= 0.5
    # the falling rate is visible: the first 5 seconds run near 30 fps, the last 5 near 30*(1-0.2*20/60) = 28
    first5 = sum(fs["per_second"][:5]) / 5
    last5 = sum(fs["per_second"][-5:]) / 5
    assert abs(first5 - 30) <= 1.5 and last5 < first5 - 1.0, (first5, last5)
    assert f["frames"]["order_errors"] == 0 and f["frames"]["shown_late"] == 0 and f["frames"]["skipped"] == 0, f["frames"]
    assert f["latency_ms"]["errors"] == 0
    print(f"  degraded: {fs['frames']} frames, {fs['fps_whole_session']:.2f} fps (mock {ms['fps_whole_session']:.2f}); per-second dev <= {dev:.2f} fps; first 5 s {first5:.2f}, last 5 s {last5:.2f} fps; "
          f"frame time p50 {fs['frame_time_ms']['p50']:.2f} / p99 {fs['frame_time_ms']['p99']:.1f} / max {fs['frame_time_ms']['max']:.1f} ms (mock {ms['frame_time_ms']['p50']:.2f} / {ms['frame_time_ms']['p99']:.1f} / {ms['frame_time_ms']['max']:.1f}); "
          f"1 % low {fs['fps_1pct_low']:.2f} (mock {ms['fps_1pct_low']:.2f}); stalls {fs['stalls']['over_100ms']}/{fs['stalls']['over_250ms']}/{fs['stalls']['over_1s']}; "
          f"RSS {f['resource']['rss_start_kb'] // 1024} -> {f['resource']['rss_end_kb'] // 1024} MB, peak {f['resource']['rss_peak_kb'] // 1024} MB")


# ------------------------------------------------------------------ the real pipeline through the adapter (opt-in)
def test_doom_play_adapter_end_to_end():
    """The ported pipeline's doom_play through doom_play_adapter.py with the front-end's busy
    player (CPU only: 3 verifier threads + 1 expander).  Opt-in: LIVE_TEST_ADAPTER=1, and it
    needs the doom_play binary, the angle-patched image and its mirror (see the defaults of
    doom_play_adapter.py), and refvm (/tmp/refvm_target/release/c4draft) for the frame check."""
    if os.environ.get("LIVE_TEST_ADAPTER") != "1":
        print("  adapter test skipped (set LIVE_TEST_ADAPTER=1)")
        return
    need = ["/tmp/doom_mirror_target/release/doom_play", "/tmp/mirror_patch/doom_angle_patch.c4img", "/tmp/mirror_patch/m/libmir_e1m1.so"]
    assert all(os.path.exists(p) for p in need), need
    d = fresh("adapter")
    front_cmd = [PY, os.path.join(HERE, "live_front.py"), "--dir", d, "--bot", "busy", "--display", "none"]
    fp = subprocess.Popen(front_cmd, stdout=open(d + ".front.out", "w"), stderr=open(d + ".front.err", "w"))
    t0 = time.time()
    while not os.path.exists(os.path.join(d, "keys.json")) and time.time() - t0 < 10:
        time.sleep(0.01)
    ap = subprocess.run([PY, os.path.join(HERE, "doom_play_adapter.py"), "--dir", d, "--frames", "40", "--workers", "3", "--expanders", "1"],
                        capture_output=True, text=True, timeout=600)
    assert ap.returncode == 0, ap.stderr[-3000:]
    s = json.loads(ap.stdout.strip().split("\n")[-1])
    rc = fp.wait(timeout=60)
    assert rc == 0, open(d + ".front.err").read()[-3000:]
    f = last_json(d + ".front.out")
    assert s["frames"] == 40 and s["frames_dropped_for_peer"] == 0 and s["end_reason"] == "end", s
    assert f["frames"]["displayed"] == 40 and f["frames"]["order_errors"] == 0 and f["frames"]["skipped"] == 0, f["frames"]
    assert s["keys_sent"] >= 10 and f["latency_ms"]["n"] >= 10 and f["latency_ms"]["errors"] == 0, (s["keys_sent"], f["latency_ms"])
    dp = s["doom_play"]
    assert dp["rejected"] is None and dp["frames"] == 40
    # the pipeline's latency p50 and the front-end's agree to within the display lag
    assert abs(f["latency_ms"]["p50"] - dp["latencyS"]["p50"] * 1e3) <= 20.0, (f["latency_ms"], dp["latencyS"])
    # frames == refvm on the committed input log
    refvm = "/tmp/refvm_target/release/c4draft"
    if os.path.exists(refvm):
        r = subprocess.run([refvm, "/tmp/mirror_patch/doom_angle_patch.c4img", "--cwd", os.path.join(HERE, "..", "browser_webgpu", "web"),
                            "--keys", os.path.join(d, "doom_play_inputs.bin"), "--want-frames", "40", "--frames-out", os.path.join(d, "refvm.json")],
                           capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr[-2000:]
        ref = {int(x.get("frame", x.get("k"))): x["sha256"] for x in json.load(open(os.path.join(d, "refvm.json")))["frames"]}
        ad = {json.loads(ln)["k"]: json.loads(ln)["sha256"] for ln in open(os.path.join(d, "adapter_frames.jsonl"))}
        eq = sum(1 for k in ad if ref.get(k) == ad[k])
        assert eq == 40, (eq, len(ad))
    print(f"  adapter: {s['frames']} frames at {dp['verifiedFpsAfterFirst']:.2f} verified fps (doom_play, 3 + 1 threads), {s['keys_sent']} keys sent; "
          f"front-end latency p50 {f['latency_ms']['p50']:.1f} / p95 {f['latency_ms']['p95']:.1f} / max {f['latency_ms']['max']:.1f} ms "
          f"vs doom_play p50 {dp['latencyS']['p50'] * 1e3:.1f} / max {dp['latencyS']['max'] * 1e3:.1f} ms; frames == refvm: {eq}/40")


# ------------------------------------------------------------------ the mock's protocol files
def test_mock_protocol_files():
    d = fresh("proto")
    mp = subprocess.Popen([PY, os.path.join(HERE, "mock_driver.py"), "--dir", d, "--frames", "10", "--boot-ms", "20"],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    out, _ = mp.communicate(timeout=30)
    assert mp.returncode == 0, out.decode()
    info = json.load(open(os.path.join(d, lp.INFO)))
    assert info["w"] == 320 and info["h"] == 200
    rows = [ln.split("\t") for ln in open(os.path.join(d, lp.FRAMES_TSV)).read().split("\n") if ln]
    assert [int(r[0]) for r in rows] == list(range(10)) and all(float(r[2]) == 0.0 for r in rows)
    ev = lp.read_jsonl(os.path.join(d, lp.EVENTS))
    assert [e["k"] for e in ev] == list(range(10)) and all(e["event"] == "key_commit" for e in ev)
    assert len(os.listdir(os.path.join(d, "frames"))) == 10
    assert os.path.getsize(os.path.join(d, "frames", "f3.raw")) == 320 * 200 * 3
    s = json.load(open(os.path.join(d, lp.SUMMARY)))
    assert s["frames"] == 10 and s["what"].startswith("mock_driver")
    assert batch_bytes(set(), {"up", "ctrl"}) == bytes([0, NAME_TO_CODE["ctrl"], 0, NAME_TO_CODE["up"], 0xff, 0x00])  # sorted by name
    assert batch_bytes({"up", "ctrl"}, {"up"}) == bytes([1, NAME_TO_CODE["ctrl"], 0xff, 0x00])
    # FrameLog: a partial last line waits for its newline
    with open(os.path.join(d, lp.FRAMES_TSV), "a") as fl:
        fl.write("10\t1.0\t0.0")
    flog = lp.FrameLog(d, skip_existing=True)
    assert flog.poll() == []
    with open(os.path.join(d, lp.FRAMES_TSV), "a") as fl:
        fl.write("\n")
    assert flog.poll() == [(10, 1.0, 0.0)]
    shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    os.makedirs(ROOT, exist_ok=True)
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    only = sys.argv[1:]
    failed = 0
    t0 = time.time()
    for t in tests:
        if only and not any(o in t.__name__ for o in only):
            continue
        print(f"{t.__name__} ...", flush=True)
        try:
            t()
        except Exception as ex:  # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print(f"  FAILED: {ex}")
    print(f"{'?' if only else len(tests) - failed} passed, {failed} failed in {time.time() - t0:.1f} s")
    if not only:
        shutil.rmtree(ROOT, ignore_errors=True)
    sys.exit(1 if failed else 0)
