#!/usr/bin/env python3
"""mock_driver.py -- a CPU-only stand-in for the GPU driver that serves the live directory protocol
(liveproto.py), with key batches committed the way a lead-D driver commits them.

*[draft -- AI-written, pending review]*

    python3 mock_driver.py --dir /dev/shm/llmvm_live/t1 [--fps 30] [--latency-ms 60] [--lead 1|inf]
                           [--window 2] [--boot-ms 300] [--frames 120 | --duration-s 5] [--seed 1]

The model (doom_play's interactivity harness, DOOM_MIRROR_DRAFT.md §5.1, as a discrete-event loop):

  fps           the verifiers' throughput: one frame per P = 1/fps s when nothing waits for input
  latency-ms    L: the time to verify frame k's rounds once its batch k is committed (READ -> verified)
  lead D        batch k is committed once frames 0..k-1-D are verified (D = 0 is lock-step)
  lead inf      batch k is committed as soon as the draft reaches its READ
  window W      the draft runs at most W frames ahead of the verification, so it reaches the READ of
                batch k when frame k-W is verified
  =>  commit_k = V_{k-depth}   with depth = min(W, D+1) for a finite D, W for inf
                                (V_j = start for j < 0: batches 0..depth-1 are committed at boot)
      V_k      = max(V_{k-1} + P, commit_k + L)      frames are verified in order; V_0 = boot
      V_k is the wall time frame k is verified (written: frames/f<k>.raw, then the frames.tsv line)

  Steady state: cadence P' = max(P, L/depth) and the latency of a key event at t is
  (its wait for the next commit, uniform in [0, P')) + depth * P'.  These closed forms are written
  to summary.json as `predicted`; every event's ACTUAL latency V_k - t (t = the keys.json time) is
  written to mock_events.jsonl and summarised as `measured`, so a front-end's own accounting can be
  checked against them event by event.

A key watcher thread polls keys.json (every --poll-s, 0.2 ms) and queues every new snapshot, as the
pipeline's key thread receives every key event.  A commit takes every queued snapshot; the batch is
the diff from the last committed held set (liveproto: batch_bytes); event_t of the batch is the
newest snapshot's t.  A press and a release that both arrive before the next commit cancel (that is
what a snapshot protocol gives the guest); the mock still records both events in that batch.

Records: mock_events.jsonl (every key event with its batch, commit time, verification time and
latency), mock_frames.jsonl (every verified frame's time), summary.json (the parameters, the closed
form as `predicted_steady_state`, the measured cadence / latency / commit-to-verified, and the
sustained-play statistics of the verified frames under `measured.sustained`, the same function the
front-end applies to the displayed frames).

--dialect gpu writes the files the way the GPU driver's live mode (live_play.py, wave15-live-input)
writes them: frames numbered from 1, the event_t of batch k on frames.tsv row k + 1, key_event
records, key_commit listing the batch's events.  In the mock the frame that shows batch k IS that
row (by construction), so a front-end that follows frames.tsv recovers the mock's latencies.

Degrading mode (the owner's sustained-play question): --fps-fall PCT_PER_MIN lowers the frame rate
linearly towards --fps-floor; --gaps "t_s:gap_ms,..." injects long gaps (stalls of the pipeline)
before the frame due t_s seconds after frame 0; --gap-every S --gap-ms MIN:MAX adds random ones.
`predicted_steady_state` is None while degrading.

The frames are a synthetic scene that answers the keys (turning moves the view, forward approaches
a wall, fire flashes it), so the reactive bot has something to react to.  No GPU, no network.
"""
import argparse
import json
import os
import random
import signal
import sys
import threading
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # a shared box: one thread
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import liveproto as lp  # noqa: E402
from keymap import NAME_TO_CODE, batch_bytes  # noqa: E402
from sustained import frame_series  # noqa: E402


from liveproto import pct, stats_ms  # noqa: E402


class Scene:
    """320x200 RGB frames that depend on the committed keys: a scrolling texture (the view turns
    with left/right), a wall that comes closer with `up` and recedes with `down`, red while `ctrl`
    is held."""

    def __init__(self, w, h, seed=1):
        self.w, self.h = w, h
        rng = np.random.default_rng(seed)
        th = -(-h // 8) * 8
        base = rng.random((th // 8, 512 // 8))
        tex = np.kron(base, np.ones((8, 8)))[:h, :512]  # blocky
        for _ in range(3):  # smooth a little
            tex = (tex + np.roll(tex, 1, 0) + np.roll(tex, 1, 1)) / 3.0
        self.tex = np.clip(tex * 255 * 1.8, 0, 255).astype(np.uint8)
        self.ox, self.dist, self.flash = 0, 120, 0

    def step(self, held):
        if "right" in held:
            self.ox = (self.ox + 7) % 512
        if "left" in held:
            self.ox = (self.ox - 7) % 512
        if "up" in held:
            self.dist = max(18, self.dist - 4)
        if "down" in held:
            self.dist = min(170, self.dist + 4)
        self.flash = 1 if "ctrl" in held else 0

    def frame(self, k):
        w, h = self.w, self.h
        img = np.empty((h, w, 3), np.uint8)
        row = np.arange(self.ox, self.ox + w) % 512
        tex = self.tex[:, row]
        img[..., 0] = tex
        img[..., 1] = (tex.astype(np.uint16) * 3 // 4).astype(np.uint8)
        img[..., 2] = (tex // 3).astype(np.uint8)
        # the wall: a square of half-size s centred, nearer = larger and darker-edged
        s = max(6, int(1400 / max(self.dist, 1)))
        y0, y1 = max(0, h // 2 - s), min(h, h // 2 + s)
        x0, x1 = max(0, w // 2 - 2 * s), min(w, w // 2 + 2 * s)
        shade = np.uint8(200 - self.dist)
        img[y0:y1, x0:x1] = shade
        img[y0:y1, x0:x1, 0] = 255 if self.flash else shade
        img[y0:y1, x0:x1, 1] = 40 if self.flash else shade
        # frame number as a bar, so every frame differs even when idle
        img[0:3, 0:(k % w)] = 255
        return img.tobytes()


class Mock:
    def __init__(self, a):
        self.a = a
        self.d = lp.ensure_dir(a.dir)
        self.P = 1.0 / a.fps
        self.L = a.latency_ms / 1e3
        self.depth = a.window if a.lead == "inf" else min(a.window, a.lead_i + 1)
        # the sustained period: one frame per P, and a frame needs L through a pipeline `depth`
        # frames deep (smooth when the pipeline cannot keep up: no same-instant pairs)
        self.Pp = max(self.P, self.L / self.depth)
        self.w, self.h = a.w, a.h
        # degradation (--degrade): the frame rate falls linearly by a.fps_fall % per minute to
        # a.fps_floor; long gaps (stalls of the pipeline) are injected at the stated times
        # (--gaps "t_s:gap_ms,...", seconds after frame 0) and / or at random (--gap-every mean
        # seconds, --gap-ms MIN:MAX, seeded)
        self.degrading = a.fps_fall > 0
        self.gaps = sorted((float(t), float(g) / 1e3) for t, g in (x.split(":") for x in a.gaps.split(",") if x))
        self.rng = random.Random(a.seed)
        if a.gap_every > 0:
            lo, hi = (float(x) for x in a.gap_ms.split(":"))
            t = self.rng.expovariate(1 / a.gap_every)
            while t < a.frames / a.fps:
                self.gaps.append((t, self.rng.uniform(lo, hi) / 1e3))
                t += self.rng.expovariate(1 / a.gap_every)
            self.gaps.sort()
        self.stalls = []  # (k, gap_s, t_since_frame0) actually injected
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.queue = []  # snapshots not yet committed
        self.first_snapshot = True
        self.watch_lag = []
        self.missed = 0
        self.committed_held = set()
        self.dialect_held = set()
        self.commits = {}  # k -> dict
        self.events = []  # per key event
        self.V_unix, self.V_mono = {}, {}
        self.scene = Scene(a.w, a.h, a.seed)
        self.t_unix0 = time.time()
        self.m0 = time.perf_counter()  # every monotonic time below is relative to this

    # ---- key watcher: the pipeline's key thread ----
    def watch(self):
        """The pipeline's key thread: every keys.json snapshot with a new seq is a key event
        (timestamped by its t), whether or not the held set changed -- a press and a release
        that cancel are two events for the latency accounting, as two K messages would be for
        doom_play.  The first snapshot seen is the baseline (the game starts from its held set).
        A snapshot that the next one overtook between two polls cannot be seen (counted); the
        committed batch, a diff, is the same."""
        last_seq = -1
        while not self.stop.is_set():
            o = lp.read_keys(self.d)
            if o is not None and o["seq"] != last_seq:
                if last_seq >= 0 and o["seq"] != last_seq + 1:
                    self.missed += o["seq"] - last_seq - 1
                last_seq = o["seq"]
                seen = time.time()
                self.watch_lag.append(seen - float(o["t"]))
                if self.first_snapshot:
                    self.first_snapshot = False
                else:
                    with self.lock:
                        self.queue.append({"t": float(o["t"]), "seq": int(o["seq"]), "keys": set(o["keys"])})
            time.sleep(self.a.poll_s)

    def commit(self, k):
        """Commit batch k now: every queued snapshot; returns the commit time (monotonic)."""
        tc = time.perf_counter() - self.m0
        tcu = time.time()
        with self.lock:
            snaps, self.queue = self.queue, []
        held = snaps[-1]["keys"] if snaps else self.committed_held
        event_t = snaps[-1]["t"] if snaps else 0.0
        b = batch_bytes(self.committed_held, held)
        self.committed_held = set(held)
        self.commits[k] = {"t": tcu, "event_t": event_t, "keys": sorted(held), "n_events": len(snaps), "batch": b.hex()}
        for s in snaps:
            self.events.append({"t": s["t"], "seq": s["seq"], "k": k, "commit_t": tcu})
        if self.a.dialect == "gpu":
            # the GPU driver's records (live_play.py): one key_event per event with its source, and
            # a key_commit listing the batch's events (names, types 0 = down / 1 = up, times)
            ev, prev = [], self.dialect_held
            for sn in snaps:
                ev += [(n, 1, sn["t"]) for n in sorted(prev - sn["keys"])] + [(n, 0, sn["t"]) for n in sorted(sn["keys"] - prev)]
                prev = sn["keys"]
            self.dialect_held = set(prev)
            for (n, ty, t) in ev:
                lp.append_jsonl(self.d, lp.EVENTS, {"event": "key_event", "type": ty, "key": n, "code": NAME_TO_CODE.get(n), "t": t, "source": "file", "seq": None, "t_log": tcu})
            lp.append_jsonl(self.d, lp.EVENTS, {"event": "key_commit", "k": k, "t": tcu, "event_t": event_t, "keys": [e[0] for e in ev], "types": [e[1] for e in ev],
                                                "sources": ["file"] if ev else [], "times": [e[2] for e in ev], "srcs": ["file"] * len(ev), "t_log": tcu})
        else:
            lp.append_jsonl(self.d, lp.EVENTS, {"event": "key_commit", "k": k, "t": tcu, "event_t": event_t, "keys": sorted(held)})
        return tc

    def write_frame(self, k, verified_unix):
        # frame k is computed after the READ of batch k: it shows batch k's keys
        self.scene.step(set(self.commits[k]["keys"]))
        c = self.commits[k]
        # --dialect gpu: the files number the frames from 1 and the row after batch k's number
        # carries its event_t (the GPU driver: "row k = the event_t of batch k - 1")
        kf = k + 1 if self.a.dialect == "gpu" else k
        lp.write_raw_atomic(self.d, kf, self.scene.frame(k), keep=self.a.keep_raw)
        lp.append_tsv(self.d, kf, verified_unix, c["event_t"])

    def period(self, t_since_frame0):
        """The throughput period at time t (s since frame 0): constant, or falling with --degrade."""
        if not self.degrading:
            return self.Pp
        fps = max(self.a.fps_floor, self.a.fps * (1.0 - self.a.fps_fall / 100.0 * t_since_frame0 / 60.0))
        return max(1.0 / fps, self.L / self.depth)

    def run(self, n_frames):
        a = self.a
        N = n_frames
        lp.write_json_atomic(self.d, lp.INFO, {"w": self.w, "h": self.h, "image": "mock", "ev": "mock",
                                                "fps": a.fps, "latency_ms": a.latency_ms, "lead": a.lead,
                                                "window": a.window, "depth": self.depth, "frames": N})
        th = threading.Thread(target=self.watch, daemon=True)
        th.start()
        m0 = self.m0
        # boot: batches 0..depth-1 committed at start (no keys yet), frame 0 verified at boot
        commit_mono = {}
        for k in range(min(self.depth, N)):
            commit_mono[k] = self.commit(k)
        next_commit = self.depth
        S = a.boot_ms / 1e3  # scheduled verification time of the next frame (no drift, no bursts)
        S0 = S
        cadence = []
        gi = 0
        res = lp.ResourceLog(self.d, "driver_resource.tsv")
        for k in range(N):
            res.maybe(time.time(), k)
            # an injected stall: a long gap before frame k (times are seconds after frame 0)
            if gi < len(self.gaps) and k > 0 and self.gaps[gi][0] <= S - S0:
                S += self.gaps[gi][1]
                self.stalls.append({"k": k, "gap_ms": self.gaps[gi][1] * 1e3, "scheduled_at_s": self.gaps[gi][0]})
                gi += 1
            if self.stop.is_set():
                break
            now = time.perf_counter() - m0
            if S > now:
                self.stop.wait(S - now)
            # frame k is verified now; its verification commits batch k+depth (lead rule)
            if next_commit < N:
                commit_mono[next_commit] = self.commit(next_commit)
                next_commit += 1
            verified_unix = time.time()
            self.V_unix[k], self.V_mono[k] = verified_unix, time.perf_counter() - m0
            for e in self.events:
                if e["k"] == k and "verified_t" not in e:
                    e["verified_t"] = verified_unix
                    e["latency"] = verified_unix - e["t"]
            self.write_frame(k, verified_unix)
            if k > 0:
                cadence.append(self.V_mono[k] - self.V_mono[k - 1])
            if k + 1 < N:
                # V_k = max(V_{k-1} + P'(t), commit_k + L), on scheduled times
                S = max(S + self.period(S - S0), commit_mono[k + 1] + self.L)
        self.stop.set()
        th.join(timeout=1)
        self.summarize(N, cadence)

    def summarize(self, N, cadence):
        a = self.a
        lat = [e["latency"] for e in self.events if "latency" in e]
        c2v = [(self.V_unix[k] - self.commits[k]["t"]) for k in sorted(self.commits) if k in self.V_unix]
        p_cad = self.Pp
        with open(os.path.join(self.d, "mock_events.jsonl"), "w") as f:
            for e in self.events:
                f.write(json.dumps(e) + "\n")
        with open(os.path.join(self.d, "mock_frames.jsonl"), "w") as f:
            for k in sorted(self.V_unix):
                f.write(json.dumps({"k": k, "verified_t": self.V_unix[k], "event_t": self.commits[k]["event_t"]}) + "\n")
        n = len(self.V_unix)
        fps_m = ((n - 1) / (self.V_mono[n - 1] - self.V_mono[0])) if n >= 2 else None
        if self.degrading:
            pred = None  # the closed form holds for a constant period only
        else:
            pred = {"cadence_ms": p_cad * 1e3, "fps": 1 / p_cad, "latency_ms_min": self.depth * p_cad * 1e3,
                    "latency_ms_mean": (self.depth + 0.5) * p_cad * 1e3, "latency_ms_max": (self.depth + 1) * p_cad * 1e3}
        meas = {"fps": fps_m, "cadence_ms": stats_ms(cadence),
                "latency_ms": stats_ms(lat),
                "commit_to_verified_ms": stats_ms(c2v),
                "keys_watch_lag_ms": stats_ms(self.watch_lag),
                "snapshots_missed_by_watcher": self.missed,
                "sustained": frame_series(list(self.V_unix.values()))}
        s = {"what": "mock_driver: CPU stand-in for the live driver (directory protocol of liveproto.py)",
             "dir": self.d, "fps_requested": a.fps, "latency_ms": a.latency_ms, "lead": a.lead, "window": a.window,
             "depth": self.depth, "boot_ms": a.boot_ms, "frames": n, "frames_requested": N,
             "events": len(self.events), "batches_with_events": sum(1 for c in self.commits.values() if c["n_events"]),
             "predicted_steady_state": pred, "measured": meas, "wall_s": time.time() - self.t_unix0,
             "degrade": ({"fps_fall_pct_per_min": a.fps_fall, "fps_floor": a.fps_floor} if self.degrading else None),
             "stalls_injected": self.stalls}
        lp.write_json_atomic(self.d, lp.SUMMARY, s)
        print(json.dumps(s), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--latency-ms", type=float, default=60.0)
    ap.add_argument("--lead", default="1", help="D (integer) or inf")
    ap.add_argument("--window", type=int, default=2, help="frames the draft runs ahead (in-flight window)")
    ap.add_argument("--boot-ms", type=float, default=300.0, help="time to frame 0")
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--duration-s", type=float, default=0.0, help="alternative to --frames: about this long")
    ap.add_argument("--w", type=int, default=320)
    ap.add_argument("--h", type=int, default=200)
    ap.add_argument("--keep-raw", type=int, default=lp.KEEP_RAW, help="raw frame files kept in DIR/frames (the newest; 0 = all)")
    ap.add_argument("--dialect", default="interface", choices=["interface", "gpu"],
                    help="gpu: write the files as the GPU driver's live mode does (frames from k = 1, batch k's event_t on row k + 1, "
                         "key_event records, key_commit with the batch's events)")
    ap.add_argument("--poll-s", type=float, default=0.0002, help="keys.json poll period of the watcher")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fps-fall", type=float, default=0.0, help="degrade: the fps falls by this %% per minute (linearly) to --fps-floor")
    ap.add_argument("--fps-floor", type=float, default=5.0)
    ap.add_argument("--gaps", default="", help='degrade: long gaps "t_s:gap_ms,..." before the frame due at t_s after frame 0')
    ap.add_argument("--gap-every", type=float, default=0.0, help="degrade: also a random gap every this many seconds on average (0 = none)")
    ap.add_argument("--gap-ms", default="150:600", help="degrade: the random gaps' size, uniform MIN:MAX ms")
    a = ap.parse_args()
    a.lead_i = None
    if a.lead != "inf":
        a.lead_i = int(a.lead)
        assert a.lead_i >= 0
    assert a.window >= 1
    if a.duration_s:
        a.frames = max(2, int(a.duration_s * a.fps) + 2)
    m = Mock(a)

    def bye(sig, frm):
        m.stop.set()
    signal.signal(signal.SIGINT, bye)
    signal.signal(signal.SIGTERM, bye)
    m.run(a.frames)


if __name__ == "__main__":
    main()
