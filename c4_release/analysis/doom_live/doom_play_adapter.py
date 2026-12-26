#!/usr/bin/env python3
"""doom_play_adapter.py -- serves the live directory protocol (liveproto.py) from the ported
pipeline's `doom_play` (E1M1 with live key events, CPU verifier threads, DOOM_MIRROR_DRAFT.md §5
and §17), so the front-end can be exercised end to end on real, verified frames today.

*[draft -- AI-written, pending review]*

    python3 doom_play_adapter.py --dir DIR --doom-play /tmp/doom_mirror_target/release/doom_play \
        --img /tmp/mirror_patch/doom_angle_patch.c4img --mirror /tmp/mirror_patch/m/libmir_e1m1.so \
        --frames 60 --lead 1 --workers 3 --expanders 1
    python3 live_front.py --dir DIR --bot busy --display window      # or --keyboard

How it works: the adapter is the pipeline's input peer (src/peer.rs protocol) over a TCP socket on
127.0.0.1, and the writer of the session directory:
  * keys.json  -> 'K' messages: a watcher thread polls keys.json (0.2 ms); every change of the held
    set becomes one down / up event per key (Doom keycodes of keymap.py), with the adapter's seq
    and the snapshot's t as the event time;
  * 'H' hello  -> info.json (w, h, image, ev = "doom_play");
  * 'F' frame  -> PLAYPAL lookup -> frames/f<k>.raw (w*h*3, temp file + rename), then the frames.tsv
    line (verified_t = the adapter's clock when the frame arrived, event_t = the newest event time
    among the events the pipeline acked ('A') into batch k);
  * every commit of batch k is also written to events.jsonl as the front-end expects it
    ({"event":"key_commit", k, t, event_t, keys}), from the acks: k, the commit time the pipeline
    reports (its own clock, converted to unix), the event times;
  * 'E' end    -> summary.json: the pipeline's own report (--json) under "doom_play" plus the
    adapter's counts.
The pipeline never blocks on the peer; frames it drops for a slow adapter are counted.
No GPU is used.
"""
import argparse
import hashlib
import json
import os
import socket
import struct
import subprocess
import sys
import threading
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import liveproto as lp  # noqa: E402
from keymap import NAME_TO_CODE  # noqa: E402


def free_port():
    """A TCP port nothing listens on right now (the pipeline will listen there)."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def connect(port, timeout=60.0):
    """Connect to the pipeline's listener (it starts with doom_play); retries until `timeout`."""
    t0 = time.time()
    while True:
        s = socket.socket()
        try:
            s.connect(("127.0.0.1", port))
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            return s
        except OSError:
            s.close()
            if time.time() - t0 > timeout:
                raise
            time.sleep(0.05)


class Adapter:
    def __init__(self, a):
        self.a = a
        self.d = lp.ensure_dir(a.dir)
        self.lock = threading.Lock()
        self.sent_held = set()  # the held set of the last diff sent to the pipeline
        self.seq = 0
        self.seq_t = {}  # seq -> event time (the keys.json t)
        self.seq_held = {}  # seq -> the held set after that event
        self.batch_events = {}  # kb -> list of (event t, commit time unix)
        self.last_seq = -1
        self.watch_lag, self.missed = [], 0
        self.stop = threading.Event()
        self.sock = None
        self.frames = 0
        self.dropped = 0
        self.end_reason = None
        self.t_unix0 = time.time()
        self.proc = None
        self.json_path = os.path.join(self.d, "doom_play.json")

    # ---- keys.json -> 'K'
    def watch(self):
        while not self.stop.is_set():
            o = lp.read_keys(self.d)
            if o is not None and o["seq"] != self.last_seq:
                if self.last_seq >= 0 and o["seq"] != self.last_seq + 1:
                    self.missed += o["seq"] - self.last_seq - 1
                self.last_seq = o["seq"]
                seen = time.time()
                self.watch_lag.append(seen - float(o["t"]))
                held = set(o["keys"])
                ev = [(1, n) for n in sorted(self.sent_held - held)] + [(0, n) for n in sorted(held - self.sent_held)]
                if ev:
                    with self.lock:
                        s = self.sock
                        if s is not None:
                            for ty, n in ev:
                                self.seq += 1
                                self.seq_t[self.seq] = float(o["t"])
                                self.seq_held[self.seq] = held  # the held set once this event is applied
                                p = struct.pack("<QdBB", self.seq, time.time(), ty, NAME_TO_CODE[n])
                                try:
                                    s.sendall(b"K" + struct.pack("<I", len(p)) + p)
                                except OSError:
                                    pass
                            self.sent_held = held
            time.sleep(self.a.poll_s)

    # ---- the pipeline's messages
    def recv(self):
        h = self.r.read(5)
        if len(h) < 5:
            return None, None
        n = struct.unpack_from("<I", h, 1)[0]
        p = self.r.read(n)
        if len(p) < n:
            return None, None
        return h[:1], p

    def serve(self):
        t_pipe0 = None  # unix time of the pipeline's t = 0 (from the hello)
        while not self.stop.is_set():
            tag, p = self.recv()
            if tag is None:
                break
            if tag == b"H":
                ver, w, h, scale = struct.unpack_from("<IIII", p, 0)
                t_pipe0 = time.time() - struct.unpack_from("<d", p, 16 + 768)[0]
                self.pal = np.frombuffer(p[16:16 + 768], np.uint8).reshape(256, 3)
                self.w, self.h = w, h  # the frame payload's size (320 x 200 at --peer-scale 1)
                lp.write_json_atomic(self.d, lp.INFO, {"w": self.w, "h": self.h, "image": self.a.img, "ev": "doom_play"})
            elif tag == b"A":
                seq, kb, ta, tc = struct.unpack_from("<QIdd", p, 0)
                et = self.seq_t.get(seq)
                if et is not None:
                    self.batch_events.setdefault(kb, []).append((et, (t_pipe0 + tc) if t_pipe0 else time.time(), seq))
            elif tag == b"E":
                self.end_reason = p.decode(errors="replace")
                break
            elif tag == b"F":
                k, t, fps, p50, p95, drop = struct.unpack_from("<IdfffI", p, 0)
                now = time.time()
                self.dropped = drop
                px = np.frombuffer(p[28:], np.uint8)
                rgb = self.pal[px].tobytes()
                # the pipeline's own per-frame hash is over the palette-index line: keep it, so a
                # reference run on the committed input log can be compared frame by frame
                with open(os.path.join(self.d, "adapter_frames.jsonl"), "a") as af:
                    af.write(json.dumps({"k": k, "t_pipe": t, "sha256": hashlib.sha256(px.tobytes()).hexdigest(),
                                         "fps": fps, "p50": p50, "p95": p95, "adapter_unix_t": now}) + "\n")
                evs = self.batch_events.pop(k, None) or []
                event_t = max((e[0] for e in evs), default=0.0)
                if evs:
                    last = max(evs, key=lambda e: e[2])
                    lp.append_jsonl(self.d, lp.EVENTS, {"event": "key_commit", "k": k, "t": evs[-1][1], "event_t": event_t,
                                                        "keys": sorted(self.seq_held.get(last[2], self.sent_held))})
                lp.write_raw_atomic(self.d, k, rgb)
                lp.append_tsv(self.d, k, now, event_t)
                self.frames += 1
                self.fps_last, self.p50_last = fps, p50
        self.stop.set()

    def run(self):
        a = self.a
        port = free_port()
        cmd = [a.doom_play, "--img", a.img, "--wad", a.wad, "--ref", a.ref, "--input-peer", f"tcp:127.0.0.1:{port}",
               "--frames", str(a.frames), "--lead", a.lead, "--workers", str(a.workers), "--expanders", str(a.expanders),
               "--json", self.json_path, "--dump-inputs", os.path.join(self.d, "doom_play_inputs.bin"), "--quiet"]
        if a.mirror:
            cmd += ["--mirror", a.mirror]
        cmd += a.args
        log = open(os.path.join(self.d, "doom_play.log"), "w")
        print(" ".join(cmd), file=sys.stderr, flush=True)
        self.proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        # the pipeline LISTENS on the port (src/peer.rs: tcp:HOST:PORT); the adapter is the peer
        try:
            self.sock = connect(port)
        except OSError:
            self.proc.kill()
            raise SystemExit(f"doom_play did not listen on 127.0.0.1:{port} within 60 s")
        self.r = self.sock.makefile("rb", buffering=1 << 16)
        th = threading.Thread(target=self.watch, daemon=True)
        th.start()
        self.serve()
        rc = self.proc.wait(timeout=120)
        self.stop.set()
        th.join(timeout=1)
        self.summarize(rc)

    def summarize(self, rc):
        try:
            rep = json.load(open(self.json_path))
        except (OSError, ValueError):
            rep = None
        lag = lp.stats_ms(self.watch_lag)
        s = {"what": "doom_play_adapter: the ported pipeline's doom_play served through the live directory protocol",
             "dir": self.d, "image": self.a.img, "mirror": self.a.mirror, "lead": self.a.lead, "workers": self.a.workers,
             "expanders": self.a.expanders, "frames": self.frames, "frames_dropped_for_peer": self.dropped,
             "keys_sent": self.seq, "snapshots_missed_by_watcher": self.missed, "keys_watch_lag_ms": lag,
             "end_reason": self.end_reason, "doom_play_exit": rc, "wall_s": time.time() - self.t_unix0,
             "doom_play": rep}
        lp.write_json_atomic(self.d, lp.SUMMARY, s)
        print(json.dumps(s), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--doom-play", default="/tmp/doom_mirror_target/release/doom_play")
    ap.add_argument("--img", default="/tmp/mirror_patch/doom_angle_patch.c4img")
    ap.add_argument("--mirror", default="/tmp/mirror_patch/m/libmir_e1m1.so")
    ap.add_argument("--wad", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "browser_webgpu", "web", "doom1.wad"))
    ap.add_argument("--ref", default="/tmp/mirror_patch/patched_26f.json")
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--lead", default="1")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--expanders", type=int, default=1)
    ap.add_argument("--poll-s", type=float, default=0.0002)
    ap.add_argument("args", nargs="*", help="further doom_play arguments (e.g. --local-states --inflight 32)")
    a = ap.parse_args()
    Adapter(a).run()


if __name__ == "__main__":
    main()
