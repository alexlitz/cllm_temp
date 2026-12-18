#!/usr/bin/env python3
"""Closed-loop input peers for doom_gpu / doom_play --input-peer (protocol: src/peer.rs).
*[draft -- AI-written, pending review]*

The peer receives every VERIFIED frame the pipeline lets through, decides, and sends key
events with its own timestamps.  It measures latency on its own clock: key sent -> the first
verified frame computed after the input batch the event was committed into (the pipeline's
ack tells it which batch; frame k is the first frame computed after reading batch k).

  python3 doom_peer.py --connect tcp:127.0.0.1:7700 --policy bot --out peer.json
  doom_gpu ... --input-peer 'cmd:python3 peers/doom_peer.py --connect stdio --policy random:250:1'

Policies:
  random:MEAN_MS:SEED   Poisson key changes (press / release of turn, forward, fire)
  bot[:SEED]            reactive: looks at the frame it just got (see Bot)
  replay:FILE           recorded session (doom_gpu --view --record-keys FILE), same timing
  idle                  sends nothing
Options for the backpressure tests: --slow-ms N (sleep N ms per frame received, so the
pipeline's queue fills and drops frames for this peer), --burst N:MS (every MS ms send N
press/release pairs at once), --flaky A:B (disconnect after A s, reconnect after B s, repeat).
"""
import argparse, json, math, os, random, socket, struct, sys, time

RIGHT, LEFT, UP, DOWN, FIRE, USE = 0xae, 0xac, 0xad, 0xaf, 157, 32
STRAFE_L, STRAFE_R = ord(','), ord('.')


class Link:
    def __init__(self, spec):
        self.spec = spec
        self.open()

    def open(self, timeout=600.0):
        if self.spec == "stdio":
            self.r, self.w, self.sock = sys.stdin.buffer, sys.stdout.buffer, None
            return
        kind, addr = self.spec.split(":", 1)
        t0 = time.time()
        while True:
            try:
                if kind == "tcp":
                    h, p = addr.rsplit(":", 1)
                    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 160000)  # see src/peer.rs small_sndbuf
                    s.connect((h, int(p)))
                    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                else:
                    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 160000)
                    s.connect(addr)
                break
            except OSError:
                if time.time() - t0 > timeout:
                    raise
                time.sleep(0.2)
        self.sock = s
        self.r = s.makefile("rb", buffering=1 << 16)
        self.w = s.makefile("wb", buffering=0)

    def close(self):
        if self.sock is not None:
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self.sock.close()

    def recv(self):
        h = self.r.read(5)
        if len(h) < 5:
            return None, None
        n = struct.unpack_from("<I", h, 1)[0]
        p = self.r.read(n)
        if len(p) < n:
            return None, None
        return h[:1], p

    def send_key(self, seq, ty, kc):
        p = struct.pack("<QdBB", seq, time.time(), ty, kc)
        self.w.write(b"K" + struct.pack("<I", len(p)) + p)
        self.w.flush()  # stdio is buffered: an unflushed key would wait for 4 KiB of others


class Bot:
    """Reactive policy on what it SEES (palette-index frame -> luminance):
    - turn toward the brighter half of the view, or toward the columns that changed most
      since the previous frame (motion), with hysteresis;
    - hold forward;
    - fire when the centre region changed a lot (something moved in the crosshair);
    - when the view did not change while moving forward (blocked), strafe for a few frames
      and turn away.  Any latency / ordering bug changes what it sees, so changes what it does."""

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
        want = {UP}
        cols = L.mean(axis=0)
        third = self.w // 3
        left, right = cols[:third].mean(), cols[-third:].mean()
        if self.prev is not None:
            d = np.abs(L - self.prev)
            dc = d.mean(axis=0)
            c = d[self.vh // 3: 2 * self.vh // 3, third: 2 * third].mean()
            if c > 6.0:
                want.add(FIRE)
            moved = d.mean()
            if moved < 0.4:
                self.blocked += 1
            else:
                self.blocked = 0
            ml, mr = dc[:third].mean(), dc[-third:].mean()
            if max(ml, mr) > 3.0 and abs(ml - mr) > 1.0:
                self.turn = LEFT if ml > mr else RIGHT
            elif abs(left - right) > 4.0:
                self.turn = LEFT if left > right else RIGHT
            else:
                self.turn = None
        self.prev = L
        if self.blocked >= 3:
            want.add(STRAFE_L if self.rng.random() < 0.5 else STRAFE_R)
            want.add(RIGHT if self.rng.random() < 0.5 else LEFT)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--connect", required=True, help="tcp:HOST:PORT | unix:PATH | stdio")
    ap.add_argument("--policy", default="bot")
    ap.add_argument("--out", default=None)
    ap.add_argument("--slow-ms", type=float, default=0.0)
    ap.add_argument("--burst", default=None)
    ap.add_argument("--flaky", default=None)
    ap.add_argument("--max-s", type=float, default=0.0, help="stop sending after this long")
    a = ap.parse_args()

    link = Link(a.connect)
    seq = 0
    sent = {}  # seq -> peer send time
    batch_of = {}  # seq -> kb
    lat, frames, last_k, order_errors, dropped, connects = [], 0, -1, 0, 0, 1
    t_first = None
    pol = a.policy.split(":")
    rng = random.Random(int(pol[2]) if pol[0] == "random" and len(pol) > 2 else 1)
    bot = None
    replay, ri = [], 0
    if pol[0] == "replay":
        for line in open(pol[1]):
            t, ty, kc = line.split()
            replay.append((float(t), int(ty), int(kc)))
    next_rand = None
    held_rand = None
    burst = tuple(map(float, a.burst.split(":"))) if a.burst else None
    next_burst = None
    flaky = tuple(map(float, a.flaky.split(":"))) if a.flaky else None
    flaky_t = time.time()
    t_start = time.time()
    stats = {}
    end_reason = None

    def send(ty, kc):
        nonlocal seq
        try:
            link.send_key(seq, ty, kc)
        except OSError:
            return  # the pipeline went away (end of run or a reconnect); recv() sees it next
        sent[seq] = time.time()
        seq += 1

    while True:
        tag, p = link.recv()
        if tag is None:
            if flaky:
                # reconnect (the pipeline accepts a new connection at any time)
                time.sleep(flaky[1])
                try:
                    link.open(timeout=10.0)
                except OSError:
                    break
                connects += 1
                flaky_t = time.time()
                continue
            break
        now = time.time()
        if tag == b"H":
            ver, w, h, scale = struct.unpack_from("<IIII", p, 0)
            pal = [tuple(p[16 + 3 * i: 19 + 3 * i]) for i in range(256)]
            if pol[0] == "bot" and bot is None:
                bot = Bot(w, h, pal, int(pol[1]) if len(pol) > 1 else 1)
        elif tag == b"A":
            s, kb, ta, tc = struct.unpack_from("<QIdd", p, 0)
            batch_of[s] = kb
        elif tag == b"E":
            end_reason = p.decode(errors="replace")
            break
        elif tag == b"F":
            k, t, fps, p50, p95, drop = struct.unpack_from("<IdfffI", p, 0)
            px = p[28:]
            frames += 1
            dropped = drop
            if k <= last_k:
                order_errors += 1
            last_k = k
            stats = dict(pipelineFps=fps, pipelineLatP50Ms=p50, pipelineLatP95Ms=p95)
            if t_first is None:
                t_first = now
            # resolve latency: events committed into a batch <= k are reflected in frame k
            done = [s for s, kb in batch_of.items() if kb <= k]
            for s in done:
                lat.append(now - sent.pop(s))
                del batch_of[s]
            if a.max_s and now - t_start > a.max_s:
                continue
            # decide
            if pol[0] == "bot" and bot is not None:
                for ty, kc in bot.decide(px):
                    send(ty, kc)
            if a.slow_ms:
                time.sleep(a.slow_ms / 1000.0)
        # time-driven policies (checked after every message; frames arrive at >= ~10 Hz)
        now = time.time()
        if a.max_s and now - t_start > a.max_s:
            pass
        elif t_first is not None:
            if pol[0] == "random":
                mean = float(pol[1]) / 1000.0
                if next_rand is None:
                    next_rand = now + rng.expovariate(1 / mean)
                while now >= next_rand:
                    if held_rand is None:
                        held_rand = rng.choice([RIGHT, LEFT, UP, FIRE])
                        send(0, held_rand)
                    else:
                        send(1, held_rand)
                        held_rand = None
                    next_rand += rng.expovariate(1 / mean)
            elif pol[0] == "replay":
                while ri < len(replay) and replay[ri][0] <= now - t_first:
                    send(replay[ri][1], replay[ri][2])
                    ri += 1
            if burst:
                if next_burst is None:
                    next_burst = now + burst[1] / 1000.0
                if now >= next_burst:
                    for _ in range(int(burst[0])):
                        kc = rng.choice([RIGHT, LEFT, FIRE])
                        send(0, kc)
                        send(1, kc)
                    next_burst = now + burst[1] / 1000.0
            if flaky and now - flaky_t > flaky[0]:
                link.close()
    q = sorted(lat)
    pc = lambda x: round(q[min(len(q) - 1, int(round(x * (len(q) - 1))))] * 1e3, 2) if q else None
    rep = dict(what="peer-side latency: key sent -> first verified frame computed after its input batch (peer clock)",
               policy=a.policy, connect=a.connect, keysSent=seq, keysResolved=len(q), keysUnresolved=len(sent),
               framesReceived=frames, framesDroppedForPeer=dropped, orderErrors=order_errors, connects=connects,
               latencyMs=dict(p50=pc(0.5), p95=pc(0.95), p99=pc(0.99), max=pc(1.0)),
               lastPipelineStats=stats, endReason=end_reason, wallS=round(time.time() - t_start, 3))
    s = json.dumps(rep)
    if a.out:
        open(a.out, "w").write(s)
    print(s, file=sys.stderr if a.connect == "stdio" else sys.stdout, flush=True)


if __name__ == "__main__":
    main()
