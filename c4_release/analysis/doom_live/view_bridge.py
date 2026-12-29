#!/usr/bin/env python3
"""view_bridge.py --dir DIR -- COMMAND...   the live front end on a verifier that runs elsewhere.
*[draft -- AI-written, pending review]*

COMMAND is any way to run `python -m analysis.doom_netspeed.verify_one --push --view ...` with its stdin, stdout and stderr
connected here (ssh, kubectl exec -i, or local).  The bridge is the driver of the session directory of `liveproto.py`:
DIR/keys.json -> one line of (type, code) pairs per change on the verifier's stdin; accepted frames on its stdout ->
frames/f<k>.raw, frames.tsv, events.jsonl.  Every time is this machine's: `verified_t` is when the accepted frame ARRIVED here, so
latencies include both directions of the connection.  The pixels are the verifier's; the bridge checks nothing itself."""
import argparse
import json
import os
import signal
import struct
import subprocess
import sys
import threading
import time
import zlib
from pathlib import Path

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import liveproto as lp                                   # noqa: E402
from keymap import NAME_TO_CODE                          # noqa: E402
sys.path.insert(0, str(H.parents[1]))
from analysis.doom_netspeed.verify_one import FrameView  # noqa: E402

HEAD = struct.calcsize(FrameView.HEAD)


def palette():
    wad = (H.parent / "browser_webgpu/web/doom1.wad").read_bytes()
    n, off = struct.unpack_from("<II", wad, 4)
    for i in range(n):
        pos, _, name = struct.unpack_from("<ii8s", wad, off + 16*i)
        if name.rstrip(b"\0") == b"PLAYPAL":
            return [wad[pos+3*c:pos+3*c+3] for c in range(256)]
    raise RuntimeError("no PLAYPAL in the WAD")


def frames(stream, other):
    """(k, lines, pixels, batch offset) per record. Older verifiers use offset one."""
    buf = b""
    while True:
        block = stream.read1(1 << 16)
        buf += block
        while True:
            i = min((pos for magic in (FrameView.MAGIC, FrameView.FRESH_MAGIC)
                     if (pos := buf.find(magic)) >= 0), default=-1)
            if i < 0:
                keep = 0 if not block else len(FrameView.MAGIC) - 1
                cut = max(0, len(buf) - keep)
                other.write(buf[:cut]); buf = buf[cut:]
                break
            other.write(buf[:i]); buf = buf[i:]
            if len(buf) < HEAD:
                break
            magic, k, lines, _, size = struct.unpack_from(FrameView.HEAD, buf)
            if len(buf) < HEAD + size:
                break
            yield k, lines, zlib.decompress(buf[HEAD:HEAD+size]), int(magic == FrameView.MAGIC)
            buf = buf[HEAD+size:]
        if not block:
            return


class Keys(threading.Thread):
    """keys.json -> stdin lines; `sent[n]` = (time, events) of line n."""

    def __init__(self, d, out):
        super().__init__(daemon=True)
        self.d, self.out, self.sent, self.stop = d, out, [], threading.Event()

    def run(self):
        held, seq = [], None
        while not self.stop.is_set():
            o = lp.read_keys(self.d)
            if o is not None and o["seq"] != seq:
                seq = o["seq"]
                now = [k for k in o["keys"] if k in NAME_TO_CODE]
                ev = [(1, k) for k in held if k not in now] + [(0, k) for k in now if k not in held]
                held = now
                if ev:
                    self.sent.append((o["t"], ev))
                    try:
                        self.out.write((b"".join(bytes((t, NAME_TO_CODE[k])) for t, k in ev)).hex().encode() + b"\n")
                        self.out.flush()
                    except (OSError, ValueError):       # the verifier has ended
                        self.sent.pop()
                        return
            time.sleep(.001)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", required=True)
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args()
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    d = lp.ensure_dir(a.dir)
    pal = palette()
    r = b"".join(c[:1] for c in pal); g = b"".join(c[1:2] for c in pal); b = b"".join(c[2:] for c in pal)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(Path(d)/"verifier.err", "wb"),
                            start_new_session=True)
    ended = []

    def end(*_):                                        # closing the input ends a push run at its next frame
        ended.append(time.time())
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, end); signal.signal(signal.SIGINT, end)
    keys, n, seen, times, last = Keys(d, proc.stdin), 0, 0, [], -1
    held = set()
    report = open(Path(d)/"verifier.out", "wb")
    try:
        for k, lines, px, offset in frames(proc.stdout, report):
            now = time.time()
            if not n:
                frame_of_batch = offset
                lp.write_json_atomic(d, lp.INFO, dict(w=320, h=200, image="remote", ev="v14", dev="remote", first_frame=k,
                                     frame_of_batch=offset, fresh_input=offset == 0,
                                     frames_tsv="k, time the accepted frame arrived here, time of the newest key event it is the first to show"))
                keys.start()
            if k <= last:
                raise RuntimeError(f"frame {k} after {last}")
            if offset != frame_of_batch or not seen <= lines <= len(keys.sent):
                raise RuntimeError(f"inconsistent input acknowledgement at frame {k}")
            last = k
            if lines > seen:
                new = [(t, e) for t, ev in keys.sent[seen:lines] for e in ev]
                for _, (t, name) in new:
                    held.discard(name) if t else held.add(name)
                lp.append_jsonl(d, lp.EVENTS, dict(event="key_commit", k=k-offset, t=now, event_t=new[-1][0], held=sorted(held),
                                keys=[e[1] for _, e in new], types=[e[0] for _, e in new], times=[t for t, _ in new]))
                seen = lines
            rgb = bytearray(192000)
            rgb[0::3] = px.translate(r); rgb[1::3] = px.translate(g); rgb[2::3] = px.translate(b)
            lp.write_raw_atomic(d, k, bytes(rgb))
            lp.append_tsv(d, k, now, keys.sent[seen-1][0] if seen else 0.0)
            times.append(now); n += 1
    except KeyboardInterrupt:
        pass
    keys.stop.set()
    try:
        proc.stdin.close()
    except OSError:
        pass
    if ended:                                           # read on to the end, or the connection cannot close
        threading.Thread(target=lambda: [None for _ in iter(lambda: proc.stdout.read1(1 << 16), b"")], daemon=True).start()
    try:
        rc = proc.wait(20 if ended else None)
    except subprocess.TimeoutExpired:
        proc.terminate(); rc = proc.wait()
    report.close()
    text = (Path(d)/"verifier.out").read_text(errors="replace")
    try:
        body = text[text.index("{"):]
        verified, end = json.JSONDecoder().raw_decode(body)
        if body[end:].strip():                         # --effects appends a second report
            verified["effects"] = json.loads(body[end:])
    except ValueError:
        verified = None
    span = times[-1]-times[0] if n > 1 else 0
    s = dict(frames=n, last_frame=last, fps_decode_span=round((n-1)/span, 3) if span else None, lines_sent=len(keys.sent),
             lines_shown=seen, rc=rc, closed_early=bool(ended), verifier_report=verified,
             exact=(rc == 0 and bool(verified) and verified.get("frames_equal", 0) > last
                    and "fingerprint" in verified) if not ended else None)      # the report of a network run, not of the stand-in
    lp.write_json_atomic(d, lp.SUMMARY, s)
    print(json.dumps({k: v for k, v in s.items() if k != "verifier_report"}))
    return 0 if ended else rc


if __name__ == "__main__":
    sys.exit(main())
