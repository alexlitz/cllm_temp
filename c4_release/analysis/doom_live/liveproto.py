"""The directory protocol between the live front-end and the driver (GPU pipeline, mock or adapter).

*[draft -- AI-written, pending review]*

A session directory DIR (default `/dev/shm/llmvm_live/<session>`).

  front-end WRITES  keys.json     atomically (temp file in DIR, rename over it) on every key change:
                                  {"t": unix s of the key event, "seq": int, increasing, "keys": [names held]}
  front-end READS   info.json     {"w": .., "h": .., "image": .., "ev": ..}
                    frames/f<k>.raw   w*h*3 bytes, written when game frame k is verified
                    frames.tsv    one line per frame: k <tab> verified_t <tab> event_t   (unix s; event_t =
                                  time of the newest key event committed for batch k, 0 if none)
                    events.jsonl  the driver's commits: {"event": "key_commit", "k": .., "t": ..,
                                  "event_t": .., "keys": [..]}
                    summary.json  the driver's own summary at exit
  driver    READS   keys.json     (poll; a missing file = no keys; a read never sees a half-written file)
  driver    WRITES  everything above except keys.json (and summary_front.json, which the front-end writes)

Recommended order for a driver writing a frame: `frames/f<k>.raw` via a temp file + rename, THEN the
frames.tsv line (flushed).  The front-end keys off the frames.tsv line and checks the raw file's size.

Times are unix seconds (time.time()) on the one machine both processes run on.
"""
import json
import os
import time

KEYS = "keys.json"
INFO = "info.json"
FRAMES_TSV = "frames.tsv"
EVENTS = "events.jsonl"
SUMMARY = "summary.json"
SUMMARY_FRONT = "summary_front.json"


def pct(v, p):
    """Nearest-rank percentile (as doom_play's pct and the peer's pc): the sorted value at
    index round(p * (n-1)); None for an empty list."""
    if not v:
        return None
    s = sorted(v)
    return s[min(len(s) - 1, int(round(p * (len(s) - 1))))]


def stats_ms(v):
    """n / min / p50 / p95 / max / mean in MILLISECONDS of a list of SECONDS."""
    if not v:
        return {"n": 0, "min": None, "p50": None, "p95": None, "p99": None, "max": None, "mean": None}
    return {"n": len(v), "min": min(v) * 1e3, "p50": pct(v, 0.5) * 1e3, "p95": pct(v, 0.95) * 1e3, "p99": pct(v, 0.99) * 1e3,
            "max": max(v) * 1e3, "mean": sum(v) / len(v) * 1e3}


def stats_us(v):
    """the same in MICROSECONDS of a list of seconds."""
    d = stats_ms(v)
    return {k: (x * 1e3 if isinstance(x, float) else x) for k, x in d.items()}


def ensure_dir(d):
    os.makedirs(os.path.join(d, "frames"), exist_ok=True)
    return d


def _tmp(d, name):
    return os.path.join(d, f".{name}.{os.getpid()}.tmp")


def write_json_atomic(d, name, obj):
    """Write DIR/name atomically: a temp file in DIR, then rename over it.  Returns the time just
    after the rename (unix s)."""
    tmp = _tmp(d, name)
    with open(tmp, "w") as f:
        json.dump(obj, f, separators=(",", ":"))
    out = os.path.join(d, name)
    os.replace(tmp, out)
    return time.time()


def write_keys(d, t, seq, keys):
    """keys.json for one key change.  `t` is the event's time, captured by the caller before any
    other work; returns the time just after keys.json is in place.  The same file as
    write_json_atomic, through raw os calls: a key press costs ~100 us here (tmpfs)."""
    tmp = _tmp(d, KEYS)
    body = ('{"t":%r,"seq":%d,"keys":[%s]}' % (t, seq, ",".join('"%s"' % k for k in sorted(keys)))).encode("ascii")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.write(fd, body)
    finally:
        os.close(fd)
    os.rename(tmp, os.path.join(d, KEYS))
    return time.time()


def read_keys(d):
    """The current keys.json, or None when there is none yet.  A reader never sees a half-written
    file because the writer renames; a file that vanishes between open and read (never happens with
    rename, but a cleaner may remove it) also gives None."""
    try:
        with open(os.path.join(d, KEYS), "rb") as f:
            b = f.read()
    except FileNotFoundError:
        return None
    try:
        o = json.loads(b)
    except ValueError:
        raise RuntimeError(f"{KEYS} is not valid JSON ({len(b)} bytes): a writer did not rename?")
    if not isinstance(o, dict) or "t" not in o or "seq" not in o or "keys" not in o:
        raise RuntimeError(f"{KEYS} lacks a field: {o!r}")
    o["keys"] = list(o["keys"])
    return o


def read_json_if_present(d, name):
    try:
        with open(os.path.join(d, name), "rb") as f:
            return json.loads(f.read())
    except (FileNotFoundError, ValueError):
        return None


def read_jsonl(path):
    """Every complete line of a jsonl file as a dict (an unfinished last line is skipped)."""
    out = []
    try:
        with open(path, "rb") as f:
            for line in f:
                if line.endswith(b"\n"):
                    try:
                        out.append(json.loads(line))
                    except ValueError:
                        pass
    except FileNotFoundError:
        pass
    return out


class FrameLog:
    """Incremental reader of frames.tsv.  poll() returns the new complete rows as
    (k, verified_t, event_t) in file order; a partial last line waits for its newline."""

    def __init__(self, d, skip_existing=True):
        self.path = os.path.join(d, FRAMES_TSV)
        self.off = 0
        self.skipped = 0
        if skip_existing:
            # start after the last complete line: a partial trailing line completes later
            try:
                with open(self.path, "rb") as f:
                    data = f.read()
            except FileNotFoundError:
                data = b""
            cut = data.rfind(b"\n")
            self.off = cut + 1
            self.skipped = data.count(b"\n")

    def _size(self):
        try:
            return os.stat(self.path).st_size
        except FileNotFoundError:
            return 0

    def _count_lines(self):
        try:
            with open(self.path, "rb") as f:
                return sum(1 for ln in f if ln.endswith(b"\n"))
        except FileNotFoundError:
            return 0

    def poll(self):
        """New rows; [] when there are none.  Never raises for a missing file."""
        n = self._size()
        if n == self.off:
            return []
        if n < self.off:  # rewritten (a new session in the same directory): start over
            self.off = 0
        rows = []
        with open(self.path, "rb") as f:
            f.seek(self.off)
            data = f.read()
        cut = data.rfind(b"\n")
        if cut < 0:
            return []
        self.off += cut + 1
        for ln in data[:cut].split(b"\n"):
            p = ln.decode("ascii", "replace").split("\t")
            if len(p) < 3:
                continue
            rows.append((int(p[0]), float(p[1]), float(p[2])))
        return rows


def append_tsv(d, k, verified_t, event_t):
    with open(os.path.join(d, FRAMES_TSV), "a") as f:
        f.write(f"{k}\t{verified_t!r}\t{event_t!r}\n")
        f.flush()


def append_jsonl(d, name, obj):
    with open(os.path.join(d, name), "a") as f:
        f.write(json.dumps(obj, separators=(",", ":")) + "\n")
        f.flush()


def write_raw_atomic(d, k, data):
    tmp = _tmp(d, f"f{k}.raw")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, os.path.join(d, "frames", f"f{k}.raw"))


def read_raw(d, k, size, timeout=0.05):
    """frames/f<k>.raw, or None.  Waits up to `timeout` s for the file to hold `size` bytes (a driver
    that writes the raw file in place and the tsv line first would otherwise be read short)."""
    p = os.path.join(d, "frames", f"f{k}.raw")
    t0 = time.time()
    while True:
        try:
            with open(p, "rb") as f:
                b = f.read()
        except FileNotFoundError:
            b = None
        if b is not None and len(b) == size:
            return b
        if time.time() - t0 > timeout:
            return None
        time.sleep(0.0005)


def wait_info(d, timeout=None, every=0.002):
    """Block until info.json exists; returns the dict or None on timeout."""
    t0 = time.time()
    while True:
        o = read_json_if_present(d, INFO)
        if o is not None and "w" in o and "h" in o:
            return o
        if timeout is not None and time.time() - t0 > timeout:
            return None
        time.sleep(every)
