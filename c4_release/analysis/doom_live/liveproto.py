"""The directory protocol between the live front-end and the driver (GPU pipeline, mock or adapter).

*[draft -- AI-written, pending review]*

A session directory DIR (default `/dev/shm/llmvm_live/<session>`).

  front-end WRITES  keys.json     atomically (temp file in DIR, rename over it) on every key change:
                                  {"t": unix s of the key event, "seq": int, increasing, "keys": [names held]}
  front-end READS   info.json     {"w": .., "h": .., "image": .., "ev": ..}
                    frames/f<k>.raw   w*h*3 bytes, written when game frame k is verified; the driver keeps
                                  the newest KEEP_RAW (256) only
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
DRAFTS_TSV = "drafts.tsv"         # opt-in: frames drawn before they are checked (frames/d<k>.raw)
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

    def __init__(self, d, skip_existing=True, name=FRAMES_TSV):
        self.path = os.path.join(d, name)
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


KEEP_RAW = 256  # raw frame files a driver keeps in DIR/frames (the newest ones); the GPU driver's value


def write_raw_atomic(d, k, data, keep=KEEP_RAW):
    """frames/f<k>.raw via a temp file + rename; then frame k - keep is removed, so a session holds
    at most `keep` raw frames (192 KB each: 256 = 49 MB) however long it runs.  keep = 0 keeps
    every frame (1 GB per 3 minutes at 30 fps on the RAM disk: only for short tests).  The
    front-end shows a frame within milliseconds of its frames.tsv line; one that is more than
    `keep` frames behind finds the file gone and counts a raw error."""
    tmp = _tmp(d, f"f{k}.raw")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, os.path.join(d, "frames", f"f{k}.raw"))
    if keep and k - keep >= 0:
        try:
            os.unlink(os.path.join(d, "frames", f"f{k - keep}.raw"))
        except FileNotFoundError:
            pass


def read_raw(d, k, size, timeout=0.5, kind="f"):
    """frames/f<k>.raw, or None.  Waits up to `timeout` s for the file to hold `size` bytes (a driver
    that writes the tsv line first, as the GPU driver does, would otherwise be read too early; 50 ms was too short on a loaded box)."""
    p = os.path.join(d, "frames", f"{kind}{k}.raw")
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


# ---------------------------------------------------------------- resources over a session
def rss_kb(pid="self"):
    """VmRSS / VmHWM (kB) of a process from /proc; {} when it is gone."""
    out = {}
    try:
        with open(f"/proc/{pid}/status") as f:
            for ln in f:
                if ln.startswith(("VmRSS", "VmHWM")):
                    out[ln.split(":")[0]] = int(ln.split()[1])
    except OSError:
        pass
    return out


def fs_used_kb(path):
    """kB used on the file system holding `path` (the shared RAM disk for a session directory)."""
    try:
        v = os.statvfs(path)
        return (v.f_blocks - v.f_bfree) * v.f_frsize // 1024
    except OSError:
        return None


class ResourceLog:
    """One line per `every` seconds in DIR/<name>: t, RSS kB of this process, kB used on DIR's file
    system, a counter (frames so far).  The series is what shows a drift; start / end alone
    cannot tell a warm-up from a leak, and an RSS read after the final accounting includes it."""

    def __init__(self, d, name, every=1.0):
        self.d, self.every, self.next_t = d, every, 0.0
        self.f = open(os.path.join(d, name), "a")

    def maybe(self, now, count=0):
        if now < self.next_t:
            return
        self.next_t = now + self.every
        self.f.write(f"{now:.3f}\t{rss_kb().get('VmRSS', 0)}\t{fs_used_kb(self.d) or 0}\t{count}\n")
        self.f.flush()


def read_resource_log(path):
    """[(t, rss_kb, fs_used_kb, count)] of a ResourceLog file ([] when absent)."""
    out = []
    try:
        for ln in open(path):
            p = ln.split("\t")
            if len(p) >= 4 and ln.endswith("\n"):
                out.append((float(p[0]), int(p[1]), int(p[2]), int(p[3])))
    except FileNotFoundError:
        pass
    return out


def drift(series, settle_s=10.0):
    """Start / end / min / max of a (t, value) series and its least-squares slope per minute over
    the samples after the first `settle_s` seconds (imports, the first frames and the allocator's
    warm-up are in the first seconds).  None for fewer than 3 samples after the settling time."""
    if not series:
        return None
    t0 = series[0][0]
    v = [x for _, x in series]
    o = {"n": len(series), "seconds": series[-1][0] - t0, "start": v[0], "end": v[-1], "min": min(v), "max": max(v),
         "settle_s": settle_s, "after_settle": None, "slope_per_min": None}
    late = [(t - t0, x) for t, x in series if t - t0 >= settle_s]
    if len(late) >= 3:
        n = len(late)
        mt, mx = sum(t for t, _ in late) / n, sum(x for _, x in late) / n
        den = sum((t - mt) ** 2 for t, _ in late)
        o["after_settle"] = late[0][1]
        o["slope_per_min"] = (sum((t - mt) * (x - mx) for t, x in late) / den * 60.0) if den > 0 else None
    return o
