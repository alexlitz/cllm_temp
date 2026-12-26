"""Sustained-play statistics of a frame-time series (one implementation for the front-end's
displayed frames and for the driver's / mock's verified frames, so the two can be reconciled).

*[draft -- AI-written, pending review]*

`frame_series(times, ...)` takes the times (unix s) at which frames were DISPLAYED (front-end) or
VERIFIED (driver) and returns:

  frames, session_s
  fps_whole_session        frames displayed per second from the first to the last displayed frame
  fps_excluding_first_s    the same over the frames displayed at >= first + exclude_first_s (1 s)
  per_second               fps in each second after the first frame (frames displayed in the
                           second; the last entry is over its partial second)
  windows_30s              fps per 30 s window: series, first, last, worst (and its index)
  frame_time_ms            the time between consecutive displayed frames: mean / p50 / p95 / p99 / max
  fps_1pct_low             the mean fps over the worst 1 % of frames (1 / mean of the largest
                           ceil(1 % ) frame times)
  stalls                   gaps between consecutive displayed frames over 100 ms / 250 ms / 1 s,
                           the largest gap (ms) and after which frame

Reconciliation with the driver's report: the front-end shows a frame only after the driver
verified it, in order, so the displayed fps can only be lower than the verified fps; the
difference is the front-end's cost (poll interval + read + blit), reported as display_lag_ms.
"""
import math

import liveproto as lp

STALL_THRESHOLDS_S = (0.100, 0.250, 1.0)


def _buckets(times, t0, size, end):
    """fps per bucket of `size` seconds from t0: frames in [t0 + i*size, t0 + (i+1)*size).  A full
    bucket is frames / size; the final partial bucket is the rate over its own frames' extent
    ((count - 1) / (last - first)), since frames / sliver is biased at the edges."""
    out = []
    i = 0
    j = 0
    n = len(times)
    while t0 + i * size < end - 1e-9:
        lo, hi = t0 + i * size, t0 + (i + 1) * size
        while j < n and times[j] < lo:
            j += 1
        c, k = 0, j
        while k < n and times[k] < hi:
            c += 1
            k += 1
        if hi <= end:
            out.append(c / size)
        elif c >= 2 and times[k - 1] > times[j]:
            out.append((c - 1) / (times[k - 1] - times[j]))
        else:
            out.append(None)
        i += 1
    return out


def frame_series(times, exclude_first_s=1.0, window_s=30.0):
    d = sorted(times)
    n = len(d)
    s = {"frames": n, "exclude_first_s": exclude_first_s, "window_s": window_s}
    if n < 2:
        s.update(session_s=None, fps_whole_session=None, fps_excluding_first_s=None, per_second=[], windows_30s={"series": [], "first": None, "last": None, "worst": None, "worst_index": None},
                 frame_time_ms=lp.stats_ms([]), fps_1pct_low=None,
                 stalls={">100ms": 0, ">250ms": 0, ">1s": 0, "largest_ms": None, "largest_after_frame": None})
        return s
    t0, t1 = d[0], d[-1]
    gaps = [d[i] - d[i - 1] for i in range(1, n)]
    s["session_s"] = t1 - t0
    s["fps_whole_session"] = (n - 1) / (t1 - t0)
    after = [x for x in d if x >= t0 + exclude_first_s]
    s["fps_excluding_first_s"] = ((len(after) - 1) / (after[-1] - after[0])) if len(after) >= 2 and after[-1] > after[0] else None
    s["frames_after_first_s"] = len(after)
    per_sec = _buckets(d, t0, 1.0, t1 + 1e-9)
    s["per_second"] = per_sec
    w = _buckets(d, t0, window_s, t1 + 1e-9)
    wv = [(i, x) for i, x in enumerate(w) if x is not None]
    wi = min(wv, key=lambda p: p[1]) if wv else (None, None)
    # `last` = the last window with a value (a final sliver shorter than 50 ms is None in the series)
    s["windows_30s"] = {"series": w, "first": wv[0][1] if wv else None, "last": wv[-1][1] if wv else None, "worst": wi[1], "worst_index": wi[0]}
    ft = lp.stats_ms(gaps)
    s["frame_time_ms"] = {k: ft[k] for k in ("mean", "min", "p50", "p95", "p99", "max")}
    sg = sorted(gaps, reverse=True)
    k = max(1, int(math.ceil(0.01 * len(sg))))
    s["fps_1pct_low"] = 1.0 / (sum(sg[:k]) / k)
    s["frames_in_1pct"] = k
    big = max(range(len(gaps)), key=lambda i: gaps[i])
    s["stalls"] = {"over_100ms": sum(1 for g in gaps if g > 0.100), "over_250ms": sum(1 for g in gaps if g > 0.250),
                   "over_1s": sum(1 for g in gaps if g > 1.0), "largest_ms": gaps[big] * 1e3,
                   "largest_after_frame_index": big + 1}
    return s


def human(s, prefix="  "):
    """The printed form of a frame_series dict (and of the front-end's extra fields)."""
    ft, st, w = s["frame_time_ms"], s["stalls"], s["windows_30s"]
    f = lambda x, n=2: ("%" + ".%df" % n) % x if isinstance(x, (int, float)) else "-"
    lines = [
        f"{prefix}sustained: {s['frames']} frames over {f(s.get('session_s'), 1)} s: {f(s.get('fps_whole_session'), 3)} fps whole session, "
        f"{f(s.get('fps_excluding_first_s'), 3)} fps excluding the first {s.get('exclude_first_s', 1)} s",
        f"{prefix}per-second fps: {len(s['per_second'])} s; 30 s windows: first {f(w['first'])}, last {f(w['last'])}, worst {f(w['worst'])} (window {w['worst_index']}, {len(w['series'])} windows)",
        f"{prefix}display-frame time ms: mean {f(ft['mean'])}, p50 {f(ft['p50'])}, p95 {f(ft['p95'])}, p99 {f(ft['p99'])}, max {f(ft['max'])}; 1 % low {f(s.get('fps_1pct_low'), 2)} fps (worst {s.get('frames_in_1pct')} frames)",
        f"{prefix}stalls between consecutive frames: > 100 ms {st['over_100ms']}, > 250 ms {st['over_250ms']}, > 1 s {st['over_1s']}; largest gap {f(st['largest_ms'], 1)} ms",
    ]
    return "\n".join(lines)
