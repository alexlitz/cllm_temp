#!/usr/bin/env python3
"""ref_summary.py LOG OUT [IMAGE_SHA] [KEYS]  -- the per-frame lines of an `e1m1_faithful ref` log (a finished or a
running one) as a compact record: frames [{k, sha256}], the input rows used at every 1,000th frame, the first frame at
which fewer than MARGIN rows are left (none = the life outlasts the log), distinct frames per 1,000.
*[draft -- AI-written, pending review]*"""
import json
import sys

RESERVED, MARGIN = 2097151, 131072
a = []
for ln in open(sys.argv[1]):
    if ln.startswith('{"frame"'):
        try:
            a.append(json.loads(ln))
        except ValueError:
            pass
assert all(x["frame"] == i for i, x in enumerate(a))
rows = [x["n_input"] for x in a]
full = next((i for i, r in enumerate(rows) if RESERVED - r < MARGIN), None)
out = dict(what="frame reference (frref): one machine life, per-frame sha256 and input rows",
           image_sha256=sys.argv[3] if len(sys.argv) > 3 else None, keys=sys.argv[4] if len(sys.argv) > 4 else None,
           frames_run=len(a) - 1, reserved_rows=RESERVED, rows_at_frame0=rows[0], rows_at_end=rows[-1],
           left_at_end=RESERVED - rows[-1], first_frame_with_less_than_margin_left=full, margin=MARGIN,
           rows_at={str(k): rows[k] for k in sorted(set(list(range(0, len(a), 1000)) + [len(a) - 1]))},
           rows_per_frame_last_10000=round((rows[-1] - rows[-10001]) / 10000, 3) if len(a) > 10001 else None,
           distinct_frames=len({x["sha256"] for x in a}),
           distinct_per_1000=[len({x["sha256"] for x in a[i:i + 1000]}) for i in range(0, len(a), 1000)],
           steps=a[-1]["detected_at_step"], steps_per_frame=round((a[-1]["detected_at_step"] - a[0]["detected_at_step"]) / (len(a) - 1)),
           frames=[dict(k=x["frame"], sha256=x["sha256"]) for x in a])
json.dump(out, open(sys.argv[2], "w"))
print({k: v for k, v in out.items() if k not in ("frames", "rows_at", "distinct_per_1000")})
