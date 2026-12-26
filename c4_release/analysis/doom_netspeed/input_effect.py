"""Replay a verified live trace. Find when each batch first changes a frame hash."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from c4_min.minparam_frames import e1m1_faithful as ef
from .verify_one import IMAGES, OTHER, image_file


def advance(ref, buf):
    count = len(ref.tool.frames)
    while len(ref.tool.frames) == count:
        if ref.run(1 << 20, buf)[2]:
            raise RuntimeError("unexpected halt")
    return ref.tool.frames[-1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--window", type=int, default=6)
    a = p.parse_args()
    if a.window < 1:
        p.error("positive window required")
    print(json.dumps(measure(a.run, a.window)))


def measure(run, window=6):
    r = json.loads((run/"result.json").read_text())
    v = json.loads((run/"verified.json").read_text())
    fr = r["frames_verified"]
    if not r["exact"] or not r["seed"]["boot"] or v["frames_equal"] != len(fr):
        raise RuntimeError("requires verified boot run")
    image, sha = next(x for x in map(image_file, [*IMAGES, *OTHER]) if x[1] == r["image_sha256"])
    prog = ef.load_program(image, sha, True)
    keys = run/"input.bin"
    baseline, alternate = [ef.FastRef(prog, ef.make_tool(keys, "word")) for _ in range(2)]
    buf = np.empty(35*(1 << 20)+1, np.uint16)
    rows = []
    for k, frame in enumerate(fr):
        if advance(baseline, buf) != frame["sha256"] or frame["k"] != k:
            raise RuntimeError(f"reference drift at {k}")
        if not frame.get("event_pairs"):
            continue
        batch = baseline.tool.script(k+1)
        if not baseline.tool.pending.endswith(batch) or len(batch) <= 2:
            raise RuntimeError(f"input alignment failed at {k}")
        alternate.load(baseline.state())
        # Omit only the selected events, retaining the terminator, older pending
        # bytes and every later input from the recorded sequence.
        alternate.tool.pending[-len(batch):] = b"\xff\x00"
        row = dict(sample_frame=k, compared=0, first_difference=None)
        for j in range(k+1, min(k+1+window, len(fr))):
            row["compared"] += 1
            if advance(alternate, buf) != fr[j]["sha256"]:
                row.update(first_difference=j, frames=j-k,
                           ms=(fr[j]["ready_ns"]-frame["received_ns"])/1e6)
                break
        rows.append(row)
    delays = sorted(x["ms"] for x in rows if x["first_difference"] is not None)
    summary = dict(batches=len(rows), changed=len(delays), window=window,
                   no_change=sum(x["first_difference"] is None and x["compared"] == window for x in rows),
                   truncated=sum(x["first_difference"] is None and x["compared"] < window for x in rows),
                   frame_counts=dict(Counter(x["frames"] for x in rows if "frames" in x)))
    if delays:
        for q in (50,95,99):
            summary[f"sample_to_difference_p{q}_ms"] = round(delays[math.ceil(len(delays)*q/100)-1], 3)
    (run/"effect.json").write_text(json.dumps(dict(summary=summary, rows=rows), indent=2))
    return summary


if __name__ == "__main__":
    main()
