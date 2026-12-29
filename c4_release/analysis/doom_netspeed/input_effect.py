"""Replay a verified live trace. Find when each batch first changes a frame hash."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from c4_min.minparam_frames import e1m1_faithful as ef
from c4_min.minparam_frames.doom_e1m1 import BatchPending
from c4_min.minparam_frames.frame_gate import GatedBatches
from .verify_one import IMAGES, OTHER, image_file


def advance(ref, buf):
    count = len(ref.tool.frames)
    while len(ref.tool.frames) == count:
        if ref.run(1 << 20, buf)[2]:
            raise RuntimeError("unexpected halt")
    return ref.tool.frames[-1]


def fork_before_read(baseline, alternate, buf, index):
    """In fresh mode the returned bytes are already in VM memory after the READ."""
    replay = baseline.tool.script
    baseline.tool.script = GatedBatches()
    try:
        advance(baseline, buf)
    except BatchPending as wait:
        if wait.k != index or len(replay(index)) <= 2:
            raise RuntimeError(f"input alignment failed at batch {index}")
    else:
        raise RuntimeError(f"missed READ of batch {index}")
    finally:
        baseline.tool.script = replay
    alternate.load(baseline.state())
    alternate.tool.script = lambda i: b"\xff\x00" if i == index else replay(i)
    if advance(alternate, buf) != advance(baseline, buf):
        raise RuntimeError(f"batch {index} changed a frame printed before its READ")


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
    fresh = baseline.tool.fresh = alternate.tool.fresh = v.get("fresh_input", False)
    buf = np.empty(35*(1 << 20)+1, np.uint16)
    rows = []
    for k, frame in enumerate(fr):
        if fresh and frame.get("event_pairs"):
            fork_before_read(baseline, alternate, buf, k+1)
        else:
            advance(baseline, buf)
        if baseline.tool.frames[-1] != frame["sha256"] or frame["k"] != k:
            raise RuntimeError(f"reference drift at {k}")
        if not frame.get("event_pairs"):
            continue
        if not fresh:
            batch = baseline.tool.script(k+1)
            if not baseline.tool.pending.endswith(batch) or len(batch) <= 2:
                raise RuntimeError(f"input alignment failed at {k}")
            alternate.load(baseline.state())
            # The old rule still has the entire batch in pending.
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
