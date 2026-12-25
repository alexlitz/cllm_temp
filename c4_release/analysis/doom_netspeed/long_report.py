"""Compare every contiguous GPU segment against one continuous CPU walk_7 execution."""
import argparse
import json
import math
from pathlib import Path
from .verify_one import IMAGES, WALK


def require(ok, desc):
    if not ok:
        raise ValueError(desc)


def report(cpu, parts, count):
    require(len(cpu) == count, "CPU frame count")
    stats, service, late, hashes = [], [], [], set()
    first = last = None
    gaps = []
    total_ns = n = tokens = 0
    for r in parts:
        fr = r["frames_verified"]
        require(r["exact"] and r["first_bad"] is None and len(fr) >= 2, "token mismatch or short segment")
        require(r["image_sha256"] == IMAGES["f"][1] and r["fingerprint"] == "8b5d4fe1c21ba359"
                and r["keys"] == "walk_7" and r["evaluator"] == "v14", "unexpected benchmark")
        require(r["start_step"] == (cpu[n-1]["detected_at_step"]+1 if n else 0), "unexpected start step")
        require(r["seed"]["frames_before"] == n and bool(r["seed"].get("boot")) == (n == 0), "seed position")
        require(len(bytes.fromhex(r["stream_sha256"])) == 32, "missing stream digest")
        if first is None:
            first = fr[0]["ready_ns"]
        if last is not None:
            require(fr[0]["ready_ns"] > last, "overlap or incompatible clocks")
            gaps.append(round((fr[0]["ready_ns"]-last)/1e9, 3))
        last = fr[-1]["release_ns"]
        span = last-fr[0]["release_ns"]
        total_ns += span
        begin = n
        for j, f in enumerate(fr):
            require(n < count and f["k"] == cpu[n]["frame"] == n, f"out of order at {n}")
            require(f["sha256"] == cpu[n]["sha256"], f"hash mismatch at {n}")
            require(f["tokens"] == 35*(cpu[n]["detected_at_step"]-r["start_step"]), f"step mismatch at {n}")
            hashes.add(f["sha256"])
            if j:
                dt = f["ready_ns"]-fr[j-1]["release_ns"]
                require(dt > 0, "invalid frame interval")
                service.append(dt)
                late.append(f["ready_ns"]-f["deadline_ns"])
            n += 1
        require(fr[-1]["tokens"] == r["tokens"], "token count")
        tokens += r["tokens"]
        stats.append(dict(start=begin, end=n-1, frames=len(fr), tokens=r["tokens"],
                          stream_sha256=r["stream_sha256"], unique_hashes=len({f["sha256"] for f in fr}),
                          fps=round((len(fr)-1)*1e9/span, 3), seconds=round(span/1e9, 3),
                          missed=sum(f["ready_ns"]>f["deadline_ns"] for f in fr[1:])))
    require(n == count, "incomplete GPU coverage")
    service.sort()
    return dict(frames=n, unique_hashes=len(hashes), tokens=tokens, segments=stats,
                within_segment_fps=round(len(service)*1e9/total_ns,3), intervals=len(service),
                first_ready_to_last_release_fps=round((n-1)*1e9/(last-first),3),
                boundary_seconds=gaps,
                service_p99_ms=round(service[math.ceil(.99*len(service))-1]/1e6,3),
                missed=sum(x>0 for x in late), worst_late_ms=round(max(0,max(late))/1e6,3))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("parts", nargs="+")
    p.add_argument("--frames", type=int, default=50000)
    a = p.parse_args()
    with (a.run/"cpu.jsonl").open() as f:
        cpu = [json.loads(next(f)) for _ in range(a.frames)]
    for k, frame in enumerate(json.loads(WALK.read_text())["frames"][:a.frames]):
        require(cpu[k]["sha256"] == frame["sha256"], f"published hash mismatch at {k}")
    result = report(cpu, (json.loads((a.run/name/"result.json").read_text()) for name in a.parts), a.frames)
    text = json.dumps(result, indent=2)
    (a.run/f"verified-{a.frames}.json").write_text(text+"\n")
    print(text)


if __name__ == "__main__":
    main()
