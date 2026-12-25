"""Run one contiguous segment of a longer walk_7 verification."""
import argparse
import gc
import json
import os
from pathlib import Path
import time
from .verify_one import DATA, IMAGES, configure


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("start", type=int)
    p.add_argument("stop", type=int)
    p.add_argument("--hz", type=float, default=35.)
    p.add_argument("--label", default="")
    a = p.parse_args()
    if a.start < 0 or a.stop <= a.start or a.hz < 0:
        p.error("expected nonnegative start and rate, positive segment length")
    t = time.monotonic()
    a.push = a.sample = a.stdin = False
    env = configure(a)
    from c4_min.minparam_frames import e1m1_faithful as ef, fastdraft
    out = a.run/f"part-{a.start}-{a.stop}{a.label}"
    out.mkdir(exist_ok=False)
    seed = a.run/f"seed-{a.start}.pkl" if a.start else "boot"
    name, sha = IMAGES["f"]
    os.environ["NS12_WORDS_ARR"] = "1"
    try:
        r = ef.gpu("fp32", seed, out, dev="cuda:0", chunk=16_800_000,
                   evaluator="v14", pipe=True, want=None, ckpt_every=float("inf"),
                   img=DATA/"images"/(name+".c4img"), expect=sha, compact=True,
                   keys="walk_7", planar="word", frames=a.stop-a.start,
                   prefix_cache=a.run/"prefix.pkl")
    finally:
        gc.collect()
        fastdraft.unlink_slot_pool()
    frames = r["frames_verified"]
    if not (r["exact"] and r["fingerprint"]=="8b5d4fe1c21ba359" and r["image_sha256"]==sha
            and len(frames)==a.stop-a.start and all(f["k"]==a.start+i for i,f in enumerate(frames))):
        raise RuntimeError("segment verification failed")
    print(json.dumps(dict(env=env, start=a.start, stop=a.stop, wall=time.monotonic()-t)))


if __name__=="__main__":
    main()
