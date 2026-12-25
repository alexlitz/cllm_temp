"""CPU replay of a key log on a named image: the frame list verify_one --want takes.

From c4_release: python -m analysis.doom_netspeed.session_reference --image sl3 --keys K.bin --frames 63000 --out ref.json
No GPU and no network. One uninterrupted execution on the frame reference VM, nothing reset or reloaded.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

from .verify_one import OTHER, IMAGES, image_file, load_want


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", choices=[*IMAGES, *OTHER], required=True)
    p.add_argument("--keys", required=True, help="key log file, or a name such as walk_7")
    p.add_argument("--frames", type=int, required=True)
    p.add_argument("--check", type=Path, nargs="*", default=[], help="earlier frame lists to compare with")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    from c4_min.minparam_frames import e1m1_faithful as ef
    image, sha = image_file(a.image)
    start = time.monotonic()

    def progress(line):
        k = json.loads(line)["frame"]
        if k % 1000 == 0:
            print(json.dumps(dict(frame=k, seconds=round(time.monotonic()-start, 1))), flush=True)

    ref = ef.reference(frames=a.frames, keys=a.keys, img=image, expect=sha, compact=True, planar="word",
                       want=None, log=progress)
    frames = [dict(frame=x["frame"], sha256=x["sha256"], detected_at_step=x["detected_at_step"],
                   n_input=x["n_input"]) for x in ref["frames"][:a.frames]]
    if len(frames) != a.frames or any(x["frame"] != k for k, x in enumerate(frames)):
        raise RuntimeError("incomplete replay")
    checks = {}
    for path in a.check:
        other = load_want(path)[0]
        common = [x for x in frames if x["frame"] in other]
        checks[path.name] = dict(compared=len(common),
                                 equal=sum(other[x["frame"]] == x["sha256"] for x in common))
        if checks[path.name]["equal"] != len(common):
            raise RuntimeError(f"replay differs from {path}")
    keys = Path(a.keys)
    result = dict(image=a.image, image_sha256=ref["program"]["image_sha256"],
                  translation_sha256=ref["program"]["translation_sha256"], keys=str(a.keys),
                  keys_sha256=hashlib.sha256(keys.read_bytes()).hexdigest() if keys.exists() else None,
                  n_frames=len(frames), unique_hashes=len({x["sha256"] for x in frames}),
                  steps=frames[-1]["detected_at_step"], input_rows=frames[-1]["n_input"],
                  reserved_input_rows=ref["reserved_input_rows"], checks=checks,
                  wall_s=round(time.monotonic()-start, 1), frames=frames)
    a.out.write_text(json.dumps(result))
    print(json.dumps({k: v for k, v in result.items() if k != "frames"}), flush=True)


if __name__ == "__main__":
    main()
