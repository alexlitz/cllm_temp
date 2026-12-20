"""Compare an unseeded (boot) frame run with the seeded run of the same key trace, frame by frame.

The seeded run counts tokens from step S0 = start_step (the step after the frame-0 checkpoint); the boot run counts
from step 0. A frame k detected at the same reference step in both runs has
    boot_tokens(k) == seeded_tokens(k) + 35 * S0.
Usage: python compare_unseeded_seeded.py BOOT.json SEEDED.json [REFVM.json]
"""
import json
import sys

F = 35


def main():
    boot = json.load(open(sys.argv[1]))
    seed = json.load(open(sys.argv[2]))
    ref = None
    if len(sys.argv) > 3:
        j = json.load(open(sys.argv[3]))
        ref = {int(x["k"]): x["sha256"] for x in (j["frames"] if isinstance(j, dict) else j)}
    off = F * seed["start_step"]
    sb = {f["k"]: f for f in seed["frames_verified"]}
    n = same_sha = same_pos = ref_eq = 0
    bad = []
    for f in boot["frames_verified"]:
        k = f["k"]
        if ref is not None and ref.get(k) == f["sha256"]:
            ref_eq += 1
        if k not in sb:
            continue
        n += 1
        s = sb[k]
        a = s["sha256"] == f["sha256"]
        b = s["tokens"] + off == f["tokens"]
        same_sha += a
        same_pos += b
        if not (a and b):
            bad.append(k)
    out = dict(boot_frames=len(boot["frames_verified"]), boot_exact=boot["exact"],
               boot_frames_eq_refvm=ref_eq if ref is not None else None,
               compared_with_seeded=n, same_sha=same_sha, same_token_position=same_pos, differing=bad,
               seeded_start_step=seed["start_step"], token_offset=off)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
