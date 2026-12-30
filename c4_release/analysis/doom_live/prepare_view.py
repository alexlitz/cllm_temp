"""Build one private, alternate-viewport sl3 image and its caches. Run from c4_release.
*[draft, AI-written, pending review]*
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

SL = Path("analysis/doom_session_length")
BASE = SL / "images/sl3.c4img"
SOURCE = Path("analysis/doom_steps_opt/images/doom_fidelity.c")
SETTING = "defaults[(27) * (5) + 2] = 9;"


def check_image(original, image, blocks):
    if blocks not in (3, 5, 11) or len(original) != len(image):
        raise ValueError("unexpected preset or image length")
    changes = [(a, b) for a, b in zip(original, image) if a != b]
    if changes != [(9, blocks)]:
        raise ValueError("expected just the screenblocks setting to change")


def prepare(root, blocks, jobs):
    os.environ.update(CUDA_VISIBLE_DEVICES="", FRREF_CACHE=str(root / "cache"), FD_BUILD_TMP=str(root))
    from analysis.doom_steps_opt.build import screens0
    from c4_min.minparam_frames import e1m1_faithful as frames, gen_fastpass

    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    name = f"view{blocks}"
    src = root / f"{name}.c"
    img = root / f"{name}.c4img"
    ck = root / f"refck_{name}"
    prefix = root / f"prefix_{name}.pkl"
    if any(p.exists() for p in (img, src, ck, prefix)):
        raise FileExistsError("Use a fresh output directory for this preset")
    hot = json.loads(BASE.with_suffix(".c4img.json").read_text())["hot"]
    text = SOURCE.read_text()
    if text.count(SETTING) != 1:
        raise ValueError("missing or ambiguous screenblocks default")
    src.write_text(text.replace(SETTING, SETTING.replace("= 9", f"= {blocks}")))
    subprocess.run([sys.executable, SL / "build_sl.py", "--src", src, "--hot", ",".join(hot),
                    "--opt", "3", "--out", img], check=True)
    data = img.read_bytes()
    check_image(BASE.read_bytes(), data, blocks)
    if f"fin1c={screens0(img)}" not in hot:
        raise ValueError("framebuffer moved")
    digest = sha256(data).hexdigest()
    ck.mkdir()
    ref = frames.reference(frames=32, keys="idle", img=img, expect=digest, compact=True,
                           planar="word", ckpt_dir=ck, log=lambda *args: None)
    (root / f"{name}.json").write_text(json.dumps(ref, indent=1))
    gen_fastpass.build(frames.load_program(img, digest, True), log=print, jobs=jobs)
    subprocess.run([sys.executable, "-m", "c4_min.minparam_frames.e1m1_faithful", "prefix",
                    "--kind", "fp32", "--img", img, "--expect", digest, "--compact", "--wordhex",
                    "--prefix-cache", prefix, "--out", prefix.with_suffix(".json")], check=True)
    print(name, digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("blocks", type=int, choices=[3, 5, 11])
    p.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    args = p.parse_args()
    prepare(args.root.resolve(), args.blocks, args.jobs)
