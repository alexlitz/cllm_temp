#!/usr/bin/env python3
"""extract_aug8_tree.py -- W-D helper: extract the Aug-8 c4_min/src/examples
subtrees (the e2e harness's own era) from the DRAWPATCH dangling commit into
job-scratch, so the composed GPU pipeline can be attempted against its native
dependency tree (HEAD has since removed nibble_pure_forward).  Analysis-only."""
import io
import os
import subprocess
import tarfile

REV = "e33d30231f53091c87cafee9ac528bcef8ff58db"
WT_ROOT = "/home/alexlitz/Documents/misc/c4_release/.claude/worktrees/agent-aa58a9bfd5dd34353"
DST = os.environ.get("W_D_AUG8", "/home/alexlitz/.claude/jobs/89327063/tmp/wd/aug8_root")


def main():
    os.makedirs(DST, exist_ok=True)
    for sub in ("c4_min", "src", "examples"):
        r = subprocess.run(["git", "archive", "--format=tar", f"{REV}:c4_release/{sub}"],
                           capture_output=True, cwd=WT_ROOT)
        print(sub, "rc", r.returncode, "bytes", len(r.stdout),
              r.stderr.decode()[:80])
        if r.returncode == 0 and r.stdout:
            tf = tarfile.open(fileobj=io.BytesIO(r.stdout))
            os.makedirs(f"{DST}/{sub}", exist_ok=True)
            tf.extractall(f"{DST}/{sub}", filter="data")
    print("c4_min files:", len(os.listdir(DST + "/c4_min")))
    for probe in ("doom_drawpatch.py", "nibble_pure_forward.py",
                  "verify_drawpatch_onvm.py"):
        print(" ", probe, os.path.exists(DST + "/c4_min/" + probe))


if __name__ == "__main__":
    main()
