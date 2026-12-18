#!/usr/bin/env python3
"""Run the native linuxdoom build on a keys file; write per-frame sha256 (and optionally raw
frames) as JSON.  *[draft -- AI-written, pending review]*
  python3 run_native.py BIN WADDIR KEYS N OUT.json [--save A:B RAWDIR]"""
import hashlib, json, os, subprocess, sys, tempfile
binp, waddir, keys, n, out = sys.argv[1:6]
n = int(n)
save = None
if "--save" in sys.argv:
    i = sys.argv.index("--save"); a, b = map(int, sys.argv[i + 1].split(":")); save = (a, b, sys.argv[i + 2])
    os.makedirs(save[2], exist_ok=True)
home = tempfile.mkdtemp(prefix="doomhome_")
env = dict(os.environ, HOME=home, DOOM_KEYS=os.path.abspath(keys), DOOM_FRAMES=str(n))
env.pop("DOOMWADDIR", None)
# ASLR off: vanilla reads some bytes outside their objects (UB); with a randomised heap those
# bytes, and so a few pixels, would change from run to run
p = subprocess.Popen(["setarch", os.uname().machine, "-R", binp], cwd=waddir, env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
frames = []
log = []
for line in p.stdout:
    line = line.rstrip(b"\n")
    if len(line) >= 100000 and all(c in b"0123456789abcdef" for c in line[:64]):
        raw = bytes.fromhex(line.decode())
        k = len(frames)
        frames.append({"k": k, "sha256": hashlib.sha256(raw).hexdigest()})
        if save and save[0] <= k < save[1]:
            open(os.path.join(save[2], f"native_{k:05d}.bin"), "wb").write(raw)
    else:
        log.append(line.decode("latin-1")[:200])
rc = p.wait()
json.dump({"what": "native linuxdoom-1.10 (gcc -m32) + port harness rule, frame hashes",
           "rc": rc, "frames": frames, "stdout_text": log[-60:]}, open(out, "w"), indent=0)
print(f"native: {len(frames)} frames rc={rc} -> {out}")
