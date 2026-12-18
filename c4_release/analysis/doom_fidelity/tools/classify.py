#!/usr/bin/env python3
"""classify.py TRACE N IMAGE OUT.json -- frames of IMAGE (reference VM) vs native linuxdoom on
keys_TRACE.bin for N frames; every differing frame is classified:
  UB   every differing pixel is a pixel where native read a texel outside the cached block
       (build_ubcheck.sh probe): vanilla undefined behaviour, allocator-dependent
  DIFF anything else (a real behavioural difference)
*[draft -- AI-written, pending review]*"""
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
H = Path(__file__).resolve().parents[1]
W = "/home/alexlitz/Documents/misc/c4_doom/id_port"
trace, n, img, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
keys = H / "results" / f"keys_{trace}.bin"
tmp = Path(tempfile.mkdtemp(prefix="fidcls_"))
try:
    subprocess.run([sys.executable, str(H / "tools/run_native.py"), "/tmp/doom_fid_native/linuxdoom_native", W,
                    str(keys), str(n), str(tmp / "nat.json")], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([str(H / "tools/run_port.sh"), img, str(keys), str(n), str(tmp / "port.json")], check=True,
                   stdout=subprocess.DEVNULL)
    a = json.load(open(tmp / "nat.json"))["frames"]; b = json.load(open(tmp / "port.json"))["frames"]
    m = min(len(a), len(b))
    diff = [i for i in range(m) if a[i]["sha256"] != b[i]["sha256"]]
    res = {"trace": trace, "frames": n, "compared": m, "equal": m - len(diff), "differing": len(diff),
           "port_frames": len(b), "native_frames": len(a), "classes": {}}
    if diff:
        env = dict(os.environ, HOME=str(tmp), DOOM_KEYS=str(keys), DOOM_FRAMES=str(max(diff) + 1),
                   FID_UBLOG=str(tmp / "ub.txt"))
        subprocess.run(["setarch", os.uname().machine, "-R", "/tmp/doom_fid_native/linuxdoom_ubcheck"], cwd=W, env=env, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
        ub = {}
        if (tmp / "ub.txt").exists():
            for line in open(tmp / "ub.txt"):
                f, x, y = map(int, line.split()); ub.setdefault(f, set()).add((x, y))
        lo, hi = min(diff), max(diff) + 1
        subprocess.run([sys.executable, str(H / "tools/run_native.py"), "/tmp/doom_fid_native/linuxdoom_native", W,
                        str(keys), str(hi), str(tmp / "n2.json"), "--save", f"{lo}:{hi}", str(tmp / "fn")],
                       check=True, stdout=subprocess.DEVNULL)
        subprocess.run([str(H / "tools/run_port.sh"), img, str(keys), str(hi), str(tmp / "p2.json"),
                        str(tmp / "fp"), str(lo), str(hi)], check=True, stdout=subprocess.DEVNULL)
        for k in diff:
            fa = (tmp / "fn" / f"native_{k:05d}.bin").read_bytes(); fb = (tmp / "fp" / f"port_{k:05d}.bin").read_bytes()
            px = {(i % 320, i // 320) for i in range(64000) if fa[i] != fb[i]}
            cls = "UB" if px and px <= ub.get(k, set()) else "DIFF"
            res["classes"][k] = {"class": cls, "pixels": len(px), "ub_pixels": len(ub.get(k, set()))}
    res["ub_frames"] = sum(1 for v in res["classes"].values() if v["class"] == "UB")
    res["diff_frames"] = sum(1 for v in res["classes"].values() if v["class"] == "DIFF")
    json.dump(res, open(out, "w"), indent=1)
    print(f"{trace}: {res['equal']}/{m} equal, {res['ub_frames']} UB-only, {res['diff_frames']} other; "
          f"first other: {min((k for k, v in res['classes'].items() if v['class'] == 'DIFF'), default=None)}")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
