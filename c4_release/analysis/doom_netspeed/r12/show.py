"""(round 12) one line per result json: fps, exactness, hash, loop profile.  *[draft -- AI-written, pending review]*"""
import json
import sys

for p in sys.argv[1:]:
    r = json.load(open(p))
    if "verified_fps_frames_after_first" in r:
        es = r.get("ev_stats") or {}
        print(p.split("/")[-1], "fps", round(r["verified_fps_frames_after_first"], 3), "frames_equal", r.get("frames_equal"),
              "exact", r.get("exact"), "hash", (r.get("stream_sha256") or "")[:16])
        print("   loop_prof", r.get("loop_prof"))
        print("   host", r.get("host_stats"), "host_s", r.get("host_s"), "gpu_s", r.get("gpu_s"), "wall_s", r.get("wall_s"))
        print("   ev", {k: v for k, v in es.items() if any(x in k for x in ("v14", "merge", "safe", "dense", "lazy", "rollb", "prof12"))})
    else:
        keys = [k for k in r if any(x in k for x in ("fps", "accept", "seam", "wall", "frames", "exact"))]
        print(p.split("/")[-1], {k: r[k] for k in keys if not isinstance(r[k], (list, dict)) or len(str(r[k])) < 300})
