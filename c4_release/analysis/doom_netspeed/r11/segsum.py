"""(round 11) per-segment summary of a two-GPU run's segment results.  *[draft -- AI-written, pending review]*
    segsum.py DIR TAG..."""
import glob
import json
import sys

d = sys.argv[1]
for tag in sys.argv[2:]:
    for f in sorted(glob.glob(f"{d}/segments_*_{tag}_seg*.json")):
        j = json.load(open(f))
        fv = j["frames_verified"]
        t0, t1 = j.get("run_t_abs", [0, 0])
        print(tag, f.rsplit("_", 1)[-1], j["wall_s"], round(t0 % 1000, 2), round(t1 % 1000, 2), fv[0]["seg_wall_s"],
              fv[-1]["seg_wall_s"], len(fv), j["phase_s"], j["host_stats"]["hash_s"],
              {k: v for k, v in j["ev_stats"].items() if "v13_r" in k or "safe" in k}, j.get("loop_prof"))
