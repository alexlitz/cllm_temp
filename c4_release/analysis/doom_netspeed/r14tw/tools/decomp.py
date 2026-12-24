"""decomp.py: every two-GPU run's decode span decomposed per segment: run_t_abs span, stagger of the run start against the
earlier worker, time to the first chunk / first frame, steady rate (frames after the first), time of the last frame, the tail
after the loop, the seam computation, the seed phase; the tool-level decode-span and with-start-up fps; and (this window) the
GPU state per device from the sampler.  usage: decomp.py [GLOB ...]  (default: this window's Q* runs and last night's q* runs)"""
import glob
import json
import os
import sys
from collections import defaultdict

MY = os.path.expanduser("~/c4_runs/wave14_netspeed_two_workers")
R13 = "/home/alexlitz/Documents/misc/c4_release/c4_release/analysis/doom_netspeed/results13"
S = []
if os.path.exists(f"{MY}/samples.jsonl"):
    S = [json.loads(l) for l in open(f"{MY}/samples.jsonl") if l.startswith("{")]

pats = sys.argv[1:] or [f"{MY}/results/segments_walk2_fp32_Q*.json", f"{MY}/results/segments_walk2f_fp32_Q*.json",
                        f"{MY}/results/segments_walk2_fp32_Qc_*.json", f"{MY}/results/segments_walk2f_fp32_Qc_*.json",
                        f"{R13}/segments_walk2_fp32_q*.json", f"{R13}/segments_walk2f_fp32_q*.json"]
files = sorted(set(f for p in pats for f in glob.glob(p) if "_seg" not in os.path.basename(f)))
print(f"{'run':<34} {'seg':>3} {'dev':>6} {'t0 rel':>7} {'span':>6} | {'1st ck':>6} {'1st fr':>6} {'last fr':>7} {'ss fps':>6} | {'loop':>6} {'seam':>5} {'seed':>5} | {'dec fps':>7} {'wu fps':>6} | GPU sm MHz min / W mean / C max / throttle-active samples")
for f in files:
    try:
        r = json.load(open(f))
    except Exception:                  # noqa: BLE001
        continue
    segs = r.get("segments", [])
    if not segs:
        continue
    name = os.path.basename(f).replace("segments_", "").replace(".json", "")
    t0s = []
    rows = []
    for s in segs:
        sf = f.replace(".json", f"_seg{s['i']}.json")
        if not os.path.exists(sf):
            continue
        q = json.load(open(sf))
        t0, t1 = q["run_t_abs"]
        t0s.append(t0)
        rows.append((s["i"], q.get("dev"), t0, t1 - t0, q))
    if not rows:
        continue
    t0min = min(t0s)
    for i, dev, t0, span, q in rows:
        fv = q["frames_verified"]
        fc = (q.get("first_chunks") or [{}])[0].get("at_s")
        tm = q.get("tail_marks") or {}
        ph = q.get("phase_marks") or {}
        ss = q.get("verified_fps_frames_after_first")
        gpu = ""
        if S:
            W = [x for x in S if "gpu" in x and t0 - 0.3 <= x["t"] <= t0 + span + 0.3]
            per = defaultdict(list)
            for x in W:
                for g in x["gpu"]:
                    p = [a.strip() for a in g.split(",")]
                    if len(p) >= 7 and p[0] == (dev or "").replace("cuda:", ""):
                        per["sm"].append(float(p[1])); per["w"].append(float(p[2])); per["c"].append(float(p[3]))
                        per["thr"].append(any(a == "Active" for a in p[7:]))
            if per["sm"]:
                gpu = f"{min(per['sm']):.0f} / {sum(per['w']) / len(per['w']):.0f} / {max(per['c']):.0f} / {sum(per['thr'])} of {len(per['thr'])}"
        print(f"{name:<34} {i:>3} {str(dev):>6} {t0 - t0min:7.3f} {span:6.3f} | {fc if fc is not None else -1:6.3f} {fv[0]['seg_wall_s']:6.2f} "
              f"{fv[-1]['seg_wall_s']:7.2f} {ss if ss is not None else -1:6.2f} | {tm.get('loop', -1):6.2f} {ph.get('seam_s', 0) if 'seam_s' in ph else 0:5.2f} "
              f"{ph.get('run_start', -1):5.2f} | {r['verified_fps_decode_span']:7.2f} {r['verified_fps_wall_span']:6.2f} | {gpu}")
