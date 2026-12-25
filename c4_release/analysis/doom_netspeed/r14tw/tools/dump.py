"""print the timing fields of netspeed result jsons (segments_*.json = one segment; segments_*.json without _seg = the tool's summary)"""
import json, sys

SHOW = ["tokens", "wall_s", "gpu_s", "host_s", "ref_s", "wait_s", "req_feed_s", "verified_fps", "n_frames", "exact", "stream_sha256",
        "run_t_abs", "final_ckpt_s", "tail_marks", "first_chunks", "host_stats", "draft_stats", "loop_prof", "hash_stale", "loop",
        "draft", "hostdec", "seed_s", "setup_s", "prestart"]
for f in sys.argv[1:]:
    try:
        r = json.load(open(f))
    except Exception as e:                 # noqa: BLE001
        print(f, e)
        continue
    print("=====", f)
    for k in SHOW:
        if k in r:
            print(" ", k, "=", json.dumps(r[k])[:2500])
    if "ev_stats" in r:
        ev = {a: b for a, b in r["ev_stats"].items()}
        print("  ev_stats =", json.dumps(ev)[:1500])
    other = [k for k in r if k not in SHOW and k not in ("frames", "per_frame", "frames_verified", "ev_stats")]
    print("  other keys:", other)
    for k in ("frames", "nframes", "nfr"):
        if k in r and isinstance(r[k], int):
            print("  ", k, "=", r[k])
