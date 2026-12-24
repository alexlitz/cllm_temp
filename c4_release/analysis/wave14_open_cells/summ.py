#!/usr/bin/env python3
"""wave 14 (open cells): one summary line per e1m1_faithful gpu result.   *[draft -- AI-written, pending review]*
    python3 analysis/wave14_open_cells/summ.py results/e1m1_*_gpu.json"""
import json
import sys

for p in sys.argv[1:]:
    j = json.load(open(p))
    fr = j["frames_verified"]
    s = j.get("seconds_per_frame") or [0]
    body = s[1:] if (j.get("start_step") == 0 and len(s) > 1) else s
    print(json.dumps(dict(
        file=p.split("/")[-1], kind=j["kind"], build=j["fingerprint"][:8], keys=j["keys"], ev=j["evaluator"],
        loop=j.get("loop"), chunk=j["chunk"], start_step=j["start_step"], exact=j["exact"], bad=j["first_bad"],
        frames=f"{fr[0]['k']}-{fr[-1]['k']}" if fr else None, n_frames=len(fr), frames_equal=j["frames_equal"],
        tokens=j["tokens"], steps=j["steps"], frame0_token=fr[0]["tokens"] if fr else None,
        frame0_wall=fr[0]["wall_s"] if fr else None, s_per_frame=[min(body), max(body)],
        fps=j.get("verified_fps_frames_after_first"), decode_wall=j["wall_s"], gpu_s=j["gpu_s"], host_s=j["host_s"],
        draft_s=j["ref_s"], prefill_s=(j.get("seed") or {}).get("prefill_s"), total_s=j["total_s"],
        requests=j["requests"], input_rows=j["input_rows"], cache_rows=j["cache_rows"], peak_gib=j["gpu_peak_gib"],
        stream=j["stream_sha256"][:8], merge_fallbacks=j.get("merge_fallbacks"),
        cert_fail=(j.get("ev_stats") or {}).get("cert_fail"),
        safe=dict((k, v) for k, v in (j.get("ev_stats") or {}).items() if "retry" in k or "safe" in k or "fail" in k))))
