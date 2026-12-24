"""quarters.py TAG ...: the sustained rate of long runs — per segment, fps over each quarter of its frames (frames after the first
/ wall), the whole segment, and the run's decode-span / with-start-up fps."""
import glob
import json
import os
import sys

for tag in sys.argv[1:]:
    fs = glob.glob(f"/home/alexlitz/c4_runs/wave14_netspeed_two_workers/results/segments_walk2*_fp32_{tag}.json")
    if not fs:
        print(tag, "missing")
        continue
    r = json.load(open(fs[0]))
    print(f"{tag} {os.path.basename(fs[0]).split('_fp32_')[0].replace('segments_', '')}: accepted {r['accepted']} frames {r['frames_equal']}/{r['frames']} "
          f"seams {[s['equal'] for s in r['seams']]} decode {r['verified_fps_decode_span']} / start-up {r['verified_fps_wall_span']} fps")
    for s in r["segments"]:
        q = json.load(open(fs[0].replace(".json", f"_seg{s['i']}.json")))
        fv = q["frames_verified"]
        n = len(fv)
        parts = []
        for k in range(4):
            a, b = fv[k * n // 4], fv[min((k + 1) * n // 4, n) - 1]
            if b["k"] > a["k"]:
                parts.append(f"Q{k + 1} {(b['k'] - a['k']) / (b['seg_wall_s'] - a['seg_wall_s']):.1f}")
        print(f"   seg {s['i']} {s['dev']} frames {fv[0]['k']}-{fv[-1]['k']} exact {q['exact']}: " + "  ".join(parts)
                  + f"  | whole {(fv[-1]['k'] - fv[0]['k']) / (fv[-1]['seg_wall_s'] - fv[0]['seg_wall_s']):.1f} fps"
                  + f" | dec/chunk {1000 * q['host_stats']['dec_s'] / (q['host_stats']['v11_rec_chunks'] + q['host_stats']['v14_mlazy_chunks']):.2f}"
                  + f" fast {1e9 * q['draft_stats']['fast_s'] / q['draft_stats']['fast_steps']:.1f} ns/step exp {1e9 * sum(q['draft_stats']['workers_busy_s']) / sum(q['draft_stats']['workers_steps']):.0f}")
