"""perstep.py TAG ... : the per-step cost view of two-GPU runs (the metric that separates the windows): per segment, the
decode / hash-submit / dreq cost of the host thread per million steps, the drafter's fast pass and expander ns/step, the
observed ms per million steps per 10-frame block (the GPU-bound floor is ~13-14; above ~20 the host thread binds), and the
tool-level rates.  usage: perstep.py TAG [TAG ...]   (results/segments_walk2*_fp32_TAG_seg*.json)"""
import glob
import json
import os
import sys

MY = os.path.expanduser("~/c4_runs/wave14_netspeed_two_workers")
for tag in sys.argv[1:]:
    for f in sorted(glob.glob(f"{MY}/results/segments_walk*_fp32_{tag}.json")):
        if "_seg" in os.path.basename(f):
            continue
        r = json.load(open(f))
        segs = []
        for s in r.get("segments", []):
            sf = f.replace(".json", f"_seg{s['i']}.json")
            if not os.path.exists(sf):
                continue
            q = json.load(open(sf))
            hs, ds = q["host_stats"], q["draft_stats"]
            steps = q["tokens"] / 35 / 1e6
            fv = q["frames_verified"]
            t = [x["seg_wall_s"] for x in fv]
            tok = [x["tokens"] for x in fv]
            d = [(b - a) * 1000 for a, b in zip(t, t[1:])]
            st = [(b - a) / 35 / 1e6 for a, b in zip(tok, tok[1:])]
            n = 10 if len(d) < 200 else 50
            blocks = [round(sum(d[i:i + n]) / max(sum(st[i:i + n]), 1e-9), 1) for i in range(0, len(d) - n + 1, n)]
            segs.append(f"seg{s['i']} {q['dev']}: dec {1000 * hs['dec_s'] / steps:.1f} hash {1000 * hs['hash_s'] / steps:.1f} dreq {1000 * hs['dreq_s'] / steps:.1f} ms/M | "
                        f"fast {1e9 * ds['fast_s'] / max(ds['fast_steps'], 1):.1f} exp {1e9 * sum(ds['workers_busy_s']) / max(sum(ds['workers_steps']), 1):.0f} ns/step | "
                        f"ms/M per block {blocks[:12]}{'…' if len(blocks) > 12 else ''}")
        print(f"{tag} {os.path.basename(f).split('_fp32_')[0].replace('segments_', '')}: decode {r.get('verified_fps_decode_span')} / start-up {r.get('verified_fps_wall_span')} fps, "
              f"accepted {r.get('accepted')}, {r.get('frames_equal')}/{r.get('frames')}")
        for s in segs:
            print("   ", s)
