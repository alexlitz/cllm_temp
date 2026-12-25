"""(wave 16) one result of an unseeded boot run (e1m1_faithful gpu --ckpt boot ...) or of a segments run with a boot segment:
when frame 0 was verified, the boot's tokens / rate, the rate over the frames after it.  *[draft -- AI-written, pending review]*
usage: summ16.py RESULT.json [...]   (-v: the loop profile and evaluator counters)"""
import json
import sys
from pathlib import Path

F = 35
v = "-v" in sys.argv
for p in [x for x in sys.argv[1:] if x != "-v"]:
    r = json.loads(Path(p).read_text())
    if "segments" in r:                                     # fast_segments result
        print(f"{Path(p).name}: accepted {r['accepted']} bounds {'boot,' if r.get('boot') else ''}{r['bounds']} devs {r['devs']} "
              f"frames {r['frames_equal']}/{r['frames']} tokens {r['tokens']:,}")
        print(f"   seams {[(s['between'], s['step'], s['equal']) for s in r['seams']]}")
        print(f"   wall span {r.get('wall_span_s')} s, decode span {r.get('decode_span_s')} s; fps by wall span "
              f"{r.get('verified_fps_wall_span')}, by decode span {r.get('verified_fps_decode_span')}")
        t0 = min(s["run_t_abs"][0] for s in r["segments"] if s.get("run_t_abs"))
        for s in r["segments"]:
            ra = s.get("run_t_abs") or [0, 0]
            print(f"   seg {s['i']} {s['dev']}: exact {s['exact']} tokens {s['tokens']:,} frames {s['frames'][0][0] if s['frames'] else None}"
                  f"..{s['frames'][-1][0] if s['frames'] else None} run [{ra[0] - t0:.3f}, {ra[1] - t0:.3f}] s  hash {(s['stream_sha256'] or '')[:8]}"
                  f" seed_frames {(s.get('seed') or {}).get('memory_frames')}")
        continue
    fr = r["frames_verified"]
    print(f"{Path(p).name}: exact {r['exact']} first_bad {r['first_bad']} start_step {r['start_step']} tokens {r['tokens']:,} "
          f"({r['tokens'] // F:,} steps) frames equal {r['frames_equal']}/{len(fr)} hash {(r['stream_sha256'] or '')[:8]} dev {r['dev']}")
    sd = r.get("seed") or {}
    print(f"   seed: memory_frames {sd.get('memory_frames')} seed_tokens {sd.get('seed_tokens')} boot_fast {sd.get('boot_fast')} "
          f"prefill_s {sd.get('prefill_s')} cache rows {sd.get('cache')}")
    pm = r.get("phase_marks", {})
    print(f"   phases: {r.get('phase_s')}  marks: " + ", ".join(f"{k} {pm[k]}" for k in
          ("build_net", "program", "prefix", "verifier", "load_cpu_runner", "seed_feed", "run_start") if k in pm))
    print(f"   run wall {r['wall_s']} s (gpu {r.get('gpu_s')}, host {r.get('host_s')}, draft {r.get('ref_s')}, request waits "
          f"{r.get('wait_s')}, request feeds {r.get('req_feed_s')}); chunks {r.get('chunks')}; merge fallbacks {r.get('merge_fallbacks')}")
    if fr:
        f0 = fr[0]
        print(f"   first frame {f0['k']}: token {f0['tokens']:,} (step {f0['tokens'] // F:,}) at {f0.get('seg_wall_s', f0['wall_s'])} s of the run "
              f"-> {f0['tokens'] / max(f0.get('seg_wall_s', f0['wall_s']), 1e-9) / 1e6:.1f} M tok/s, "
              f"{f0['tokens'] / F / max(f0.get('seg_wall_s', f0['wall_s']), 1e-9) / 1e6:.2f} M steps/s")
    if len(fr) > 1:
        a, b = fr[0], fr[-1]
        dt = b.get("seg_wall_s", b["wall_s"]) - a.get("seg_wall_s", a["wall_s"])
        print(f"   frames {a['k']}->{b['k']}: {dt:.2f} s, {(b['k'] - a['k']) / max(dt, 1e-9):.2f} fps, "
              f"{(b['tokens'] - a['tokens']) / F / max(dt, 1e-9) / 1e6:.2f} M steps/s")
        if len(fr) > 3:
            a = fr[1]
            dt = b.get("seg_wall_s", b["wall_s"]) - a.get("seg_wall_s", a["wall_s"])
            print(f"   frames {a['k']}->{b['k']}: {dt:.2f} s, {(b['k'] - a['k']) / max(dt, 1e-9):.2f} fps")
    if v:
        print("   loop_prof", r.get("loop_prof"))
        print("   host_stats", r.get("host_stats"))
        print("   first_chunks", r.get("first_chunks"))
        ev = r.get("ev_stats", {})
        print("   ev_stats", {k: x for k, x in ev.items() if x})
        print("   draft_stats", r.get("draft_stats"))
