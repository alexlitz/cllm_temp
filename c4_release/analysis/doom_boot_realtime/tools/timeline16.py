"""(wave 16) the timeline of a segments run that starts with a boot segment: for every frame, when its own segment's network
check of it finished (`checked`), and when it became unconditional (`confirmed`): a seeded segment's frames rest on a reference
checkpoint until every earlier segment has ended exactly and its seam state was found equal -- the earliest that can be known is
the end of the latest earlier segment.  Times in seconds from the first segment's decode start (the workers are already up; the
job's start-up before it is wall span - decode span of the run's result).   *[draft -- AI-written, pending review]*
usage: timeline16.py RESULTS_DIR NAME        (reads segments_NAME.json and segments_NAME_segI.json)"""
import json
import sys
from pathlib import Path

d, n = Path(sys.argv[1]), sys.argv[2]
top = json.loads((d / f"segments_{n}.json").read_text())
segs = [json.loads((d / f"segments_{n}_seg{s['i']}.json").read_text()) for s in top["segments"]]
t0 = min(s["run_t_abs"][0] for s in segs)
ends = [s["run_t_abs"][1] - t0 for s in segs]
rows = []
for i, (ts, s) in enumerate(zip(top["segments"], segs)):
    prior = max(ends[:i], default=0.0)
    for f in s["frames_verified"]:
        chk = s["run_t_abs"][0] - t0 + f["seg_wall_s"]
        rows.append(dict(k=f["k"], seg=i, dev=ts["dev"], checked=round(chk, 2), confirmed=round(max(chk, prior), 2), equal=f.get("equal")))
seen = {}
for r in rows:                       # a frame both sides of a seam verified (the segment's overrun to its stop step): the earlier
    if r["k"] not in seen or r["checked"] < seen[r["k"]]["checked"]:
        seen[r["k"]] = r
fr = [seen[k] for k in sorted(seen)]
print(f"{n}: accepted {top['accepted']}, bounds {'boot,' if top.get('boot') else ''}{top['bounds']}, devs {top['devs']}, seams "
      f"{[(s['step'], s['equal']) for s in top['seams']]}")
print(f"   start-up before the first decode: {round(top.get('wall_span_s', 0) - max(ends), 3)} s (wall span {top.get('wall_span_s')} s)")
for i, (ts, s) in enumerate(zip(top["segments"], segs)):
    print(f"   seg {i} {ts['dev']}: decode [{s['run_t_abs'][0] - t0:.2f}, {ends[i]:.2f}] s, start step {s['start_step']:,}, "
          f"{s['tokens']:,} tokens, seed frames {(s.get('seed') or {}).get('memory_frames')}")
first_chk = min(fr, key=lambda r: r["checked"])
first_conf = min(fr, key=lambda r: r["confirmed"])
print(f"   first frame checked by a network: frame {first_chk['k']} at {first_chk['checked']} s (seg {first_chk['seg']}, "
      f"{'unseeded' if top.get('boot') and first_chk['seg'] == 0 else 'conditional on its seed'})")
print(f"   first frame unconditional: frame {first_conf['k']} at {first_conf['confirmed']} s; frame 0 at "
      f"{seen[0]['confirmed'] if 0 in seen else None} s")
last = max(r["confirmed"] for r in fr)
print(f"   all {len(fr)} frames ({fr[0]['k']}..{fr[-1]['k']}) unconditional at {last} s -> {len(fr) / last:.2f} frames per second from the "
      f"first decode start, boot included; {(len(fr) - 1) / max(last - seen[0]['confirmed'], 1e-9):.2f} after frame 0 was confirmed" if 0 in seen else "")
# in display order: when could frame k be shown with every frame before it confirmed
run = 0.0
disp = []
for r in fr:
    run = max(run, r["confirmed"])
    disp.append(run)
for q in (0, 1, 10, 28, 55, 56, 83, 110, 275, 550, 1099):
    if q in seen:
        i = [r["k"] for r in fr].index(q)
        print(f"   frame {q:4d}: checked {seen[q]['checked']:7.2f} s (seg {seen[q]['seg']}), confirmed {seen[q]['confirmed']:7.2f} s, "
              f"confirmed with all earlier frames {disp[i]:7.2f} s")
