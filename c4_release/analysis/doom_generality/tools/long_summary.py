#!/usr/bin/env python3
"""One line per long run from its statistics file (tools/frame_stats.py) and result.  *[draft -- AI-written, pending review]*
    python analysis/doom_generality/tools/long_summary.py [W]      (W: the log directory, default ~/c4_runs/wave15_generality)"""
import glob
import json
import os
import sys

W = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser('~/c4_runs/wave15_generality')


def ld(n):
    st = [x for x in open(f'{W}/{n}.state').read().splitlines() if x.startswith('load')] if os.path.exists(f'{W}/{n}.state') else []
    return ' | '.join(x.replace('load: ', '').split('  free')[0] for x in st)


for p in sorted(glob.glob(f'{W}/long/*_stats.json'), key=os.path.getmtime):
    n = os.path.basename(p)[:-11]
    s = json.load(open(p))
    w, f = s['windows_30s'], s['all_workers_frame_ms']
    try:
        r = json.load(open(f'{W}/{n}.json'))
    except Exception:
        r = {}
    print(json.dumps(dict(run=n, frames=s['frames_distinct'], equal=s['frames_equal_reference'], complete=s['complete'],
                          native_chain_equal=s['native_chain_equal'], accepted_or_exact=r.get('accepted', r.get('exact')),
                          decode_span_s=r.get('decode_span_s'), fps=r.get('verified_fps_decode_span', r.get('verified_fps_frames_after_first')),
                          fps_whole=s['fps_whole'], fps_excl_first_s=s['fps_excluding_first_second'], windows=w['per_window'],
                          ms=[f['p50'], f['p95'], f['p99'], f['max']], low1=s['low_1pct_fps_worst_worker'],
                          gaps=list(s['gaps_over_ms'].values()), load=ld(n))))
