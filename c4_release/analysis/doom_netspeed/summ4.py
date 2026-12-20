#!/usr/bin/env python3
"""Summarise round-4 result JSONs (one-GPU runs and segment runs).  *[draft -- AI-written, pending review]*

    summ4.py results4/*.json
"""
import json
import sys
from pathlib import Path

for p in sys.argv[1:]:
    p = Path(p)
    if p.name.endswith("_log.jsonl") or "_seg" in p.stem:
        continue
    j = json.loads(p.read_text())
    if "segments" in j:
        segs = j["segments"]
        print(f"{p.stem}: accepted={j['accepted']} frames {j['frames_equal']}/{j['frames']} tokens={j['tokens']:,} "
              f"seams={[s['equal'] for s in j['seams']]} hashes={[s['stream_sha256'][:8] for s in segs]} "
              f"decode_wall={j['max_decode_wall_s']} fps_decode={j['verified_fps_decode']} "
              f"wall_all={j['wall_all_s']} fps_wall={j['verified_fps_wall']} "
              f"seg_s/frame={[round(s['decode_wall_s'] / max(1, len(s['frames'])), 2) for s in segs]} "
              f"devs={[s['dev'] for s in segs]} proc_wall={[s['process_wall_s'] for s in segs]}")
        continue
    fr = j.get("frames_verified", [])
    spf = j.get("seconds_per_frame", [])
    tok = j.get("tokens")
    gaps = sum(spf) if spf else 0
    tpf = j.get("tokens_per_frame", [])
    print(f"{p.stem}: exact={j.get('exact')} frames_equal={j.get('frames_equal')}/{len(fr)} tokens={tok:,} "
          f"hash={j.get('stream_sha256', '')[:16]} s/frame={min(spf) if spf else None}-{max(spf) if spf else None} "
          f"fps={j.get('verified_fps_frames_after_first')} tok/s(after first)={round(sum(tpf) / gaps / 1e6, 2) if gaps else None}M "
          f"dev={j.get('dev')} chunk={j.get('chunk')} peak={j.get('gpu_peak_gib')} total_s={j.get('total_s')} "
          f"gpu_s={j.get('gpu_s')} host_s={j.get('host_s')} ref_s={j.get('ref_s')} wait_s={j.get('wait_s')}")
