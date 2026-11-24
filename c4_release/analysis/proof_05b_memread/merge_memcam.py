"""Merge the prove_memcam.py shard outputs into whole-range frontiers.

  python analysis/proof_05b_memread/merge_memcam.py ~/c4_runs/proof_05b_memread/out
"""
import sys, os, json, glob

d = sys.argv[1]
for tier in ("robust", "real"):
    fs = sorted(glob.glob(os.path.join(d, f"memcam_{tier}_*of8.json")))
    if not fs:
        continue
    S = [json.load(open(f)) for f in fs]
    cover = sorted(tuple(s["summary"]["pq_range"]) for s in S)
    contiguous = cover[0][0] == 0 and cover[-1][1] == 32768 and all(a[1] == b[0] for a, b in zip(cover, cover[1:]))
    fa = {int(k): v for s in S for k, v in s["first_fail_age"].items()}
    fsk = {int(k): v for s in S for k, v in s["first_fail_sink"].items()}
    bos = sorted(p for s in S for p in s["bos_only_fail"])
    gap_ok = {}
    for s in S:
        for g, v in s["summary"]["gap_ok"].items():
            gap_ok[g] = gap_ok.get(g, True) and v
    def band(m, lo, hi):
        v = [m[p] for p in m if lo <= p < hi]
        return (min(v), max(v)) if v else None
    out = dict(tier=tier, shards=len(S), contiguous_0_32768=contiguous,
               a_first_fail_pos=min(fa) if fa else None,
               a_min_fail_age=min(fa.values()) if fa else None,
               a_min_fail_age_at=min(fa, key=lambda p: (fa[p], p)) if fa else None,
               a_fail_age_by_band={f"{lo}-{hi}": band(fa, lo, hi) for lo, hi in
                                   ((0, 12000), (12000, 20000), (20000, 22000), (22000, 25000), (25000, 28000), (28000, 32768))},
               c_first_fail_pos=min(fsk) if fsk else None,
               c_min_fail_sink=min(fsk.values()) if fsk else None,
               c_fail_sink_by_band={f"{lo}-{hi}": band(fsk, lo, hi) for lo, hi in
                                    ((0, 12000), (12000, 20000), (20000, 22000), (22000, 25000), (25000, 28000), (28000, 32768))},
               bos_only_first_fail=bos[0] if bos else None,
               bos_only_all_fail_after=all(p in set(bos) for p in range(bos[0], 32768)) if bos else None,
               gap_ok=gap_ok,
               min_hit_margin_nats=min(s["summary"]["min_hit_margin_nats_in_ok_region"] for s in S),
               min_sink_margin_nats=min(s["summary"]["min_sink_margin_nats_in_ok_region"] for s in S),
               max_E_le_20000=S[0]["summary"]["compensation"]["max_E_le_20000"],
               max_E_all=S[0]["summary"]["compensation"]["max_E_all"],
               weights_sha256=S[0]["summary"]["weights_sha256"])
    print(json.dumps(out, indent=1))
