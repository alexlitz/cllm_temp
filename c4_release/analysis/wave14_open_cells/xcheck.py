#!/usr/bin/env python3
"""wave 14 (open cells): cross-run consistency of the frame-network Doom runs.

For every pair (A, B) given as A.json:B.json the frames both runs verified are compared: same sha256 and the
same token position, after shifting a seeded run by 35 * start_step (a run seeded at reference step S0 counts
its tokens from S0; an unseeded run from step 0).  Also prints whether the two stream hashes are equal (only
meaningful when both runs cover the same span).  Optional third field: a reference frames json (k/frame,
sha256) that A's frames are compared with.          *[draft -- AI-written, pending review]*

    python3 analysis/wave14_open_cells/xcheck.py A.json:B.json[:REF.json] ... [--out x.json]
"""
import json
import sys

F = 35
out = None
args = sys.argv[1:]
if "--out" in args:
    i = args.index("--out")
    out = args[i + 1]
    del args[i:i + 2]
rows = []
for spec in args:
    p = spec.split(":")
    A, B = json.load(open(p[0])), json.load(open(p[1]))
    ref = None
    if len(p) > 2:
        j = json.load(open(p[2]))
        ref = {int(x.get("k", x.get("frame"))): x["sha256"] for x in (j["frames"] if isinstance(j, dict) else j)}
    fa = {f["k"]: f for f in A["frames_verified"]}
    fb = {f["k"]: f for f in B["frames_verified"]}
    oa, ob = F * A["start_step"], F * B["start_step"]
    common = sorted(set(fa) & set(fb))
    same_sha = sum(fa[k]["sha256"] == fb[k]["sha256"] for k in common)
    same_pos = sum(fa[k]["tokens"] + oa == fb[k]["tokens"] + ob for k in common)
    r = dict(a=p[0].split("/")[-1], b=p[1].split("/")[-1], a_exact=A["exact"], b_exact=B["exact"],
             a_frames=len(fa), b_frames=len(fb), common=len(common),
             common_span=[common[0], common[-1]] if common else None, same_sha=same_sha, same_token_position=same_pos,
             same_span=(A["start_step"] == B["start_step"] and A["tokens"] == B["tokens"]),
             stream_equal=A["stream_sha256"] == B["stream_sha256"],
             a_stream=A["stream_sha256"][:16], b_stream=B["stream_sha256"][:16])
    if ref is not None:
        r["a_frames_eq_ref"] = sum(ref.get(k) == f["sha256"] for k, f in fa.items())
    r["ok"] = bool(A["exact"] and B["exact"] and common and same_sha == len(common) and same_pos == len(common)
                   and (not r["same_span"] or r["stream_equal"]))
    rows.append(r)
    print(json.dumps(r))
if out:
    json.dump(rows, open(out, "w"), indent=1)
print("ALL OK" if all(r["ok"] for r in rows) else "MISMATCH")
