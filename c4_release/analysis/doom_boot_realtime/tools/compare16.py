"""(wave 16) an unseeded stream against a seeded one, frame by frame (as analysis/frames_doom_faithful/compare_unseeded_seeded.py
did for the faithful image): every frame both runs verified must have the same hash, and its token position in the unseeded
stream must be the seeded run's plus 35 * S0 (S0 = the seeded run's start step); the unseeded stream's tokens after S0 must be
the seeded run's count when both end at the same frame.   *[draft -- AI-written, pending review]*
usage: compare16.py BOOT_RESULT.json SEEDED_RESULT.json [--out X.json]   (results of e1m1_faithful gpu: result.json files)"""
import json
import sys
from pathlib import Path

F = 35
args = [x for x in sys.argv[1:] if not x.startswith("--")]
out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
if out:
    args.remove(out)
b, s = (json.loads(Path(p).read_text()) for p in args[:2])
assert b["start_step"] == 0 and (b["seed"] or {}).get("memory_frames") == 0, "the first result is not an unseeded run"
S0 = s["start_step"]
fb = {f["k"]: f for f in b["frames_verified"]}
fs = {f["k"]: f for f in s["frames_verified"]}
common = sorted(set(fb) & set(fs))
bad = [k for k in common if fb[k]["sha256"] != fs[k]["sha256"] or fb[k]["tokens"] != fs[k]["tokens"] + F * S0]
same_end = bool(common) and max(fb) == max(fs)
res = dict(unseeded=args[0], seeded=args[1], S0=S0, offset_tokens=F * S0, frames_compared=len(common),
           first=common[0] if common else None, last=common[-1] if common else None, differing=bad,
           both_exact=bool(b["exact"] and s["exact"]), same_image=b["image_sha256"] == s["image_sha256"],
           same_build=b["fingerprint"] == s["fingerprint"],
           tokens_after_S0=b["tokens"] - F * S0, seeded_tokens=s["tokens"],
           tokens_after_S0_equal=(b["tokens"] - F * S0 == s["tokens"]) if same_end else None)
ok = res["both_exact"] and res["same_image"] and res["same_build"] and common and not bad and res["tokens_after_S0_equal"] is not False
res["ok"] = bool(ok)
print(json.dumps(res))
if out:
    Path(out).write_text(json.dumps(res, indent=1))
raise SystemExit(0 if ok else 1)
