"""try_report.py RESULTS_DIR [TAG]: the results of try_here.sh (and of run.sh) in one table -- per run and per segment: the image, the
device, frames equal to the reference, whether the verified token stream is the recorded one, fps by decode span and with start-up.
Writes the same table to RESULTS_DIR/report_<TAG>.md.  *[draft -- AI-written, pending review]*

The recorded streams (analysis/doom_netspeed/results15, results13; FRAMES_DOOM_FAITHFUL.md 3.26-3.32) are what the native drafter
produced on the box the published numbers were taken on: a run on another machine that finds them has reproduced the computation
(the network checked every token of the same stream and contradicted none)."""
import glob
import json
import os
import re
import sys
import time

O = sys.argv[1]
TAG = sys.argv[2] if len(sys.argv) > 2 else ""
REC = {      # image: (first frame, last frame) -> (stream sha256 prefix, tokens)
    "e8d9b910": {(1, 55): ("21c76e45929b8222", 7159526290), (56, 110): ("a9101f3f7307e32a", 6744247755),
                 (1, 110): ("f24ee2ee706cf443", 13903774045), (1, 550): ("e800b3055252f2ab", 53032027195), (551, 1099): ("7d0e7619b9030a4d", 44490113325)},
    "ff751b71": {(1, 55): ("9aafb4a9621b652f", 6409020765), (56, 110): ("1e9dc629db1d9061", 6081201140),
                 (1, 110): ("59079f2a77eb425f", 12490221905), (1, 550): ("4f370abf660b36a7", 48495592670), (551, 1099): ("f0ca33a2fb3b48ab", 41567486555)},
}
NET = {"fp32": "8b5d4fe1c21ba359"}          # the network fingerprint recorded per build (float32 frame network)
PUB = {      # what was published for the same run (FRAMES_DOOM_FAITHFUL.md 3.26, 3.32): (decode fps, fps with start-up)
    ("e8d9b910", 1, 110, 1): "21.46", ("ff751b71", 1, 110, 1): "23.75",
    ("e8d9b910", 1, 110, 2): "36.47-39.67 / 34.19-37.08", ("ff751b71", 1, 110, 2): "38.98-43.52 / 35.85-40.48",
    ("e8d9b910", 1, 1099, 2): "52.50 / 52.06", ("ff751b71", 1, 1099, 2): "58.82 / 58.15",
}


def load(f):
    try:
        return json.load(open(f))
    except Exception:                                       # noqa: BLE001
        return None


def img_of(r):
    s = (r.get("image_sha256") or "")[:8]
    return s if s in REC else (r.get("image_sha256") or "?")[:8]


rows = []
for f in sorted(glob.glob(os.path.join(O, "*.json")), key=os.path.getmtime):
    b = os.path.basename(f)[:-5]
    if "_log" in b or b.startswith(("ref_", "report_")) or (TAG and TAG not in b):
        continue
    r = load(f)
    if not isinstance(r, dict):
        continue
    when = time.strftime("%m-%d %H:%M", time.localtime(os.path.getmtime(f)))
    if "segments" in r and "bounds" in r:                   # several devices: fast_segments (runs14.sh / runs15.sh `two`)
        bd = r["bounds"]
        for s in r["segments"]:
            i = s["i"]
            q = load(f[:-5] + f"_seg{i}.json") or {}
            a, c = bd[i] + 1, bd[i + 1]
            rec = REC.get(img_of(q), {}).get((a, c))
            rows.append((when, f"{b} seg {i}", img_of(q), s.get("dev"), f"{q.get('frames_equal')}/{c - a + 1}" + ("" if q.get("exact", s.get("exact")) else f"  FIRST BAD {q.get('first_bad', s.get('first_bad'))}"),
                         "yes" if rec and s.get("stream_sha256", "").startswith(rec[0]) and s.get("tokens") == rec[1] else ("n/a" if not rec else "NO"),
                         q.get("verified_fps_frames_after_first"), None, ""))
        devs = ",".join(s.get("dev", "?") for s in r["segments"])
        st = [x[5] for x in rows[-len(r["segments"]):]]          # the segment rows just appended
        segst = "yes" if all(x == "yes" for x in st) else ("n/a" if all(x == "n/a" for x in st) else "NO")
        rows.append((when, b, img_of(load(f[:-5] + "_seg0.json") or {}), devs, f"{r.get('frames_equal')}/{r.get('frames')}" + ("" if all(x.get("equal", x.get("seam_out")) for x in r.get("seams", [{"equal": True}])) else "  SEAM DIFFERS"),
                     segst, r.get("verified_fps_decode_span"), r.get("verified_fps_wall_span"),
                     "accepted" if r.get("accepted") else "NOT ACCEPTED"))
    elif r.get("frames") is not None and "verified_fps_frames_after_first" in r and not re.search(r"_seg\d+$", b):   # one device: e1m1_faithful gpu
        n = r.get("frames")
        rec = REC.get(img_of(r), {}).get((1, n))
        rows.append((when, b, img_of(r), r.get("dev"), f"{r.get('frames_equal')}/{n}" + ("" if r.get("exact") else f"  FIRST BAD {r.get('first_bad')}"),
                     "yes" if rec and r.get("stream_sha256", "").startswith(rec[0]) and r.get("tokens") == rec[1] else ("n/a" if not rec or n < 110 else "NO"),
                     r.get("verified_fps_frames_after_first"), None, r.get("kind", "")))


def num(x):
    return "-" if x is None else f"{x:.2f}"


lines = ["| when | run | image | device | frames == reference | stream == recorded | fps (decode) | fps (with start-up) | note |", "|---|---|---|---|---|---|---|---|---|"]
for w, b, im, dv, fr, st, dp, ws, nt in rows:
    lines.append(f"| {w} | {b} | {im} | {dv} | {fr} | {st} | {num(dp)} | {num(ws)} | {nt} |")
lines += ["", "Published for the same run on the recording machine (fps by decode span / with start-up; a persistent pair started on a quiet machine whose memory was mostly free):"]
for (im, a, c, nd), v in sorted(PUB.items()):
    lines.append(f"- {im}, frames {a}-{c}, {'one GPU' if nd == 1 else 'two GPUs'}: {v}")
lines.append("Published network fingerprint (float32): " + ", ".join(f"{k} {v}" for k, v in NET.items()) + "; recorded on the box: 2 x RTX A5000 (compute capability 8.6), CUDA 13.2 nvcc, torch 2.10.0+cu128.")
out = "\n".join(lines)
print(out)
if TAG:
    p = os.path.join(O, f"report_{TAG}.md")
    open(p, "w").write(out + "\n")
    print(f"\nwritten: {p}")
