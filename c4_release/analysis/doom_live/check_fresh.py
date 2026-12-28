#!/usr/bin/env python3
"""check_fresh.py RUN_DIR [N_EFFECTS] -- a live run of the new input rule against the CPU reference VM: the committed key log replayed from
the same frame-0 checkpoint gives the frames the network accepted, and leaving out one batch k changes frame k first (so the delay is
credited to the right frame).  *[draft -- AI-written, pending review]*"""
import json, os, pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ["LLMVM_FRESH_INPUT"] = "1"
import numpy as np
from analysis.doom_netspeed.verify_one import image_file
from c4_min.minparam_frames import e1m1_faithful as ef
run = Path(sys.argv[1]); effects = int(sys.argv[2]) if len(sys.argv) > 2 else 6
r = json.loads((run/"result.json").read_text())
want = {f["k"]: f["sha256"] for f in r["frames_verified"]}
log = {e["k"]: e for e in map(json.loads, open(run/"events.jsonl")) if e["event"] == "key_commit"}
ck = os.environ.get("CKPT", str(Path.home()/"c4_runs/wave16_session_length/refck_sl3_idle/frame00_read.pkl"))
path, sha = image_file("sl3"); assert r["image_sha256"] == sha
prog = ef.load_program(path, sha, True); st = pickle.load(open(ck, "rb"))["ref"]; buf = np.empty(35*(1 << 20)+1, np.uint16)
def replay(last, without=None):
    tool = ef.make_tool(str(run/"commits.bin"), "word"); script = tool.script
    tool.script = lambda k: b"\xff\x00" if k == without else script(k)
    ref = ef.FastRef(prog, tool); ref.load(st)
    while len(tool.frames) <= last:
        assert not ref.run(1 << 20, buf)[2]
    return tool.frames[:last+1]
n = min(max(want)+1, int(os.environ.get("FRAMES", 10**9))); full = replay(n-1); same = sum(full[k] == want[k] for k in want if k < n)
print("frames equal to the CPU replay", same, "of", sum(k < n for k in want), flush=True)
batches = [k for k, e in log.items() if e["keys"] and 2 < k < min(n, 80)][:effects]; first = {}
for k in batches:
    b = replay(k+3, k); first[k] = next((j-k for j in range(k+4) if b[j] != full[j]), None)
print("first changed frame minus batch", first)
assert same == sum(k < n for k in want) and all(x in (0, None) for x in first.values())
print("FRESH CHECK PASSED")
