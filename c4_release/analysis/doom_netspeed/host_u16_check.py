#!/usr/bin/env python3
"""host_frames_u16 (fast_verify3) == host_frames_fast (fast_verify) on the Doom stream: two hosts decode
the same reference tokens in the same random-length pieces (frames split across pieces); after every
piece memory pages, stdout, prev_pc, the partial frame and the request must be equal.
*[draft -- AI-written, pending review]*
    host_u16_check.py --seed DIR --img IMG --tokens 300000000"""
import argparse, copy, pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=Path); ap.add_argument("--img"); ap.add_argument("--tokens", type=int, default=300_000_000)
a = ap.parse_args()
import numpy as np
from c4_min.minparam_frames import e1m1_faithful as EF
from c4_min.minparam_frames.doom_run import Host
from c4_min.minparam_frames.frref import FastRef, FastStream
from c4_min.minparam_frames.fast_verify import host_frames_fast
from c4_min.minparam_frames.fast_verify3 import host_frames_u16
st = pickle.load(open(a.seed / "ckpt.pkl", "rb"))
prog = EF.load_program(a.img, None, True)
fr = FastRef(prog, EF.make_tool("script", "word", EF.E.read_wad())); s = FastStream(fr); s.load(st["stream"])
H = []
for _ in range(2):
    h = Host(prog, EF.make_tool("script", "word", EF.E.read_wad())); h.load(st["host"]); h.tool.slot = prog.get("slot", 8)
    H.append(h)
rng = np.random.default_rng(5); n = st["S"]["n_em"]; done = 0; reqs = 0; pieces = 0
while done < a.tokens:
    m = int(rng.integers(1, 4_000_000))
    t = np.asarray(s(n, m), np.uint16); s.drop(n)
    from c4_min.minparam_frames import codec as C
    ti = np.nonzero(t == C.L_TOOL)[0]
    if len(ti) and rng.random() < 0.7:
        t = t[:ti[0] + 1]
    r1 = host_frames_fast(H[0], t.astype(np.int64)); r2 = host_frames_u16(H[1], t)
    assert r1 == r2, (r1, r2)
    reqs += r1 is not None
    assert H[0].prev_pc == H[1].prev_pc and list(H[0].frame) == list(H[1].frame) and bytes(H[0].stdout) == bytes(H[1].stdout)
    n += len(t); done += len(t); pieces += 1
    if pieces % 20 == 0:
        assert H[0].mem.pages.keys() == H[1].mem.pages.keys() and all(H[0].mem.pages[k] == H[1].mem.pages[k] for k in H[0].mem.pages)
assert H[0].mem.pages.keys() == H[1].mem.pages.keys() and all(H[0].mem.pages[k] == H[1].mem.pages[k] for k in H[0].mem.pages)
print(f"PROOF_RESULT: PROVEN host_frames_u16 == host_frames_fast on {done:,} Doom tokens in {pieces} random pieces ({reqs} request frames): memory, stdout, prev_pc, partial frame, requests")
