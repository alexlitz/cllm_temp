#!/usr/bin/env python3
"""The verify loop's host-thread work per chunk, alone (round 6): the comparison, the stream hash and the frame
decode (fast_verify3.host_frames_u16) on real drafted chunks, python vs the round-6 native paths (NS_HOST_NATIVE);
both must give the same stream hash, the same host memory pages and the same requests.  *[draft -- AI-written,
pending review]*
    host_speed6.py --ckpt refck/frame00_read.pkl --img IMG --tokens 400000000 [--native]"""
import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--img", required=True)
    ap.add_argument("--chunk", type=int, default=8_400_000)
    ap.add_argument("--tokens", type=int, default=400_000_000)
    ap.add_argument("--native", action="store_true")
    a = ap.parse_args()
    os.environ["NS_HOST_NATIVE"] = "1" if a.native else "0"
    from c4_min.minparam_frames import codec as C, e1m1_faithful as EF
    from c4_min.minparam_frames.doom_run import Host
    from c4_min.minparam_frames.frref import FastRef
    from c4_min.minparam_frames import fast_verify3 as FV
    prog = EF.load_program(a.img, None, True)
    wad = EF.E.read_wad()
    fr = FastRef(prog, EF.make_tool("script", "word", wad))
    stc = pickle.load(open(a.ckpt, "rb"))
    fr.load(stc["ref"])
    while True:
        f, ev = fr.step()
        if ev is None:
            break
    host = Host(prog, EF.make_tool("script", "word", wad))
    host.mem.pages = {k: bytearray(p) for k, p in fr.mem.pages.items()}
    host.prev_pc = fr.pc
    out = np.empty(a.chunk + 35 * 2 + 2, np.uint16)
    hf = FV.host_frames_u16 if not a.native else FV.host_frames_native
    from c4_min.minparam_frames.doom_gpu import Verifier
    V = object.__new__(Verifier)
    V.S = dict(H="00" * 32)
    V.hb = bytearray()
    tot = 0
    t_cmp = t_hash = t_dec = 0.0
    nreq = 0
    while tot < a.tokens:
        have = 0
        while have < a.chunk:
            toks, evs, halted = fr.run(max(1, (a.chunk - have) // 35), out[have:])
            have += len(toks)
            if evs:
                break
        x = out[:have]
        pred = x.copy().view(np.int16)
        t0 = time.time()
        assert np.array_equal(pred, x.view(np.int16))
        t1 = time.time()
        (V._hash_fast if a.native else V._hash)(x)
        t2 = time.time()
        req = hf(host, x)                        # (a request's delivered bytes are not mirrored: timing only)
        nreq += req is not None
        t3 = time.time()
        t_cmp += t1 - t0; t_hash += t2 - t1; t_dec += t3 - t2
        tot += have
    hm = hashlib.sha256()
    for k in sorted(host.mem.pages):
        hm.update(int(k).to_bytes(4, "little") + bytes(host.mem.pages[k]))
    r = dict(native=a.native, tokens=tot, cmp_s=round(t_cmp, 3), hash_s=round(t_hash, 3), decode_s=round(t_dec, 3),
             host_tok_s=round(tot / (t_cmp + t_hash + t_dec)), stream_hash=V.final_hash(), pages_sha=hm.hexdigest(),
             requests=nreq)
    print(json.dumps(r))


if __name__ == "__main__":
    main()
