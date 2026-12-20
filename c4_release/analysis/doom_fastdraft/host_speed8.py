#!/usr/bin/env python3
"""The verify loop's host work per chunk, alone (round 8): the fast draft's records for --tokens tokens from a frame-0
checkpoint; per chunk (a) record decode (fast_verify4.host_records), (b) host expansion of the records to tokens,
(c) the stream hash (_hash_fast, NS_HASH_THREADS threads), and the round-6 token decode (host_frames_native on the
expanded tokens) on a second host as the reference: both hosts must end with the same memory pages, stdout and
requests (the record decode == the token decode).  ns per VM step for each item.  *[draft -- AI-written, pending review]*
    host_speed8.py --ckpt refck/frame00_read.pkl --img IMG --tokens 1270000000 [--out X.json]"""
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


def pages_sha(host):
    hm = hashlib.sha256()
    for k in sorted(host.mem.pages):
        p = bytes(host.mem.pages[k])
        if any(p):
            hm.update(int(k).to_bytes(4, "little") + p)
    return hm.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--img", required=True)
    ap.add_argument("--chunk", type=int, default=8_400_000)
    ap.add_argument("--tokens", type=int, default=1_270_000_000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from c4_min.minparam_frames import e1m1_faithful as EF
    from c4_min.minparam_frames.doom_run import Host
    from c4_min.minparam_frames.frref import FastRef
    from c4_min.minparam_frames.fast_verify3 import host_frames_native
    from c4_min.minparam_frames.fast_verify4 import hash_records, host_records
    from c4_min.minparam_frames.fastdraft import FastDraft, expand_host
    from c4_min.minparam_frames.doom_gpu import Verifier
    prog = EF.load_program(a.img, None, True)
    wad = EF.E.read_wad()
    fr = FastRef(prog, EF.make_tool("script", "word", wad))
    fr.load(pickle.load(open(a.ckpt, "rb"))["ref"])
    while True:
        f, ev = fr.step()
        if ev is None:
            break
    hosts = []
    for _ in range(2):
        h = Host(prog, EF.make_tool("script", "word", wad))
        h.mem.pages = {k: bytearray(p) for k, p in fr.mem.pages.items()}
        h.prev_pc = fr.pc
        hosts.append(h)
    hr, ht = hosts
    fd = FastDraft(fr, nw=4)
    rec = np.empty((a.chunk // 35 + 8, 8), np.uint32)
    tok = np.empty(a.chunk + 64, np.uint16)
    V = object.__new__(Verifier)
    V.S = dict(H="00" * 32)
    V.hb = bytearray()
    V2 = object.__new__(Verifier)
    V2.S = dict(H="00" * 32)
    V2.hb = bytearray()
    n = 0
    t_dec = t_exp = t_hash = t_tok = 0.0
    reqs = [0, 0]
    while n < a.tokens:
        t, ev, dr, halted, rr = fd.run_chunk(rec.ctypes.data, 1, a.chunk, n, True, 4096, 64)
        fd.wait(*rr)
        k = (t + 1) // 35
        r = rec[:k]
        # the request steps: deliver the draft's bytes to both hosts' memories (as the loop's host tool would)
        cuts = sorted(s_ for s_ in ev if n <= s_ <= n + t)
        o = 0
        for s_ in cuts + [None]:
            e = (s_ - n) // 35 + 1 if s_ is not None else k
            t0 = time.time()
            q1 = host_records(hr, r[o:e])
            t1 = time.time()
            x = expand_host(r[o:e], tok)
            t2 = time.time()
            q2 = host_frames_native(ht, x)
            t3 = time.time()
            t_dec += t1 - t0; t_exp += t2 - t1; t_tok += t3 - t2
            assert q1 == q2, (q1, q2)
            if s_ is not None:
                add = ev[s_]
                for h in hosts:
                    i0 = h.n_input
                    for j, b in enumerate(add):
                        h.mem.wb(0x00C00000 + i0 + j, b)
                    h.n_input += len(add)
                reqs[0] += q1 is not None
            o = e
        t4 = time.time()
        hash_records(V, r, t + 1)
        t_hash += time.time() - t4
        V2._hash_fast(expand_host(r, tok)[:t + 1])
        n += t + 1
    steps = n / 35
    fd.close()
    ns = lambda s: round(s / steps * 1e9, 3)
    res = dict(tokens=n, steps=int(steps), requests=reqs[0], record_decode_ns=ns(t_dec), host_expand_ns=ns(t_exp),
               hash_ns=ns(t_hash), hash_threads=int(os.environ.get("NS_HASH_THREADS", "0")),
               token_decode_ns_round6=ns(t_tok), stream_hash=V.final_hash(), stream_hash_equal_to_token_path=V.final_hash() == V2.final_hash(),
               pages_equal=pages_sha(hr) == pages_sha(ht), pages_sha=pages_sha(hr),
               stdout_equal=bytes(hr.stdout) == bytes(ht.stdout), prev_pc_equal=hr.prev_pc == ht.prev_pc)
    print(json.dumps(res))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
