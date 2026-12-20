"""host_frames_fast == e1m1_gpu.host_frames on a faithful E1M1 reference stream: after every chunk the
two hosts' memory pages, stdout, prev_pc, pending partial frame and request must be identical.
*[draft — AI-written, pending review]*   usage: host_fast_check.py [N_TOKENS]"""
import os
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    from c4_min.minparam_frames import e1m1_faithful as EF
    from c4_min.minparam_frames.doom_run import Host
    from c4_min.minparam_frames.e1m1_gpu import host_frames
    from c4_min.minparam_frames.fast_verify import host_frames_fast
    from c4_min.minparam_frames.frref import FastRef, FastStream
    ntok = int(sys.argv[1]) if len(sys.argv) > 1 else 200_000_000
    prog = EF.load_program()
    wad = EF.E.read_wad()
    st = pickle.load(open(os.path.expanduser("~/c4_runs/frames_doom_faithful/refck/frame00_read.pkl"), "rb"))
    fr = FastRef(prog, EF.make_tool("script", False, wad))
    fr.load(st["ref"])
    hosts = []
    for _ in range(2):
        h = Host(prog, EF.make_tool("script", False, wad))
        h.mem.pages = {k: bytearray(p) for k, p in fr.mem.pages.items()}
        h.prev_pc = fr.pc
        hosts.append(h)
    s = FastStream(fr)
    n, chunks, reqs, rng = 0, 0, 0, np.random.default_rng(1)
    while n < ntok:
        L = int(rng.integers(1, 2_100_000))           # odd chunk lengths: partial frames carried over
        x = np.asarray(s(n, L), np.int64)
        if len(x) == 0:
            break
        r0 = host_frames(hosts[0], x)
        r1 = host_frames_fast(hosts[1], x)
        a, b = hosts
        assert r0 == r1, (n, r0, r1)
        assert a.prev_pc == b.prev_pc and a.frame == b.frame and bytes(a.stdout) == bytes(b.stdout), n
        ka = {k for k, p in a.mem.pages.items() if any(p)}
        kb = {k for k, p in b.mem.pages.items() if any(p)}
        assert ka == kb and all(a.mem.pages[k] == b.mem.pages[k] for k in ka), n
        reqs += r0 is not None
        n += len(x)
        s.drop(n)
        chunks += 1
    print(f"PROOF_RESULT: PROVEN host_frames_fast == host_frames on {n} reference tokens of the faithful E1M1 "
          f"stream after the frame-0 checkpoint ({chunks} chunks of random length, {reqs} request frames): equal "
          "memory pages, stdout, prev_pc, partial frame and request after every chunk")


if __name__ == "__main__":
    main()
