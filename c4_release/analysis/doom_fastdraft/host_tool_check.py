"""CPU check of loop v4's host side on real records: record decode into a host, every request answered by the host's
own tool (PRTF through fast_verify4.HostPrintf, NS_FD_PRINTF_CHECK=1 compares each call with doom_frames.printf) and
compared with the draft's delivered bytes; frames detected by the host's tool == the reference frames.
*[draft -- AI-written, pending review]*
    host_tool_check.py --ckpt refck/frame00_read.pkl --img IMG [--compact 1 --planar word] --frames 10"""
import argparse
import json
import os
import pickle
import time

import numpy as np

os.environ.setdefault("NS_FD_PRINTF_CHECK", "1")
from c4_min.minparam_frames import codec as C, e1m1_faithful as EF  # noqa: E402
from c4_min.minparam_frames.doom_run import Host  # noqa: E402
from c4_min.minparam_frames.fast_verify4 import HostPrintf, host_records  # noqa: E402
from c4_min.minparam_frames.fastdraft import FastDraft  # noqa: E402
from c4_min.minparam_frames.frref import FastRef  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--img", required=True)
    ap.add_argument("--compact", type=int, default=1)
    ap.add_argument("--planar", default="word")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    planar = a.planar if a.planar not in ("0", "") else False
    prog = EF.load_program(a.img, None, bool(a.compact))
    wad = EF.E.read_wad()
    fr = FastRef(prog, EF.make_tool("script", planar, wad))
    fr.load(pickle.load(open(a.ckpt, "rb"))["ref"])
    while True:
        f, ev = fr.step()
        if ev is None:
            break
    host = Host(prog, EF.make_tool("script", planar, wad))
    host.tool.slot = prog.get("slot", 8)
    host.mem.pages = {k: bytearray(p) for k, p in fr.mem.pages.items()}
    host.n_input = fr.n_input
    host.tool.load(fr.tool.state())
    host.stdout = host.tool.stdout
    host.prev_pc = fr.pc
    hp = HostPrintf(host)
    nf0 = len(host.tool.frames)
    fd = FastDraft(fr, nw=4)
    rec = np.empty((240000 + 8, 8), np.uint32)
    n, reqs, bad = 0, 0, None
    t0 = time.time()
    t_tool = 0.0
    while len(host.tool.frames) - nf0 < a.frames and bad is None:
        t, ev, dr, halted, rr = fd.run_chunk(rec.ctypes.data, 1, 8400000, n, True, 4096, 64)
        fd.wait(*rr)
        k = (t + 1) // 35
        o = 0
        for s_ in sorted(x for x in ev if n <= x <= n + t):
            e = (s_ - n) // 35 + 1
            req = host_records(host, rec[o:e])
            assert req is not None
            tt = time.time()
            add = host.tool.handle(req[1], req[2], req[3], host.mem)
            t_tool += time.time() - tt
            if bytes(add) != bytes(ev[s_]):
                bad = dict(index=s_, op=req[1])
                break
            i0 = host.n_input
            for j, b in enumerate(add):
                host.mem.wb(C.STDIN_BASE + i0 + j, b)
            host.n_input += len(add)
            reqs += 1
            o = e
        if bad is None and o < k:
            assert host_records(host, rec[o:k]) is None
        n += t + 1
    fd.close()
    want = EF.script_ref_frames() if not a.compact else None
    frames = host.tool.frames[nf0:]
    r = dict(frames=len(frames), frame_sha256=[x[:12] for x in frames], requests=reqs, mismatch=bad,
             printf_native=hp.n_native, printf_python=hp.n_python, printf_checked=hp.n_checked,
             host_tool_s=round(t_tool, 3), wall_s=round(time.time() - t0, 2), steps=n // 35,
             host_tool_ns_per_step=round(t_tool / (n / 35) * 1e9, 3))
    if want:
        r["frames_equal_script26"] = sum(1 for i, s in enumerate(frames) if want.get(nf0 + i) == s)
    print(json.dumps(r))
    if a.out:
        open(a.out, "w").write(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
