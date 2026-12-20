"""cuda/fdx.cu against fastdraft.c (host): expand on random records (every flag combination, extreme words) and on
real Doom records from the fast draft; mismatch kernel on planted differences.  *[draft -- AI-written, pending review]*
    fdx_check.py --dev cuda:1 [--n 20000000] [--out X.json]"""
import argparse
import json
import pickle
import time

import numpy as np
import torch

from c4_min.minparam_frames.fast_verify4 import fdx, ids
from c4_min.minparam_frames.fastdraft import FastDraft, expand_host


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--n", type=int, default=20_000_000)
    ap.add_argument("--doom-steps", type=int, default=4_000_000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ex = fdx()
    rng = np.random.default_rng(1)
    res = {}
    dev = torch.device(a.dev)

    def cmp(rec, tag):
        rec = np.ascontiguousarray(rec, np.uint32)
        h = expand_host(rec)[:35 * len(rec)]
        D = torch.empty(35 * len(rec) + 1, dtype=torch.int16, device=dev)
        D[:1].fill_(-1)
        ex.expand(torch.from_numpy(rec.view(np.int32)).to(dev), D, 1, ids())
        d = D.cpu().numpy().view(np.uint16)
        ok = bool(np.array_equal(d[1:], h)) and int(d[0]) == 0xFFFF
        res[tag] = dict(records=len(rec), tokens=len(h), equal=ok)
        return ok
    rec = rng.integers(0, 2 ** 32, size=(a.n, 8), dtype=np.uint64).astype(np.uint32)
    ext = np.array([0, 1, 0x7F, 0x80, 0xFF, 0x100, 0xFFFF, 0x10000, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF], np.uint32)
    m = rng.random(rec.shape) < 0.3
    rec[m] = ext[rng.integers(0, len(ext), size=int(m.sum()))]
    rec[:, 7] = (rng.integers(0, 8, size=a.n) | (rng.integers(0, 256, size=a.n) << 8)).astype(np.uint32)
    rec[:, 7] &= ~np.uint32(8)
    cmp(rec, "random")
    # real records: the fast draft from the e8d9b910 frame-0 checkpoint
    from c4_min.minparam_frames import e1m1_faithful as EF
    from c4_min.minparam_frames.frref import FastRef
    prog = EF.load_program("/home/alexlitz/c4_runs/steps_opt/r2_e_o2.c4img", None, True)
    fr = FastRef(prog, EF.make_tool("script", "word"))
    fr.load(pickle.load(open("/dev/shm/w8fd/refck_e/frame00_read.pkl", "rb"))["ref"])
    fd = FastDraft(fr, nw=4)
    buf = np.empty((240000 + 8, 8), np.uint32)
    n, tot, allok = 0, 0, True
    while tot < a.doom_steps:
        t, ev, dr, h, rr = fd.run_chunk(buf.ctypes.data, 1, 8400000, n, True, 4096, 64)
        fd.wait(*rr)
        k = (t + 1) // 35
        allok &= cmp(buf[:k], "doom")
        tot += k
        n += t + 1
    res["doom"] = dict(steps=tot, equal=bool(allok))
    fd.close()
    # mismatch: planted differences
    N = 8_400_000
    e = torch.randint(0, 300, (N,), dtype=torch.int16, device=dev)
    mm_ok = True
    for pdt in (torch.int64, torch.int32, torch.int16):
        for where in (None, 0, 5, N // 2, N - 1):
            p = e.to(pdt).clone()
            if where is not None:
                p[where] += 1
                p[min(N - 1, where + 7)] += 1
            out = torch.full((1,), N, dtype=torch.int64, device=dev)
            ex.mismatch(p, e, out)
            got = int(out.item())
            mm_ok &= got == (N if where is None else where)
    res["mismatch"] = dict(cases=15, equal=bool(mm_ok))
    # speed: expand 240,000 records (one 8.4M-token chunk)
    r = torch.from_numpy(rec[:240000].view(np.int32)).to(dev)
    D = torch.empty(35 * 240000 + 1, dtype=torch.int16, device=dev)
    torch.cuda.synchronize(dev)
    t0 = time.time()
    for _ in range(100):
        ex.expand(r, D, 1, ids())
    torch.cuda.synchronize(dev)
    res["expand_us_per_chunk"] = round((time.time() - t0) / 100 * 1e6, 1)
    res["all_equal"] = all(v["equal"] for v in res.values() if isinstance(v, dict))
    print(json.dumps(res))
    if a.out:
        open(a.out, "w").write(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
