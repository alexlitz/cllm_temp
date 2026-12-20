"""host -> device upload of one chunk (240,000 VM steps) from page-locked (cudaHostRegister'ed) memory: the 35 tokens
(70 bytes per step) vs the 32-byte records + the device expansion kernel.  *[draft -- AI-written, pending review]*
    upload_bench.py --dev cuda:1"""
import argparse
import json
import time

import numpy as np
import torch

from c4_min.minparam_frames.fast_verify4 import fdx, ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--steps", type=int, default=240000)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dev = torch.device(a.dev)
    ex = fdx()
    n = a.steps
    rec = np.zeros((n, 8), np.uint32)
    tok = np.zeros(35 * n + 1, np.uint16)
    for arr in (rec, tok):
        with torch.cuda.device(dev):
            assert torch.cuda.cudart().cudaHostRegister(arr.ctypes.data, arr.nbytes, 1) == 0
    D = torch.empty(35 * n + 1, dtype=torch.int16, device=dev)
    res = {}
    for what in ("tokens", "records", "records+expand"):
        torch.cuda.synchronize(dev)
        t0 = time.time()
        for _ in range(a.reps):
            with torch.cuda.device(dev):
                if what == "tokens":
                    t = torch.from_numpy(tok.view(np.int16)).to(dev, non_blocking=True)
                else:
                    r = torch.from_numpy(rec.view(np.int32)).to(dev, non_blocking=True)
                    if what == "records+expand":
                        ex.expand(r, D, 1, ids())
        torch.cuda.synchronize(dev)
        dt = (time.time() - t0) / a.reps
        res[what] = dict(ms_per_chunk=round(dt * 1e3, 3), ns_per_step=round(dt / n * 1e9, 3),
                         bytes_per_step=70 if what == "tokens" else 32, GBps=round((70 if what == "tokens" else 32) * n / dt / 1e9, 2))
    print(json.dumps(res))
    if a.out:
        open(a.out, "w").write(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
