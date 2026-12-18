"""horizons_gpu.py -- the horizon cases of horizons.py on the GPU evaluator (gpu_frames2).
*[draft -- AI-written, pending review]*  docs/HORIZONS.md

Teacher-forced: the prompt and the reference stream are fed in chunks with explicit int64
positions (start S, optional gap G before SEED); after the END row of step k every memory-head
cache entry is aged by D (positions - D; S >= D keeps them >= 0).  Every next-token argmax is
compared with the reference stream.

    python -m c4_min.minparam_frames.horizons_gpu --cases cases.json --out out.json --dev cuda:1
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from c4_min.minparam_frames import horizons as H


def wait_gpu(dev, need_gib):
    i = torch.device(dev).index
    while True:
        free, _ = torch.cuda.mem_get_info(i)
        if free / 2 ** 30 >= need_gib:
            return
        print(json.dumps(dict(waiting_for_gpu=dev, free_gib=round(free / 2 ** 30, 1))), flush=True)
        time.sleep(60)


def run_gpu(build, code, start, gap, age, age_after_step, dev):
    from c4_min.minparam_frames import codec as C
    from c4_min.minparam_frames.gpu_frames2 import GpuFrameRunner2
    spec, comp = H.get(build)
    kw = H.BUILDS[build][1]
    ref, exp, prompt = H._reference(code, kw.get("signed_divmod", False), kw.get("fetch24", False))
    seq = prompt + exp[:-1]
    seed_at = prompt.index(C.L_SEED)
    pos = np.arange(len(seq), dtype=object) + start
    pos[seed_at:] += gap
    pos = np.array([int(p) for p in pos], dtype=np.int64)      # raises if a position >= 2^63
    R = GpuFrameRunner2(comp, dev=dev, evict=True, check=True)
    cuts = [0]
    if age:
        ends = [i for i, t in enumerate(seq) if i >= len(prompt) and t == C.L_END]
        cuts.append(ends[age_after_step] + 1)
    cuts.append(len(seq))
    preds = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        for i in range(a, b, 4096):
            j = min(b, i + 4096)
            preds += R.feed_chunk(seq[i:j], positions=pos[i:j]).tolist()
        if age and b == cuts[1]:
            seen = set()
            for lc, L in zip(R.caches, R.L):
                if lc is None:
                    continue
                for c, hd in zip(lc, L["heads"]):
                    if hd["h"].role == "memory" and id(c) not in seen:
                        seen.add(id(c))
                        c.pos = c.pos - age
                        c._grp = None
    got = preds[len(prompt) - 1:]
    bad = next((i for i, (x, y) in enumerate(zip(got, exp)) if x != y), None)
    return dict(exact=bad is None, first_bad=None if bad is None else
                dict(index=bad, step=bad // 35, offset=bad % 35, got=int(got[bad]), expected=int(exp[bad])),
                tokens=len(exp), first_pos=int(pos[0]), last_pos=int(pos[-1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--need-gib", type=float, default=3.0)
    a = ap.parse_args()
    cases = json.loads(a.cases.read_text())
    done = json.loads(a.out.read_text()) if a.out.exists() else {}
    progs = H.programs()
    wait_gpu(a.dev, a.need_gib)
    for c in cases:
        key = json.dumps(c, sort_keys=True)
        if key in done:
            continue
        t0 = time.time()
        if c["prog"].startswith("c88:") and H.get_prog(c["prog"]) is None:
            continue
        try:
            r = run_gpu(c["build"], H.get_prog(c["prog"]), int(c.get("start", 0)), int(c.get("gap", 0)),
                        int(c.get("age", 0)), c.get("age_after_step", 3), a.dev)
        except Exception as e:  # noqa
            r = dict(exact=False, error=repr(e)[:400])
        r["fingerprint"] = H.get(c["build"])[0].fingerprint()[:8]
        r["seconds"] = round(time.time() - t0, 1)
        done[key] = dict(case=c, evaluator="gpu_frames2", **r)
        print(json.dumps(done[key]), flush=True)
        tmp = a.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(done, indent=1))
        tmp.rename(a.out)


if __name__ == "__main__":
    main()
