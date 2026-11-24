#!/usr/bin/env python3
"""program_growth.py — where does the looping Doom PROGRAM's memory grow?

Starting from a reference checkpoint, runs the plain-bytes reference alone for
``--frames`` more frames.  After each frame it compares the nonzero-byte map
with the previous frame's and reports: bytes that became nonzero, the address
range they fall in, the highest nonzero heap address, the stack low-water
address, and the non-frame text the program printed during that frame.
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np

import common as C

sys.path.insert(0, C.DM)
from translate_signed import translate_doom_signed  # noqa: E402
import ref_frames as RF  # noqa: E402

STACK_PAGE = 0x0F00


def nz_map(ref):
    return {k: np.frombuffer(bytes(p), dtype=np.uint8) != 0
            for k, p in ref.flat.pages.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    os.chdir(C.WAD_DIR)
    code, data, argc_at, hdr = C.load_c4img()
    tcode, src = translate_doom_signed(code, argc_at)
    ref = C.make_reference_class()(tcode, bytes(data), hdr["stack_top"])
    t, doom = RF.load_ref_checkpoint(ref, pickle.load(open(a.ckpt, "rb")))
    rows = []
    prev = nz_map(ref)
    text = bytearray()
    state = dict(frame_done=False)
    ref.host.on_frame = lambda k, sha: state.update(frame_done=True, k=k, sha=sha)
    seen = len(ref.stdout)
    while len(rows) < a.frames:
        ref.step(None)
        t += 1
        if state["frame_done"]:
            state["frame_done"] = False
            cur = nz_map(ref)
            new_addrs = []
            cleared = 0
            for k, m in cur.items():
                p = prev.get(k)
                d = m if p is None else (m & ~p)
                if p is not None:
                    cleared += int((p & ~m).sum())
                if d.any():
                    new_addrs += [(k << 16) + int(o) for o in np.flatnonzero(d)]
            heap = [x for x in new_addrs if (x >> 16) < STACK_PAGE]
            heap_nz_top = max(((k << 16) + int(np.flatnonzero(m)[-1]))
                              for k, m in cur.items() if k < STACK_PAGE and m.any())
            row = dict(frame=state["k"], sha256=state["sha"],
                       nonzero_bytes=int(sum(int(m.sum()) for m in cur.values())),
                       became_nonzero=len(new_addrs), became_zero=cleared,
                       became_nonzero_heap=len(heap),
                       heap_new_min=hex(min(heap)) if heap else None,
                       heap_new_max=hex(max(heap)) if heap else None,
                       highest_nonzero_heap_address=hex(heap_nz_top),
                       touched_pages=len(cur))
            rows.append(row)
            print(row, flush=True)
            prev = cur
    res = dict(start_ckpt=os.path.basename(a.ckpt), frames=rows)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
