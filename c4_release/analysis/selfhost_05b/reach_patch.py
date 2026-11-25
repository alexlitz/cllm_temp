"""Patch a memread weight dump (extract_weights.py format) with the 'reach' rescale of
L22 q-head 7 (the memory CAM query): sink lane 22 x sqrt(sink/7.96), recency lane 23 x rq.
Used only for the parameter sweep; the final variant is built by
c4_min/autonomous_qwen05b_reach.py and dumped from the real build.

    python3 reach_patch.py SRC_DIR DST_DIR SINK RQ
"""
import json, math, os, shutil, sys
import numpy as np


def patch(src, dst, sink, rq):
    z = dict(np.load(os.path.join(src, "weights.npz")))
    idx, val = z["L22_q_proj_idx"], z["L22_q_proj_val"].copy()
    s22 = idx[:, 0] == 7 * 64 + 22
    s23 = idx[:, 0] == 7 * 64 + 23
    assert s22.sum() == 1 and s23.sum() == 2
    val[s22] = (val[s22].astype(np.float64) * math.sqrt(sink / 7.96)).astype(np.float32)
    val[s23] = (val[s23].astype(np.float64) * rq).astype(np.float32)
    z["L22_q_proj_val"] = val
    os.makedirs(dst, exist_ok=True)
    np.savez_compressed(os.path.join(dst, "weights.npz"), **z)
    shutil.copy(os.path.join(src, "meta.json"), os.path.join(dst, "meta.json"))


if __name__ == "__main__":
    patch(sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]))
