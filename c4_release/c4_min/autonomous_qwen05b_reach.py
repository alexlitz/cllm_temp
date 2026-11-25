"""v2-reach: the v2 0.5B VM with a longer memory-read age reach (OPT-IN variant).

docs/SELFHOST_05B.md.  The canonical v2 weights are not modified; this module produces a
NEW weight set from them.  Exactly two rows of one tensor change: the memory CAM query
(L22 q-head 7) on

  * RoPE pair 22 (the zero-sink lane, one entry on ONE):     x sqrt(REACH_SINK / 7.96)
  * RoPE pair 23 (the recency / load-gate lane, ONE and LMQ): x REACH_RQ

Only the query side is touched, so the shared kv group (and every other L22 q-head reading
it) is unchanged.  Effect on the score of a load row against a key (prove_memcam terms):
the sink level drops from 7.96 G^2 to REACH_SINK G^2 (still above the worst one-nibble
mismatch 7.924 G^2), and the recency term R_q R_k (cos + 0.25 sin) shrinks by REACH_RQ, so
a live exact match keeps beating the nearest END sink to a larger key age.  The cost is a
smaller recency step between equal-address keys (latest-wins proven from a larger gap).
Frontiers are proven by analysis/proof_05b_memread/prove_memcam.py on the patched dump.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

REACH_SINK = 7.94
REACH_RQ = 0.4
V2_SINK = 7.96
LAYER, QHEAD, SINK_LANE, REC_LANE, HD, DM = 22, 7, 22, 23, 64, 896
Q_KEY = f"model.layers.{LAYER}.self_attn.q_proj.weight"


def _scales():
    return {QHEAD * HD + SINK_LANE: math.sqrt(REACH_SINK / V2_SINK), QHEAD * HD + REC_LANE: REACH_RQ}


def patch_model(model):
    """In-place patch of a built (dense) v2 model.  Returns the list of changed entries."""
    import torch
    W = model.model.layers[LAYER].self_attn.q_proj.weight
    changed = []
    with torch.no_grad():
        for row, s in _scales().items():
            cols = torch.nonzero(W[row]).reshape(-1).tolist()
            for c in cols:
                old = float(W[row, c])
                W[row, c] = float(np.float32(np.float64(old) * s))
                changed.append((row, c, old, float(W[row, c])))
    return changed


def build(device=None, verbose=False):
    from . import autonomous_qwen05b_divmod_endpark as EP
    vm = EP.build(device=None, verbose=verbose)
    assert vm.version == 2
    vm.reach_patch = patch_model(vm.model)
    vm.version = "2-reach"
    if device:
        vm.model.to(device)
    return vm


def patch_sparse(src: Path, dst: Path) -> dict:
    """Patch a package sparse export (llmvm-sparse-v1) without densifying the model; the
    state-dict sha256 is recomputed tensor by tensor exactly as sparse_io does."""
    z = np.load(src)
    info = json.loads(bytes(z["meta"]).decode())
    arrays = {k: z[k] for k in z.files if k != "meta"}
    m = info["tensors"][Q_KEY]
    slot = m["slot"]
    idx, val = arrays[f"i{slot}"], arrays[f"v{slot}"].copy()
    changed = []
    for row, s in _scales().items():
        sel = (idx // DM) == row
        assert sel.sum() >= 1
        for k in np.nonzero(sel)[0]:
            old = val[k]
            val[k] = np.float32(np.float64(old) * s)
            changed.append((int(row), int(idx[k] % DM), float(old), float(val[k])))
    arrays[f"v{slot}"] = val
    h = hashlib.sha256()
    for key in sorted(info["tensors"]):
        t = info["tensors"][key]
        dense = np.zeros(int(np.prod(t["shape"])), dtype=np.float32)
        dense[arrays[f"i{t['slot']}"]] = arrays[f"v{t['slot']}"]
        h.update(key.encode())
        h.update(str(tuple(t["shape"])).encode())
        h.update(dense.tobytes())
        del dense
    new = dict(info, state_dict_sha256=h.hexdigest(), variant="v2-reach",
               reach=dict(sink=REACH_SINK, rq=REACH_RQ, changed=changed,
                          base_state_dict_sha256=info["state_dict_sha256"]))
    arrays["meta"] = np.frombuffer(json.dumps(new).encode(), dtype=np.uint8)
    np.savez_compressed(dst, **arrays)
    return new


if __name__ == "__main__":
    import sys
    r = patch_sparse(Path(sys.argv[1]), Path(sys.argv[2]))
    print(json.dumps({k: r[k] for k in ("state_dict_sha256", "reach", "nonzero")}, indent=1))
