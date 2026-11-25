"""Provenance of the v2-reach memread dump (for prove_memcam.py).

1. The v2 memread dump (extract_weights.py of the v2 build; its own provenance job is
   05b-memread-dump-provenance-v2d) equals the v2 package sparse export on every dumped
   attention / FFN matrix (exact float32 equality, every non-zero).
2. The v2-reach sparse export differs from the v2 export only in the entries listed in its
   meta (L22 q_proj rows 470/471), and its state-dict sha256 is as recorded.
3. Writing the reach patch into the v2 dump gives a dump equal to the v2-reach export on
   every dumped matrix.  That patched dump (sha printed) is the one the memcam shards prove.

    python3 reach_provenance.py V2_DUMP_DIR V2_NPZ REACH_NPZ OUT_DUMP_DIR
"""
import json, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1]))
from reach_patch import patch                                  # noqa: E402
from c4_min import autonomous_qwen05b_reach as R               # noqa: E402

DM = 896
NAMES = {"q_proj": "self_attn.q_proj", "k_proj": "self_attn.k_proj", "v_proj": "self_attn.v_proj",
         "o_proj": "self_attn.o_proj", "gate_proj": "mlp.gate_proj", "up_proj": "mlp.up_proj",
         "down_proj": "mlp.down_proj"}


def npz_tensor(z, info, key):
    t = info["tensors"][key]
    d = np.zeros(int(np.prod(t["shape"])), dtype=np.float32)
    d[z[f"i{t['slot']}"]] = z[f"v{t['slot']}"]
    return d.reshape(t["shape"])


def dump_tensor(d, name, shape):
    out = np.zeros(shape, dtype=np.float32)
    idx, val = d[name + "_idx"], d[name + "_val"]
    out[idx[:, 0], idx[:, 1]] = val
    return out


def compare(dump, z, info, label):
    n = 0
    for L in range(24):
        for nm, full in NAMES.items():
            key = f"model.layers.{L}.{full}"
            a = npz_tensor(z, info, key + ".weight")
            b = dump_tensor(dump, f"L{L}_{nm}", a.shape)
            assert np.array_equal(a, b), (label, key)
            n += int(np.count_nonzero(a))
    return n


def main():
    v2dump, v2npz, rnpz, out = sys.argv[1:5]
    d2 = np.load(os.path.join(v2dump, "weights.npz"))
    z2 = np.load(v2npz); i2 = json.loads(bytes(z2["meta"]).decode())
    zr = np.load(rnpz); ir = json.loads(bytes(zr["meta"]).decode())
    assert i2["state_dict_sha256"].startswith("8306321d"), i2["state_dict_sha256"]
    assert ir["reach"]["base_state_dict_sha256"] == i2["state_dict_sha256"]
    n2 = compare(d2, z2, i2, "v2 dump vs v2 npz")
    # 2. reach npz vs v2 npz: only the recorded entries differ
    diff = []
    for key in sorted(i2["tensors"]):
        a, b = npz_tensor(z2, i2, key), npz_tensor(zr, ir, key)
        for pos in zip(*np.nonzero(a != b)):
            diff.append((key, tuple(int(p) for p in pos), float(a[pos]), float(b[pos])))
    want = [(R.Q_KEY, (r, c), o, n) for r, c, o, n in ir["reach"]["changed"]]
    assert sorted(diff) == sorted(want), (diff, want)
    # 3. patched dump == reach npz
    patch(v2dump, out, R.REACH_SINK, R.REACH_RQ)
    dr = np.load(os.path.join(out, "weights.npz"))
    nr = compare(dr, zr, ir, "reach dump vs reach npz")
    import hashlib
    sha = hashlib.sha256(open(os.path.join(out, "weights.npz"), "rb").read()).hexdigest()
    print(json.dumps(dict(v2_nonzero_matrices=n2, reach_nonzero_matrices=nr, changed=diff,
                          reach_state_dict_sha256=ir["state_dict_sha256"], reach_dump_sha256=sha)))
    print(f"PROOF_RESULT: PROVEN v2 memread dump == v2 package export on all 168 attention/FFN "
          f"matrices ({n2} non-zeros); v2-reach export differs from v2 only in {len(diff)} recorded "
          f"L22 q_proj entries; patched dump == v2-reach export (dump sha256 {sha[:12]}, "
          f"state dict {ir['state_dict_sha256'][:8]})")


if __name__ == "__main__":
    main()
