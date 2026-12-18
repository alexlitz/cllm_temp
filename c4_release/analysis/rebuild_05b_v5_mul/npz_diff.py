"""List the tensors (and row/col support) where two sparse exports differ.
  python npz_diff.py A.sparse.npz B.sparse.npz"""
import json, sys
import numpy as np
za, zb = np.load(sys.argv[1]), np.load(sys.argv[2])
ma, mb = (json.loads(bytes(z["meta"]).decode()) for z in (za, zb))
print("A", ma["state_dict_sha256"][:8], ma["nonzero"], " B", mb["state_dict_sha256"][:8], mb["nonzero"])
assert set(ma["tensors"]) == set(mb["tensors"])
for k in sorted(ma["tensors"], key=lambda s: (len(s), s)):
    ta, tb = ma["tensors"][k], mb["tensors"][k]
    ia, va = za[f"i{ta['slot']}"], za[f"v{ta['slot']}"]
    ib, vb = zb[f"i{tb['slot']}"], zb[f"v{tb['slot']}"]
    if ta["shape"] == tb["shape"] and np.array_equal(ia, ib) and np.array_equal(va, vb):
        continue
    da = dict(zip(ia.tolist(), va.tolist())); db = dict(zip(ib.tolist(), vb.tolist()))
    diff = [i for i in set(da) | set(db) if da.get(i, 0.0) != db.get(i, 0.0)]
    cols = ta["shape"][1] if len(ta["shape"]) > 1 else 1
    r = sorted({i // cols for i in diff}); c = sorted({i % cols for i in diff})
    print(f"{k}: {len(diff)} entries differ; rows {len(r)} [{r[0]}..{r[-1]}] cols {len(c)} [{c[0]}..{c[-1]}]")
