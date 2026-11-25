"""Run a proof/complete-all 0.5B tool (cif_run.py / order_cex.py / internal_order_cex.py) on a
sparse export other than the package's, e.g. the v4-divide candidate.

  python on_weights.py NPZ order_cex.py --set divgate --order posfirst --where all
  python on_weights.py NPZ cif_run.py --set divgate --shard 0/4

The export's own meta (state-dict sha256 + non-zero count) becomes p05b_model's SHA / NONZERO,
so every downstream assertion and every PROOF_RESULT line names the weights actually loaded.
The sha is also checked against the build record NPZ.json written by build_v4.py.
"""
import json, os, runpy, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
CA = HERE.parent / "proof_complete_all"
sys.path.insert(0, str(CA)); sys.path.insert(0, str(HERE.parent / "proof_05b_step"))
import p05b_model as PM  # noqa: E402

npz = Path(sys.argv[1]).expanduser().resolve()
tool = sys.argv[2]
meta = json.loads(bytes(np.load(npz)["meta"]).decode())
rec = json.loads(Path(str(npz) + ".json").read_text())
assert rec["sha256"] == meta["state_dict_sha256"], (rec["sha256"], meta["state_dict_sha256"])
PM.NPZ, PM.SHA, PM.NONZERO = npz, meta["state_dict_sha256"], meta["nonzero"]
print(f"[on_weights] {npz.name}: state-dict sha256 {PM.SHA} nonzero {PM.NONZERO} divide {rec.get('divide')}", flush=True)
path = (HERE.parent / tool) if "/" in tool else (CA / tool)   # e.g. proof_05b_step/p05b_coo_locate.py
os.chdir(path.parent)
sys.argv = [str(path)] + sys.argv[3:]
runpy.run_path(str(path), run_name="__main__")
