"""List a set's programs with their v5 stream length (prompt + reference trace): python list_programs.py NPZ SET OUT.json"""
import json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cif_v5_run as R
npz = os.path.abspath(os.path.expanduser(sys.argv[1])); os.environ["LLMVM_05B_NPZ"] = npz
rec = json.loads(Path(npz + ".json").read_text())
from c4_min import fast_qwen05b as FQ, validate_autonomous_longrun as LRV, autonomous_qwen05b_v5_fixes as FX5
A, V = FQ.load_A()
out = []
for e in R.programs(sys.argv[2], A, V):
    tr = A.ref_steps(e["code"], max_steps=100000)
    if not (tr and tr[-1]["halt"]):
        continue
    p = FX5.build_prompt(A, e["code"], anchor_base=FX5.anchor_base_for(rec))
    out.append(dict(id=e["id"], desc=e["desc"], prompt=len(p), tokens=len(p) + len(LRV.expected_tokens(A, tr, True))))
out.sort(key=lambda x: (x["tokens"], x["id"]))
Path(sys.argv[3]).write_text(json.dumps(out, indent=1)); print(len(out), sum(x["tokens"] <= 5033 for x in out))
