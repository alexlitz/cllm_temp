"""FX8-d re-run on a scratch build: production full_trace on the 11 corpus
IMM >= 0x1000 programs WITH the decoded exit code (fx8_immb.production_verdicts,
which validate.py's generic production row does not record).

  REBAKE_ROOT=<scratch> [REBAKE_ALU_MODE=efficient] C4_REBAKE_...=1 \
      python immb_fx8_exit.py OUT.json
"""
import contextlib
import hashlib
import io
import json
import os
import sys

ROOT = os.environ.get("REBAKE_ROOT",
                      "/home/alexlitz/.claude/jobs/89327063/tmp/rebake_scratch_immb")
os.environ["VM1096_GOLDEN_ROOT"] = ROOT
sys.path.insert(0, os.path.join(ROOT, "c4_release"))
sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import torch  # noqa: E402

import fx8_immb as fx8  # noqa: E402
from neural_vm.unified_compiler.full_vm_compiler_dynamic import (  # noqa: E402
    compile_full_vm_dynamic,
)

alu_mode = os.environ.get("REBAKE_ALU_MODE", "lookup")
kw = {"alu_mode": alu_mode}
if alu_mode == "efficient":
    kw["max_seq_len"] = 4096
with contextlib.redirect_stdout(io.StringIO()):
    model, layout = compile_full_vm_dynamic(disk_cache=False, **kw)
model = model.to("cpu").eval()
h = hashlib.sha256()
sd = model.state_dict()
for k in sorted(sd):
    t = sd[k]
    if isinstance(t, torch.Tensor):
        h.update(k.encode()); h.update(str(tuple(t.shape)).encode())
        h.update(t.detach().to(torch.float64).cpu().numpy().tobytes())
fx8.model, fx8.layout = model, layout
rows = fx8.corpus_immb_table()
out = fx8.production_verdicts(rows)
rep = {"alu_mode": alu_mode, "state_dict_sha256": h.hexdigest(),
       "flags": {k: v for k, v in os.environ.items() if k.startswith("C4_REBAKE")},
       "rows": out,
       "n_pass": sum(r["status"] == "pass" for r in out),
       "n_exit_matches_expected": sum(r["exit_matches_expected"] for r in out)}
json.dump(rep, open(sys.argv[1], "w"), indent=1, default=str)
print("SUMMARY", rep["alu_mode"], rep["state_dict_sha256"][:12],
      rep["n_pass"], rep["n_exit_matches_expected"])
