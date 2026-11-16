"""Rebake: build compile_full_vm_dynamic(disk_cache=False) from a scratch
golden extraction ($REBAKE_ROOT, default the rebake scratch) under the
current environment flags and print the state_dict SHA-256 (same recipe as
anchor_golden_hash.py / tools/_isa_golden_hash.py)."""

import hashlib
import json
import os
import resource
import sys
import time

ROOT = os.environ.get("REBAKE_ROOT", "/home/alexlitz/.claude/jobs/89327063/tmp/rebake_scratch")
sys.path.insert(0, os.path.join(ROOT, "c4_release"))
sys.path.insert(0, ROOT)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "2")

t0 = time.time()
import torch  # noqa: E402

from c4_release.neural_vm.unified_compiler.full_vm_compiler_dynamic import (  # noqa: E402
    compile_full_vm_dynamic,
)

# REBAKE_ALU_MODE=lookup (default; the golden-hash recipe) | efficient (the
# production decode build: alu_mode="efficient", max_seq_len=4096).
ALU_MODE = os.environ.get("REBAKE_ALU_MODE", "lookup")
_kw = {"alu_mode": ALU_MODE}
if ALU_MODE == "efficient":
    _kw["max_seq_len"] = 4096
model, layout = compile_full_vm_dynamic(disk_cache=False, **_kw)
h = hashlib.sha256()
sd = model.state_dict()
n_tensors, n_params = 0, 0
for key in sorted(sd.keys()):
    t = sd[key]
    if not isinstance(t, torch.Tensor):
        continue
    n_tensors += 1
    n_params += t.numel()
    h.update(key.encode("utf-8"))
    h.update(str(tuple(t.shape)).encode("utf-8"))
    h.update(t.detach().to(torch.float64).cpu().numpy().tobytes())
out = {
    "root": ROOT,
    "alu_mode": ALU_MODE,
    "flags": {k: v for k, v in sorted(os.environ.items()) if k.startswith("C4_REBAKE")},
    "state_dict_sha256": h.hexdigest(),
    "tensors": n_tensors,
    "params": n_params,
    "n_blocks": len(model.blocks),
    "d_model": getattr(model, "d_model", None),
    "wall_s": round(time.time() - t0, 1),
    "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024, 2),
}
print("REBAKE_HASH " + json.dumps(out))
