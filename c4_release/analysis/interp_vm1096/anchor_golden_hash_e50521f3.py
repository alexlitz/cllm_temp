"""W-1096 lineage anchor: reproduce golden e50521f3 from the 16940bec tree.

Scratch extraction (one-time):
    mkdir -p /tmp/vm1096_e505/c4_release
    git archive 16940bec neural_vm src tools tests | tar -x -C /tmp/vm1096_e505/c4_release
    touch /tmp/vm1096_e505/c4_release/__init__.py

Mirrors tools/_isa_golden_hash.py (the golden gate, deleted from
minflop-canonical) exactly: build compile_full_vm_dynamic(disk_cache=False)
on CPU, SHA-256 the sorted state_dict.
"""

import hashlib
import os
import resource
import sys
import time

sys.path.insert(0, "/tmp/vm1096_e505/c4_release")
sys.path.insert(0, "/tmp/vm1096_e505")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "2")


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024


t0 = time.time()
import torch  # noqa: E402

from c4_release.neural_vm.unified_compiler.full_vm_compiler_dynamic import (  # noqa: E402
    compile_full_vm_dynamic,
)

model, layout = compile_full_vm_dynamic(disk_cache=False)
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
digest = h.hexdigest()
print(f"state_dict_sha256={digest}")
print(f"tensors={n_tensors} params={n_params}")
print(f"n_blocks={len(model.blocks)} d_model={getattr(model, 'd_model', '?')}")
print(f"wall {time.time()-t0:.1f}s  peak RSS {rss_gb():.2f} GB")
