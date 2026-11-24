# usage (from c4_release/): PYTHONHASHSEED=0 [NT=threads] python analysis/canonical_fastpaths/plain_check_q05b.py IDX NTOK DEVICE OUT.json
"""Plain package run_ar (stock HF Qwen2 forward, dense) on one 1,096 program, up to N tokens; first diff vs reference."""
import sys, json, time, os
sys.argv = [sys.argv[0]] + sys.argv[1:]
idx, ntok, dev, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
sys.path.insert(0, '.')
import c4_min.fast_qwen05b as F
import torch
torch.set_num_threads(int(os.environ.get("NT","1")))
A, V = F.load_A()
e = [x for x in F.entries_for(V, 'corpus1096', A) if x['id'] == idx][0]
prompt, expected, ref = F.draft(A, V, e['code'], 10000)
sys.path.insert(0, str(F.PKG))
from llmvm_qwen05b import api
if dev.startswith('cuda'):
    while torch.cuda.mem_get_info(dev)[0] < 4 * 2**30:
        time.sleep(20)
model = api.load_sparse(F.NPZ, device=dev)
t0 = time.perf_counter()
with torch.no_grad():
    em, n = A.run_ar(model, prompt, ntok)
dt = time.perf_counter() - t0
bad = F.first_diff(em, expected[:len(em)])
r = dict(id=idx, device=dev, tokens=len(em), seconds=dt, tokens_per_s=len(em)/dt, first_bad_token=bad,
         first_bad_step=None if bad is None else bad // 35, host=F.host_state())
print(json.dumps(r)); open(out, 'w').write(json.dumps(r, indent=1))
