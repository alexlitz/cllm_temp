#!/usr/bin/env python3
"""One-ulp basin of a v5 0.5B build (docs/BLOG_EVIDENCE_2026_12_23.md item 3b).
*[draft — AI-written, pending review]*

The existing basin tool (c4_min/_agent_a5_canonical_basin.py, docs/A5_CANONICAL_05B_BASIN.md)
builds the dense pre-v5 module and gates it with validate_divmod_integrated.run_batch; it cannot
run a v5 build (v5 prompts carry the anchor header and need the eviction runner).  This script
repeats ONLY its `ulp` stage on a v5 .sparse.npz, lean sparse execution throughout:

  * perturbation (same rule as the tool's mode "ulp"): every stored non-zero weight is moved, with
    probability f, by exactly one float32 ulp in a random direction; all other weights and all
    zeros stay bit-identical.  The perturbed arrays are written to a temporary .sparse.npz;
  * gate: the same 34 programs (validate_divmod_integrated.cases(): 15 operand pairs x DIV/MOD,
    mul_wrap, shr_sign, cmp_signed, chained); a program passes iff its whole emitted token stream
    equals the reference trace (reference of the build's own semantics, A.ref_steps);
  * execution: fast_qwen05b.LeanVM (CSR, CPU, float32) + unbounded_qwen05b.BoundedVM with
    eviction, plain one-token loop (as c4_min/run_v5_gate.py).

    python analysis/blog_evidence/basin_ulp_v5.py --npz ~/c4_runs/v5_mul/v5i_mulcmp.sparse.npz \
        --out analysis/blog_evidence/results/basin_ulp_7621d7b1.json
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

def _npz_arg():
    return os.path.expanduser(sys.argv[sys.argv.index("--npz") + 1])


# the reference VM must divide the way the build does: the manifest says which (signed builds
# are gated with LLMVM_SIGNED_DIVMOD=1, read at import time by the oracle modules)
if "--npz" in sys.argv and os.path.exists(_npz_arg() + ".json"):
    import json as _json
    os.environ["LLMVM_SIGNED_DIVMOD"] = str(_json.load(open(_npz_arg() + ".json")).get("signed_divmod", "0"))
if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable] + sys.argv, {**os.environ, "PYTHONHASHSEED": "0"})
for _k, _v in [("USE_TF", "0"), ("USE_FLAX", "0"), ("HF_HUB_OFFLINE", "1")]:
    os.environ.setdefault(_k, _v)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--fractions", type=float, nargs="+", default=[1e-5, 1e-4, 1e-3, 1e-2])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--scratch", default="/dev/shm/w14be_basin")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.npz = os.path.expanduser(a.npz)
    os.environ["LLMVM_05B_NPZ"] = a.npz
    torch.set_num_threads(a.threads)
    from c4_min import fast_qwen05b as FQ
    from c4_min import unbounded_qwen05b as UB
    from c4_min import validate_autonomous_longrun as LRV
    from c4_min import validate_divmod_integrated as VD
    from c4_min import autonomous_qwen05b_v5_fixes as FX5
    A, V = FQ.load_A()
    meta = json.loads(open(a.npz + ".json").read())
    z = dict(np.load(a.npz))
    vkeys = sorted(k for k in z if k.startswith("v") and k[1:].isdigit())
    total = sum(z[k].size for k in vkeys)
    assert all(z[k].dtype == np.float32 and bool((z[k] != 0).all()) for k in vkeys)
    cases = VD.cases()
    progs = []
    for name, (code, _want) in cases.items():
        trace = A.ref_steps(code, max_steps=20000)
        halted = bool(trace and trace[-1]["halt"])
        progs.append((name, code, FX5.build_prompt(A, code, anchor_base=FX5.anchor_base_for(meta)),
                      LRV.expected_tokens(A, trace, halted)))
    os.makedirs(a.scratch, exist_ok=True)
    tmp = os.path.join(a.scratch, "perturbed.sparse.npz")

    def gate(npz):
        vm = FQ.LeanVM(npz=npz, device="cpu")
        bvm = UB.BoundedVM(vm, A, evict=True, jump=0, w_tail=70)
        fr = meta["fetch_readout"]
        bvm.readout_group = (int(fr["layer"]), int(fr["kv_group"]))
        bvm.readout_layer = bvm.readout_group[0]
        ok, failed = 0, []
        for name, code, prompt, expected in progs:
            out = bvm.run(prompt, code, len(expected) + 70, A.T_HALT)
            if FQ.first_diff(out, expected) is None:
                ok += 1
            else:
                failed.append(name)
        return ok, failed

    t0 = time.time()
    base_ok, base_failed = gate(a.npz)
    print(json.dumps(dict(unperturbed=base_ok, of=len(progs), failed=base_failed, nonzero_stored=total)), flush=True)
    trials = []
    for f in a.fractions:
        for seed in range(a.seeds):
            rng = np.random.default_rng([seed, int(round(f * 1e9))])
            zz = dict(z)
            moved = 0
            for k in vkeys:
                v = z[k]
                pick = rng.random(v.size) < f
                up = rng.random(v.size) < 0.5
                toward = np.where(up, np.float32(np.inf), np.float32(-np.inf)).astype(np.float32)
                new = np.where(pick, np.nextafter(v, toward), v).astype(np.float32)
                moved += int((new.view(np.uint32) != v.view(np.uint32)).sum())
                zz[k] = new
            np.savez(tmp, **zz)
            shutil.copyfile(a.npz + ".json", tmp + ".json")
            ok, failed = gate(tmp)
            trials.append(dict(fraction=f, seed=seed, weights_moved=moved, passed=ok, of=len(progs), failed=failed))
            print(json.dumps(trials[-1]), flush=True)
    shutil.rmtree(a.scratch, ignore_errors=True)
    summary = []
    for f in a.fractions:
        tr = [t for t in trials if t["fraction"] == f]
        summary.append(dict(fraction=f, weights_moved=[min(t["weights_moved"] for t in tr), max(t["weights_moved"] for t in tr)],
                            mean_passed=sum(t["passed"] for t in tr) / len(tr), min_passed=min(t["passed"] for t in tr),
                            seeds_all_pass=sum(t["passed"] == len(progs) for t in tr), seeds=len(tr)))
    rep = dict(npz=a.npz, weights_sha256=meta["sha256"], signed_divmod_reference=os.environ["LLMVM_SIGNED_DIVMOD"], nonzero_stored=total, programs=len(progs),
               unperturbed_passed=base_ok, unperturbed_failed=base_failed,
               execution="LeanVM (CSR, CPU float32) + BoundedVM eviction, plain one-token loop",
               perturbation="each stored non-zero weight moved by one float32 ulp (random direction) with probability f",
               seconds=round(time.time() - t0, 1), summary=summary, trials=trials)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1))
    print(json.dumps(dict(summary=summary, seconds=rep["seconds"]), indent=1))


if __name__ == "__main__":
    main()
