"""Rebake validation harness.

Builds the VM from a scratch golden extraction ($REBAKE_ROOT — patched or
not; the C4_REBAKE_* env flags select the fixes) and re-runs the EXISTING
W-1096 instruments (analysis/interp_vm1096/proof_*.py, fx8_immb.py) against
that build:

  * the T1-e oracle-tape step differentials (REAL vs DraftVM-oracle at every
    arbitrated PC/AX byte of every step; optional REAL vs DSL-interpreter
    triangle) over the phase batteries;
  * the production full_trace verdicts (FaithfulAutoregressiveRunner — the
    validated CPU form of the 1096 criterion) over the phase batteries.

The phase modules are imported as libraries only (their main() — which
asserts the golden hash and rewrites results/phase*.json — is never run);
their _report dicts are ignored.  Output: one JSON per run under
rebake/results/.

Usage:
  REBAKE_ROOT=<scratch> C4_REBAKE_X=1 python validate.py \
      --diff p1,p2,p3,p4,fx8,t1 --prod p1,p2,p3,p4,fx8 [--filter REGEX] \
      [--triangle] --out results/<name>.json
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import resource
import sys
import time

ROOT = os.environ.get("REBAKE_ROOT",
                      "/home/alexlitz/.claude/jobs/89327063/tmp/rebake_scratch")
os.environ["VM1096_GOLDEN_ROOT"] = ROOT
sys.path.insert(0, os.path.join(ROOT, "c4_release"))
sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
sys.path.insert(0, PARENT)

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("C4_SKIP_DIM_INTEGRITY", "1")
os.environ.setdefault("C4_SKIP_GATE_CHECK", "1")
os.environ.setdefault("C4_TEST_SPEC_K", "0")
os.environ.setdefault("C4_SMOKE_SPEC_K", "0")

import warnings  # noqa: E402

warnings.filterwarnings("ignore")

import proof_tranche1 as t1  # noqa: E402
import proof_phase1 as p1  # noqa: E402
import proof_phase2 as p2  # noqa: E402
import proof_phase3 as p3  # noqa: E402
import proof_phase4 as p4  # noqa: E402

GOLDEN_SHA = "1c04c3fd58f4c814ecf20811298d6b5f682dfcd7b3ca971a3da400fd18339d01"


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024


def build():
    import torch
    from neural_vm.unified_compiler.full_vm_compiler_dynamic import (
        compile_full_vm_dynamic,
    )
    t0 = time.time()
    # REBAKE_ALU_MODE=lookup (default): the compile_full_vm_dynamic() default
    # build — the one the golden hash 1c04c3fd and every W-1096 proof
    # instrument are defined on.  REBAKE_ALU_MODE=efficient: the PRODUCTION
    # decode build (BatchedPureNeuralRunner / tools/cpu_full_trace.py:
    # alu_mode="efficient", max_seq_len=4096).
    alu_mode = os.environ.get("REBAKE_ALU_MODE", "lookup")
    kw = {"alu_mode": alu_mode}
    if alu_mode == "efficient":
        kw["max_seq_len"] = 4096
    with contextlib.redirect_stdout(io.StringIO()):
        model, layout = compile_full_vm_dynamic(disk_cache=False, **kw)
    model = model.to("cpu").eval()
    h = hashlib.sha256()
    sd = model.state_dict()
    for key in sorted(sd.keys()):
        t = sd[key]
        if not isinstance(t, torch.Tensor):
            continue
        h.update(key.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(t.detach().to(torch.float64).cpu().numpy().tobytes())
    info = {
        "alu_mode": alu_mode,
        "state_dict_sha256": h.hexdigest(),
        "equals_golden_1c04c3fd": h.hexdigest() == GOLDEN_SHA,
        "n_blocks": len(model.blocks),
        "d_model": int(model.d_model),
        "n_params": sum(t.numel() for t in sd.values()
                        if isinstance(t, torch.Tensor)),
        "build_wall_s": round(time.time() - t0, 1),
    }
    return model, layout, info


# ---------------------------------------------------------------------------
# suites (the phase modules' own program generators)
# ---------------------------------------------------------------------------

def fx8_programs():
    import fx8_immb as fx8
    rows = fx8.corpus_immb_table()
    seen = set()
    progs = []
    for r in rows:
        if r["id"] in seen:
            continue
        seen.add(r["id"])
        progs.append({"name": f"immb_corpus_{r['id']}",
                      "bytecode": [int(h, 16) for h in r["bytecode"]],
                      "data": bytes(r["data"]),
                      "expected": r["expected"]})
    return progs


def diff_suite(name):
    if name == "t1":
        return t1.tranche_programs()
    if name == "p1":
        progs = p1.phase1_programs()
        c = p1.corpus_jmp_program()
        if c is not None:
            progs.append(c)
        return progs + p1.imm_disposition_programs() + p1.random_programs()
    if name == "p2":
        return p2.phase2_programs() + p2.random_programs()
    if name == "p3":
        return p3.alu_batteries() + p3.random_programs()
    if name == "fx8":
        return fx8_programs()
    raise KeyError(name)


def oracle_steps(bytecode, data=b"", stdin=""):
    from neural_vm.speculative import DraftVM
    vm = DraftVM(list(bytecode))
    vm.load_data(data)
    if stdin:
        vm.set_stdin(stdin)
    n = 0
    while not vm.halted and n < 400:
        if not vm.step():
            break
        n += 1
    return n


def prod_battery(name):
    P = t1.packed
    if name == "p1":
        # p1.production_full_trace's battery, verbatim (rebuilt via its source)
        return None  # handled by the module function
    if name == "p2":
        return [(p["name"], p["bytecode"], p.get("data", b""), "")
                for p in p2.phase2_programs()]
    if name == "fx8":
        return [(p["name"], p["bytecode"], p["data"], "")
                for p in fx8_programs()]
    return None


def run_production(model, layout, name):
    """Return the module's verdict rows for production battery `name`."""
    from neural_vm.verification.faithful_autoregressive import (
        FaithfulAutoregressiveRunner,
    )
    if name == "p1":
        return p1.production_full_trace(model, layout)
    if name == "p3":
        return p3.production_full_trace(model, layout)
    if name == "p4":
        return p4.production_full_trace(model, layout)
    bat = prod_battery(name)
    runner = FaithfulAutoregressiveRunner(model=model, layout=layout,
                                          disk_cache=False)
    verdicts = runner.run_batch_fail_fast(
        [b[1] for b in bat], data_list=[b[2] for b in bat],
        expected_steps_list=[oracle_steps(b[1], b[2]) for b in bat],
        max_steps=None, criterion="full_trace",
    )
    out = []
    for b, v in zip(bat, verdicts):
        row = {"name": b[0], "status": v.get("status"),
               "divergence_step": v.get("divergence_step"),
               "steps": v.get("steps"), "exit_code": v.get("exit_code")}
        out.append(row)
        print(f"[prod {name}] {b[0]:32s} -> {row['status']} "
              f"(div={row['divergence_step']}, exit={row['exit_code']})")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diff", default="")
    ap.add_argument("--prod", default="")
    ap.add_argument("--filter", default="")
    ap.add_argument("--triangle", action="store_true",
                    help="also run REAL vs DSL interpreter on every program")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    model, layout, info = build()
    flags = {k: v for k, v in sorted(os.environ.items())
             if k.startswith("C4_REBAKE")}
    rep = {"root": ROOT, "flags": flags, "build": info, "diff": {},
           "prod": {}}
    print("[build]", json.dumps(info), "flags", flags, flush=True)
    rx = re.compile(a.filter) if a.filter else None

    def dump():
        rep["wall_s"] = round(time.time() - t0, 1)
        rep["peak_rss_gb"] = round(rss_gb(), 2)
        with open(a.out, "w") as f:
            json.dump(rep, f, indent=1, default=str)

    for s in [x for x in a.diff.split(",") if x]:
        ts = time.time()
        if s == "p4":
            res = p4.step_differential(model, layout)
            rep["diff"]["p4"] = {"results": res}
        else:
            progs = diff_suite(s)
            if rx:
                progs = [p for p in progs if rx.search(p["name"])]
            for p in progs:
                p["triangle"] = bool(a.triangle)
            res = p3.step_differential_full(model, progs)
            rep["diff"][s] = {"results": res}
        rep["diff"][s]["wall_s"] = round(time.time() - ts, 1)
        print(f"[diff {s}] done in {time.time()-ts:.0f}s", flush=True)
        dump()
    for s in [x for x in a.prod.split(",") if x]:
        ts = time.time()
        rows = run_production(model, layout, s)
        if rx:
            rows = [r for r in rows if rx.search(r["name"])]
        rep["prod"][s] = {"rows": rows, "wall_s": round(time.time() - ts, 1)}
        print(f"[prod {s}] done in {time.time()-ts:.0f}s", flush=True)
        dump()
    dump()
    print("wrote", a.out)


if __name__ == "__main__":
    main()
