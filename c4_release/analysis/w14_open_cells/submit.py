"""Submit the wave-14 open-cell jobs to the proof queue (TEST jobs, CPU only).
*[draft — AI-written, pending review]*  docs/CHECKLIST_ONNX_BUNDLER_QUINE.md §11.

    python3 analysis/w14_open_cells/submit.py bundlers          # fp64 + fp32 bundler gates, whole corpus, 8 shards each
    python3 analysis/w14_open_cells/submit.py bundle-mixed      # a mixed-plan bundle on the reference c4 VM
    python3 analysis/w14_open_cells/submit.py refvm KIND PID [TIMEOUT_S]   # stand-alone C4-C runtime on the reference VM

The jobs run in the frozen worktree QCWD (minflop-canonical ce8a9c65c); nothing in it is edited.
"""
import json
import os
import sys

Q = os.path.expanduser("~/c4_runs/proof_queue")
QCWD = "/home/alexlitz/c4_wt/w14-open-cells-q/c4_release"
PY = "/home/alexlitz/.pyenv/versions/3.12.6/bin/python3"
OUT = "analysis/w14_open_cells"
NET = {"fp64": "fp64 Doom-variant frame network cc937c27", "fp32": "fp32 Doom-variant frame network 8b5d4fe1",
       "mixed-plan": "mixed-plan Doom-variant frame network 1b63ba67 (FLOAT + DOUBLE tensors)"}


def put(job):
    job.setdefault("threads", 1)
    job.setdefault("mem_gb", 4)
    job.setdefault("method", "TEST")
    job.setdefault("author", "wave14-open-cells-cpu")
    job.setdefault("domain", job["claim"])
    for d in ("pending", "running", "done"):
        if os.path.exists(f"{Q}/{d}/{job['id']}.json"):
            print("exists, skipped:", job["id"])
            return
    tmp = f"{Q}/.{job['id']}.tmp"
    json.dump(job, open(tmp, "w"), indent=1)
    os.rename(tmp, f"{Q}/pending/{job['id']}.json")
    print("submitted:", job["id"], job["timeout_s"])


def bundlers():
    for kind in ("fp64", "fp32"):
        for i in range(8):
            to = 18000 if i == 6 else 7200          # shard 6 holds program 100734 (292,916 tokens)
            put(dict(
                id=f"w14oc-bundlers-{kind}-all-{i}of8",
                target=f"bundlers (bundler.py + C4-C c4bundler.c) for the {NET[kind]}, whole test_suite_1000",
                claim=(f"TEST: bundlers (Python bundler.py and C4-C c4bundler.c) for the {NET[kind]}: "
                       f"test_suite_1000 programs with index = {i} mod 8 (every program of the shard, 137): "
                       "C4-C bundler output == Python bundler byte for byte; bundle (one C file: runtime + .onnx + "
                       "bytecode, gcc -m32) emitted tokens == reference and exit == reference mod 256 "
                       "(the system_prompt.c listing == compiler32 comparison is recorded per program in the "
                       "result file, not in the verdict line)"),
                cwd=QCWD, timeout_s=to,
                cmd=(f"C4ONNX_BUILD=/tmp/w14oc_q_b{kind}_{i} {PY} -m c4_min.onnx_c4.bundle_gate --kind {kind} "
                     f"--every 1 --shard {i}/8 --out {OUT}/bundle_{kind}_all_{i}of8.json")))


def bundle_mixed():
    put(dict(
        id="w14oc-bundle-refvm-mixed-100000",
        target="llmvm-mixed frame network (kind mixed-plan, fp32 cells in float32): a bundle on the reference c4 VM",
        claim=("TEST: BUNDLE (C4-C ONNX runtime + mixed-plan Doom-variant frame network 1b63ba67 + program 100000 "
               "bytecode, one C file) compiled by compiler32 and run as bytecode on the package reference c4 VM "
               "with the package loader layout above_data (stdlib __heap_ptr set by the loader; no wrapper, no "
               "preset): every emitted token == reference incl. HALT, stdout == native gcc build"),
        cwd=QCWD, timeout_s=28800,
        cmd=(f"C4ONNX_BUILD=/tmp/w14oc_q_bundle_mixed C4ONNX_MODEL=/tmp/w14oc_q_bundle_mixed.onnx {PY} -m "
             f"c4_min.onnx_c4.refvm_run --bundle --select --kind mixed-plan --pid 100000 "
             f"--out {OUT}/bundle_refvm_mixed_100000.json")))


def refvm(kind, pid, timeout_s):
    tag = "mixed" if kind == "mixed-plan" else kind
    put(dict(
        id=f"w14oc-c4onnx-refvm-{tag}-{pid}",
        target=f"C4-C ONNX runtime on the reference c4 VM, {NET[kind]}",
        claim=(f"TEST: softfloat.c+exp64.c+c4onnx.c compiled by compiler32 (api.compile_c, default loader) run as "
               f"bytecode on the package reference c4 VM, stdin = the {NET[kind]} step graph + corpus 1096 program "
               f"{pid}, row selection: every emitted token == the reference stream incl. HALT, and the VM's stdout "
               "== the native gcc build's"),
        cwd=QCWD, timeout_s=timeout_s,
        cmd=(f"C4ONNX_BUILD=/tmp/w14oc_q_rv_{tag}_{pid} C4ONNX_MODEL=/tmp/w14oc_q_rv_{tag}_{pid}.onnx {PY} -m "
             f"c4_min.onnx_c4.refvm_run --kind {kind} --pid {pid} --select "
             f"--out {OUT}/refvm_{tag}_{pid}.json")))


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "bundlers":
        bundlers()
    elif what == "bundle-mixed":
        bundle_mixed()
    elif what == "refvm":
        refvm(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 28800)
