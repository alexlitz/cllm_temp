"""The 0.5B C4-C bundler (c4bundler.c) as compiler32 bytecode on the package reference c4 VM, with memory
accounting.  *[draft — AI-written, pending review]*  docs/CHECKLIST_ONNX_BUNDLER_QUINE.md §9.7.

    python analysis/w14_05b_driver/bundler_refvm.py --model M.onnx --npz V.sparse.npz --idx 0 --out x.json
        [--onnx-bytes N]      probe: bundle only the first N bytes of the graph (the bundler treats the graph
                              as opaque bytes; the Python bundler is given the same truncated bytes)
        [--bundler FILE]      another c4bundler source (the pre-wave-14 one, for the memory measurement)

Pass = the reference VM's stdout equals bundler.py's bundle text byte for byte (and the native gcc -m32 build
of the same bundler source gives the same bytes).  Reports VM steps, wall time, peak RSS, the number of
memory cells the VM holds and the size of the file runner's call log.  The reference VM and its file runner
are the package's, unchanged (loader layout above_data, as every bundle / runtime run on the reference VM).
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, "PYTHONHASHSEED": "0"})
os.environ.setdefault("LLMVM_SIGNED_DIVMOD", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hf_release/c4-vm-minflop"))
sys.path.insert(0, str(ROOT / "tests"))

from c4_min.onnx_c4 import build as B, bundler as BD, bundle_gate as BG  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--idx", type=int, default=0, help="test_suite_1000 index (program 100000 + idx)")
    ap.add_argument("--onnx-bytes", type=int, default=0)
    ap.add_argument("--bundler", type=Path, default=B.HERE / "c4bundler.c")
    ap.add_argument("--max-steps", type=int, default=10 ** 11)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from c4vm_minflop import api as PKG
    from c4vm_minflop.abi import ref_trace_compiler_abi, STACK_TOP
    from c4_min.onnx_c4 import gate05b as G5
    from test_suite_1000 import generate_test_programs
    FQ, LRV, FX5, A05, V05, _meta = G5.load(a.npz)
    onnx_bytes = a.model.read_bytes()
    full_len = len(onnx_bytes)
    if a.onnx_bytes:
        onnx_bytes = onnx_bytes[:a.onnx_bytes]
    work = B.BUILD / "bundler_refvm"
    work.mkdir(parents=True, exist_ok=True)
    cc = BG.gcc(BG.COMPILER, work / "c4cc")
    src, expected, desc = generate_test_programs()[a.idx]
    lst = BG.listing_of(cc, PKG.link_stdlib(src))
    nums = [int(x) for x in lst.split()]
    words = nums[1:1 + nums[0]]
    code = BD.code_from_words(words)
    trace = A05.ref_steps(code, max_steps=20000)
    want = LRV.expected_tokens(A05, trace, True)
    flags, mt = B.F_TOKENS | B.F_EXIT, len(want) + 35
    py_text = BD.bundle_text(onnx_bytes, code, flags, mt)
    cont = BG.container(lst, onnx_bytes, flags, mt)
    bsrc = a.bundler.read_text()
    # native build of the same bundler source
    import hashlib
    tag = hashlib.sha256(bsrc.encode()).hexdigest()[:12]
    (work / f"cb_{tag}.c").write_text(bsrc)
    cb = BG.gcc(work / f"cb_{tag}.c", work / f"cb_{tag}")
    nat = subprocess.run([str(cb)], input=cont, capture_output=True).stdout.decode("latin-1")
    # the reference VM (refvm_run.ref_run's steps, keeping the memory and the runner for the accounting)
    lay = PKG.loader_layout(bsrc, "above_data")
    vcode, mem_init = PKG.compile_c(bsrc, ["c4bundler"], argv_base=lay["argv_base"], heap_ptr=lay["heap_ptr"])
    t0 = time.time()
    regs, mem, runner = ref_trace_compiler_abi(vcode, a.max_steps, cont, mem_init, sp_init=STACK_TOP, heap=lay["heap"])
    dt = time.time() - t0
    out = bytes(runner.stdout).decode("latin-1")
    log_chars = sum(len(x) + len(y) for x, y in runner.log)
    rep = dict(program=100000 + a.idx, desc=desc, bundler=str(a.bundler), bundler_sha256=hashlib.sha256(bsrc.encode()).hexdigest(),
               onnx_bytes=len(onnx_bytes), onnx_bytes_full=full_len, container_bytes=len(cont), bundle_bytes=len(py_text),
               native_identical=nat == py_text, refvm_identical=out == py_text, refvm_stdout_bytes=len(out),
               vm_steps=regs.get("steps"), vm_code=len(vcode), s=round(dt, 1), exit=regs["ax"],
               heap_ptr=lay["heap_ptr"], layout="above_data",
               vm_mem_cells=len(mem), runner_log_entries=len(runner.log), runner_log_chars=log_chars,
               peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep), flush=True)
    ok = rep["native_identical"] and rep["refvm_identical"]
    part = f"the first {len(onnx_bytes)} of {full_len} graph bytes (probe)" if a.onnx_bytes else f"the whole {full_len}-byte graph"
    line = (f"C4-C bundler ({a.bundler.name} {rep['bundler_sha256'][:8]}) as compiler32 bytecode on the reference c4 VM (loader above_data, "
            f"VM and file runner unchanged), llmvm-qwen2.5-0.5b graph {a.model.parent.name}, program {100000 + a.idx}, {part}: "
            f"output == Python bundler byte for byte: {rep['refvm_identical']} ({len(py_text)} bytes; native gcc build identical: "
            f"{rep['native_identical']}); {rep['vm_steps']} VM steps, {rep['s']} s, peak RSS {rep['peak_rss_mb']} MB, "
            f"{rep['vm_mem_cells']} memory cells, {rep['runner_log_entries']} runner log entries")
    if a.onnx_bytes:
        print("PROOF_RESULT: INCONCLUSIVE " + line)
        return 2
    print(("PROOF_RESULT: PROVEN " if ok else "PROOF_RESULT: REFUTED ") + line)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
