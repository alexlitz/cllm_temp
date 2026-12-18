"""The C4-C ONNX runtime running llmvm-qwen2.5-0.5b, as c4 BYTECODE on the reference c4 VM.
*[draft — AI-written, pending review]*  docs/CHECKLIST_ONNX_BUNDLER_QUINE.md §9.

The runtime (softfloat.c + exp64.c + c4onnx.c + main_stdin.c) is compiled by compiler32 (the package's
api.compile_c, as refvm_run.ref_run) and executed by the package's plain Python c4 interpreter
(abi.ref_trace_compiler_abi); its stdin is the payload (0.5B step graph .onnx + the program's bytecode).
The same payload is run by the native gcc build; the verdict compares the reference VM's stdout with the
native stdout and the emitted tokens with the reference trace.

--max-steps caps the reference VM (a measured prefix: the runtime prints "P<n>" after each prefill row
with --progress, so the prefix shows VM steps per graph run).

    python -m c4_min.onnx_c4.refvm05b --model M.onnx --npz V.sparse.npz --spec corpus1096:0 --out x.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable, "-m", "c4_min.onnx_c4.refvm05b", *sys.argv[1:]],
              {**os.environ, "PYTHONHASHSEED": "0"})
os.environ.setdefault("LLMVM_SIGNED_DIVMOD", "1")
for _k, _v in [('USE_TF', '0'), ('USE_FLAX', '0'), ('HF_HUB_OFFLINE', '1'), ('OMP_NUM_THREADS', '1')]:
    os.environ.setdefault(_k, _v)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hf_release/c4-vm-minflop"))

from c4_min.onnx_c4 import build as B  # noqa: E402
from c4_min.onnx_c4 import refvm_run as RV  # noqa: E402
from c4_min.onnx_c4 import gate05b as G5  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--spec", default="corpus1096:0", help="corpus1096:<id> or a run_v2_program_gate spec")
    ap.add_argument("--max-emit", type=int, default=0, help="0 = whole reference stream")
    ap.add_argument("--max-steps", type=int, default=10 ** 12)
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    FQ, LRV, FX5, A, V, meta = G5.load(a.npz)
    if a.spec.startswith("corpus1096:"):
        pid = int(a.spec.split(":")[1])
        code = next(e['code'] for e in FQ.entries_for(V, 'corpus1096', A) if e['id'] == pid)
    else:
        from c4_min import run_v2_program_gate as G
        code = G.program(a.spec, A, V)
    trace = A.ref_steps(code, max_steps=20000)
    want = LRV.expected_tokens(A, trace, bool(trace and trace[-1]['halt']))
    n = a.max_emit or len(want)
    flags = B.F_TOKENS | B.F_EXIT | (B.F_PROGRESS if a.progress else 0)
    pl = B.payload(a.model.read_bytes(), code, flags, n)
    exe = B.build_native()
    t0 = time.time()
    rc, nat, _ = B.run_native(exe, pl)
    nat_s = time.time() - t0
    # above_data: the runtime mallocs a 16 MB stdin buffer and the 0.5B payload is 10.6 MB; under the default
    # layout the stdlib heap (0x20000) would run into the stack (top 0x400000).  The opt-in loader layout puts
    # the heap at 0x1000008, above the stack (CLOSEOUT_2026_12_18 §2.2).
    r = RV.ref_run(B.full_source(), pl, ["c4onnx"], a.max_steps, layout="above_data")
    out = r.pop("stdout").decode("latin-1")
    toks, end = B.parse_tokens(out)
    prefill_rows = sum(1 for w in out.split() if w.startswith("P") and w[1:].isdigit())
    rep = dict(model=str(a.model), spec=a.spec, emitted_requested=n, reference_tokens=len(want), ref_vm=r,
               native_s=round(nat_s, 2), refvm_prefill_rows_done=prefill_rows, refvm_stdout_tail=out[-400:],
               refvm_stdout_equals_native=out == nat, refvm_tokens=toks, end=end,
               tokens_equal_reference=toks == want[:n] if toks is not None else False,
               finished=end is not None, max_steps=a.max_steps,
               steps_per_s_if_capped=(round(a.max_steps / max(r["s"], 1e-9)) if end is None else None))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1))
    ok = rep["refvm_stdout_equals_native"] and rep["tokens_equal_reference"]
    line = (f"C4-C ONNX runtime on the reference c4 VM, llmvm-qwen2.5-0.5b graph {a.model.name}: {a.spec}: {n} emitted tokens "
            f"== reference: {rep['tokens_equal_reference']}; stdout == native gcc build: {rep['refvm_stdout_equals_native']}; "
            f"finished {end is not None} (VM step cap {a.max_steps}), {r['s']} s; prefill rows done {prefill_rows}")
    print(("PROOF_RESULT: PROVEN " if ok else "PROOF_RESULT: REFUTED ") + line)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
