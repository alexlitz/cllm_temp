"""Does the C4-C ONNX runtime really evaluate the mixed plan graph's FLOAT nodes in binary32?
*[draft — AI-written, pending review]*  docs/CHECKLIST_ONNX_BUNDLER_QUINE.md §10.

The mixed frame network (llmvm-mixed, `kind="mixed-plan"`) holds FLOAT (fp32-designated cells) and
DOUBLE tensors.  If the runtime silently computed the FLOAT nodes in binary64, the corpus gate would
still pass (the plan is proven exact), so it would not show that the binary32 path runs.  This control
uses the seeded PLAN defects of `minparam_frames/mixed_plan_check.py` (weights unchanged): with the MUL
wrap cells (wrap32_id/_q, values up to 2^48) or the fp64->halves split cells moved to fp32, the Python
plan evaluator emits wrong tokens on wide MUL/DIV operands.  The runtime, reading the same mutant graph,
must (a) emit a wrong token too and (b) emit exactly the Python plan evaluator's tokens (core.Runner,
fast, eviction) -- so the C binary32 arithmetic agrees with numpy float32 where it matters.  The
unmutated graph must pass on the same programs.

    python -m c4_min.onnx_c4.mixed_control --out x.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable, "-m", "c4_min.onnx_c4.mixed_control", *sys.argv[1:]],
              {**os.environ, "PYTHONHASHSEED": "0"})
os.environ.setdefault("LLMVM_SIGNED_DIVMOD", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import onnx  # noqa: E402

from c4_min.onnx_c4 import build as B  # noqa: E402

CASES = [("MUL", 0xFFFFFFFF, 0xFFFFFFFF), ("MUL", 0x12345678, 0x9ABCDEF1), ("DIV", 0xFFFFFFFF, 3),
         ("DIV", 0x7FFFFFFF, 0xFFFE), ("MOD", 0x12345678, 0x9ABC)]


def export(net, spec, path):
    from c4_min.minparam_frames import onnx_export as OX
    tmp = Path(str(path) + ".dense.onnx")
    OX.export(net, tmp, kv=True)
    m = onnx.load(str(tmp))
    B.sparsify(m)
    e = m.metadata_props.add()
    e.key = "c4onnx.head_select"
    e.value = " ".join(f"{f} {g}" for f, g in B.head_meta(net))
    onnx.save(m, str(path))
    tmp.unlink()
    nf = sum(1 for t in list(m.graph.initializer) + [s.values for s in m.graph.sparse_initializer]
             if t.data_type == onnx.TensorProto.FLOAT)
    nd = sum(1 for t in list(m.graph.initializer) + [s.values for s in m.graph.sparse_initializer]
             if t.data_type == onnx.TensorProto.DOUBLE)
    return dict(float_inits=nf, double_inits=nd,
                casts_to_float=sum(1 for n in m.graph.node if n.op_type == "Cast"
                                   and any(a.name == "to" and a.i == onnx.TensorProto.FLOAT for a in n.attribute)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=Path("/tmp/c4onnx_mixed_control"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    from c4_min.minparam_frames import codec as C, run as RR, battery as BA, mixed as M
    from c4_min.minparam_frames.batch_u_check import get
    from c4_min.minparam_frames.mixed_plan_check import MUTANTS, run_one
    spec, _ = get("mixed", "doom")
    exe = B.build_native()
    flags = B.F_TOKENS | B.F_FETCH24 | B.F_SELECT
    rep = dict(fingerprint=spec.fingerprint()[:16], exe=str(exe), graphs={}, rows=[])
    ok = True
    for name in ["plan", *sorted(MUTANTS)]:
        plan = M.cell_plan(spec)
        if name != "plan":
            for L in spec.sub[1::2]:
                for u in L:
                    if u.role in MUTANTS[name]:
                        plan[u.name] = "fp32"
        net = spec.compile(plan=plan)
        path = a.work / f"{name}.onnx"
        rep["graphs"][name] = export(net, spec, path)
        ob = path.read_bytes()
        n_wrong = 0
        for op, x, y in CASES:
            code = BA.binprog(op, x, y)
            ref, want = RR.reference_tokens(code)
            want = [t - C.VBASE for t in want]
            prompt = [t - C.VBASE for t in C.build_prompt(code, fetch24=True)]
            t0 = time.time()
            rc, out, err = B.run_native(exe, B.payload(ob, code, flags, len(want) + 35), timeout=600)
            toks, end = B.parse_tokens(out)
            py, _ = run_one(net, prompt, len(want) + 35, C.L_HALT)
            row = dict(graph=name, case=f"{op}({x:#x},{y:#x})", tokens=len(want), c4_equal_ref=toks == want,
                       c4_equal_python_plan=toks == py, python_equal_ref=py == want, s=round(time.time() - t0, 1))
            n_wrong += not row["c4_equal_ref"]
            rep["rows"].append(row)
            print(row, flush=True)
            if name == "plan":
                ok &= row["c4_equal_ref"] and row["c4_equal_python_plan"]
            else:
                ok &= row["c4_equal_python_plan"]
        if name != "plan":
            rep["graphs"][name]["c4_wrong_programs"] = n_wrong
            ok &= n_wrong > 0
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rep, indent=1))
    rep["pass"] = bool(ok)
    a.out.write_text(json.dumps(rep, indent=1))
    g = rep["graphs"]
    line = (f"mixed plan graph {rep['fingerprint'][:8]} ({g['plan']['float_inits']} FLOAT + {g['plan']['double_inits']} DOUBLE "
            f"initializers): unmutated {len(CASES)}/{len(CASES)} == reference; plan mutants wrap32 / split: C4-C runtime "
            f"wrong on {g['wrap32']['c4_wrong_programs']} / {g['split']['c4_wrong_programs']} of {len(CASES)} programs and "
            f"== the Python float32 plan evaluator on every program")
    print(("PROOF_RESULT: PROVEN " if ok else "PROOF_RESULT: REFUTED ") + line)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
