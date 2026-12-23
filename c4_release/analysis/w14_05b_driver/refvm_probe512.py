"""Regression of c4onnx.c as compiler32 bytecode on the reference c4 VM after the wave-14 driver change:
debug flag 512 (parse the graph, build the prompt, ONE graph run, print a word hash of every node output and
the next token).  *[draft — AI-written, pending review]*

Two payloads on the 0.5B rank-2 graph: corpus program 100000 (no input section) and the I/O case asm:request
(an input section in the prompt: the input rows go through the latest-writer map).  Pass = the reference VM's
stdout equals the native gcc -m32 build's, line for line, for both.  This checks the parser, the kernels and
the prompt builder on the VM; it does not run the driver's eviction, delivery or paging code on the VM (the
whole-stream VM run of program 100000, w8-c4onnx05b-refvm-c0-r2, took 50,452 s and was not repeated).

    python analysis/w14_05b_driver/refvm_probe512.py --model M.onnx --npz V.sparse.npz --out x.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, "PYTHONHASHSEED": "0"})
os.environ.setdefault("LLMVM_SIGNED_DIVMOD", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hf_release/c4-vm-minflop"))

from c4_min.onnx_c4 import build as B, refvm_run as RV  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    os.environ['LLMVM_05B_NPZ'] = str(a.npz)
    from c4_min import fast_qwen05b as FQ
    from c4_min import autonomous_qwen05b_io as IO
    from c4_min import io05b_gate as GT
    A, V = FQ.load_A()
    onnx_bytes = a.model.read_bytes()
    code0 = next(e['code'] for e in FQ.entries_for(V, 'corpus1096', A) if e['id'] == 0)
    req = next(c for c in GT.cases('neural', ['asm']) if c['name'] == 'request')
    VB = IO.EP.VBASE
    pls = {"corpus1096:0": B.payload(onnx_bytes, code0, B.F_TOKENS | 512 | 2048, 200),
           "asm:request": B.payload(onnx_bytes, req['code'], B.F_IO | B.F_TOKENS | 512 | 2048, 200,
                                    q5x=dict(page=0, input=[t - VB for t in req['input']],
                                             blocks=[[t - VB for t in b] for b in req['blocks']]))}
    exe = B.build_native()
    src = B.full_source()
    rows, ok = {}, True
    for name, pl in pls.items():
        rc, nat, _ = B.run_native(exe, pl)
        t0 = time.time()
        r = RV.ref_run(src, pl, ["c4onnx"], 10 ** 10, layout="above_data")
        ref = r["stdout"].decode("latin-1")
        n_h = sum(1 for ln in nat.splitlines() if ln.startswith("H "))
        rows[name] = dict(equal=nat == ref, node_hashes=n_h, native_has_next="NEXT " in nat, refvm_s=round(time.time() - t0, 1),
                          native_bytes=len(nat))
        ok &= nat == ref and n_h > 0 and "NEXT " in nat
        print(name, rows[name], flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rows, indent=1))
    line = ("c4onnx.c (wave 14) as compiler32 bytecode on the reference c4 VM, 0.5B graph, debug flag 512 (prompt + one graph run): "
            + "; ".join(f"{k}: stdout == native {v['equal']} ({v['node_hashes']} node hashes, {v['refvm_s']} s)" for k, v in rows.items()))
    print(("PROOF_RESULT: PROVEN " if ok else "PROOF_RESULT: REFUTED ") + line)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
