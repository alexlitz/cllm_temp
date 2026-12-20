"""Gates for quine.c.  *[draft — AI-written, pending review]*  docs/CHECKLIST_ONNX_BUNDLER_QUINE.md.

  native   gcc -m32 build; `./quine n` output == quine.c (the C code prints)
  refvm    compiler32 bytecode of quine.c on the package reference c4 VM, argv "n": stdout == quine.c
  cmodel   the C4-C runtime (native) executing the quine's .onnx graph on the quine's printer bytecode
           with a REDUCED data section (T', P'): every token == the reference machine
           (io05b_oracle.Machine) to HALT, and the reference's stdout == T' with the holes filled

    python -m c4_min.onnx_c4.quine_gate native --out x.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable, "-m", "c4_min.onnx_c4.quine_gate", *sys.argv[1:]],
              {**os.environ, "PYTHONHASHSEED": "0"})
os.environ.setdefault("LLMVM_SIGNED_DIVMOD", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hf_release/c4-vm-minflop"))

from c4_min.onnx_c4 import build as B, quine as Q  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["native", "refvm", "cmodel"])
    ap.add_argument("--work", type=Path, default=Path("/tmp/c4onnx_quine"))
    ap.add_argument("--kind", default="fp32", choices=["fp32", "fp64", "mixed-plan"])
    ap.add_argument("--mini", type=int, default=40, help="cmodel: size of the reduced T' / P'")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    src_path = a.work / "quine.c"
    info, code, data = Q.build(src_path, a.work / f"{a.kind}_neural.onnx", kind=a.kind)
    src = src_path.read_bytes()
    rep = dict(mode=a.mode, **{k: (str(v) if isinstance(v, Path) else v) for k, v in info.items()})
    t0 = time.time()
    if a.mode == "native":
        exe = a.work / "quine"
        subprocess.run(["gcc", "-m32", "-O2", "-fwrapv", "-ffp-contract=off", "-static-libgcc", "-w",
                        "-o", str(exe), str(src_path)], check=True)
        r = subprocess.run([str(exe), "n"], capture_output=True)
        rep.update(output_equals_source=r.stdout == src, out_bytes=len(r.stdout), exe_bytes=exe.stat().st_size)
        ok = rep["output_equals_source"]
    elif a.mode == "refvm":
        from c4_min.onnx_c4.refvm_run import ref_run
        r = ref_run(src.decode("latin-1"), b"", ["quine", "n"], 10 ** 10, layout="above_data")
        rep.update(output_equals_source=r["stdout"] == src, out_bytes=len(r["stdout"]),
                   n_code=r["n_code"], vm_s=r["s"])
        ok = rep["output_equals_source"]
    else:
        # the C4-C runtime executing the .onnx graph on the SAME printer bytecode and network, with a
        # reduced data section (T', P') -- the full one (359,670 rows) is out of reach of the CPU
        # runtime's per-token O(cache) attention (docs, section 5)
        import struct
        from c4_min import io05b_oracle as O, autonomous_qwen05b_io as IO
        from c4_min.onnx_c4 import bundler as BD
        T2 = ("/* mini T: " + "x" * a.mini + " */ QT=\"\x01\"; QP=\"\x02\";\n").encode()
        P2 = bytes(range(256))[: max(1, a.mini // 2)]
        data2 = struct.pack("<II", len(T2), len(P2)) + T2 + P2
        lit = lambda b: BD.c_literal(b)[1:-1].encode("latin-1")  # noqa: E731
        expect = T2.replace(b"\x01", lit(T2)).replace(b"\x02", lit(P2))
        ref = O.run(code, "neural", IO.data_tokens(list(data2)), None, max_steps=10 ** 7)
        want = [t - B_VBASE for t in ref["tokens"]]
        exe = B.build_native()
        pl = B.payload((a.work / f"{a.kind}_neural.onnx").read_bytes(), code,
                       B.F_TOKENS | B.F_IO | B.F_SELECT, len(want) + 35, data=data2)
        t1 = time.time()
        rc, out, err = B.run_native(exe, pl)
        el = time.time() - t1
        toks, end = B.parse_tokens(out)
        rep.update(mini_T=len(T2), mini_P=len(P2), tokens=len(want), seconds=round(el, 1),
                   tok_per_s=round(len(want) / el, 1), tokens_equal_reference=toks == want,
                   reference_stdout_equals_expected=bytes(ref["stdout"]) == expect)
        ok = rep["tokens_equal_reference"] and rep["reference_stdout_equals_expected"]
    rep["s"] = round(time.time() - t0, 1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))
    print(("PROOF_RESULT: PROVEN " if ok else "PROOF_RESULT: REFUTED ") + f"quine {a.mode}: {rep}")
    return 0 if ok else 1


B_VBASE = 100000

if __name__ == "__main__":
    raise SystemExit(main())
