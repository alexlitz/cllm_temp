"""Native gcc vs c4 bytecode on the reference VM for a small C4-C probe (softfloat.c + exp64.c + c4onnx.c + MAIN).
*[draft — AI-written, pending review]*  Prints both stdouts and whether they are equal.

    python -m c4_min.onnx_c4.probe_refvm --main c4_min/onnx_c4/kernel_probe.c [--stdin FILE] [--max-steps N]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable, "-m", "c4_min.onnx_c4.probe_refvm", *sys.argv[1:]],
              {**os.environ, "PYTHONHASHSEED": "0"})
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hf_release/c4-vm-minflop"))
from c4_min.onnx_c4 import build as B  # noqa: E402
from c4_min.onnx_c4 import refvm_run as RV  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", type=Path, required=True)
    ap.add_argument("--stdin", type=Path, default=None)
    ap.add_argument("--max-steps", type=int, default=10 ** 10)
    ap.add_argument("--layout", default="above_data")
    a = ap.parse_args()
    src = B.full_source(a.main)
    data = a.stdin.read_bytes() if a.stdin else b""
    exe = B.build_native(src, name="probe")
    nat = subprocess.run([str(exe)], input=data, capture_output=True).stdout.decode("latin-1")
    r = RV.ref_run(src, data, ["probe"], a.max_steps, layout=a.layout)
    ref = r["stdout"].decode("latin-1")
    print("NATIVE\n" + nat[-3000:] + "\nREFVM\n" + ref[-3000:] + f"\nEQUAL {nat == ref}  refvm_s {r['s']}")
    if nat != ref:
        for i, (x, y) in enumerate(zip(nat.splitlines(), ref.splitlines())):
            if x != y:
                print("FIRST_DIFF line", i, "\n native:", x[:300], "\n refvm :", y[:300])
                break


if __name__ == "__main__":
    main()
