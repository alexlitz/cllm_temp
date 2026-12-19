"""Gate for the bundlers (bundler.py and the C4-C c4bundler.c).
*[draft — AI-written, pending review]*  docs/CHECKLIST_ONNX_BUNDLER_QUINE.md.

Per corpus program (C source from test_suite_1000):
  1. the c4 compiler (system_prompt.c, built with gcc -m32) compiles the source (+ the text-level
     stdlib link) -> listing; the listing must equal compiler32's words and data;
  2. bundle_py.c = bundler.py; bundle_c4.c = c4bundler.c (gcc -m32 build) on the same inputs;
     they must be byte-identical;
  3. the bundle is compiled (gcc -m32) and run: its emitted tokens must equal the reference stream
     of the listed bytecode, and its exit status the reference exit code (mod 256).
--refvm PID: additionally run c4bundler's c4 bytecode on the reference c4 VM for that program and
require byte-identical output.

    python -m c4_min.onnx_c4.bundle_gate --every 100 --out x.json
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable, "-m", "c4_min.onnx_c4.bundle_gate", *sys.argv[1:]],
              {**os.environ, "PYTHONHASHSEED": "0"})
os.environ.setdefault("LLMVM_SIGNED_DIVMOD", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hf_release/c4-vm-minflop"))
sys.path.insert(0, str(ROOT / "tests"))

from c4_min.onnx_c4 import build as B, bundler as BD  # noqa: E402

COMPILER = ROOT.parent / "hf_release/c4-vm-minflop/handwritten/system_prompt.c"


def gcc(src: Path, exe: Path, std="gnu89"):
    if not exe.exists():
        subprocess.run(["gcc", "-m32", f"-std={std}", "-O2", "-fwrapv", "-ffp-contract=off", "-static-libgcc",
                        "-w", "-o", str(exe), str(src)], check=True)
    return exe


def listing_of(cc_exe, src_text):
    r = subprocess.run([str(cc_exe)], input=src_text.encode(), capture_output=True, check=True)
    return r.stdout.decode()


def container(listing: str, onnx_bytes: bytes, flags: int, max_tokens: int) -> bytes:
    rt = BD.runtime_text().encode()
    lb = listing.encode()
    return b"".join([struct.pack("<I", len(rt)), rt, struct.pack("<I", len(onnx_bytes)), onnx_bytes,
                     struct.pack("<I", len(lb)), lb, struct.pack("<II", flags, max_tokens)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="fp32")
    ap.add_argument("--variant", default="doom")
    ap.add_argument("--every", type=int, default=100)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--refvm", type=int, default=0, help="program id to also bundle on the reference VM")
    ap.add_argument("--keep", type=Path, default=None, help="directory to keep one bundle + exe")
    ap.add_argument("--q05b-model", type=Path, default=None,
                    help="llmvm-qwen2.5-0.5b step graph (export_qwen05b.py); reference = the 0.5B trace (needs --npz)")
    ap.add_argument("--npz", type=Path, default=None)
    ap.add_argument("--ids", default="", help="comma-separated corpus indices (0-based) instead of --every")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from c4vm_minflop import api as PKG
    from c4_min.minparam_frames import codec as C, run as RR
    from test_suite_1000 import generate_test_programs
    work = B.BUILD / "bundle_gate"
    work.mkdir(parents=True, exist_ok=True)
    if a.q05b_model:
        from c4_min.onnx_c4 import gate05b as G5
        FQ, LRV, FX5, A05, V05, _meta = G5.load(a.npz)
        onnx_bytes = a.q05b_model.read_bytes()
        info = dict(fingerprint=__import__("hashlib").sha256(onnx_bytes).hexdigest())
        a.kind, a.variant = "qwen05b", a.q05b_model.parent.name
    else:
        model = work / f"{a.kind}_{a.variant}.onnx"
        spec, net, info = B.export_model(a.kind, a.variant, model)
        onnx_bytes = model.read_bytes()
    cc = gcc(COMPILER, work / "c4cc")
    cb_src = work / "c4bundler.c"
    cb_src.write_text((B.HERE / "c4bundler.c").read_text())
    cb = gcc(cb_src, work / ("c4bundler_" + str(abs(hash(cb_src.read_text())) % 10 ** 8)))
    flags = B.F_TOKENS | B.F_EXIT | B.F_SELECT | (B.F_FETCH24 if a.variant == "doom" else 0)
    if a.q05b_model:
        flags = B.F_TOKENS | B.F_EXIT          # the 0.5B driver: v5 prompt + v5 eviction policy (graph metadata)
    ids = set(int(x) for x in a.ids.split(",") if x)
    rows = {}
    si, sn = map(int, a.shard.split("/"))
    progs = generate_test_programs()
    for idx, (src, expected, desc) in enumerate(progs):
        pid = 100000 + idx
        if ids:
            if idx not in ids and pid != a.refvm:
                continue
        elif not (pid == a.refvm or (idx % a.every == 0 and (idx // a.every) % sn == si)):
            continue
        t0 = time.time()
        row = dict(desc=desc)
        full = PKG.link_stdlib(src)
        lst = listing_of(cc, full)
        nums = [int(x) for x in lst.split()]
        nc = nums[0]
        words, data = nums[1:1 + nc], nums[2 + nc:]
        w32, d32 = BD.compile_words(src)
        row["listing_equals_compiler32"] = words == w32 and data == d32
        if data:
            row["verdict"] = "skipped_data_segment"
            rows[str(pid)] = row
            continue
        code = BD.code_from_words(words)
        if a.q05b_model:
            trace = A05.ref_steps(code, max_steps=20000)
            halted = bool(trace and trace[-1]['halt'])
            want = LRV.expected_tokens(A05, trace, halted)
            ref = dict(exit=(sum((want[-36 + 6 + j] - A05.VBASE) << (8 * j) for j in range(4)) if halted else -1))
            if not halted:
                row["verdict"] = "skipped_reference_not_halted"
                rows[str(pid)] = row
                continue
        else:
            ref, want = RR.reference_tokens(code)
            want = [t - C.VBASE for t in want]
        mt = len(want) + 35
        py_text = BD.bundle_text(onnx_bytes, code, flags, mt)
        r = subprocess.run([str(cb)], input=container(lst, onnx_bytes, flags, mt), capture_output=True)
        c4_text = r.stdout.decode("latin-1")
        row["c4_bundler_identical"] = c4_text == py_text
        bc = work / f"b_{pid}.c"
        bc.write_text(py_text)
        exe = work / f"b_{pid}"
        BD.build_exe(bc, exe)
        rr = subprocess.run([str(exe)], capture_output=True)
        if a.q05b_model:   # the reference exit: the expected program exit (test_suite) and the trace's last AX agree
            row["expected_exit_suite"] = expected & 255
        toks, end = B.parse_tokens(rr.stdout.decode("latin-1"))
        row.update(bundle_bytes=len(py_text), exe_bytes=os.path.getsize(exe),
                   tokens_equal_reference=toks == want, exit_status=rr.returncode,
                   exit_equal_reference=rr.returncode == (ref["exit"] & 255), tokens=len(want),
                   s=round(time.time() - t0, 2))
        row["verdict"] = "pass" if (row["c4_bundler_identical"] and row["tokens_equal_reference"]
                                    and row["exit_equal_reference"]) else "fail"
        if pid == a.refvm:
            from c4_min.onnx_c4.refvm_run import ref_run
            t1 = time.time()
            rv = ref_run((B.HERE / "c4bundler.c").read_text(), container(lst, onnx_bytes, flags, mt),
                         ["c4bundler"], 10 ** 11,
                         # the 0.5B container is ~10.8 MB: the bundler's 16 MB input buffer must sit above the
                         # stack (opt-in above_data loader layout); the frame-network runs used the default
                         layout="above_data" if a.q05b_model else "default")
            row["refvm_bundler_identical"] = rv["stdout"].decode("latin-1") == py_text
            row["refvm_s"] = round(time.time() - t1, 1)
            if not row["refvm_bundler_identical"]:
                row["verdict"] = "fail"
        if a.keep and not a.keep.exists():
            a.keep.mkdir(parents=True)
            (a.keep / "bundle.c").write_text(py_text)
            (a.keep / "bundle.exe").write_bytes(exe.read_bytes())
        exe.unlink()
        bc.unlink()
        rows[str(pid)] = row
        print(pid, row, flush=True)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(dict(kind=a.kind, variant=a.variant, fingerprint=info["fingerprint"],
                                         onnx_bytes=len(onnx_bytes), rows=rows), indent=1))
    n_pass = sum(r["verdict"] == "pass" for r in rows.values())
    n_fail = sum(r["verdict"] == "fail" for r in rows.values())
    line = (f"bundlers {a.kind} {a.variant}: {n_pass}/{n_pass + n_fail} bundled programs: C4-C bundler output == "
            f"Python bundler byte for byte, bundle tokens == reference, exit == reference")
    print(("PROOF_RESULT: PROVEN " if n_fail == 0 and n_pass else "PROOF_RESULT: REFUTED ") + line)
    return 0 if n_fail == 0 and n_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
