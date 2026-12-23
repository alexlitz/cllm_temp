"""C4-C bundler (c4bundler.c, native gcc -m32 build) == Python bundler (bundler.py), byte for byte, for every
test_suite_1000 program, with the same inputs bundle_gate.py gives them (listing of system_prompt.c, graph
bytes, flags, max_tokens = reference stream length + 35).  *[draft — AI-written, pending review]*

Wave 14 changed how c4bundler.c writes its output (4,000-byte printf formats instead of one printf("%c") per
byte, no payload copy); this re-establishes the identity half of the bundlers gate for the new source over the
whole corpus.  The other half (the bundle's tokens and exit == reference) does not involve c4bundler.c: the
gate builds the bundle from bundler.py's text, which this check shows is the same text.

    python analysis/w14_05b_driver/bundler_identity.py --q05b-model M.onnx --npz V.sparse.npz --shard 0/4 --out x.json
    python analysis/w14_05b_driver/bundler_identity.py --kind fp32 --variant doom --out y.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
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
    ap.add_argument("--kind", default="fp32")
    ap.add_argument("--variant", default="doom")
    ap.add_argument("--q05b-model", type=Path, default=None)
    ap.add_argument("--npz", type=Path, default=None)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from c4vm_minflop import api as PKG
    from test_suite_1000 import generate_test_programs
    work = B.BUILD / "bundler_identity"
    work.mkdir(parents=True, exist_ok=True)
    if a.q05b_model:
        from c4_min.onnx_c4 import gate05b as G5
        FQ, LRV, FX5, A05, V05, _meta = G5.load(a.npz)
        onnx_bytes = a.q05b_model.read_bytes()
        a.kind, a.variant = "qwen05b", a.q05b_model.parent.name
        flags = B.F_TOKENS | B.F_EXIT
    else:
        from c4_min.minparam_frames import run as RR
        model = work / f"{a.kind}_{a.variant}.onnx"
        B.export_model(a.kind, a.variant, model)
        onnx_bytes = model.read_bytes()
        flags = B.F_TOKENS | B.F_EXIT | B.F_SELECT | (B.F_FETCH24 if a.variant == "doom" else 0)
    cc = BG.gcc(BG.COMPILER, work / "c4cc")
    bsrc = (B.HERE / "c4bundler.c").read_text()
    tag = hashlib.sha256(bsrc.encode()).hexdigest()
    (work / f"cb_{tag[:12]}.c").write_text(bsrc)
    cb = BG.gcc(work / f"cb_{tag[:12]}.c", work / f"cb_{tag[:12]}")
    si, sn = map(int, a.shard.split("/"))
    rows, bad, n_ok, n_skip, nbytes = {}, [], 0, 0, 0
    t0 = time.time()
    for idx, (src, expected, desc) in enumerate(generate_test_programs()):
        if idx % sn != si:
            continue
        lst = BG.listing_of(cc, PKG.link_stdlib(src))
        nums = [int(x) for x in lst.split()]
        nc = nums[0]
        words, data = nums[1:1 + nc], nums[2 + nc:]
        if data:
            n_skip += 1
            rows[str(100000 + idx)] = "skipped_data_segment"
            continue
        code = BD.code_from_words(words)
        if a.q05b_model:
            trace = A05.ref_steps(code, max_steps=20000)
            if not (trace and trace[-1]['halt']):
                n_skip += 1
                rows[str(100000 + idx)] = "skipped_reference_not_halted"
                continue
            n_want = len(LRV.expected_tokens(A05, trace, True))
        else:
            n_want = len(RR.reference_tokens(code)[1])
        mt = n_want + 35
        py_text = BD.bundle_text(onnx_bytes, code, flags, mt)
        r = subprocess.run([str(cb)], input=BG.container(lst, onnx_bytes, flags, mt), capture_output=True)
        same = r.stdout.decode("latin-1") == py_text
        rows[str(100000 + idx)] = "identical" if same else "differs"
        nbytes += len(py_text)
        if same:
            n_ok += 1
        else:
            bad.append(100000 + idx)
        if (n_ok + len(bad)) % 50 == 0:
            print(f"{n_ok + len(bad)} programs, {len(bad)} differ, {time.time() - t0:.0f} s", flush=True)
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(dict(partial=True, rows=rows), indent=1))
    rep = dict(kind=a.kind, variant=a.variant, shard=a.shard, onnx_bytes=len(onnx_bytes), c4bundler_sha256=tag,
               identical=n_ok, differ=bad, skipped=n_skip, bundle_bytes_total=nbytes, s=round(time.time() - t0, 1), rows=rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1))
    line = (f"C4-C bundler c4bundler.c {tag[:8]} (native gcc -m32) output == Python bundler byte for byte, {a.kind} {a.variant} graph "
            f"({len(onnx_bytes)} bytes), test_suite_1000 shard {a.shard}: {n_ok}/{n_ok + len(bad)} programs identical "
            f"({nbytes} bundle bytes compared; {n_skip} skipped)" + (f"; first differing {bad[0]}" if bad else ""))
    print(("PROOF_RESULT: PROVEN " if n_ok and not bad else "PROOF_RESULT: REFUTED ") + line)
    return 0 if n_ok and not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
