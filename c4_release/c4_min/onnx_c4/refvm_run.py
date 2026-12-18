"""Run the C4-C ONNX runtime's c4 bytecode on the reference c4 VM (the package's plain Python
interpreter, c4vm_minflop.abi.ref_trace_compiler_abi) and compare its stdout with the native build's.
*[draft — AI-written, pending review]*  docs/CHECKLIST_ONNX_BUNDLER_QUINE.md.

The bytecode is compiler32's (the host compiler of the canonical machines) via the package's
api.compile_c (syscall argc tagging + main(argc, argv) prologue), exactly as reference_run_c.

    python -m c4_min.onnx_c4.refvm_run --kind fp32 --pid 100000 --max-emit 3 --out x.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable, "-m", "c4_min.onnx_c4.refvm_run", *sys.argv[1:]],
              {**os.environ, "PYTHONHASHSEED": "0"})
os.environ.setdefault("LLMVM_SIGNED_DIVMOD", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hf_release/c4-vm-minflop"))

from c4_min.onnx_c4 import build as B  # noqa: E402


def compile_relocated_argv(source: str, argv, argv_base: int):
    """api.compile_c with the argv strings + pointer array placed at argv_base instead of the
    package's fixed 0x18000, which lies inside any data segment over 32 KB (the bundles and the
    quine carry ~0.3-1 MB of string literal).  Same loader otherwise (host role: argv layout)."""
    from c4vm_minflop import isa, abi
    from c4vm_minflop import compiler32 as C
    bytecode, data = C.compile_c(source, link_stdlib=True)
    code = abi.tag_syscalls([int(w) & 0xFF for w in bytecode], [int(w) >> 8 for w in bytecode], len(bytecode))
    mem = {abi.DATA_BASE + i: int(b) & 0xFF for i, b in enumerate(data or [])}
    assert abi.DATA_BASE + len(data or []) < argv_base
    ptr, ptrs = argv_base, []
    for a in argv:
        a = a.encode() if isinstance(a, str) else a
        for i, b in enumerate(a):
            mem[ptr + i] = b
        mem[ptr + len(a)] = 0
        ptrs.append(ptr)
        ptr += len(a) + 1
    arr = (ptr + 3) & ~3
    for i, p_ in enumerate(ptrs):
        mem[arr + 4 * i] = p_
    pro = [isa.Instr(int(isa.IMM), len(ptrs)), isa.Instr(int(isa.PSH), 0),
           isa.Instr(int(isa.IMM), arr), isa.Instr(int(isa.PSH), 0)]
    reloc = [isa.Instr(i.op, (int(i.imm) + len(pro)) & 0xFFFFFFFF) if i.op in abi._BRANCH_OPS else i
             for i in code]
    return pro + reloc, mem, len(data or [])


def ref_run(source: str, stdin: bytes, argv, max_steps: int, argv_base=None):
    from c4vm_minflop import api as PKG
    from c4vm_minflop.abi import ref_trace_compiler_abi, STACK_TOP
    if argv_base:
        code, mem_init, _ = compile_relocated_argv(source, argv, argv_base)
    else:
        code, mem_init = PKG.compile_c(source, argv)
    t0 = time.time()
    regs, _mem, runner = ref_trace_compiler_abi(code, max_steps, stdin, mem_init, sp_init=STACK_TOP)
    return dict(stdout=bytes(runner.stdout), exit=regs["ax"], steps=regs.get("steps", None),
                pc=regs["pc"], n_code=len(code), s=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="fp32")
    ap.add_argument("--variant", default="doom")
    ap.add_argument("--pid", type=int, default=100000)
    ap.add_argument("--max-emit", type=int, default=0, help="0 = whole reference stream")
    ap.add_argument("--max-steps", type=int, default=10 ** 11)
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("--select", action="store_true", help="row selection (model metadata)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from c4_min.minparam_frames import codec as C, run as RR, validate_corpus as VC
    model = Path(os.environ.get("C4ONNX_MODEL", f"/tmp/c4onnx_{a.kind}_{a.variant}.onnx"))
    spec, net, info = B.export_model(a.kind, a.variant, model)
    for (pid, desc, exp, code, reasons) in VC.programs("1096"):
        if pid == a.pid:
            break
    ref, want = RR.reference_tokens(code)
    want = [t - C.VBASE for t in want]
    n = a.max_emit or len(want)
    flags = B.F_TOKENS | (B.F_FETCH24 if a.variant == "doom" else 0) | (B.F_PROGRESS if a.progress else 0) | (B.F_SELECT if a.select else 0) | B.F_EXIT
    pl = B.payload(model.read_bytes(), code, flags, n)
    exe = B.build_native()
    rc, nat, _ = B.run_native(exe, pl)
    r = ref_run(B.full_source(), pl, ["c4onnx"], a.max_steps)
    out = r.pop("stdout").decode("latin-1")
    toks, end = B.parse_tokens(out)
    rep = dict(refvm_stdout_tail=out[-400:], kind=a.kind, variant=a.variant, fingerprint=info["fingerprint"], pid=a.pid,
               emitted_requested=n, ref_vm=r, refvm_stdout_equals_native=out == nat,
               tokens_equal_reference=toks == want[:n], refvm_tokens=toks, end=end,
               onnx_bytes=info["sparse_bytes"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1))
    ok = rep["refvm_stdout_equals_native"] and rep["tokens_equal_reference"]
    line = (f"C4-C ONNX runtime on the reference c4 VM: {a.kind} {a.variant} program {a.pid}: {n} emitted "
            f"tokens == reference: {rep['tokens_equal_reference']}; stdout == native gcc build: "
            f"{rep['refvm_stdout_equals_native']}; {r['steps']} VM steps, {r['s']} s")
    print(("PROOF_RESULT: PROVEN " if ok else "PROOF_RESULT: REFUTED ") + line)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
