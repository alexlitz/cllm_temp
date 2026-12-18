"""The bundler: runtime + model weights + program bytecode -> ONE C file (and, optionally, its gcc
binary).  *[draft — AI-written, pending review]*  docs/CHECKLIST_ONNX_BUNDLER_QUINE.md.

bundle.c = softfloat.c + exp64.c + c4onnx.c (the C4-C ONNX runtime) + a generated main() whose
string literal is the payload: the canonical step graph (.onnx, sparse initializers) and the target
program's bytecode, compiled at bundle time.  Running the bundle executes the bytecode by running
the bundled model in the bundled ONNX runtime; nothing is read from disk.  The same file compiles
with the c4 compiler (src/compiler32.py) and with gcc -m32.

The bytecode step mirrors run_corpus1096.compile_case: compiler32 words -> abi.tag_syscalls.  The
C4-C bundler (c4bundler.c) consumes the c4 compiler's printed listing (NCODE words NDATA data) and
must produce a byte-identical bundle.c.

    python -m c4_min.onnx_c4.bundler --src prog.c --out prog_bundle.c [--exe prog_bundle]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hf_release/c4-vm-minflop"))

from c4_min.onnx_c4 import build as B  # noqa: E402

RUNTIME_PARTS = (B.SF / "softfloat.c", B.SF / "exp64.c", B.HERE / "c4onnx.c")
SAFE = set(range(32, 127)) - {ord('"'), ord('\\'), ord('?')}


def runtime_text() -> str:
    return "".join(p.read_text() + "\n" for p in RUNTIME_PARTS)


def c_literal(data: bytes) -> str:
    """One C string literal; non-printables (and " \\ ?) as 3-digit octal escapes."""
    out = ['"']
    for b in data:
        out.append(chr(b) if b in SAFE else "\\%03o" % b)
    out.append('"')
    return "".join(out)


def main_text(pl: bytes) -> str:
    return ("/* bundle main: the payload below is the step graph (.onnx) + the program bytecode. */\n"
            "int main(int argc, char **argv) {\n"
            "  init_consts();\n"
            f"  load_bytes({c_literal(pl)}, {len(pl)});\n"
            "  return run_payload(0);\n"
            "}\n")


def compile_words(src: str):
    """compiler32 words + data (the c4 compiler's listing content)."""
    from src import compiler32
    words, data = compiler32.compile_c(src, link_stdlib=True)
    return [int(w) & 0xFFFFFFFF for w in words], [int(b) & 0xFF for b in (data or [])]


def code_from_words(words):
    """The listing loader: op = low byte, imm = signed 24-bit field (c4.c at WORD 4), then
    tag_syscalls (syscall argc folding; LEA / ENT / ADJ byte offsets -> slots)."""
    from c4vm_minflop.abi import tag_syscalls
    ops = [w & 0xFF for w in words]
    imms = [((w >> 8) & 0xFFFFFF) - (1 << 24) if (w >> 8) & 0x800000 else (w >> 8) & 0xFFFFFF
            for w in words]
    return tag_syscalls(ops, imms, len(ops))


def bundle_text(onnx_bytes: bytes, code, flags: int, max_tokens: int, data=b"", stdin=b"") -> str:
    return runtime_text() + main_text(B.payload(onnx_bytes, code, flags, max_tokens, data, stdin))


def build_exe(c_path: Path, exe: Path):
    subprocess.run(["gcc", "-m32", "-O2", "-fwrapv", "-ffp-contract=off", "-static-libgcc", "-w",
                    "-o", str(exe), str(c_path)], check=True)
    return exe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, help="C source of the target program")
    ap.add_argument("--kind", default="fp32")
    ap.add_argument("--variant", default="doom")
    ap.add_argument("--model", type=Path, default=None, help="step graph (default: export now)")
    ap.add_argument("--max-tokens", type=int, default=10 ** 7)
    ap.add_argument("--tokens", action="store_true", help="bundle prints the emitted token ids")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--exe", type=Path, default=None)
    a = ap.parse_args()
    if a.model is None:
        a.model = Path(f"/tmp/c4onnx_{a.kind}_{a.variant}.onnx")
        B.export_model(a.kind, a.variant, a.model)
    words, data = compile_words(a.src.read_text())
    if data:
        raise SystemExit("data segment: needs the I/O build (input section); not bundled by this mode")
    flags = B.F_EXIT | (B.F_FETCH24 if a.variant == "doom" else 0) | (B.F_TOKENS if a.tokens else 0)
    text = bundle_text(a.model.read_bytes(), code_from_words(words), flags, a.max_tokens)
    a.out.write_text(text)
    print(f"bundle {a.out}: {len(text)} bytes")
    if a.exe:
        build_exe(a.out, a.exe)
        print(f"exe {a.exe}: {os.path.getsize(a.exe)} bytes")


if __name__ == "__main__":
    raise SystemExit(main())
