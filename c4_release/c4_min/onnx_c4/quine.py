"""Build quine.c: a C4-C program that contains the ONNX runtime, the frame network's weights (.onnx)
and the printer bytecode, and prints its own source.
*[draft — AI-written, pending review]*  docs/CHECKLIST_ONNX_BUNDLER_QUINE.md.

quine.c = T with two holes filled, where
  T = runtime text (softfloat.c + exp64.c + c4onnx.c) + the quine part below; the quine part holds
      QT = "<hole 1>" and QP = "<hole 2>" (marker bytes 1 and 2 in T);
  P = c4onnx payload: the fp32 neural-I/O frame network (canonical streaming step graph, sparse
      initializers, head-select metadata) + the printer bytecode (qprint.c, compiler32, no libc);
  source = T with byte 1 -> escape(T) and byte 2 -> escape(P)   (escape = bundler.c_literal body).
Running it:
  ./quine        "via the model": the runtime runs the frame network (from QP) on the printer bytecode
                 with data rows (nT, nP, T, P); the bytes the NETWORK emits (</think> BYTE <think>) are
                 the output.
  ./quine n      native: the C code prints the same text (the classic string quine).
The printer bytecode does exactly what the native branch does.

    python -m c4_min.onnx_c4.quine --out quine.c
"""
from __future__ import annotations

import argparse
import hashlib
import os
import struct
import sys
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable, "-m", "c4_min.onnx_c4.quine", *sys.argv[1:]],
              {**os.environ, "PYTHONHASHSEED": "0"})
os.environ.setdefault("LLMVM_SIGNED_DIVMOD", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hf_release/c4-vm-minflop"))

from c4_min.onnx_c4 import build as B, bundler as BD  # noqa: E402

QPART = r'''/* ---- the quine (c4_min/onnx_c4/quine.py; docs/CHECKLIST_ONNX_BUNDLER_QUINE.md) ----
 * QT = this file's text with the two literals below as holes; QP = the payload: the frame network
 * (.onnx) and the printer bytecode.  "./quine" runs the network on the bytecode and prints what the
 * network emits; "./quine n" prints the same text natively.  Either way the output is this file. */
char *QT; char *QP; int QTN; int QPN;
int qdata() {
  QT = "@1@";
  QP = "@2@";
  QPN = @N@;
  QTN = 0; while (QT[QTN]) QTN = QTN + 1;
  return 0;
}
int qlit(char *s, int n) {
  int i; int b;
  i = 0;
  while (i < n) {
    b = s[i] & 255;
    if (b >= 32 && b < 127 && b != 34 && b != 92 && b != 63) printf("%c", b);
    else printf("\\%c%c%c", 48 + (b >> 6), 48 + ((b >> 3) & 7), 48 + (b & 7));
    i = i + 1;
  }
  return 0;
}
int main(int argc, char **argv) {
  int i; int c; char *x;
  qdata();
  if (argc > 1 && argv[1][0] == 'n') {
    i = 0;
    while (i < QTN) {
      c = QT[i] & 255;
      if (c == 1) qlit(QT, QTN); else if (c == 2) qlit(QP, QPN); else printf("%c", c);
      i = i + 1;
    }
    return 0;
  }
  init_consts();
  x = malloc(QTN + QPN + 8);
  x[0] = QTN & 255; x[1] = (QTN >> 8) & 255; x[2] = (QTN >> 16) & 255; x[3] = 0;
  x[4] = QPN & 255; x[5] = (QPN >> 8) & 255; x[6] = (QPN >> 16) & 255; x[7] = 0;
  i = 0; while (i < QTN) { x[8 + i] = QT[i]; i = i + 1; }
  i = 0; while (i < QPN) { x[8 + QTN + i] = QP[i]; i = i + 1; }
  XD = x; XDN = QTN + QPN + 8;
  load_bytes(QP, QPN);
  return run_payload(0);
}
'''


def printer_code():
    """qprint.c -> compiler32 words -> tag_syscalls (run_corpus1096.compile_case); PRTF imm 0 (the
    raw output primitive, as io05b_link leaves the libc's)."""
    from c4vm_minflop import isa
    words, data = BD.compile_words((B.HERE / "qprint.c").read_text())
    assert not data, "the printer must have no data segment"
    code = BD.code_from_words(words)
    return [isa.Instr(i.op, 0) if i.op == isa.PRTF else i for i in code]


def build(out: Path, model: Path | None = None, kind: str = "fp32"):
    model = model or Path(f"/tmp/c4onnx_{kind}_neural.onnx")
    spec, net, info = B.export_model(kind, "neural", model)
    code = printer_code()
    P = B.payload(model.read_bytes(), code, B.F_IO | B.F_VISIBLE | B.F_SELECT, 0x7FFFFFFF)
    q = QPART.replace("@N@", str(len(P)))
    T = BD.runtime_text() + q.replace("@1@", "\x01").replace("@2@", "\x02")
    assert T.count("\x01") == 1 and T.count("\x02") == 1
    lit = lambda b: BD.c_literal(b)[1:-1]  # noqa: E731
    S = T.replace("\x01", lit(T.encode("latin-1"))).replace("\x02", lit(P))
    out.write_text(S, encoding="latin-1")
    data = struct.pack("<II", len(T), len(P)) + T.encode("latin-1") + P
    return dict(source=out, source_bytes=len(S), sha256=hashlib.sha256(S.encode("latin-1")).hexdigest(),
                T_bytes=len(T), P_bytes=len(P), onnx_bytes=info["sparse_bytes"],
                fingerprint=info["fingerprint"], printer_instructions=len(code),
                data_rows=len(data)), code, data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--kind", default="fp32", choices=["fp32", "fp64", "mixed-plan"])
    a = ap.parse_args()
    info, code, data = build(a.out, kind=a.kind)
    print(info)


if __name__ == "__main__":
    raise SystemExit(main())
