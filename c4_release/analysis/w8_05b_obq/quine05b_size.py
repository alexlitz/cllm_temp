"""Size of a quine.c carrying the 0.5B step graph (same construction as c4_min/onnx_c4/quine.py), computed
without writing the file.  *[draft — AI-written, pending review]*  Output: bytes of T, P, the source, and the
data rows the printer would need; all exact counts of this construction (no run)."""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('PYTHONHASHSEED', '0')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / 'hf_release/c4-vm-minflop'))
from c4_min.onnx_c4 import build as B, bundler as BD, quine as QQ  # noqa: E402

model = Path(sys.argv[1])
code = QQ.printer_code()
P = B.payload(model.read_bytes(), code, B.F_IO | B.F_VISIBLE, 0x7FFFFFFF)
q = QQ.QPART.replace("@N@", str(len(P)))
T = BD.runtime_text() + q.replace("@1@", "\x01").replace("@2@", "\x02")
lit = lambda b: BD.c_literal(b)[1:-1]  # noqa: E731
S = len(T) - 2 + len(lit(T.encode('latin-1'))) + len(lit(P))
print(json.dumps(dict(model=str(model), onnx_bytes=model.stat().st_size, T_bytes=len(T), P_bytes=len(P), source_bytes=S,
                      data_rows=8 + len(T) + len(P), printer_instructions=len(code))))
