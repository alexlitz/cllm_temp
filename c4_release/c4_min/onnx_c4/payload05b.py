"""Write the C4-C runtime payload (0.5B step graph + a corpus program's bytecode) to a file.
*[draft — AI-written, pending review]*   python -m c4_min.onnx_c4.payload05b --model M --npz V --id 0 --flags 516 --out p.bin"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("LLMVM_SIGNED_DIVMOD", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from c4_min.onnx_c4 import build as B  # noqa: E402
from c4_min.onnx_c4 import gate05b as G5  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", type=Path, required=True)
ap.add_argument("--npz", type=Path, required=True)
ap.add_argument("--id", type=int, default=0)
ap.add_argument("--flags", type=int, default=B.F_TOKENS | 512)
ap.add_argument("--max-tokens", type=int, default=200)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
FQ, LRV, FX5, A, V, meta = G5.load(a.npz)
code = next(e['code'] for e in FQ.entries_for(V, 'corpus1096', A) if e['id'] == a.id)
a.out.write_bytes(B.payload(a.model.read_bytes(), code, a.flags, a.max_tokens))
print(a.out, a.out.stat().st_size)
